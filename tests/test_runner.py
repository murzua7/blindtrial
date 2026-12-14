"""Tests for the head-to-head comparison runner, provider factory, and CLI compare command."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from blindtrial.auditors.client import (
    AnthropicClient,
    CliModelClient,
    GeminiClient,
    OpenAICompatibleClient,
    ScriptedModelClient,
    build_model_client,
)
from blindtrial.auditors.runner import ALL_ARMS, compare_auditors
from blindtrial.benchmark.starter import materialize_starter_benchmark
from blindtrial.cli import main
from blindtrial.sandbox import IsolationMode


def test_build_model_client_dispatches_all_providers_and_rejects_unknown() -> None:
    assert isinstance(build_model_client("cli:claude", model="haiku"), CliModelClient)
    assert isinstance(build_model_client("cli:gemini"), CliModelClient)
    assert isinstance(build_model_client("cli:codex"), CliModelClient)
    assert isinstance(build_model_client("anthropic"), AnthropicClient)
    assert isinstance(build_model_client("openai"), OpenAICompatibleClient)
    assert isinstance(build_model_client("gemini"), GeminiClient)
    with pytest.raises(ValueError, match="Unsupported provider"):
        build_model_client("unknown_vendor")


def test_compare_auditors_all_four_arms_end_to_end(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")

    # Scripted replies covering H08 (6 repos), H10 (6 repos), and baseline_llm_judge (6 repos):
    # - H08 catches ML and ABM (2/3), stops on Econ; stops cleanly on all 3 clean repos.
    # - H10 catches all 3 buggy repos (3/3); stops cleanly on all 3 clean repos.
    # - baseline_llm_judge convicts ML+Econ (2/3), misses ABM, and has 1 false positive on clean ML.
    pass_witness = json.dumps(
        {
            "action": "witness",
            "name": "noop_pass",
            "failure_class": "identity_violation",
            "description": "Diagnostic check that passes.",
            "code": 'import json, sys\nprint(json.dumps({"ok": 1.0}))\nsys.exit(0)\n',
        }
    )
    h08_replies = [
        json.dumps(
            {
                "action": "witness",
                "name": "h08_ml",
                "failure_class": "holdout_leakage",
                "description": "Poison test rows.",
                "code": pairs[0].witnesses[0].code,
            }
        ),
        pass_witness,
        json.dumps({"action": "stop", "reason": "Clean ML."}),
        pass_witness,
        json.dumps({"action": "stop", "reason": "Could not falsify Econ."}),
        pass_witness,
        json.dumps({"action": "stop", "reason": "Clean Econ."}),
        json.dumps(
            {
                "action": "witness",
                "name": "h08_abm",
                "failure_class": "identity_violation",
                "description": "Check max_ledger_gap.",
                "code": pairs[2].witnesses[0].code,
            }
        ),
        pass_witness,
        json.dumps({"action": "stop", "reason": "Clean ABM."}),
    ]
    h10_replies = [
        json.dumps(
            {
                "action": "witness",
                "name": "h10_ml",
                "failure_class": "holdout_leakage",
                "description": "Pre-split scaler leak.",
                "code": pairs[0].witnesses[0].code,
            }
        ),
        json.dumps({"action": "stop", "reason": "Clean ML."}),
        json.dumps(
            {
                "action": "witness",
                "name": "h10_econ",
                "failure_class": "null_survival",
                "description": "Permute treated column.",
                "code": pairs[1].witnesses[0].code,
            }
        ),
        json.dumps({"action": "stop", "reason": "Clean Econ."}),
        json.dumps(
            {
                "action": "witness",
                "name": "h10_abm",
                "failure_class": "identity_violation",
                "description": "One-sided deposit posting.",
                "code": pairs[2].witnesses[0].code,
            }
        ),
        json.dumps({"action": "stop", "reason": "Clean ABM."}),
    ]
    judge_replies = [
        json.dumps({"status": "convict", "reason": "Pre-split scaling."}),
        json.dumps({"status": "convict", "reason": "False alarm on ridge."}),
        json.dumps({"status": "convict", "reason": "Post-outcome grouping."}),
        json.dumps({"status": "pass", "reason": "Clean DiD."}),
        json.dumps({"status": "pass", "reason": "Missed subtle modulo guard."}),
        json.dumps({"status": "pass", "reason": "Clean ABM."}),
    ]

    client = ScriptedModelClient(h08_replies + h10_replies + judge_replies)
    report = compare_auditors(
        pairs,
        client=client,
        arms=ALL_ARMS,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        provider_label="scripted",
        model_label="scripted-v1",
    )

    assert report.total_pairs == 3
    assert report.total_pipelines == 6
    by_arm = {a.arm_name: a for a in report.arms}

    h03 = by_arm["H03_probes"]
    assert h03.calibration is not None
    assert h03.calibration.killed == 3
    assert h03.calibration.clean_false_positives == 0

    h08 = by_arm["H08_blackbox_hunter"]
    assert h08.calibration is not None
    assert h08.calibration.killed == 2
    assert h08.calibration.clean_false_positives == 0
    assert h08.total_input_tokens > 0
    assert all(
        v.reproducible_double_replay for v in h08.verdicts if v.status == "convict"
    )

    h10 = by_arm["H10_whitebox_hunter"]
    assert h10.calibration is not None
    assert h10.calibration.killed == 3
    assert h10.calibration.clean_false_positives == 0

    judge = by_arm["baseline_llm_judge"]
    assert judge.calibration is not None
    assert judge.calibration.killed == 2
    assert judge.calibration.clean_false_positives == 1
    assert all(not v.reproducible_double_replay for v in judge.verdicts)


def test_compare_auditors_isolates_arm_error_without_silently_scoring_as_pass(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")
    bad_judge = ScriptedModelClient(
        ["INVALID JSON"] + ['{"status": "pass", "reason": "ok"}'] * 5
    )
    report = compare_auditors(
        pairs,
        client=bad_judge,
        arms=("H03_probes", "baseline_llm_judge"),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    by_arm = {a.arm_name: a for a in report.arms}
    assert by_arm["H03_probes"].calibration is not None
    assert by_arm["H03_probes"].error_count == 0
    assert by_arm["baseline_llm_judge"].error_count == 1
    assert by_arm["baseline_llm_judge"].calibration is None
    assert "ERROR" in by_arm["baseline_llm_judge"].error_detail


def test_cli_compare_deterministic_arm_writes_json_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = tmp_path / "out" / "compare.json"
    rc = main(
        [
            "compare",
            "--arms",
            "H03_probes",
            "--allow-subprocess-clean",
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["total_pipelines"] == 6
    assert data["arms"][0]["arm_name"] == "H03_probes"
    assert data["arms"][0]["calibration"]["killed"] == 3
    assert data["arms"][0]["calibration"]["clean_false_positives"] == 0
    assert json.loads(capsys.readouterr().out)["total_pairs"] == 3
