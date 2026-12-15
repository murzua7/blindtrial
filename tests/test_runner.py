"""Tests for the head-to-head comparison runner, provider factory, and CLI compare command."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from blindtrial.auditors.client import (
    AnthropicClient,
    CliModelClient,
    GeminiClient,
    ModelResponse,
    OpenAICompatibleClient,
    ScriptedModelClient,
    build_model_client,
)
from blindtrial.auditors.runner import DEFAULT_ROUND0_ARMS, compare_auditors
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
        arms=DEFAULT_ROUND0_ARMS,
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


def test_parallel_workers_speedup_h03_then_h08_token_savings_and_discriminability(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")

    class _SlowJudgeClient:
        def complete(
            self, system: str, user: str, *, temperature: float = 0.0, max_tokens: int = 2048
        ) -> ModelResponse:
            del system, user, temperature, max_tokens
            time.sleep(0.20)
            return ModelResponse(
                text='{"status": "pass", "reason": "ok"}',
                model_name="slow-mock",
                provider="mock",
                input_tokens=100,
                output_tokens=10,
                wall_seconds=0.20,
            )

    r_serial = compare_auditors(
        pairs,
        client=_SlowJudgeClient(),
        arms=("baseline_llm_judge",),
        max_workers=1,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    r_par = compare_auditors(
        pairs,
        client=_SlowJudgeClient(),
        arms=("baseline_llm_judge",),
        max_workers=4,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    speedup = r_serial.arms[0].total_wall_seconds / max(r_par.arms[0].total_wall_seconds, 1e-6)
    assert speedup >= 2.2, f"Expected parallel speedup >= 2.2x, got {speedup:.2f}x"
    assert r_serial.arms[0].total_llm_seconds >= 1.1
    assert r_serial.total_wall_seconds > 0.0

    # H03_then_H08 spends ZERO LLM tokens on the 3 buggy repos already caught by H03!
    pass_w = json.dumps(
        {
            "action": "witness",
            "name": "noop",
            "failure_class": "identity_violation",
            "description": "Pass witness.",
            "code": 'import json, sys\nprint(json.dumps({"ok": 1.0}))\nsys.exit(0)\n',
        }
    )
    stop_r = json.dumps({"action": "stop", "reason": "clean"})
    stack_client = ScriptedModelClient([pass_w, stop_r] * 3)
    r_stack = compare_auditors(
        pairs,
        client=stack_client,
        arms=("H03_then_H08",),
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    arm_s = r_stack.arms[0]
    assert arm_s.calibration is not None
    assert arm_s.calibration.killed == 3
    assert arm_s.calibration.clean_false_positives == 0
    assert all(v.input_tokens == 0 for v in arm_s.verdicts if v.is_buggy)

    # Non-discriminating witness (convicts BOTH buggy AND clean) is excluded when flag ON!
    bad_always42 = json.dumps(
        {
            "action": "witness",
            "name": "always42",
            "failure_class": "identity_violation",
            "description": "Convicts everything.",
            "code": 'import json, sys\nprint(json.dumps({"v": 1.0}))\nsys.exit(42)\n',
        }
    )
    disc_client = ScriptedModelClient([bad_always42, pass_w, stop_r])
    r_disc = compare_auditors(
        (pairs[0],),
        client=disc_client,
        arms=("H08_blackbox_hunter",),
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        check_witness_discriminability=True,
    )
    assert r_disc.arms[0].non_discriminating_convictions == 1
    assert r_disc.arms[0].calibration is not None
    assert r_disc.arms[0].calibration.killed == 0
    assert r_disc.arms[0].total_discriminability_seconds >= 0.0


def test_pass_h03_context_handoff_zero_nesting_and_unique_kills_over_h03(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")
    pass_w = json.dumps(
        {
            "action": "witness",
            "name": "noop",
            "failure_class": "identity_violation",
            "description": "Pass.",
            "code": 'import json, sys\nprint(json.dumps({"ok": 1.0}))\nsys.exit(0)\n',
        }
    )
    stop_r = json.dumps({"action": "stop", "reason": "clean"})

    # Default OFF (zero-nesting): H08 prompt does NOT include cleared H03 block
    c_off = ScriptedModelClient([pass_w, stop_r])
    compare_auditors(
        (pairs[0],),
        client=c_off,
        arms=("H03_then_H08",),
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        pass_h03_context_to_h08=False,
    )
    assert "ALREADY CLEARED BY DETERMINISTIC H03 PROBES" not in c_off.prompts[0][1]

    # Opt-in ON: H08 prompt receives cleared H03 probe names and unique_kills_over_h03 is logged
    c_on = ScriptedModelClient([pass_w, stop_r])
    rep = compare_auditors(
        (pairs[0],),
        client=c_on,
        arms=("H03_probes", "H03_then_H08"),
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        pass_h03_context_to_h08=True,
        prompt_version="v0.4",
    )
    assert "ALREADY CLEARED BY DETERMINISTIC H03 PROBES" in c_on.prompts[0][1]
    assert rep.pass_h03_context_to_h08 is True
    assert "H03_then_H08" in rep.unique_kills_over_h03


def test_compute_cross_vendor_blindness_and_opaque_receipts_counter() -> None:
    from blindtrial.auditors.runner import compute_cross_vendor_blindness

    def _mk_report(provider: str, model: str, kills: set[str]) -> dict[str, object]:
        faults = ["f1", "f2", "f3", "f4"]
        verdicts = [
            {
                "repo_name": f,
                "is_buggy": True,
                "status": "convict" if f in kills else "pass",
                "discriminates_clean_twin": True if f in kills else None,
            }
            for f in faults
        ]
        return {
            "provider": provider,
            "model_name": model,
            "bank_name": "checking_18",
            "arms": [{"arm_name": "H03_then_H08", "verdicts": verdicts}],
        }

    ra = _mk_report("cli:codex", "codex-default", {"f1", "f2", "f3"})
    rb = _mk_report("cli:agy", "gemini-4-hydrogen-medium", {"f1", "f2", "f4"})
    res = compute_cross_vendor_blindness(ra, rb)
    arm = res["arms"]["H03_then_H08"]
    assert arm["total_faults"] == 4
    assert arm["vendor_a_kills"] == 3
    assert arm["vendor_b_kills"] == 3
    assert arm["joint_kills"] == 2
    assert arm["union_kills"] == 4
    assert arm["only_vendor_a"] == ["f3"]
    assert arm["only_vendor_b"] == ["f4"]
    assert arm["shared_misses"] == []
    assert arm["observed_agreement"] == pytest.approx(0.5)
    assert arm["cohens_kappa"] == pytest.approx(-0.3333, abs=1e-3)


def test_cross_vendor_blindness_uses_pair_name_on_shared_repo_basenames_and_splits_errors() -> None:
    from blindtrial.auditors.runner import compute_cross_vendor_blindness

    def _mk(provider: str, statuses: dict[str, str]) -> dict[str, object]:
        verdicts = [
            {
                "repo_name": "planted_fault",
                "pair_name": pname,
                "is_buggy": True,
                "status": st,
                "discriminates_clean_twin": True if st == "convict" else None,
            }
            for pname, st in statuses.items()
        ]
        return {
            "provider": provider,
            "model_name": provider,
            "bank_name": "real_papers_40",
            "arms": [
                {
                    "arm_name": "H08_blackbox_hunter",
                    "error_count": sum(1 for s in statuses.values() if s == "error"),
                    "verdicts": verdicts,
                }
            ],
        }

    ra = _mk("codex", {"p1": "convict", "p2": "convict", "p3": "pass", "p4": "pass"})
    rb = _mk("gemini4", {"p1": "convict", "p2": "error", "p3": "convict", "p4": "pass"})
    out = compute_cross_vendor_blindness(ra, rb)["arms"]["H08_blackbox_hunter"]
    assert out["total_faults"] == 4
    assert out["joint_kills"] == 1
    assert out["union_kills"] == 3
    assert out["only_vendor_a"] == ["p2"]
    assert out["only_vendor_b"] == ["p3"]
    assert out["vendor_b_error_faults"] == ["p2"]
    assert out["shared_misses"] == ["p4"]
    assert out["valid_fault_count"] == 3
    # On valid subset {p1, p3, p4}: ka={p1}, kb={p1, p3} -> v11=1, v10=0, v01=1, v00=1
    assert out["cohens_kappa_valid_only"] == pytest.approx(0.4, abs=1e-3)


def test_compare_auditors_runs_h08_confirm_h10_end_to_end(tmp_path: Path) -> None:
    """H08_confirm_H10 is wired in compare_auditors and filters clean false alarms."""
    pairs = materialize_starter_benchmark(tmp_path / "b6")[:1]
    convict_w = json.dumps(
        {
            "action": "witness",
            "name": "cand_w",
            "failure_class": "identity_violation",
            "description": "Candidate witness.",
            "code": (
                "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
                "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
                "with tempfile.TemporaryDirectory() as od:\n"
                "    op = Path(od) / 'm.json'\n"
                "    p = subprocess.run([sys.executable, '-I', str(td / 'run.py'), "
                "'--data', str(td / 'data.csv'), '--out', str(op), '--seed', '0'], "
                "cwd=str(td), capture_output=True, text=True, check=False)\n"
                "    if p.returncode != 0: raise RuntimeError(p.stderr[:100])\n"
                "print(json.dumps({'flag': 1.0}))\nsys.exit(42)\n"
            ),
        }
    )
    # Buggy: Stage 1 convicts -> Stage 2 confirms; Clean: Stage 1 convicts -> Stage 2 rejects!
    client = ScriptedModelClient(
        [
            convict_w,
            json.dumps({"action": "confirm", "reason": "genuine bug"}),
            convict_w,
            json.dumps({"action": "reject_false_alarm", "reason": "unstated convention"}),
        ]
    )
    rep = compare_auditors(
        pairs,
        client=client,
        arms=("H08_confirm_H10",),
        max_turns=2,
        max_workers=1,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.8",
    )
    arm = rep.arms[0]
    assert arm.arm_name == "H08_confirm_H10"
    assert arm.error_count == 0
    assert arm.calibration is not None
    assert arm.calibration.killed == 1
    assert arm.calibration.clean_false_positives == 0


def test_compare_auditors_sandboxed_precheck_records_metadata_and_timing(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")[:2]
    rep = compare_auditors(
        pairs,
        client=None,
        arms=("H03_probes",),
        max_workers=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        sandboxed_precheck=True,
        require_digest_pin=False,
    )
    assert rep.sandboxed_precheck is True
    assert rep.precheck_seconds > 0.0
    assert rep.require_digest_pin is False
    assert rep.arms[0].calibration is not None
    assert rep.arms[0].calibration.killed == 2
    assert rep.arms[0].calibration.clean_false_positives == 0


def test_v09_post_audit_runner_pair_names_h03_inconclusive_and_docker_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pair.name unique_kills, H03 continue-past-INCONCLUSIVE, and docker_image threading."""
    from dataclasses import replace

    from blindtrial.auditors import hunters, runner
    from blindtrial.spec import FailureClass, VerdictStatus, WitnessScript

    # 1. H03 continues past INCONCLUSIVE Probe 1 to catch CONVICT on Probe 2
    pairs = materialize_starter_benchmark(tmp_path / "b6")[:1]
    base_pair = pairs[0]
    inconc_w = WitnessScript(
        name="nondet_probe",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Emits different timestamp on each replay -> INCONCLUSIVE.",
        code="import json, sys, time\nprint(json.dumps({'t': time.perf_counter()}))\nsys.exit(0)\n",
    )
    conv_w = WitnessScript(
        name="det_bounds_probe",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Deterministic conviction.",
        code="import json, sys\nprint(json.dumps({'gap': 5.0}))\nsys.exit(42)\n",
    )
    pair_inconc = replace(base_pair, witnesses=(inconc_w, conv_w))
    out_h03 = runner._run_h03_probes(
        base_pair.buggy_repo,
        pair_inconc,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=False,
    )
    assert out_h03.status == VerdictStatus.CONVICT
    assert out_h03.turns_used == 2
    assert out_h03.convicting_witness is not None
    assert out_h03.convicting_witness.name == "det_bounds_probe"

    # 2. unique_kills_over_h03 uses pair.name even on shared `planted_fault` basenames
    import shutil

    p1_root = tmp_path / "p1"
    p2_root = tmp_path / "p2"
    shutil.copytree(base_pair.clean_repo, p1_root / "wild")
    shutil.copytree(base_pair.buggy_repo, p1_root / "planted_fault")
    shutil.copytree(base_pair.clean_repo, p2_root / "wild")
    shutil.copytree(base_pair.buggy_repo, p2_root / "planted_fault")
    pass_probe = WitnessScript(
        name="always_pass",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Passes.",
        code="import json, sys\nprint(json.dumps({'ok': 1.0}))\nsys.exit(0)\n",
    )
    shared_pairs = (
        replace(
            base_pair,
            name="pair_alpha",
            clean_repo=p1_root / "wild",
            buggy_repo=p1_root / "planted_fault",
            fault_case=replace(
                base_pair.fault_case,
                clean_repo=p1_root / "wild",
                faulty_repo=p1_root / "planted_fault",
            ),
            witnesses=(pass_probe,),
        ),
        replace(
            base_pair,
            name="pair_beta",
            clean_repo=p2_root / "wild",
            buggy_repo=p2_root / "planted_fault",
            fault_case=replace(
                base_pair.fault_case,
                clean_repo=p2_root / "wild",
                faulty_repo=p2_root / "planted_fault",
            ),
            witnesses=(pass_probe,),
        ),
    )
    h10_client = ScriptedModelClient(
        [
            json.dumps(
                {
                    "action": "witness",
                    "name": "w_alpha",
                    "failure_class": "identity_violation",
                    "description": "Kills alpha.",
                    "code": conv_w.code,
                }
            ),
            json.dumps({"action": "stop", "reason": "clean"}),
            json.dumps(
                {
                    "action": "witness",
                    "name": "w_beta",
                    "failure_class": "identity_violation",
                    "description": "Kills beta.",
                    "code": conv_w.code,
                }
            ),
            json.dumps({"action": "stop", "reason": "clean"}),
        ]
    )
    rep_shared = compare_auditors(
        shared_pairs,
        client=h10_client,
        arms=("H03_probes", "H10_whitebox_hunter"),
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert rep_shared.unique_kills_over_h03["H10_whitebox_hunter"] == ["pair_alpha", "pair_beta"]

    # 3. docker_image threads cleanly into verify_witness for H03, H02, H08, H08_confirm_H10, H10
    from blindtrial.sandbox import verify_witness as orig_verify

    seen_images: list[str] = []

    def _spy_verify(*args: object, **kwargs: object) -> object:
        seen_images.append(str(kwargs.get("docker_image", "")))
        return orig_verify(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(runner, "verify_witness", _spy_verify)
    monkeypatch.setattr(hunters, "verify_witness", _spy_verify)
    custom_img = "python:3.12-slim@sha256:" + "b" * 64
    pass_reply = json.dumps(
        {
            "action": "witness",
            "name": "noop",
            "failure_class": "identity_violation",
            "description": "Pass.",
            "code": pass_probe.code,
        }
    )
    stop_reply = json.dumps({"action": "stop", "reason": "ok"})
    c_img = ScriptedModelClient([pass_reply, stop_reply] * 8)
    compare_auditors(
        (shared_pairs[0],),
        client=c_img,
        arms=(
            "H03_probes",
            "H02_differential",
            "H08_blackbox_hunter",
            "H08_confirm_H10",
            "H10_whitebox_hunter",
        ),
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        docker_image=custom_img,
    )
    assert len(seen_images) >= 10
    assert all(img == custom_img for img in seen_images)
