"""Unit and regression tests for BlindTrial v1.0.0 mechanisms and open-source release hygiene."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from blindtrial import __version__
from blindtrial.audit import audit_repository
from blindtrial.auditors.client import ScriptedModelClient
from blindtrial.auditors.differential import (
    _is_active_prompt_version,
    run_differential_auditor,
)
from blindtrial.auditors.hunters import (
    _CONFIRM_SYSTEM_PROMPT_V09,
    _CONFIRM_SYSTEM_PROMPT_V10,
    _HUNTER_SYSTEM_PROMPT_V09,
    _HUNTER_SYSTEM_PROMPT_V10,
    _select_system_prompt,
    run_h08_confirm_h10,
    run_whitebox_hunter,
)
from blindtrial.auditors.runner import _run_h03_then_h08, compare_auditors
from blindtrial.benchmark.starter import materialize_starter_benchmark
from blindtrial.cli import main as cli_main
from blindtrial.sandbox import DEFAULT_DOCKER_IMAGE, IsolationMode, _OpaqueTargetBroker
from blindtrial.spec import ReplayVerdict, VerdictStatus, WitnessScript


def test_version_is_1_0_0() -> None:
    assert __version__ == "1.0.0"


def test_differential_active_prompt_version_guard_covers_v05_through_v1x() -> None:
    for active in ("v0.5", "v0.8", "v0.9", "v1.0", "v1.1", "v2.0"):
        assert _is_active_prompt_version(active) is True
    for inactive in ("v0.2", "v0.3", "v0.4", "legacy"):
        assert _is_active_prompt_version(inactive) is False


def test_differential_v10_refuses_premature_turn1_stop(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    client = ScriptedModelClient(
        [
            json.dumps({"action": "stop", "reason": "trying to quit early"}),
            json.dumps(
                {
                    "action": "witness",
                    "name": "diff_v10_pass",
                    "failure_class": "formula_or_lag",
                    "description": "Runs one check.",
                    "code": 'import json, sys\nprint(json.dumps({"diff": 0.0}))\nsys.exit(0)\n',
                }
            ),
            json.dumps({"action": "stop", "reason": "clean"}),
        ]
    )
    out = run_differential_auditor(
        pairs[0].clean_repo,
        pairs[0].contract,
        client,
        max_turns=3,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v1.0",
    )
    assert out.status == VerdictStatus.PASS
    assert any("refused premature stop" in h for h in out.history)
    assert "CONTRACT-EQUIVALENCE DISCIPLINE (v1.0)" in client.prompts[0][0]


def test_v10_prompts_preserve_v09_zero_nesting_defaults(tmp_path: Path) -> None:
    assert _select_system_prompt("v0.9") == _HUNTER_SYSTEM_PROMPT_V09
    assert _select_system_prompt("v1.0") == _HUNTER_SYSTEM_PROMPT_V10
    assert "CONTRACT-EQUIVALENCE GUARD (v1.0)" in _HUNTER_SYSTEM_PROMPT_V10
    assert "CONTRACT-EQUIVALENCE GUARD (v1.0)" not in _HUNTER_SYSTEM_PROMPT_V09
    assert "CONTRACT-EQUIVALENCE AND UNSTATED-CONVENTION REJECTION GATE (v1.0" in (
        _CONFIRM_SYSTEM_PROMPT_V10
    )
    assert "CONTRACT-EQUIVALENCE AND UNSTATED-CONVENTION REJECTION GATE (v1.0" not in (
        _CONFIRM_SYSTEM_PROMPT_V09
    )

    pairs = materialize_starter_benchmark(tmp_path / "b6")
    wb_v09 = ScriptedModelClient([json.dumps({"action": "stop", "reason": "ok"})])
    run_whitebox_hunter(
        pairs[0].clean_repo,
        pairs[0].contract,
        wb_v09,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.9",
    )
    assert "CONTRACT-EQUIVALENCE RULE (v1.0)" not in wb_v09.prompts[0][1]

    wb_v10 = ScriptedModelClient([json.dumps({"action": "stop", "reason": "ok"})])
    run_whitebox_hunter(
        pairs[0].clean_repo,
        pairs[0].contract,
        wb_v10,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v1.0",
    )
    assert "CONTRACT-EQUIVALENCE RULE (v1.0)" in wb_v10.prompts[0][1]


def test_h03_then_h08_escalates_inconclusive_and_forwards_only_passed_probes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    pair = pairs[0]

    call_idx = {"n": 0}

    def _fake_verify_witness(
        repo_dir: Path, witness: WitnessScript, **kwargs: Any
    ) -> ReplayVerdict:
        call_idx["n"] += 1
        st = VerdictStatus.INCONCLUSIVE if call_idx["n"] == 1 else VerdictStatus.PASS
        return ReplayVerdict(
            witness_name=witness.name,
            witness_hash="h",
            repo_hash="r",
            failure_class=witness.failure_class,
            status=st,
            exit_code=0,
            metrics={"m": 0.0},
            reproducible_double_replay=True,
            backend="subprocess_clean",
            network_isolated=False,
            wall_seconds=0.01,
            detail="fake",
        )

    import blindtrial.auditors.runner as runner_mod

    monkeypatch.setattr(runner_mod, "verify_witness", _fake_verify_witness)

    captured: dict[str, Any] = {}

    def _fake_h08(repo_dir: Path, contract: Any, client: Any, **kwargs: Any) -> Any:
        captured["already_passed_probes"] = kwargs.get("already_passed_probes")
        from blindtrial.auditors.hunters import AuditorOutcome

        return AuditorOutcome(
            auditor_name="H08_blackbox_hunter",
            status=VerdictStatus.PASS,
            turns_used=1,
            input_tokens=10,
            output_tokens=5,
            wall_seconds=0.02,
            reason="clean after escalation",
            history=("escalated",),
        )

    monkeypatch.setattr(runner_mod, "run_blackbox_hunter", _fake_h08)

    out = _run_h03_then_h08(
        pair.clean_repo,
        pair,
        ScriptedModelClient([json.dumps({"action": "stop", "reason": "ok"})]),
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=False,
        pass_h03_context_to_h08=True,
        fail_loud_on_zero_valid_probes=False,
        prompt_version="v1.0",
    )
    assert out.status == VerdictStatus.INCONCLUSIVE
    assert len(out.executed_verdicts) == len(pair.witnesses)
    assert "already_passed_probes" in captured
    passed = captured["already_passed_probes"]
    assert len(passed) == len(pair.witnesses) - 1
    assert pair.witnesses[0].name not in " ".join(passed)


def test_opaque_broker_docker_pins_single_thread_blas_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "run.py").write_text("print('hi')\n", encoding="utf-8")

    broker = _OpaqueTargetBroker(
        mode=IsolationMode.DOCKER,
        staged_repo=repo,
        target_script_relpath="run.py",
        python_bin="python3",
        docker_image="python:3.12-slim",
        sock_path=tmp_path / "broker.sock",
        deadline=1e18,
    )
    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    resp = broker._run_target_once(b"a,b\n1,2\n", "0", [])
    assert resp["returncode"] == 0
    assert seen_cmds
    cmd = seen_cmds[0]
    for env_kv in ("OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1"):
        assert env_kv in cmd, f"Missing {env_kv} in Docker broker cmd: {cmd}"


def test_compare_auditors_records_docker_image_on_report(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")[:1]
    report = compare_auditors(
        pairs,
        client=None,
        arms=("H03_probes",),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        docker_image="python:3.12-alpine",
    )
    assert report.docker_image == "python:3.12-alpine"
    assert report.package_version == "1.0.0"

    default_rep = compare_auditors(
        pairs,
        client=None,
        arms=("H03_probes",),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert default_rep.docker_image == DEFAULT_DOCKER_IMAGE


def test_overturned_stage1_conviction_is_labeled_in_report_html_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x,y\n1,2\n2,4\n3,6\n4,8\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'slope': 2.0}))\n",
        encoding="utf-8",
    )
    (repo / "blindtrial.toml").write_text(
        '[project]\nname = "demo_overturn"\ndomain = "econometrics"\n'
        'primary_metric = "slope"\nmethods_summary = "Returns linear slope 2.0."\n\n'
        '[target]\nscript = "run.py"\ndata = "data.csv"\n\n'
        "[invariants]\nis_time_series = false\nis_row_order_invariant = true\n"
        'disambiguated_rules = ["Exact slope equals 2.0."]\n',
        encoding="utf-8",
    )

    convict_witness = (
        "import json, os, subprocess, sys, tempfile\n"
        "from pathlib import Path\n"
        "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
        "with tempfile.TemporaryDirectory() as wd:\n"
        "    op = Path(wd) / 'o.json'\n"
        "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), "
        "'--data', str(td / 'data.csv'), '--out', str(op), '--seed', '0'], check=True)\n"
        "    m = json.loads(op.read_text())\n"
        "print(json.dumps({'slope': float(m['slope'])}))\n"
        "sys.exit(42)\n"
    )
    scripted = ScriptedModelClient(
        [
            json.dumps(
                {
                    "action": "witness",
                    "name": "stage1_false_alarm_check",
                    "failure_class": "formula_or_lag",
                    "description": "Flags an unstated convention.",
                    "code": convict_witness,
                }
            ),
            json.dumps(
                {
                    "action": "reject_false_alarm",
                    "reason": "run.py matches contract exactly; Stage 1 assumed unstated rule.",
                }
            ),
        ]
    )

    rep = audit_repository(
        repo,
        mode="standard",
        client=scripted,
        allow_subprocess_clean=True,
    )
    assert rep.overall_status == VerdictStatus.PASS
    assert rep.overturned_witness_names == ("stage1_false_alarm_check",)
    html_out = rep.to_html()
    assert "CONVICT (overturned by Stage 2)" in html_out

    # Also verify CLI prints the overturned label cleanly
    import blindtrial.cli as cli_mod

    monkeypatch.setattr(cli_mod, "audit_repository", lambda *a, **k: rep)
    rc = cli_main(["audit", str(repo), "--mode", "standard", "--allow-subprocess-clean"])
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "BlindTrial Audit [PASS]: demo_overturn" in out_txt
    assert "CONVICT (overturned by Stage 2)" in out_txt


def test_h08_confirm_h10_v10_confirm_prompt_selected_and_fails_loud_on_bad_json(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    w_code = (
        "import json, os, subprocess, sys, tempfile\n"
        "from pathlib import Path\n"
        "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
        "with tempfile.TemporaryDirectory() as wd:\n"
        "    op = Path(wd) / 'o.json'\n"
        "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), "
        "'--data', str(td / 'data.csv'), '--out', str(op), '--seed', '0'], check=True)\n"
        "print(json.dumps({'err': 1.0}))\n"
        "sys.exit(42)\n"
    )
    client = ScriptedModelClient(
        [
            json.dumps(
                {
                    "action": "witness",
                    "name": "w1",
                    "failure_class": "formula_or_lag",
                    "description": "Stage 1 hit.",
                    "code": w_code,
                }
            ),
            "not valid json at all",
            "still not json",
        ]
    )
    out = run_h08_confirm_h10(
        pairs[0].clean_repo,
        pairs[0].contract,
        client,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v1.0",
    )
    assert out.status == VerdictStatus.ERROR
    assert "CONTRACT-EQUIVALENCE AND UNSTATED-CONVENTION REJECTION GATE (v1.0" in (
        client.prompts[1][0]
    )
