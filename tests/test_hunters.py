"""Dedicated unit tests for hunters.py: H08 barrier, anti-bluff, valid probes, zero-nesting."""

from __future__ import annotations

import json
from pathlib import Path

from blindtrial.auditors.client import ScriptedModelClient
from blindtrial.auditors.hunters import run_blackbox_hunter, run_whitebox_hunter
from blindtrial.benchmark.starter import materialize_starter_benchmark
from blindtrial.sandbox import IsolationMode
from blindtrial.spec import VerdictStatus


def test_h08_pure_exit42_bluff_refused_with_require_target_execution_and_zero_nesting(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    ml_pair = pairs[0]
    bluff = json.dumps(
        {
            "action": "witness",
            "name": "fake_bluff",
            "failure_class": "holdout_leakage",
            "description": "Exits 42 without ever running target.",
            "code": "import json, sys\nprint(json.dumps({'fake': 1.0}))\nsys.exit(42)\n",
        }
    )

    # Zero-nesting: switch OFF reproduces Round 0 behavior
    c_off = ScriptedModelClient([bluff])
    o_off = run_blackbox_hunter(
        ml_pair.clean_repo,
        ml_pair.contract,
        c_off,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=False,
    )
    assert o_off.status == VerdictStatus.CONVICT

    # Switch ON: pure bluff is refused, error turn does NOT satisfy valid_probes,
    # and fail_loud_on_zero_valid_probes refuses to mask turn exhaustion as PASS!
    c_on = ScriptedModelClient([bluff, bluff])
    o_on = run_blackbox_hunter(
        ml_pair.clean_repo,
        ml_pair.contract,
        c_on,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
        fail_loud_on_zero_valid_probes=True,
        prompt_version="v0.3",
    )
    assert o_on.status == VerdictStatus.ERROR
    assert "bluff_detected" in o_on.history[0]
    assert "0 valid container witnesses" in o_on.reason


def test_h08_zero_nesting_min_probes_zero_and_all_invalid_json_fail_loud(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    ml_pair = pairs[0]

    # Zero-nesting: min_probes_before_stop=0 allows Turn-1 stop (reproducing Pilot 1 behavior)
    c0 = ScriptedModelClient([json.dumps({"action": "stop", "reason": "skip"})])
    o0 = run_blackbox_hunter(
        ml_pair.clean_repo,
        ml_pair.contract,
        c0,
        max_turns=2,
        min_probes_before_stop=0,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert o0.status == VerdictStatus.PASS
    assert o0.turns_used == 1

    # All invalid JSON turns with fail_loud_on_zero_valid_probes=True returns ERROR (never PASS!)
    c_bad = ScriptedModelClient(["", "not json"])
    o_bad = run_blackbox_hunter(
        ml_pair.buggy_repo,
        ml_pair.contract,
        c_bad,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        fail_loud_on_zero_valid_probes=True,
    )
    assert o_bad.status == VerdictStatus.ERROR


def test_h10_v03_additive_timing_and_path_scrubbing_on_h08(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    abm_pair = pairs[2]
    w_reply = json.dumps(
        {
            "action": "witness",
            "name": "abm_balance_check",
            "failure_class": "identity_violation",
            "description": "Checks deposit conservation.",
            "code": abm_pair.witnesses[0].code,
        }
    )
    c = ScriptedModelClient([w_reply])
    out = run_whitebox_hunter(
        abm_pair.buggy_repo,
        abm_pair.contract,
        c,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
        prompt_version="v0.3",
    )
    assert out.status == VerdictStatus.CONVICT
    assert out.convicting_witness is not None
    assert out.startup_seconds > 0.0
    assert out.container_seconds > 0.0
    assert out.wall_seconds >= out.startup_seconds + out.container_seconds - 0.05
