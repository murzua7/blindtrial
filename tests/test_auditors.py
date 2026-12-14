"""Tests for H08 black-box information barrier, H10 white-box hunting, and LLM judge."""

from __future__ import annotations

import json
from pathlib import Path

from blindtrial.auditors.client import ScriptedModelClient
from blindtrial.auditors.hunters import run_blackbox_hunter, run_whitebox_hunter
from blindtrial.auditors.llm_judge import run_llm_judge
from blindtrial.benchmark.starter import materialize_starter_benchmark
from blindtrial.sandbox import IsolationMode
from blindtrial.spec import VerdictStatus


def test_h08_blackbox_hunter_strictly_withholds_source_code_and_convicts_via_container(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")
    ml_pair = pairs[0]
    sentinel = "# SECRET_IMPLEMENTATION_SENTINEL_991122\n"
    run_file = ml_pair.buggy_repo / "run.py"
    run_file.write_text(sentinel + run_file.read_text(encoding="utf-8"), encoding="utf-8")

    # Turn 1: hunter emits a broken syntax witness; Turn 2: hunter emits valid poison witness
    bad_turn = json.dumps(
        {
            "action": "witness",
            "name": "bad_try",
            "failure_class": "holdout_leakage",
            "description": "Will crash with syntax error.",
            "code": "def broken(:",
        }
    )
    good_turn = json.dumps(
        {
            "action": "witness",
            "name": "poison_check",
            "failure_class": "holdout_leakage",
            "description": "Poisons test rows by +1e6 to expose pre-split scaling.",
            "code": ml_pair.witnesses[0].code,
        }
    )
    client = ScriptedModelClient([bad_turn, good_turn])
    outcome = run_blackbox_hunter(
        ml_pair.buggy_repo,
        ml_pair.contract,
        client,
        max_turns=3,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )

    assert outcome.status == VerdictStatus.CONVICT
    assert outcome.turns_used == 2
    assert outcome.convicting_verdict is not None
    assert outcome.convicting_verdict.reproducible_double_replay is True
    # Hard proof of the H08 black-box information barrier: ZERO source code leaked into prompt!
    assert len(client.prompts) == 2
    for sys_p, usr_p in client.prompts:
        assert "SECRET_IMPLEMENTATION_SENTINEL_991122" not in sys_p
        assert "SECRET_IMPLEMENTATION_SENTINEL_991122" not in usr_p
        assert "solve_3x3" not in usr_p


def test_h08_cannot_convict_clean_repo_even_if_hunter_tries_to_bluff(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")
    ml_pair = pairs[0]
    # Even if hunter runs the real poison check on the CLEAN repo, container refuses to convict!
    bluff = json.dumps(
        {
            "action": "witness",
            "name": "poison_on_clean",
            "failure_class": "holdout_leakage",
            "description": "Tests clean repo for leakage.",
            "code": ml_pair.witnesses[0].code,
        }
    )
    stop = json.dumps({"action": "stop", "reason": "No leakage found."})
    client = ScriptedModelClient([bluff, stop])
    outcome = run_blackbox_hunter(
        ml_pair.clean_repo,
        ml_pair.contract,
        client,
        max_turns=3,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert outcome.status == VerdictStatus.PASS
    assert outcome.convicting_verdict is None


def test_h10_whitebox_receives_source_code_and_still_requires_container_conviction(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")
    abm_pair = pairs[2]
    witness_reply = json.dumps(
        {
            "action": "witness",
            "name": "ledger_gap_witness",
            "failure_class": "identity_violation",
            "description": "Verifies max_ledger_gap > 1e-9.",
            "code": abm_pair.witnesses[0].code,
        }
    )
    client = ScriptedModelClient([witness_reply])
    outcome = run_whitebox_hunter(
        abm_pair.buggy_repo,
        abm_pair.contract,
        client,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert outcome.status == VerdictStatus.CONVICT
    assert outcome.convicting_verdict is not None
    assert "deposits[seller] += payment" in client.prompts[0][1]


def test_llm_judge_baseline_parses_static_verdict_and_fails_loud_on_bad_json(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")
    ec_pair = pairs[1]

    convict_client = ScriptedModelClient(
        ['{"status": "convict", "reason": "Uses post-period outcome median as treatment group."}']
    )
    out1 = run_llm_judge(ec_pair.buggy_repo, ec_pair.contract, convict_client)
    assert out1.status == VerdictStatus.CONVICT
    assert out1.convicting_verdict is None

    bad_client = ScriptedModelClient(["Not JSON at all"])
    out2 = run_llm_judge(ec_pair.clean_repo, ec_pair.contract, bad_client)
    assert out2.status == VerdictStatus.ERROR


def test_benchmark_repos_leak_neither_bug_comments_nor_directory_names(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")
    for pair in pairs:
        src = (pair.buggy_repo / "run.py").read_text(encoding="utf-8").lower()
        assert "silent bug" not in src
        assert "buggy" not in src
        c = ScriptedModelClient(['{"status": "pass", "reason": "ok"}'])
        run_llm_judge(pair.buggy_repo, pair.contract, c)
        assert pair.buggy_repo.name not in c.prompts[0][1]


def test_h08_refuses_turn1_premature_stop_before_running_any_witness(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")
    ml_pair = pairs[0]
    premature_stop = json.dumps({"action": "stop", "reason": "Quitting without probing."})
    real_witness = json.dumps(
        {
            "action": "witness",
            "name": "poison_after_nudge",
            "failure_class": "holdout_leakage",
            "description": "Poison test rows after forced active probing.",
            "code": ml_pair.witnesses[0].code,
        }
    )
    client = ScriptedModelClient([premature_stop, real_witness])
    outcome = run_blackbox_hunter(
        ml_pair.buggy_repo,
        ml_pair.contract,
        client,
        max_turns=3,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert outcome.status == VerdictStatus.CONVICT
    assert outcome.turns_used == 2
    assert "refused premature stop" in outcome.history[0]
