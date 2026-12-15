"""Dedicated unit tests for hunters.py: H08 barrier, anti-bluff, valid probes, zero-nesting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from blindtrial.auditors.client import ScriptedModelClient
from blindtrial.auditors.hunters import (
    _sanitize_blackbox_detail,
    run_blackbox_hunter,
    run_whitebox_hunter,
)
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


def test_round2_sanitize_preserves_tail_multi_class_stop_guard_and_max_turns_validation(
    tmp_path: Path,
) -> None:
    # 1. _sanitize_blackbox_detail preserves exception tail beyond 320 chars (fixes H02 clip bug!)
    long_tb = (
        "Unexpected witness exit code 1: Traceback (most recent call last): "
        "File '/tmp/bt_abc/witness.py', line 10, in <module> "
        + ("padding_frame_text " * 35)
        + "ValueError: WEAK_INSTRUMENT_TAIL_SENTINEL"
    )
    sanitized = _sanitize_blackbox_detail(long_tb)
    assert len(sanitized) <= 480
    assert "WEAK_INSTRUMENT_TAIL_SENTINEL" in sanitized
    assert "/tmp/bt_abc" not in sanitized

    # 2. Upfront max_turns rejects bool and 0 before running any container
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    ml_pair = pairs[0]
    with pytest.raises(ValueError, match="max_turns"):
        run_blackbox_hunter(
            ml_pair.clean_repo,
            ml_pair.contract,
            ScriptedModelClient(["{}"]),
            max_turns=True,
            strict_isolation=False,
        )

    # 3. min_distinct_classes_before_stop=2 blocks premature stop after 1 class, allows after 2
    p_leak = json.dumps(
        {
            "action": "witness",
            "name": "p1",
            "failure_class": "holdout_leakage",
            "description": "Pass probe 1.",
            "code": 'import json, sys\nprint(json.dumps({"ok": 1.0}))\nsys.exit(0)\n',
        }
    )
    p_sym = json.dumps(
        {
            "action": "witness",
            "name": "p2",
            "failure_class": "symmetry_violation",
            "description": "Pass probe 2.",
            "code": 'import json, sys\nprint(json.dumps({"ok": 1.0}))\nsys.exit(0)\n',
        }
    )
    stop_msg = json.dumps({"action": "stop", "reason": "done"})
    c = ScriptedModelClient([p_leak, stop_msg, p_sym, stop_msg])
    out = run_blackbox_hunter(
        ml_pair.clean_repo,
        ml_pair.contract,
        c,
        max_turns=4,
        min_probes_before_stop=2,
        min_distinct_classes_before_stop=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.4",
        already_passed_probes=("seed_stability (symmetry_violation)",),
    )
    assert out.status == VerdictStatus.PASS
    assert out.turns_used == 4
    assert any("refused premature stop" in h for h in out.history)
    assert "ALREADY CLEARED BY DETERMINISTIC H03 PROBES" in c.prompts[0][1]


def test_v05_prompts_contain_zero_checking18_identifiers(tmp_path: Path) -> None:
    from blindtrial.auditors.differential import _DIFFERENTIAL_SYSTEM_PROMPT_V05
    from blindtrial.auditors.hunters import _HUNTER_SYSTEM_PROMPT_V05

    forbidden = (
        "w0",
        "w1",
        "pre_mean_treated",
        "pre_mean_control",
        "early_lending",
        "ar1_phi",
        "tax_pool",
        "tax_rate",
        "total_volume",
        "final_total_system_cash",
        "beta_iv",
        "cov(z,y)",
        "cov(z,d)",
        "x_ctrl",
        "expected_att",
        "Wald IV",
    )
    for label, prompt_txt in (
        ("hunter_v05", _HUNTER_SYSTEM_PROMPT_V05),
        ("differential_v05", _DIFFERENTIAL_SYSTEM_PROMPT_V05),
    ):
        for tok in forbidden:
            assert tok not in prompt_txt, f"Benchmark identifier {tok!r} leaked into {label}"

    pairs = materialize_starter_benchmark(tmp_path / "b6")
    stop_json = json.dumps({"action": "stop", "reason": "done"})
    c_bb = ScriptedModelClient([stop_json])
    run_blackbox_hunter(
        pairs[0].clean_repo,
        pairs[0].contract,
        c_bb,
        max_turns=1,
        min_probes_before_stop=0,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.5",
        already_passed_probes=("holdout_poison",),
    )
    h03_section = c_bb.prompts[0][1].split("ALREADY CLEARED BY DETERMINISTIC H03 PROBES", 1)[1]
    for tok in forbidden:
        assert tok not in h03_section, f"{tok!r} leaked into v0.5 H03->H08 prompt"


def test_h10_min_probes_anti_rationalization_switch_and_zero_nesting(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6")
    stop_json = json.dumps({"action": "stop", "reason": "looks clean"})
    pass_w = json.dumps(
        {
            "action": "witness",
            "name": "emp_check",
            "failure_class": "identity_violation",
            "description": "Empirical check.",
            "code": 'import json, sys\nprint(json.dumps({"ok": 1.0}))\nsys.exit(0)\n',
        }
    )
    # Zero-nesting default (min_probes_before_stop=0): stops immediately on Turn 1
    out_off = run_whitebox_hunter(
        pairs[0].clean_repo,
        pairs[0].contract,
        ScriptedModelClient([stop_json]),
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.5",
    )
    assert out_off.status == VerdictStatus.PASS
    assert out_off.turns_used == 1

    # Opt-in anti-rationalization (min_probes_before_stop=1): refuses Turn-1 stop until probe runs
    out_on = run_whitebox_hunter(
        pairs[0].clean_repo,
        pairs[0].contract,
        ScriptedModelClient([stop_json, pass_w, stop_json]),
        max_turns=3,
        min_probes_before_stop=1,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.5",
    )
    assert out_on.status == VerdictStatus.PASS
    assert out_on.turns_used == 3
    assert any("refused premature stop" in h for h in out_on.history)


def test_collect_blackbox_card_handles_pretty_printed_json(tmp_path: Path) -> None:
    """Real research pipelines emitting indented multi-line JSON must parse cleanly in H08 card."""
    from blindtrial.auditors.hunters import _collect_blackbox_card
    from blindtrial.spec import DomainKind, ExperimentContract

    repo = tmp_path / "pretty_repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x\n1.0\n2.0\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data')\n"
        "ap.add_argument('--out')\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'score': 1.25, 'n': 2.0}, indent=2) + '\\n')\n",
        encoding="utf-8",
    )
    contract = ExperimentContract(
        name="pretty_json_test",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary="Pretty-printed JSON smoke test.",
        primary_metric="score",
    )
    card_text, _ = _collect_blackbox_card(
        repo,
        contract,
        script_relpath="run.py",
        data_relpath="data.csv",
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        opaque_target=False,
    )
    card = json.loads(card_text)
    assert card["baseline_metrics"] == {"n": 2.0, "score": 1.25}
    assert card["data_format"] == "csv"
    assert "<data_path>" in card["cli_interface"]


def test_v08_blackbox_card_jsonl_and_explicit_seed_prompt_rules(tmp_path: Path) -> None:
    """v0.8 card exposes .jsonl files + data_format, and prompt forbids invented seed checks."""
    from blindtrial.auditors.hunters import _collect_blackbox_card, _select_system_prompt
    from blindtrial.spec import DomainKind, ExperimentContract

    repo = tmp_path / "jsonl_repo"
    repo.mkdir()
    (repo / "verdicts.jsonl").write_text('{"pick": "T"}\n{"pick": "H"}\n', encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data')\n"
        "ap.add_argument('--out')\n"
        "ap.add_argument('--seed', default='0')\n"
        "a = ap.parse_args()\n"
        "n = len(Path(a.data).read_text(encoding='utf-8').splitlines())\n"
        "Path(a.out).write_text(json.dumps({'rate': 0.5, 'n': float(n)}))\n",
        encoding="utf-8",
    )
    c = ExperimentContract("jsonl_c", DomainKind.ECONOMETRICS, "JSONL eval.", "rate")
    card_txt, _ = _collect_blackbox_card(
        repo,
        c,
        script_relpath="run.py",
        data_relpath="verdicts.jsonl",
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    card = json.loads(card_txt)
    assert card["data_format"] == "jsonl"
    assert "verdicts.jsonl" in card["available_data_files"]
    p_v08 = _select_system_prompt("v0.8")
    assert "EXPLICIT-ONLY CROSS-SEED STABILITY" in p_v08
    assert "FAILURE-CLASS INPUT CARDINALITY" in p_v08
    assert "check=False" in p_v08


def test_h08_confirm_h10_short_circuit_reject_confirm_and_replace(tmp_path: Path) -> None:
    """H08_confirm_H10: 0 extra calls on PASS, drops convention FPs, keeps/replaces real bugs."""
    from blindtrial.auditors.hunters import run_h08_confirm_h10

    pairs = materialize_starter_benchmark(tmp_path / "b6")
    clean_repo = pairs[0].clean_repo
    buggy_repo = pairs[0].buggy_repo
    contract = pairs[0].contract

    pass_w = json.dumps(
        {
            "action": "witness",
            "name": "pass_check",
            "failure_class": "identity_violation",
            "description": "Pass witness.",
            "code": 'import json, sys\nprint(json.dumps({"ok": 1.0}))\nsys.exit(0)\n',
        }
    )
    convict_w = json.dumps(
        {
            "action": "witness",
            "name": "blind_hit",
            "failure_class": "identity_violation",
            "description": "Blind candidate conviction.",
            "code": 'import json, sys\nprint(json.dumps({"gap": 1.0}))\nsys.exit(42)\n',
        }
    )
    replace_w = json.dumps(
        {
            "action": "witness",
            "name": "clean_refined_witness",
            "failure_class": "formula_or_lag",
            "description": "Refined container witness.",
            "code": 'import json, sys\nprint(json.dumps({"diff": 2.5}))\nsys.exit(42)\n',
        }
    )
    stop_j = json.dumps({"action": "stop", "reason": "clean"})

    # 1. Stage 1 PASS -> zero Stage 2 calls (exactly 2 scripted responses consumed)
    c_pass = ScriptedModelClient([pass_w, stop_j])
    out_pass = run_h08_confirm_h10(
        clean_repo,
        contract,
        c_pass,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert out_pass.status == VerdictStatus.PASS
    assert len(c_pass.prompts) == 2

    # 2. Stage 1 false alarm -> Stage 2 reject_false_alarm -> downgraded to PASS
    c_rej = ScriptedModelClient(
        [convict_w, json.dumps({"action": "reject_false_alarm", "reason": "unstated convention"})]
    )
    out_rej = run_h08_confirm_h10(
        clean_repo,
        contract,
        c_rej,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert out_rej.status == VerdictStatus.PASS
    assert out_rej.convicting_verdict is None
    assert "Rejected H08 convention false alarm" in out_rej.reason

    # 3. Stage 1 genuine hit -> Stage 2 confirm -> preserves original container witness
    c_conf = ScriptedModelClient(
        [convict_w, json.dumps({"action": "confirm", "reason": "real bug at run.py"})]
    )
    out_conf = run_h08_confirm_h10(
        buggy_repo,
        contract,
        c_conf,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert out_conf.status == VerdictStatus.CONVICT
    assert out_conf.convicting_witness is not None
    assert out_conf.convicting_witness.name == "blind_hit"

    # 4. Stage 1 hit -> Stage 2 supplies cleaner container-verified replacement witness
    c_rep = ScriptedModelClient([convict_w, replace_w])
    out_rep = run_h08_confirm_h10(
        buggy_repo,
        contract,
        c_rep,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert out_rep.status == VerdictStatus.CONVICT
    assert out_rep.convicting_witness is not None
    assert out_rep.convicting_witness.name == "clean_refined_witness"
    assert out_rep.convicting_verdict is not None
    assert out_rep.convicting_verdict.metrics["diff"] == pytest.approx(2.5)


def test_v09_hunters_prompts_cached_card_reuse_and_fail_loud_confirm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v0.9.0: tail stderr, micro-convention guard, cached card, fail-loud confirm."""
    from blindtrial.auditors import hunters
    from blindtrial.auditors.hunters import _select_system_prompt, run_h08_confirm_h10

    p_v09 = _select_system_prompt("v0.9")
    assert "p.stderr.strip()[-400:]" in p_v09
    assert "p.stderr.strip()[:300]" not in p_v09
    assert "95.52" not in p_v09
    assert "negative ECE" not in p_v09
    assert "UNSPECIFIED NUMERICAL MICRO-CONVENTIONS" in p_v09
    assert "NEVER use Python `assert`" in p_v09
    assert "EMPIRICAL GROUND-TRUTH GUARD" in hunters._CONFIRM_SYSTEM_PROMPT_V09
    for sighted_tok in ("Gini", "Huber", "ECE"):
        assert sighted_tok not in hunters._CONFIRM_SYSTEM_PROMPT_V09

    pairs = materialize_starter_benchmark(tmp_path / "b6")
    buggy_repo = pairs[0].buggy_repo
    contract = pairs[0].contract

    # Spy on _collect_blackbox_card to prove Stage 2 reuses Stage 1's cached card (1 call, not 2!)
    card_calls = 0
    orig_collect = hunters._collect_blackbox_card

    def _spy_collect(*args: object, **kwargs: object) -> tuple[str, float]:
        nonlocal card_calls
        card_calls += 1
        return orig_collect(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(hunters, "_collect_blackbox_card", _spy_collect)
    convict_w = json.dumps(
        {
            "action": "witness",
            "name": "cand_v09",
            "failure_class": "identity_violation",
            "description": "Candidate conviction.",
            "code": 'import json, sys\nprint(json.dumps({"gap": 1.0}))\nsys.exit(42)\n',
        }
    )
    c_ok = ScriptedModelClient(
        [convict_w, json.dumps({"action": "confirm", "reason": "real bug"})]
    )
    out_ok = run_h08_confirm_h10(
        buggy_repo,
        contract,
        c_ok,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.9",
    )
    assert out_ok.status == VerdictStatus.CONVICT
    assert card_calls == 1, f"Expected 1 cached card call across Stages 1+2, got {card_calls}"
    assert "EMPIRICAL GROUND-TRUTH GUARD" in c_ok.prompts[1][0]

    # Fail-loud under v0.9 when Stage-2 confirmation turns exhaust with malformed JSON
    c_bad_v09 = ScriptedModelClient([convict_w, "not-json", "still-not-json"])
    out_err = run_h08_confirm_h10(
        buggy_repo,
        contract,
        c_bad_v09,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.9",
    )
    assert out_err.status == VerdictStatus.ERROR
    assert "Confirmation stage exhausted without valid action" in out_err.reason

    # Zero-nesting: v0.8 preserves prior fallback to Stage-1 CONVICT on exhausted confirm
    c_bad_v08 = ScriptedModelClient([convict_w, "not-json", "still-not-json"])
    out_v08 = run_h08_confirm_h10(
        buggy_repo,
        contract,
        c_bad_v08,
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v0.8",
    )
    assert out_v08.status == VerdictStatus.CONVICT
