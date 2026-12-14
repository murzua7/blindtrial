"""End-to-end integration tests for the 6-pipeline cross-domain starter benchmark and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from blindtrial.benchmark.starter import materialize_starter_benchmark
from blindtrial.cli import main as cli_main
from blindtrial.probes import TabularTargetSpec, build_label_permutation_witness
from blindtrial.sandbox import CONVICT_EXIT_CODE, IsolationMode, verify_witness
from blindtrial.semantic_faults import verify_silent_fault
from blindtrial.spec import VerdictStatus


def test_starter_benchmark_all_six_pipelines_end_to_end(tmp_path: Path) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")
    assert len(pairs) == 3

    for pair in pairs:
        # 1. Confirm each buggy twin is genuinely SILENT (exit 0) and shifts output!
        fault_check = verify_silent_fault(pair.fault_case)
        assert fault_check.is_valid_silent_fault is True, fault_check.detail

        # 2. Confirm every CLEAN pipeline passes ALL witnesses with zero false positives!
        for w in pair.witnesses:
            clean_v = verify_witness(
                pair.clean_repo,
                w,
                preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
                strict_isolation=False,
            )
            assert clean_v.status == VerdictStatus.PASS, (
                f"False positive on clean {pair.name} / {w.name}: {clean_v}"
            )
            assert clean_v.reproducible_double_replay is True

        # 3. Confirm every BUGGY pipeline is deterministically CONVICTED!
        buggy_statuses = [
            verify_witness(
                pair.buggy_repo,
                w,
                preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
                strict_isolation=False,
            ).status
            for w in pair.witnesses
        ]
        assert VerdictStatus.CONVICT in buggy_statuses, (
            f"Missed silent bug on {pair.name}: {buggy_statuses}"
        )


def test_abm_onesided_bug_survives_label_shuffle_proving_need_for_identity_witness(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "bench")
    abm_pair = pairs[2]
    assert abm_pair.name == "abm_onesided_posting"

    # Negative-control shuffle on demand_index does NOT expose one-sided ledger posting
    # (volume stays positive on shuffled demand, so an identity witness is strictly required).
    shuffle_w = build_label_permutation_witness(
        abm_pair.contract,
        TabularTargetSpec(
            "run.py", "data.csv", target_col="demand_index", feature_cols=("demand_index",)
        ),
        null_ceiling=1e9,
        use_abs=True,
    )
    shuffle_v = verify_witness(
        abm_pair.buggy_repo,
        shuffle_w,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert shuffle_v.status == VerdictStatus.PASS

    id_v = verify_witness(
        abm_pair.buggy_repo,
        abm_pair.witnesses[0],
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert id_v.status == VerdictStatus.CONVICT
    assert id_v.metrics["balance_gap"] > 1.0


def test_cli_demo_exits_zero_and_verify_witness_exits_42_on_buggy_repo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_demo = cli_main(["demo", "--allow-subprocess-clean"])
    assert rc_demo == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["killed"] == 3
    assert payload["total_faults"] == 3
    assert payload["clean_false_positives"] == 0
    assert payload["underpowered_warning"] is True

    # Deliberately broken red-run proof (se-principles §3): CLI MUST exit nonzero (42) on conviction
    pairs = materialize_starter_benchmark(tmp_path / "cli_bench")
    ml_pair = pairs[0]
    w_file = tmp_path / "poison_witness.py"
    w_file.write_text(ml_pair.witnesses[0].code, encoding="utf-8")

    rc_convict = cli_main(
        [
            "verify-witness",
            str(ml_pair.buggy_repo),
            str(w_file),
            "--failure-class",
            "holdout_leakage",
            "--allow-subprocess-clean",
        ]
    )
    assert rc_convict == CONVICT_EXIT_CODE
    v_payload = json.loads(capsys.readouterr().out)
    assert v_payload["status"] == "convict"
    assert v_payload["metrics"]["max_leak_diff"] > 0.0
