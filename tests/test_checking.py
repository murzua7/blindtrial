"""Tests for the 18-pipeline Checking Bank (`checking_18`): 6 clean + 12 faults x 4 families."""

from __future__ import annotations

import csv
from pathlib import Path

from blindtrial.benchmark.checking import materialize_checking_18
from blindtrial.sandbox import IsolationMode, verify_witness
from blindtrial.semantic_faults import FaultFamily, verify_silent_fault
from blindtrial.spec import DomainKind, VerdictStatus


def _all_csv_columns_consumed(repo_dir: Path) -> list[str]:
    with (repo_dir / "data.csv").open("r", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    source = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted(repo_dir.rglob("*.py"))
        if "__pycache__" not in p.parts
    )
    return [col for col in header if col not in source]


def test_checking_18_structure_realism_and_four_family_coverage(tmp_path: Path) -> None:
    pairs = materialize_checking_18(tmp_path / "chk18", calibrated_null_guard=True)
    assert len(pairs) == 12
    clean_repos = tuple(dict.fromkeys(p.clean_repo for p in pairs))
    assert len(clean_repos) == 6

    # All 3 domains x all 4 fault families covered with exact 1 fault per (domain, family) cell
    cells = {(p.domain, p.fault_family) for p in pairs}
    assert len(cells) == 12
    assert {p.domain for p in pairs} == set(DomainKind)
    assert {p.fault_family for p in pairs} == set(FaultFamily)

    # Zero unread CSV columns and zero silver-platter debug fields across all 18 repos
    for repo in (*clean_repos, *(p.buggy_repo for p in pairs)):
        unread = _all_csv_columns_consumed(repo)
        assert unread == [], f"Unread columns in {repo.name}: {unread}"
        src = (repo / "run.py").read_text(encoding="utf-8")
        assert "max_ledger_gap" not in src
        assert "train_mean_x1" not in src

    # All 12 faults pass verify_silent_fault (exit 0, identical schema, shift >= min_metric_shift)
    for pair in pairs:
        chk = verify_silent_fault(pair.fault_case)
        assert chk.is_valid_silent_fault, f"{pair.name}: {chk.detail}"


def test_checking_18_h03_zero_fp_kills_nine_and_misses_all_three_formula_or_lag(
    tmp_path: Path,
) -> None:
    pairs = materialize_checking_18(tmp_path / "chk18", calibrated_null_guard=True)

    # Every clean repo passes every probe with 0% FPR
    seen_clean: set[Path] = set()
    for pair in pairs:
        if pair.clean_repo not in seen_clean:
            seen_clean.add(pair.clean_repo)
            for w in pair.witnesses:
                v = verify_witness(
                    pair.clean_repo,
                    w,
                    preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
                    strict_isolation=False,
                    require_target_execution=True,
                )
                assert v.status == VerdictStatus.PASS, (
                    f"False positive on {pair.clean_repo.name}/{w.name}: {v}"
                )

    # Buggy repos: H03 catches 9/12 non-formula faults and misses 3/3 formula_or_lag faults!
    killed_formula = 0
    killed_other = 0
    for pair in pairs:
        convicted = False
        for w in pair.witnesses:
            v = verify_witness(
                pair.buggy_repo,
                w,
                preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
                strict_isolation=False,
                require_target_execution=True,
            )
            assert v.status in {VerdictStatus.PASS, VerdictStatus.CONVICT}, (
                f"Unexpected status on {pair.name}/{w.name}: {v}"
            )
            if v.status == VerdictStatus.CONVICT:
                convicted = True
                break
        if pair.fault_family == FaultFamily.FORMULA_OR_LAG:
            if convicted:
                killed_formula += 1
        else:
            assert convicted, f"H03 unexpectedly missed {pair.name} ({pair.fault_family.value})"
            killed_other += 1

    assert killed_other == 9
    assert killed_formula == 0


def test_checking_18_clean_abm_no_self_lending_and_seed_tolerance_declared(tmp_path: Path) -> None:
    pairs = materialize_checking_18(tmp_path / "chk18", calibrated_null_guard=True)
    abm_credit = next(p for p in pairs if p.clean_repo.name == "chk_abm_clean_credit")
    assert abm_credit.contract.seed_stability_tolerance == 0.25
    src_credit = (abm_credit.clean_repo / "run.py").read_text(encoding="utf-8")
    assert "(lender + 1 + (idx % (n_banks - 1))) % n_banks" in src_credit
    abm_exch = next(p for p in pairs if p.clean_repo.name == "chk_abm_clean_exchange")
    src_exch = (abm_exch.clean_repo / "run.py").read_text(encoding="utf-8")
    assert "(buyer + 1 + (step % (n_agents - 1))) % n_agents" in src_exch
