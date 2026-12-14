"""RMI custody, look-budget cap, and sealed holdout manifest integrity tests."""

from __future__ import annotations

import csv
from pathlib import Path

from blindtrial.spec import hash_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_look_ledger_respects_per_round_and_total_checking_budget() -> None:
    ledger = REPO_ROOT / "protocol" / "look_ledger.tsv"
    assert ledger.is_file()
    with ledger.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) >= 2
    checking_rows = [r for r in rows if r["bank"] == "checking_18"]
    assert len(checking_rows) <= 8, f"Total checking looks exceeded 8: {len(checking_rows)}"
    by_round: dict[str, int] = {}
    for r in checking_rows:
        by_round[r["round"]] = by_round.get(r["round"], 0) + 1
    for rnd, cnt in by_round.items():
        assert cnt <= 2, f"Round {rnd} exceeded max 2 checking looks ({cnt})"
    # Sealed holdout must NEVER appear in look_ledger before owner Freeze sign-off
    sealed_rows = [r for r in rows if "sealed" in r["bank"].lower()]
    assert sealed_rows == []


def test_sealed_holdout_manifest_matches_files_byte_for_byte_and_stays_sealed() -> None:
    manifest = REPO_ROOT / "protocol" / "sealed_holdout_manifest.tsv"
    assert manifest.is_file()
    with manifest.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == 24  # 12 sealed repos x (data.csv + run.py)
    for r in rows:
        assert r["status"] == "SEALED"
        p = REPO_ROOT / r["relative_path"]
        assert p.is_file(), f"Missing sealed file: {p}"
        assert hash_file(p) == r["sha256"], f"Sealed holdout tamper detected in {p}"


def test_no_forbidden_sealed_or_licensed_paths_referenced_in_src() -> None:
    forbidden = ("Work/sealed", "macronexus-truth", "run10-archive-c2351e3")
    for p in (REPO_ROOT / "src").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in text, f"Forbidden path {bad!r} referenced in {p}"
