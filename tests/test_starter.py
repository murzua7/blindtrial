"""Unit tests for the 6-pipeline Building Bank (`starter.py`): realism and zero unread columns."""

from __future__ import annotations

import csv
from pathlib import Path

from blindtrial.benchmark.starter import materialize_starter_benchmark
from blindtrial.semantic_faults import verify_silent_fault


def test_starter_building_6_consumes_every_csv_column_and_passes_silent_fault_gate(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6", calibrated_null_guard=True)
    assert len(pairs) == 3
    for pair in pairs:
        assert len(pair.contract.disambiguated_rules) >= 1
        for repo in (pair.clean_repo, pair.buggy_repo):
            with (repo / "data.csv").open("r", encoding="utf-8") as fh:
                header = next(csv.reader(fh))
            src = (repo / "run.py").read_text(encoding="utf-8")
            missing = [c for c in header if c not in src]
            assert missing == [], f"Unused column(s) in {repo.name}: {missing}"
        chk = verify_silent_fault(pair.fault_case)
        assert chk.is_valid_silent_fault is True, chk.detail
