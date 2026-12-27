"""Unit and self-test suite for blindtrial.static_detectors (pure Python stdlib)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from blindtrial.static_detectors import (
    CLEAN_DETECTOR_IDS,
    GOLD_DETECTOR_IDS,
    list_detectors,
    load_detector_module,
    scan_repository,
    scan_source,
)

ALLOWED_STDLIB = frozenset(
    {
        "ast",
        "re",
        "math",
        "tokenize",
        "io",
        "collections",
        "itertools",
        "functools",
        "typing",
        "dataclasses",
        "pathlib",
        "string",
        "operator",
        "fractions",
        "decimal",
        "statistics",
        "bisect",
        "heapq",
        "__future__",
    }
)


def test_registry_tiers_and_validation() -> None:
    assert len(GOLD_DETECTOR_IDS) == 18
    assert len(CLEAN_DETECTOR_IDS) == 80
    assert set(GOLD_DETECTOR_IDS).issubset(set(CLEAN_DETECTOR_IDS))
    assert list_detectors("gold") == GOLD_DETECTOR_IDS
    assert list_detectors("clean") == CLEAN_DETECTOR_IDS
    with pytest.raises(ValueError, match="Unknown static detector tier"):
        list_detectors("invalid_tier")


def test_all_rules_are_pure_stdlib_only() -> None:
    for did in CLEAN_DETECTOR_IDS:
        mod = load_detector_module(did)
        src = Path(mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in ALLOWED_STDLIB, f"{did} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] in ALLOWED_STDLIB, f"{did} imports {node.module}"


@pytest.mark.parametrize("detector_id", CLEAN_DETECTOR_IDS)
def test_detector_embedded_self_tests_and_syntax_resilience(detector_id: str) -> None:
    mod = load_detector_module(detector_id)
    positives = list(mod.SELF_TEST_POSITIVES)
    negatives = list(mod.SELF_TEST_NEGATIVES)
    assert len(positives) >= 1
    assert len(negatives) >= 1
    for idx, snip in enumerate(positives):
        hits = mod.detect(snip, f"pos_{idx}.py")
        assert len(hits) >= 1, f"{detector_id} missed positive_{idx}"
        assert all(isinstance(h.get("line"), int) for h in hits)
    for idx, snip in enumerate(negatives):
        hits = mod.detect(snip, f"neg_{idx}.py")
        assert hits == [], f"{detector_id} false-positive on negative_{idx}: {hits}"
    assert mod.detect("def broken(:\n    pass\n", "broken.py") == []


def test_scan_source_and_scan_repository_end_to_end(tmp_path: Path) -> None:
    buggy = (
        "import numpy as np\n"
        "def corr(pred, true):\n"
        "    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)\n"
        "    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))\n"
        "    return (u / d).mean(-1)\n"
    )
    clean = "def add(a: int, b: int) -> int:\n    return a + b\n"
    (tmp_path / "metrics.py").write_text(buggy, encoding="utf-8")
    (tmp_path / "clean.py").write_text(clean, encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_metrics.py").write_text(buggy, encoding="utf-8")

    src_hits = scan_source(buggy, "metrics.py", tier="gold")
    assert any(h.detector_id == "d01_pearson_corr_sum_of_product_of_squares" for h in src_hits)

    repo_hits = scan_repository(tmp_path, tier="gold", include_tests=False)
    assert any(h.rel_path == "metrics.py" for h in repo_hits)
    assert all(not h.rel_path.startswith("tests/") for h in repo_hits)

    repo_hits_with_tests = scan_repository(tmp_path, tier="gold", include_tests=True)
    assert any(h.rel_path == "tests/test_metrics.py" for h in repo_hits_with_tests)
