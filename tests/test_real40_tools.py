"""Unit tests for tools/analyze_real40.py, materialize_real40.py, and run_real40.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_tool(relpath: str, name: str) -> ModuleType:
    path = REPO_ROOT / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_analyze_real40_ci_and_manifest_invariants() -> None:
    """analyze_real40 Clopper-Pearson bounds and 40-paper manifest loader stay exact."""
    mod = _load_tool("tools/analyze_real40.py", "_test_analyze_real40")
    lo, hi = mod._ci_pct(33, 33)
    assert lo == pytest.approx(89.4, abs=0.2)
    assert hi == pytest.approx(100.0, abs=0.05)

    lo0, hi0 = mod._ci_pct(0, 33)
    assert lo0 == pytest.approx(0.0, abs=0.05)
    assert hi0 == pytest.approx(10.6, abs=0.2)

    manifest = mod._load_manifest()
    assert len(manifest) == 40
    assert sum(1 for r in manifest.values() if r["authorship"] == "human") == 20
    assert sum(1 for r in manifest.values() if r["authorship"] == "ai") == 20


def test_materialize_real40_hygiene_and_helpers(tmp_path: Path) -> None:
    """materialize_real40 has zero hardcoded sibling venvs and clean CSV/SHA helpers."""
    src = (REPO_ROOT / "tools" / "materialize_real40.py").read_text(encoding="utf-8")
    assert "macronexus/.venv" not in src
    assert "mads-jax-dev/.venv" not in src
    mod = _load_tool("tools/materialize_real40.py", "_test_materialize_real40")
    csv_p = tmp_path / "sample.csv"
    mod._write_csv(csv_p, ["a", "b"], [[1, 2.5], [3, 4.5]])
    assert csv_p.read_text(encoding="utf-8").splitlines()[0] == "a,b"
    assert len(mod._sha256_file(csv_p)) == 64


def test_run_real40_loads_40_pairs_with_deterministic_real_paper_probes() -> None:
    """run_real40 loads all 40 balanced pairs and attaches 0-LLM deterministic probes."""
    mod = _load_tool("tools/run_real40.py", "_test_run_real40")
    pairs = mod.load_real40_pairs(REPO_ROOT)
    assert len(pairs) == 40
    assert all(len(p.witnesses) >= 1 for p in pairs)
    assert all(p.witnesses[0].name.startswith("fixed_seed_determinism_") for p in pairs)
