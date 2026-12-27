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


def test_oos_false_alarm_regressions_are_suppressed() -> None:
    # 1. d18: loop-invariant remove argument and Blender RNA collection are clean
    src_loop_invariant = (
        "def prune(queue, target):\n"
        "    for edge in queue:\n"
        "        if target in queue:\n"
        "            queue.remove(target)\n"
    )
    assert scan_source(src_loop_invariant, "rrt.py", tier="gold") == []

    src_blender = (
        "import bpy\n"
        "def clear(tree):\n"
        "    for node in tree.nodes:\n"
        "        tree.nodes.remove(node)\n"
    )
    assert scan_source(src_blender, "blender.py", tier="gold") == []

    # 2. d04: chained .astype() after np.abs() preserves non-negativity
    src_abs_astype = (
        "import numpy as np\n"
        "def norm_s(S, p):\n"
        "    mag = np.abs(S).astype(float)\n"
        "    return np.sum(mag ** p, axis=0) ** (1.0 / p)\n"
    )
    assert scan_source(src_abs_astype, "audio.py", tier="gold") == []

    # 3. d13: standalone script main() guarded by __main__ is clean
    src_script_main = (
        "import torch\n"
        "def main(args):\n"
        "    torch.set_grad_enabled(False)\n"
        "    x = torch.zeros(2)\n"
        "    torch.set_grad_enabled(True)\n"
        "    return x\n"
        "if __name__ == '__main__':\n"
        "    main(None)\n"
    )
    assert scan_source(src_script_main, "train.py", tier="gold") == []

    # 4. d12: optimizer method recomputing fresh p.grad via closure() is clean
    src_fresh_grad = (
        "import torch\n"
        "class TwoStepOpt(torch.optim.Optimizer):\n"
        "    def step(self, closure=None):\n"
        "        for g in self.param_groups:\n"
        "            for p in g['params']:\n"
        "                p.grad = None\n"
        "        closure()\n"
        "        for g in self.param_groups:\n"
        "            for p in g['params']:\n"
        "                p.grad.mul_(0.5)\n"
    )
    assert scan_source(src_fresh_grad, "opt.py", tier="gold") == []

    # 5. d00: invertible scale-and-unscale conditioning and InstanceNorm are clean
    src_invertible = (
        "import torch\n"
        "class Conditioning:\n"
        "    def forward(self, x):\n"
        "        mean = x.mean(dim=-1, keepdim=True)\n"
        "        std = x.std(dim=-1, keepdim=True)\n"
        "        y = (x - mean) / (1e-5 + std)\n"
        "        return y * std + mean\n"
    )
    assert scan_source(src_invertible, "cond.py", tier="clean") == []


def test_cli_scan_subcommand_text_json_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from blindtrial.cli import main

    buggy = (
        "import numpy as np\n"
        "def corr(pred, true):\n"
        "    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)\n"
        "    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))\n"
        "    return (u / d).mean(-1)\n"
    )
    clean_file = tmp_path / "clean.py"
    clean_file.write_text("def ok(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    assert main(["scan", str(clean_file), "--fail-on-findings"]) == 0
    _ = capsys.readouterr()

    bug_file = tmp_path / "metrics.py"
    bug_file.write_text(buggy, encoding="utf-8")
    out_json = tmp_path / "scan.json"
    rc_inspect = main(["scan", str(tmp_path), "--json", "--out", str(out_json)])
    assert rc_inspect == 0
    report = json.loads(capsys.readouterr().out)
    assert report["tier"] == "gold"
    assert report["detectors_run"] == 18
    assert report["finding_count"] >= 1
    assert out_json.is_file()

    rc_gate = main(["scan", str(tmp_path), "--fail-on-findings"])
    assert rc_gate == 42

