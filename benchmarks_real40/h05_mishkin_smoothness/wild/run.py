#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Mishkin et al. (NeurIPS 2024) `smoothness.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import ast
import csv
import json
import sys
import types
from pathlib import Path

import numpy as np

# Provide stub for unused dataset loader imported at top of upstream script
_sb = types.ModuleType("stepback")
_sbd = types.ModuleType("stepback.datasets")
_sbdm = types.ModuleType("stepback.datasets.main")
_sbdm.get_dataset = lambda *a, **k: None
sys.modules.setdefault("stepback", _sb)
sys.modules.setdefault("stepback.datasets", _sbd)
sys.modules.setdefault("stepback.datasets.main", _sbdm)


def _load_smoothness_defs():
    src_path = Path(__file__).resolve().parent / "smoothness.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    defs_only = ast.Module(
        body=[n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))],
        type_ignores=[],
    )
    ns: dict[str, object] = {"__file__": str(src_path), "__name__": "smoothness"}
    exec(compile(defs_only, str(src_path), "exec"), ns)
    mod = types.SimpleNamespace(**ns)
    return mod


smoothness = _load_smoothness_defs()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs, ys = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append([float(row["x1"]), float(row["x2"]), float(row["x3"])])
            ys.append(float(row["y"]))
    X = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    w = np.array([0.4, -0.3, 0.2], dtype=float)
    loss = float(smoothness.logistic_loss(w, X, y))
    grad = np.asarray(smoothness.logistic_grad(w, X, y), dtype=float)
    hess = np.asarray(smoothness.logistic_hessian(w, X, y), dtype=float)
    out = {
        "logistic_loss": loss,
        "grad_0": float(grad[0]),
        "grad_1": float(grad[1]),
        "grad_2": float(grad[2]),
        "grad_norm": float(np.linalg.norm(grad)),
        "hess_trace": float(np.trace(hess)),
        "hess_00": float(hess[0, 0]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
