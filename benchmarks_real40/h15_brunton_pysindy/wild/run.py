#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PySINDy `stlsq.py` + `base.py`."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

# Provide minimal typing/AxesArray stubs for parent pysindy package so verbatim base.py & stlsq.py import cleanly
_ps = types.ModuleType("pysindy")
_ps.__path__ = [str(Path(__file__).parent / "pysindy")]
_pst = types.ModuleType("pysindy._typing")
_pst.Float2D = np.ndarray
_pst.FloatDType = Any
_psu = types.ModuleType("pysindy.utils")
_psu.AxesArray = np.ndarray
sys.modules["pysindy"] = _ps
sys.modules["pysindy._typing"] = _pst
sys.modules["pysindy.utils"] = _psu
sys.path.insert(0, str(Path(__file__).parent))

from pysindy.optimizers.stlsq import STLSQ  # noqa: E402


def _poly2(states: np.ndarray) -> np.ndarray:
    x, y, z = states[:, 0], states[:, 1], states[:, 2]
    return np.column_stack([np.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    st, dt = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            st.append([float(row["x"]), float(row["y"]), float(row["z"])])
            dt.append([float(row["dx"]), float(row["dy"]), float(row["dz"])])
    X = _poly2(np.asarray(st, dtype=float))
    Y = np.asarray(dt, dtype=float)
    opt = STLSQ(threshold=0.1, alpha=1e-6, max_iter=20, unbias=True)
    opt.fit(X, Y)
    coef = np.asarray(opt.coef_, dtype=float)  # shape (3, 10)
    pred = X @ coef.T
    ss_res = float(np.sum((Y - pred) ** 2))
    ss_tot = float(np.sum((Y - np.mean(Y, axis=0)) ** 2))
    out = {
        "fit_r2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
        "coef_dx_x": float(coef[0, 1]),
        "coef_dx_y": float(coef[0, 2]),
        "coef_dy_x": float(coef[1, 1]),
        "coef_dy_y": float(coef[1, 2]),
        "coef_dy_xz": float(coef[1, 6]),
        "coef_dz_z": float(coef[2, 3]),
        "coef_dz_xy": float(coef[2, 5]),
        "n_nonzero": float(np.count_nonzero(np.abs(coef) > 1e-8)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
