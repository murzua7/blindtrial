#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL SINDy Run 1 `core.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse, csv, json, os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax.numpy as jnp
import numpy as np
import core  # noqa: E402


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
    states = jnp.asarray(st, dtype=jnp.float64)
    targets = jnp.asarray(dt, dtype=jnp.float64)
    exps = core.monomial_exponents(3, 2)
    theta = core.build_polynomial_library(states, exps)
    res = core.sequential_thresholded_least_squares(theta, targets, ("x", "y", "z"), exps, threshold=0.1, max_iterations=10)
    c = np.asarray(res.coefficients, dtype=float)  # (10, 3)
    pred = np.asarray(theta, dtype=float) @ c
    y_np = np.asarray(targets, dtype=float)
    ss_res = float(np.sum((y_np - pred) ** 2))
    ss_tot = float(np.sum((y_np - np.mean(y_np, axis=0)) ** 2))
    out = {
        "fit_r2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
        "coef_dx_x": float(c[1, 0]),
        "coef_dx_y": float(c[2, 0]),
        "coef_dy_x": float(c[1, 1]),
        "coef_dy_y": float(c[2, 1]),
        "coef_dy_xz": float(c[6, 1]),
        "coef_dz_z": float(c[3, 2]),
        "coef_dz_xy": float(c[5, 2]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
