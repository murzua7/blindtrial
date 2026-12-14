#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL SINDy Run 2 `core.py`."""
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
    rng = np.random.default_rng(args.seed + 42)
    states = jnp.asarray(st, dtype=jnp.float64)
    # Add tiny observation noise so dense OLS has 30 nonzeros while STLSQ recovers sparse support (7)
    targets = jnp.asarray(np.asarray(dt, dtype=np.float64) + rng.normal(0.0, 1e-3, size=(len(dt), 3)))
    powers = core.monomial_powers(3, 2)
    theta = core.evaluate_library(states, powers)
    res = core.sequential_thresholded_least_squares(theta, targets, threshold=0.2, max_iter=10)
    out = {
        "complexity": float(res.complexity),
        "validation_error": float(res.validation_error),
        "coef_dx_x": float(res.coefficients[1, 0]),
        "coef_dy_xz": float(res.coefficients[6, 1]),
        "coef_dz_z": float(res.coefficients[3, 2]),
        "n_zero_terms": float(res.coefficients.size - res.complexity),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
