#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL SINDy Run 3 `core.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse, csv, json, os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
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
    states = np.asarray(st, dtype=np.float64)
    targets = np.asarray(dt, dtype=np.float64)
    lib = core.build_polynomial_library(states, ("x", "y", "z"), degree=2)
    res = core.sequential_thresholded_least_squares(lib.values, targets, threshold=0.1, max_iterations=10)
    # Reference Lorenz coefficients with slight perturbation on one target term to test max_abs_coeff_error
    ref_expected = {
        "dx": {"x": -10.0, "y": 10.0},
        "dy": {"x": 27.0, "y": -1.0, "xz": -1.0},  # differs by 1.0 on dy_x so max vs mean differs clearly
        "dz": {"z": -8.0 / 3.0, "xy": 1.0},
    }
    metrics = core.coefficient_metrics(
        lib.feature_names, ("dx", "dy", "dz"), res.coefficients, ref_expected, zero_tolerance=1e-4
    )
    out = {
        "max_abs_coeff_error": float(metrics["max_abs_coeff_error"]),
        "support_exact": 1.0 if metrics["support_exact"] else 0.0,
        "iterations": float(res.iterations),
        "coef_dy_x": float(res.coefficients[lib.feature_names.index("x"), 1]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
