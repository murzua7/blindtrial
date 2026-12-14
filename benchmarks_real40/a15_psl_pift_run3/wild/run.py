#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PIFT Run 3 `example1.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse, csv, json, os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import example1  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs, betas = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append(float(row["x"]))
            betas.append(float(row["beta"]))

    beta = float(np.mean(betas)) if betas else 100.0
    stats = example1.exact_gaussian_statistics(basis_size=9, beta=beta, quadrature_points=32, grid_size=len(xs))
    mean_field = stats["mean_field"]
    out = {
        "mean_field_0": float(mean_field[0]),
        "mean_field_mid": float(mean_field[len(mean_field) // 2]),
        "mean_field_1": float(mean_field[-1]),
        "mean_std_field": float(np.mean(stats["std_field"])),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
