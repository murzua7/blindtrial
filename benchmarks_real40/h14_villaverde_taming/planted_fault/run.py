#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Fernandez-Villaverde et al. `stochastic_growth_pytorch.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import json
import sys
import types
from pathlib import Path

import torch
torch.set_num_threads(1)

# Stub unused CLI parser imported at top of upstream script
sys.modules.setdefault("jsonargparse", types.ModuleType("jsonargparse"))

import stochastic_growth_pytorch as sgp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ks, zs = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ks.append(float(row["k"]))
            zs.append(float(row["z"]))

    k_grid = torch.linspace(0.7, 1.4, 15, dtype=torch.float64)
    z_grid = torch.linspace(-0.1, 0.1, 11, dtype=torch.float64)
    # Bilinear exact function f(k, z) = 2.0 * k + 5.0 * z + 1.0
    kk, zz = torch.meshgrid(k_grid, z_grid, indexing="ij")
    vals = 2.0 * kk + 5.0 * zz + 1.0
    interp = sgp.RegularGridInterpolator((k_grid, z_grid), vals)

    xi = torch.tensor(list(zip(ks, zs)), dtype=torch.float64)
    with torch.no_grad():
        pred = interp(xi).squeeze(-1)
    out = {
        "mean_pred": float(pred.mean().item()),
        "first_pred": float(pred[0].item()),
        "last_pred": float(pred[-1].item()),
        "std_pred": float(pred.std().item()) if pred.numel() > 1 else 0.0,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
