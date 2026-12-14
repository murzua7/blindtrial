#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Lu et al. (NeurIPS 2022) `dpm_solver_pytorch.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import json
from pathlib import Path

import torch
torch.set_num_threads(1)

import dpm_solver_pytorch as dpm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ts = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ts.append(float(row["t"]))
    t = torch.tensor(ts, dtype=torch.float64)
    ns = dpm.NoiseScheduleVP(schedule="linear", continuous_beta_0=0.1, continuous_beta_1=20.0, dtype=torch.float64)
    alpha = ns.marginal_alpha(t)
    sigma = ns.marginal_std(t)
    lam = ns.marginal_lambda(t)
    t_rec = ns.inverse_lambda(lam)
    out = {
        "first_alpha": float(alpha[0].item()),
        "first_sigma": float(sigma[0].item()),
        "mean_alpha": float(alpha.mean().item()),
        "mean_sigma": float(sigma.mean().item()),
        "mean_lambda": float(lam.mean().item()),
        "first_t_rec": float(t_rec[0].item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
