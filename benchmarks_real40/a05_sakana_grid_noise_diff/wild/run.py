#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI Grid-Noise Diffusion `experiment.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse, csv, json
from pathlib import Path
import os, sys, types
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _m in ("npeet", "npeet.entropy_estimators", "ema_pytorch", "datasets"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.modules["ema_pytorch"].EMA = object
import torch
torch.set_num_threads(1)

import experiment  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs, ts, eps = [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append([float(row["x0"]), float(row["x1"])])
            ts.append(int(float(row["timestep"])) % 50)
            eps.append([float(row["eps0"]), float(row["eps1"])])

    torch.manual_seed(args.seed + 17)
    sched = experiment.NoiseScheduler(num_timesteps=50, coarse_grid_size=4, fine_grid_size=8)
    x = torch.tensor(xs, dtype=torch.float32)
    t = torch.tensor(ts, dtype=torch.long)
    e = torch.tensor(eps, dtype=torch.float32)
    with torch.no_grad():
        adj = sched.get_grid_noise_adjustment(t, x)
        xt = sched.add_noise(x, e, t)
        x0_rec = sched.reconstruct_x0(xt, t, e)

    out = {
        "mean_grid_adj": float(adj.mean().item()),
        "first_xt_0": float(xt[0, 0].item()),
        "mean_xt_sq": float((xt ** 2).mean().item()),
        "first_x0_rec_0": float(x0_rec[0, 0].item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
