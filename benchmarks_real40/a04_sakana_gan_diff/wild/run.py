#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI GAN-Diffusion `discriminator.py` + `experiment.py`."""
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

import discriminator  # noqa: E402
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

    torch.manual_seed(args.seed + 13)
    disc = discriminator.Discriminator(input_dim=2, hidden_dim=32, hidden_layers=2)
    disc.eval()
    sched = experiment.NoiseScheduler(num_timesteps=50)
    x = torch.tensor(xs, dtype=torch.float32)
    t = torch.tensor(ts, dtype=torch.long)
    e = torch.tensor(eps, dtype=torch.float32)
    with torch.no_grad():
        s0 = disc(x)
        xt = sched.add_noise(x, e, t)
        rec = sched.reconstruct_x0(xt, t, e)

    out = {
        "mean_disc_score": float(s0.mean().item()),
        "first_disc_score": float(s0[0, 0].item()),
        "std_disc_score": float(s0.std().item()) if s0.numel() > 1 else 0.0,
        "first_x0_rec": float(rec[0, 0].item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
