#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI DualScale Diffusion `experiment.py`."""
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

    torch.manual_seed(args.seed + 5)
    model = experiment.MLPDenoiser(embedding_dim=16, hidden_dim=32, hidden_layers=1)
    model.eval()
    sched = experiment.NoiseScheduler(num_timesteps=50)
    x = torch.tensor(xs, dtype=torch.float32)
    t = torch.tensor(ts, dtype=torch.long)
    e = torch.tensor(eps, dtype=torch.float32)
    with torch.no_grad():
        out_pred, weights = model(x, t)
        x1e = model.input_mlp1(x[:, 0])
        x2e = model.input_mlp2(x[:, 1])
        te = model.time_mlp(t)
        g_out = model.global_network(torch.cat([x1e, x2e, te], dim=-1))
        xu = model.upscale(x)
        l_out = model.local_network(torch.cat([model.input_mlp1(xu[:, 0]), model.input_mlp2(xu[:, 1]), te], dim=-1))
        xt = sched.add_noise(x, e, t)
        x0_rec = sched.reconstruct_x0(xt, t, e)

    out = {
        "mean_pred": float(out_pred.mean().item()),
        "mean_global_out": float(g_out.mean().item()),
        "mean_local_out": float(l_out.mean().item()),
        "mean_w0": float(weights[:, 0].mean().item()),
        "mean_w1": float(weights[:, 1].mean().item()),
        "first_x0_rec": float(x0_rec[0, 0].item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
