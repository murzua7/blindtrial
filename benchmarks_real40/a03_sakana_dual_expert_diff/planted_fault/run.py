#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI Dual-Expert Diffusion `experiment.py`."""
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

    xs, ts = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append([float(row["x0"]), float(row["x1"])])
            ts.append(int(float(row["timestep"])) % 50)

    torch.manual_seed(args.seed + 9)
    model = experiment.MLPDenoiser(embedding_dim=16, hidden_dim=32, hidden_layers=1)
    # Give expert2 and gating network distinct nonzero biases so convex blend error is clearly visible
    with torch.no_grad():
        model.expert2[-1].bias.fill_(1.5)
        model.gating_network[-2].bias.fill_(1.2)
    model.eval()
    x = torch.tensor(xs, dtype=torch.float32)
    t = torch.tensor(ts, dtype=torch.long)
    with torch.no_grad():
        pred = model(x, t)
        emb = torch.cat([model.input_mlp1(x[:, 0]), model.input_mlp2(x[:, 1]), model.time_mlp(t)], dim=-1)
        g = model.gating_network(emb)
        e1 = model.expert1(emb)
        e2 = model.expert2(emb)

    out = {
        "mean_pred": float(pred.mean().item()),
        "first_pred_0": float(pred[0, 0].item()),
        "first_gate": float(g[0, 0].item()),
        "first_expert1_0": float(e1[0, 0].item()),
        "first_expert2_0": float(e2[0, 0].item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
