#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Bozorgasl & Chen (2024) `KAN.py`."""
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

# Stub unused torchvision import at top of upstream KAN.py
_tv = types.ModuleType("torchvision")
_tvt = types.ModuleType("torchvision.transforms")
sys.modules.setdefault("torchvision", _tv)
sys.modules.setdefault("torchvision.transforms", _tvt)

import KAN  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append([float(row["x0"]), float(row["x1"]), float(row["x2"]), float(row["x3"])])

    torch.manual_seed(args.seed + 11)
    layer = KAN.KANLinear(4, 3, wavelet_type="mexican_hat")
    # Warm up running stats on fixed calibration batch, then freeze in eval() mode
    calib = torch.linspace(-1.0, 1.0, 48).reshape(12, 4)
    layer.train()
    with torch.no_grad():
        _ = layer(calib)
    layer.eval()

    x = torch.tensor(rows, dtype=torch.float32)
    with torch.no_grad():
        y = layer(x)

    out = {
        "row0_out0": float(y[0, 0].item()),
        "row0_out1": float(y[0, 1].item()),
        "row0_norm": float(y[0].norm().item()),
        "mean_output": float(y.mean().item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
