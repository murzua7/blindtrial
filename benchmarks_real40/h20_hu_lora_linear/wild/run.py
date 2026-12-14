#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Microsoft LoRA (ICLR 2022) `layers.py`."""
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

import layers  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append([float(row["x0"]), float(row["x1"]), float(row["x2"]), float(row["x3"])])

    torch.manual_seed(args.seed + 3)
    lin = layers.Linear(4, 3, r=2, lora_alpha=8, lora_dropout=0.0, merge_weights=True)
    with torch.no_grad():
        lin.lora_B.normal_(0.0, 0.5)
    x = torch.tensor(xs, dtype=torch.float32)

    lin.train(True)
    with torch.no_grad():
        y_train = lin(x)
    lin.eval()
    with torch.no_grad():
        y_eval = lin(x)
    lin.train(True)
    with torch.no_grad():
        y_unmerged = lin(x)

    out = {
        "train_out_mean": float(y_train.mean().item()),
        "train_out_0": float(y_train[0, 0].item()),
        "eval_out_mean": float(y_eval.mean().item()),
        "eval_out_0": float(y_eval[0, 0].item()),
        "unmerged_out_mean": float(y_unmerged.mean().item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
