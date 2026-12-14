#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream TransferLearning `coral_pytorch.py`."""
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

import coral_pytorch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src_l, tgt_l = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            src_l.append([float(row["s0"]), float(row["s1"]), float(row["s2"]), float(row["s3"])])
            tgt_l.append([float(row["t0"]), float(row["t1"]), float(row["t2"]), float(row["t3"])])

    s = torch.tensor(src_l, dtype=torch.float64)
    t = torch.tensor(tgt_l, dtype=torch.float64)
    loss_st = float(coral_pytorch.CORAL_loss(s, t).item())
    loss_ts = float(coral_pytorch.CORAL_loss(t, s).item())
    loss_ss = float(coral_pytorch.CORAL_loss(s, s).item())
    loss_shift = float(coral_pytorch.CORAL_loss(s + 5.0, t - 3.0).item())
    out = {
        "coral_loss": loss_st,
        "coral_reverse": loss_ts,
        "coral_self": loss_ss,
        "coral_mean_shifted": loss_shift,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
