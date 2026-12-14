#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Smart-Agri-DIAG `basic_multi_task_metric.py`."""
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

import basic_multi_task_metric as mtm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ih, im, logits, yc, zh, zt = [], [], [], [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ih.append(float(row["img_hat"]))
            im.append(float(row["img"]))
            logits.append([float(row["logit0"]), float(row["logit1"]), float(row["logit2"])])
            yc.append(int(float(row["y_class"])))
            zh.append(float(row["z_hat"]))
            zt.append(float(row["z_true"]))

    loss_fn = mtm.ReconstructionBrixColorLoss(alpha=2.0, beta=0.5)
    total = loss_fn(
        torch.tensor(ih, dtype=torch.float32),
        torch.tensor(im, dtype=torch.float32),
        torch.tensor(logits, dtype=torch.float32),
        torch.tensor(yc, dtype=torch.long),
        torch.tensor(zh, dtype=torch.float32),
        torch.tensor(zt, dtype=torch.float32),
    )
    out = {
        "total_loss": float(total.item()),
        "ae_loss": float(loss_fn.loss_ae_log[-1]),
        "color_loss": float(loss_fn.loss_color_log[-1]),
        "brix_loss": float(loss_fn.loss_brix_log[-1]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
