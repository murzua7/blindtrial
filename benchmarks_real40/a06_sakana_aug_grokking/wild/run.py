#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI Data-Augmentation Grokking `experiment.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse, csv, json, random
from pathlib import Path
import os, sys, types
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch
torch.set_num_threads(1)
_ein = types.ModuleType("einops")
def _repeat(t, pat, **kw):
    b = kw.get("b", 1)
    return t.unsqueeze(0).expand(b, -1)
def _rearrange(t, pat):
    return t.transpose(0, 1).contiguous()
_ein.repeat = _repeat
_ein.rearrange = _rearrange
sys.modules["einops"] = _ein
_saved_argv = list(sys.argv)
sys.argv = ["experiment.py"]
import experiment  # noqa: E402
sys.argv = _saved_argv



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train_sizes = []
    val_sizes = []
    union_sizes = []
    total_pairs_l = []
    correct_sub = 0
    total_sub = 0
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            p = max(3, int(float(row["prime"])))
            ft = min(0.9, max(0.1, float(row["frac_train"])))
            random.seed(args.seed + p)
            ds = experiment.ModSubtractDataset(p=p, frac_train=ft)
            tr = set(ds.train_pairs)
            va = set(ds.val_pairs)
            train_sizes.append(float(len(ds.train_pairs)))
            val_sizes.append(float(len(ds.val_pairs)))
            union_sizes.append(float(len(tr | va)))
            total_pairs_l.append(float(p * p))
            for idx in ds.val_pairs[: min(10, len(ds.val_pairs))]:
                a = ds.ordered_group_elements1[idx // len(ds.group_elements2)]
                b = ds.ordered_group_elements2[idx % len(ds.group_elements2)]
                if ds.fetch_output(a, b) == (a - b) % p:
                    correct_sub += 1
                total_sub += 1

    out = {
        "mean_train_size": float(sum(train_sizes) / max(1, len(train_sizes))),
        "mean_val_size": float(sum(val_sizes) / max(1, len(val_sizes))),
        "mean_union_size": float(sum(union_sizes) / max(1, len(union_sizes))),
        "mean_total_grid": float(sum(total_pairs_l) / max(1, len(total_pairs_l))),
        "modular_sub_accuracy": float(correct_sub / max(1, total_sub)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
