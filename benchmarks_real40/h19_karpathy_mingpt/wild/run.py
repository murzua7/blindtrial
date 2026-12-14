#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Karpathy `mingpt/model.py` + `utils.py`."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
torch.set_num_threads(1)

sys.path.insert(0, str(Path(__file__).parent))
from mingpt.model import Block  # noqa: E402
from mingpt.utils import CfgNode as CN  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    toks = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            toks.append(int(float(row["token_id"])) % 16)

    torch.manual_seed(args.seed + 7)
    cfg = CN(n_embd=16, n_head=2, block_size=max(32, len(toks) + 2), attn_pdrop=0.0, resid_pdrop=0.0)
    emb = torch.nn.Embedding(16, 16)
    block = Block(cfg)
    block.eval()

    idx = torch.tensor([toks], dtype=torch.long)
    with torch.no_grad():
        y = block(emb(idx))
    out = {
        "pos0_mean": float(y[0, 0].mean().item()),
        "pos0_dim0": float(y[0, 0, 0].item()),
        "pos0_norm": float(y[0, 0].norm().item()),
        "last_mean": float(y[0, -1].mean().item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
