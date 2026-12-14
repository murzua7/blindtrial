#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI Multi-Style GPT `experiment.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
torch.set_num_threads(1)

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

    toks = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            toks.append(int(float(row["token_id"])) % 32)

    torch.manual_seed(args.seed + 31)
    cfg = experiment.GPTConfig(
        block_size=max(32, len(toks) + 2),
        vocab_size=32,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        bias=True,
        n_styles=3,
        style_embd_dim=8,
    )
    model = experiment.GPT(cfg)
    model.eval()
    idx = torch.tensor([toks], dtype=torch.long)
    with torch.no_grad():
        model.transformer.wte.weight.mul_(25.0)
        model.transformer.h[0].attn.c_attn.weight.mul_(15.0)
        model.transformer.h[0].attn.c_proj.weight.mul_(15.0)
        tok_e = model.transformer.wte(idx)
        attn_y = model.transformer.h[0].attn(tok_e)
        logits, _, style_logits = model(idx, targets=idx)

    out = {
        "attn_pos0_mean": float(attn_y[0, 0].mean().item()),
        "attn_pos0_dim0": float(attn_y[0, 0, 0].item()),
        "gpt_pos0_mean": float(logits[0, 0].mean().item()),
        "gpt_pos0_logit0": float(logits[0, 0, 0].item()),
        "style_logit_mean": float(style_logits.mean().item()),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
