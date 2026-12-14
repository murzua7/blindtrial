#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI Weight-Init Grokking `experiment.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse, csv, json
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

    dims = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            d = max(4, int(float(row["dim_model"])))
            dims.append((d // 2) * 2)

    max_abs_w = []
    std_w = []
    for idx, dm in enumerate(dims):
        torch.manual_seed(args.seed + 100 + idx)
        m = experiment.Transformer(num_layers=1, dim_model=dm, num_heads=2, vocab_size=12, output_size=10, seq_len=5)
        ws = [
            mod.weight.detach().reshape(-1)
            for mod in m.modules()
            if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding))
        ]
        all_w = torch.cat(ws)
        max_abs_w.append(float(all_w.abs().max().item()))
        std_w.append(float(all_w.std().item()))

    out = {
        "max_abs_init_weight": float(max(max_abs_w)) if max_abs_w else 0.0,
        "mean_init_std": float(sum(std_w) / max(1, len(std_w))),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
