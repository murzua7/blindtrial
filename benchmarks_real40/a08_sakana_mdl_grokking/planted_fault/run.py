#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Sakana AI MDL-Grokking `experiment.py`."""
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

    thresholds = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            thresholds.append(float(row["threshold"]))

    torch.manual_seed(args.seed + 29)
    model = experiment.Transformer(num_layers=1, dim_model=16, num_heads=2, vocab_size=12, output_size=10, seq_len=6)
    with torch.no_grad():
        for p in model.parameters():
            p.uniform_(-0.15, 0.15)
    total_params = sum(p.numel() for p in model.parameters())
    mdls = [float(experiment.estimate_mdl(model, threshold=th)) for th in thresholds]
    out = {
        "mean_mdl": float(sum(mdls) / max(1, len(mdls))),
        "first_mdl": float(mdls[0]) if mdls else 0.0,
        "last_mdl": float(mdls[-1]) if mdls else 0.0,
        "total_params": float(total_params),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
