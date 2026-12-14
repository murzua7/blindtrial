#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Mody (2023) `gpt2_pico.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import gpt2_pico


def _build_params(seed: int, vocab: int = 16, ctx: int = 32, d: int = 8) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "wte": rng.normal(0.0, 0.3, size=(vocab, d)),
        "wpe": rng.normal(0.0, 0.2, size=(ctx, d)),
        "blocks": [{
            "ln_1": {"g": np.ones(d), "b": np.zeros(d)},
            "attn": {
                "c_attn": {"w": rng.normal(0.0, 0.3, size=(d, 3 * d)), "b": np.zeros(3 * d)},
                "c_proj": {"w": rng.normal(0.0, 0.3, size=(d, d)), "b": np.zeros(d)},
            },
            "ln_2": {"g": np.ones(d), "b": np.zeros(d)},
            "mlp": {
                "c_fc": {"w": rng.normal(0.0, 0.3, size=(d, 4 * d)), "b": np.zeros(4 * d)},
                "c_proj": {"w": rng.normal(0.0, 0.3, size=(4 * d, d)), "b": np.zeros(d)},
            },
        }],
        "ln_f": {"g": np.ones(d), "b": np.zeros(d)},
    }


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
    params = _build_params(args.seed, vocab=16, ctx=max(32, len(toks) + 2), d=8)
    logits = gpt2_pico.gpt2(toks, **params, n_head=2)
    probs = gpt2_pico.softmax(logits)
    out = {
        "pos0_logit_mean": float(np.mean(logits[0])),
        "pos0_logit_0": float(logits[0, 0]),
        "pos0_logit_1": float(logits[0, 1]),
        "last_logit_mean": float(np.mean(logits[-1])),
        "softmax_row_sum": float(np.mean(np.sum(probs, axis=-1))),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
