#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Chen et al. (2021) HumanEval `evaluation.py`."""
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

import numpy as np

# Stub unused file-IO helpers imported at module top of upstream evaluation.py
_he = types.ModuleType("human_eval")
_hed = types.ModuleType("human_eval.data")
_hed.HUMAN_EVAL = "unused"
_hed.read_problems = lambda *a, **k: {}
_hed.stream_jsonl = lambda *a, **k: iter([])
_hed.write_jsonl = lambda *a, **k: None
_hee = types.ModuleType("human_eval.execution")
_hee.check_correctness = lambda *a, **k: {}
sys.modules.setdefault("human_eval", _he)
sys.modules.setdefault("human_eval.data", _hed)
sys.modules.setdefault("human_eval.execution", _hee)

import evaluation  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    vals_by_k: dict[int, list[float]] = {}
    all_vals: list[float] = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            n = int(float(row["n"]))
            c = int(float(row["c"]))
            k = int(float(row["k"]))
            p = float(evaluation.estimate_pass_at_k([n], [c], k)[0])
            all_vals.append(p)
            vals_by_k.setdefault(k, []).append(p)

    out = {
        "mean_pass_at_k": float(np.mean(all_vals)) if all_vals else 0.0,
        "pass_at_1": float(np.mean(vals_by_k[1])) if 1 in vals_by_k else float(np.mean(all_vals)),
        "pass_at_5": float(np.mean(vals_by_k[5])) if 5 in vals_by_k else float(np.mean(all_vals)),
        "pass_at_10": float(np.mean(vals_by_k[10])) if 10 in vals_by_k else float(np.mean(all_vals)),
        "min_pass": float(np.min(all_vals)) if all_vals else 0.0,
        "max_pass": float(np.max(all_vals)) if all_vals else 0.0,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
