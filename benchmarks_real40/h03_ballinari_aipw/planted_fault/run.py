#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Ballinari `benchmarks.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import benchmarks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    y_l, w_l, m1_l, m0_l, p_l = [], [], [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            y_l.append(float(row["y"]))
            w_l.append(float(row["w"]))
            m1_l.append(float(row["mu1"]))
            m0_l.append(float(row["mu0"]))
            p_l.append(float(row["propensity"]))
    y = np.asarray(y_l, dtype=float)
    w = np.asarray(w_l, dtype=float)
    mu1 = np.asarray(m1_l, dtype=float)
    mu0 = np.asarray(m0_l, dtype=float)
    ps = np.asarray(p_l, dtype=float)
    scores = benchmarks.trimmed_aipw_scores(y, w, mu1, mu0, ps, trimming=0.25)
    out = {
        "ate_estimate": float(np.nanmean(scores)),
        "score_std": float(np.nanstd(scores)),
        "treated_mean_score": float(np.nanmean(scores[w == 1.0])) if np.any(w == 1.0) else 0.0,
        "control_mean_score": float(np.nanmean(scores[w == 0.0])) if np.any(w == 0.0) else 0.0,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
