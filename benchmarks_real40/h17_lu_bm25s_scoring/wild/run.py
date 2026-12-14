#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Lu (2024) BM25S `scoring.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import scoring


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tfs, lds, lavgs = [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tfs.append(float(row["tf"]))
            lds.append(float(row["doc_len"]))
            lavgs.append(float(row["avg_doc_len"]))

    tf = np.asarray(tfs, dtype=np.float64)
    ld = np.asarray(lds, dtype=np.float64)
    lavg = float(np.mean(lavgs))
    tfc_rob = scoring._score_tfc_robertson(tf, ld, lavg, k1=1.5, b=0.75)
    tfc_atire = scoring._score_tfc_atire(tf, ld, lavg, k1=1.5, b=0.75)
    out = {
        "mean_tfc_robertson": float(np.mean(tfc_rob)),
        "first_tfc_robertson": float(tfc_rob[0]),
        "last_tfc_robertson": float(tfc_rob[-1]),
        "mean_tfc_atire": float(np.mean(tfc_atire)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
