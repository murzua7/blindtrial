#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream REPE `abm.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import abm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(float(r["step"])))
    I_t = np.asarray([float(r["I_t"]) for r in rows], dtype=float)
    res = abm.run_abm_named(I_t, abm.BASELINE_PARAMS, return_states=True)
    Y = res["Y"]
    F_bar = res["F_bar"]
    H = res["H"]
    pi_hist = res["pi_hist"]
    N_hist = res["N_hist"]
    early_n = min(20, len(Y))
    out = {
        "final_Y": float(Y[-1]),
        "final_F_bar": float(F_bar[-1]),
        "final_H": float(H[-1]),
        "total_H": float(np.sum(H)),
        "early_Y": float(np.sum(Y[:early_n])),
        "final_pi_sum": float(np.sum(pi_hist[-1])),
        "final_N": float(N_hist[-1]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
