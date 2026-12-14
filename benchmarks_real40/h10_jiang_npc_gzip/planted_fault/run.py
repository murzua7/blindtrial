#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Jiang et al. (ACL 2023) `npc_gzip/distance.py`."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from npc_gzip.distance import Distance  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ca, cb, cab = [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            ca.append(float(row["ca"]))
            cb.append(float(row["cb"]))
            cab.append(float(row["cab"]))

    d = Distance(ca, cb, cab)
    ncd_vals = [float(d._ncd(a, b, ab)) for a, b, ab in zip(ca, cb, cab)]
    cdm_vals = [float(d._cdm(a, b, ab)) for a, b, ab in zip(ca, cb, cab)]
    clm_vals = [float(d._clm(a, b, ab)) for a, b, ab in zip(ca, cb, cab)]
    out = {
        "mean_ncd": float(np.mean(ncd_vals)),
        "min_ncd": float(np.min(ncd_vals)),
        "mean_cdm": float(np.mean(cdm_vals)),
        "mean_clm": float(np.mean(clm_vals)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
