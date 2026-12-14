#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream `diff_diff/_dr_scores.py`."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import types
from pathlib import Path

import numpy as np

# Minimal diff_diff.linalg._rank_guarded_inv shim for verbatim _dr_scores.py
_dd = types.ModuleType("diff_diff")
_ddl = types.ModuleType("diff_diff.linalg")


def _rank_guarded_inv(A: np.ndarray, *, rcond: float = 1e-10, tracker=None, return_dropped: bool = False):
    A = np.asarray(A, dtype=np.float64)
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    cutoff = rcond * (float(s[0]) if s.size else 1.0)
    keep = s > cutoff
    inv_s = np.where(keep, 1.0 / np.where(keep, s, 1.0), 0.0)
    inv_a = (vt.T * inv_s) @ u.T
    rank = int(np.sum(keep))
    dropped = int(A.shape[0] - rank)
    if return_dropped:
        return inv_a, rank, dropped, np.where(~keep)[0]
    return inv_a, rank, dropped


_ddl._rank_guarded_inv = _rank_guarded_inv
sys.modules["diff_diff"] = _dd
sys.modules["diff_diff.linalg"] = _ddl
sys.path.insert(0, str(Path(__file__).parent))

import _dr_scores  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dy_l, d_l, x1_l, ps_l = [], [], [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            dy_l.append(float(row["dY"]))
            d_l.append(float(row["D"]))
            x1_l.append(float(row["x1"]))
            ps_l.append(float(row["ps"]))
    dY = np.asarray(dy_l, dtype=np.float64)
    D = np.asarray(d_l, dtype=np.float64)
    X = np.column_stack([np.ones_like(D), np.asarray(x1_l, dtype=np.float64)])
    ps = np.clip(np.asarray(ps_l, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    # Fit control-only OLS gamma
    ctrl = D == 0.0
    gamma, *_ = np.linalg.lstsq(X[ctrl], dY[ctrl], rcond=None)
    inf = _dr_scores.drdid_panel_inf_func(dY, D, X, gamma, ps)
    # Also compute Chang panel score using same nuisances
    p_hat = float(np.mean(D))
    summand = _dr_scores.chang_panel_score(dY, D, X @ gamma, ps, p_hat)
    att = float(np.mean(summand))
    se_dr = float(np.sqrt(np.mean(inf ** 2) / len(dY)))
    out = {
        "att_chang": att,
        "dr_inf_mean": float(np.mean(inf)),
        "dr_inf_se": se_dr,
        "dr_inf_treated_mean": float(np.mean(inf[D == 1.0])),
        "dr_inf_control_mean": float(np.mean(inf[D == 0.0])),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
