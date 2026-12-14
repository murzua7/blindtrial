#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream Salimans et al. (2017) `optimizers.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import optimizers


class _FlatPolicy:
    def __init__(self, theta: np.ndarray) -> None:
        self._theta = theta.astype(np.float64).copy()
        self.num_params = int(self._theta.size)

    def get_trainable_flat(self) -> np.ndarray:
        return self._theta.copy()

    def set_trainable_flat(self, new_theta: np.ndarray) -> None:
        self._theta = np.asarray(new_theta, dtype=np.float64).copy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    grads = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            grads.append([float(row["g0"]), float(row["g1"]), float(row["g2"])])
    g_arr = np.asarray(grads, dtype=np.float64)
    pi = _FlatPolicy(np.array([1.0, -1.0, 0.5], dtype=np.float64))
    opt = optimizers.Adam(pi, stepsize=0.05, beta1=0.9, beta2=0.999, epsilon=1e-8)
    first_step_norm = 0.0
    ratios = []
    for idx, g in enumerate(g_arr):
        before = pi.get_trainable_flat()
        r = float(opt.update(g))
        after = pi.get_trainable_flat()
        if idx == 0:
            first_step_norm = float(np.linalg.norm(after - before))
        ratios.append(r)

    final_theta = pi.get_trainable_flat()
    out = {
        "first_step_norm": first_step_norm,
        "final_theta_0": float(final_theta[0]),
        "final_theta_1": float(final_theta[1]),
        "final_theta_norm": float(np.linalg.norm(final_theta)),
        "mean_step_ratio": float(np.mean(ratios)) if ratios else 0.0,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
