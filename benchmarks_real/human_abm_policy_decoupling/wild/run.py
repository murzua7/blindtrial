import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abm


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    with Path(a.data).open("r", encoding="utf-8", newline="") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(float(r["step"])))
    I_t = np.array([float(r["I_t"]) for r in rows], dtype=float)
    out = abm.run_abm_named(I_t, abm.BASELINE_PARAMS, return_states=True)
    Y = out["Y"]
    F_bar = out["F_bar"]
    H = out["H"]
    pi_hist = out["pi_hist"]
    N_hist = out["N_hist"]
    early_cut = min(20, len(Y))
    metrics = {
        "final_Y": float(Y[-1]),
        "final_F_bar": float(F_bar[-1]),
        "final_H": float(H[-1]),
        "total_H": float(np.sum(H)),
        "early_Y": float(np.sum(Y[:early_cut])),
        "final_pi_sum": float(np.sum(pi_hist[-1])),
        "final_N": float(N_hist[-1]),
    }
    Path(a.out).write_text(json.dumps(metrics), encoding="utf-8")


if __name__ == "__main__":
    main()
