import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import argparse, csv, json
from pathlib import Path
import numpy as np
from filterpy.kalman.kalman_filter import batch_filter

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    zs = [np.array([float(r["z"])]) for r in rows]
    n = len(zs)
    x0 = np.array([0.0])
    P0 = np.array([[1.0]])
    Fs = [np.array([[1.0]])] * n
    Qs = [np.array([[0.2]])] * n
    Hs = [np.array([[1.0]])] * n
    Rs = [np.array([[0.5]])] * n
    means, covs, _, _ = batch_filter(x0, P0, zs, Fs, Qs, Hs, Rs)
    k = max(1, min(4, n // 2))
    Path(a.out).write_text(json.dumps({
        "early_x_mean": float(np.mean(means[:k, 0])),
        "step0_x": float(means[0, 0]),
        "final_x": float(means[-1, 0]),
        "final_var": float(covs[-1, 0, 0]),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
