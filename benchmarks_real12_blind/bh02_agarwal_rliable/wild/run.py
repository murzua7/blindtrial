import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import argparse, csv, json
from pathlib import Path
import numpy as np
import metrics as rl_metrics

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    cols = [c for c in rows[0].keys() if c != "run_id"]
    mat = np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)
    Path(a.out).write_text(json.dumps({
        "iqm": float(rl_metrics.aggregate_iqm(mat)),
        "mean": float(rl_metrics.aggregate_mean(mat)),
        "median": float(rl_metrics.aggregate_median(mat)),
        "optimality_gap": float(rl_metrics.aggregate_optimality_gap(mat, gamma=1.0)),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
