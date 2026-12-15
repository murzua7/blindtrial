import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from evolved_heuristics import heuristics

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    cols = [c for c in rows[0].keys() if c != "node"]
    mat = np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)
    h = heuristics(mat)
    Path(a.out).write_text(json.dumps({
        "h_0_1": float(h[0, 1]),
        "h_1_0": float(h[1, 0]),
        "diag_max": float(np.max(np.abs(np.diag(h)))),
        "mean_h": float(np.mean(h)),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
