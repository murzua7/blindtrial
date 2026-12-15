import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from heuristic_original_EoH_paper import score

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    bins = np.array([float(r["capacity"]) for r in rows], dtype=np.float64)
    item = 15.0
    s = score(item, bins)
    Path(a.out).write_text(json.dumps({
        "score_bin0": float(s[0]),
        "score_bin1": float(s[1]),
        "mean_score": float(np.mean(s)),
        "best_bin_idx": float(int(np.argmax(s))),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
