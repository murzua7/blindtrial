import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from capset_priority import priority

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    scores = []
    for r in rows:
        el = tuple(int(round(float(r[f"v{j}"]))) for j in range(6))
        scores.append(float(priority(el, 6)))
    Path(a.out).write_text(json.dumps({
        "mean_priority": float(np.mean(scores)),
        "first_priority": float(scores[0]),
        "max_priority": float(np.max(scores)),
        "min_priority": float(np.min(scores)),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
