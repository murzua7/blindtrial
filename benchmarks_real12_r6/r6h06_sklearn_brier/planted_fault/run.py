import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn_brier import brier_score_loss

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    y_true = np.array([int(float(r["y_true"])) for r in rows], dtype=np.int64)
    y_proba = np.array([float(r["y_proba"]) for r in rows], dtype=np.float64)
    score = float(brier_score_loss(y_true, y_proba))
    mean_prob = float(np.mean(y_proba))
    pos_rate = float(np.mean(y_true))
    Path(args.out).write_text(
        json.dumps(
            {
                "brier_score": score,
                "mean_prob": mean_prob,
                "pos_rate": pos_rate,
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
