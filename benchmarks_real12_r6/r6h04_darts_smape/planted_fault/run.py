import argparse, csv, json
from pathlib import Path
import numpy as np
from darts_smape import smape

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    y_true = np.array([float(r["y_true"]) for r in rows], dtype=np.float64)
    y_pred = np.array([float(r["y_pred"]) for r in rows], dtype=np.float64)
    val = float(smape(y_true, 0.5 * y_pred + 0.5 * y_true))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    Path(args.out).write_text(
        json.dumps(
            {
                "smape": val,
                "mae": mae,
                "n_obs": float(len(y_true)),
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
