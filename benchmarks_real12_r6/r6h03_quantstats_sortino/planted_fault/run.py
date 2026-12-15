import argparse, csv, json
from pathlib import Path
import numpy as np
import pandas as pd
from qs_sortino import sortino

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rets = pd.Series([float(r["ret"]) for r in rows], dtype="float64")
    sr = float(sortino(rets, rf=0.0, periods=252, annualize=True, smart=False))
    mean_ret = float(rets.mean())
    neg_count = float((rets < 0).sum())
    Path(args.out).write_text(
        json.dumps(
            {
                "sortino_ratio": sr,
                "mean_return": mean_ret,
                "neg_count": neg_count,
                "n_obs": float(len(rets)),
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
