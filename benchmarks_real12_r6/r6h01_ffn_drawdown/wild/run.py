import argparse, csv, json
from pathlib import Path
import pandas as pd
from ffn_drawdown import to_drawdown_series

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    prices = pd.Series([float(r["price"]) for r in rows], dtype="float64")
    dd = to_drawdown_series(prices)
    max_dd = float(dd.min())
    final_dd = float(dd.iloc[-1])
    mean_dd = float(dd.mean())
    Path(args.out).write_text(
        json.dumps(
            {
                "max_drawdown": max_dd,
                "final_drawdown": final_dd,
                "mean_drawdown": mean_dd,
                "n_obs": float(len(prices)),
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
