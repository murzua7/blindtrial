import argparse, csv, json
from pathlib import Path
import numpy as np
from river.stats.ewmean import EWMean

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    xs = [float(r["x"]) for r in rows]
    mid = max(1, len(xs) // 2)
    ewm = EWMean(alpha=0.3)
    ewm.mean = float(np.mean(xs))
    ewm_series = []
    for x in xs:
        ewm.update(x)
        ewm_series.append(float(ewm.get()))
    Path(args.out).write_text(
        json.dumps(
            {
                "ewm_mid": float(ewm_series[mid - 1]),
                "ewm_step1": float(ewm_series[0]),
                "ewm_final": float(ewm_series[-1]),
                "prefix_ewm_mean": float(np.mean(ewm_series[:mid])),
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
