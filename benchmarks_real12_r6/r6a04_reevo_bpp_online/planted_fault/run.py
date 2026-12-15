import argparse, csv, json
from pathlib import Path
import numpy as np
from eval import online_binpack

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    items = [float(r["item_size"]) for r in rows]
    cap = 100.0
    bins = np.full(len(items), cap, dtype=np.float64)
    packing, bins_packed = online_binpack(tuple(items), bins)
    bins_used = float((bins_packed != cap).sum())
    first_item_placed = float(packing[0][0]) if packing and packing[0] else 0.0
    opener_k = min(3, len(packing))
    prefix_openers_sum = float(sum(packing[i][0] for i in range(opener_k) if packing[i]))
    Path(args.out).write_text(
        json.dumps(
            {
                "bins_used": bins_used,
                "first_item_placed": first_item_placed,
                "prefix_openers_sum": prefix_openers_sum,
                "total_item_sum": float(sum(items)),
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
