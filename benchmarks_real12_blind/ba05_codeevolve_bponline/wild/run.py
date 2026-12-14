import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import argparse, csv, json
from pathlib import Path
import numpy as np
from evaluate import online_binpack
from init_program import score

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    items = np.array([int(float(r["item_size"])) for r in rows], dtype=np.int64)
    cap = 100
    bins = np.array([cap] * len(items), dtype=np.int64)
    packing, rem = online_binpack(tuple(int(x) for x in items), bins, score)
    first_bin = packing[0] if packing else [0]
    Path(a.out).write_text(json.dumps({
        "n_bins_used": float(len(packing)),
        "first_bin_first_item": float(first_bin[0]),
        "first_bin_load": float(sum(first_bin)),
        "total_packed_mass": float(sum(sum(b) for b in packing)),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
