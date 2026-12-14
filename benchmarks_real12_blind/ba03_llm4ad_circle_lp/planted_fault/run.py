import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import argparse, csv, json
from pathlib import Path
import numpy as np
from solve import compute_max_radii_lp

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    centers = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64)
    radii, obj, _ = compute_max_radii_lp(centers)
    Path(a.out).write_text(json.dumps({
        "sum_radii": float(obj),
        "first_radius": float(radii[0]),
        "max_radius": float(np.max(radii)),
        "min_radius": float(np.min(radii)),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
