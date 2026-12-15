import argparse, csv, json
from pathlib import Path
import numpy as np
from initial import compute_max_radii

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    centers = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64)
    radii = np.asarray(compute_max_radii(centers), dtype=np.float64)
    n = len(centers)
    max_overlap = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dist = float(np.linalg.norm(centers[i] - centers[j]))
            ov = float(radii[i] + radii[j] - dist)
            if ov > max_overlap:
                max_overlap = ov
    border_excess = float(
        max(
            0.0,
            np.max(radii - centers[:, 0]),
            np.max(radii - (1.0 - centers[:, 0])),
            np.max(radii - centers[:, 1]),
            np.max(radii - (1.0 - centers[:, 1])),
        )
    )
    Path(args.out).write_text(
        json.dumps(
            {
                "sum_radii": float(np.sum(radii)),
                "max_overlap": float(max_overlap),
                "max_border_excess": float(border_excess),
                "min_radius": float(np.min(radii)),
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
