import argparse, csv, json
from pathlib import Path
import numpy as np
from gpt import select_next_node_v2

def _build_tour(coords: np.ndarray) -> float:
    n = len(coords)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    dist = np.where(dist < 1e-12, 1e-12, dist)
    dest = n - 1
    unvisited = set(range(1, n - 1))
    order = [0]
    cur = 0
    while unvisited:
        nxt = int(select_next_node_v2(cur, dest, unvisited, dist))
        order.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    order.append(dest)
    total = 0.0
    for i in range(len(order) - 1):
        total += float(np.linalg.norm(coords[order[i]] - coords[order[i + 1]]))
    return total

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    coords = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64)
    mid = max(3, len(coords) // 2)
    prefix_coords = (coords[:mid] - coords.mean(axis=0)) / np.maximum(coords.std(axis=0), 1e-9)
    prefix_len = _build_tour(prefix_coords)
    full_len = _build_tour(coords)
    Path(args.out).write_text(
        json.dumps(
            {
                "prefix_tour_len": float(prefix_len),
                "full_tour_len": float(full_len),
                "n_prefix": float(mid),
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
