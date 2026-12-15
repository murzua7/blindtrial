import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from aco import ACO

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    coords = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64)
    n = len(coords)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    np.fill_diagonal(dist, 1e-9)
    heur = 1.0 / dist
    np.fill_diagonal(heur, 0.0)
    torch.manual_seed(args.seed)
    aco = ACO(
        distances=torch.tensor(dist, dtype=torch.float64),
        heuristic=torch.tensor(heur, dtype=torch.float64),
        n_ants=8,
        decay=0.9,
        alpha=1.0,
        beta=1.0,
        device="cpu",
    )
    fixed_path = torch.arange(n, dtype=torch.long).unsqueeze(1).repeat(1, 8)
    fixed_tour_cost = float(aco.gen_path_costs(fixed_path)[0].item())
    best_cost = float(aco.run(n_iterations=5).item())
    Path(args.out).write_text(
        json.dumps(
            {
                "fixed_tour_cost": fixed_tour_cost,
                "best_cost": best_cost,
                "n_nodes": float(n),
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
