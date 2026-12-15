import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from evolved_utility import utility

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    mean_y = torch.tensor([float(r["mean_y"]) for r in rows], dtype=torch.float64)
    std_y = torch.tensor([float(r["std_y"]) for r in rows], dtype=torch.float64)
    cost_y = torch.tensor([float(r["cost"]) for r in rows], dtype=torch.float64)
    train_x = torch.zeros((4, 1), dtype=torch.float64)
    train_y = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.float64)
    best_x = torch.zeros((1, 1), dtype=torch.float64)
    best_y = torch.tensor(2.0, dtype=torch.float64)
    test_x = torch.arange(len(rows), dtype=torch.float64).unsqueeze(-1)
    u = utility(train_x, train_y, best_x, best_y, test_x, mean_y, std_y, cost_y, 5.0, 25.0)
    Path(a.out).write_text(json.dumps({
        "cand0_utility": float(u[0].item()),
        "cand1_utility": float(u[1].item()),
        "mean_utility": float(u.mean().item()),
        "best_cand_idx": float(int(torch.argmax(u).item())),
        "u0_minus_u1": float((u[0] - u[1]).item()),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
