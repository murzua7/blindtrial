import argparse, csv, json
from pathlib import Path
import torch
from lion_pytorch import Lion

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    torch.manual_seed(args.seed)
    w = torch.tensor([1.0, -1.0, 0.5], dtype=torch.float64, requires_grad=True)
    opt = Lion([w], lr=0.1, betas=(0.5, 0.9), weight_decay=0.0)
    for r in rows:
        g = torch.tensor([float(r["g0"]), float(r["g1"]), float(r["g2"])], dtype=torch.float64)
        w.grad = g
        opt.step()
    vals = [float(x) for x in w.detach().tolist()]
    Path(args.out).write_text(
        json.dumps(
            {
                "w0": vals[0],
                "w1": vals[1],
                "w2": vals[2],
                "l2_norm": float(torch.linalg.vector_norm(w.detach()).item()),
            },
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
