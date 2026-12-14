import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import argparse, csv, json
from pathlib import Path
import torch
from temperature_scaling import _ECELoss

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    logits = torch.tensor([[float(r["logit0"]), float(r["logit1"]), float(r["logit2"])] for r in rows], dtype=torch.float32)
    labels = torch.tensor([int(float(r["label"])) for r in rows], dtype=torch.long)
    ece_val = float(_ECELoss(n_bins=10)(logits, labels).item())
    probs = torch.softmax(logits, dim=1)
    confs, preds = torch.max(probs, dim=1)
    acc = float(preds.eq(labels).float().mean().item())
    mean_conf = float(confs.mean().item())
    Path(a.out).write_text(json.dumps({
        "ece": ece_val,
        "accuracy": acc,
        "mean_confidence": mean_conf,
        "n_samples": float(len(rows)),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
