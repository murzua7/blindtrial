import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from alphagen.utils.correlation import _batch_pearsonr_given_mask, _mask_either_nan, _rank_data

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    by_day = defaultdict(list)
    for r in rows:
        by_day[int(float(r["day"]))].append((int(float(r["asset"])), float(r["alpha"]), float(r["ret"])))
    days = sorted(by_day.keys())
    xs, ys = [], []
    for d in days:
        pts = sorted(by_day[d], key=lambda t: t[0])
        xs.append([p[1] for p in pts])
        ys.append([p[2] for p in pts])
    xt = torch.tensor(xs, dtype=torch.float64)
    yt = torch.tensor(ys, dtype=torch.float64)
    x_m, y_m, n, mask = _mask_either_nan(xt, yt, fill_with=0.0)
    ic = _batch_pearsonr_given_mask(x_m, y_m, n, mask)
    rx = _rank_data(x_m, mask)
    ry = _rank_data(y_m, mask)
    ric = _batch_pearsonr_given_mask(rx, ry, n, mask)
    Path(a.out).write_text(json.dumps({
        "mean_ic": float(ic.mean().item()),
        "day0_ic": float(ic[0].item()),
        "mean_rank_ic": float(ric.mean().item()),
        "n_days": float(len(days)),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
