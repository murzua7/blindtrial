import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from ERADS_QuantumFluxUltraRefined import ERADS_QuantumFluxUltraRefined

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    f_opts, max_abs_xs, x0s = [], [], []
    for idx, r in enumerate(rows):
        target = np.array([float(r["tx0"]), float(r["tx1"]), float(r["tx2"])], dtype=np.float64)
        np.random.seed(a.seed * 100 + idx)
        opt = ERADS_QuantumFluxUltraRefined(budget=250, dim=3, population_size=15)
        f_opt, x_opt = opt(lambda x, t=target: float(np.sum((x - t) ** 2)))
        f_opts.append(float(f_opt))
        max_abs_xs.append(float(np.max(np.abs(x_opt))))
        x0s.append(float(x_opt[0]))
    Path(a.out).write_text(json.dumps({
        "max_abs_x": float(max(max_abs_xs)),
        "f_opt": float(np.mean(f_opts)),
        "first_f_opt": float(f_opts[0]),
        "first_x0": float(x0s[0]),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
