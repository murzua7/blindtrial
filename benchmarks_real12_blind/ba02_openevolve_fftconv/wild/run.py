import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import argparse, csv, json
from pathlib import Path
import numpy as np
from best_program import run_solver

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    x = [float(r["x"]) for r in rows]
    h = [float(r["h"]) for r in rows]
    conv = np.asarray(run_solver({"signal_x": x, "signal_y": h, "mode": "full"})["convolution"], dtype=np.float64)
    Path(a.out).write_text(json.dumps({
        "y0": float(conv[0]),
        "y1": float(conv[1]) if len(conv) > 1 else 0.0,
        "prefix_sum": float(np.sum(conv[:4])),
        "total_sum": float(np.sum(conv)),
        "conv_len": float(len(conv)),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
