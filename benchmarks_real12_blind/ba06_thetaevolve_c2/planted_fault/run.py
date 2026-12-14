import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent))
import argparse, csv, json
from pathlib import Path
import numpy as np
from StrongInit import _simpson_l2sq, _l1, _linf

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    f_arr = np.array([float(r["f"]) for r in rows], dtype=np.float64)
    conv = np.convolve(f_arr, f_arr, mode="full")
    l2_sq, g_conv = _simpson_l2sq(conv)
    l1_v, _ = _l1(conv)
    linf_v, _ = _linf(conv)
    Path(a.out).write_text(json.dumps({
        "l2_sq": float(l2_sq),
        "grad_conv_0": float(g_conv[0]),
        "grad_conv_mid": float(g_conv[len(g_conv) // 2]),
        "c2": float(l2_sq / (l1_v * linf_v)),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
