import argparse, csv, json, sys, types
from pathlib import Path
from typing import NamedTuple
import numpy as np
import scipy.sparse as _sp
import statsmodels.compat.scipy as _sm_sp
import statsmodels.tsa.filters.filtertools as _sm_ft

if not hasattr(_sm_sp, "dia_array"):
    _sm_sp.dia_array = _sp.dia_array
if not hasattr(_sm_sp, "eye_array"):
    _sm_sp.eye_array = _sp.eye_array
if not hasattr(_sm_ft, "CycleTrendResult"):
    class CycleTrendResult(NamedTuple):
        cycle: object
        trend: object
    _sm_ft.CycleTrendResult = CycleTrendResult

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hp_filter import hpfilter

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    y = np.array([float(r["y"]) for r in rows], dtype=np.float64)
    cycle, trend = hpfilter(y, lamb=100.0, one_sided=True)
    k = max(3, min(6, len(y) // 2))
    Path(a.out).write_text(json.dumps({
        "early_trend_mean": float(np.mean(trend[:k])),
        "step2_trend": float(trend[2]),
        "final_trend": float(trend[-1]),
        "max_decomp_err": float(np.max(np.abs((cycle + trend) - y))),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
