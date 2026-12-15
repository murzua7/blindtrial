import argparse, csv, json, sys, types
from pathlib import Path
import numpy as np
from sklearn.metrics._regression import _check_reg_targets

# Wire minimal sktime package namespace pointing to local verbatim sktime modules
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
_sk_utils_skl = types.ModuleType("sktime.utils.sklearn")
def _compat_check_reg_targets(yt, yp, mo, dtype="numeric", xp=None):
    res = _check_reg_targets(yt, yp, None, mo, dtype=dtype)
    return (res[0], res[1], res[2], res[-1])
_sk_utils_skl._check_reg_targets = _compat_check_reg_targets
sys.modules["sktime.utils.sklearn"] = _sk_utils_skl

from sktime.performance_metrics.forecasting._functions import (
    mean_absolute_error,
    mean_absolute_scaled_error,
)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    y_train = np.array([float(r["y_train"]) for r in rows], dtype=np.float64)
    y_true = np.array([float(r["y_true"]) for r in rows], dtype=np.float64)
    y_pred = np.array([float(r["y_pred"]) for r in rows], dtype=np.float64)
    mase = float(mean_absolute_scaled_error(y_true, y_pred, y_train=y_train, sp=1))
    mae = float(mean_absolute_error(y_true, y_pred))
    naive_scale = float(np.mean(np.abs(np.diff(y_train))))
    Path(a.out).write_text(json.dumps({
        "mase": mase,
        "mae": mae,
        "naive_scale": naive_scale,
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
