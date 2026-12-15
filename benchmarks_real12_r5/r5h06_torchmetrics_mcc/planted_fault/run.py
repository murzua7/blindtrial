import argparse, csv, json, sys, types
from pathlib import Path
import torch

# Minimal package stub for unused imports in verbatim matthews_corrcoef.py
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
for mod_name in (
    "torchmetrics",
    "torchmetrics.functional",
    "torchmetrics.functional.classification",
    "torchmetrics.functional.classification.confusion_matrix",
    "torchmetrics.utilities",
    "torchmetrics.utilities.enums",
):
    sys.modules[mod_name] = types.ModuleType(mod_name)
_cm = sys.modules["torchmetrics.functional.classification.confusion_matrix"]
for _fn in (
    "_binary_confusion_matrix_arg_validation",
    "_binary_confusion_matrix_format",
    "_binary_confusion_matrix_tensor_validation",
    "_binary_confusion_matrix_update",
    "_multiclass_confusion_matrix_arg_validation",
    "_multiclass_confusion_matrix_format",
    "_multiclass_confusion_matrix_tensor_validation",
    "_multiclass_confusion_matrix_update",
    "_multilabel_confusion_matrix_arg_validation",
    "_multilabel_confusion_matrix_format",
    "_multilabel_confusion_matrix_tensor_validation",
    "_multilabel_confusion_matrix_update",
):
    setattr(_cm, _fn, None)
sys.modules["torchmetrics.utilities.enums"].ClassificationTask = object

from matthews_corrcoef import _matthews_corrcoef_reduce

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    tn = fp = fn = tp = 0
    for r in rows:
        p = int(round(float(r["pred"])))
        t = int(round(float(r["target"])))
        if t == 0 and p == 0:
            tn += 1
        elif t == 0 and p == 1:
            fp += 1
        elif t == 1 and p == 0:
            fn += 1
        else:
            tp += 1
    confmat = torch.tensor([[tn, fp], [fn, tp]], dtype=torch.int64)
    mcc = float(_matthews_corrcoef_reduce(confmat).item())
    acc = float((tp + tn) / max(1, tp + tn + fp + fn))
    Path(a.out).write_text(json.dumps({
        "mcc": mcc,
        "accuracy": acc,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
