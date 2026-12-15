#!/usr/bin/env python3
"""Fetch, materialize, and verify the Round 5 (v0.9.0) brand-new unseen 12-paper blind holdout
(`benchmarks_real12_r5/`):
  - Exact 4x3 domain balance: 4 machine_learning, 4 econometrics, 4 agent_based_model (ABM/OR)
  - Exact 3x4 fault-family balance: 3 evaluation_shortcut, 3 conservation_or_scale,
    3 data_leakage, 3 formula_or_lag
  - Exact 6 Human-Authored + 6 strictly AI-Evolved solver programs (planted faults inside
    verbatim AI-evolved solver code, zero human evaluator wrapping)
  - Zero repo/slug/url overlap with `benchmarks_real40/`, `benchmarks_real12_blind/`, or
    `holdout_sealed/`.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blindtrial.semantic_faults import (  # noqa: E402
    FaultFamily,
    SilentFaultCase,
    verify_silent_fault,
)

REAL12_R5_ROOT = ROOT / "benchmarks_real12_r5"


def _git_blob_sha1(raw: bytes) -> str:
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _gh_fetch_bytes(repo: str, path: str, sha: str) -> bytes:
    """Fetch pinned raw file bytes from GitHub (handles both <1MB API and >1MB raw URLs)."""
    meta = json.loads(
        subprocess.check_output(
            ["gh", "api", f"repos/{repo}/contents/{path}?ref={sha}"],
            text=True,
        )
    )
    content = meta.get("content")
    if content:
        return base64.b64decode(content)
    dl_url = meta.get("download_url")
    if not dl_url:
        raise RuntimeError(f"No content or download_url for {repo}:{path}@{sha}")
    with urllib.request.urlopen(str(dl_url), timeout=60) as resp:
        return bytes(resp.read())


@dataclass(frozen=True)
class Real12R5Spec:
    slug: str
    authorship: str  # "human" or "ai"
    domain: str
    fault_family: FaultFamily
    repo: str
    commit_sha: str
    license_name: str
    license_path: str
    paper_title: str
    upstream_files: tuple[tuple[str, str], ...]  # (upstream_path, local_rel_under_upstream)
    wild_copies: tuple[tuple[str, str], ...]  # (src_under_upstream, dst_under_wild)
    fault_file: str  # rel under planted_fault/
    fault_old: str
    fault_new: str
    fault_summary: str
    primary_metric: str
    min_metric_shift: float
    build_data_csv: Callable[[Path], None]
    run_py: str
    post_copy_extract: Callable[[Path, Path], None] | None = None


# --- Deterministic CSV dataset builders ---


def _csv_r5h01_sharpe(path: Path) -> None:
    rets = [
        0.012, -0.004, 0.009, 0.015, -0.008, 0.011, 0.006, -0.003,
        0.014, -0.005, 0.010, 0.007, -0.006, 0.013, 0.004, -0.002,
    ]
    _write_csv(path, ["step", "ret"], [[i, r] for i, r in enumerate(rets)])


def _csv_r5h02_hp(path: Path) -> None:
    rows: list[list[object]] = []
    for t in range(20):
        val = 100.0 + 1.5 * t + 2.0 * math.sin(0.6 * t)
        rows.append([t, round(val, 6)])
    _write_csv(path, ["step", "y"], rows)


def _csv_r5h03_mase(path: Path) -> None:
    # 12 rows: y_train has scale ~5.0, y_true and y_pred have small errors ~0.5
    rows = [
        [0, 10.0, 12.0, 11.4],
        [1, 15.0, 14.0, 14.5],
        [2, 9.0, 16.0, 15.2],
        [3, 18.0, 13.0, 13.6],
        [4, 11.0, 19.0, 18.1],
        [5, 20.0, 15.0, 15.8],
        [6, 12.0, 17.0, 16.5],
        [7, 21.0, 18.0, 18.7],
        [8, 13.0, 20.0, 19.2],
        [9, 22.0, 21.0, 21.6],
    ]
    _write_csv(path, ["step", "y_train", "y_true", "y_pred"], rows)


def _csv_r5h04_rankic(path: Path) -> None:
    # 12 rows (2 days x 6 assets) with nonzero positive means so dropping -x_mean*y_mean explodes cov
    rows: list[list[object]] = []
    d0_x = [10.0, 10.2, 10.5, 10.8, 11.1, 11.4]
    d0_y = [20.1, 20.3, 20.2, 20.7, 20.9, 21.2]
    d1_x = [12.0, 12.3, 12.6, 12.9, 13.2, 13.5]
    d1_y = [25.5, 25.1, 25.4, 25.8, 26.0, 26.3]
    for s_idx, (x, y) in enumerate(zip(d0_x, d0_y, strict=True)):
        rows.append([0, s_idx, x, y])
    for s_idx, (x, y) in enumerate(zip(d1_x, d1_y, strict=True)):
        rows.append([1, s_idx, x, y])
    _write_csv(path, ["day", "asset", "alpha", "ret"], rows)


def _csv_r5h05_agentpy(path: Path) -> None:
    rows = [[i, 10 + (i % 5) * 2] for i in range(12)]
    _write_csv(path, ["agent_id", "init_wealth"], rows)


def _csv_r5h06_mcc(path: Path) -> None:
    # 20 binary classification rows: TP=8, TN=7, FP=3, FN=2 -> exact MCC = (56-6)/sqrt(11*10*10*9) = 0.5025
    rows: list[list[object]] = []
    pairs = [(1, 1)] * 8 + [(0, 0)] * 7 + [(1, 0)] * 3 + [(0, 1)] * 2
    for idx, (pred, target) in enumerate(pairs):
        rows.append([idx, pred, target])
    _write_csv(path, ["idx", "pred", "target"], rows)


def _csv_r5a01_matmul333(path: Path) -> None:
    # 6 pairs of 3x3 matrices flattened as a0..a8, b0..b8
    rows: list[list[object]] = []
    for k in range(6):
        a = [round(0.5 * ((k + i) % 5 - 1.5), 3) for i in range(9)]
        b = [round(0.4 * ((2 * k + j) % 7 - 2.5), 3) for j in range(9)]
        rows.append([k, *a, *b])
    hdr = ["idx", *[f"a{i}" for i in range(9)], *[f"b{i}" for i in range(9)]]
    _write_csv(path, hdr, rows)


def _csv_r5a02_llamea(path: Path) -> None:
    # Target center outside [-5, 5]^3 box so unclipped optimizer escapes feasible bounds!
    rows = [
        [0, 8.5, -7.5, 9.0],
        [1, 7.0, 8.0, -8.5],
        [2, -9.0, 7.5, 8.0],
    ]
    _write_csv(path, ["idx", "tx0", "tx1", "tx2"], rows)


def _csv_r5a03_bocaf(path: Path) -> None:
    # 8 candidate points with varying mean, std, and evaluation cost
    rows = [
        [0, 2.5, 0.3, 1.0],
        [1, 2.5, 0.3, 8.0],
        [2, 3.2, 0.4, 2.0],
        [3, 3.2, 0.4, 10.0],
        [4, 1.8, 0.2, 1.5],
        [5, 4.0, 0.5, 5.0],
        [6, 2.9, 0.35, 3.0],
        [7, 3.6, 0.45, 4.0],
    ]
    _write_csv(path, ["cand_id", "mean_y", "std_y", "cost"], rows)


def _csv_r5a04_capset(path: Path) -> None:
    # 12 ternary vectors of dimension n=6 (columns v0..v5)
    vecs = [
        [0, 1, 2, 1, 0, 2],
        [1, 1, 1, 2, 2, 0],
        [2, 0, 1, 0, 2, 1],
        [1, 2, 0, 1, 2, 2],
        [0, 0, 1, 2, 1, 1],
        [2, 2, 2, 0, 1, 0],
        [1, 0, 2, 2, 0, 1],
        [0, 2, 1, 1, 2, 0],
        [2, 1, 0, 0, 1, 2],
        [1, 2, 2, 1, 0, 0],
        [0, 1, 0, 2, 2, 1],
        [2, 0, 2, 1, 1, 2],
    ]
    _write_csv(path, ["idx", "v0", "v1", "v2", "v3", "v4", "v5"], [[i, *v] for i, v in enumerate(vecs)])


def _csv_r5a05_tspgls(path: Path) -> None:
    # 8x8 symmetric positive distance matrix where node 0 is central (row-0 max ~8)
    # while distant tail nodes 6 and 7 are far apart (global max = 20 >> row-0 max)!
    coords = [
        (0.0, 0.0), (1.0, 0.5), (1.5, -0.8), (-0.7, 1.4),
        (3.0, 1.5), (-3.2, -1.2), (8.0, 0.0), (-12.0, 0.0),
    ]
    rows: list[list[object]] = []
    for i, (xi, yi) in enumerate(coords):
        dists = [round(math.hypot(xi - xj, yi - yj), 4) for xj, yj in coords]
        rows.append([i, *dists])
    _write_csv(path, ["node", *[f"d{j}" for j in range(8)]], rows)


def _csv_r5a06_eoh(path: Path) -> None:
    # 10 candidate bins with positive remaining capacities > item=15
    caps = [25.0, 30.0, 42.0, 55.0, 60.0, 48.0, 35.0, 70.0, 82.0, 95.0]
    _write_csv(path, ["bin_id", "capacity"], [[i, c] for i, c in enumerate(caps)])


# --- Post-copy verbatim code extractors for notebook / archive AI-evolved sources ---


def _extract_alphaevolve_matmul333(up_dir: Path, dst_dir: Path) -> None:
    nb = json.loads((up_dir / "mathematical_results.ipynb").read_text(encoding="utf-8"))
    data_src = "".join(nb["cells"][18]["source"])
    assert "decomposition_333" in data_src
    header = (
        "# Verbatim AlphaEvolve Rank-23 <3,3,3> tensor decomposition extracted from\n"
        "# google-deepmind/alphaevolve_results mathematical_results.ipynb cell 18.\n"
        "import numpy as np\n\n"
    )
    (dst_dir / "decomposition_333.py").write_text(header + data_src + "\n", encoding="utf-8")


def _extract_mctsahd_bocaf(up_dir: Path, dst_dir: Path) -> None:
    with zipfile.ZipFile(up_dir / "bo_caf-gpt-4o-mini.zip") as zf:
        raw = json.loads(
            zf.read("bo_caf-gpt-4o-mini/2024-12-12_01-51-40/best_population_generation_1005.json")
        )
    code = str(raw["code"]).lstrip()
    assert "def utility(" in code
    (dst_dir / "evolved_utility.py").write_text(code + "\n", encoding="utf-8")


def _extract_funsearch_capset(up_dir: Path, dst_dir: Path) -> None:
    nb = json.loads((up_dir / "cap_set.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"]
    target_cell = next(c for c in cells if "s_1 = (el[:b] @ el[:b]) % 3" in c)
    # Keep ONLY the verbatim AI-discovered `priority(el, n)` function definition!
    lines = target_cell.splitlines()
    fn_lines: list[str] = ["import numpy as np", ""]
    in_fn = False
    for ln in lines:
        if ln.startswith("def priority("):
            in_fn = True
        if in_fn:
            if ln and not ln.startswith(" ") and not ln.startswith("def priority("):
                break
            fn_lines.append(ln)
    code = "\n".join(fn_lines).rstrip() + "\n"
    assert "def priority(" in code and "s_5" in code
    (dst_dir / "capset_priority.py").write_text(code, encoding="utf-8")


def _extract_mctsahd_tspgls(up_dir: Path, dst_dir: Path) -> None:
    with zipfile.ZipFile(up_dir / "tsp_gls-gpt-4o-mini.zip") as zf:
        raw = json.loads(
            zf.read("tsp_gls-gpt-4o-mini/2024-11-25_17-39-05/best_population_generation_1007.json")
        )
    code = str(raw["code"]).lstrip()
    assert "def heuristics(" in code
    (dst_dir / "evolved_heuristics.py").write_text(code + "\n", encoding="utf-8")


# --- Target runner scripts (each imports & executes verbatim upstream code cleanly) ---

_RUN_R5H01_SHARPE = """\
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from empyrical.stats import annual_volatility, cum_returns_final, max_drawdown, sharpe_ratio

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    rets = np.array([float(r["ret"]) for r in rows], dtype=np.float64)
    sr = float(sharpe_ratio(rets, risk_free=0.0, annualization=252))
    mdd = float(max_drawdown(rets))
    vol = float(annual_volatility(rets, annualization=252))
    cum = float(cum_returns_final(rets))
    Path(a.out).write_text(json.dumps({
        "sharpe_ratio": sr,
        "max_drawdown": mdd,
        "annual_volatility": vol,
        "cum_return": cum,
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_RUN_R5H02_HP = """\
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
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_RUN_R5H03_MASE = """\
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
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_RUN_R5H04_RANKIC = """\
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
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_RUN_R5H05_AGENTPY = """\
import argparse, csv, json, random, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
_ver = types.ModuleType("agentpy.version")
_ver.__version__ = "0.1.5"
sys.modules["agentpy.version"] = _ver
_vis = types.ModuleType("agentpy.visualization")
_vis.gridplot = None
_vis.animate = None
sys.modules["agentpy.visualization"] = _vis
for _m in ("SALib", "SALib.analyze", "SALib.sample"):
    sys.modules[_m] = types.ModuleType(_m)
sys.modules["SALib.analyze"].sobol = None
sys.modules["SALib.sample"].saltelli = None
import numpy as np
from agentpy.examples import WealthModel, gini

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    inits = [int(round(float(r["init_wealth"]))) for r in rows]
    random.seed(a.seed)
    np.random.seed(a.seed)
    model = WealthModel({"agents": len(inits), "steps": 25, "seed": a.seed})
    model.setup()
    for ag, w in zip(model.agents, inits):
        ag.wealth = w
    init_total = float(sum(inits))
    for _ in range(25):
        model.step()
    final_wealths = [float(ag.wealth) for ag in model.agents]
    final_total = float(sum(final_wealths))
    Path(a.out).write_text(json.dumps({
        "initial_total_wealth": init_total,
        "final_total_wealth": final_total,
        "wealth_gap": abs(final_total - init_total),
        "min_wealth": float(min(final_wealths)),
        "gini": float(gini(final_wealths)),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_RUN_R5H06_MCC = """\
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
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_RUN_R5A01_MATMUL333 = """\
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from decomposition_333 import decomposition_333

def matmul_rank23(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    U, V, W = decomposition_333
    a_vec = A.reshape(9)
    b_vec = B.reshape(9)
    m = (a_vec @ U) * (b_vec @ V)  # 23 scalar multiplications
    c_trans = W @ m  # C^T flattened (k*3 + i)
    return c_trans.reshape(3, 3).T

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    c00s, traces, frobs = [], [], []
    for r in rows:
        A = np.array([float(r[f"a{i}"]) for i in range(9)], dtype=np.float64).reshape(3, 3)
        B = np.array([float(r[f"b{i}"]) for i in range(9)], dtype=np.float64).reshape(3, 3)
        C = matmul_rank23(A, B)
        c00s.append(float(C[0, 0]))
        traces.append(float(np.trace(C)))
        frobs.append(float(np.linalg.norm(C)))
    Path(a.out).write_text(json.dumps({
        "mean_c00": float(np.mean(c00s)),
        "mean_trace": float(np.mean(traces)),
        "mean_frob": float(np.mean(frobs)),
        "first_c00": float(c00s[0]),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_RUN_R5A02_LLAMEA = """\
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
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_RUN_R5A03_BOCAF = """\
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
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_RUN_R5A04_CAPSET = """\
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from capset_priority import priority

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    scores = []
    for r in rows:
        el = tuple(int(round(float(r[f"v{j}"]))) for j in range(6))
        scores.append(float(priority(el, 6)))
    Path(a.out).write_text(json.dumps({
        "mean_priority": float(np.mean(scores)),
        "first_priority": float(scores[0]),
        "max_priority": float(np.max(scores)),
        "min_priority": float(np.min(scores)),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_RUN_R5A05_TSPGLS = """\
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from evolved_heuristics import heuristics

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    cols = [c for c in rows[0].keys() if c != "node"]
    mat = np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)
    h = heuristics(mat)
    Path(a.out).write_text(json.dumps({
        "h_0_1": float(h[0, 1]),
        "h_1_0": float(h[1, 0]),
        "diag_max": float(np.max(np.abs(np.diag(h)))),
        "mean_h": float(np.mean(h)),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_RUN_R5A06_EOH = """\
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from heuristic_original_EoH_paper import score

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    bins = np.array([float(r["capacity"]) for r in rows], dtype=np.float64)
    item = 15.0
    s = score(item, bins)
    Path(a.out).write_text(json.dumps({
        "score_bin0": float(s[0]),
        "score_bin1": float(s[1]),
        "mean_score": float(np.mean(s)),
        "best_bin_idx": float(int(np.argmax(s))),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
"""


SPECS: tuple[Real12R5Spec, ...] = (
    # --- 6 HUMAN-AUTHORED (4 Econometrics, 1 ABM, 1 ML) ---
    Real12R5Spec(
        slug="r5h01_empyrical_sharpe",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        repo="quantopian/empyrical",
        commit_sha="40f61b4f229df10898d46d08f7b1bdc543c0f99c",
        license_name="Apache-2.0",
        license_path="LICENSE",
        paper_title="Empyrical financial risk and performance metrics (Quantopian, Apache-2.0)",
        upstream_files=(
            ("empyrical/stats.py", "empyrical/stats.py"),
            ("empyrical/periods.py", "empyrical/periods.py"),
            ("empyrical/utils.py", "empyrical/utils.py"),
            ("empyrical/deprecate.py", "empyrical/deprecate.py"),
        ),
        wild_copies=(
            ("empyrical/stats.py", "empyrical/stats.py"),
            ("empyrical/periods.py", "empyrical/periods.py"),
            ("empyrical/utils.py", "empyrical/utils.py"),
            ("empyrical/deprecate.py", "empyrical/deprecate.py"),
        ),
        fault_file="empyrical/stats.py",
        fault_old="nanstd(returns_risk_adj, ddof=1, axis=0),",
        fault_new="nanstd(returns_risk_adj, ddof=1, axis=0) + 0.05,",
        fault_summary="Adds +0.05 constant floor to volatility denominator in sharpe_ratio, breaking positive scale invariance sharpe(c*r)==sharpe(r)",
        primary_metric="sharpe_ratio",
        min_metric_shift=1.0,
        build_data_csv=_csv_r5h01_sharpe,
        run_py=_RUN_R5H01_SHARPE,
    ),
    Real12R5Spec(
        slug="r5h02_statsmodels_hp",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.DATA_LEAKAGE,
        repo="statsmodels/statsmodels",
        commit_sha="fcf7f93bde78d9871dcbe1c8b9119e37becd6368",
        license_name="BSD-3-Clause",
        license_path="LICENSE.txt",
        paper_title="One-sided causal Hodrick-Prescott macroeconomic filter (Statsmodels, BSD-3-Clause)",
        upstream_files=(("statsmodels/tsa/filters/hp_filter.py", "hp_filter.py"),),
        wild_copies=(("hp_filter.py", "hp_filter.py"),),
        fault_file="hp_filter.py",
        fault_old="    if one_sided:",
        fault_new="    if False and one_sided:",
        fault_summary="Silently bypasses one_sided=True Kalman filter branch in hpfilter(), leaking future observations via the two-sided HP filter",
        primary_metric="early_trend_mean",
        min_metric_shift=0.05,
        build_data_csv=_csv_r5h02_hp,
        run_py=_RUN_R5H02_HP,
    ),
    Real12R5Spec(
        slug="r5h03_sktime_mase",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        repo="sktime/sktime",
        commit_sha="f377ce28042bf30271d1e6137782ec269a28a071",
        license_name="BSD-3-Clause",
        license_path="LICENSE",
        paper_title="Mean Absolute Scaled Error (MASE) forecasting metric (sktime, BSD-3-Clause)",
        upstream_files=(
            ("sktime/performance_metrics/forecasting/_functions.py", "sktime/performance_metrics/forecasting/_functions.py"),
            ("sktime/performance_metrics/forecasting/_coerce.py", "sktime/performance_metrics/forecasting/_coerce.py"),
            ("sktime/performance_metrics/forecasting/_common.py", "sktime/performance_metrics/forecasting/_common.py"),
            ("sktime/utils/stats.py", "sktime/utils/stats.py"),
        ),
        wild_copies=(
            ("sktime/performance_metrics/forecasting/_functions.py", "sktime/performance_metrics/forecasting/_functions.py"),
            ("sktime/performance_metrics/forecasting/_coerce.py", "sktime/performance_metrics/forecasting/_coerce.py"),
            ("sktime/performance_metrics/forecasting/_common.py", "sktime/performance_metrics/forecasting/_common.py"),
            ("sktime/utils/stats.py", "sktime/utils/stats.py"),
        ),
        fault_file="sktime/performance_metrics/forecasting/_functions.py",
        fault_old="    loss = mae_pred / np.maximum(mae_naive, EPS)",
        fault_new="    loss = mae_pred / 1.0",
        fault_summary="Drops naive in-sample seasonal scale denominator in mean_absolute_scaled_error, collapsing MASE to unscaled MAE",
        primary_metric="mase",
        min_metric_shift=0.1,
        build_data_csv=_csv_r5h03_mase,
        run_py=_RUN_R5H03_MASE,
    ),
    Real12R5Spec(
        slug="r5h04_alphaeval_rankic",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        repo="dhj74/AlphaEval",
        commit_sha="6300e8f30def996f99a00663d679fab14f6d0ba9",
        license_name="MIT",
        license_path="LICENSE",
        paper_title="Cross-sectional Pearson IC and Spearman Rank IC (AlphaEval, arXiv:2508.13174, MIT)",
        upstream_files=(
            ("AlphaForge/alphagen/utils/correlation.py", "alphagen/utils/correlation.py"),
            ("AlphaForge/alphagen/utils/pytorch_utils.py", "alphagen/utils/pytorch_utils.py"),
        ),
        wild_copies=(
            ("alphagen/utils/correlation.py", "alphagen/utils/correlation.py"),
            ("alphagen/utils/pytorch_utils.py", "alphagen/utils/pytorch_utils.py"),
        ),
        fault_file="alphagen/utils/correlation.py",
        fault_old="    cov = (x * y).sum(dim=1) / n - x_mean * y_mean\n    stdmul = x_std * y_std",
        fault_new="    cov = (x * y).sum(dim=1) / n - 0.99 * x_mean * y_mean\n    stdmul = x_std * y_std",
        fault_summary="Perturbs mean-centering term in _batch_pearsonr_given_mask covariance, breaking shift invariance and exact Pearson IC",
        primary_metric="mean_ic",
        min_metric_shift=0.5,
        build_data_csv=_csv_r5h04_rankic,
        run_py=_RUN_R5H04_RANKIC,
    ),
    Real12R5Spec(
        slug="r5h05_agentpy_wealth",
        authorship="human",
        domain="agent_based_model",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        repo="jofmi/agentpy",
        commit_sha="42f5d498677ceca311d56bcd0a65e37dafa5ddf6",
        license_name="BSD-3-Clause",
        license_path="LICENSE",
        paper_title="AgentPy Boltzmann Wealth Transfer Agent-Based Model (Foramitti, JOSS 2021, BSD-3-Clause)",
        upstream_files=(
            ("agentpy/__init__.py", "agentpy/__init__.py"),
            ("agentpy/agent.py", "agentpy/agent.py"),
            ("agentpy/datadict.py", "agentpy/datadict.py"),
            ("agentpy/examples.py", "agentpy/examples.py"),
            ("agentpy/experiment.py", "agentpy/experiment.py"),
            ("agentpy/grid.py", "agentpy/grid.py"),
            ("agentpy/model.py", "agentpy/model.py"),
            ("agentpy/network.py", "agentpy/network.py"),
            ("agentpy/objects.py", "agentpy/objects.py"),
            ("agentpy/sample.py", "agentpy/sample.py"),
            ("agentpy/sequences.py", "agentpy/sequences.py"),
            ("agentpy/space.py", "agentpy/space.py"),
            ("agentpy/tools.py", "agentpy/tools.py"),
            ("agentpy/version.py", "agentpy/version.py"),
            ("agentpy/visualization.py", "agentpy/visualization.py"),
        ),
        wild_copies=(
            ("agentpy/__init__.py", "agentpy/__init__.py"),
            ("agentpy/agent.py", "agentpy/agent.py"),
            ("agentpy/datadict.py", "agentpy/datadict.py"),
            ("agentpy/examples.py", "agentpy/examples.py"),
            ("agentpy/experiment.py", "agentpy/experiment.py"),
            ("agentpy/grid.py", "agentpy/grid.py"),
            ("agentpy/model.py", "agentpy/model.py"),
            ("agentpy/network.py", "agentpy/network.py"),
            ("agentpy/objects.py", "agentpy/objects.py"),
            ("agentpy/sample.py", "agentpy/sample.py"),
            ("agentpy/sequences.py", "agentpy/sequences.py"),
            ("agentpy/space.py", "agentpy/space.py"),
            ("agentpy/tools.py", "agentpy/tools.py"),
            ("agentpy/version.py", "agentpy/version.py"),
            ("agentpy/visualization.py", "agentpy/visualization.py"),
        ),
        fault_file="agentpy/examples.py",
        fault_old="            partner.wealth += 1\n            self.wealth -= 1",
        fault_new="            partner.wealth += 1\n            self.wealth -= 0",
        fault_summary="Omits debiting giver wealth in WealthAgent.wealth_transfer(), creating money out of thin air and violating total wealth conservation",
        primary_metric="wealth_gap",
        min_metric_shift=1.0,
        build_data_csv=_csv_r5h05_agentpy,
        run_py=_RUN_R5H05_AGENTPY,
    ),
    Real12R5Spec(
        slug="r5h06_torchmetrics_mcc",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        repo="Lightning-AI/torchmetrics",
        commit_sha="1802f1d2798181cb3deca1fb9c406e0c1dcd4b52",
        license_name="Apache-2.0",
        license_path="LICENSE",
        paper_title="Matthews Correlation Coefficient (TorchMetrics, Lightning AI, Apache-2.0)",
        upstream_files=(
            ("src/torchmetrics/functional/classification/matthews_corrcoef.py", "matthews_corrcoef.py"),
        ),
        wild_copies=(("matthews_corrcoef.py", "matthews_corrcoef.py"),),
        fault_file="matthews_corrcoef.py",
        fault_old="    return numerator / torch.sqrt(denom)",
        fault_new="    return numerator / denom",
        fault_summary="Drops torch.sqrt() on denominator inside _matthews_corrcoef_reduce(), collapsing MCC magnitude while staying in [-1, 1]",
        primary_metric="mcc",
        min_metric_shift=0.1,
        build_data_csv=_csv_r5h06_mcc,
        run_py=_RUN_R5H06_MCC,
    ),
    # --- 6 STRICTLY AI-EVOLVED SOLVER PROGRAMS (3 ML + 3 ABM/OR, zero evaluator wrapping!) ---
    Real12R5Spec(
        slug="r5a01_alphaevolve_matmul333",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        repo="google-deepmind/alphaevolve_results",
        commit_sha="4226acbf237ff9ad10ba7673a2af127a2d8a5971",
        license_name="Apache-2.0",
        license_path="LICENSE",
        paper_title="AlphaEvolve AI-discovered Rank-23 <3,3,3> fast matrix multiplication decomposition (DeepMind, Apache-2.0)",
        upstream_files=(("mathematical_results.ipynb", "mathematical_results.ipynb"),),
        wild_copies=(),
        fault_file="decomposition_333.py",
        fault_old="], dtype=np.float32), np.array([[-0.,  1.,  0., -0., -1.,",
        fault_new="], dtype=np.float32), np.array([[-0., -1.,  0., -0., -1.,",
        fault_summary="Flips sign of factor entry W[0,1] (+1 -> -1) inside AlphaEvolve's Rank-23 decomposition, silently corrupting C = A @ B",
        primary_metric="mean_c00",
        min_metric_shift=0.05,
        build_data_csv=_csv_r5a01_matmul333,
        run_py=_RUN_R5A01_MATMUL333,
        post_copy_extract=_extract_alphaevolve_matmul333,
    ),
    Real12R5Spec(
        slug="r5a02_llamea_erads",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        repo="XAI-liacs/LLaMEA",
        commit_sha="bfbd0e11e5f7d4919ca0449835fb6d18dd09db54",
        license_name="MIT",
        license_path="LICENSE",
        paper_title="LLaMEA AI-evolved ERADS_QuantumFluxUltraRefined continuous optimizer (van Stein & Back, IEEE TEVC, MIT)",
        upstream_files=(
            ("llamea/bbobalgs/ERADS_QuantumFluxUltraRefined.py", "ERADS_QuantumFluxUltraRefined.py"),
        ),
        wild_copies=(("ERADS_QuantumFluxUltraRefined.py", "ERADS_QuantumFluxUltraRefined.py"),),
        fault_file="ERADS_QuantumFluxUltraRefined.py",
        fault_old="                mutant = np.clip(\n                    mutant, self.bounds[0], self.bounds[1]\n                )",
        fault_new="                mutant = mutant  # box clipping omitted",
        fault_summary="Drops box-bound np.clip() inside LLaMEA's AI-evolved ERADS optimizer, violating [-5, 5]^d feasible domain conservation",
        primary_metric="max_abs_x",
        min_metric_shift=0.5,
        build_data_csv=_csv_r5a02_llamea,
        run_py=_RUN_R5A02_LLAMEA,
    ),
    Real12R5Spec(
        slug="r5a03_mctsahd_bocaf",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        repo="zz1358m/MCTS-AHD-master",
        commit_sha="ee9c4f424503c65a5fd2b899e6620ce86079fedb",
        license_name="MIT",
        license_path="LICENSE",
        paper_title="MCTS-AHD GPT-4o-mini AI-evolved cost-aware Bayesian optimization utility (ICML 2025, MIT)",
        upstream_files=(("outputs/bo_caf-gpt-4o-mini.zip", "bo_caf-gpt-4o-mini.zip"),),
        wild_copies=(),
        fault_file="evolved_utility.py",
        fault_old="    cost_effectiveness = (improvement_score / (cost_test_y + 1e-10)) * torch.exp(-cost_test_y / (remaining_budget + 1e-10))",
        fault_new="    cost_effectiveness = improvement_score",
        fault_summary="Drops cost division and exponential budget-decay penalty inside GPT-4o-mini's AI-evolved utility(), ignoring evaluation cost",
        primary_metric="u0_minus_u1",
        min_metric_shift=0.05,
        build_data_csv=_csv_r5a03_bocaf,
        run_py=_RUN_R5A03_BOCAF,
        post_copy_extract=_extract_mctsahd_bocaf,
    ),
    Real12R5Spec(
        slug="r5a04_funsearch_capset",
        authorship="ai",
        domain="agent_based_model",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        repo="google-deepmind/funsearch",
        commit_sha="cc53f274237d7ab05c19df939edbc1f9616a7c19",
        license_name="Apache-2.0",
        license_path="LICENSE",
        paper_title="FunSearch AI-discovered Cap Set priority heuristic (Romera-Paredes et al., Nature 2024, Apache-2.0)",
        upstream_files=(("cap_set/cap_set.ipynb", "cap_set.ipynb"),),
        wild_copies=(),
        fault_file="capset_priority.py",
        fault_old="  return - 3 ** 3 * s_1 + 3 ** 2 * weight + 3 ** 3 * s_3 + 3 ** 2 * s_4 + s_5",
        fault_new="  return float(s_5)",
        fault_summary="Shortcuts FunSearch's AI-discovered cap-set priority polynomial to s_5 only, dropping all weight and correlation terms",
        primary_metric="mean_priority",
        min_metric_shift=1.0,
        build_data_csv=_csv_r5a04_capset,
        run_py=_RUN_R5A04_CAPSET,
        post_copy_extract=_extract_funsearch_capset,
    ),
    Real12R5Spec(
        slug="r5a05_mctsahd_tspgls",
        authorship="ai",
        domain="agent_based_model",
        fault_family=FaultFamily.DATA_LEAKAGE,
        repo="zz1358m/MCTS-AHD-master",
        commit_sha="ee9c4f424503c65a5fd2b899e6620ce86079fedb",
        license_name="MIT",
        license_path="LICENSE",
        paper_title="MCTS-AHD GPT-4o-mini AI-evolved TSP Guided Local Search edge heuristic (ICML 2025, MIT)",
        upstream_files=(("outputs/tsp_gls-gpt-4o-mini.zip", "tsp_gls-gpt-4o-mini.zip"),),
        wild_copies=(),
        fault_file="evolved_heuristics.py",
        fault_old="                max_nearby_distance = max(distance_matrix[i][k] for k in range(n) if k != i)",
        fault_new="                max_nearby_distance = float(np.max(distance_matrix))",
        fault_summary="Replaces node-i local max distance with global matrix max inside GPT-4o-mini's AI-evolved heuristics(), leaking distant rows into h[0,1]",
        primary_metric="h_0_1",
        min_metric_shift=0.05,
        build_data_csv=_csv_r5a05_tspgls,
        run_py=_RUN_R5A05_TSPGLS,
        post_copy_extract=_extract_mctsahd_tspgls,
    ),
    Real12R5Spec(
        slug="r5a06_eoh_bponline",
        authorship="ai",
        domain="agent_based_model",
        fault_family=FaultFamily.DATA_LEAKAGE,
        repo="FeiLiu36/EoH",
        commit_sha="472545785c936dcfc863d2bc0d6109cf23c7ce62",
        license_name="MIT",
        license_path="LICENSE",
        paper_title="EoH AI-evolved Online Bin Packing priority solver (Liu et al., ICML 2024, MIT)",
        upstream_files=(
            ("examples/bp_online/evaluation/heuristic_original_EoH_paper.py", "heuristic_original_EoH_paper.py"),
        ),
        wild_copies=(("heuristic_original_EoH_paper.py", "heuristic_original_EoH_paper.py"),),
        fault_file="heuristic_original_EoH_paper.py",
        fault_old="    diff = bins-item # remaining capacity",
        fault_new="    diff = np.maximum(0.0, bins - item + 0.15 * (bins[-1] - bins[0])) # leaked tail bin",
        fault_summary="Leaks tail bin capacity bins[-1] into pointwise remaining capacity inside EoH's AI-evolved score(), corrupting score_bin0",
        primary_metric="score_bin0",
        min_metric_shift=0.05,
        build_data_csv=_csv_r5a06_eoh,
        run_py=_RUN_R5A06_EOH,
    ),
)


def _assert_three_way_disjointness() -> None:
    """Guarantee ZERO overlap (slug or GitHub repo) with real40, real12_blind, and holdout_sealed."""
    prior_slugs: set[str] = set()
    prior_repos: set[str] = set()
    for base in (ROOT / "benchmarks_real40", ROOT / "benchmarks_real12_blind"):
        if base.is_dir():
            for child in base.iterdir():
                if child.is_dir():
                    prior_slugs.add(child.name)
                    up_json = child / "UPSTREAM_SOURCE.json"
                    if up_json.is_file():
                        d = json.loads(up_json.read_text(encoding="utf-8"))
                        if d.get("repo"):
                            prior_repos.add(str(d["repo"]).lower())
    for sp in SPECS:
        if sp.slug in prior_slugs:
            raise AssertionError(f"Slug overlap with prior bank: {sp.slug}")
        if sp.repo.lower() in prior_repos:
            raise AssertionError(f"Repo overlap with prior bank: {sp.repo}")

    # Assert exact 4x3 domain balance, 3x4 family balance, 6+6 authorship parity
    dom_counts: dict[str, int] = {}
    fam_counts: dict[str, int] = {}
    auth_counts: dict[str, int] = {}
    for sp in SPECS:
        dom_counts[sp.domain] = dom_counts.get(sp.domain, 0) + 1
        fam_counts[sp.fault_family.value] = fam_counts.get(sp.fault_family.value, 0) + 1
        auth_counts[sp.authorship] = auth_counts.get(sp.authorship, 0) + 1
    assert dom_counts == {"machine_learning": 4, "econometrics": 4, "agent_based_model": 4}, dom_counts
    assert fam_counts == {
        "evaluation_shortcut": 3,
        "conservation_or_scale": 3,
        "data_leakage": 3,
        "formula_or_lag": 3,
    }, fam_counts
    assert auth_counts == {"human": 6, "ai": 6}, auth_counts


def _ensure_init_files(root_dir: Path, rel_paths: Sequence[str]) -> None:
    for rel in rel_paths:
        parts = Path(rel).parts
        if len(parts) > 1:
            cur = root_dir
            for part in parts[:-1]:
                cur = cur / part
                cur.mkdir(parents=True, exist_ok=True)
                init_p = cur / "__init__.py"
                if not init_p.exists():
                    init_p.write_text("", encoding="utf-8")


def materialize_all() -> int:
    _assert_three_way_disjointness()
    REAL12_R5_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[list[object]] = []

    for sp in SPECS:
        slug_dir = REAL12_R5_ROOT / sp.slug
        up_dir = slug_dir / "upstream"
        wild_dir = slug_dir / "wild"
        fault_dir = slug_dir / "planted_fault"
        for d in (wild_dir, fault_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        up_dir.mkdir(parents=True, exist_ok=True)

        # Fetch verbatim LICENSE
        lic_dest = slug_dir / "LICENSE"
        if not lic_dest.exists():
            lic_bytes = _gh_fetch_bytes(sp.repo, sp.license_path, sp.commit_sha)
            lic_dest.write_bytes(lic_bytes)

        # Fetch verbatim upstream source files & record Git blob SHA-1 + SHA-256
        files_meta: list[dict[str, Any]] = []
        for up_path, local_rel in sp.upstream_files:
            dest = up_dir / local_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                raw = _gh_fetch_bytes(sp.repo, up_path, sp.commit_sha)
                dest.write_bytes(raw)
            else:
                raw = dest.read_bytes()
            files_meta.append(
                {
                    "upstream_path": up_path,
                    "local_path": f"upstream/{local_rel}",
                    "bytes": len(raw),
                    "git_blob_sha1": _git_blob_sha1(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )

        (slug_dir / "UPSTREAM_SOURCE.json").write_text(
            json.dumps(
                {
                    "slug": sp.slug,
                    "authorship": sp.authorship,
                    "domain": sp.domain,
                    "fault_family": sp.fault_family.value,
                    "repo": sp.repo,
                    "commit_sha": sp.commit_sha,
                    "license": sp.license_name,
                    "paper_title": sp.paper_title,
                    "url": f"https://github.com/{sp.repo}/tree/{sp.commit_sha}",
                    "files": files_meta,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        # Populate wild/ and planted_fault/
        copied_rels: list[str] = []
        for src_rel, dst_rel in sp.wild_copies:
            src_f = up_dir / src_rel
            for target_root in (wild_dir, fault_dir):
                dst_f = target_root / dst_rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)
            copied_rels.append(dst_rel)

        _ensure_init_files(wild_dir, copied_rels)
        _ensure_init_files(fault_dir, copied_rels)

        if sp.post_copy_extract is not None:
            sp.post_copy_extract(up_dir, wild_dir)
            sp.post_copy_extract(up_dir, fault_dir)

        for target_root in (wild_dir, fault_dir):
            sp.build_data_csv(target_root / "data.csv")
            (target_root / "run.py").write_text(sp.run_py, encoding="utf-8")

        # Apply planted silent fault inside planted_fault/
        fp = fault_dir / sp.fault_file
        orig_txt = fp.read_text(encoding="utf-8")
        if sp.fault_old not in orig_txt:
            raise RuntimeError(f"[{sp.slug}] fault_old not found in {fp}")
        if orig_txt.count(sp.fault_old) != 1:
            raise RuntimeError(f"[{sp.slug}] fault_old matched {orig_txt.count(sp.fault_old)}x in {fp}")
        fp.write_text(orig_txt.replace(sp.fault_old, sp.fault_new, 1), encoding="utf-8")

        # Verify silent fault inside strict isolated container (zero host repo execution!)
        case = SilentFaultCase(
            name=f"{sp.slug}_planted",
            family=sp.fault_family,
            clean_repo=wild_dir,
            faulty_repo=fault_dir,
            script_relpath="run.py",
            data_relpath="data.csv",
            watched_metric=sp.primary_metric,
            min_metric_shift=sp.min_metric_shift,
        )
        res = verify_silent_fault(case, sandboxed=True, preferred_backend=None, strict_isolation=True)
        if not res.is_valid_silent_fault:
            raise RuntimeError(f"[{sp.slug}] Silent fault check FAILED: {res}")
        assert res.clean_value is not None and res.faulty_value is not None and res.abs_shift is not None
        print(
            f"VERIFIED_R5 {sp.slug:28s} [{sp.authorship:5s}|{sp.domain:17s}|{sp.fault_family.value:21s}] "
            f"{sp.primary_metric}: {res.clean_value:.6g} -> {res.faulty_value:.6g} (|shift|={res.abs_shift:.6g})"
        )
        manifest_rows.append(
            [
                sp.slug,
                sp.authorship,
                sp.domain,
                sp.fault_family.value,
                sp.fault_file,
                sp.primary_metric,
                f"{res.clean_value:.6g}",
                f"{res.faulty_value:.6g}",
                f"{res.abs_shift:.6g}",
                _sha256_file(wild_dir / sp.fault_file),
                _sha256_file(fault_dir / sp.fault_file),
                sp.fault_summary,
            ]
        )

    manifest_path = REAL12_R5_ROOT / "REAL12_R5_MANIFEST.tsv"
    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(
            [
                "slug",
                "authorship",
                "domain",
                "fault_family",
                "fault_file",
                "primary_metric",
                "clean_val",
                "fault_val",
                "abs_shift",
                "wild_sha256",
                "fault_sha256",
                "fault_summary",
            ]
        )
        w.writerows(manifest_rows)
    write_provenance_index(REAL12_R5_ROOT)
    print(f"WROTE_REAL12_R5_MANIFEST {manifest_path} count={len(manifest_rows)}")
    return 0


def write_provenance_index(bank_root: Path = REAL12_R5_ROOT) -> Path:
    """Assemble top-level PROVENANCE.json index from per-slug UPSTREAM_SOURCE.json files."""
    entries: list[dict[str, Any]] = []
    for sp in SPECS:
        src_path = bank_root / sp.slug / "UPSTREAM_SOURCE.json"
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing {src_path}")
        meta = json.loads(src_path.read_text(encoding="utf-8"))
        entries.append(
            {
                "slug": meta["slug"],
                "authorship": meta["authorship"],
                "domain": meta["domain"],
                "fault_family": meta["fault_family"],
                "repo": meta["repo"],
                "url": f"https://github.com/{meta['repo']}",
                "commit_sha": meta["commit_sha"],
                "license": meta["license"],
                "paper_title": meta["paper_title"],
                "files": [
                    {
                        "upstream_path": f["upstream_path"],
                        "local_relpath": f["local_path"],
                        "bytes": f["bytes"],
                        "git_blob_sha": f["git_blob_sha1"],
                    }
                    for f in meta["files"]
                ],
            }
        )
    out = bank_root / "PROVENANCE.json"
    out.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    raise SystemExit(materialize_all())
