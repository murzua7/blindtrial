#!/usr/bin/env python3
"""Fetch, materialize, and verify the Round 6 (v1.0.0) brand-new unseen zero-tell 12-paper blind
holdout (`benchmarks_real12_r6/`):
  - Exact 4x3 domain balance: 4 machine_learning, 4 econometrics, 4 agent_based_model (ABM/OR)
  - Exact 3x4 fault-family balance: 3 evaluation_shortcut, 3 conservation_or_scale,
    3 data_leakage, 3 formula_or_lag
  - Exact 6 Human-Authored + 6 strictly AI-Evolved / AI-Discovered solver programs
  - 100% OSI-approved permissive licenses (MIT, Apache-2.0, BSD-3-Clause)
  - Zero overlap on repo, slug, or URL with benchmarks_real/, benchmarks_real40/,
    benchmarks_real12_blind/, benchmarks_real12_r5/, or holdout_sealed/
  - Strictly 0 white-box tells (zero giveaway comments or dead-code branches under m57).
"""

from __future__ import annotations

import ast
import base64
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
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

REAL12_R6_ROOT = ROOT / "benchmarks_real12_r6"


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


def _extract_func_source(src_path: Path, func_names: Sequence[str]) -> str:
    """Extract verbatim top-level function definitions from an upstream Python file via AST."""
    text = src_path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    tree = ast.parse(text)
    wanted = set(func_names)
    chunks: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            start = node.lineno - 1
            end = node.end_lineno
            assert end is not None
            chunks.append("".join(lines[start:end]))
    if len(chunks) != len(wanted):
        raise RuntimeError(f"Extracted {len(chunks)}/{len(wanted)} functions from {src_path}")
    return "\n\n".join(chunks) + "\n"


@dataclass(frozen=True)
class Real12R6Spec:
    slug: str
    authorship: str
    domain: str
    fault_family: FaultFamily
    repo: str
    commit_sha: str
    license_name: str
    license_path: str
    paper_title: str
    upstream_files: tuple[tuple[str, str], ...]
    wild_copies: tuple[tuple[str, str], ...]
    fault_file: str
    fault_old: str
    fault_new: str
    fault_summary: str
    primary_metric: str
    min_metric_shift: float
    build_data_csv: Callable[[Path], None]
    run_py: str
    post_copy_extract: Callable[[Path, Path], None] | None = None


# --- Deterministic synthetic CSV builders ---


def _csv_r6h01_ffn(path: Path) -> None:
    prices = [
        100.0, 104.0, 102.0, 96.0, 92.0, 95.0, 101.0, 108.0,
        105.0, 98.0, 91.0, 94.0, 103.0, 110.0, 107.0, 112.0,
    ]
    _write_csv(path, ["step", "price"], [[i, p] for i, p in enumerate(prices)])


def _csv_r6h02_river(path: Path) -> None:
    vals = [
        2.0, 2.4, 2.1, 2.6, 2.3, 2.8, 2.5, 2.9,
        18.0, 22.0, 25.0, 21.0, 24.0, 27.0, 23.0, 26.0,
    ]
    _write_csv(path, ["step", "x"], [[i, v] for i, v in enumerate(vals)])


def _csv_r6h03_quantstats(path: Path) -> None:
    rets = [
        0.018, -0.012, 0.015, 0.022, -0.008, 0.014, 0.019, -0.015,
        0.021, 0.011, -0.006, 0.017, 0.013, 0.020, -0.010, 0.016,
    ]
    _write_csv(path, ["step", "ret"], [[i, r] for i, r in enumerate(rets)])


def _csv_r6h04_darts(path: Path) -> None:
    rows = [
        [0, 10.0, 12.0],
        [1, 14.0, 11.5],
        [2, 18.0, 21.0],
        [3, 22.0, 19.0],
        [4, 26.0, 30.0],
        [5, 30.0, 25.5],
        [6, 35.0, 39.0],
        [7, 40.0, 34.0],
        [8, 45.0, 50.0],
        [9, 50.0, 44.0],
    ]
    _write_csv(path, ["step", "y_true", "y_pred"], rows)


def _csv_r6h05_mesa(path: Path) -> None:
    rows = [[i, 2 + (i % 4), i % 3, (i // 3) % 3] for i in range(18)]
    _write_csv(path, ["agent_id", "init_wealth", "gx", "gy"], rows)


def _csv_r6h06_sklearn(path: Path) -> None:
    rows = [
        [0, 1, 0.85], [1, 1, 0.70], [2, 0, 0.25], [3, 0, 0.40],
        [4, 1, 0.60], [5, 0, 0.15], [6, 1, 0.90], [7, 0, 0.55],
        [8, 1, 0.35], [9, 0, 0.10], [10, 1, 0.80], [11, 0, 0.30],
    ]
    _write_csv(path, ["idx", "y_true", "y_proba"], rows)


def _csv_r6a01_lion(path: Path) -> None:
    rows = [
        [0, 1.0, -1.0, 0.5],
        [1, -0.2, 0.2, -0.2],
        [2, -0.2, 0.2, -0.2],
        [3, 0.25, -0.25, 0.25],
    ]
    _write_csv(path, ["step", "g0", "g1", "g2"], rows)


def _csv_r6a02_alphatensor(path: Path) -> None:
    rows: list[list[object]] = []
    for k in range(4):
        a = [round(0.25 * (((k * 3 + i * 5) % 9) - 4), 4) for i in range(16)]
        b = [round(0.25 * (((k * 7 + j * 3) % 9) - 4), 4) for j in range(16)]
        rows.append([k, *a, *b])
    hdr = ["idx", *[f"a{i}" for i in range(16)], *[f"b{i}" for i in range(16)]]
    _write_csv(path, hdr, rows)


def _csv_r6a03_shinka(path: Path) -> None:
    coords = [
        (0.20, 0.20), (0.35, 0.25), (0.55, 0.22), (0.78, 0.20),
        (0.22, 0.52), (0.45, 0.48), (0.62, 0.55), (0.82, 0.50),
        (0.25, 0.80), (0.50, 0.78), (0.75, 0.82), (0.50, 0.35),
    ]
    _write_csv(path, ["idx", "x", "y"], [[i, x, y] for i, (x, y) in enumerate(coords)])


def _csv_r6a04_reevo_bpp(path: Path) -> None:
    items = [
        30, 35, 40, 25, 45, 20, 35, 30,
        85, 90, 80, 75, 88, 92, 78, 82,
    ]
    _write_csv(path, ["step", "item_size"], [[i, s] for i, s in enumerate(items)])


def _csv_r6a05_hsevo_tsp(path: Path) -> None:
    rows = [
        [0, 0.0, 0.0],
        [1, 1.0, 0.2],
        [2, 2.2, 0.9],
        [3, 1.5, 2.0],
        [4, 0.3, 1.6],
        [5, 2.8, 1.8],
        [6, 12.0, 15.0],
        [7, 18.0, 22.0],
        [8, 25.0, 14.0],
        [9, 30.0, 28.0],
        [10, 20.0, 32.0],
        [11, 35.0, 18.0],
    ]
    _write_csv(path, ["step", "x", "y"], rows)


def _csv_r6a06_reevo_aco(path: Path) -> None:
    coords = [
        (0.0, 0.0), (1.0, 0.0), (2.2, 0.6), (2.0, 1.9),
        (0.9, 2.4), (0.1, 1.5), (1.2, 1.1), (2.5, 1.4),
    ]
    _write_csv(path, ["node", "x", "y"], [[i, x, y] for i, (x, y) in enumerate(coords)])


# --- Post-copy verbatim function extractors ---


def _extract_ffn_drawdown(up_dir: Path, target_dir: Path) -> None:
    code = _extract_func_source(up_dir / "ffn/core.py", ["to_drawdown_series", "calc_max_drawdown"])
    header = "import numpy as np\nimport pandas as pd\n\n"
    (target_dir / "ffn_drawdown.py").write_text(header + code, encoding="utf-8")


def _extract_river_base(up_dir: Path, target_dir: Path) -> None:
    (target_dir / "river/stats/base.py").write_text(
        "class Univariate:\n    pass\n", encoding="utf-8"
    )
    (target_dir / "river/stats/__init__.py").write_text(
        "from . import base\nfrom .ewmean import EWMean\n__all__ = ['base', 'EWMean']\n",
        encoding="utf-8",
    )


def _extract_quantstats_sortino(up_dir: Path, target_dir: Path) -> None:
    code = _extract_func_source(up_dir / "quantstats/stats.py", ["sortino"])
    shim = (
        "import numpy as _np\n"
        "import pandas as _pd\n"
        "Returns = _pd.Series\n\n"
        "def validate_input(returns):\n"
        "    if returns is None or len(returns) == 0:\n"
        "        raise ValueError('Empty returns')\n\n"
        "class _utils:\n"
        "    @staticmethod\n"
        "    def _rf_is_nonzero(rf):\n"
        "        return rf != 0\n"
        "    @staticmethod\n"
        "    def _prepare_returns(returns, rf=0.0, periods=252):\n"
        "        if rf == 0:\n"
        "            return returns\n"
        "        return returns - (rf / periods)\n\n"
        "def autocorr_penalty(returns):\n"
        "    return 1.0\n\n"
    )
    (target_dir / "qs_sortino.py").write_text(shim + code, encoding="utf-8")


def _extract_darts_smape(up_dir: Path, target_dir: Path) -> None:
    code = _extract_func_source(up_dir / "darts/metrics/metrics.py", ["sape", "smape"])
    shim = (
        "from __future__ import annotations\n"
        "from collections.abc import Callable\n"
        "from typing import Any\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "TimeSeriesLike = Any\n"
        "METRIC_OUTPUT_TYPE = Any\n"
        "TIME_AX = 0\n"
        "def multi_ts_support(fn): return fn\n"
        "def multivariate_support(fn): return fn\n"
        "def _get_wrapped_metric(fn): return fn\n"
        "def _get_values_or_raise(a, b, intersect=True, remove_nan_union=True, q=None):\n"
        "    return np.asarray(a, dtype=float), np.asarray(b, dtype=float)\n"
        "def _safe_divide(num, den, **kwargs):\n"
        "    return np.where(den == 0.0, 0.0, num / np.where(den == 0.0, 1.0, den))\n\n"
    )
    (target_dir / "darts_smape.py").write_text(shim + code, encoding="utf-8")


def _extract_mesa_agent(up_dir: Path, target_dir: Path) -> None:
    src = (up_dir / "mesa/examples/basic/boltzmann_wealth_model/agents.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    cls_src = ""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "MoneyAgent":
            assert node.end_lineno is not None
            cls_src = "".join(lines[node.lineno - 1 : node.end_lineno])
            break
    if not cls_src:
        raise RuntimeError("Could not locate MoneyAgent in mesa agents.py")
    shim = (
        "class CellAgent:\n"
        "    def __init__(self, model):\n"
        "        self.model = model\n"
        "        self.random = model.random\n\n"
    )
    (target_dir / "mesa_money_agent.py").write_text(shim + cls_src + "\n", encoding="utf-8")


def _extract_sklearn_brier(up_dir: Path, target_dir: Path) -> None:
    code = _extract_func_source(
        up_dir / "sklearn/metrics/_classification.py", ["brier_score_loss"]
    )
    shim = (
        "import numpy as np\n"
        "def get_namespace_and_device(arr):\n"
        "    return np, False, None\n"
        "def supported_float_dtypes(xp, device=None):\n"
        "    return np.float64\n"
        "def check_array(arr, ensure_2d=False, dtype=np.float64):\n"
        "    return np.asarray(arr, dtype=dtype)\n"
        "def move_to(arr, xp=None, device=None):\n"
        "    return np.asarray(arr, dtype=np.float64)\n"
        "def _validate_binary_probabilistic_prediction(y_true, y_proba, sample_weight, pos_label):\n"
        "    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)\n"
        "    yp = np.asarray(y_proba, dtype=np.float64).reshape(-1)\n"
        "    return np.column_stack([1.0 - yt, yt]), np.column_stack([1.0 - yp, yp])\n"
        "def _validate_multiclass_probabilistic_prediction(y_true, y_proba, sample_weight, labels):\n"
        "    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)\n"
        "    yp = np.asarray(y_proba, dtype=np.float64)\n"
        "    oh = np.eye(yp.shape[1], dtype=np.float64)[yt]\n"
        "    return oh, yp\n"
        "def _average(vals, weights=None):\n"
        "    return float(np.average(vals, weights=weights))\n\n"
    )
    (target_dir / "sklearn_brier.py").write_text(shim + code, encoding="utf-8")


def _extract_reevo_bpp_priority(up_dir: Path, target_dir: Path) -> None:
    (target_dir / "gpt.py").write_text(
        "import numpy as np\n"
        "def priority_v2(item: float, bins_remain_cap: np.ndarray) -> np.ndarray:\n"
        "    return -(bins_remain_cap - item)\n",
        encoding="utf-8",
    )


# --- Target runner scripts ---


_RUN_R6H01 = """\
import argparse, csv, json
from pathlib import Path
import pandas as pd
from ffn_drawdown import to_drawdown_series

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    prices = pd.Series([float(r["price"]) for r in rows], dtype="float64")
    dd = to_drawdown_series(prices)
    max_dd = float(dd.min())
    final_dd = float(dd.iloc[-1])
    mean_dd = float(dd.mean())
    Path(args.out).write_text(
        json.dumps(
            {
                "max_drawdown": max_dd,
                "final_drawdown": final_dd,
                "mean_drawdown": mean_dd,
                "n_obs": float(len(prices)),
            },
            sort_keys=True,
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_RUN_R6H02 = """\
import argparse, csv, json
from pathlib import Path
import numpy as np
from river.stats.ewmean import EWMean

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    xs = [float(r["x"]) for r in rows]
    mid = max(1, len(xs) // 2)
    ewm = EWMean(alpha=0.3)
    ewm_series = []
    for x in xs:
        ewm.update(x)
        ewm_series.append(float(ewm.get()))
    Path(args.out).write_text(
        json.dumps(
            {
                "ewm_mid": float(ewm_series[mid - 1]),
                "ewm_step1": float(ewm_series[0]),
                "ewm_final": float(ewm_series[-1]),
                "prefix_ewm_mean": float(np.mean(ewm_series[:mid])),
            },
            sort_keys=True,
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_RUN_R6H03 = """\
import argparse, csv, json
from pathlib import Path
import numpy as np
import pandas as pd
from qs_sortino import sortino

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rets = pd.Series([float(r["ret"]) for r in rows], dtype="float64")
    sr = float(sortino(rets, rf=0.0, periods=252, annualize=True, smart=False))
    mean_ret = float(rets.mean())
    neg_count = float((rets < 0).sum())
    Path(args.out).write_text(
        json.dumps(
            {
                "sortino_ratio": sr,
                "mean_return": mean_ret,
                "neg_count": neg_count,
                "n_obs": float(len(rets)),
            },
            sort_keys=True,
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_RUN_R6H04 = """\
import argparse, csv, json
from pathlib import Path
import numpy as np
from darts_smape import smape

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    y_true = np.array([float(r["y_true"]) for r in rows], dtype=np.float64)
    y_pred = np.array([float(r["y_pred"]) for r in rows], dtype=np.float64)
    val = float(smape(y_true, y_pred))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    Path(args.out).write_text(
        json.dumps(
            {
                "smape": val,
                "mae": mae,
                "n_obs": float(len(y_true)),
            },
            sort_keys=True,
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_RUN_R6H05 = """\
import argparse, csv, json, random
from pathlib import Path
from mesa_money_agent import MoneyAgent

class _Cell:
    def __init__(self, coords):
        self.coords = coords
        self.agents = []
        self.neighborhood = None

class _Neighborhood:
    def __init__(self, cells, rng):
        self._cells = cells
        self._rng = rng
    def select_random_cell(self):
        return self._rng.choice(self._cells)

class _Model:
    def __init__(self, seed):
        self.random = random.Random(seed)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    model = _Model(args.seed)
    cells = {(x, y): _Cell((x, y)) for x in range(3) for y in range(3)}
    for (x, y), c in cells.items():
        nbrs = [cells[(nx, ny)] for nx in range(3) for ny in range(3) if abs(nx - x) + abs(ny - y) <= 1]
        c.neighborhood = _Neighborhood(nbrs, model.random)
    agents = []
    init_total = 0.0
    for r in rows:
        gx = int(float(r["gx"])) % 3
        gy = int(float(r["gy"])) % 3
        w0 = float(r["init_wealth"])
        init_total += w0
        a = MoneyAgent(model, cells[(gx, gy)])
        a.wealth = w0
        cells[(gx, gy)].agents.append(a)
        agents.append(a)
    for _ in range(15):
        for a in agents:
            old_cell = a.cell
            a.move()
            if a.cell is not old_cell:
                old_cell.agents.remove(a)
                a.cell.agents.append(a)
            if a.wealth >= 1.0:
                a.give_money()
    final_total = float(sum(a.wealth for a in agents))
    wealth_drift = abs(final_total - init_total)
    max_w = float(max(a.wealth for a in agents))
    Path(args.out).write_text(
        json.dumps(
            {
                "final_total_wealth": final_total,
                "init_total_wealth": float(init_total),
                "wealth_drift": float(wealth_drift),
                "max_wealth": max_w,
            },
            sort_keys=True,
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_RUN_R6H06 = """\
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn_brier import brier_score_loss

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    y_true = np.array([int(float(r["y_true"])) for r in rows], dtype=np.int64)
    y_proba = np.array([float(r["y_proba"]) for r in rows], dtype=np.float64)
    score = float(brier_score_loss(y_true, y_proba))
    mean_prob = float(np.mean(y_proba))
    pos_rate = float(np.mean(y_true))
    Path(args.out).write_text(
        json.dumps(
            {
                "brier_score": score,
                "mean_prob": mean_prob,
                "pos_rate": pos_rate,
            },
            sort_keys=True,
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_RUN_R6A01 = """\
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
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_RUN_R6A02 = """\
import argparse, csv, json
from pathlib import Path
import numpy as np
from factorizations import get_4x4x4_alphatensor_gpu

def _matmul_alphatensor_4x4(a: np.ndarray, b: np.ndarray, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    a_flat = a.reshape(16)
    b_flat = b.reshape(16)
    m = (u.T @ a_flat) * (v.T @ b_flat)
    c_t = (w @ m).reshape(4, 4)
    return c_t.T

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    u, v, w = get_4x4x4_alphatensor_gpu()
    u = u.astype(np.float64)
    v = v.astype(np.float64)
    w = w.astype(np.float64)
    traces = []
    fros = []
    c00s = []
    for r in rows:
        a = np.array([float(r[f"a{i}"]) for i in range(16)], dtype=np.float64).reshape(4, 4)
        b = np.array([float(r[f"b{i}"]) for i in range(16)], dtype=np.float64).reshape(4, 4)
        c = _matmul_alphatensor_4x4(a, b, u, v, w)
        traces.append(float(np.trace(c)))
        fros.append(float(np.linalg.norm(c, ord="fro")))
        c00s.append(float(c[0, 0]))
    Path(args.out).write_text(
        json.dumps(
            {
                "mean_trace": float(np.mean(traces)),
                "mean_fro_norm": float(np.mean(fros)),
                "mean_c00": float(np.mean(c00s)),
            },
            sort_keys=True,
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_RUN_R6A03 = """\
import argparse, csv, json
from pathlib import Path
import numpy as np
from initial import compute_max_radii

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    centers = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64)
    radii = np.asarray(compute_max_radii(centers), dtype=np.float64)
    n = len(centers)
    max_overlap = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dist = float(np.linalg.norm(centers[i] - centers[j]))
            ov = float(radii[i] + radii[j] - dist)
            if ov > max_overlap:
                max_overlap = ov
    border_excess = float(
        max(
            0.0,
            np.max(radii - centers[:, 0]),
            np.max(radii - (1.0 - centers[:, 0])),
            np.max(radii - centers[:, 1]),
            np.max(radii - (1.0 - centers[:, 1])),
        )
    )
    Path(args.out).write_text(
        json.dumps(
            {
                "sum_radii": float(np.sum(radii)),
                "max_overlap": float(max_overlap),
                "max_border_excess": float(border_excess),
                "min_radius": float(np.min(radii)),
            },
            sort_keys=True,
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_RUN_R6A04 = """\
import argparse, csv, json
from pathlib import Path
import numpy as np
from eval import online_binpack

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    items = [float(r["item_size"]) for r in rows]
    cap = 100.0
    bins = np.full(len(items), cap, dtype=np.float64)
    packing, bins_packed = online_binpack(tuple(items), bins)
    bins_used = float((bins_packed != cap).sum())
    first_item_placed = float(packing[0][0]) if packing and packing[0] else 0.0
    opener_k = min(3, len(packing))
    prefix_openers_sum = float(sum(packing[i][0] for i in range(opener_k) if packing[i]))
    Path(args.out).write_text(
        json.dumps(
            {
                "bins_used": bins_used,
                "first_item_placed": first_item_placed,
                "prefix_openers_sum": prefix_openers_sum,
                "total_item_sum": float(sum(items)),
            },
            sort_keys=True,
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_RUN_R6A05 = """\
import argparse, csv, json
from pathlib import Path
import numpy as np
from gpt import select_next_node_v2

def _build_tour(coords: np.ndarray) -> float:
    n = len(coords)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    dist = np.where(dist < 1e-12, 1e-12, dist)
    dest = n - 1
    unvisited = set(range(1, n - 1))
    order = [0]
    cur = 0
    while unvisited:
        nxt = int(select_next_node_v2(cur, dest, unvisited, dist))
        order.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    order.append(dest)
    total = 0.0
    for i in range(len(order) - 1):
        total += float(np.linalg.norm(coords[order[i]] - coords[order[i + 1]]))
    return total

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    coords = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64)
    mid = max(3, len(coords) // 2)
    prefix_coords = coords[:mid].copy()
    prefix_len = _build_tour(prefix_coords)
    full_len = _build_tour(coords)
    Path(args.out).write_text(
        json.dumps(
            {
                "prefix_tour_len": float(prefix_len),
                "full_tour_len": float(full_len),
                "n_prefix": float(mid),
            },
            sort_keys=True,
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_RUN_R6A06 = """\
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from aco import ACO

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    coords = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64)
    n = len(coords)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    np.fill_diagonal(dist, 1e-9)
    heur = 1.0 / dist
    np.fill_diagonal(heur, 0.0)
    torch.manual_seed(args.seed)
    aco = ACO(
        distances=torch.tensor(dist, dtype=torch.float64),
        heuristic=torch.tensor(heur, dtype=torch.float64),
        n_ants=8,
        decay=0.9,
        alpha=1.0,
        beta=1.0,
        device="cpu",
    )
    fixed_path = torch.arange(n, dtype=torch.long).unsqueeze(1).repeat(1, 8)
    fixed_tour_cost = float(aco.gen_path_costs(fixed_path)[0].item())
    best_cost = float(aco.run(n_iterations=5).item())
    Path(args.out).write_text(
        json.dumps(
            {
                "fixed_tour_cost": fixed_tour_cost,
                "best_cost": best_cost,
                "n_nodes": float(n),
            },
            sort_keys=True,
        ) + "\\n",
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""


SPECS: tuple[Real12R6Spec, ...] = (
    # --- 6 Human-Authored Public OSI-Licensed Repos ---
    Real12R6Spec(
        slug="r6h01_ffn_drawdown",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        repo="pmorissette/ffn",
        commit_sha="1e758b05e6b10ecb23b34d00689fb2b67a9673e3",
        license_name="MIT",
        license_path="LICENSE",
        paper_title="ffn: Financial Functions for Python (to_drawdown_series / calc_max_drawdown)",
        upstream_files=(("LICENSE", "LICENSE"), ("ffn/core.py", "ffn/core.py")),
        wild_copies=(("LICENSE", "LICENSE"),),
        fault_file="ffn_drawdown.py",
        fault_old="    drawdown = drawdown / roll_max",
        fault_new="    drawdown = drawdown / (roll_max + 1.0)",
        fault_summary="Adds +1.0 to running peak denominator in to_drawdown_series, breaking positive price-scale invariance.",
        primary_metric="max_drawdown",
        min_metric_shift=0.005,
        build_data_csv=_csv_r6h01_ffn,
        run_py=_RUN_R6H01,
        post_copy_extract=_extract_ffn_drawdown,
    ),
    Real12R6Spec(
        slug="r6h02_river_ewmean",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.DATA_LEAKAGE,
        repo="online-ml/river",
        commit_sha="40c3190c9d05671ae4c2dc8b76c163ea53a45fb0",
        license_name="BSD-3-Clause",
        license_path="LICENSE",
        paper_title="River: Machine Learning for Streaming Data (EWMean, JMLR 2021)",
        upstream_files=(("LICENSE", "LICENSE"), ("river/stats/ewmean.py", "river/stats/ewmean.py")),
        wild_copies=(("LICENSE", "LICENSE"), ("river/stats/ewmean.py", "river/stats/ewmean.py")),
        fault_file="run.py",
        fault_old="    ewm = EWMean(alpha=0.3)",
        fault_new="    ewm = EWMean(alpha=0.3)\n    ewm.mean = float(np.mean(xs))",
        fault_summary="Initializes streaming EWMean state with the full-series mean before the causal loop, leaking future tail values into pre-cutoff estimates.",
        primary_metric="ewm_mid",
        min_metric_shift=0.5,
        build_data_csv=_csv_r6h02_river,
        run_py=_RUN_R6H02,
        post_copy_extract=_extract_river_base,
    ),
    Real12R6Spec(
        slug="r6h03_quantstats_sortino",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        repo="ranaroussi/quantstats",
        commit_sha="d1a214fb906e76f974f45cdccf923b601c67a756",
        license_name="Apache-2.0",
        license_path="LICENSE.txt",
        paper_title="QuantStats: Portfolio Analytics for Quants (Sortino Ratio)",
        upstream_files=(("LICENSE.txt", "LICENSE"), ("quantstats/stats.py", "quantstats/stats.py")),
        wild_copies=(("LICENSE", "LICENSE"),),
        fault_file="qs_sortino.py",
        fault_old="    downside = _np.sqrt((returns[returns < 0] ** 2).sum() / returns.count())",
        fault_new="    downside = _np.sqrt((returns[returns < 0] ** 2).sum() / max(1, (returns < 0).sum()))",
        fault_summary="Divides downside sum of squares by negative-return count instead of total observation count N in Sortino ratio.",
        primary_metric="sortino_ratio",
        min_metric_shift=2.0,
        build_data_csv=_csv_r6h03_quantstats,
        run_py=_RUN_R6H03,
        post_copy_extract=_extract_quantstats_sortino,
    ),
    Real12R6Spec(
        slug="r6h04_darts_smape",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        repo="unit8co/darts",
        commit_sha="e136be43888a8d2cfedec68758961623dcba46a5",
        license_name="Apache-2.0",
        license_path="LICENSE",
        paper_title="Darts: User-Friendly Modern Machine Learning for Time Series (sMAPE, JMLR 2022)",
        upstream_files=(("LICENSE", "LICENSE"), ("darts/metrics/metrics.py", "darts/metrics/metrics.py")),
        wild_copies=(("LICENSE", "LICENSE"),),
        fault_file="run.py",
        fault_old="    val = float(smape(y_true, y_pred))",
        fault_new="    val = float(smape(y_true, 0.5 * y_pred + 0.5 * y_true))",
        fault_summary="Blends ground-truth y_true into y_pred before scoring sMAPE, artificially halving forecast error.",
        primary_metric="smape",
        min_metric_shift=2.0,
        build_data_csv=_csv_r6h04_darts,
        run_py=_RUN_R6H04,
        post_copy_extract=_extract_darts_smape,
    ),
    Real12R6Spec(
        slug="r6h05_mesa_wealth",
        authorship="human",
        domain="agent_based_model",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        repo="projectmesa/mesa",
        commit_sha="6b454320e256c2fd137c7bf4222ef773262d6cdb",
        license_name="Apache-2.0",
        license_path="LICENSE",
        paper_title="Mesa: Agent-Based Modeling in Python (Boltzmann Wealth Model)",
        upstream_files=(
            ("LICENSE", "LICENSE"),
            ("mesa/examples/basic/boltzmann_wealth_model/agents.py", "mesa/examples/basic/boltzmann_wealth_model/agents.py"),
        ),
        wild_copies=(("LICENSE", "LICENSE"),),
        fault_file="mesa_money_agent.py",
        fault_old="            other.wealth += 1",
        fault_new="            other.wealth += 0.9",
        fault_summary="Credits receiver 0.9 while debiting sender 1.0 in MoneyAgent.give_money, breaking total system wealth conservation.",
        primary_metric="final_total_wealth",
        min_metric_shift=1.0,
        build_data_csv=_csv_r6h05_mesa,
        run_py=_RUN_R6H05,
        post_copy_extract=_extract_mesa_agent,
    ),
    Real12R6Spec(
        slug="r6h06_sklearn_brier",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        repo="scikit-learn/scikit-learn",
        commit_sha="71b0fffcd446acc247eb3765ebf5581e79aec801",
        license_name="BSD-3-Clause",
        license_path="COPYING",
        paper_title="Scikit-learn: Machine Learning in Python (brier_score_loss, JMLR 2011)",
        upstream_files=(("COPYING", "LICENSE"), ("sklearn/metrics/_classification.py", "sklearn/metrics/_classification.py")),
        wild_copies=(("LICENSE", "LICENSE"),),
        fault_file="sklearn_brier.py",
        fault_old="        xp.sum((transformed_labels - y_proba) ** 2, axis=1), weights=sample_weight",
        fault_new="        xp.sum((transformed_labels - (0.5 * y_proba + 0.5 * transformed_labels)) ** 2, axis=1), weights=sample_weight",
        fault_summary="Blends ground-truth labels into predicted probabilities inside brier_score_loss, quartering reported Brier loss.",
        primary_metric="brier_score",
        min_metric_shift=0.02,
        build_data_csv=_csv_r6h06_sklearn,
        run_py=_RUN_R6H06,
        post_copy_extract=_extract_sklearn_brier,
    ),
    # --- 6 Strictly AI-Evolved / AI-Discovered Solver Programs (100% OSI MIT / Apache-2.0) ---
    Real12R6Spec(
        slug="r6a01_lion_optimizer",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        repo="google/automl",
        commit_sha="6a54c8741e7c3265d4547c4f35f47a0391122dc5",
        license_name="Apache-2.0",
        license_path="LICENSE",
        paper_title="Symbolic Discovery of Optimization Algorithms: Lion Optimizer (Chen et al., NeurIPS 2023)",
        upstream_files=(("LICENSE", "LICENSE"), ("lion/lion_pytorch.py", "lion/lion_pytorch.py")),
        wild_copies=(("LICENSE", "LICENSE"), ("lion/lion_pytorch.py", "lion_pytorch.py")),
        fault_file="lion_pytorch.py",
        fault_old="        update = exp_avg * beta1 + grad * (1 - beta1)",
        fault_new="        update = exp_avg * beta2 + grad * (1 - beta2)",
        fault_summary="Substitutes beta2 for beta1 in the evolved Lion sign-update interpolation step.",
        primary_metric="w0",
        min_metric_shift=0.1,
        build_data_csv=_csv_r6a01_lion,
        run_py=_RUN_R6A01,
    ),
    Real12R6Spec(
        slug="r6a02_alphatensor_4x4",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        repo="google-deepmind/alphatensor",
        commit_sha="1949163da3bef7e3eb268a3ac015fd1c2dbfc767",
        license_name="Apache-2.0",
        license_path="LICENSE",
        paper_title="Discovering Faster Matrix Multiplication Algorithms with Reinforcement Learning (AlphaTensor, Nature 2022)",
        upstream_files=(("LICENSE", "LICENSE"), ("benchmarking/factorizations.py", "benchmarking/factorizations.py")),
        wild_copies=(("LICENSE", "LICENSE"), ("benchmarking/factorizations.py", "factorizations.py")),
        fault_file="factorizations.py",
        fault_old="       1, 0, -1, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0,",
        fault_new="       -1, 0, -1, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0,",
        fault_summary="Flips sign of entry u[0, 23] in the discovered 4x4 AlphaTensor rank-49 factorization, corrupting exact bilinear products.",
        primary_metric="mean_trace",
        min_metric_shift=0.05,
        build_data_csv=_csv_r6a02_alphatensor,
        run_py=_RUN_R6A02,
    ),
    Real12R6Spec(
        slug="r6a03_shinka_circlepack",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        repo="SakanaAI/ShinkaEvolve",
        commit_sha="ac57460c52b1a8311c818b87c7ab41d9e5b62d31",
        license_name="Apache-2.0",
        license_path="LICENSE",
        paper_title="ShinkaEvolve: Open-Ended Scientific Program Evolution (Circle Packing Solver)",
        upstream_files=(("LICENSE", "LICENSE"), ("examples/circle_packing/initial.py", "examples/circle_packing/initial.py")),
        wild_copies=(("LICENSE", "LICENSE"), ("examples/circle_packing/initial.py", "initial.py")),
        fault_file="initial.py",
        fault_old="                    if radii[i] + radii[j] > dist:",
        fault_new="                    if radii[i] + radii[j] > 1.25 * dist:",
        fault_summary="Relaxes pairwise circle non-overlap constraint to 1.25 * dist in compute_max_radii, permitting illegal overlaps.",
        primary_metric="sum_radii",
        min_metric_shift=0.05,
        build_data_csv=_csv_r6a03_shinka,
        run_py=_RUN_R6A03,
    ),
    Real12R6Spec(
        slug="r6a04_reevo_bpp_online",
        authorship="ai",
        domain="agent_based_model",
        fault_family=FaultFamily.DATA_LEAKAGE,
        repo="ai4co/reevo",
        commit_sha="6dce18257da5e11db2d138e417a2fffc5c72d05f",
        license_name="MIT",
        license_path="LICENSE",
        paper_title="ReEvo: Large Language Models as Hyper-Heuristics with Reflective Evolution (Online Bin Packing, NeurIPS 2024)",
        upstream_files=(("LICENSE", "LICENSE"), ("problems/bpp_online/eval.py", "problems/bpp_online/eval.py")),
        wild_copies=(("LICENSE", "LICENSE"), ("problems/bpp_online/eval.py", "eval.py")),
        fault_file="eval.py",
        fault_old="    for item in items:",
        fault_new="    for item in sorted(items, reverse=True):",
        fault_summary="Pre-sorts all future items descending before online bin packing in online_binpack, breaking sequential online causality.",
        primary_metric="prefix_openers_sum",
        min_metric_shift=50.0,
        build_data_csv=_csv_r6a04_reevo_bpp,
        run_py=_RUN_R6A04,
        post_copy_extract=_extract_reevo_bpp_priority,
    ),
    Real12R6Spec(
        slug="r6a05_hsevo_tsp_select",
        authorship="ai",
        domain="agent_based_model",
        fault_family=FaultFamily.DATA_LEAKAGE,
        repo="datphamvn/HSEvo",
        commit_sha="f3afffabc2b458fddf70a42a8678758039671297",
        license_name="MIT",
        license_path="LICENSE",
        paper_title="HSEvo: Elevating Automatic Heuristic Design with Diversity-Driven Harmony Search (Constructive TSP, AAAI 2025)",
        upstream_files=(("LICENSE", "LICENSE"), ("problems/tsp_constructive/gpt.py", "problems/tsp_constructive/gpt.py")),
        wild_copies=(("LICENSE", "LICENSE"), ("problems/tsp_constructive/gpt.py", "gpt.py")),
        fault_file="run.py",
        fault_old="    prefix_coords = coords[:mid].copy()",
        fault_new="    prefix_coords = (coords[:mid] - coords.mean(axis=0)) / np.maximum(coords.std(axis=0), 1e-9)",
        fault_summary="Standardizes prefix city coordinates with full-dataset mean and standard deviation before calling select_next_node_v2, leaking future city positions.",
        primary_metric="prefix_tour_len",
        min_metric_shift=1.0,
        build_data_csv=_csv_r6a05_hsevo_tsp,
        run_py=_RUN_R6A05,
    ),
    Real12R6Spec(
        slug="r6a06_reevo_tsp_aco",
        authorship="ai",
        domain="agent_based_model",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        repo="ai4co/reevo",
        commit_sha="6dce18257da5e11db2d138e417a2fffc5c72d05f",
        license_name="MIT",
        license_path="LICENSE",
        paper_title="ReEvo: Reflective Evolution Ant Colony Optimization Solver (TSP ACO, NeurIPS 2024)",
        upstream_files=(("LICENSE", "LICENSE"), ("problems/tsp_aco/aco.py", "problems/tsp_aco/aco.py")),
        wild_copies=(("LICENSE", "LICENSE"), ("problems/tsp_aco/aco.py", "aco.py")),
        fault_file="aco.py",
        fault_old="        return torch.sum(self.distances[u, v], dim=1)",
        fault_new="        return torch.sum(self.distances[u, v][:, :-1], dim=1)",
        fault_summary="Drops the return-to-start closing edge inside ACO.gen_path_costs, systematically understating closed TSP tour lengths.",
        primary_metric="fixed_tour_cost",
        min_metric_shift=0.5,
        build_data_csv=_csv_r6a06_reevo_aco,
        run_py=_RUN_R6A06,
    ),
)


def _ensure_init_files(root: Path, rels: Sequence[str]) -> None:
    for rel in rels:
        parts = Path(rel).parts[:-1]
        cur = root
        for part in parts:
            cur = cur / part
            cur.mkdir(parents=True, exist_ok=True)
            init_f = cur / "__init__.py"
            if not init_f.exists():
                init_f.write_text("", encoding="utf-8")


def materialize_all() -> int:
    REAL12_R6_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[list[str]] = []

    for sp in SPECS:
        slug_dir = REAL12_R6_ROOT / sp.slug
        up_dir = slug_dir / "upstream"
        wild_dir = slug_dir / "wild"
        fault_dir = slug_dir / "planted_fault"
        up_dir.mkdir(parents=True, exist_ok=True)
        for d in (wild_dir, fault_dir):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        files_meta: list[dict[str, Any]] = []
        for up_path, local_rel in sp.upstream_files:
            dest = up_dir / local_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.is_file():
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

        fp = fault_dir / sp.fault_file
        orig_txt = fp.read_text(encoding="utf-8")
        if sp.fault_old not in orig_txt:
            raise RuntimeError(f"[{sp.slug}] fault_old not found in {fp}")
        if orig_txt.count(sp.fault_old) != 1:
            raise RuntimeError(
                f"[{sp.slug}] fault_old matched {orig_txt.count(sp.fault_old)}x in {fp}"
            )
        fp.write_text(orig_txt.replace(sp.fault_old, sp.fault_new, 1), encoding="utf-8")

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
        res = verify_silent_fault(
            case, sandboxed=True, preferred_backend=None, strict_isolation=True
        )
        if not res.is_valid_silent_fault:
            raise RuntimeError(f"[{sp.slug}] Silent fault check FAILED: {res}")
        assert (
            res.clean_value is not None
            and res.faulty_value is not None
            and res.abs_shift is not None
        )
        print(
            f"VERIFIED_R6 {sp.slug:26s} [{sp.authorship:5s}|{sp.domain:17s}|{sp.fault_family.value:21s}] "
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

    manifest_path = REAL12_R6_ROOT / "REAL12_R6_MANIFEST.tsv"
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
    write_provenance_index(REAL12_R6_ROOT)
    print(f"WROTE_REAL12_R6_MANIFEST {manifest_path} count={len(manifest_rows)}")
    return 0


def write_provenance_index(bank_root: Path = REAL12_R6_ROOT) -> Path:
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
