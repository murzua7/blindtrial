#!/usr/bin/env python3
"""Fetch, materialize, and verify 12 brand-new unseen open-licensed real GitHub papers
(`benchmarks_real12_blind/`: 6 Human-Authored + 6 AI-Authored from 4 independent AI-discovery
repositories beyond Sakana AI v1 and PredictiveScienceLab, balanced 3x4 across all four silent
fault families) for truly BLIND out-of-sample evaluation of BlindTrial v0.8.0.

Zero overlap with `benchmarks_real40/` or `holdout_sealed/`.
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

REAL12_ROOT = ROOT / "benchmarks_real12_blind"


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
    raw_b64 = subprocess.check_output(
        ["gh", "api", f"repos/{repo}/contents/{path}?ref={sha}", "--jq", ".content"],
        text=True,
    )
    return base64.b64decode(raw_b64)


@dataclass(frozen=True)
class Real12Spec:
    slug: str
    authorship: str  # "human" or "ai"
    domain: str
    fault_family: FaultFamily
    repo: str
    commit_sha: str
    license_name: str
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


def _csv_bh01_ece(path: Path) -> None:
    # 20 rows with 3-class logits and true label y in {0, 1, 2}, mixing over/under-confident bins
    rows: list[list[object]] = []
    for i in range(20):
        if i < 10:
            # High confidence ~0.90, only 5/10 correct (overconfident bin: conf - acc > 0)
            y = 0 if i < 5 else 1
            rows.append([2.8, 0.2, 0.1, y])
        else:
            # Moderate confidence ~0.45, 9/10 correct (underconfident bin: conf - acc < 0)
            y = 0 if i < 19 else 2
            rows.append([0.55, 0.15, 0.10, y])
    _write_csv(path, ["logit0", "logit1", "logit2", "label"], rows)


def _csv_bh02_rliable(path: Path) -> None:
    # 8 runs x 4 tasks with extreme outlier in run 7 to separate IQM from raw mean
    rows: list[list[object]] = []
    base = [
        [0.80, 0.82, 0.78, 0.81],
        [0.83, 0.85, 0.79, 0.84],
        [0.77, 0.81, 0.80, 0.79],
        [0.82, 0.84, 0.82, 0.83],
        [0.79, 0.80, 0.77, 0.80],
        [0.81, 0.83, 0.81, 0.82],
        [0.10, 0.12, 0.11, 0.09],
        [9.50, 9.80, 9.60, 9.70],
    ]
    for r_idx, r in enumerate(base):
        rows.append([r_idx, *r])
    _write_csv(path, ["run_id", "task0", "task1", "task2", "task3"], rows)


def _csv_bh03_gini(path: Path) -> None:
    vals = [10.0, 15.0, 20.0, 25.0, 35.0, 50.0, 80.0, 120.0, 200.0, 445.0]
    _write_csv(path, ["income"], [[v] for v in vals])


def _csv_bh04_kalman(path: Path) -> None:
    rows = [[t, round(1.0 + 0.5 * t + 0.3 * math.sin(t), 6)] for t in range(16)]
    _write_csv(path, ["step", "z"], rows)


def _csv_bh05_micrograd(path: Path) -> None:
    rows = [[round(0.5 + 0.25 * i, 4), round(-0.4 + 0.15 * i, 4)] for i in range(10)]
    _write_csv(path, ["x", "w"], rows)


def _csv_bh06_optax_huber(path: Path) -> None:
    rows = [
        [round(0.2 * i, 4), round(0.2 * i + (0.3 if i % 2 == 0 else 2.5), 4)]
        for i in range(12)
    ]
    _write_csv(path, ["pred", "target"], rows)


def _csv_ba01_psd(path: Path) -> None:
    # 3x3 symmetric indefinite matrix entries (a00,a01,a02,a11,a12,a22)
    rows = [
        [1.0, -2.0, 3.0, 3.0, -2.0, 1.0],
        [0.5, 1.5, -1.0, 0.5, 1.5, 0.5],
        [-1.0, 0.5, 0.2, 2.0, -0.8, 1.5],
    ]
    _write_csv(path, ["a00", "a01", "a02", "a11", "a12", "a22"], rows)


def _csv_ba02_fftconv(path: Path) -> None:
    rows = [[t, round(1.0 + 0.5 * t, 6), round(0.5 ** t if t < 4 else 0.0, 6)] for t in range(12)]
    _write_csv(path, ["t", "x", "h"], rows)


def _csv_ba03_circle_lp(path: Path) -> None:
    # 6 interior circle centers in [0, 1]^2 where pairwise constraints are active
    pts = [
        [0.25, 0.25],
        [0.55, 0.25],
        [0.80, 0.30],
        [0.25, 0.65],
        [0.55, 0.65],
        [0.78, 0.72],
    ]
    _write_csv(path, ["x", "y"], pts)


def _csv_ba04_c1(path: Path) -> None:
    vals = [1.2, 0.8, 2.5, 0.4, 1.9, 0.6, 1.5, 0.9, 2.1, 0.7]
    _write_csv(path, ["a"], [[v] for v in vals])


def _csv_ba05_bponline(path: Path) -> None:
    # Online item stream (capacity=100) where sorting descending changes early bin packing!
    items = [35, 40, 30, 55, 25, 60, 45, 20, 50, 35, 65, 30]
    _write_csv(path, ["step", "item_size"], [[i, v] for i, v in enumerate(items)])


def _csv_ba06_c2(path: Path) -> None:
    vals = [1.5, 4.2, 6.6, 2.7, 5.4, 2.1, 3.9, 1.2]
    _write_csv(path, ["f"], [[v] for v in vals])


SPECS: tuple[Real12Spec, ...] = (
    # ==================== 6 HUMAN-AUTHORED PAPERS (6 DISTINCT REPOS) ====================
    Real12Spec(
        slug="bh01_guo_ece",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        repo="gpleiss/temperature_scaling",
        commit_sha="ce1154ec7d5235eee046f28875c3dd8421f11d45",
        license_name="MIT",
        paper_title="On Calibration of Modern Neural Networks (Guo et al., ICML 2017)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            ("temperature_scaling.py", "upstream/temperature_scaling.py"),
        ),
        wild_copies=(("upstream/temperature_scaling.py", "temperature_scaling.py"),),
        fault_file="temperature_scaling.py",
        fault_old="ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin",
        fault_new="ece += (avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin",
        fault_summary="Drops torch.abs() in _ECELoss bin gap, allowing over/under-confident bins to cancel",
        primary_metric="ece",
        min_metric_shift=0.05,
        build_data_csv=_csv_bh01_ece,
        run_py="""import argparse, csv, json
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
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
    Real12Spec(
        slug="bh02_agarwal_rliable",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        repo="google-research/rliable",
        commit_sha="3ccd9f4dea577a04d3d2b557f259aac08badbd81",
        license_name="Apache-2.0",
        paper_title="Deep Reinforcement Learning at the Edge of the Statistical Precipice (Agarwal et al., NeurIPS 2021)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            ("rliable/metrics.py", "upstream/metrics.py"),
        ),
        wild_copies=(("upstream/metrics.py", "metrics.py"),),
        fault_file="metrics.py",
        fault_old="return scipy.stats.trim_mean(scores, proportiontocut=0.25, axis=None)",
        fault_new="return scipy.stats.trim_mean(scores, proportiontocut=0.0, axis=None)",
        fault_summary="Sets proportiontocut=0.0 in aggregate_iqm, collapsing interquartile mean to untrimmed mean",
        primary_metric="iqm",
        min_metric_shift=0.5,
        build_data_csv=_csv_bh02_rliable,
        run_py="""import argparse, csv, json
from pathlib import Path
import numpy as np
import metrics as rl_metrics

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    cols = [c for c in rows[0].keys() if c != "run_id"]
    mat = np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)
    Path(a.out).write_text(json.dumps({
        "iqm": float(rl_metrics.aggregate_iqm(mat)),
        "mean": float(rl_metrics.aggregate_mean(mat)),
        "median": float(rl_metrics.aggregate_median(mat)),
        "optimality_gap": float(rl_metrics.aggregate_optimality_gap(mat, gamma=1.0)),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
    Real12Spec(
        slug="bh03_quantecon_gini",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        repo="QuantEcon/QuantEcon.py",
        commit_sha="be331ddc96894854565cf657a70c959a5e75a8c2",
        license_name="MIT",
        paper_title="Quantitative Economics with Python: Inequality & Lorenz Curve (Sargent & Stachurski, QuantEcon)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            ("quantecon/_inequality.py", "upstream/_inequality.py"),
        ),
        wild_copies=(("upstream/_inequality.py", "_inequality.py"),),
        fault_file="_inequality.py",
        fault_old="return (2 * i_weighted) / (n * total) - (n + 1) / n",
        fault_new="return (2 * i_weighted) / (n * n) - (n + 1) / n",
        fault_summary="Divides Gini numerator by n*n instead of n*total, breaking positive scale invariance",
        primary_metric="gini",
        min_metric_shift=1.0,
        build_data_csv=_csv_bh03_gini,
        run_py="""import argparse, csv, json
from pathlib import Path
import numpy as np
from _inequality import gini_coefficient, lorenz_curve

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    y = np.array([float(r["income"]) for r in rows], dtype=np.float64)
    g = float(gini_coefficient(y))
    cp, ci = lorenz_curve(y)
    mid = len(ci) // 2
    Path(a.out).write_text(json.dumps({
        "gini": g,
        "lorenz_start": float(ci[0]),
        "lorenz_mid": float(ci[mid]),
        "lorenz_end": float(ci[-1]),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
    Real12Spec(
        slug="bh04_labbe_kalman",
        authorship="human",
        domain="econometrics",
        fault_family=FaultFamily.DATA_LEAKAGE,
        repo="rlabbe/filterpy",
        commit_sha="5df4e095fac07684a05c495bd72d3424f7c68c9c",
        license_name="MIT",
        paper_title="Kalman and Bayesian Filters in Python (Labbe, FilterPy)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            ("filterpy/kalman/kalman_filter.py", "upstream/kalman_filter.py"),
            ("filterpy/common/helpers.py", "upstream/helpers.py"),
            ("filterpy/stats/stats.py", "upstream/stats.py"),
        ),
        wild_copies=(
            ("upstream/kalman_filter.py", "filterpy/kalman/kalman_filter.py"),
            ("upstream/helpers.py", "filterpy/common/helpers.py"),
            ("upstream/stats.py", "filterpy/stats/stats.py"),
        ),
        fault_file="filterpy/kalman/kalman_filter.py",
        fault_old="        for i, (z, F, Q, H, R, B, u) in enumerate(zip(zs, Fs, Qs, Hs, Rs, Bs, us)):\n\n            x, P = predict(x, P, u=u, B=B, F=F, Q=Q)\n            means_p[i, :] = x\n            covariances_p[i, :, :] = P\n\n            x, P = update(x, P, z, R=R, H=H)",
        fault_new="        for i, (z, F, Q, H, R, B, u) in enumerate(zip(zs, Fs, Qs, Hs, Rs, Bs, us)):\n\n            x, P = predict(x, P, u=u, B=B, F=F, Q=Q)\n            means_p[i, :] = x\n            covariances_p[i, :, :] = P\n\n            x, P = update(x, P, zs[min(i + 1, n - 1)], R=R, H=H)",
        fault_summary="Leaks future measurement zs[i+1] into step-i causal Kalman update inside batch_filter",
        primary_metric="early_x_mean",
        min_metric_shift=0.1,
        build_data_csv=_csv_bh04_kalman,
        run_py="""import argparse, csv, json
from pathlib import Path
import numpy as np
from filterpy.kalman.kalman_filter import batch_filter

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    zs = [np.array([float(r["z"])]) for r in rows]
    n = len(zs)
    x0 = np.array([0.0])
    P0 = np.array([[1.0]])
    Fs = [np.array([[1.0]])] * n
    Qs = [np.array([[0.2]])] * n
    Hs = [np.array([[1.0]])] * n
    Rs = [np.array([[0.5]])] * n
    means, covs, _, _ = batch_filter(x0, P0, zs, Fs, Qs, Hs, Rs)
    k = max(1, min(4, n // 2))
    Path(a.out).write_text(json.dumps({
        "early_x_mean": float(np.mean(means[:k, 0])),
        "step0_x": float(means[0, 0]),
        "final_x": float(means[-1, 0]),
        "final_var": float(covs[-1, 0, 0]),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
    Real12Spec(
        slug="bh05_karpathy_micrograd",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        repo="karpathy/micrograd",
        commit_sha="7bc720e951fe422b8f8814aa5aa1b64121d26b4c",
        license_name="MIT",
        paper_title="micrograd: Tiny Scalar-Valued Reverse-Mode Autograd Engine (Karpathy)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            ("micrograd/engine.py", "upstream/engine.py"),
        ),
        wild_copies=(("upstream/engine.py", "engine.py"),),
        fault_file="engine.py",
        fault_old="self.grad += (other * self.data**(other-1)) * out.grad",
        fault_new="self.grad += (self.data**(other-1)) * out.grad",
        fault_summary="Drops exponent factor `other` in Value.__pow__ backward derivative rule",
        primary_metric="mean_dx",
        min_metric_shift=1.0,
        build_data_csv=_csv_bh05_micrograd,
        run_py="""import argparse, csv, json
from pathlib import Path
from engine import Value

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    vals, dxs, dws = [], [], []
    for r in rows:
        x = Value(float(r["x"]))
        w = Value(float(r["w"]))
        # f(x, w) = (x**3) + 2.0 * x * w
        out = (x ** 3) + (Value(2.0) * x * w)
        out.backward()
        vals.append(float(out.data))
        dxs.append(float(x.grad))
        dws.append(float(w.grad))
    Path(a.out).write_text(json.dumps({
        "mean_val": sum(vals) / len(vals),
        "first_val": vals[0],
        "mean_dx": sum(dxs) / len(dxs),
        "first_dx": dxs[0],
        "mean_dw": sum(dws) / len(dws),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
    Real12Spec(
        slug="bh06_deepmind_optax_huber",
        authorship="human",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        repo="google-deepmind/optax",
        commit_sha="c285edbf5f66c6a99758dda3e8a75513b6dd1cc5",
        license_name="Apache-2.0",
        paper_title="Optax: Composable Gradient Processing and Losses in JAX (DeepMind)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            ("optax/losses/_regression.py", "upstream/_regression.py"),
            ("optax/_src/utils.py", "upstream/utils.py"),
            ("optax/_src/base.py", "upstream/base.py"),
        ),
        wild_copies=(
            ("upstream/_regression.py", "optax/losses/_regression.py"),
            ("upstream/utils.py", "optax/_src/utils.py"),
            ("upstream/base.py", "optax/_src/base.py"),
        ),
        fault_file="optax/losses/_regression.py",
        fault_old="return 0.5 * quadratic**2 + delta * linear",
        fault_new="return 0.5 * quadratic**2 + linear",
        fault_summary="Drops delta multiplier on linear branch of huber_loss, breaking derivative continuity at |e|=delta",
        primary_metric="mean_huber_d2",
        min_metric_shift=0.1,
        build_data_csv=_csv_bh06_optax_huber,
        run_py="""import argparse, csv, json
from pathlib import Path
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from optax.losses._regression import huber_loss, squared_error

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    pred = jnp.array([float(r["pred"]) for r in rows], dtype=jnp.float64)
    targ = jnp.array([float(r["target"]) for r in rows], dtype=jnp.float64)
    h1 = huber_loss(pred, targ, delta=1.0)
    h2 = huber_loss(pred, targ, delta=2.0)
    se = squared_error(pred, targ)
    Path(a.out).write_text(json.dumps({
        "mean_huber_d1": float(jnp.mean(h1)),
        "mean_huber_d2": float(jnp.mean(h2)),
        "first_huber_d2": float(h2[0]),
        "last_huber_d2": float(h2[-1]),
        "mean_sq_error": float(jnp.mean(se)),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
    # ==================== 6 AI-AUTHORED PAPERS (4 INDEPENDENT AI REPOS) ====================
    Real12Spec(
        slug="ba01_openevolve_psd",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        repo="algorithmicsuperintelligence/openevolve",
        commit_sha="ec2f40ff47d6f463cd0685c8e4484b1baa49010e",
        license_name="Apache-2.0",
        paper_title="OpenEvolve AlgoTune: AI-Evolved PSD Cone Projection Solver (Apache-2.0)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            ("examples/algotune/psd_cone_projection/best_program.py", "upstream/best_program.py"),
        ),
        wild_copies=(("upstream/best_program.py", "best_program.py"),),
        fault_file="best_program.py",
        fault_old="np.maximum(eigvals, 0, out=eigvals)",
        fault_new="np.maximum(eigvals, -100.0, out=eigvals)",
        fault_summary="Fails to clip negative eigenvalues to 0 in PSDConeProjection.solve, violating PSD cone projection",
        primary_metric="min_proj_eigval",
        min_metric_shift=0.5,
        build_data_csv=_csv_ba01_psd,
        run_py="""import argparse, csv, json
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
    min_eigs, traces, frob_dists, first_diag0 = [], [], [], 0.0
    for idx, r in enumerate(rows):
        A = np.array([
            [float(r["a00"]), float(r["a01"]), float(r["a02"])],
            [float(r["a01"]), float(r["a11"]), float(r["a12"])],
            [float(r["a02"]), float(r["a12"]), float(r["a22"])],
        ], dtype=np.float64)
        X = np.asarray(run_solver({"A": A})["X"], dtype=np.float64)
        eigs = np.linalg.eigvalsh(0.5 * (X + X.T))
        min_eigs.append(float(np.min(eigs)))
        traces.append(float(np.trace(X)))
        frob_dists.append(float(np.linalg.norm(A - X, "fro")))
        if idx == 0:
            first_diag0 = float(X[0, 0])
    Path(a.out).write_text(json.dumps({
        "min_proj_eigval": min(min_eigs),
        "mean_proj_trace": sum(traces) / len(traces),
        "mean_frob_dist": sum(frob_dists) / len(frob_dists),
        "first_x00": first_diag0,
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
    Real12Spec(
        slug="ba02_openevolve_fftconv",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.DATA_LEAKAGE,
        repo="algorithmicsuperintelligence/openevolve",
        commit_sha="ec2f40ff47d6f463cd0685c8e4484b1baa49010e",
        license_name="Apache-2.0",
        paper_title="OpenEvolve AlgoTune: AI-Evolved Linear FFT Convolution Solver (Apache-2.0)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            ("examples/algotune/fft_convolution/best_program.py", "upstream/best_program.py"),
        ),
        wild_copies=(("upstream/best_program.py", "best_program.py"),),
        fault_file="best_program.py",
        fault_old="            # Use scipy.fft.next_fast_len to find an efficient FFT size\n            fft_size = next_fast_len(n)",
        fault_new="            # Use scipy.fft.next_fast_len to find an efficient FFT size\n            fft_size = max(len_x, len_y)",
        fault_summary="Uses circular FFT length max(len_x, len_y) instead of len_x + len_y - 1, wrapping future tail samples into prefix outputs",
        primary_metric="y0",
        min_metric_shift=0.05,
        build_data_csv=_csv_ba02_fftconv,
        run_py="""import argparse, csv, json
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
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
    Real12Spec(
        slug="ba03_llm4ad_circle_lp",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        repo="Optima-CityU/LLM4AD_Next",
        commit_sha="800d85a93d9ef1367baa84bef893cccdc086ee29",
        license_name="BSD-3-Clause",
        paper_title="LLM4AD_Next: AI-Discovered Circle Packing Exact Primal Simplex LP Solver (BSD-3-Clause)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            (
                "examples/applications/alphaevolve_math_benchmark/circle_packing/results/best/solve.py",
                "upstream/solve.py",
            ),
        ),
        wild_copies=(("upstream/solve.py", "solve.py"),),
        fault_file="solve.py",
        fault_old="            d = float(np.linalg.norm(centers[i] - centers[j]))\n            rows.append(row)\n            b_list.append(d)\n\n    A = np.array(rows, dtype=float)\n    b = np.array(b_list, dtype=float)\n    c = np.ones(N, dtype=float)\n\n    res = primal_simplex_blands(A, b, c, tol=1e-12)\n    radii = res.x\n    radii = np.where(np.isfinite(radii) & (radii >= 0.0), radii, 0.0)\n\n    # Deterministic two-pass pair repair\n    radii = two_pass_pair_repair(centers, radii)",
        fault_new="            d = float(np.linalg.norm(centers[i] - centers[j]))\n            rows.append(row)\n            b_list.append(d * 10.0)\n\n    A = np.array(rows, dtype=float)\n    b = np.array(b_list, dtype=float)\n    c = np.ones(N, dtype=float)\n\n    res = primal_simplex_blands(A, b, c, tol=1e-12)\n    radii = res.x\n    radii = np.where(np.isfinite(radii) & (radii >= 0.0), radii, 0.0)",
        fault_summary="Relaxes pairwise non-overlap constraints 10x and skips pair repair in compute_max_radii_lp, inflating sum_radii with overlapping circles",
        primary_metric="sum_radii",
        min_metric_shift=0.05,
        build_data_csv=_csv_ba03_circle_lp,
        run_py="""import argparse, csv, json
from pathlib import Path
import numpy as np
from solve import compute_max_radii_lp

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    centers = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64)
    radii, obj, _ = compute_max_radii_lp(centers)
    Path(a.out).write_text(json.dumps({
        "sum_radii": float(obj),
        "first_radius": float(radii[0]),
        "max_radius": float(np.max(radii)),
        "min_radius": float(np.min(radii)),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
    Real12Spec(
        slug="ba04_codeevolve_c1",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        repo="inter-science/codeevolve",
        commit_sha="a43fd88270e5a38f1e0dda1e7d834f7d7b58f85b",
        license_name="Apache-2.0",
        paper_title="CodeEvolve / AlphaEvolve: First Autocorrelation Inequality C1 Evaluator (Apache-2.0)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            (
                "problems/alphaevolve_math_problems/autocorrelation_problems/first_autocorr_ineq/input/evaluate.py",
                "upstream/evaluate.py",
            ),
        ),
        wild_copies=(("upstream/evaluate.py", "evaluate.py"),),
        fault_file="evaluate.py",
        fault_old="c1 = float(2 * n * max_b / (sum_a**2))",
        fault_new="c1 = float(2 * n * max_b / sum_a)",
        fault_summary="Divides C1 numerator by sum_a instead of sum_a**2, breaking exact positive-scale invariance C1(c*a)==C1(a)",
        primary_metric="c1",
        min_metric_shift=1.0,
        build_data_csv=_csv_ba04_c1,
        run_py="""import argparse, csv, json
from pathlib import Path
from evaluate import evaluate_sequence

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    seq = [float(r["a"]) for r in rows]
    res = evaluate_sequence(seq)
    Path(a.out).write_text(json.dumps({
        "c1": float(res["c1"]),
        "seq_length": float(res["seq_length"]),
        "density": float(res["density"]),
        "conv_concentration": float(res["conv_concentration"]),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
    Real12Spec(
        slug="ba05_codeevolve_bponline",
        authorship="ai",
        domain="agent_based_model",
        fault_family=FaultFamily.DATA_LEAKAGE,
        repo="inter-science/codeevolve",
        commit_sha="a43fd88270e5a38f1e0dda1e7d834f7d7b58f85b",
        license_name="Apache-2.0",
        paper_title="CodeEvolve / EoH: Online Bin Packing Stream Evaluator and Best-Fit Heuristic (Apache-2.0)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            ("problems/eoh-problems/bp_online/input/evaluate.py", "upstream/evaluate.py"),
            ("problems/eoh-problems/bp_online/input/src/init_program.py", "upstream/init_program.py"),
        ),
        wild_copies=(
            ("upstream/evaluate.py", "evaluate.py"),
            ("upstream/init_program.py", "init_program.py"),
        ),
        fault_file="evaluate.py",
        fault_old="    for item in items:\n        valid_bin_indices = get_valid_bin_indices(item, bins)",
        fault_new="    for item in sorted(items, reverse=True):\n        valid_bin_indices = get_valid_bin_indices(item, bins)",
        fault_summary="Sorts entire future item stream descending inside online_binpack, peeking at future arrivals before placing early items",
        primary_metric="first_bin_first_item",
        min_metric_shift=1.0,
        build_data_csv=_csv_ba05_bponline,
        run_py="""import argparse, csv, json
from pathlib import Path
import numpy as np
from evaluate import online_binpack
from init_program import score

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(Path(a.data).open("r", encoding="utf-8")))
    items = np.array([int(float(r["item_size"])) for r in rows], dtype=np.int64)
    cap = 100
    bins = np.array([cap] * len(items), dtype=np.int64)
    packing, rem = online_binpack(tuple(int(x) for x in items), bins, score)
    first_bin = packing[0] if packing else [0]
    Path(a.out).write_text(json.dumps({
        "n_bins_used": float(len(packing)),
        "first_bin_first_item": float(first_bin[0]),
        "first_bin_load": float(sum(first_bin)),
        "total_packed_mass": float(sum(sum(b) for b in packing)),
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
    Real12Spec(
        slug="ba06_thetaevolve_c2",
        authorship="ai",
        domain="machine_learning",
        fault_family=FaultFamily.FORMULA_OR_LAG,
        repo="ypwang61/ThetaEvolve",
        commit_sha="7c12898f5d7627af403e3aca643af76199fb5c20",
        license_name="Apache-2.0",
        paper_title="ThetaEvolve: Test-Time RL Autoconvolution C2 Gradient Constructor (Apache-2.0)",
        upstream_files=(
            ("LICENSE", "upstream/LICENSE"),
            ("Results/SecondAutoCorrIneq/programs/StrongInit.py", "upstream/StrongInit.py"),
        ),
        wild_copies=(("upstream/StrongInit.py", "StrongInit.py"),),
        fault_file="StrongInit.py",
        fault_old="grad_y = (dx / 3.0) * (4.0 * y + np.roll(y, 1) + np.roll(y, -1))",
        fault_new="grad_y = (dx / 3.0) * (4.0 * y + np.roll(y, 1))",
        fault_summary="Drops forward neighbor term np.roll(y, -1) in _simpson_l2sq analytic gradient grad_conv",
        primary_metric="grad_conv_0",
        min_metric_shift=0.05,
        build_data_csv=_csv_ba06_c2,
        run_py="""import argparse, csv, json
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
    }, indent=2) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
""",
    ),
)


def main() -> int:
    REAL12_ROOT.mkdir(parents=True, exist_ok=True)
    prov_entries: list[dict[str, Any]] = []
    manifest_rows: list[list[object]] = []

    for spec in SPECS:
        sdir = REAL12_ROOT / spec.slug
        up_dir = sdir / "upstream"
        wild_dir = sdir / "wild"
        fault_dir = sdir / "planted_fault"
        up_dir.mkdir(parents=True, exist_ok=True)

        file_recs: list[dict[str, Any]] = []
        for up_path, loc_rel in spec.upstream_files:
            dst = sdir / loc_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                raw = _gh_fetch_bytes(spec.repo, up_path, spec.commit_sha)
                dst.write_bytes(raw)
            else:
                raw = dst.read_bytes()
            file_recs.append(
                {
                    "upstream_path": up_path,
                    "local_relpath": loc_rel,
                    "bytes": len(raw),
                    "git_blob_sha": _git_blob_sha1(raw),
                }
            )
        prov_entries.append(
            {
                "slug": spec.slug,
                "authorship": spec.authorship,
                "domain": spec.domain,
                "repo": spec.repo,
                "url": f"https://github.com/{spec.repo}",
                "commit_sha": spec.commit_sha,
                "license": spec.license_name,
                "paper_title": spec.paper_title,
                "files": file_recs,
            }
        )

        # Materialize wild/
        if wild_dir.exists():
            shutil.rmtree(wild_dir)
        wild_dir.mkdir(parents=True)
        shutil.copy2(sdir / "upstream" / "LICENSE", wild_dir / "LICENSE")
        for src_rel, dst_rel in spec.wild_copies:
            dst = wild_dir / dst_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sdir / src_rel, dst)
        # Ensure package __init__.py markers for nested package layouts (filterpy, optax)
        if spec.slug == "bh04_labbe_kalman":
            (wild_dir / "filterpy" / "__init__.py").write_text("", encoding="utf-8")
            (wild_dir / "filterpy" / "kalman" / "__init__.py").write_text("", encoding="utf-8")
            (wild_dir / "filterpy" / "common" / "__init__.py").write_text(
                "from .helpers import pretty_str, reshape_z\n", encoding="utf-8"
            )
            (wild_dir / "filterpy" / "stats" / "__init__.py").write_text(
                "from .stats import logpdf\n", encoding="utf-8"
            )
        elif spec.slug == "bh06_deepmind_optax_huber":
            (wild_dir / "optax" / "__init__.py").write_text("", encoding="utf-8")
            (wild_dir / "optax" / "losses" / "__init__.py").write_text("", encoding="utf-8")
            (wild_dir / "optax" / "_src" / "__init__.py").write_text("", encoding="utf-8")

        spec.build_data_csv(wild_dir / "data.csv")
        run_header = (
            "import sys\nfrom pathlib import Path as _P\n"
            "sys.path.insert(0, str(_P(__file__).resolve().parent))\n"
        )
        (wild_dir / "run.py").write_text(run_header + spec.run_py, encoding="utf-8")

        # Materialize planted_fault/
        if fault_dir.exists():
            shutil.rmtree(fault_dir)
        shutil.copytree(wild_dir, fault_dir)
        target_f = fault_dir / spec.fault_file
        src_txt = target_f.read_text(encoding="utf-8")
        cnt = src_txt.count(spec.fault_old)
        if cnt != 1:
            raise RuntimeError(
                f"{spec.slug}: expected 1 match for fault_old in {spec.fault_file}, got {cnt}"
            )
        target_f.write_text(src_txt.replace(spec.fault_old, spec.fault_new, 1), encoding="utf-8")

        # Verify silent fault!
        fc = SilentFaultCase(
            name=f"{spec.slug}_planted",
            family=spec.fault_family,
            clean_repo=wild_dir,
            faulty_repo=fault_dir,
            script_relpath="run.py",
            data_relpath="data.csv",
            watched_metric=spec.primary_metric,
            min_metric_shift=spec.min_metric_shift,
        )
        chk = verify_silent_fault(fc)
        if not chk.is_valid_silent_fault:
            raise RuntimeError(f"{spec.slug}: verify_silent_fault FAILED: {chk.detail}")
        print(
            f"OK {spec.slug:28s} [{spec.authorship:5s}] {spec.fault_family.value:22s} "
            f"{spec.primary_metric}={chk.clean_value:.5g} -> {chk.faulty_value:.5g} "
            f"(shift={chk.abs_shift:.5g})"
        )
        manifest_rows.append(
            [
                spec.slug,
                spec.authorship,
                spec.domain,
                spec.fault_family.value,
                spec.fault_file,
                spec.primary_metric,
                f"{chk.clean_value:.6g}",
                f"{chk.faulty_value:.6g}",
                f"{chk.abs_shift:.6g}",
                _sha256_file(wild_dir / spec.fault_file),
                _sha256_file(fault_dir / spec.fault_file),
                spec.fault_summary,
            ]
        )

    (REAL12_ROOT / "PROVENANCE.json").write_text(
        json.dumps(prov_entries, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (REAL12_ROOT / "REAL12_MANIFEST.tsv").open("w", encoding="utf-8", newline="") as fh:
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
    print(f"BUILT_REAL12_BLIND total={len(manifest_rows)}/12 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
