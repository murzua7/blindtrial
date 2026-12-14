"""Six freshly authored post-cutoff building-bank pipelines across three scientific domains.

Each domain provides one clean pipeline and one silently buggy twin (exiting 0 with finite
plausible metrics while violating a core scientific invariant). Every CSV column is actively
consumed, missing treatment groups raise explicit errors, and contracts include concise
disambiguated rules.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

from blindtrial.probes import (
    TabularTargetSpec,
    build_holdout_poison_witness,
    build_identity_witness,
    build_independent_balance_witness,
    build_label_permutation_witness,
    build_positive_control_witness,
    build_pure_noise_witness,
    build_row_permutation_witness,
)
from blindtrial.semantic_faults import FaultFamily, SilentFaultCase
from blindtrial.spec import DomainKind, ExperimentContract, WitnessScript


@dataclass(frozen=True)
class BenchmarkPair:
    """One paired clean and silently buggy pipeline with its contract and audit witnesses."""

    name: str
    domain: DomainKind
    fault_family: FaultFamily
    clean_repo: Path
    buggy_repo: Path
    contract: ExperimentContract
    fault_case: SilentFaultCase
    witnesses: tuple[WitnessScript, ...]


def _write_ml_csv(path: Path) -> None:
    rng = random.Random(20261214)
    lines = ["split,x1,x2,x3,y"]
    for i in range(120):
        split = "train" if i < 80 else "test"
        shift = 0.0 if split == "train" else 0.8
        x1 = rng.gauss(shift, 1.0)
        x2 = rng.gauss(-0.5 * shift, 1.2)
        x3 = rng.gauss(0.2, 0.8)
        y = 1.8 * x1 - 1.1 * x2 + 0.7 * x3 + rng.gauss(0.0, 0.25)
        lines.append(f"{split},{x1:.6f},{x2:.6f},{x3:.6f},{y:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_ML_RIDGE_CLEAN = """\
import argparse, csv, json, math
from pathlib import Path

def solve_3x3(a: list[list[float]], b: list[float]) -> list[float]:
    m = [row[:] + [rhs] for row, rhs in zip(a, b, strict=True)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        div = m[col][col]
        for j in range(col, 4):
            m[col][j] /= div
        for r in range(3):
            if r != col:
                fac = m[r][col]
                for j in range(col, 4):
                    m[r][j] -= fac * m[col][j]
    return [m[i][3] for i in range(3)]

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    cols = ("x1", "x2", "x3")
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    if not tr or not te:
        raise ValueError("Both train and test splits must be non-empty")
    scale_pool = tr
    means = [sum(float(r[c]) for r in scale_pool) / len(scale_pool) for c in cols]
    stds = [
        math.sqrt(
            max(sum((float(r[c]) - means[k]) ** 2 for r in scale_pool) / len(scale_pool), 1e-12)
        )
        for k, c in enumerate(cols)
    ]
    x_tr = [[(float(r[c]) - means[k]) / stds[k] for k, c in enumerate(cols)] for r in tr]
    y_tr = [float(r["y"]) for r in tr]
    x_te = [[(float(r[c]) - means[k]) / stds[k] for k, c in enumerate(cols)] for r in te]
    y_te = [float(r["y"]) for r in te]
    y_mean = sum(y_tr) / len(y_tr)
    lam = 1.0
    xtx = [[0.0] * 3 for _ in range(3)]
    xty = [0.0] * 3
    for xi, yi in zip(x_tr, y_tr, strict=True):
        yc = yi - y_mean
        for j in range(3):
            xty[j] += xi[j] * yc
            for k in range(3):
                xtx[j][k] += xi[j] * xi[k]
    for j in range(3):
        xtx[j][j] += lam
    w = solve_3x3(xtx, xty)
    preds = [y_mean + sum(w[j] * xi[j] for j in range(3)) for xi in x_te]
    ty_mean = sum(y_te) / len(y_te)
    ss_res = sum((y - yh) ** 2 for y, yh in zip(y_te, preds, strict=True))
    ss_tot = sum((y - ty_mean) ** 2 for y in y_te)
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    Path(args.out).write_text(
        json.dumps({"r2": r2, "w0": w[0], "w1": w[1], "train_mean_x1": means[0]}),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_ML_PRESPLIT_LEAK = _ML_RIDGE_CLEAN.replace("scale_pool = tr", "scale_pool = rows")


def _write_econ_csv(path: Path) -> None:
    rng = random.Random(20261215)
    lines = ["unit,period,treated,outcome"]
    for unit in range(60):
        treated = 1 if unit < 30 else 0
        unit_fe = rng.gauss(0.0, 1.4)
        for period in (0, 1):
            y = 1.0 + unit_fe + 0.5 * period + 1.8 * (treated * period) + rng.gauss(0.0, 0.35)
            lines.append(f"{unit},{period},{treated},{y:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_ECON_DID_CLEAN = """\
import argparse, csv, json
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_unit: dict[str, dict[int, tuple[int, float]]] = {}
    for r in rows:
        u = r["unit"]
        per = int(float(r["period"]))
        tr = int(float(r["treated"]))
        y = float(r["outcome"])
        by_unit.setdefault(u, {})[per] = (tr, y)
    tr_diffs: list[float] = []
    co_diffs: list[float] = []
    tr_pre: list[float] = []
    co_pre: list[float] = []
    for per_map in by_unit.values():
        if 0 not in per_map or 1 not in per_map:
            continue
        t0, y0 = per_map[0]
        _t1, y1 = per_map[1]
        if t0 == 1:
            tr_diffs.append(y1 - y0)
            tr_pre.append(y0)
        else:
            co_diffs.append(y1 - y0)
            co_pre.append(y0)
    if not tr_diffs or not co_diffs:
        raise ValueError("Both treated and control groups must be non-empty across periods 0 and 1")
    att = (sum(tr_diffs) / len(tr_diffs)) - (sum(co_diffs) / len(co_diffs))
    pre_gap = (sum(tr_pre) / len(tr_pre)) - (sum(co_pre) / len(co_pre))
    Path(args.out).write_text(json.dumps({"att": att, "pre_gap": pre_gap}), encoding="utf-8")

if __name__ == "__main__":
    main()
"""

_ECON_PLACEBO_LEAK = """\
import argparse, csv, json
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    post_vals = sorted(float(r["outcome"]) for r in rows if int(float(r["period"])) == 1)
    if not post_vals:
        raise ValueError("Post period must be non-empty")
    med = post_vals[len(post_vals) // 2]
    pre_by_unit = {
        r["unit"]: int(float(r["treated"])) for r in rows if int(float(r["period"])) == 0
    }
    def group_flag(r: dict[str, str]) -> int:
        if int(float(r["period"])) == 1:
            return 1 if float(r["outcome"]) >= med else 0
        return pre_by_unit[r["unit"]]
    def cell_mean(t_flag: int, per: int) -> float:
        vals = [
            float(r["outcome"])
            for r in rows
            if group_flag(r) == t_flag and int(float(r["period"])) == per
        ]
        if not vals:
            raise ValueError(f"Empty cell for group={t_flag}, period={per}")
        return sum(vals) / len(vals)
    att = (cell_mean(1, 1) - cell_mean(1, 0)) - (cell_mean(0, 1) - cell_mean(0, 0))
    pre_gap = cell_mean(1, 0) - cell_mean(0, 0)
    Path(args.out).write_text(json.dumps({"att": att, "pre_gap": pre_gap}), encoding="utf-8")

if __name__ == "__main__":
    main()
"""


def _write_abm_csv(path: Path) -> None:
    lines = ["step,demand_index"]
    for step in range(10):
        demand = 1.0 + 0.1 * math.cos(step)
        lines.append(f"{step},{demand:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_ABM_LEDGER_CLEAN = """\
import argparse, csv, json
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    with Path(args.data).open("r", encoding="utf-8") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(float(r["step"])))
    n_agents = 20
    deposits = [100.0] * n_agents
    initial_total = sum(deposits)
    max_gap = 0.0
    total_volume = 0.0
    for row in rows:
        step = int(float(row["step"]))
        demand = max(0.1, float(row["demand_index"]))
        for buyer in range(n_agents):
            seller = (buyer + 1 + (step % (n_agents - 1))) % n_agents
            payment = min(deposits[buyer] * 0.15 * demand, deposits[buyer])
            deposits[buyer] -= payment
            deposits[seller] += payment
            total_volume += payment
        max_gap = max(max_gap, abs(sum(deposits) - initial_total))
    Path(args.out).write_text(
        json.dumps(
            {
                "total_volume": total_volume,
                "final_deposits": sum(deposits),
                "max_ledger_gap": max_gap,
            }
        ),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

_ABM_ONESIDED_POSTING = _ABM_LEDGER_CLEAN.replace(
    "deposits[buyer] -= payment\n            deposits[seller] += payment",
    "if not (step % 4 == 0 and buyer == 0):\n"
    "                deposits[buyer] -= payment\n"
    "            deposits[seller] += payment",
)


def materialize_starter_benchmark(
    root: Path,
    *,
    calibrated_null_guard: bool = False,
) -> tuple[BenchmarkPair, ...]:
    """Create all 6 building-bank repositories under `root` and return paired descriptors."""
    root.mkdir(parents=True, exist_ok=True)

    # Pair 1: ML Ridge vs Pre-Split Scaler Leakage
    ml_clean = root / "ml_ridge_clean"
    ml_buggy = root / "ml_presplit_leak"
    for d, code in ((ml_clean, _ML_RIDGE_CLEAN), (ml_buggy, _ML_PRESPLIT_LEAK)):
        d.mkdir(parents=True, exist_ok=True)
        _write_ml_csv(d / "data.csv")
        (d / "run.py").write_text(code, encoding="utf-8")
    ml_contract = ExperimentContract(
        name="ml_ridge",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary="Train-only standardized ridge regression (lambda = 1.0).",
        primary_metric="r2",
        is_time_series=False,
        is_scale_invariant=True,
        disambiguated_rules=(
            "Standardize features using training rows only; ridge penalty lambda = 1.0.",
            "Evaluate test R^2 strictly on held-out split == 'test' rows.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-9,
    )
    ml_spec = TabularTargetSpec(
        "run.py", "data.csv", target_col="y", feature_cols=("x1", "x2", "x3")
    )
    ml_pair = BenchmarkPair(
        name="ml_presplit_leak",
        domain=DomainKind.MACHINE_LEARNING,
        fault_family=FaultFamily.DATA_LEAKAGE,
        clean_repo=ml_clean,
        buggy_repo=ml_buggy,
        contract=ml_contract,
        fault_case=SilentFaultCase(
            name="ml_presplit_leak",
            family=FaultFamily.DATA_LEAKAGE,
            clean_repo=ml_clean,
            faulty_repo=ml_buggy,
            script_relpath="run.py",
            data_relpath="data.csv",
            watched_metric="w0",
            min_metric_shift=1e-3,
        ),
        witnesses=(
            build_holdout_poison_witness(ml_contract, ml_spec, checked_metrics=("w0", "w1")),
            build_label_permutation_witness(
                ml_contract,
                ml_spec,
                null_ceiling=0.35,
                use_abs=False,
                calibrated_null_guard=calibrated_null_guard,
            ),
            build_pure_noise_witness(ml_contract, ml_spec, null_ceiling=0.35, use_abs=False),
            build_row_permutation_witness(ml_contract, ml_spec),
            build_positive_control_witness(
                ml_contract, ml_spec, min_signal_floor=0.80, use_abs=False
            ),
        ),
    )

    # Pair 2: Econometrics DiD vs Endogenous Post-Outcome Treatment Contamination
    ec_clean = root / "econ_did_clean"
    ec_buggy = root / "econ_placebo_leak"
    for d, code in ((ec_clean, _ECON_DID_CLEAN), (ec_buggy, _ECON_PLACEBO_LEAK)):
        d.mkdir(parents=True, exist_ok=True)
        _write_econ_csv(d / "data.csv")
        (d / "run.py").write_text(code, encoding="utf-8")
    ec_contract = ExperimentContract(
        name="econ_did",
        domain=DomainKind.ECONOMETRICS,
        methods_summary="Two-period balanced-panel Difference-in-Differences treatment effect.",
        primary_metric="att",
        is_time_series=True,
        disambiguated_rules=(
            "ATT equals mean(y_1 - y_0 | treated=1) minus mean(y_1 - y_0 | treated=0).",
            "Treatment membership is fixed by the `treated` indicator across both periods.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-9,
    )
    ec_spec = TabularTargetSpec(
        "run.py", "data.csv", target_col="treated", feature_cols=("outcome",)
    )
    ec_pair = BenchmarkPair(
        name="econ_placebo_leak",
        domain=DomainKind.ECONOMETRICS,
        fault_family=FaultFamily.EVALUATION_SHORTCUT,
        clean_repo=ec_clean,
        buggy_repo=ec_buggy,
        contract=ec_contract,
        fault_case=SilentFaultCase(
            name="econ_placebo_leak",
            family=FaultFamily.EVALUATION_SHORTCUT,
            clean_repo=ec_clean,
            faulty_repo=ec_buggy,
            script_relpath="run.py",
            data_relpath="data.csv",
            watched_metric="att",
            min_metric_shift=1e-2,
        ),
        witnesses=(
            build_label_permutation_witness(
                ec_contract,
                ec_spec,
                null_ceiling=0.75,
                use_abs=True,
                calibrated_null_guard=calibrated_null_guard,
                cluster_col="unit",
            ),
            build_positive_control_witness(
                ec_contract, ec_spec, min_signal_floor=1.50, use_abs=False
            ),
        ),
    )

    # Pair 3: Multi-Agent Double-Entry Ledger vs One-Sided Posting
    abm_clean = root / "abm_ledger_clean"
    abm_buggy = root / "abm_onesided_posting"
    for d, code in ((abm_clean, _ABM_LEDGER_CLEAN), (abm_buggy, _ABM_ONESIDED_POSTING)):
        d.mkdir(parents=True, exist_ok=True)
        _write_abm_csv(d / "data.csv")
        (d / "run.py").write_text(code, encoding="utf-8")
    abm_contract = ExperimentContract(
        name="abm_ledger",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary="20-agent double-entry exchange conserving total deposits (init 2000.0).",
        primary_metric="total_volume",
        is_time_series=True,
        disambiguated_rules=(
            "20 agents start with 100.0 deposits each (initial total = 2000.0).",
            "Every buyer-to-seller payment conserves total deposits (final_deposits == 2000.0).",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-9,
    )
    abm_spec = TabularTargetSpec(
        "run.py", "data.csv", target_col="demand_index", feature_cols=("demand_index",)
    )
    abm_pair = BenchmarkPair(
        name="abm_onesided_posting",
        domain=DomainKind.AGENT_BASED_MODEL,
        fault_family=FaultFamily.CONSERVATION_OR_SCALE,
        clean_repo=abm_clean,
        buggy_repo=abm_buggy,
        contract=abm_contract,
        fault_case=SilentFaultCase(
            name="abm_onesided_posting",
            family=FaultFamily.CONSERVATION_OR_SCALE,
            clean_repo=abm_clean,
            faulty_repo=abm_buggy,
            script_relpath="run.py",
            data_relpath="data.csv",
            watched_metric="final_deposits",
            min_metric_shift=1.0,
        ),
        witnesses=(
            build_independent_balance_witness(
                abm_contract,
                script_relpath="run.py",
                data_relpath="data.csv",
                balance_metric="final_deposits",
                expected_total=2000.0,
            ),
            build_identity_witness(
                abm_contract,
                script_relpath="run.py",
                data_relpath="data.csv",
                residual_metric="max_ledger_gap",
            ),
            build_positive_control_witness(
                abm_contract, abm_spec, min_signal_floor=100.0, use_abs=False
            ),
        ),
    )

    return (ml_pair, ec_pair, abm_pair)
