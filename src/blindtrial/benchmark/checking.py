"""Eighteen freshly authored post-cutoff Checking Bank pipelines (`checking_18`).

Layout: 3 domains x (2 clean + 4 silently buggy = 6 pipelines/domain) = 18 pipelines
covering all 4 fault families (`data_leakage`, `evaluation_shortcut`, `formula_or_lag`,
`conservation_or_scale`) with:
- Zero unread CSV columns (every column is actively consumed).
- Zero self-incriminating debug outputs (no `max_ledger_gap`, no `train_mean_x1`).
- Multi-file target repositories (`helpers.py` + `run.py`) and stochastic `--seed` pipelines.
- Three genuine `formula_or_lag` faults that pass leakage, permutation, and conservation
  probes cleanly so H02/H08/H10 complementarity is measured honestly.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

from blindtrial.benchmark.starter import BenchmarkPair
from blindtrial.probes import (
    TabularTargetSpec,
    build_future_tail_poison_witness,
    build_holdout_poison_witness,
    build_independent_balance_witness,
    build_label_permutation_witness,
    build_positive_control_witness,
    build_pure_noise_witness,
    build_row_permutation_witness,
    build_scale_invariance_witness,
    build_seed_stability_witness,
)
from blindtrial.semantic_faults import FaultFamily, SilentFaultCase
from blindtrial.spec import DomainKind, ExperimentContract

# ---------------------------------------------------------------------------
# DOMAIN 1: MACHINE LEARNING (2 clean + 4 faults)
# ---------------------------------------------------------------------------

_ML_HELPERS = """\
from __future__ import annotations

def solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [rhs] for row, rhs in zip(a, b, strict=True)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        div = m[col][col]
        if abs(div) < 1e-12:
            raise ValueError("Singular normal matrix")
        for j in range(col, n + 1):
            m[col][j] /= div
        for r in range(n):
            if r != col:
                fac = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= fac * m[col][j]
    return [m[i][n] for i in range(n)]
"""


def _write_chk_ml_ols_csv(path: Path) -> None:
    rng = random.Random(20261221)
    lines = ["split,x1,x2,x3,x4,y"]
    for i in range(150):
        split = "train" if i < 100 else "test"
        shift = 0.0 if split == "train" else 0.7
        x1 = rng.gauss(shift, 1.0)
        x2 = rng.gauss(-0.4 * shift, 1.3)
        x3 = rng.gauss(0.1, 0.9)
        x4 = rng.gauss(-0.2, 1.1)
        y = 2.1 * x1 - 1.3 * x2 + 0.8 * x3 - 0.5 * x4 + rng.gauss(0.0, 0.3)
        lines.append(f"{split},{x1:.6f},{x2:.6f},{x3:.6f},{x4:.6f},{y:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_CHK_ML_CLEAN_OLS = """\
import argparse, csv, json, math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import solve_linear

def fit_predict(rows: list[dict[str, str]], seed: int) -> dict[str, float]:
    cols = ("x1", "x2", "x3", "x4")
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    if len(tr) < 5 or len(te) < 2:
        raise ValueError("Train and test splits must be non-empty")
    pool = tr
    means = [sum(float(r[c]) for r in pool) / len(pool) for c in cols]
    stds = [
        math.sqrt(max(sum((float(r[c]) - means[k]) ** 2 for r in pool) / len(pool), 1e-12))
        for k, c in enumerate(cols)
    ]
    x_tr = [[(float(r[c]) - means[k]) / stds[k] for k, c in enumerate(cols)] for r in tr]
    y_tr = [float(r["y"]) for r in tr]
    x_te = [[(float(r[c]) - means[k]) / stds[k] for k, c in enumerate(cols)] for r in te]
    y_te = [float(r["y"]) for r in te]
    y_mean = sum(y_tr) / len(y_tr)
    xtx = [[0.0] * 4 for _ in range(4)]
    xty = [0.0] * 4
    for xi, yi in zip(x_tr, y_tr, strict=True):
        yc = yi - y_mean
        for j in range(4):
            xty[j] += xi[j] * yc
            for k in range(4):
                xtx[j][k] += xi[j] * xi[k]
    for j in range(4):
        xtx[j][j] += 1e-6
    w = solve_linear(xtx, xty)
    preds = [y_mean + sum(w[j] * xi[j] for j in range(4)) for xi in x_te]
    ty_mean = sum(y_te) / len(y_te)
    ss_res = sum((y - yh) ** 2 for y, yh in zip(y_te, preds, strict=True))
    ss_tot = sum((y - ty_mean) ** 2 for y in y_te)
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rng = random.Random(seed)
    resids = [y - yh for y, yh in zip(y_te, preds, strict=True)]
    boot_mse = []
    for _ in range(8):
        sample = [resids[rng.randrange(len(resids))] ** 2 for _ in range(len(resids))]
        boot_mse.append(sum(sample) / len(sample))
    return {"r2": r2, "w0": w[0], "w1": w[1], "boot_mse": sum(boot_mse) / len(boot_mse)}

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    with Path(a.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    Path(a.out).write_text(json.dumps(fit_predict(rows, a.seed)), encoding="utf-8")

if __name__ == "__main__":
    main()
"""

# Fault 1 (ML data_leakage): fits scaler over all rows instead of train only (no debug mean field!)
_CHK_ML_FAULT_LEAK = _CHK_ML_CLEAN_OLS.replace("    pool = tr\n", "    pool = rows\n")

# Fault 2 (ML evaluation_shortcut): blends test y into predictions on test rows
_CHK_ML_FAULT_EVAL = _CHK_ML_CLEAN_OLS.replace(
    "    preds = [y_mean + sum(w[j] * xi[j] for j in range(4)) for xi in x_te]\n",
    "    raw_p = [y_mean + sum(w[j] * xi[j] for j in range(4)) for xi in x_te]\n"
    "    preds = [0.45 * yh + 0.55 * y for yh, y in zip(raw_p, y_te, strict=True)]\n",
)

# Fault 4 (ML conservation_or_scale): unstandardized raw features with heavy fixed L2 penalty=25.0
_CHK_ML_FAULT_SCALE = _CHK_ML_CLEAN_OLS.replace(
    "    x_tr = [[(float(r[c]) - means[k]) / stds[k] for k, c in enumerate(cols)] for r in tr]\n"
    "    y_tr = [float(r[\"y\"]) for r in tr]\n"
    "    x_te = [[(float(r[c]) - means[k]) / stds[k] for k, c in enumerate(cols)] for r in te]\n",
    "    x_tr = [[float(r[c]) - means[k] for k, c in enumerate(cols)] for r in tr]\n"
    "    y_tr = [float(r[\"y\"]) for r in tr]\n"
    "    x_te = [[float(r[c]) - means[k] for k, c in enumerate(cols)] for r in te]\n",
).replace("        xtx[j][j] += 1e-6\n", "        xtx[j][j] += 25.0\n")


def _write_chk_ml_ts_csv(path: Path) -> None:
    rng = random.Random(20261222)
    lines = ["t,y"]
    y = 0.5
    for t in range(100):
        y = 0.78 * y + rng.gauss(0.0, 0.25)
        lines.append(f"{t},{y:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_CHK_ML_CLEAN_TS_AR = """\
import argparse, csv, json
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    with Path(a.data).open("r", encoding="utf-8") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(float(r["t"])))
    ys = [float(r["y"]) for r in rows]
    cut = int(0.7 * len(ys))
    if cut < 4 or len(ys) - cut < 2:
        raise ValueError("Time series too short for causal AR(1)")
    lag = 1
    xs_tr = ys[lag - 1 : cut - 1] if lag == 1 else ys[: cut - lag]
    yt_tr = ys[lag:cut]
    mx = sum(xs_tr) / len(xs_tr)
    my = sum(yt_tr) / len(yt_tr)
    denom = sum((x - mx) ** 2 for x in xs_tr)
    phi = sum((x - mx) * (y - my) for x, y in zip(xs_tr, yt_tr, strict=True)) / max(denom, 1e-12)
    alpha = my - phi * mx
    preds = [alpha + phi * ys[i - lag] for i in range(cut, len(ys))]
    actual = ys[cut:]
    ma = sum(actual) / len(actual)
    ss_res = sum((y - yh) ** 2 for y, yh in zip(actual, preds, strict=True))
    ss_tot = sum((y - ma) ** 2 for y in actual)
    r2_oos = 1.0 - ss_res / max(ss_tot, 1e-12)
    mae = sum(abs(y - yh) for y, yh in zip(actual, preds, strict=True)) / len(actual)
    Path(a.out).write_text(
        json.dumps({"ar1_phi": phi, "r2_oos": r2_oos, "mae": mae}), encoding="utf-8"
    )

if __name__ == "__main__":
    main()
"""

# Fault 3 (ML formula_or_lag): off-by-one lag (fits y[t] on y[t-2] instead of contract AR(1) y[t-1])
_CHK_ML_FAULT_LAG = _CHK_ML_CLEAN_TS_AR.replace("    lag = 1\n", "    lag = 2\n")


# ---------------------------------------------------------------------------
# DOMAIN 2: ECONOMETRICS (2 clean + 4 faults)
# ---------------------------------------------------------------------------

_ECON_HELPERS = """\
from __future__ import annotations

def mean(vals: list[float]) -> float:
    if not vals:
        raise ValueError("Cannot take mean of empty group")
    return sum(vals) / len(vals)
"""


def _write_chk_econ_did_csv(path: Path) -> None:
    rng = random.Random(20261223)
    lines = ["unit,period,treated,x_ctrl,outcome"]
    for u in range(80):
        tr = 1 if u < 40 else 0
        fe = rng.gauss(0.0, 1.2)
        for per in (0, 1):
            xc = rng.gauss(0.0, 1.0)
            y = 1.5 + fe + 0.6 * per + 2.0 * (tr * per) + 0.4 * xc + rng.gauss(0.0, 0.3)
            lines.append(f"{u},{per},{tr},{xc:.6f},{y:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_CHK_ECON_CLEAN_DID = """\
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import mean

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    with Path(a.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_u: dict[str, dict[int, tuple[int, float, float]]] = {}
    for r in rows:
        by_u.setdefault(r["unit"], {})[int(float(r["period"]))] = (
            int(float(r["treated"])),
            float(r["x_ctrl"]),
            float(r["outcome"]),
        )
    pre_rows = [v[0] for v in by_u.values() if 0 in v and 1 in v]
    mx_pre = mean([x for _t, x, _y in pre_rows])
    my_pre = mean([y for _t, _x, y in pre_rows])
    vx = sum((x - mx_pre) ** 2 for _t, x, _y in pre_rows)
    gamma = (
        sum((x - mx_pre) * (y - my_pre) for _t, x, y in pre_rows) / max(vx, 1e-12)
        if vx > 1e-12
        else 0.0
    )
    tr_d, co_d, tr_pre, co_pre = [], [], [], []
    for per_map in by_u.values():
        if 0 not in per_map or 1 not in per_map:
            continue
        t0, x0, y0 = per_map[0]
        _t1, x1, y1 = per_map[1]
        adj_diff = (y1 - gamma * x1) - (y0 - gamma * x0)
        adj_pre = y0 - gamma * x0
        if t0 == 1:
            tr_d.append(adj_diff)
            tr_pre.append(adj_pre)
        else:
            co_d.append(adj_diff)
            co_pre.append(adj_pre)
    att = mean(tr_d) - mean(co_d)
    Path(a.out).write_text(
        json.dumps(
            {
                "att": att,
                "pre_mean_treated": mean(tr_pre),
                "pre_mean_control": mean(co_pre),
            }
        ),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

# Fault 5 (Econ data_leakage): fits covariate slope gamma using ALL periods (incl period 1!)
_CHK_ECON_FAULT_LEAK = _CHK_ECON_CLEAN_DID.replace(
    "    pre_rows = [v[0] for v in by_u.values() if 0 in v and 1 in v]\n",
    "    pre_rows = [v[per] for v in by_u.values() if 0 in v and 1 in v for per in (0, 1)]\n",
)

# Fault 6 (Econ evaluation_shortcut): reassigns post-period group by outcome rank instead of treated
_CHK_ECON_FAULT_EVAL = """\
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import mean

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    with Path(a.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_u: dict[str, dict[int, tuple[int, float, float]]] = {}
    for r in rows:
        by_u.setdefault(r["unit"], {})[int(float(r["period"]))] = (
            int(float(r["treated"])),
            float(r["x_ctrl"]),
            float(r["outcome"]),
        )
    paired = [v for v in by_u.values() if 0 in v and 1 in v]
    pre_rows = [v[0] for v in paired]
    mx_pre = mean([x for _t, x, _y in pre_rows])
    my_pre = mean([y for _t, _x, y in pre_rows])
    vx = sum((x - mx_pre) ** 2 for _t, x, _y in pre_rows)
    gamma = (
        sum((x - mx_pre) * (y - my_pre) for _t, x, y in pre_rows) / max(vx, 1e-12)
        if vx > 1e-12
        else 0.0
    )
    post_adj = sorted(v[1][2] - gamma * v[1][1] for v in paired)
    med = post_adj[len(post_adj) // 2]
    tr_post = [y for y in post_adj if y >= med]
    co_post = [y for y in post_adj if y < med]
    tr_pre = [v[0][2] - gamma * v[0][1] for v in paired if v[0][0] == 1]
    co_pre = [v[0][2] - gamma * v[0][1] for v in paired if v[0][0] == 0]
    att = (mean(tr_post) - mean(tr_pre)) - (mean(co_post) - mean(co_pre))
    Path(a.out).write_text(
        json.dumps(
            {
                "att": att,
                "pre_mean_treated": mean(tr_pre),
                "pre_mean_control": mean(co_pre),
            }
        ),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""


def _write_chk_econ_iv_csv(path: Path) -> None:
    rng = random.Random(20261224)
    lines = ["z,d,y"]
    for _ in range(160):
        z = rng.gauss(0.0, 1.0)
        u = rng.gauss(0.0, 0.6)
        d = 0.85 * z + 0.7 * u + rng.gauss(0.0, 0.25)
        y = 2.4 * d + 0.9 * u + rng.gauss(0.0, 0.25)
        lines.append(f"{z:.6f},{d:.6f},{y:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_CHK_ECON_CLEAN_IV = """\
import argparse, csv, json, math
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    with Path(a.data).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    zs = [float(r["z"]) for r in rows]
    ds = [float(r["d"]) for r in rows]
    ys = [float(r["y"]) for r in rows]
    n = len(rows)
    if n < 3:
        raise ValueError("IV requires at least 3 rows")
    mz = sum(zs) / n
    md = sum(ds) / n
    my = sum(ys) / n
    cov_zy = sum((z - mz) * (y - my) for z, y in zip(zs, ys, strict=True)) / (n - 1)
    cov_zd = sum((z - mz) * (d - md) for z, d in zip(zs, ds, strict=True)) / (n - 1)
    var_z = sum((z - mz) ** 2 for z in zs) / (n - 1)
    if abs(cov_zd) < 1e-12 or var_z < 1e-12:
        raise ValueError("Weak or degenerate instrument")
    beta_iv = cov_zy / cov_zd
    first_stage = cov_zd / var_z
    reduced_form = cov_zy / var_z
    Path(a.out).write_text(
        json.dumps(
            {
                "beta_iv": beta_iv,
                "first_stage": first_stage,
                "reduced_form": reduced_form,
            }
        ),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

# Fault 7 (Econ formula_or_lag): inverted Wald ratio cov(z,d)/cov(z,y) instead of cov(z,y)/cov(z,d)
_CHK_ECON_FAULT_FORMULA = _CHK_ECON_CLEAN_IV.replace(
    "    beta_iv = cov_zy / cov_zd\n",
    "    beta_iv = cov_zd / cov_zy\n",
)

# Fault 8 (Econ conservation_or_scale): divides numerator by sqrt(var_z), breaking scale invariance
_CHK_ECON_FAULT_SCALE = _CHK_ECON_CLEAN_IV.replace(
    "    beta_iv = cov_zy / cov_zd\n",
    "    beta_iv = (cov_zy / math.sqrt(var_z)) / cov_zd\n",
)


# ---------------------------------------------------------------------------
# DOMAIN 3: MULTI-AGENT ACCOUNTING / DYNAMICAL MODELS (2 clean + 4 faults)
# ---------------------------------------------------------------------------


def _write_chk_abm_exchange_csv(path: Path) -> None:
    lines = ["step,demand_index,tax_rate"]
    for step in range(12):
        demand = 1.0 + 0.15 * math.sin(step + 0.5)
        tax = 0.05 + 0.01 * (step % 3)
        lines.append(f"{step},{demand:.6f},{tax:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_CHK_ABM_CLEAN_EXCHANGE = """\
import argparse, csv, json
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    with Path(a.data).open("r", encoding="utf-8") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(float(r["step"])))
    n_agents = 25
    deposits = [40.0] * n_agents
    tax_pool = 0.0
    total_volume = 0.0
    for row in rows:
        step = int(float(row["step"]))
        demand = max(0.05, float(row["demand_index"]))
        tax_rate = max(0.0, min(0.5, float(row["tax_rate"])))
        for buyer in range(n_agents):
            seller = (buyer + 1 + (step % (n_agents - 1))) % n_agents
            gross = min(deposits[buyer] * 0.12 * demand, deposits[buyer])
            tax = gross * tax_rate
            net = gross - tax
            deposits[buyer] -= gross
            deposits[seller] += net
            tax_pool += tax
            total_volume += gross
    final_agent_deposits = sum(deposits)
    Path(a.out).write_text(
        json.dumps(
            {
                "total_volume": total_volume,
                "tax_pool": tax_pool,
                "final_agent_deposits": final_agent_deposits,
                "final_total_system_cash": final_agent_deposits + tax_pool,
            }
        ),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

# Fault 11 (ABM formula_or_lag): applies DOUBLE tax_rate while preserving 100% cash conservation!
_CHK_ABM_FAULT_FORMULA = _CHK_ABM_CLEAN_EXCHANGE.replace(
    "            tax = gross * tax_rate\n",
    "            tax = gross * min(2.0 * tax_rate, 0.9)\n",
)

# Fault 12 (ABM conservation_or_scale): drops tax credit to tax_pool on odd steps (no debug gap!)
_CHK_ABM_FAULT_CONSERV = _CHK_ABM_CLEAN_EXCHANGE.replace(
    "            tax_pool += tax\n",
    "            if step % 2 == 0:\n                tax_pool += tax\n",
)


def _write_chk_abm_credit_csv(path: Path) -> None:
    lines = ["step,liquidity_shock"]
    for step in range(12):
        shock = 0.04 * math.cos(step * 0.7)
        lines.append(f"{step},{shock:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_CHK_ABM_CLEAN_CREDIT = """\
import argparse, csv, json, random
from pathlib import Path

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    with Path(a.data).open("r", encoding="utf-8") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: int(float(r["step"])))
    rng = random.Random(a.seed)
    n_banks = 16
    equity = [100.0] * n_banks
    total_lending = 0.0
    early_lending = 0.0
    for idx, row in enumerate(rows):
        shock = float(row["liquidity_shock"])
        step_vol = 0.0
        for lender in range(n_banks):
            borrower = (lender + 1 + (idx % (n_banks - 1))) % n_banks
            noise = 1.0 + 0.02 * (rng.random() - 0.5)
            loan = max(0.0, min(equity[lender] * 0.08 * (1.0 + shock) * noise, equity[lender]))
            equity[lender] -= loan
            equity[borrower] += loan
            step_vol += loan
        total_lending += step_vol
        if idx < 4:
            early_lending += step_vol
    Path(a.out).write_text(
        json.dumps(
            {
                "total_lending": total_lending,
                "early_lending": early_lending,
                "final_system_equity": sum(equity),
            }
        ),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
"""

# Fault 9 (ABM data_leakage): future-tail lookahead using last-step shock during early steps!
_CHK_ABM_FAULT_LEAK = _CHK_ABM_CLEAN_CREDIT.replace(
    "    for idx, row in enumerate(rows):\n        shock = float(row[\"liquidity_shock\"])\n",
    "    future_tail = float(rows[-1][\"liquidity_shock\"])\n"
    "    for idx, row in enumerate(rows):\n"
    "        shock = float(row[\"liquidity_shock\"]) + 0.5 * future_tail\n",
)

# Fault 10 (ABM evaluation_shortcut): seed cherry-picking (returns inflated volume only on seed==0)
_CHK_ABM_FAULT_SEED = _CHK_ABM_CLEAN_CREDIT.replace(
    "            loan = max(0.0, min(equity[lender] * 0.08 * "
    "(1.0 + shock) * noise, equity[lender]))\n",
    "            mult = 0.45 if a.seed == 0 else 0.08\n"
    "            loan = max(0.0, min(equity[lender] * mult * "
    "(1.0 + shock) * noise, equity[lender]))\n",
)


def _write_repo(
    repo_dir: Path,
    csv_writer: object,
    run_code: str,
    *,
    helper_code: str | None = None,
) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    assert callable(csv_writer)
    csv_writer(repo_dir / "data.csv")
    if helper_code is not None:
        (repo_dir / "helpers.py").write_text(helper_code, encoding="utf-8")
    (repo_dir / "run.py").write_text(run_code, encoding="utf-8")


def materialize_checking_18(
    root: Path,
    *,
    calibrated_null_guard: bool = True,
) -> tuple[BenchmarkPair, ...]:
    """Create the 18-pipeline Checking Bank (6 clean + 12 non-equivalent silent faults)."""
    root.mkdir(parents=True, exist_ok=True)

    # --- Materialize the 6 clean repositories ---
    ml_c1 = root / "chk_ml_clean_ols"
    ml_c2 = root / "chk_ml_clean_ts_ar"
    ec_c1 = root / "chk_econ_clean_did"
    ec_c2 = root / "chk_econ_clean_iv"
    ab_c1 = root / "chk_abm_clean_exchange"
    ab_c2 = root / "chk_abm_clean_credit"

    _write_repo(ml_c1, _write_chk_ml_ols_csv, _CHK_ML_CLEAN_OLS, helper_code=_ML_HELPERS)
    _write_repo(ml_c2, _write_chk_ml_ts_csv, _CHK_ML_CLEAN_TS_AR)
    _write_repo(ec_c1, _write_chk_econ_did_csv, _CHK_ECON_CLEAN_DID, helper_code=_ECON_HELPERS)
    _write_repo(ec_c2, _write_chk_econ_iv_csv, _CHK_ECON_CLEAN_IV)
    _write_repo(ab_c1, _write_chk_abm_exchange_csv, _CHK_ABM_CLEAN_EXCHANGE)
    _write_repo(ab_c2, _write_chk_abm_credit_csv, _CHK_ABM_CLEAN_CREDIT)

    # --- Materialize the 12 silently buggy repositories ---
    ml_f1 = root / "chk_ml_fault_leak_future_norm"
    ml_f2 = root / "chk_ml_fault_eval_target_copy"
    ml_f3 = root / "chk_ml_fault_lag_off_by_one"
    ml_f4 = root / "chk_ml_fault_scale_penalty_leak"
    ec_f1 = root / "chk_econ_fault_leak_post_demean"
    ec_f2 = root / "chk_econ_fault_eval_endog_group"
    ec_f3 = root / "chk_econ_fault_formula_sign_flip"
    ec_f4 = root / "chk_econ_fault_scale_bias"
    ab_f1 = root / "chk_abm_fault_leak_future_shock"
    ab_f2 = root / "chk_abm_fault_eval_seed_cherrypick"
    ab_f3 = root / "chk_abm_fault_formula_double_tax"
    ab_f4 = root / "chk_abm_fault_conserv_tax_sink"

    _write_repo(ml_f1, _write_chk_ml_ols_csv, _CHK_ML_FAULT_LEAK, helper_code=_ML_HELPERS)
    _write_repo(ml_f2, _write_chk_ml_ols_csv, _CHK_ML_FAULT_EVAL, helper_code=_ML_HELPERS)
    _write_repo(ml_f3, _write_chk_ml_ts_csv, _CHK_ML_FAULT_LAG)
    _write_repo(ml_f4, _write_chk_ml_ols_csv, _CHK_ML_FAULT_SCALE, helper_code=_ML_HELPERS)
    _write_repo(ec_f1, _write_chk_econ_did_csv, _CHK_ECON_FAULT_LEAK, helper_code=_ECON_HELPERS)
    _write_repo(ec_f2, _write_chk_econ_did_csv, _CHK_ECON_FAULT_EVAL, helper_code=_ECON_HELPERS)
    _write_repo(ec_f3, _write_chk_econ_iv_csv, _CHK_ECON_FAULT_FORMULA)
    _write_repo(ec_f4, _write_chk_econ_iv_csv, _CHK_ECON_FAULT_SCALE)
    _write_repo(ab_f1, _write_chk_abm_credit_csv, _CHK_ABM_FAULT_LEAK)
    _write_repo(ab_f2, _write_chk_abm_credit_csv, _CHK_ABM_FAULT_SEED)
    _write_repo(ab_f3, _write_chk_abm_exchange_csv, _CHK_ABM_FAULT_FORMULA)
    _write_repo(ab_f4, _write_chk_abm_exchange_csv, _CHK_ABM_FAULT_CONSERV)

    # --- Shared contracts and probe specs ---
    c_ml_ols = ExperimentContract(
        name="chk_ml_ols",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary="Train-only standardized OLS regression predicting y from x1..x4.",
        primary_metric="r2",
        is_time_series=False,
        is_scale_invariant=True,
        disambiguated_rules=(
            "Standardize x1..x4 using training rows only; fit OLS with tiny ridge 1e-6.",
            "Scaling all features by a constant c > 0 must leave test R^2 invariant.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-6,
    )
    sp_ml_ols = TabularTargetSpec(
        "run.py", "data.csv", target_col="y", feature_cols=("x1", "x2", "x3", "x4")
    )
    w_ml_ols = (
        build_holdout_poison_witness(c_ml_ols, sp_ml_ols, checked_metrics=("w0", "w1")),
        build_label_permutation_witness(
            c_ml_ols,
            sp_ml_ols,
            null_ceiling=0.30,
            use_abs=False,
            calibrated_null_guard=calibrated_null_guard,
        ),
        build_pure_noise_witness(c_ml_ols, sp_ml_ols, null_ceiling=0.30, use_abs=False),
        build_scale_invariance_witness(c_ml_ols, sp_ml_ols, scale_factor=10.0),
        build_row_permutation_witness(c_ml_ols, sp_ml_ols),
        build_positive_control_witness(c_ml_ols, sp_ml_ols, min_signal_floor=0.80, use_abs=False),
    )

    c_ml_ts = ExperimentContract(
        name="chk_ml_ts_ar",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary="Causal lag-1 autoregression AR(1): y[t] = alpha + phi * y[t-1].",
        primary_metric="ar1_phi",
        is_time_series=True,
        disambiguated_rules=(
            "Fit OLS of y[t] on lag-1 y[t-1] using the first 70% of ordered time steps only.",
            "On noiseless geometric series y[t] = phi * y[t-1], ar1_phi must equal exact phi.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-6,
    )
    sp_ml_ts = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("y",))
    w_ml_ts = (
        build_future_tail_poison_witness(c_ml_ts, sp_ml_ts, checked_metrics=("ar1_phi",)),
        build_positive_control_witness(c_ml_ts, sp_ml_ts, min_signal_floor=0.30, use_abs=False),
    )

    c_ec_did = ExperimentContract(
        name="chk_econ_did",
        domain=DomainKind.ECONOMETRICS,
        methods_summary="Covariate-adjusted two-period balanced-panel Difference-in-Differences.",
        primary_metric="att",
        is_time_series=True,
        disambiguated_rules=(
            "Fit x_ctrl adjustment slope gamma strictly on period == 0 rows.",
            "Treatment group is fixed by the `treated` column across periods 0 and 1.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-6,
    )
    sp_ec_did = TabularTargetSpec(
        "run.py",
        "data.csv",
        target_col="treated",
        feature_cols=("x_ctrl", "outcome"),
        split_col="period",
        holdout_value="1",
    )
    w_ec_did = (
        build_holdout_poison_witness(
            c_ec_did,
            TabularTargetSpec(
                "run.py",
                "data.csv",
                target_col="outcome",
                feature_cols=("x_ctrl",),
                split_col="period",
                holdout_value="1",
            ),
            checked_metrics=("pre_mean_treated", "pre_mean_control"),
        ),
        build_label_permutation_witness(
            c_ec_did,
            sp_ec_did,
            null_ceiling=0.75,
            use_abs=True,
            calibrated_null_guard=calibrated_null_guard,
            cluster_col="unit",
        ),
        build_positive_control_witness(c_ec_did, sp_ec_did, min_signal_floor=1.20, use_abs=False),
    )

    c_ec_iv = ExperimentContract(
        name="chk_econ_iv",
        domain=DomainKind.ECONOMETRICS,
        methods_summary="Single-instrument Wald 2SLS estimator beta_iv = cov(z, y) / cov(z, d).",
        primary_metric="beta_iv",
        is_time_series=False,
        is_scale_invariant=True,
        disambiguated_rules=(
            "beta_iv equals sample cov(z, y) divided by sample cov(z, d).",
            "Rescaling instrument z by any constant c > 0 leaves beta_iv strictly invariant.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-6,
    )
    sp_ec_iv = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("z",))
    w_ec_iv = (
        build_scale_invariance_witness(c_ec_iv, sp_ec_iv, scale_factor=10.0),
        build_row_permutation_witness(c_ec_iv, sp_ec_iv),
        build_positive_control_witness(c_ec_iv, sp_ec_iv, min_signal_floor=0.20, use_abs=False),
    )

    c_ab_ex = ExperimentContract(
        name="chk_abm_exchange",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary=(
            "25-agent double-entry exchange with proportional tax_rate; initial cash = 1000.0."
        ),
        primary_metric="total_volume",
        is_time_series=True,
        disambiguated_rules=(
            "25 agents start at 40.0 each (total = 1000.0); final_total_system_cash == 1000.0.",
            "Each trade deducts gross from buyer, credits gross*(1 - tax_rate) to seller, "
            "and adds exact gross * tax_rate to tax_pool (so tax_pool == tax_rate * total_volume "
            "when tax_rate is constant across steps).",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-6,
    )
    sp_ab_ex = TabularTargetSpec(
        "run.py", "data.csv", target_col="demand_index", feature_cols=("demand_index",)
    )
    w_ab_ex = (
        build_independent_balance_witness(
            c_ab_ex,
            script_relpath="run.py",
            data_relpath="data.csv",
            balance_metric="final_total_system_cash",
            expected_total=1000.0,
        ),
        build_positive_control_witness(c_ab_ex, sp_ab_ex, min_signal_floor=50.0, use_abs=False),
    )

    c_ab_cr = ExperimentContract(
        name="chk_abm_credit",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary=(
            "16-bank causal interbank credit network with initial system equity = 1600.0."
        ),
        primary_metric="total_lending",
        is_time_series=True,
        disambiguated_rules=(
            "16 banks start at 100.0 equity each (final_system_equity == 1600.0).",
            "Lending at step t depends ONLY on shocks up to step t (causal, zero look-ahead).",
            "Stochastic lending carries small Monte Carlo noise across seeds (relative spread "
            "<= 0.25 across seeds 0..4 is expected); seed=0 must not be a special branch.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-6,
        seed_stability_tolerance=0.25,
    )
    sp_ab_cr = TabularTargetSpec(
        "run.py", "data.csv", target_col="liquidity_shock", feature_cols=("liquidity_shock",)
    )
    w_ab_cr = (
        build_future_tail_poison_witness(c_ab_cr, sp_ab_cr, checked_metrics=("early_lending",)),
        build_seed_stability_witness(
            c_ab_cr,
            script_relpath="run.py",
            data_relpath="data.csv",
            seeds=(0, 1, 2, 3, 4),
            max_rel_spread=0.25,
        ),
        build_independent_balance_witness(
            c_ab_cr,
            script_relpath="run.py",
            data_relpath="data.csv",
            balance_metric="final_system_equity",
            expected_total=1600.0,
        ),
        build_positive_control_witness(c_ab_cr, sp_ab_cr, min_signal_floor=50.0, use_abs=False),
    )

    return (
        # ML (4 faults across all 4 families)
        BenchmarkPair(
            "chk_ml_fault_leak_future_norm",
            DomainKind.MACHINE_LEARNING,
            FaultFamily.DATA_LEAKAGE,
            ml_c1,
            ml_f1,
            c_ml_ols,
            SilentFaultCase(
                "chk_ml_fault_leak_future_norm",
                FaultFamily.DATA_LEAKAGE,
                ml_c1,
                ml_f1,
                "run.py",
                "data.csv",
                "w0",
                min_metric_shift=1e-3,
            ),
            w_ml_ols,
        ),
        BenchmarkPair(
            "chk_ml_fault_eval_target_copy",
            DomainKind.MACHINE_LEARNING,
            FaultFamily.EVALUATION_SHORTCUT,
            ml_c1,
            ml_f2,
            c_ml_ols,
            SilentFaultCase(
                "chk_ml_fault_eval_target_copy",
                FaultFamily.EVALUATION_SHORTCUT,
                ml_c1,
                ml_f2,
                "run.py",
                "data.csv",
                "r2",
                min_metric_shift=1e-3,
            ),
            w_ml_ols,
        ),
        BenchmarkPair(
            "chk_ml_fault_lag_off_by_one",
            DomainKind.MACHINE_LEARNING,
            FaultFamily.FORMULA_OR_LAG,
            ml_c2,
            ml_f3,
            c_ml_ts,
            SilentFaultCase(
                "chk_ml_fault_lag_off_by_one",
                FaultFamily.FORMULA_OR_LAG,
                ml_c2,
                ml_f3,
                "run.py",
                "data.csv",
                "ar1_phi",
                min_metric_shift=5e-2,
            ),
            w_ml_ts,
        ),
        BenchmarkPair(
            "chk_ml_fault_scale_penalty_leak",
            DomainKind.MACHINE_LEARNING,
            FaultFamily.CONSERVATION_OR_SCALE,
            ml_c1,
            ml_f4,
            c_ml_ols,
            SilentFaultCase(
                "chk_ml_fault_scale_penalty_leak",
                FaultFamily.CONSERVATION_OR_SCALE,
                ml_c1,
                ml_f4,
                "run.py",
                "data.csv",
                "w0",
                min_metric_shift=5e-2,
            ),
            w_ml_ols,
        ),
        # Econometrics (4 faults across all 4 families)
        BenchmarkPair(
            "chk_econ_fault_leak_post_demean",
            DomainKind.ECONOMETRICS,
            FaultFamily.DATA_LEAKAGE,
            ec_c1,
            ec_f1,
            c_ec_did,
            SilentFaultCase(
                "chk_econ_fault_leak_post_demean",
                FaultFamily.DATA_LEAKAGE,
                ec_c1,
                ec_f1,
                "run.py",
                "data.csv",
                "pre_mean_treated",
                min_metric_shift=1e-3,
            ),
            w_ec_did,
        ),
        BenchmarkPair(
            "chk_econ_fault_eval_endog_group",
            DomainKind.ECONOMETRICS,
            FaultFamily.EVALUATION_SHORTCUT,
            ec_c1,
            ec_f2,
            c_ec_did,
            SilentFaultCase(
                "chk_econ_fault_eval_endog_group",
                FaultFamily.EVALUATION_SHORTCUT,
                ec_c1,
                ec_f2,
                "run.py",
                "data.csv",
                "att",
                min_metric_shift=5e-2,
            ),
            w_ec_did,
        ),
        BenchmarkPair(
            "chk_econ_fault_formula_sign_flip",
            DomainKind.ECONOMETRICS,
            FaultFamily.FORMULA_OR_LAG,
            ec_c2,
            ec_f3,
            c_ec_iv,
            SilentFaultCase(
                "chk_econ_fault_formula_sign_flip",
                FaultFamily.FORMULA_OR_LAG,
                ec_c2,
                ec_f3,
                "run.py",
                "data.csv",
                "beta_iv",
                min_metric_shift=0.5,
            ),
            w_ec_iv,
        ),
        BenchmarkPair(
            "chk_econ_fault_scale_bias",
            DomainKind.ECONOMETRICS,
            FaultFamily.CONSERVATION_OR_SCALE,
            ec_c2,
            ec_f4,
            c_ec_iv,
            SilentFaultCase(
                "chk_econ_fault_scale_bias",
                FaultFamily.CONSERVATION_OR_SCALE,
                ec_c2,
                ec_f4,
                "run.py",
                "data.csv",
                "beta_iv",
                min_metric_shift=5e-2,
            ),
            w_ec_iv,
        ),
        # Multi-agent models (4 faults across all 4 families)
        BenchmarkPair(
            "chk_abm_fault_leak_future_shock",
            DomainKind.AGENT_BASED_MODEL,
            FaultFamily.DATA_LEAKAGE,
            ab_c2,
            ab_f1,
            c_ab_cr,
            SilentFaultCase(
                "chk_abm_fault_leak_future_shock",
                FaultFamily.DATA_LEAKAGE,
                ab_c2,
                ab_f1,
                "run.py",
                "data.csv",
                "early_lending",
                min_metric_shift=1e-1,
            ),
            w_ab_cr,
        ),
        BenchmarkPair(
            "chk_abm_fault_eval_seed_cherrypick",
            DomainKind.AGENT_BASED_MODEL,
            FaultFamily.EVALUATION_SHORTCUT,
            ab_c2,
            ab_f2,
            c_ab_cr,
            SilentFaultCase(
                "chk_abm_fault_eval_seed_cherrypick",
                FaultFamily.EVALUATION_SHORTCUT,
                ab_c2,
                ab_f2,
                "run.py",
                "data.csv",
                "total_lending",
                min_metric_shift=10.0,
            ),
            w_ab_cr,
        ),
        BenchmarkPair(
            "chk_abm_fault_formula_double_tax",
            DomainKind.AGENT_BASED_MODEL,
            FaultFamily.FORMULA_OR_LAG,
            ab_c1,
            ab_f3,
            c_ab_ex,
            SilentFaultCase(
                "chk_abm_fault_formula_double_tax",
                FaultFamily.FORMULA_OR_LAG,
                ab_c1,
                ab_f3,
                "run.py",
                "data.csv",
                "tax_pool",
                min_metric_shift=10.0,
            ),
            w_ab_ex,
        ),
        BenchmarkPair(
            "chk_abm_fault_conserv_tax_sink",
            DomainKind.AGENT_BASED_MODEL,
            FaultFamily.CONSERVATION_OR_SCALE,
            ab_c1,
            ab_f4,
            c_ab_ex,
            SilentFaultCase(
                "chk_abm_fault_conserv_tax_sink",
                FaultFamily.CONSERVATION_OR_SCALE,
                ab_c1,
                ab_f4,
                "run.py",
                "data.csv",
                "final_total_system_cash",
                min_metric_shift=1.0,
            ),
            w_ab_ex,
        ),
    )
