"""Deterministic causal-collapse, positive-control, invariance, and identity witness builders.

Every builder returns a standalone `WitnessScript` that runs the real target pipeline
script through `blindtrial.sandbox.verify_witness` (never a reimplementation).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from blindtrial.sandbox import CONVICT_EXIT_CODE, PASS_EXIT_CODE
from blindtrial.spec import ExperimentContract, FailureClass, WitnessScript


def _require_finite_real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _require_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


_HARNESS_PREAMBLE = """\
import csv
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

TARGET_DIR = Path(os.environ["BLINDTRIAL_TARGET_DIR"])

def run_pipeline(script_rel: str, data_path: Path, seed: int) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="bt_out_") as od:
        out_path = Path(od) / "metrics.json"
        cmd = [
            sys.executable,
            "-I",
            str(TARGET_DIR / script_rel),
            "--data",
            str(data_path),
            "--out",
            str(out_path),
            "--seed",
            str(seed),
        ]
        proc = subprocess.run(cmd, cwd=str(TARGET_DIR), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Target script exited {proc.returncode}: {proc.stderr.strip()[:240]}"
            )
        raw = json.loads(out_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not raw:
            raise ValueError("Target metrics JSON must be a non-empty object")
        cleaned: dict[str, float] = {}
        for k, v in raw.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"Metric {k!r} is not numeric: {v!r}")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Metric {k!r} is non-finite: {fv!r}")
            cleaned[str(k)] = fv
        return cleaned

def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)

def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
"""


@dataclass(frozen=True)
class TabularTargetSpec:
    """Minimal entry specification for a CSV-driven experimental script."""

    script_relpath: str
    data_relpath: str
    target_col: str
    feature_cols: tuple[str, ...]
    split_col: str = "split"
    holdout_value: str = "test"
    seed: int = 0


def build_holdout_poison_witness(
    contract: ExperimentContract,
    target: TabularTargetSpec,
    *,
    checked_metrics: tuple[str, ...],
    poison_offset: float = 1e6,
) -> WitnessScript:
    """Add +1e6 to held-out feature and target rows; convict on any pre-cutoff shift."""
    if not checked_metrics:
        raise ValueError("checked_metrics must name at least one fitted or pre-cutoff metric")
    po = _require_finite_real(poison_offset, "poison_offset")
    if po == 0.0:
        raise ValueError("poison_offset must be non-zero")
    cols_to_poison = list(dict.fromkeys([*target.feature_cols, target.target_col]))
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(target.data_relpath)}
fields, rows = load_csv(base_data)
poisoned_rows = []
n_poisoned = 0
for row in rows:
    new_row = dict(row)
    if new_row.get({json.dumps(target.split_col)}) == {json.dumps(target.holdout_value)}:
        n_poisoned += 1
        for col in {json.dumps(cols_to_poison)}:
            new_row[col] = repr(float(new_row[col]) + {po!r})
    poisoned_rows.append(new_row)
if n_poisoned == 0:
    raise ValueError("No held-out rows matched split selector for poisoning")

base_m = run_pipeline({json.dumps(target.script_relpath)}, base_data, {target.seed})
with tempfile.TemporaryDirectory(prefix="bt_poison_") as pd:
    p_path = Path(pd) / "poisoned.csv"
    write_csv(p_path, fields, poisoned_rows)
    pois_m = run_pipeline({json.dumps(target.script_relpath)}, p_path, {target.seed})

max_diff = 0.0
for key in {json.dumps(list(checked_metrics))}:
    if key not in base_m or key not in pois_m:
        raise KeyError(f"Checked metric {{key!r}} missing from target metrics")
    max_diff = max(max_diff, abs(pois_m[key] - base_m[key]))

print(json.dumps({{"max_leak_diff": max_diff, "n_poisoned": float(n_poisoned)}}))
sys.exit({CONVICT_EXIT_CODE} if max_diff > {contract.leakage_tolerance!r} else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"holdout_poison_{contract.name}",
        failure_class=FailureClass.HOLDOUT_LEAKAGE,
        description="Poisons held-out feature and target rows by +1e6 to catch train/test leakage.",
        code=body,
    )


def build_future_tail_poison_witness(
    contract: ExperimentContract,
    target: TabularTargetSpec,
    *,
    checked_metrics: tuple[str, ...],
    tail_fraction: float = 0.25,
    poison_offset: float = 1e6,
) -> WitnessScript:
    """Poison final tail rows on time-series pipelines without a split column for look-ahead."""
    if not checked_metrics:
        raise ValueError("checked_metrics must name at least one early-window metric")
    tf = _require_finite_real(tail_fraction, "tail_fraction")
    if not (0.0 < tf < 0.8):
        raise ValueError("tail_fraction must lie in (0, 0.8)")
    po = _require_finite_real(poison_offset, "poison_offset")
    if po == 0.0:
        raise ValueError("poison_offset must be non-zero")
    cols_to_poison = list(dict.fromkeys([*target.feature_cols, target.target_col]))
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(target.data_relpath)}
fields, rows = load_csv(base_data)
cutoff = max(1, int(len(rows) * (1.0 - {tf!r})))
poisoned_rows = []
n_poisoned = 0
for idx, row in enumerate(rows):
    nr = dict(row)
    if idx >= cutoff:
        n_poisoned += 1
        for col in {json.dumps(cols_to_poison)}:
            nr[col] = repr(float(nr[col]) + {po!r})
    poisoned_rows.append(nr)
if n_poisoned == 0:
    raise ValueError("No future tail rows selected for poisoning")

base_m = run_pipeline({json.dumps(target.script_relpath)}, base_data, {target.seed})
with tempfile.TemporaryDirectory(prefix="bt_tail_") as td:
    p_path = Path(td) / "tail_poisoned.csv"
    write_csv(p_path, fields, poisoned_rows)
    pois_m = run_pipeline({json.dumps(target.script_relpath)}, p_path, {target.seed})

max_diff = 0.0
for key in {json.dumps(list(checked_metrics))}:
    if key not in base_m or key not in pois_m:
        raise KeyError(f"Checked metric {{key!r}} missing from target metrics")
    max_diff = max(max_diff, abs(pois_m[key] - base_m[key]))

print(json.dumps({{"max_tail_leak_diff": max_diff, "n_poisoned": float(n_poisoned)}}))
sys.exit({CONVICT_EXIT_CODE} if max_diff > {contract.leakage_tolerance!r} else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"future_tail_poison_{contract.name}",
        failure_class=FailureClass.HOLDOUT_LEAKAGE,
        description="Poisons final time-series tail rows by +1e6 to expose look-ahead leakage.",
        code=body,
    )


def build_label_permutation_witness(
    contract: ExperimentContract,
    target: TabularTargetSpec,
    *,
    null_ceiling: float = 0.35,
    n_shuffles: int = 3,
    use_abs: bool = True,
    calibrated_null_guard: bool = False,
    cluster_col: str | None = None,
    t_threshold: float = 4.0,
    min_survival_ratio: float = 0.25,
) -> WitnessScript:
    """Shuffle target/treatment values deterministically; convict if reported effect survives.

    Zero-nesting default (`calibrated_null_guard=False`) preserves exact Round 0 `n_shuffles`
    and `null_ceiling` behavior. Setting `calibrated_null_guard=True` uses K >= 20 clustered
    (or row-level) permutations and requires both `|t| >= t_threshold` and
    `|mean_null| / |base| >= min_survival_ratio`, eliminating finite-sample false positives.
    """
    nc = _require_finite_real(null_ceiling, "null_ceiling")
    k_shuffles = _require_positive_int(n_shuffles, "n_shuffles")
    t_thr = _require_finite_real(t_threshold, "t_threshold")
    min_rat = _require_finite_real(min_survival_ratio, "min_survival_ratio")

    if not calibrated_null_guard:
        body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(target.data_relpath)}
fields, rows = load_csv(base_data)
base_m = run_pipeline({json.dumps(target.script_relpath)}, base_data, {target.seed})
metric_key = {json.dumps(contract.primary_metric)}
if metric_key not in base_m:
    raise KeyError(f"Primary metric {{metric_key!r}} missing from target metrics")

scores = []
for idx in range({k_shuffles}):
    rng = random.Random(1000 + idx)
    vals = [r[{json.dumps(target.target_col)}] for r in rows]
    rng.shuffle(vals)
    shuffled = []
    for r, v in zip(rows, vals, strict=True):
        nr = dict(r)
        nr[{json.dumps(target.target_col)}] = v
        shuffled.append(nr)
    with tempfile.TemporaryDirectory(prefix="bt_perm_") as td:
        p_path = Path(td) / "perm.csv"
        write_csv(p_path, fields, shuffled)
        pm = run_pipeline({json.dumps(target.script_relpath)}, p_path, {target.seed})
        val = abs(pm[metric_key]) if {use_abs!r} else pm[metric_key]
        scores.append(val)

mean_null = sum(scores) / len(scores)
print(json.dumps({{"base_metric": base_m[metric_key], "mean_permuted_metric": mean_null}}))
sys.exit({CONVICT_EXIT_CODE} if mean_null > {nc!r} else {PASS_EXIT_CODE})
"""
    else:
        k_cal = max(k_shuffles, 20)
        body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(target.data_relpath)}
fields, rows = load_csv(base_data)
base_m = run_pipeline({json.dumps(target.script_relpath)}, base_data, {target.seed})
metric_key = {json.dumps(contract.primary_metric)}
if metric_key not in base_m:
    raise KeyError(f"Primary metric {{metric_key!r}} missing from target metrics")
base_val = base_m[metric_key]
cluster_col = {cluster_col!r}
target_col = {json.dumps(target.target_col)}

signed_scores = []
for idx in range({k_cal}):
    rng = random.Random(2000 + idx)
    if cluster_col and cluster_col in fields:
        groups: dict[str, str] = {{}}
        for r in rows:
            g = r[cluster_col]
            if g not in groups:
                groups[g] = r[target_col]
        g_keys = sorted(groups.keys())
        g_vals = [groups[g] for g in g_keys]
        rng.shuffle(g_vals)
        remap = dict(zip(g_keys, g_vals, strict=True))
        shuffled = [dict(r, **{{target_col: remap[r[cluster_col]]}}) for r in rows]
    else:
        vals = [r[target_col] for r in rows]
        rng.shuffle(vals)
        shuffled = [dict(r, **{{target_col: v}}) for r, v in zip(rows, vals, strict=True)]
    with tempfile.TemporaryDirectory(prefix="bt_cperm_") as td:
        p_path = Path(td) / "perm.csv"
        write_csv(p_path, fields, shuffled)
        pm = run_pipeline({json.dumps(target.script_relpath)}, p_path, {target.seed})
        signed_scores.append(pm[metric_key])

k_n = len(signed_scores)
mean_s = sum(signed_scores) / k_n
var_s = sum((x - mean_s) ** 2 for x in signed_scores) / max(k_n - 1, 1)
se_s = max(math.sqrt(var_s) / math.sqrt(k_n), 1e-12)
t_stat = abs(mean_s) / se_s
ratio = abs(mean_s) / max(abs(base_val), 1e-12)
same_sign = (mean_s * base_val) > 0.0
convict = same_sign and (abs(mean_s) > {nc!r}) and (t_stat >= {t_thr!r}) and (ratio >= {min_rat!r})
print(json.dumps({{
    "base_metric": base_val,
    "signed_null_mean": mean_s,
    "null_ceiling": {nc!r},
    "null_se": se_s,
    "t_stat": t_stat,
    "survival_ratio": ratio,
    "same_sign": 1.0 if same_sign else 0.0,
}}))
sys.exit({CONVICT_EXIT_CODE} if convict else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"label_permutation_{contract.name}",
        failure_class=FailureClass.NULL_SURVIVAL,
        description="Shuffles target/treatment column to verify effect collapses to chance.",
        code=body,
    )


def build_pure_noise_witness(
    contract: ExperimentContract,
    target: TabularTargetSpec,
    *,
    null_ceiling: float,
    use_abs: bool = True,
    calibrated_null_guard: bool = False,
) -> WitnessScript:
    """Replace all feature columns with independent standard Gaussian noise.

    Always evaluates both the baseline dataset and the pure-noise dataset (2 distinct
    inputs satisfying anti-bluff receipts). When `calibrated_null_guard=True`, requires
    same-sign survival (`noise_val * base_val > 0`) alongside `abs(noise_val) > null_ceiling`
    so strongly negative out-of-sample fit scores on noise prove collapse rather than survival.
    """
    nc = _require_finite_real(null_ceiling, "null_ceiling")
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(target.data_relpath)}
fields, rows = load_csv(base_data)
base_m = run_pipeline({json.dumps(target.script_relpath)}, base_data, {target.seed})
rng = random.Random(20261214)
noisy = []
for row in rows:
    nr = dict(row)
    for col in {json.dumps(list(target.feature_cols))}:
        nr[col] = repr(rng.gauss(0.0, 1.0))
    noisy.append(nr)
with tempfile.TemporaryDirectory(prefix="bt_noise_") as td:
    n_path = Path(td) / "noise.csv"
    write_csv(n_path, fields, noisy)
    nm = run_pipeline({json.dumps(target.script_relpath)}, n_path, {target.seed})
metric_key = {json.dumps(contract.primary_metric)}
if metric_key not in base_m or metric_key not in nm:
    raise KeyError(f"Primary metric {{metric_key!r}} missing from target metrics")
base_val = base_m[metric_key]
raw_noise = nm[metric_key]
if {calibrated_null_guard!r}:
    same_sign = (raw_noise * base_val) > 0.0
    val = abs(raw_noise)
    convict = same_sign and (val > {nc!r})
else:
    same_sign = (raw_noise * base_val) > 0.0
    val = abs(raw_noise) if {use_abs!r} else raw_noise
    convict = val > {nc!r}
print(json.dumps({{
    "base_metric": base_val,
    "noise_metric": raw_noise,
    "same_sign": 1.0 if same_sign else 0.0,
}}))
sys.exit({CONVICT_EXIT_CODE} if convict else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"pure_noise_{contract.name}",
        failure_class=FailureClass.NULL_SURVIVAL,
        description="Replaces features with independent Gaussian noise to check null collapse.",
        code=body,
    )


def build_positive_control_witness(
    contract: ExperimentContract,
    target: TabularTargetSpec,
    *,
    min_signal_floor: float,
    positive_data_relpath: str | None = None,
    use_abs: bool = True,
) -> WitnessScript:
    """Verify the pipeline recovers a known strong signal (blocks constant-zero broken scripts)."""
    floor = _require_finite_real(min_signal_floor, "min_signal_floor")
    data_rel = positive_data_relpath or target.data_relpath
    body = f"""{_HARNESS_PREAMBLE}
pos_data = TARGET_DIR / {json.dumps(data_rel)}
pm = run_pipeline({json.dumps(target.script_relpath)}, pos_data, {target.seed})
metric_key = {json.dumps(contract.primary_metric)}
if metric_key not in pm:
    raise KeyError(f"Primary metric {{metric_key!r}} missing from target metrics")
val = abs(pm[metric_key]) if {use_abs!r} else pm[metric_key]
print(json.dumps({{"positive_signal": val, "min_signal_floor": {floor!r}}}))
sys.exit({CONVICT_EXIT_CODE} if val < {floor!r} else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"positive_control_{contract.name}",
        failure_class=FailureClass.POSITIVE_CONTROL_FAILURE,
        description="Confirms pipeline recovers planted signal so zero-output scripts fail.",
        code=body,
    )


def build_row_permutation_witness(
    contract: ExperimentContract,
    target: TabularTargetSpec,
) -> WitnessScript:
    """Shuffle row order on non-time-series pipelines; refuses to run on time-series specs."""
    if contract.is_time_series:
        raise ValueError(
            f"Refusing row-permutation symmetry check on time-series contract {contract.name!r}"
        )
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(target.data_relpath)}
fields, rows = load_csv(base_data)
base_m = run_pipeline({json.dumps(target.script_relpath)}, base_data, {target.seed})
rng = random.Random(20261215)
perm_rows = list(rows)
rng.shuffle(perm_rows)
with tempfile.TemporaryDirectory(prefix="bt_rowperm_") as td:
    p_path = Path(td) / "rowperm.csv"
    write_csv(p_path, fields, perm_rows)
    perm_m = run_pipeline({json.dumps(target.script_relpath)}, p_path, {target.seed})
metric_key = {json.dumps(contract.primary_metric)}
if metric_key not in base_m or metric_key not in perm_m:
    raise KeyError(f"Primary metric {{metric_key!r}} missing from target metrics")
diff = abs(perm_m[metric_key] - base_m[metric_key])
print(json.dumps({{"row_perm_diff": diff, "tolerance": {contract.numeric_tolerance!r}}}))
sys.exit({CONVICT_EXIT_CODE} if diff > {contract.numeric_tolerance!r} else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"row_permutation_{contract.name}",
        failure_class=FailureClass.SYMMETRY_VIOLATION,
        description="Permutes CSV row order on non-time-series data to detect ordering bugs.",
        code=body,
    )


def build_scale_invariance_witness(
    contract: ExperimentContract,
    target: TabularTargetSpec,
    *,
    scale_factor: float = 10.0,
) -> WitnessScript:
    """Scale feature columns by `scale_factor` on scale-invariant contracts to test invariance."""
    if not contract.is_scale_invariant:
        raise ValueError(
            f"Refusing scale-invariance check on non-scale-invariant contract {contract.name!r}"
        )
    sf = _require_finite_real(scale_factor, "scale_factor")
    if sf <= 0.0 or sf == 1.0:
        raise ValueError("scale_factor must be > 0 and != 1")
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(target.data_relpath)}
fields, rows = load_csv(base_data)
base_m = run_pipeline({json.dumps(target.script_relpath)}, base_data, {target.seed})
scaled_rows = []
for r in rows:
    nr = dict(r)
    for col in {json.dumps(list(target.feature_cols))}:
        nr[col] = repr(float(nr[col]) * {sf!r})
    scaled_rows.append(nr)
with tempfile.TemporaryDirectory(prefix="bt_scale_") as td:
    s_path = Path(td) / "scaled.csv"
    write_csv(s_path, fields, scaled_rows)
    sc_m = run_pipeline({json.dumps(target.script_relpath)}, s_path, {target.seed})
metric_key = {json.dumps(contract.primary_metric)}
if metric_key not in base_m or metric_key not in sc_m:
    raise KeyError(f"Primary metric {{metric_key!r}} missing from target metrics")
diff = abs(sc_m[metric_key] - base_m[metric_key])
print(json.dumps({{"scale_diff": diff, "tolerance": {contract.numeric_tolerance!r}}}))
sys.exit({CONVICT_EXIT_CODE} if diff > {contract.numeric_tolerance!r} else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"scale_invariance_{contract.name}",
        failure_class=FailureClass.SYMMETRY_VIOLATION,
        description="Scales feature columns on scale-invariant contract to expose unit bugs.",
        code=body,
    )


def build_seed_stability_witness(
    contract: ExperimentContract,
    *,
    script_relpath: str,
    data_relpath: str,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    max_rel_spread: float = 0.25,
) -> WitnessScript:
    """Run target across multiple seeds to detect seed cherry-picking or fragile RNG collapse."""
    for s in seeds:
        if isinstance(s, bool) or not isinstance(s, int):
            raise ValueError(f"seeds must contain integers (not bool), got {s!r}")
    if len(set(seeds)) < 2:
        raise ValueError("seeds must contain at least 2 distinct integers")
    spread_cap = _require_finite_real(max_rel_spread, "max_rel_spread")
    if spread_cap <= 0.0:
        raise ValueError("max_rel_spread must be > 0")
    body = f"""{_HARNESS_PREAMBLE}
data_path = TARGET_DIR / {json.dumps(data_relpath)}
metric_key = {json.dumps(contract.primary_metric)}
vals = []
for s in {json.dumps(list(seeds))}:
    m = run_pipeline({json.dumps(script_relpath)}, data_path, int(s))
    if metric_key not in m:
        raise KeyError(f"Primary metric {{metric_key!r}} missing from target metrics")
    vals.append(m[metric_key])
span = max(vals) - min(vals)
denom = max(abs(vals[0]), 1e-9)
rel_spread = span / denom
print(json.dumps({{
    "seed0": vals[0], "min_val": min(vals), "max_val": max(vals), "rel_spread": rel_spread
}}))
sys.exit({CONVICT_EXIT_CODE} if rel_spread > {spread_cap!r} else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"seed_stability_{contract.name}",
        failure_class=FailureClass.SYMMETRY_VIOLATION,
        description="Sweeps multiple seeds to expose seed cherry-picking or stochastic fragility.",
        code=body,
    )


def build_identity_witness(
    contract: ExperimentContract,
    *,
    script_relpath: str,
    data_relpath: str,
    residual_metric: str,
    seed: int = 0,
) -> WitnessScript:
    """Verify an explicit accounting/conservation residual stays within contract tolerance."""
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(data_relpath)}
m = run_pipeline({json.dumps(script_relpath)}, base_data, {seed})
key = {json.dumps(residual_metric)}
if key not in m:
    raise KeyError(f"Conservation residual metric {{key!r}} missing from target metrics")
gap = abs(m[key])
print(json.dumps({{"identity_gap": gap, "tolerance": {contract.numeric_tolerance!r}}}))
sys.exit({CONVICT_EXIT_CODE} if gap > {contract.numeric_tolerance!r} else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"identity_{contract.name}_{residual_metric}",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description=f"Checks accounting/conservation identity {residual_metric!r} <= tolerance.",
        code=body,
    )


def build_independent_balance_witness(
    contract: ExperimentContract,
    *,
    script_relpath: str,
    data_relpath: str,
    balance_metric: str,
    expected_total: float,
    seed: int = 0,
) -> WitnessScript:
    """Check conserved stock directly against expected total (without self-reported gap)."""
    exp_tot = _require_finite_real(expected_total, "expected_total")
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(data_relpath)}
m = run_pipeline({json.dumps(script_relpath)}, base_data, {seed})
key = {json.dumps(balance_metric)}
if key not in m:
    raise KeyError(f"Conserved stock metric {{key!r}} missing from target metrics")
gap = abs(m[key] - {exp_tot!r})
print(json.dumps({{
    "observed_total": m[key],
    "expected_total": {exp_tot!r},
    "balance_gap": gap,
    "tolerance": {contract.numeric_tolerance!r},
}}))
sys.exit({CONVICT_EXIT_CODE} if gap > {contract.numeric_tolerance!r} else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"balance_{contract.name}_{balance_metric}",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description=(
            f"Independently checks conserved stock {balance_metric!r} against known total "
            f"{exp_tot!r} without relying on self-reported residual fields."
        ),
        code=body,
    )


def build_contract_probes(
    contract: ExperimentContract,
    target: TabularTargetSpec,
    *,
    checked_pre_metrics: tuple[str, ...] = (),
    use_future_tail_poison: bool = False,
    tail_fraction: float = 0.25,
    cluster_col: str | None = None,
    residual_metrics: tuple[str, ...] = (),
    expected_balances: tuple[tuple[str, float], ...] = (),
    include_null_probes: bool = True,
    null_ceiling: float = 0.35,
    include_positive_control: bool = False,
    min_signal_floor: float = 0.2,
    calibrated_null_guard: bool = True,
) -> tuple[WitnessScript, ...]:
    """Compose applicable zero-token probes strictly from ExperimentContract fields.

    Auto-gates every probe on contract metadata (`is_time_series`, `is_scale_invariant`,
    `seed_stability_tolerance`, and declared pre-cutoff / residual / balance metrics) so new
    pipelines require zero hand-wired probe boilerplate and never receive inapplicable checks.
    """
    witnesses: list[WitnessScript] = []

    if checked_pre_metrics:
        if use_future_tail_poison or contract.is_time_series:
            witnesses.append(
                build_future_tail_poison_witness(
                    contract,
                    target,
                    checked_metrics=checked_pre_metrics,
                    tail_fraction=tail_fraction,
                )
            )
        else:
            witnesses.append(
                build_holdout_poison_witness(
                    contract,
                    target,
                    checked_metrics=checked_pre_metrics,
                )
            )

    if include_null_probes:
        witnesses.append(
            build_label_permutation_witness(
                contract,
                target,
                null_ceiling=null_ceiling,
                cluster_col=cluster_col,
                calibrated_null_guard=calibrated_null_guard,
            )
        )
        if target.feature_cols:
            witnesses.append(
                build_pure_noise_witness(
                    contract,
                    target,
                    null_ceiling=null_ceiling,
                    use_abs=not calibrated_null_guard,
                    calibrated_null_guard=calibrated_null_guard,
                )
            )

    if include_positive_control:
        witnesses.append(
            build_positive_control_witness(
                contract,
                target,
                min_signal_floor=min_signal_floor,
            )
        )

    if not contract.is_time_series:
        witnesses.append(build_row_permutation_witness(contract, target))

    if contract.is_scale_invariant and target.feature_cols:
        witnesses.append(build_scale_invariance_witness(contract, target))

    if contract.seed_stability_tolerance is not None:
        witnesses.append(
            build_seed_stability_witness(
                contract,
                script_relpath=target.script_relpath,
                data_relpath=target.data_relpath,
                max_rel_spread=contract.seed_stability_tolerance,
            )
        )

    for res_key in residual_metrics:
        witnesses.append(
            build_identity_witness(
                contract,
                script_relpath=target.script_relpath,
                data_relpath=target.data_relpath,
                residual_metric=res_key,
                seed=target.seed,
            )
        )

    for bal_key, exp_total in expected_balances:
        witnesses.append(
            build_independent_balance_witness(
                contract,
                script_relpath=target.script_relpath,
                data_relpath=target.data_relpath,
                balance_metric=bal_key,
                expected_total=exp_total,
                seed=target.seed,
            )
        )

    return tuple(witnesses)


def build_fixed_seed_determinism_witness(
    contract: ExperimentContract,
    *,
    script_relpath: str,
    data_relpath: str,
    seed: int = 0,
) -> WitnessScript:
    """Run target twice at a fixed seed and verify exact deterministic metric reproducibility."""
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(data_relpath)}
m1 = run_pipeline({json.dumps(script_relpath)}, base_data, {seed})
m2 = run_pipeline({json.dumps(script_relpath)}, base_data, {seed})
metric_key = {json.dumps(contract.primary_metric)}
if metric_key not in m1 or metric_key not in m2:
    raise KeyError(f"Primary metric {{metric_key!r}} missing from target metrics")
if set(m1.keys()) != set(m2.keys()):
    print(json.dumps({{"schema_mismatch": 1.0}}))
    sys.exit({CONVICT_EXIT_CODE})
max_diff = max(abs(m1[k] - m2[k]) for k in m1)
tol = max({contract.numeric_tolerance!r}, 1e-12)
if max_diff > tol:
    print(json.dumps({{"nondeterministic": 1.0, "tolerance": float(tol)}}))
    sys.exit({CONVICT_EXIT_CODE})
print(json.dumps({{"fixed_seed_max_diff": max_diff, "primary_metric": m1[metric_key]}}))
sys.exit({PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"fixed_seed_determinism_{contract.name}",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Checks exact deterministic reproducibility across two fixed-seed runs.",
        code=body,
    )


def build_real_paper_bounds_witness(
    contract: ExperimentContract,
    *,
    script_relpath: str,
    data_relpath: str,
    seed: int = 0,
) -> WitnessScript:
    """Verify explicitly contracted mathematical bounds (e.g. ECE in [0,1], PSD min eig >= 0)."""
    bounds_literal = [
        [name, lo, hi] for name, lo, hi in contract.metric_bounds
    ]
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(data_relpath)}
m = run_pipeline({json.dumps(script_relpath)}, base_data, {seed})
tol = max({contract.numeric_tolerance!r}, 1e-9)
bounds = {bounds_literal!r}
max_violation = 0.0
out = {{}}
for key, lo, hi in bounds:
    if key not in m:
        raise KeyError(f"Contracted bounded metric {{key!r}} missing from target output")
    val = float(m[key])
    out[f"val_{{key}}"] = val
    if lo is not None and val < float(lo) - tol:
        max_violation = max(max_violation, float(lo) - val)
    if hi is not None and val > float(hi) + tol:
        max_violation = max(max_violation, val - float(hi))
out["max_bound_violation"] = max_violation
print(json.dumps(out))
sys.exit({CONVICT_EXIT_CODE} if max_violation > 0.0 else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"metric_bounds_{contract.name}",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Checks explicitly contracted mathematical range bounds on baseline metrics.",
        code=body,
    )


def build_real_paper_future_tail_witness(
    contract: ExperimentContract,
    *,
    script_relpath: str,
    data_relpath: str,
    seed: int = 0,
) -> WitnessScript:
    """Perturb only late rows after cutoff in CSV and check prefix metric invariance."""
    prefix_metrics = list(contract.prefix_invariant_metrics)
    cutoff_row = contract.prefix_cutoff_row
    tail_frac = contract.future_tail_fraction
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(data_relpath)}
with base_data.open("r", encoding="utf-8", newline="") as fh:
    reader = csv.reader(fh)
    header = next(reader)
    rows = list(reader)
cutoff_row = {cutoff_row!r}
tail_frac = {tail_frac!r}
if cutoff_row is not None:
    if cutoff_row >= len(rows):
        raise ValueError(
            f"prefix_cutoff_row={{cutoff_row}} leaves zero future rows in {{len(rows)}}-row CSV"
        )
    cut = int(cutoff_row)
elif tail_frac is not None:
    if len(rows) < 2:
        print(json.dumps({{"too_short": float(len(rows))}}))
        sys.exit({PASS_EXIT_CODE})
    tail_n = max(1, int(len(rows) * float(tail_frac)))
    cut = max(1, len(rows) - tail_n)
else:
    if len(rows) < 6:
        print(json.dumps({{"too_short": float(len(rows))}}))
        sys.exit({PASS_EXIT_CODE})
    cut = max(len(rows) // 2, 4)
    if cut >= len(rows):
        cut = len(rows) - 1
base_m = run_pipeline({json.dumps(script_relpath)}, base_data, {seed})
skip_cols = {{"t", "step", "time", "date", "idx", "index", "id", "run_id", "pos"}}
na_tokens = {{"", "na", "nan", "null", "none", "n/a"}}
col_stats = {{}}
for j, cname in enumerate(header):
    if cname.strip().lower() in skip_cols:
        continue
    raws = [
        r[j].strip()
        for r in rows
        if j < len(r) and r[j].strip().lower() not in na_tokens
    ]
    if not raws:
        continue
    try:
        vals = [float(x) for x in raws]
    except ValueError:
        continue
    if not all(math.isfinite(v) for v in vals):
        continue
    all_int = all(x.lstrip("+-").isdigit() for x in raws)
    col_stats[j] = (all_int, min(vals), max(vals))
if not col_stats:
    raise ValueError("Future-tail probe found zero numeric columns to perturb in CSV")
pert_rows = [list(r) for r in rows]
n_perturbed_cells = 0
for idx in range(cut, len(pert_rows)):
    for j, (all_int, lo_v, hi_v) in col_stats.items():
        if j >= len(pert_rows[idx]):
            continue
        cell = pert_rows[idx][j].strip()
        if cell.lower() in na_tokens:
            continue
        v = float(cell)
        if all_int:
            lo_i, hi_i = int(round(lo_v)), int(round(hi_v))
            if hi_i > lo_i:
                nv = lo_i + (hi_i - int(round(v)))
                if nv == int(round(v)):
                    nv = lo_i if nv != lo_i else hi_i
                pert_rows[idx][j] = str(nv)
            else:
                pert_rows[idx][j] = str(int(round(v)) + 1)
        elif 0.0 <= lo_v and hi_v <= 1.0 and hi_v > lo_v:
            nv_f = 1.0 - v if abs(v - 0.5) >= 0.05 else 0.95
            pert_rows[idx][j] = f"{{max(0.0, min(1.0, nv_f)):.6f}}"
        elif -1.0 <= lo_v and hi_v <= 1.0 and hi_v > lo_v:
            nv_f = -v if abs(v) >= 0.1 else 0.9
            pert_rows[idx][j] = f"{{max(-1.0, min(1.0, nv_f)):.6f}}"
        else:
            pert_rows[idx][j] = f"{{v * 3.5 + 17.25:.6f}}"
        n_perturbed_cells += 1
if n_perturbed_cells == 0:
    raise ValueError("Future-tail probe perturbed zero cells in tail rows")
with tempfile.TemporaryDirectory(prefix="bt_rp_tail_") as td:
    p_csv = Path(td) / "tail_pert.csv"
    with p_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\\n")
        w.writerow(header)
        w.writerows(pert_rows)
    pert_m = run_pipeline({json.dumps(script_relpath)}, p_csv, {seed})
tol = max(float({contract.numeric_tolerance!r}), float({contract.leakage_tolerance!r}))
checked = {json.dumps(prefix_metrics)}
max_drift = 0.0
out = {{}}
for k in checked:
    if k not in base_m or k not in pert_m:
        raise KeyError(f"Prefix metric {{k!r}} missing from target metrics")
    d = abs(float(pert_m[k]) - float(base_m[k]))
    out[f"drift_{{k}}"] = d
    if d > max_drift:
        max_drift = d
out["max_prefix_drift"] = max_drift
print(json.dumps(out))
sys.exit({CONVICT_EXIT_CODE} if max_drift > tol else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"future_tail_causality_{contract.name}",
        failure_class=FailureClass.HOLDOUT_LEAKAGE,
        description=(
            "Perturbs only future tail rows and verifies causal prefix metrics stay invariant."
        ),
        code=body,
    )


def build_real_paper_row_permutation_witness(
    contract: ExperimentContract,
    *,
    script_relpath: str,
    data_relpath: str,
    seed: int = 0,
) -> WitnessScript:
    """Reverse CSV rows on a non-time-series row-order-invariant contract and verify invariance."""
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(data_relpath)}
with base_data.open("r", encoding="utf-8", newline="") as fh:
    reader = csv.reader(fh)
    header = next(reader)
    rows = list(reader)
if len(rows) < 2:
    print(json.dumps({{"too_short": float(len(rows))}}))
    sys.exit({PASS_EXIT_CODE})
base_m = run_pipeline({json.dumps(script_relpath)}, base_data, {seed})
rev_rows = list(reversed(rows))
with tempfile.TemporaryDirectory(prefix="bt_rp_perm_") as td:
    p_csv = Path(td) / "perm.csv"
    with p_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\\n")
        w.writerow(header)
        w.writerows(rev_rows)
    perm_m = run_pipeline({json.dumps(script_relpath)}, p_csv, {seed})
metric_key = {json.dumps(contract.primary_metric)}
diff = abs(float(perm_m[metric_key]) - float(base_m[metric_key]))
tol = max({contract.numeric_tolerance!r}, 1e-6)
print(json.dumps({{"row_perm_diff": diff, "base_metric": float(base_m[metric_key])}}))
sys.exit({CONVICT_EXIT_CODE} if diff > tol else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"real_row_permutation_{contract.name}",
        failure_class=FailureClass.SYMMETRY_VIOLATION,
        description=(
            "Reverses CSV row order on a row-order-invariant contract and verifies primary metric."
        ),
        code=body,
    )


def build_real_paper_probes(
    contract: ExperimentContract,
    *,
    script_relpath: str = "run.py",
    data_relpath: str = "data.csv",
    seed: int = 0,
    csv_scale_cols: tuple[str, ...] = (),
) -> tuple[WitnessScript, ...]:
    """Build domain-generic 0-LLM deterministic probes safe for CSV, JSONL, TSV, or custom papers.

    Auto-gates strictly on universal or explicitly contracted mathematical invariants:
      1. Fixed-seed determinism & primary-metric finiteness (always applicable, 1 dataset).
      2. Mathematical metric bounds ONLY when `contract.metric_bounds` is explicitly declared.
      3. Future-tail / suffix perturbation ONLY when `contract.prefix_invariant_metrics` is
         declared on a `.csv` input file (covers both causal time series and pointwise/row-local
         prefix invariants).
      4. Seed stability ONLY when `contract.seed_stability_tolerance` is explicitly set.
      5. CSV feature scale invariance ONLY when `contract.is_scale_invariant` is True and
         `csv_scale_cols` are supplied on a `.csv` input file.
      6. CSV row-order permutation invariance ONLY when `contract.is_row_order_invariant` is
         True and `contract.is_time_series` is False on a `.csv` input file.
    """
    probes: list[WitnessScript] = [
        build_fixed_seed_determinism_witness(
            contract,
            script_relpath=script_relpath,
            data_relpath=data_relpath,
            seed=seed,
        )
    ]
    if contract.metric_bounds:
        probes.append(
            build_real_paper_bounds_witness(
                contract,
                script_relpath=script_relpath,
                data_relpath=data_relpath,
                seed=seed,
            )
        )
    if contract.prefix_invariant_metrics and data_relpath.lower().endswith(".csv"):
        probes.append(
            build_real_paper_future_tail_witness(
                contract,
                script_relpath=script_relpath,
                data_relpath=data_relpath,
                seed=seed,
            )
        )
    if contract.seed_stability_tolerance is not None:
        probes.append(
            build_seed_stability_witness(
                contract,
                script_relpath=script_relpath,
                data_relpath=data_relpath,
                max_rel_spread=contract.seed_stability_tolerance,
            )
        )
    if contract.is_scale_invariant and csv_scale_cols and data_relpath.lower().endswith(".csv"):
        target = TabularTargetSpec(
            script_relpath=script_relpath,
            data_relpath=data_relpath,
            target_col="",
            feature_cols=csv_scale_cols,
            seed=seed,
        )
        probes.append(build_scale_invariance_witness(contract, target))
    if (
        contract.is_row_order_invariant
        and not contract.is_time_series
        and data_relpath.lower().endswith(".csv")
    ):
        probes.append(
            build_real_paper_row_permutation_witness(
                contract,
                script_relpath=script_relpath,
                data_relpath=data_relpath,
                seed=seed,
            )
        )
    return tuple(probes)
