"""Deterministic causal-collapse, positive-control, and identity witness builders.

Every builder returns a standalone `WitnessScript` that runs the real target pipeline
script through `blindtrial.sandbox.verify_witness` (never a reimplementation).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from blindtrial.sandbox import CONVICT_EXIT_CODE, PASS_EXIT_CODE
from blindtrial.spec import ExperimentContract, FailureClass, WitnessScript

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
    if not math.isfinite(poison_offset) or poison_offset == 0.0:
        raise ValueError("poison_offset must be finite and non-zero")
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
            new_row[col] = repr(float(new_row[col]) + {poison_offset!r})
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


def build_label_permutation_witness(
    contract: ExperimentContract,
    target: TabularTargetSpec,
    *,
    null_ceiling: float,
    n_shuffles: int = 3,
    use_abs: bool = True,
) -> WitnessScript:
    """Shuffle target/treatment values deterministically; convict if reported effect survives."""
    if not math.isfinite(null_ceiling):
        raise ValueError("null_ceiling must be finite")
    if n_shuffles < 1:
        raise ValueError("n_shuffles must be >= 1")
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(target.data_relpath)}
fields, rows = load_csv(base_data)
base_m = run_pipeline({json.dumps(target.script_relpath)}, base_data, {target.seed})
metric_key = {json.dumps(contract.primary_metric)}
if metric_key not in base_m:
    raise KeyError(f"Primary metric {{metric_key!r}} missing from target metrics")

scores = []
for idx in range({n_shuffles}):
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
sys.exit({CONVICT_EXIT_CODE} if mean_null > {null_ceiling!r} else {PASS_EXIT_CODE})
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
) -> WitnessScript:
    """Replace all feature columns with independent standard Gaussian noise."""
    if not math.isfinite(null_ceiling):
        raise ValueError("null_ceiling must be finite")
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(target.data_relpath)}
fields, rows = load_csv(base_data)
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
val = abs(nm[metric_key]) if {use_abs!r} else nm[metric_key]
print(json.dumps({{"noise_metric": val}}))
sys.exit({CONVICT_EXIT_CODE} if val > {null_ceiling!r} else {PASS_EXIT_CODE})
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
    if not math.isfinite(min_signal_floor):
        raise ValueError("min_signal_floor must be finite")
    data_rel = positive_data_relpath or target.data_relpath
    body = f"""{_HARNESS_PREAMBLE}
pos_data = TARGET_DIR / {json.dumps(data_rel)}
pm = run_pipeline({json.dumps(target.script_relpath)}, pos_data, {target.seed})
metric_key = {json.dumps(contract.primary_metric)}
val = abs(pm[metric_key]) if {use_abs!r} else pm[metric_key]
print(json.dumps({{"positive_signal": val, "min_signal_floor": {min_signal_floor!r}}}))
sys.exit({CONVICT_EXIT_CODE} if val < {min_signal_floor!r} else {PASS_EXIT_CODE})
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
            "Row-order permutation is invalid on time-series contracts (is_time_series=True)"
        )
    body = f"""{_HARNESS_PREAMBLE}
base_data = TARGET_DIR / {json.dumps(target.data_relpath)}
fields, rows = load_csv(base_data)
base_m = run_pipeline({json.dumps(target.script_relpath)}, base_data, {target.seed})
rng = random.Random(777)
shuffled = list(rows)
rng.shuffle(shuffled)
with tempfile.TemporaryDirectory(prefix="bt_rowperm_") as td:
    r_path = Path(td) / "rows_perm.csv"
    write_csv(r_path, fields, shuffled)
    rm = run_pipeline({json.dumps(target.script_relpath)}, r_path, {target.seed})
metric_key = {json.dumps(contract.primary_metric)}
diff = abs(rm[metric_key] - base_m[metric_key])
print(json.dumps({{"row_perm_diff": diff}}))
sys.exit({CONVICT_EXIT_CODE} if diff > {contract.numeric_tolerance!r} else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"row_permutation_{contract.name}",
        failure_class=FailureClass.SYMMETRY_VIOLATION,
        description="Checks row-order invariance on non-time-series tabular pipelines.",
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
    """Convict if a declared conservation or accounting residual exceeds contract tolerance."""
    body = f"""{_HARNESS_PREAMBLE}
data_path = TARGET_DIR / {json.dumps(data_relpath)}
m = run_pipeline({json.dumps(script_relpath)}, data_path, {seed})
key = {json.dumps(residual_metric)}
if key not in m:
    raise KeyError(f"Residual metric {{key!r}} missing from target metrics")
gap = abs(m[key])
print(json.dumps({{"identity_gap": gap, "tolerance": {contract.numeric_tolerance!r}}}))
sys.exit({CONVICT_EXIT_CODE} if gap > {contract.numeric_tolerance!r} else {PASS_EXIT_CODE})
"""
    return WitnessScript(
        name=f"identity_{contract.name}_{residual_metric}",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description=f"Checks exact accounting or conservation residual {residual_metric!r}.",
        code=body,
    )
