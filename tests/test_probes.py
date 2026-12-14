"""Tests for deterministic causal-collapse, positive-control, and identity probes."""

from __future__ import annotations

from pathlib import Path

import pytest

from blindtrial.probes import (
    TabularTargetSpec,
    build_holdout_poison_witness,
    build_identity_witness,
    build_label_permutation_witness,
    build_positive_control_witness,
    build_pure_noise_witness,
    build_row_permutation_witness,
)
from blindtrial.sandbox import IsolationMode, verify_witness
from blindtrial.spec import DomainKind, ExperimentContract, VerdictStatus


def _write_synthetic_csv(path: Path) -> None:
    lines = ["split,x,y"]
    for i in range(60):
        split = "train" if i < 40 else "test"
        x = float(i - 30) / 10.0
        y = 2.5 * x + (0.05 if i % 2 == 0 else -0.05)
        lines.append(f"{split},{x:.6f},{y:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_CLEAN_SLOPE_SCRIPT = """\
import argparse, csv, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

with Path(args.data).open("r", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))

tr = [(float(r["x"]), float(r["y"])) for r in rows if r["split"] == "train"]
te = [(float(r["x"]), float(r["y"])) for r in rows if r["split"] == "test"]
mx = sum(x for x, _ in tr) / len(tr)
my = sum(y for _, y in tr) / len(tr)
var_x = sum((x - mx) ** 2 for x, _ in tr)
slope = sum((x - mx) * (y - my) for x, y in tr) / max(var_x, 1e-12)
intercept = my - slope * mx

preds = [intercept + slope * x for x, _ in te]
ty = [y for _, y in te]
mty = sum(ty) / len(ty)
ss_res = sum((y - yh) ** 2 for y, yh in zip(ty, preds))
ss_tot = sum((y - mty) ** 2 for y in ty)
r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
Path(args.out).write_text(json.dumps({"slope": slope, "r2": r2, "ledger_gap": 0.0}))
"""

_LEAKY_SLOPE_SCRIPT = _CLEAN_SLOPE_SCRIPT.replace(
    'mx = sum(x for x, _ in tr) / len(tr)',
    'all_x = [float(r["x"]) for r in rows]\nmx = sum(all_x) / len(all_x)',
)

_CONSTANT_ZERO_SCRIPT = """\
import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
Path(args.out).write_text(json.dumps({"slope": 0.0, "r2": 0.0, "ledger_gap": 0.25}))
"""


def test_clean_pipeline_passes_all_probes(tmp_path: Path) -> None:
    repo = tmp_path / "clean_repo"
    repo.mkdir()
    _write_synthetic_csv(repo / "data.csv")
    (repo / "run.py").write_text(_CLEAN_SLOPE_SCRIPT, encoding="utf-8")

    contract = ExperimentContract(
        name="clean_linear",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary="Train-only linear regression.",
        primary_metric="r2",
        is_time_series=False,
        leakage_tolerance=0.0,
        numeric_tolerance=1e-10,
    )
    target = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("x",))

    witnesses = [
        build_holdout_poison_witness(contract, target, checked_metrics=("slope",)),
        build_label_permutation_witness(contract, target, null_ceiling=0.35, use_abs=False),
        build_pure_noise_witness(contract, target, null_ceiling=0.35, use_abs=False),
        build_positive_control_witness(contract, target, min_signal_floor=0.90, use_abs=False),
        build_row_permutation_witness(contract, target),
        build_identity_witness(
            contract, script_relpath="run.py", data_relpath="data.csv", residual_metric="ledger_gap"
        ),
    ]
    for w in witnesses:
        v = verify_witness(
            repo,
            w,
            preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
            strict_isolation=False,
        )
        assert v.status == VerdictStatus.PASS, f"{w.name} failed unexpectedly: {v}"


def test_holdout_poison_convicts_presplit_centering_leak(tmp_path: Path) -> None:
    repo = tmp_path / "leaky_repo"
    repo.mkdir()
    _write_synthetic_csv(repo / "data.csv")
    (repo / "run.py").write_text(_LEAKY_SLOPE_SCRIPT, encoding="utf-8")

    contract = ExperimentContract(
        name="leaky_linear",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary="Claims train-only centering.",
        primary_metric="r2",
        leakage_tolerance=0.0,
    )
    target = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("x",))
    w = build_holdout_poison_witness(contract, target, checked_metrics=("slope",))
    v = verify_witness(
        repo, w, preferred_backend=IsolationMode.SUBPROCESS_CLEAN, strict_isolation=False
    )
    assert v.status == VerdictStatus.CONVICT
    assert v.metrics["max_leak_diff"] > 0.0


def test_positive_control_and_identity_catch_broken_zero_script(tmp_path: Path) -> None:
    repo = tmp_path / "zero_repo"
    repo.mkdir()
    _write_synthetic_csv(repo / "data.csv")
    (repo / "run.py").write_text(_CONSTANT_ZERO_SCRIPT, encoding="utf-8")

    contract = ExperimentContract(
        name="zero_stub",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary="Must recover strong signal and conserve ledger.",
        primary_metric="r2",
        numeric_tolerance=1e-9,
    )
    target = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("x",))

    # Label permutation alone passes a constant-zero script (why positive control is mandatory!)
    perm_v = verify_witness(
        repo,
        build_label_permutation_witness(contract, target, null_ceiling=0.35, use_abs=False),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert perm_v.status == VerdictStatus.PASS

    pos_v = verify_witness(
        repo,
        build_positive_control_witness(contract, target, min_signal_floor=0.80, use_abs=False),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert pos_v.status == VerdictStatus.CONVICT

    id_v = verify_witness(
        repo,
        build_identity_witness(
            contract, script_relpath="run.py", data_relpath="data.csv", residual_metric="ledger_gap"
        ),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert id_v.status == VerdictStatus.CONVICT
    assert id_v.metrics["identity_gap"] == pytest.approx(0.25)


def test_row_permutation_refuses_time_series_contract() -> None:
    contract = ExperimentContract(
        name="ts_econ",
        domain=DomainKind.ECONOMETRICS,
        methods_summary="Time-series local projection.",
        primary_metric="beta",
        is_time_series=True,
    )
    target = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("x",))
    with pytest.raises(ValueError, match="time-series"):
        build_row_permutation_witness(contract, target)
