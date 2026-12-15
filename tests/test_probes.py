"""Tests for deterministic causal-collapse, positive-control, and identity probes."""

from __future__ import annotations

from pathlib import Path

import pytest

from blindtrial.benchmark.starter import materialize_starter_benchmark
from blindtrial.probes import (
    TabularTargetSpec,
    build_future_tail_poison_witness,
    build_holdout_poison_witness,
    build_identity_witness,
    build_independent_balance_witness,
    build_label_permutation_witness,
    build_positive_control_witness,
    build_pure_noise_witness,
    build_row_permutation_witness,
    build_scale_invariance_witness,
    build_seed_stability_witness,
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


def test_calibrated_clustered_null_guard_zero_fp_on_clean_did_and_catches_buggy(
    tmp_path: Path,
) -> None:
    pairs = materialize_starter_benchmark(tmp_path / "b6", calibrated_null_guard=True)
    ec_pair = pairs[1]
    perm_w = ec_pair.witnesses[0]

    v_clean = verify_witness(
        ec_pair.clean_repo,
        perm_w,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert v_clean.status == VerdictStatus.PASS
    assert v_clean.metrics["t_stat"] < 4.0

    v_bug = verify_witness(
        ec_pair.buggy_repo,
        perm_w,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert v_bug.status == VerdictStatus.CONVICT
    assert v_bug.metrics["t_stat"] >= 4.0
    assert v_bug.metrics["survival_ratio"] >= 0.25


def test_new_probes_convict_scale_seed_future_tail_and_independent_balance_faults(
    tmp_path: Path,
) -> None:
    # 1. Scale invariance probe convicts scale-sensitive script and rejects non-scale contract
    c_no_scale = ExperimentContract("ns", DomainKind.MACHINE_LEARNING, "m", "y_hat")
    spec_s = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("x",))
    with pytest.raises(ValueError, match="scale-invariant"):
        build_scale_invariance_witness(c_no_scale, spec_s)

    scale_repo = tmp_path / "scale_bug"
    scale_repo.mkdir()
    (scale_repo / "data.csv").write_text("x,y\n1.0,2.0\n2.0,4.0\n", encoding="utf-8")
    (scale_repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a=p.parse_args()\n"
        "rows=list(csv.DictReader(Path(a.data).open()))\n"
        "val=sum(float(r['x']) for r in rows)\n"
        "Path(a.out).write_text(json.dumps({'y_hat': val, 'stock': 95.0}))\n",
        encoding="utf-8",
    )
    c_scale = ExperimentContract(
        "sc", DomainKind.MACHINE_LEARNING, "m", "y_hat", is_scale_invariant=True
    )
    v_sc = verify_witness(
        scale_repo,
        build_scale_invariance_witness(c_scale, spec_s, scale_factor=10.0),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert v_sc.status == VerdictStatus.CONVICT

    # 2. Independent balance probe convicts stock != expected_total without any self-reported gap
    v_bal = verify_witness(
        scale_repo,
        build_independent_balance_witness(
            c_scale,
            script_relpath="run.py",
            data_relpath="data.csv",
            balance_metric="stock",
            expected_total=100.0,
        ),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert v_bal.status == VerdictStatus.CONVICT
    assert v_bal.metrics["balance_gap"] == pytest.approx(5.0)

    # 3. Seed stability probe convicts seed==0 cherry-picking
    seed_repo = tmp_path / "seed_bug"
    seed_repo.mkdir()
    (seed_repo / "data.csv").write_text("t,x\n0,1.0\n1,2.0\n2,3.0\n3,4.0\n", encoding="utf-8")
    (seed_repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', type=int, default=0); a=p.parse_args()\n"
        "rows=list(csv.DictReader(Path(a.data).open()))\n"
        "early = float(rows[0]['x']) + 0.1 * float(rows[-1]['x'])\n"
        "score = 10.0 if a.seed == 0 else 1.0\n"
        "Path(a.out).write_text(json.dumps({'score': score, 'early': early}))\n",
        encoding="utf-8",
    )
    c_ts = ExperimentContract("ts", DomainKind.AGENT_BASED_MODEL, "m", "score", is_time_series=True)
    v_seed = verify_witness(
        seed_repo,
        build_seed_stability_witness(
            c_ts, script_relpath="run.py", data_relpath="data.csv", max_rel_spread=0.25
        ),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert v_seed.status == VerdictStatus.CONVICT

    # 4. Future-tail poison probe catches look-ahead without a split column
    sp_ts = TabularTargetSpec("run.py", "data.csv", target_col="x", feature_cols=("x",))
    v_tail = verify_witness(
        seed_repo,
        build_future_tail_poison_witness(c_ts, sp_ts, checked_metrics=("early",)),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert v_tail.status == VerdictStatus.CONVICT
    assert v_tail.metrics["max_tail_leak_diff"] > 1e4

    # 5. Pure noise and row permutation CONVICT tests (closing Seat 3 test gap)
    shortcut_repo = tmp_path / "shortcut_bug"
    shortcut_repo.mkdir()
    (shortcut_repo / "data.csv").write_text(
        "split,x,y\ntrain,1.0,2.0\ntrain,2.0,4.0\ntest,3.0,6.0\ntest,4.0,8.0\n",
        encoding="utf-8",
    )
    (shortcut_repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a=p.parse_args()\n"
        "rows=list(csv.DictReader(Path(a.data).open()))\n"
        "order_score = float(rows[0]['x']) * 0.5\n"
        "Path(a.out).write_text(json.dumps({'r2': 0.99 + order_score}))\n",
        encoding="utf-8",
    )
    c_ml = ExperimentContract("ml_s", DomainKind.MACHINE_LEARNING, "m", "r2")
    sp_ml = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("x",))
    v_noise = verify_witness(
        shortcut_repo,
        build_pure_noise_witness(c_ml, sp_ml, null_ceiling=0.30, use_abs=False),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert v_noise.status == VerdictStatus.CONVICT
    v_row = verify_witness(
        shortcut_repo,
        build_row_permutation_witness(c_ml, sp_ml),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert v_row.status == VerdictStatus.CONVICT


def test_build_contract_probes_auto_gating_and_zero_fp(tmp_path: Path) -> None:
    from blindtrial.probes import build_contract_probes

    pairs = materialize_starter_benchmark(tmp_path / "b6", calibrated_null_guard=True)
    ml_pair = pairs[0]
    spec = TabularTargetSpec(
        script_relpath=ml_pair.fault_case.script_relpath,
        data_relpath=ml_pair.fault_case.data_relpath,
        target_col="y",
        feature_cols=("x1", "x2"),
    )
    # Non-time-series, scale-invariant starter ML contract auto-emits holdout + row + scale
    ws = build_contract_probes(
        ml_pair.contract,
        spec,
        checked_pre_metrics=("w0",),
        include_null_probes=True,
    )
    names = [w.name for w in ws]
    assert any(n.startswith("holdout_poison_") for n in names)
    assert any(n.startswith("row_permutation_") for n in names)
    assert any(n.startswith("scale_invariance_") for n in names)
    assert not any(n.startswith("seed_stability_") for n in names)

    # Non-scale-invariant contract excludes scale_invariance cleanly
    c_noscale = ExperimentContract("ns", DomainKind.MACHINE_LEARNING, "m", "r2")
    ws_ns = build_contract_probes(c_noscale, spec, include_null_probes=False)
    assert not any(w.name.startswith("scale_invariance_") for w in ws_ns)

    # Time-series + scale-invariant + stochastic contract gates out row_permutation cleanly
    c_ts = ExperimentContract(
        name="ts_scale",
        domain=DomainKind.ECONOMETRICS,
        methods_summary="Scale-invariant time-series model.",
        primary_metric="beta",
        is_time_series=True,
        is_scale_invariant=True,
        seed_stability_tolerance=0.25,
    )
    ws_ts = build_contract_probes(
        c_ts,
        spec,
        checked_pre_metrics=("early_beta",),
        use_future_tail_poison=True,
        residual_metrics=("gap",),
        expected_balances=(("stock", 100.0),),
        include_null_probes=False,
    )
    ts_names = [w.name for w in ws_ts]
    assert any(n.startswith("future_tail_poison_") for n in ts_names)
    assert any(n.startswith("scale_invariance_") for n in ts_names)
    assert any(n.startswith("seed_stability_") for n in ts_names)
    assert any(n.startswith("identity_") for n in ts_names)
    assert any(n.startswith("balance_") for n in ts_names)
    assert not any(n.startswith("row_permutation_") for n in ts_names)


def test_calibrated_null_guard_requires_same_sign_no_fp_on_negative_r2(tmp_path: Path) -> None:
    """Strongly negative shuffled R^2 (when base R^2 > 0) proves null collapse, NEVER survival."""
    repo = tmp_path / "clean_neg_null"
    repo.mkdir()
    rows = ["x,y"] + [f"{i * 0.1:.2f},{2.0 * i * 0.1:.3f}" for i in range(1, 21)]
    (repo / "data.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    # Clean script: positive R^2 (+0.90) on original monotonic data, strongly negative (-0.75)
    # whenever target y is shuffled!
    (repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a=p.parse_args()\n"
        "rows=list(csv.DictReader(Path(a.data).open()))\n"
        "ys=[float(r['y']) for r in rows]\n"
        "r2 = 0.90 if ys == sorted(ys) else -0.75\n"
        "Path(a.out).write_text(json.dumps({'r2': r2}))\n",
        encoding="utf-8",
    )
    c = ExperimentContract("neg_null", DomainKind.MACHINE_LEARNING, "Clean linear fit.", "r2")
    sp = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("x",))
    w = build_label_permutation_witness(c, sp, calibrated_null_guard=True)
    v = verify_witness(
        repo, w, preferred_backend=IsolationMode.SUBPROCESS_CLEAN, strict_isolation=False
    )
    assert v.status == VerdictStatus.PASS
    assert v.metrics["same_sign"] == 0.0
    assert v.metrics["signed_null_mean"] == pytest.approx(-0.75)
    assert v.metrics["t_stat"] >= 4.0


def test_pure_noise_witness_runs_two_datasets_and_uses_same_sign_guard(tmp_path: Path) -> None:
    """Pure-noise probe executes baseline + noise (>=2 distinct inputs) and clears negative R^2."""
    clean_repo = tmp_path / "clean_noise"
    clean_repo.mkdir()
    rows = ["x,y"] + [f"{i * 0.1:.2f},{2.0 * i * 0.1:.3f}" for i in range(1, 21)]
    (clean_repo / "data.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (clean_repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a=p.parse_args()\n"
        "xs=[float(r['x']) for r in csv.DictReader(Path(a.data).open())]\n"
        "r2 = 0.90 if xs == sorted(xs) else -0.65\n"
        "Path(a.out).write_text(json.dumps({'r2': r2}))\n",
        encoding="utf-8",
    )
    leaky_repo = tmp_path / "leaky_noise"
    leaky_repo.mkdir()
    (leaky_repo / "data.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (leaky_repo / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'r2': 0.85}))\n",
        encoding="utf-8",
    )
    c = ExperimentContract("noise_chk", DomainKind.MACHINE_LEARNING, "Clean linear fit.", "r2")
    sp = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("x",))
    w_cal = build_pure_noise_witness(c, sp, null_ceiling=0.30, calibrated_null_guard=True)
    v_clean = verify_witness(
        clean_repo,
        w_cal,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert v_clean.status == VerdictStatus.PASS
    assert v_clean.distinct_input_hashes is not None and v_clean.distinct_input_hashes >= 2
    assert v_clean.metrics["same_sign"] == 0.0

    v_leaky = verify_witness(
        leaky_repo,
        w_cal,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert v_leaky.status == VerdictStatus.CONVICT
    assert v_leaky.distinct_input_hashes is not None and v_leaky.distinct_input_hashes >= 2
    assert v_leaky.metrics["same_sign"] == 1.0

    # Zero-nesting switch-off: calibrated_null_guard=False with use_abs=True still flags abs(-0.65)
    w_off = build_pure_noise_witness(
        c, sp, null_ceiling=0.30, use_abs=True, calibrated_null_guard=False
    )
    v_off = verify_witness(
        clean_repo,
        w_off,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert v_off.status == VerdictStatus.CONVICT
    assert v_off.distinct_input_hashes is not None and v_off.distinct_input_hashes >= 2


def test_build_real_paper_probes_handles_jsonl_determinism_and_optional_scale(
    tmp_path: Path,
) -> None:
    """build_real_paper_probes works cleanly on JSONL and catches non-determinism or scale bugs."""
    from blindtrial.probes import build_real_paper_probes

    # 1. Clean deterministic JSONL repo passes with 0 false alarms
    clean_j = tmp_path / "clean_jsonl"
    clean_j.mkdir()
    (clean_j / "data.jsonl").write_text('{"x": 1}\n{"x": 2}\n', encoding="utf-8")
    (clean_j / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a=p.parse_args()\n"
        "vals=[json.loads(l)['x'] for l in Path(a.data).read_text().splitlines()]\n"
        "Path(a.out).write_text(json.dumps({'mean_x': sum(vals)/len(vals)}))\n",
        encoding="utf-8",
    )
    c_j = ExperimentContract("clean_j", DomainKind.ECONOMETRICS, "JSONL mean.", "mean_x")
    probes_j = build_real_paper_probes(c_j, script_relpath="run.py", data_relpath="data.jsonl")
    assert len(probes_j) == 1
    v_j = verify_witness(
        clean_j,
        probes_j[0],
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert v_j.status == VerdictStatus.PASS

    # 2. Non-deterministic repo is convicted by fixed_seed_determinism probe
    nondet = tmp_path / "nondet_repo"
    nondet.mkdir()
    (nondet / "data.csv").write_text("x\n1.0\n", encoding="utf-8")
    (nondet / "run.py").write_text(
        "import argparse, json, time\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'score': float(time.time_ns() % 100000)}))\n",
        encoding="utf-8",
    )
    c_nd = ExperimentContract("nd", DomainKind.MACHINE_LEARNING, "Deterministic fit.", "score")
    probes_nd = build_real_paper_probes(c_nd, script_relpath="run.py", data_relpath="data.csv")
    v_nd = verify_witness(
        nondet,
        probes_nd[0],
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert v_nd.status in {VerdictStatus.CONVICT, VerdictStatus.INCONCLUSIVE}

    # 3. Scale-invariant CSV contract auto-includes scale invariance probe
    c_sc = ExperimentContract(
        "sc_rp", DomainKind.MACHINE_LEARNING, "Scale invariant.", "y_hat", is_scale_invariant=True
    )
    probes_sc = build_real_paper_probes(
        c_sc, script_relpath="run.py", data_relpath="data.csv", csv_scale_cols=("x",)
    )
    assert len(probes_sc) == 2
    assert any(w.name.startswith("scale_invariance_") for w in probes_sc)


def test_live_bwrap_pure_noise_negative_r2_clean_pass_and_leaky_convict(tmp_path: Path) -> None:
    """Live host bwrap proof that v0.7+ dual-dataset pure_noise clears negative R^2 cleanly."""
    from blindtrial.probes import build_contract_probes
    from blindtrial.sandbox import probe_backend

    if not probe_backend(IsolationMode.BWRAP):
        pytest.skip("bwrap user namespaces unavailable inside nested sandbox")

    rows = ["split,x,y"] + [
        f"{'train' if i <= 12 else 'test'},{i * 0.1:.2f},{2.0 * i * 0.1:.3f}" for i in range(1, 21)
    ]
    clean_repo = tmp_path / "bwrap_clean_neg_r2"
    clean_repo.mkdir()
    (clean_repo / "data.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (clean_repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a=p.parse_args()\n"
        "rs=list(csv.DictReader(Path(a.data).open()))\n"
        "xs=[float(r['x']) for r in rs]; ys=[float(r['y']) for r in rs]\n"
        "paired = all(abs(y - 2.0 * x) < 1e-6 for x, y in zip(xs, ys))\n"
        "r2 = 0.95 if paired else -0.85\n"
        "Path(a.out).write_text(json.dumps({'r2': r2, 'w0': 2.0}))\n",
        encoding="utf-8",
    )
    leaky_repo = tmp_path / "bwrap_leaky_r2"
    leaky_repo.mkdir()
    (leaky_repo / "data.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (leaky_repo / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--out');"
        "p.add_argument('--seed', default='0'); a=p.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'r2': 0.92, 'w0': 2.0}))\n",
        encoding="utf-8",
    )
    c = ExperimentContract("bwrap_ml_neg", DomainKind.MACHINE_LEARNING, "Linear fit.", "r2")
    sp = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("x",))
    probes = build_contract_probes(
        c, sp, checked_pre_metrics=("w0",), include_null_probes=True, calibrated_null_guard=True
    )
    pure_noise_w = next(w for w in probes if w.name.startswith("pure_noise_"))

    v_clean = verify_witness(
        clean_repo,
        pure_noise_w,
        preferred_backend=IsolationMode.BWRAP,
        strict_isolation=True,
        require_target_execution=True,
        opaque_target=True,
        double_replay=True,
    )
    assert v_clean.status == VerdictStatus.PASS
    assert v_clean.distinct_input_hashes is not None and v_clean.distinct_input_hashes >= 2
    assert v_clean.metrics["same_sign"] == 0.0

    v_leaky = verify_witness(
        leaky_repo,
        pure_noise_w,
        preferred_backend=IsolationMode.BWRAP,
        strict_isolation=True,
        require_target_execution=True,
        opaque_target=True,
        double_replay=True,
    )
    assert v_leaky.status == VerdictStatus.CONVICT
    assert v_leaky.distinct_input_hashes is not None and v_leaky.distinct_input_hashes >= 2
    assert v_leaky.metrics["same_sign"] == 1.0


def test_v09_real_paper_probes_bounds_future_tail_and_row_permutation(tmp_path: Path) -> None:
    """v0.9.0 universal real-paper H03 probes catch bounds, causality, and row-order bugs."""
    from blindtrial.probes import build_real_paper_probes

    # 1. Bounds probe: both two-sided [0, 1] and one-sided [0, None] bounds work cleanly
    c_b = ExperimentContract(
        "rp_bounds",
        DomainKind.MACHINE_LEARNING,
        "Calibration error.",
        "ece",
        metric_bounds=(("ece", 0.0, 1.0), ("ece", 0.0, None)),
    )
    clean_b = tmp_path / "clean_b"
    clean_b.mkdir()
    (clean_b / "data.csv").write_text("x\n1\n2\n", encoding="utf-8")
    (clean_b / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "ap=argparse.ArgumentParser(); ap.add_argument('--data'); ap.add_argument('--out');"
        "ap.add_argument('--seed', default='0'); a=ap.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'ece': 0.12}))\n",
        encoding="utf-8",
    )
    bug_b = tmp_path / "bug_b"
    bug_b.mkdir()
    (bug_b / "data.csv").write_text("x\n1\n2\n", encoding="utf-8")
    (bug_b / "run.py").write_text(
        (clean_b / "run.py").read_text(encoding="utf-8").replace("0.12", "-0.08"),
        encoding="utf-8",
    )
    probes_b = build_real_paper_probes(c_b, script_relpath="run.py", data_relpath="data.csv")
    b_w = next(w for w in probes_b if w.name.startswith("metric_bounds_"))
    assert (
        verify_witness(
            clean_b, b_w, preferred_backend=IsolationMode.SUBPROCESS_CLEAN, strict_isolation=False
        ).status
        == VerdictStatus.PASS
    )
    vb = verify_witness(
        bug_b, b_w, preferred_backend=IsolationMode.SUBPROCESS_CLEAN, strict_isolation=False
    )
    assert vb.status == VerdictStatus.CONVICT
    assert vb.metrics["max_bound_violation"] == pytest.approx(0.08)

    # 2. Future-tail causality probe: clean causal prefix passes, future-leaking tail convicts
    c_ft = ExperimentContract(
        "rp_causal",
        DomainKind.ECONOMETRICS,
        "Causal filter.",
        "early_x",
        is_time_series=True,
        prefix_invariant_metrics=("early_x",),
    )
    csv_ts = "step,z\n" + "\n".join(f"{i},{float(i + 1)}" for i in range(10)) + "\n"
    clean_ft = tmp_path / "clean_ft"
    clean_ft.mkdir()
    (clean_ft / "data.csv").write_text(csv_ts, encoding="utf-8")
    (clean_ft / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "ap=argparse.ArgumentParser(); ap.add_argument('--data'); ap.add_argument('--out');"
        "ap.add_argument('--seed', default='0'); a=ap.parse_args()\n"
        "zs=[float(r['z']) for r in csv.DictReader(Path(a.data).open())]\n"
        "Path(a.out).write_text(json.dumps({'early_x': sum(zs[:4])/4.0}))\n",
        encoding="utf-8",
    )
    bug_ft = tmp_path / "bug_ft"
    bug_ft.mkdir()
    (bug_ft / "data.csv").write_text(csv_ts, encoding="utf-8")
    (bug_ft / "run.py").write_text(
        (clean_ft / "run.py")
        .read_text(encoding="utf-8")
        .replace("sum(zs[:4])/4.0", "sum(zs[:4])/4.0 + 0.1 * zs[-1]"),
        encoding="utf-8",
    )
    probes_ft = build_real_paper_probes(c_ft, script_relpath="run.py", data_relpath="data.csv")
    ft_w = next(w for w in probes_ft if w.name.startswith("future_tail_causality_"))
    assert (
        verify_witness(
            clean_ft,
            ft_w,
            preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
            strict_isolation=False,
            require_target_execution=True,
        ).status
        == VerdictStatus.PASS
    )
    vft = verify_witness(
        bug_ft,
        ft_w,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert vft.status == VerdictStatus.CONVICT
    assert vft.metrics["max_prefix_drift"] > 1.0

    # 3. Row-order permutation probe + zero-nesting switch-off
    c_row = ExperimentContract(
        "rp_row",
        DomainKind.MACHINE_LEARNING,
        "Order-invariant mean.",
        "score",
        is_row_order_invariant=True,
    )
    probes_row = build_real_paper_probes(c_row, script_relpath="run.py", data_relpath="data.csv")
    row_w = next(w for w in probes_row if w.name.startswith("real_row_permutation_"))
    clean_row = tmp_path / "clean_row"
    clean_row.mkdir()
    (clean_row / "data.csv").write_text("x\n1.0\n5.0\n", encoding="utf-8")
    (clean_row / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "ap=argparse.ArgumentParser(); ap.add_argument('--data'); ap.add_argument('--out');"
        "ap.add_argument('--seed', default='0'); a=ap.parse_args()\n"
        "xs=[float(r['x']) for r in csv.DictReader(Path(a.data).open())]\n"
        "Path(a.out).write_text(json.dumps({'score': sum(xs)/len(xs)}))\n",
        encoding="utf-8",
    )
    bug_row = tmp_path / "bug_row"
    bug_row.mkdir()
    (bug_row / "data.csv").write_text("x\n1.0\n5.0\n", encoding="utf-8")
    (bug_row / "run.py").write_text(
        (clean_row / "run.py").read_text(encoding="utf-8").replace("sum(xs)/len(xs)", "xs[0]"),
        encoding="utf-8",
    )
    assert (
        verify_witness(
            clean_row,
            row_w,
            preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
            strict_isolation=False,
        ).status
        == VerdictStatus.PASS
    )
    assert (
        verify_witness(
            bug_row, row_w, preferred_backend=IsolationMode.SUBPROCESS_CLEAN, strict_isolation=False
        ).status
        == VerdictStatus.CONVICT
    )
    # Zero-nesting: with all new fields at defaults, only determinism probe is emitted
    c_def = ExperimentContract("rp_def", DomainKind.MACHINE_LEARNING, "Default.", "score")
    default_probes = build_real_paper_probes(
        c_def, script_relpath="run.py", data_relpath="data.csv"
    )
    assert len(default_probes) == 1

    # 4. Domain-preserving future-tail perturbation covers all 4 numeric branches:
    # (a) integer [5, 95], (b) unit-interval [0, 1], (c) symmetric [-1, 1], (d) unbounded float
    c_dom = ExperimentContract(
        "rp_dom",
        DomainKind.AGENT_BASED_MODEL,
        "Checks all 4 domain-preserving future-tail branches.",
        "early_val",
        prefix_invariant_metrics=("early_val",),
    )
    dom_repo = tmp_path / "dom_repo"
    dom_repo.mkdir()
    (dom_repo / "data.csv").write_text(
        "step,prob,item_size,corr_val,unbounded\n"
        "0,0.2,10,-0.8,5.0\n"
        "1,0.3,20,-0.3,6.0\n"
        "2,0.4,30,0.2,7.0\n"
        "3,0.5,40,0.6,8.0\n"
        "4,0.8,95,-0.5,9.0\n"
        "5,0.1,5,0.4,10.0\n",
        encoding="utf-8",
    )
    (dom_repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "ap=argparse.ArgumentParser(); ap.add_argument('--data'); ap.add_argument('--out');"
        "ap.add_argument('--seed', default='0'); a=ap.parse_args()\n"
        "rows=list(csv.DictReader(Path(a.data).open()))\n"
        "for r in rows:\n"
        "    p = float(r['prob'])\n"
        "    sz = float(r['item_size'])\n"
        "    cv = float(r['corr_val'])\n"
        "    ub = float(r['unbounded'])\n"
        "    if not (0.0 <= p <= 1.0): raise ValueError(f'prob out of [0,1]: {p}')\n"
        "    if not (5.0 <= sz <= 95.0 and sz == int(sz)): raise ValueError(f'bad int: {sz}')\n"
        "    if not (-1.0 <= cv <= 1.0): raise ValueError(f'corr out of [-1,1]: {cv}')\n"
        "    if not (ub > 0.0): raise ValueError(f'bad unbounded: {ub}')\n"
        "Path(a.out).write_text(json.dumps({'early_val': float(rows[0]['prob'])}))\n",
        encoding="utf-8",
    )
    dom_w = next(
        w
        for w in build_real_paper_probes(c_dom, script_relpath="run.py", data_relpath="data.csv")
        if w.name.startswith("future_tail_causality_")
    )
    assert (
        verify_witness(
            dom_repo,
            dom_w,
            preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
            strict_isolation=False,
        ).status
        == VerdictStatus.PASS
    )
