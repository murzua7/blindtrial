"""Regression tests covering all 24 confirmed BlindTrial self-audit findings."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from blindtrial.adapter import prepare_staged_target
from blindtrial.audit import (
    SingleRepoAuditReport,
    audit_repository,
    render_audit_report_html,
)
from blindtrial.auditors.client import (
    ScriptedModelClient,
    _parse_agy_stream_json,
    _parse_claude_json,
    _parse_codex_jsonl,
    _parse_gemini_cli_json,
)
from blindtrial.auditors.differential import run_differential_auditor
from blindtrial.auditors.hunters import (
    DEFAULT_SOURCE_BUNDLE_MAX_BYTES,
    AuditorOutcome,
    run_blackbox_hunter,
    run_h08_confirm_h10,
)
from blindtrial.auditors.llm_judge import run_llm_judge
from blindtrial.auditors.runner import (
    _run_h03_then_h08,
    compare_auditors,
    compute_cross_vendor_blindness,
)
from blindtrial.benchmark.starter import BenchmarkPair
from blindtrial.cli import check_look_budget
from blindtrial.cli import main as cli_main
from blindtrial.config import (
    ProjectConfig,
    TargetSpec,
    lint_project_config,
    load_project_config,
    render_project_config_toml,
)
from blindtrial.probes import (
    TabularTargetSpec,
    build_fixed_seed_determinism_witness,
    build_label_permutation_witness,
    build_real_paper_future_tail_witness,
)
from blindtrial.sandbox import (
    IsolationMode,
    _copy_opaque_data_only,
    _OpaqueTargetBroker,
    _read_receipts,
    _validate_broker_extra_args,
    run_isolated_python_task,
    run_target_script_isolated,
    verify_witness,
)
from blindtrial.semantic_faults import FaultFamily, SilentFaultCase, verify_silent_fault
from blindtrial.simulator_probes import (
    build_simulator_causal_tail_witness,
    build_simulator_seeding_equivariance_witness,
)
from blindtrial.spec import (
    AuditCertificate,
    DomainKind,
    ExperimentContract,
    FailureClass,
    ReplayVerdict,
    SimulatorTargetSpec,
    VerdictStatus,
    WitnessScript,
)


def _load_verifier_module() -> ModuleType:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "tools" / "verify_blindtrial_deliverables.py"
    mod_name = "_bt_self_audit_verifier_mod"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Group 1: adapter, sandbox, config, spec
# ---------------------------------------------------------------------------


def test_adapter_entrypoint_passes_data_path_for_unlisted_and_posonly_params(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "entry_repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x,y\n1.0,2.0\n2.0,4.0\n", encoding="utf-8")
    (repo / "pipeline.py").write_text(
        "from pathlib import Path\n"
        "def run_posonly(csv_file, /, seed=0):\n"
        "    lines = Path(csv_file).read_text(encoding='utf-8').splitlines()\n"
        "    return {'n_rows': float(len(lines) - 1), 'seed': float(seed)}\n",
        encoding="utf-8",
    )
    (repo / "blindtrial.toml").write_text(
        '[project]\nname = "posonly_ep"\ndomain = "machine_learning"\n'
        'primary_metric = "n_rows"\nmethods_summary = "Counts rows."\n\n'
        '[target]\nentrypoint = "pipeline:run_posonly"\ndata = "data.csv"\n',
        encoding="utf-8",
    )
    cfg = load_project_config(repo / "blindtrial.toml")
    staged_repo, eff_script, eff_data = prepare_staged_target(repo, cfg.target, tmp_path / "stg")
    metrics = run_target_script_isolated(
        staged_repo,
        eff_script,
        eff_data,
        seed=7,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert metrics == {"n_rows": 2.0, "seed": 7.0}


def test_adapter_script_env_and_subprocess_clean_preserve_repo_imports(tmp_path: Path) -> None:
    repo = tmp_path / "pkg_repo"
    (repo / "extra_lib").mkdir(parents=True)
    (repo / "data.csv").write_text("x\n1.0\n", encoding="utf-8")
    (repo / "local_helper.py").write_text("VAL = 3.0\n", encoding="utf-8")
    (repo / "extra_lib" / "ext_mod.py").write_text("BONUS = 4.0\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "import local_helper\n"
        "import ext_mod\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'s': local_helper.VAL + ext_mod.BONUS}))\n",
        encoding="utf-8",
    )
    (repo / "blindtrial.toml").write_text(
        '[project]\nname = "env_imp"\ndomain = "machine_learning"\n'
        'primary_metric = "s"\nmethods_summary = "Imports local and PYTHONPATH modules."\n\n'
        '[target]\nscript = "run.py"\ndata = "data.csv"\n\n'
        '[target.env]\nPYTHONPATH = "extra_lib"\n',
        encoding="utf-8",
    )
    cfg = load_project_config(repo / "blindtrial.toml")
    staged_repo, eff_script, eff_data = prepare_staged_target(repo, cfg.target, tmp_path / "stg2")
    metrics = run_target_script_isolated(
        staged_repo,
        eff_script,
        eff_data,
        seed=0,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
    )
    assert metrics == {"s": 7.0}


def test_config_toml_fp64_roundtrip_multiline_notes_falsy_tables_and_bounds(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "cfg_repo"
    repo.mkdir()
    (repo / "run.py").write_text("print('{}')\n", encoding="utf-8")
    (repo / "data.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    precise_lo = 0.123456789012345
    precise_tol = 1.234567890123e-9
    contract = ExperimentContract(
        name="fp64_cfg",
        domain=DomainKind.ECONOMETRICS,
        methods_summary="Round-trip FP64 bounds.",
        primary_metric="beta",
        numeric_tolerance=precise_tol,
        metric_bounds=(("beta", precise_lo, 1.0),),
    )
    pcfg = ProjectConfig(
        contract=contract,
        target=TargetSpec(script="run.py", data="data.csv"),
    )
    toml_txt = render_project_config_toml(
        pcfg,
        review_notes=("line one\nline two\n[target]\nscript = 'hijacked.py'",),
    )
    cfg_path = repo / "blindtrial.toml"
    cfg_path.write_text(toml_txt, encoding="utf-8")
    loaded = load_project_config(cfg_path)
    assert loaded.contract.numeric_tolerance == pytest.approx(precise_tol, rel=1e-14, abs=0.0)
    assert loaded.contract.metric_bounds[0][1] == pytest.approx(precise_lo, rel=1e-14, abs=0.0)
    assert loaded.target.script == "run.py"

    # Falsy non-dict [target] or [invariants] must fail loud
    bad_toml = repo / "bad.toml"
    bad_toml.write_text(
        'target = []\n[project]\nname = "bad"\ndomain = "econometrics"\nprimary_metric = "m"\n'
        'methods_summary = "x"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"\[target\]"):
        load_project_config(bad_toml)

    # Contradictory duplicate metric bounds must raise ValueError
    with pytest.raises(ValueError, match="contradictory"):
        ExperimentContract(
            name="bad_bounds",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary="Contradictory metric bounds.",
            primary_metric="acc",
            metric_bounds=(("acc", 0.8, 1.0), ("acc", 0.0, 0.5)),
        )

    # Non-contradictory duplicate metric bounds emit a lint warning
    dup_toml = repo / "dup.toml"
    dup_toml.write_text(
        '[project]\nname = "dup"\ndomain = "econometrics"\nprimary_metric = "beta"\n'
        'methods_summary = "Duplicate bounds."\n[target]\nscript = "run.py"\ndata = "data.csv"\n'
        '[[invariants.metric_bounds]]\nmetric = "beta"\nmin = 0.0\nmax = 1.0\n'
        '[[invariants.metric_bounds]]\nmetric = "beta"\nmin = 0.2\nmax = 0.9\n',
        encoding="utf-8",
    )
    issues = lint_project_config(repo, load_project_config(dup_toml))
    assert any(i.code == "duplicate_metric_bounds" for i in issues)


def test_opaque_broker_rejects_control_flags_and_requires_nonempty_output(
    tmp_path: Path,
) -> None:
    for bad in (["--help"], ["-h"], ["--version"], ["-V"], ["--data=/etc/passwd"], ["--out=x"]):
        err = _validate_broker_extra_args(bad)
        assert err is not None, f"Expected broker to reject {bad!r}"
    assert _validate_broker_extra_args(["--mode", "baseline", "--config", "cfg.json"]) is None

    repo = tmp_path / "broker_repo"
    repo.mkdir()
    (repo / "run.py").write_text(
        "import argparse\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "ap.parse_args()\n",  # exits 0 without writing --out
        encoding="utf-8",
    )
    broker = _OpaqueTargetBroker(
        mode=IsolationMode.SUBPROCESS_CLEAN,
        staged_repo=repo,
        target_script_relpath="run.py",
        python_bin=sys.executable,
        docker_image="python:3.12-slim",
        sock_path=tmp_path / "b.sock",
        deadline=time.monotonic() + 30.0,
    )
    resp = broker._run_target_once(b"x\n1\n", "0", [])
    assert resp["returncode"] == 0
    assert resp["out_b64"] is None


def test_receipt_wrapper_preserves_file_and_ignores_crashed_or_none_receipts(
    tmp_path: Path,
) -> None:
    # _read_receipts must ignore 'none' / 'none:*' hashes
    rfile = tmp_path / "receipts.log"
    rfile.write_text(
        '{"data_sha256": "none"}\n'
        '{"data_sha256": "none:0"}\n'
        '{"data_sha256": "abcdef0123456789"}\n',
        encoding="utf-8",
    )
    inv, distinct = _read_receipts(rfile)
    assert inv == 3
    assert distinct == 1

    # Script relying on Path(__file__).parent
    repo = tmp_path / "rel_repo"
    repo.mkdir()
    (repo / "const.txt").write_text("42.0", encoding="utf-8")
    (repo / "data.csv").write_text("x\n1\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\n"
        "from pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "val = float((Path(__file__).resolve().parent / 'const.txt').read_text())\n"
        "Path(a.out).write_text(json.dumps({'v': val}))\n",
        encoding="utf-8",
    )
    witness = WitnessScript(
        name="file_rel_check",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Runs target using __file__ sibling resource.",
        code=(
            "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
            "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "with tempfile.TemporaryDirectory() as od:\n"
            "    op = Path(od) / 'o.json'\n"
            "    p = subprocess.run([sys.executable, '-I', str(td / 'run.py'), "
            "'--data', str(td / 'data.csv'), '--out', str(op), '--seed', '0'], "
            "capture_output=True, text=True, check=False)\n"
            "    if p.returncode != 0: raise RuntimeError(p.stderr)\n"
            "    m = json.loads(op.read_text())\n"
            "print(json.dumps(m))\nsys.exit(0)\n"
        ),
    )
    v = verify_witness(
        repo,
        witness,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
    )
    assert v.status == VerdictStatus.PASS
    assert v.metrics == {"v": 42.0}
    assert v.target_invocations == 1


def test_sandbox_mount_normpath_subprocess_bind_checks_and_opaque_scrub(tmp_path: Path) -> None:
    repo = tmp_path / "opaque_src"
    repo.mkdir()
    (repo / "data.csv").write_text("x\n1\n", encoding="utf-8")
    (repo / "run.py").write_text("print(1)\n", encoding="utf-8")
    (repo / "analysis.R").write_text("secret_r <- 1\n", encoding="utf-8")
    (repo / "model.jl").write_text("secret_jl = 1\n", encoding="utf-8")
    (repo / "nb.ipynb").write_text("{}\n", encoding="utf-8")
    dst = tmp_path / "opaque_dst"
    _copy_opaque_data_only(repo, dst)
    assert (dst / "data.csv").is_file()
    for leaked in ("run.py", "analysis.R", "model.jl", "nb.ipynb"):
        assert not (dst / leaked).exists()

    # SUBPROCESS_CLEAN must still validate extra_rw_binds paths (normpath + leading-slash collapse)
    safe_src = tmp_path / "rw_src"
    safe_src.mkdir()
    io_dir = tmp_path / "io"
    io_dir.mkdir()
    for bad_dst in ("//etc", "/etc/.", "/tmp/../etc"):
        with pytest.raises(ValueError, match="Unsafe container mount destination"):
            run_isolated_python_task(
                repo / "run.py",
                io_dir=io_dir,
                preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
                strict_isolation=False,
                extra_rw_binds=((safe_src, bad_dst),),
            )


def test_simulator_probes_hash_mode_and_config_under_require_target_execution(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "sim_repo"
    repo.mkdir()
    (repo / "building_data.json").write_text(json.dumps({"u": [1.0, 2.0, 3.0]}), encoding="utf-8")
    (repo / "run_sim.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--mode', required=True)\n"
        "ap.add_argument('--config', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "cfg = json.loads(Path(a.config).read_text())\n"
        "sc = float(cfg.get('seeding_scale', 1.0)) if a.mode == 'seeding_scale' else 1.0\n"
        "out = {'observables': {'stock': [10.0 * sc, 20.0 * sc], 'ratio': [0.5, 0.5]}}\n"
        "Path(a.out).write_text(json.dumps(out))\n",
        encoding="utf-8",
    )
    contract = ExperimentContract(
        name="sim_receipt",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary="Extensive scaling simulator.",
        primary_metric="nrmse",
        numeric_tolerance=1e-6,
    )
    sim_spec = SimulatorTargetSpec(
        script_relpath="run_sim.py",
        data_relpath="building_data.json",
        extensive_obs_keys=("stock",),
        intensive_obs_keys=("ratio",),
        seeding_scales=(2.0,),
    )
    w = build_simulator_seeding_equivariance_witness(contract, sim_spec)
    v = verify_witness(
        repo,
        w,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
        target_script_relpath="run_sim.py",
    )
    assert v.status == VerdictStatus.PASS
    assert v.distinct_input_hashes is not None and v.distinct_input_hashes >= 2


# ---------------------------------------------------------------------------
# Group 2: probes, simulator_probes, semantic_faults, audit, cli
# ---------------------------------------------------------------------------


def test_calibrated_permutation_probe_enforces_null_ceiling(tmp_path: Path) -> None:
    repo = tmp_path / "clf_repo"
    repo.mkdir()
    rows = ["x,y"] + [f"{i},{i % 2}" for i in range(40)]
    (repo / "data.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "with Path(a.data).open() as fh:\n"
        "    ys = [int(float(r['y'])) for r in csv.DictReader(fh)]\n"
        "acc = sum(1 for i, y in enumerate(ys) if (i % 2) == y) / len(ys)\n"
        "Path(a.out).write_text(json.dumps({'accuracy': acc}))\n",
        encoding="utf-8",
    )
    contract = ExperimentContract(
        name="bin_clf",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary="Binary classifier with chance 0.5.",
        primary_metric="accuracy",
        numeric_tolerance=1e-6,
    )
    spec = TabularTargetSpec("run.py", "data.csv", target_col="y", feature_cols=("x",))
    w = build_label_permutation_witness(
        contract, spec, null_ceiling=0.75, n_shuffles=6, calibrated_null_guard=True
    )
    v = verify_witness(
        repo, w, preferred_backend=IsolationMode.SUBPROCESS_CLEAN, strict_isolation=False
    )
    assert v.status == VerdictStatus.PASS
    assert v.metrics["null_ceiling"] == 0.75


def test_fixed_seed_determinism_witness_reproduces_bitwise_on_nondet_target(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "nondet_repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json, os\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "j = int.from_bytes(os.urandom(4), 'big') / float(1 << 32)\n"
        "Path(a.out).write_text(json.dumps({'score': 1.0 + j}))\n",
        encoding="utf-8",
    )
    contract = ExperimentContract(
        name="nondet_det",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary="Must be fixed-seed deterministic.",
        primary_metric="score",
        numeric_tolerance=1e-6,
    )
    w = build_fixed_seed_determinism_witness(
        contract, script_relpath="run.py", data_relpath="data.csv"
    )
    v = verify_witness(
        repo,
        w,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        double_replay=True,
    )
    assert v.status == VerdictStatus.CONVICT
    assert v.reproducible_double_replay is True
    assert v.metrics["nondeterministic"] == 1.0


def test_future_tail_probe_handles_na_cells_and_honors_leakage_tolerance(tmp_path: Path) -> None:
    repo = tmp_path / "ts_na_repo"
    repo.mkdir()
    rows = ["t,x,y"] + [
        f"{i},{'' if i == 1 else float(i)},{float(i) * 2.0}" for i in range(10)
    ]
    (repo / "data.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, csv, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "with Path(a.data).open() as fh:\n"
        "    rows = list(csv.DictReader(fh))\n"
        "xs = [float(r['x']) for r in rows if r['x'] != '']\n"
        "Path(a.out).write_text(json.dumps({'score': sum(xs) / len(xs)}))\n",
        encoding="utf-8",
    )
    contract = ExperimentContract(
        name="ts_na",
        domain=DomainKind.ECONOMETRICS,
        methods_summary="Forecast using past rows only.",
        primary_metric="score",
        is_time_series=True,
        numeric_tolerance=1e-9,
        leakage_tolerance=1e-6,
        prefix_invariant_metrics=("score",),
        future_tail_fraction=0.2,
    )
    w = build_real_paper_future_tail_witness(
        contract, script_relpath="run.py", data_relpath="data.csv"
    )
    v = verify_witness(
        repo, w, preferred_backend=IsolationMode.SUBPROCESS_CLEAN, strict_isolation=False
    )
    assert v.status == VerdictStatus.CONVICT


def test_verify_silent_fault_rejects_identical_and_nondet_repos(tmp_path: Path) -> None:
    clean = tmp_path / "clean"
    faulty = tmp_path / "faulty"
    clean.mkdir()
    faulty.mkdir()
    nondet_script = (
        "import argparse, json, os\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "j = int.from_bytes(os.urandom(4), 'big') / float(1 << 32)\n"
        "Path(a.out).write_text(json.dumps({'m': 1.0 + j}))\n"
    )
    for d in (clean, faulty):
        (d / "data.csv").write_text("x\n1\n", encoding="utf-8")
        (d / "run.py").write_text(nondet_script, encoding="utf-8")
    case = SilentFaultCase(
        name="identical_nondet",
        family=FaultFamily.FORMULA_OR_LAG,
        clean_repo=clean,
        faulty_repo=faulty,
        script_relpath="run.py",
        data_relpath="data.csv",
        watched_metric="m",
        min_metric_shift=0.01,
    )
    chk_same = verify_silent_fault(case)
    assert chk_same.is_valid_silent_fault is False
    assert "identical" in chk_same.detail

    # Distinct nondet faulty repo must also fail fixed-seed determinism parity
    (clean / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'m': 1.0}))\n",
        encoding="utf-8",
    )
    chk_nondet = verify_silent_fault(case)
    assert chk_nondet.is_valid_silent_fault is False
    assert "non-deterministic" in chk_nondet.detail


def test_simulator_causal_tail_uses_per_observable_scale_tolerance(tmp_path: Path) -> None:
    repo = tmp_path / "scale_sim"
    repo.mkdir()
    (repo / "d.json").write_text(json.dumps({"u": [0.1] * 8}), encoding="utf-8")
    (repo / "run_sim.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--mode', required=True)\n"
        "ap.add_argument('--config', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "u = [float(x) for x in json.loads(Path(a.data).read_text())['u']]\n"
        "cfg = json.loads(Path(a.config).read_text())\n"
        "if a.mode == 'causal_tail':\n"
        "    for i in range(int(cfg['t_cut']), len(u)): u[i] = u[i] * 1.25 + 0.05\n"
        "tail = sum(u[4:]) / 4.0\n"
        "out = {'observables': {'gdp_usd': [2.5e13] * 8, 'unemp': [0.05 + (tail - 0.1)] * 8}}\n"
        "Path(a.out).write_text(json.dumps(out))\n",
        encoding="utf-8",
    )
    contract = ExperimentContract(
        name="macro_scale",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary="Multi-scale macro observables.",
        primary_metric="nrmse",
        is_time_series=True,
        numeric_tolerance=1e-9,
    )
    sim_spec = SimulatorTargetSpec(
        script_relpath="run_sim.py", data_relpath="d.json", t_cut=4, exogenous_keys=("u",)
    )
    w = build_simulator_causal_tail_witness(contract, sim_spec)
    v = verify_witness(
        repo,
        w,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        target_script_relpath="run_sim.py",
    )
    assert v.status == VerdictStatus.CONVICT
    assert v.metrics["effective_tol"] == pytest.approx(1e-9, rel=1e-9)


def test_audit_adapter_witness_is_self_contained_and_matches_repo_hash(tmp_path: Path) -> None:
    repo = tmp_path / "ep_leak"
    repo.mkdir()
    (repo / "data.csv").write_text(
        "x,y\n1.0,2.0\n2.0,4.0\n3.0,6.0\n4.0,8.0\n5.0,10.0\n6.0,12.0\n",
        encoding="utf-8",
    )
    (repo / "pipeline.py").write_text(
        "import csv\nfrom pathlib import Path\n"
        "def evaluate(data_path, seed=0):\n"
        "    with Path(data_path).open() as fh:\n"
        "        rows = list(csv.DictReader(fh))\n"
        "    return {'score': sum(float(r['x']) for r in rows) / len(rows)}\n",
        encoding="utf-8",
    )
    (repo / "blindtrial.toml").write_text(
        '[project]\nname = "ep_leak"\ndomain = "econometrics"\n'
        'primary_metric = "score"\nmethods_summary = "Causal forecast."\n'
        '[target]\nentrypoint = "pipeline:evaluate"\ndata = "data.csv"\n'
        '[invariants]\nis_time_series = true\nprefix_invariant_metrics = ["score"]\n'
        "future_tail_fraction = 0.2\n",
        encoding="utf-8",
    )
    saved_w = tmp_path / "exported_witness.py"
    rep = audit_repository(
        repo, mode="fast", save_witness_path=saved_w, allow_subprocess_clean=True
    )
    assert rep.overall_status == VerdictStatus.CONVICT
    assert saved_w.is_file()
    conv_verdicts = [v for v in rep.certificate.verdicts if v.status == VerdictStatus.CONVICT]
    assert conv_verdicts
    assert all(v.repo_hash == rep.certificate.repo_hash for v in rep.certificate.verdicts)
    rc = cli_main(
        [
            "verify-witness",
            str(repo),
            str(saved_w),
            "--allow-subprocess-clean",
        ]
    )
    assert rc == 42


def test_audit_propagates_inconclusive_verdict_instead_of_silent_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "inconc_repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x,y\n1,2\n2,4\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'score': 1.0}))\n",
        encoding="utf-8",
    )
    (repo / "blindtrial.toml").write_text(
        '[project]\nname = "inconc_demo"\ndomain = "econometrics"\n'
        'primary_metric = "score"\nmethods_summary = "Returns 1.0."\n'
        '[target]\nscript = "run.py"\ndata = "data.csv"\n',
        encoding="utf-8",
    )
    flaky_w = WitnessScript(
        name="flaky_probe",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Emits fresh wall time -> INCONCLUSIVE on double replay.",
        code="import json, sys, time\nprint(json.dumps({'t': time.perf_counter()}))\nsys.exit(0)\n",
    )
    import blindtrial.audit as audit_mod

    monkeypatch.setattr(audit_mod, "build_real_paper_probes", lambda *a, **kw: (flaky_w,))
    rep = audit_repository(repo, mode="fast", allow_subprocess_clean=True)
    assert rep.overall_status == VerdictStatus.INCONCLUSIVE
    assert rep.certificate.overall_status == VerdictStatus.INCONCLUSIVE

    rc = cli_main(["audit", str(repo), "--mode", "fast", "--allow-subprocess-clean"])
    assert rc == 1


def test_audit_overturned_labeling_matches_by_verdict_index_not_bare_name(
    tmp_path: Path,
) -> None:
    v_overturned = ReplayVerdict(
        witness_name="turn_1_witness",
        witness_hash="hash_overturned_1",
        repo_hash="r1",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        status=VerdictStatus.CONVICT,
        exit_code=42,
        metrics={"x": 1.0},
        reproducible_double_replay=True,
        backend="subprocess_clean",
        network_isolated=False,
        wall_seconds=0.1,
        detail="Stage 1 false alarm",
    )
    v_real = ReplayVerdict(
        witness_name="turn_1_witness",
        witness_hash="hash_real_2",
        repo_hash="r1",
        failure_class=FailureClass.FORMULA_OR_LAG,
        status=VerdictStatus.CONVICT,
        exit_code=42,
        metrics={"err": 5.0},
        reproducible_double_replay=True,
        backend="subprocess_clean",
        network_isolated=False,
        wall_seconds=0.1,
        detail="Stage 3 real conviction",
    )
    cert = AuditCertificate(
        contract_name="name_collision",
        contract_hash="c1",
        repo_hash="r1",
        overall_status=VerdictStatus.CONVICT,
        verdicts=(v_overturned, v_real),
    )
    rep = SingleRepoAuditReport(
        package_version="1.0.0",
        timestamp_utc="2026-12-26T00:00:00Z",
        repo_dir=str(tmp_path),
        config_path=str(tmp_path / "blindtrial.toml"),
        mode="deep",
        provider="scripted",
        model_name="scripted",
        backend="subprocess_clean",
        backend_version="test",
        network_isolated=False,
        overall_status=VerdictStatus.CONVICT,
        stages_run=("H03_probes", "H08_confirm_H10", "H02_differential"),
        certificate=cert,
        wall_seconds=0.2,
        failing_stage="H02_differential",
        failing_witness_name="turn_1_witness",
        overturned_witness_names=("turn_1_witness",),
        overturned_witness_hashes=("hash_overturned_1",),
        overturned_verdict_indices=(0,),
    )
    html = render_audit_report_html(rep)
    tbody = html.split("<tbody>", 1)[1]
    assert tbody.count("CONVICT (overturned by Stage 2)") == 1
    assert tbody.count(">CONVICT<") == 1


def test_cli_look_budget_fails_closed_on_missing_ledger_and_empty_round(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.tsv"
    for bank in ("checking_18", "sealed_12", "real_papers_12_r5", "real_papers_12_r6"):
        with pytest.raises(ValueError, match="Look ledger not found"):
            check_look_budget(missing, bank_name=bank, round_name="r1", look_id="L1")

    ledger = tmp_path / "look_ledger.tsv"
    ledger.write_text(
        "look_id\tdate\tround\tbank\ttag\tgit_commit\toutput_path\tpurpose\toutcome\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="round-name"):
        check_look_budget(ledger, bank_name="checking_18", round_name="", look_id="C1")
    with pytest.raises(ValueError, match="look-id"):
        check_look_budget(ledger, bank_name="sealed_12", round_name="", look_id="")


# ---------------------------------------------------------------------------
# Group 3: auditors/* and tools/verify_blindtrial_deliverables.py
# ---------------------------------------------------------------------------


def test_headless_cli_parsers_fail_closed_on_truncation_tools_turns_and_null_text() -> None:
    stop_s = json.dumps({"action": "stop", "reason": "ok"})
    with pytest.raises(RuntimeError, match="turn.completed"):
        _parse_codex_jsonl(
            json.dumps(
                {"type": "item.completed", "item": {"type": "agent_message", "text": stop_s}}
            )
        )
    with pytest.raises(RuntimeError, match="tools"):
        _parse_gemini_cli_json(json.dumps({"stats": {}, "response": stop_s}))
    with pytest.raises(RuntimeError, match="totalCalls"):
        _parse_gemini_cli_json(
            json.dumps(
                {
                    "stats": {"tools": {"totalSuccess": 2, "byName": {"read_file": {"count": 2}}}},
                    "response": stop_s,
                }
            )
        )
    with pytest.raises(RuntimeError, match="subtype"):
        _parse_claude_json(
            json.dumps(
                {"is_error": False, "subtype": "error_max_turns", "num_turns": 0, "result": stop_s}
            )
        )
    with pytest.raises(RuntimeError, match="num_turns==1"):
        _parse_claude_json(json.dumps({"is_error": False, "num_turns": 0, "result": stop_s}))
    # Null text must never coerce to "None"
    with pytest.raises(RuntimeError, match="non-string"):
        _parse_claude_json(json.dumps({"is_error": False, "num_turns": 1, "result": None}))
    with pytest.raises(RuntimeError, match="non-string"):
        _parse_gemini_cli_json(
            json.dumps({"stats": {"tools": {"totalCalls": 0}}, "response": None})
        )
    with pytest.raises(RuntimeError, match="non-string"):
        _parse_codex_jsonl(
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": None}})
            + "\n"
            + json.dumps(
                {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}
            )
        )
    with pytest.raises(RuntimeError, match="non-string"):
        _parse_agy_stream_json(
            json.dumps(
                {
                    "event": "result",
                    "result": {
                        "status": "SUCCESS",
                        "num_turns": 1,
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                        "response": None,
                    },
                }
            )
        )


def test_h03_then_h08_preserves_inconclusive_merges_verdicts_and_allows_h08_convict(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "det_repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'v': 1.0}))\n",
        encoding="utf-8",
    )
    contract = ExperimentContract(
        name="h03_h08_inconc",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary="Returns v=1.0.",
        primary_metric="v",
    )
    flaky_w = WitnessScript(
        name="flaky_h03",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Returns INCONCLUSIVE on double replay.",
        code="import json, sys, time\nprint(json.dumps({'t': time.perf_counter()}))\nsys.exit(0)\n",
    )
    fc = SilentFaultCase(
        name="det_case",
        family=FaultFamily.FORMULA_OR_LAG,
        clean_repo=repo,
        faulty_repo=repo,
        script_relpath="run.py",
        data_relpath="data.csv",
        watched_metric="v",
        min_metric_shift=0.5,
    )
    pair = BenchmarkPair(
        name="det_case",
        domain=DomainKind.MACHINE_LEARNING,
        fault_family=FaultFamily.FORMULA_OR_LAG,
        clean_repo=repo,
        buggy_repo=repo,
        contract=contract,
        fault_case=fc,
        witnesses=(flaky_w,),
    )
    pass_resp = json.dumps(
        {
            "action": "witness",
            "name": "h08_pass",
            "failure_class": "identity_violation",
            "description": "Pass probe.",
            "code": "import json, sys\nprint(json.dumps({'ok': 1.0}))\nsys.exit(0)\n",
        }
    )
    stop_resp = json.dumps({"action": "stop", "reason": "clean"})
    out_inconc: AuditorOutcome = _run_h03_then_h08(
        repo,
        pair,
        ScriptedModelClient([pass_resp, stop_resp]),
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=False,
        fail_loud_on_zero_valid_probes=True,
        prompt_version="v1.0",
    )
    assert out_inconc.status == VerdictStatus.INCONCLUSIVE
    assert len(out_inconc.executed_verdicts) == 2

    # When H08 convicts deterministically after H03 INCONCLUSIVE, CONVICT wins
    conv_resp = json.dumps(
        {
            "action": "witness",
            "name": "h08_conv",
            "failure_class": "formula_or_lag",
            "description": "Deterministic conviction.",
            "code": "import json, sys\nprint(json.dumps({'err': 1.0}))\nsys.exit(42)\n",
        }
    )
    out_conv = _run_h03_then_h08(
        repo,
        pair,
        ScriptedModelClient([conv_resp]),
        max_turns=2,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=False,
        fail_loud_on_zero_valid_probes=True,
        prompt_version="v1.0",
    )
    assert out_conv.status == VerdictStatus.CONVICT
    assert len(out_conv.executed_verdicts) == 2


def test_h02_v10_keeps_three_turn_cap_and_rejects_unknown_prompt_version(tmp_path: Path) -> None:
    clean = tmp_path / "clean"
    buggy = tmp_path / "buggy"
    clean.mkdir()
    buggy.mkdir()
    for d, val in ((clean, 2.0), (buggy, 4.0)):
        (d / "data.csv").write_text("x,y\n1,2\n2,4\n", encoding="utf-8")
        (d / "run.py").write_text(
            "import argparse, json\nfrom pathlib import Path\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--data', required=True)\n"
            "ap.add_argument('--out', required=True)\n"
            "ap.add_argument('--seed', type=int, default=0)\n"
            "a = ap.parse_args()\n"
            f"Path(a.out).write_text(json.dumps({{'slope': {val!r}}}))\n",
            encoding="utf-8",
        )
    contract = ExperimentContract(
        name="h02_cap",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary="Returns slope=2.0.",
        primary_metric="slope",
    )
    fc = SilentFaultCase(
        name="h02_cap_fault",
        family=FaultFamily.FORMULA_OR_LAG,
        clean_repo=clean,
        faulty_repo=buggy,
        script_relpath="run.py",
        data_relpath="data.csv",
        watched_metric="slope",
        min_metric_shift=1.0,
    )
    pair = BenchmarkPair(
        name="h02_cap_fault",
        domain=DomainKind.MACHINE_LEARNING,
        fault_family=FaultFamily.FORMULA_OR_LAG,
        clean_repo=clean,
        buggy_repo=buggy,
        contract=contract,
        fault_case=fc,
        witnesses=(),
    )
    pass_w = json.dumps(
        {
            "action": "witness",
            "name": "p",
            "failure_class": "formula_or_lag",
            "description": "Pass.",
            "code": "import json, sys\nprint(json.dumps({'ok': 1.0}))\nsys.exit(0)\n",
        }
    )
    conv_w = json.dumps(
        {
            "action": "witness",
            "name": "c",
            "failure_class": "formula_or_lag",
            "description": "Convict.",
            "code": "import json, sys\nprint(json.dumps({'err': 2.0}))\nsys.exit(42)\n",
        }
    )
    stop_r = json.dumps({"action": "stop", "reason": "ok"})
    rep = compare_auditors(
        (pair,),
        client=ScriptedModelClient([pass_w, pass_w, conv_w, pass_w, stop_r]),
        arms=("H02_differential",),
        max_turns=3,
        max_workers=1,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v1.0",
    )
    bug_v = next(v for v in rep.arms[0].verdicts if v.is_buggy)
    assert bug_v.turns_used == 3
    assert bug_v.status == "convict"

    with pytest.raises(ValueError, match="Unsupported differential prompt_version"):
        run_differential_auditor(
            clean,
            contract,
            ScriptedModelClient([stop_r]),
            preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
            strict_isolation=False,
            prompt_version="v1.1",
        )


def test_cross_vendor_blindness_guards_all_error_inconclusive_and_asymmetric_errors() -> None:
    def _rep(prov: str, statuses: dict[str, str]) -> dict[str, Any]:
        return {
            "provider": prov,
            "model_name": prov,
            "bank_name": "b",
            "arms": [
                {
                    "arm_name": "H08",
                    "error_count": sum(1 for s in statuses.values() if s == "error"),
                    "verdicts": [
                        {
                            "pair_name": k,
                            "repo_name": k,
                            "is_buggy": True,
                            "status": v,
                            "discriminates_clean_twin": True if v == "convict" else None,
                        }
                        for k, v in statuses.items()
                    ],
                }
            ],
        }

    # 1. All-error must return 0.0, NEVER 1.0
    all_err = compute_cross_vendor_blindness(
        _rep("a", {"f1": "error", "f2": "error"}),
        _rep("b", {"f1": "error", "f2": "error"}),
    )["arms"]["H08"]
    assert all_err["valid_fault_count"] == 0
    assert all_err["observed_agreement"] == 0.0
    assert all_err["cohens_kappa"] == 0.0

    # 2. Inconclusive faults excluded from valid_fault_count, shared_misses, and kappa
    inconc = compute_cross_vendor_blindness(
        _rep("a", {"f1": "convict", "f2": "pass", "f3": "inconclusive"}),
        _rep("b", {"f1": "pass", "f2": "convict", "f3": "inconclusive"}),
    )["arms"]["H08"]
    assert inconc["valid_fault_count"] == 2
    assert inconc["shared_misses"] == []
    assert inconc["cohens_kappa_valid_only"] == pytest.approx(-1.0, abs=1e-4)

    # 3. Asymmetric error excluded from only_vendor_a
    asym = compute_cross_vendor_blindness(
        _rep("a", {"f1": "convict", "f2": "pass"}),
        _rep("b", {"f1": "error", "f2": "pass"}),
    )["arms"]["H08"]
    assert asym["only_vendor_a"] == []
    assert asym["vendor_b_error_faults"] == ["f1"]


def test_llm_judge_prioritizes_script_relpath_and_includes_seed_stability_tolerance(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "big_repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    filler = 'PAD = "unimported helper text"\n' * ((DEFAULT_SOURCE_BUNDLE_MAX_BYTES // 28) + 64)
    (repo / "a_aux_big.py").write_text(filler, encoding="utf-8")
    (repo / "run.py").write_text("# JUDGE_TARGET_SENTINEL\nprint(1)\n", encoding="utf-8")
    contract = ExperimentContract(
        name="big_judge",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary="Checks entrypoint.",
        primary_metric="score",
        seed_stability_tolerance=0.25,
    )
    client = ScriptedModelClient([json.dumps({"status": "pass", "reason": "ok"})])
    out = run_llm_judge(repo, contract, client, script_relpath="run.py", data_relpath="data.csv")
    assert out.status == VerdictStatus.PASS
    prompt = client.prompts[0][1]
    assert "JUDGE_TARGET_SENTINEL" in prompt
    assert '"seed_stability_tolerance": 0.25' in prompt


def test_hunters_reject_null_code_instead_of_noop_pass(tmp_path: Path) -> None:
    repo = tmp_path / "null_repo"
    repo.mkdir()
    (repo / "data.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (repo / "run.py").write_text(
        "import argparse, json\nfrom pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', required=True)\n"
        "ap.add_argument('--out', required=True)\n"
        "ap.add_argument('--seed', type=int, default=0)\n"
        "a = ap.parse_args()\n"
        "Path(a.out).write_text(json.dumps({'v': 1.0}))\n",
        encoding="utf-8",
    )
    contract = ExperimentContract(
        name="null_code",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary="Returns v.",
        primary_metric="v",
    )
    null_msg = json.dumps(
        {
            "action": "witness",
            "name": "bad_null",
            "failure_class": "formula_or_lag",
            "description": "Null code.",
            "code": None,
        }
    )
    stop_msg = json.dumps({"action": "stop", "reason": "done"})
    out = run_blackbox_hunter(
        repo,
        contract,
        ScriptedModelClient([null_msg, stop_msg]),
        max_turns=2,
        min_probes_before_stop=1,
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        require_target_execution=True,
        fail_loud_on_zero_valid_probes=True,
        prompt_version="v1.0",
    )
    assert out.status == VerdictStatus.ERROR
    assert len(out.executed_verdicts) == 0

    # Also test confirm stage rejecting "code": null
    conv_msg = json.dumps(
        {
            "action": "witness",
            "name": "s1",
            "failure_class": "formula_or_lag",
            "description": "Hit.",
            "code": (
                "import json, os, subprocess, sys, tempfile\nfrom pathlib import Path\n"
                "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
                "with tempfile.TemporaryDirectory() as od:\n"
                "    op = Path(od) / 'o.json'\n"
                "    subprocess.run([sys.executable, '-I', str(td / 'run.py'), "
                "'--data', str(td / 'data.csv'), '--out', str(op), '--seed', '0'], check=True)\n"
                "print(json.dumps({'err': 1.0}))\nsys.exit(42)\n"
            ),
        }
    )
    out_c = run_h08_confirm_h10(
        repo,
        contract,
        ScriptedModelClient([conv_msg, null_msg, null_msg]),
        preferred_backend=IsolationMode.SUBPROCESS_CLEAN,
        strict_isolation=False,
        prompt_version="v1.0",
    )
    assert out_c.status == VerdictStatus.ERROR
    assert any("non-empty string" in h for h in out_c.history)


def test_verifier_rejects_nan_and_v10_release_blindspots(tmp_path: Path) -> None:
    vbd = _load_verifier_module()
    root = tmp_path / "syn"
    vbd._build_clean_synthetic_workspace(root)
    assert (
        vbd.verify_all(
            root=root,
            results_dir=Path("results/round_3"),
            cross_vendor_dir=Path("results/round_3/cross_vendor"),
            report_path=Path("docs/reports/round3-report.html"),
        )
        == []
    )
    # 1. NaN in HTML composite + rival mean + JSON string NaN
    sc = root / "docs/scorecard/blindtrial-adversarial-scorecard.html"
    sc.write_text(
        sc.read_text(encoding="utf-8")
        .replace('data-kpi-composite="8.08"', 'data-kpi-composite="NaN"')
        .replace('data-rival-mean="8.00"', 'data-rival-mean="NaN"', 1),
        encoding="utf-8",
    )
    chk = root / "results/round_3/checking18.json"
    doc = json.loads(chk.read_text(encoding="utf-8"))
    doc["arms"][0]["sum_verdict_wall_seconds"] = "NaN"
    chk.write_text(json.dumps(doc), encoding="utf-8")
    f_ids = {
        f.check_id
        for f in vbd.verify_all(
            root=root,
            results_dir=Path("results/round_3"),
            cross_vendor_dir=Path("results/round_3/cross_vendor"),
            report_path=Path("docs/reports/round3-report.html"),
        )
    }
    assert {"composite_math", "rival_matrix_sync", "json_non_finite", "json_wall_additivity"} <= (
        f_ids
    )

    # 2. Release gate scans tools/ and tests/ for secrets and workstation paths
    (root / "tools").mkdir(exist_ok=True)
    (root / "tests").mkdir(exist_ok=True)
    fake_tok = "sk-" + "proj-" + "SyntheticAuditToken01234567890"
    (root / "tools" / "leak.py").write_text(f'K = "{fake_tok}"\n', encoding="utf-8")
    (root / "tests" / "test_p.py").write_text(
        'P = "/home/' + 'matzua/private"\n', encoding="utf-8"
    )
    rel_findings: list[Any] = []
    vbd._check_release_gate(root, True, "0.5.0", rel_findings)
    rel_files = {f.file for f in rel_findings if f.check_id == "release_hygiene"}
    assert {"tools/leak.py", "tests/test_p.py"} <= rel_files
    assert math.isfinite(1.0)
