"""Tests for SimulatorTargetSpec, run_isolated_python_task, and the 5 SimulatorProbes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from blindtrial.sandbox import (
    IsolationMode,
    probe_backend,
    run_isolated_python_task,
    verify_witness,
)
from blindtrial.simulator_probes import (
    build_simulator_causal_tail_witness,
    build_simulator_conservation_witness,
    build_simulator_dt_and_restoration_witness,
    build_simulator_exogenous_response_witness,
    build_simulator_probes,
    build_simulator_seeding_equivariance_witness,
)
from blindtrial.spec import (
    DomainKind,
    ExperimentContract,
    FailureClass,
    SimulatorTargetSpec,
    VerdictStatus,
)


def _contract() -> ExperimentContract:
    return ExperimentContract(
        name="two_stock_sim",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary="Conserving two-stock dynamical simulator with exogenous inflow.",
        primary_metric="nrmse",
        is_time_series=True,
        numeric_tolerance=1e-9,
        timeout_seconds=30.0,
    )


def _sim_spec() -> SimulatorTargetSpec:
    return SimulatorTargetSpec(
        script_relpath="run_sim.py",
        data_relpath="building_data.json",
        t_cut=6,
        exogenous_keys=("u",),
        extensive_obs_keys=("stock_a",),
        intensive_obs_keys=("share_a",),
        seeding_scales=(0.5, 2.0),
        dt_refinement_factor=2,
        conservation_rtol=1e-9,
        restoration_max_rel_gap=0.05,
        dt_max_rel_diff=0.15,
        min_exogenous_sensitivity=1e-9,
        seed=0,
        timeout_seconds=30.0,
    )


def _write_sim_repo(repo: Path, *, fault: str = "clean") -> None:
    repo.mkdir(parents=True, exist_ok=True)
    data = {"u": [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28], "dt": 0.1}
    (repo / "building_data.json").write_text(json.dumps(data), encoding="utf-8")

    sim_script = f'''\
import argparse
import json
import math
from pathlib import Path

FAULT = {fault!r}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    raw = json.loads(Path(args.data).read_text(encoding="utf-8"))
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    u = [float(x) for x in raw["u"]]
    dt = float(raw["dt"])
    scale = 1.0
    n_sub = 1
    exact_mode = False

    if args.mode == "causal_tail":
        t_cut = int(cfg["t_cut"])
        sf = float(cfg.get("scale_factor", 1.25))
        sh = float(cfg.get("additive_shift", 0.05))
        for i in range(t_cut, len(u)):
            u[i] = u[i] * sf + sh
    elif args.mode == "exogenous_probe":
        t_cut = int(cfg["t_cut"])
        sf = float(cfg.get("scale_factor", 1.10))
        sh = float(cfg.get("additive_shift", 0.05))
        for i in range(min(t_cut, len(u))):
            u[i] = u[i] * sf + sh
    elif args.mode == "seeding_scale":
        scale = float(cfg["seeding_scale"])
    elif args.mode == "dt_refined":
        n_sub = int(cfg.get("dt_refinement_factor", 2))
    elif args.mode == "exact_restoration":
        exact_mode = True

    a = 10.0 * scale
    b = 5.0 * scale
    cum_boundary = 0.0
    stock_a_out: list[float] = []
    share_a_out: list[float] = []
    totals: list[float] = [a + b]
    cum_flows: list[float] = [0.0]

    tail_mean = sum(u) / len(u)
    sub_dt = dt / float(n_sub)
    for t_idx, u_t in enumerate(u):
        eff_u = u_t
        if FAULT == "causal_tail_leak":
            eff_u = u_t + 0.25 * tail_mean
        elif FAULT == "uncoupled_exogenous":
            eff_u = 0.15

        for _ in range(n_sub):
            # Extensive boundary inflow scales cleanly with scale unless fault == bad_seeding
            inflow_scale = 1.0 if FAULT == "bad_seeding" else scale
            boundary_in = 0.2 * eff_u * sub_dt * inflow_scale
            # Smooth vs exact transition
            if exact_mode and FAULT == "restoration_gap":
                transfer = 0.8 * a * sub_dt
            else:
                transfer = 0.1 * a * sub_dt
            a = a + boundary_in - transfer
            b = b + transfer
            if FAULT == "conservation_leak":
                b = b + 0.01 * sub_dt
            cum_boundary += boundary_in

        stock_a_out.append(a)
        share_a_out.append(a / max(1e-12, a + b))
        totals.append(a + b)
        cum_flows.append(cum_boundary)

    payload = {{
        "observables": {{"stock_a": stock_a_out, "share_a": share_a_out}},
        "conserved_groups": {{
            "total_mass": {{
                "stock_totals": totals,
                "cumulative_boundary_flows": cum_flows,
            }}
        }},
    }}
    Path(args.out).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")

if __name__ == "__main__":
    main()
'''
    (repo / "run_sim.py").write_text(sim_script, encoding="utf-8")


def _isolation_kwargs() -> dict[str, object]:
    if probe_backend(IsolationMode.BWRAP):
        return {"preferred_backend": IsolationMode.BWRAP, "strict_isolation": True}
    return {"preferred_backend": IsolationMode.SUBPROCESS_CLEAN, "strict_isolation": False}


def test_simulator_target_spec_validation() -> None:
    spec = _sim_spec()
    assert len(spec.content_hash()) == 64

    with pytest.raises(ValueError, match="t_cut"):
        SimulatorTargetSpec(t_cut=0)
    with pytest.raises(ValueError, match="seeding_scales"):
        SimulatorTargetSpec(seeding_scales=(1.0,))
    with pytest.raises(ValueError, match="conservation_rtol"):
        SimulatorTargetSpec(conservation_rtol=float("nan"))
    with pytest.raises(ValueError, match="dt_refinement_factor"):
        SimulatorTargetSpec(dt_refinement_factor=1)
    with pytest.raises(ValueError, match="memory_mb"):
        SimulatorTargetSpec(memory_mb=64)


def test_clean_conserving_simulator_passes_all_five_probes(tmp_path: Path) -> None:
    repo = tmp_path / "clean_sim"
    _write_sim_repo(repo, fault="clean")
    probes = build_simulator_probes(_contract(), _sim_spec())
    assert len(probes) == 5

    kw = _isolation_kwargs()
    for probe in probes:
        verdict = verify_witness(
            repo,
            probe,
            preferred_backend=kw["preferred_backend"],  # type: ignore[arg-type]
            strict_isolation=kw["strict_isolation"],  # type: ignore[arg-type]
            timeout_seconds=30.0,
            double_replay=True,
        )
        assert verdict.status == VerdictStatus.PASS, f"{probe.name}: {verdict.detail}"
        assert verdict.reproducible_double_replay is True


@pytest.mark.parametrize(
    ("fault", "builder", "expected_class"),
    [
        ("causal_tail_leak", build_simulator_causal_tail_witness, FailureClass.HOLDOUT_LEAKAGE),
        (
            "bad_seeding",
            build_simulator_seeding_equivariance_witness,
            FailureClass.SYMMETRY_VIOLATION,
        ),
        (
            "conservation_leak",
            build_simulator_conservation_witness,
            FailureClass.IDENTITY_VIOLATION,
        ),
        (
            "restoration_gap",
            build_simulator_dt_and_restoration_witness,
            FailureClass.FORMULA_OR_LAG,
        ),
        (
            "uncoupled_exogenous",
            build_simulator_exogenous_response_witness,
            FailureClass.POSITIVE_CONTROL_FAILURE,
        ),
    ],
)
def test_each_planted_simulator_fault_is_convicted(
    tmp_path: Path,
    fault: str,
    builder: object,
    expected_class: FailureClass,
) -> None:
    repo = tmp_path / f"fault_{fault}"
    _write_sim_repo(repo, fault=fault)
    probe = builder(_contract(), _sim_spec())  # type: ignore[operator]
    assert probe.failure_class == expected_class

    kw = _isolation_kwargs()
    verdict = verify_witness(
        repo,
        probe,
        preferred_backend=kw["preferred_backend"],  # type: ignore[arg-type]
        strict_isolation=kw["strict_isolation"],  # type: ignore[arg-type]
        timeout_seconds=30.0,
        double_replay=True,
    )
    assert verdict.status == VerdictStatus.CONVICT, f"{fault}: {verdict.detail}"
    assert verdict.reproducible_double_replay is True
    assert verdict.metrics


def test_run_isolated_python_task_enforces_split_isolation_and_timeout(tmp_path: Path) -> None:
    building_dir = tmp_path / "building_only"
    building_dir.mkdir()
    (building_dir / "split.json").write_text('{"t_build": 6}', encoding="utf-8")

    secret_locked = tmp_path / "locked_holdout.json"
    secret_locked.write_text('{"secret": 999}', encoding="utf-8")

    io_dir = tmp_path / "io"
    io_dir.mkdir()

    task_script = tmp_path / "worker.py"
    task_script.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "data = json.loads(Path('/work/building/split.json').read_text(encoding='utf-8'))\n"
        f"locked_visible = Path({str(secret_locked)!r}).exists()\n"
        "Path('/work/io/out.json').write_text(\n"
        "    json.dumps({'t_build': data['t_build'], 'locked_visible': locked_visible}),\n"
        "    encoding='utf-8',\n"
        ")\n",
        encoding="utf-8",
    )

    if probe_backend(IsolationMode.BWRAP):
        res = run_isolated_python_task(
            task_script,
            ro_mounts={"/work/building": building_dir},
            io_dir=io_dir,
            timeout_seconds=15.0,
            preferred_backend=IsolationMode.BWRAP,
            strict_isolation=True,
        )
        assert res.exit_code == 0, res.stderr
        assert res.timed_out is False
        out = json.loads((io_dir / "out.json").read_text(encoding="utf-8"))
        assert out["t_build"] == 6
        assert out["locked_visible"] is False

    hang_script = tmp_path / "hang.py"
    hang_script.write_text("import time\ntime.sleep(5.0)\n", encoding="utf-8")
    kw = _isolation_kwargs()
    res_to = run_isolated_python_task(
        hang_script,
        io_dir=io_dir,
        timeout_seconds=0.5,
        preferred_backend=kw["preferred_backend"],  # type: ignore[arg-type]
        strict_isolation=kw["strict_isolation"],  # type: ignore[arg-type]
    )
    assert res_to.timed_out is True
    assert res_to.exit_code == -1
