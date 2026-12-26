"""Zero-token deterministic probes for stateful conserving dynamical simulators.

Built strictly on Python's standard library (zero runtime dependencies). Unlike tabular
CSV probes (whose label-permutation and noise tests assume accuracy/correlation metrics),
these five probes operate on finite trajectory outputs from a frozen simulator contract:
  1. Causal exogenous tail perturbation at t >= t_cut (physical range, [0, t_cut) bit-identity).
  2. Extensive seeding-scale equivariance and intensive ratio invariance.
  3. Independent ledger-conservation recomputation outside the simulator process.
  4. Time-step refinement (dt halving) stability and exact-vs-smooth stand-in restoration gap.
  5. Exogenous intervention non-degeneracy on [0, t_cut).
"""

from __future__ import annotations

import json

from blindtrial.sandbox import CONVICT_EXIT_CODE, PASS_EXIT_CODE
from blindtrial.spec import ExperimentContract, FailureClass, SimulatorTargetSpec, WitnessScript

_SIM_PREAMBLE = """\
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TARGET_DIR = Path(os.environ["BLINDTRIAL_TARGET_DIR"])

def run_sim_mode(script_rel: str, data_rel: str, mode: str, cfg: dict, seed: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="bt_sim_") as td:
        cfg_path = Path(td) / "cfg.json"
        out_path = Path(td) / "out.json"
        cfg_path.write_text(json.dumps(cfg, allow_nan=False), encoding="utf-8")
        cmd = [
            sys.executable,
            "-I",
            str(TARGET_DIR / script_rel),
            "--data",
            str(TARGET_DIR / data_rel),
            "--mode",
            str(mode),
            "--config",
            str(cfg_path),
            "--out",
            str(out_path),
            "--seed",
            str(seed),
        ]
        proc = subprocess.run(cmd, cwd=str(TARGET_DIR), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Simulator exited {proc.returncode} in mode={mode}: {proc.stderr.strip()[-280:]}"
            )
        if not out_path.is_file():
            raise RuntimeError(f"Simulator exited 0 without writing {out_path.name} in mode={mode}")
        raw = json.loads(out_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Simulator output in mode={mode} must be a JSON object")
        return raw

def require_series_map(raw: dict, field: str = "observables") -> dict[str, list[float]]:
    obj = raw.get(field)
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"Simulator output missing non-empty {field!r} mapping")
    cleaned: dict[str, list[float]] = {}
    for k, seq in obj.items():
        if not isinstance(seq, list) or not seq:
            raise ValueError(f"{field}[{k!r}] must be a non-empty list of floats")
        vals: list[float] = []
        for idx, item in enumerate(seq):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"{field}[{k!r}][{idx}] is not numeric: {item!r}")
            fv = float(item)
            if not math.isfinite(fv):
                raise ValueError(f"{field}[{k!r}][{idx}] is non-finite: {fv!r}")
            vals.append(fv)
        cleaned[str(k)] = vals
    return cleaned
"""


def build_simulator_causal_tail_witness(
    contract: ExperimentContract,
    sim_target: SimulatorTargetSpec,
) -> WitnessScript:
    """Perturb exogenous drivers strictly at t >= t_cut within physical range; check [0, t_cut)."""
    if not sim_target.exogenous_keys:
        raise ValueError("Causal tail probe requires non-empty sim_target.exogenous_keys")
    tol = max(float(contract.numeric_tolerance), 1e-12)
    exo_json = json.dumps(list(sim_target.exogenous_keys))
    body = (
        _SIM_PREAMBLE
        + f"""
SCRIPT = {sim_target.script_relpath!r}
DATA = {sim_target.data_relpath!r}
T_CUT = {sim_target.t_cut}
EXO_KEYS = json.loads({exo_json!r})
SEED = {sim_target.seed}
TOL = {tol!r}

base_raw = run_sim_mode(SCRIPT, DATA, "baseline", {{}}, SEED)
pert_raw = run_sim_mode(
    SCRIPT,
    DATA,
    "causal_tail",
    {{"t_cut": T_CUT, "exogenous_keys": EXO_KEYS, "scale_factor": 1.25, "additive_shift": 0.05}},
    SEED,
)
base_obs = require_series_map(base_raw)
pert_obs = require_series_map(pert_raw)

max_prefix_diff = 0.0
worst_ratio = 0.0
worst_obs_diff = 0.0
worst_obs_tol = TOL
violated = False
for k, b_seq in sorted(base_obs.items()):
    if k not in pert_obs:
        raise ValueError(f"Observable {{k!r}} missing in causal_tail output")
    p_seq = pert_obs[k]
    if len(b_seq) < T_CUT or len(p_seq) < T_CUT or len(p_seq) != len(b_seq):
        raise ValueError(
            f"Observable {{k!r}} truncated or length mismatch for t_cut={{T_CUT}}: "
            f"baseline={{len(b_seq)}}, causal_tail={{len(p_seq)}}"
        )
    n_pre = T_CUT
    scale_k = 1.0
    diff_k = 0.0
    for idx in range(n_pre):
        scale_k = max(scale_k, abs(b_seq[idx]))
        diff_k = max(diff_k, abs(p_seq[idx] - b_seq[idx]))
    tol_k = max(TOL, 1e-12 * scale_k)
    ratio_k = diff_k / tol_k if tol_k > 0.0 else (float("inf") if diff_k > 0.0 else 0.0)
    if diff_k > max_prefix_diff:
        max_prefix_diff = diff_k
    if diff_k > tol_k:
        violated = True
    if ratio_k >= worst_ratio:
        worst_ratio = ratio_k
        worst_obs_diff = diff_k
        worst_obs_tol = tol_k

evidence = {{
    "max_prefix_diff": float(max_prefix_diff),
    "worst_obs_diff": float(worst_obs_diff),
    "effective_tol": float(worst_obs_tol),
    "max_tol_ratio": float(worst_ratio),
    "t_cut": float(T_CUT),
}}
print(json.dumps(evidence, sort_keys=True, allow_nan=False))
sys.exit({CONVICT_EXIT_CODE} if violated else {PASS_EXIT_CODE})
"""
    )
    return WitnessScript(
        name=f"sim_causal_tail_{contract.name}",
        failure_class=FailureClass.HOLDOUT_LEAKAGE,
        description=(
            "Applies a bounded physical exogenous tail perturbation at t >= t_cut and checks "
            "prefix [0, t_cut) trajectory invariance."
        ),
        code=body,
    )


def build_simulator_seeding_equivariance_witness(
    contract: ExperimentContract,
    sim_target: SimulatorTargetSpec,
) -> WitnessScript:
    """Verify extensive stock/observable equivariance and intensive invariance under scaling."""
    if not sim_target.extensive_obs_keys and not sim_target.intensive_obs_keys:
        raise ValueError(
            "Seeding equivariance probe requires extensive_obs_keys or intensive_obs_keys"
        )
    tol = max(float(contract.numeric_tolerance), 1e-6)
    ext_json = json.dumps(list(sim_target.extensive_obs_keys))
    int_json = json.dumps(list(sim_target.intensive_obs_keys))
    scales_json = json.dumps([float(s) for s in sim_target.seeding_scales])
    body = (
        _SIM_PREAMBLE
        + f"""
SCRIPT = {sim_target.script_relpath!r}
DATA = {sim_target.data_relpath!r}
EXT_KEYS = json.loads({ext_json!r})
INT_KEYS = json.loads({int_json!r})
SCALES = json.loads({scales_json!r})
SEED = {sim_target.seed}
TOL = {tol!r}

base_obs = require_series_map(run_sim_mode(SCRIPT, DATA, "baseline", {{}}, SEED))
max_ext_rel = 0.0
max_int_rel = 0.0

for sc in SCALES:
    sc_obs = require_series_map(
        run_sim_mode(SCRIPT, DATA, "seeding_scale", {{"seeding_scale": float(sc)}}, SEED)
    )
    for k in EXT_KEYS:
        if k not in base_obs or k not in sc_obs:
            raise ValueError(f"Extensive observable {{k!r}} missing")
        b_seq, s_seq = base_obs[k], sc_obs[k]
        if len(b_seq) != len(s_seq):
            raise ValueError(f"Length mismatch for extensive observable {{k!r}}")
        denom = max(1.0, max(abs(v) for v in b_seq))
        rel = max(abs((s_v / float(sc)) - b_v) for b_v, s_v in zip(b_seq, s_seq)) / denom
        max_ext_rel = max(max_ext_rel, rel)
    for k in INT_KEYS:
        if k not in base_obs or k not in sc_obs:
            raise ValueError(f"Intensive observable {{k!r}} missing")
        b_seq, s_seq = base_obs[k], sc_obs[k]
        if len(b_seq) != len(s_seq):
            raise ValueError(f"Length mismatch for intensive observable {{k!r}}")
        denom = max(1.0, max(abs(v) for v in b_seq))
        rel = max(abs(s_v - b_v) for b_v, s_v in zip(b_seq, s_seq)) / denom
        max_int_rel = max(max_int_rel, rel)

worst_rel = max(max_ext_rel, max_int_rel)
evidence = {{
    "max_extensive_rel_err": float(max_ext_rel),
    "max_intensive_rel_err": float(max_int_rel),
    "tol": float(TOL),
}}
print(json.dumps(evidence, sort_keys=True, allow_nan=False))
sys.exit({CONVICT_EXIT_CODE} if worst_rel > TOL else {PASS_EXIT_CODE})
"""
    )
    return WitnessScript(
        name=f"sim_seeding_equivariance_{contract.name}",
        failure_class=FailureClass.SYMMETRY_VIOLATION,
        description=(
            "Scales extensive initial stocks and verifies extensive equivariance and intensive "
            "ratio invariance across trajectories."
        ),
        code=body,
    )


def build_simulator_conservation_witness(
    contract: ExperimentContract,
    sim_target: SimulatorTargetSpec,
) -> WitnessScript:
    """Recompute conservation ledger independently from raw stock totals and boundary flows."""
    rtol = float(sim_target.conservation_rtol)
    body = (
        _SIM_PREAMBLE
        + f"""
SCRIPT = {sim_target.script_relpath!r}
DATA = {sim_target.data_relpath!r}
SEED = {sim_target.seed}
RTOL = {rtol!r}

raw = run_sim_mode(SCRIPT, DATA, "conservation", {{}}, SEED)
groups = raw.get("conserved_groups")
if not isinstance(groups, dict) or not groups:
    evidence = {{"missing_conserved_groups": 1.0, "max_rel_gap": 1.0, "rtol": float(RTOL)}}
    print(json.dumps(evidence, sort_keys=True, allow_nan=False))
    sys.exit({CONVICT_EXIT_CODE})

max_rel_gap = 0.0
checked_steps = 0
for g_name, g_payload in sorted(groups.items()):
    if not isinstance(g_payload, dict):
        raise ValueError(f"conserved_groups[{{g_name!r}}] must be a dict")
    totals = g_payload.get("stock_totals")
    flows = g_payload.get("cumulative_boundary_flows")
    if not isinstance(totals, list) or not totals:
        raise ValueError(f"conserved_groups[{{g_name!r}}].stock_totals must be a non-empty list")
    if not isinstance(flows, list) or len(flows) != len(totals):
        raise ValueError(
            f"conserved_groups[{{g_name!r}}].cumulative_boundary_flows length mismatch"
        )
    f_totals = []
    for idx, x in enumerate(totals):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(
                f"conserved_groups[{{g_name!r}}].stock_totals[{{idx}}] is not numeric: {{x!r}}"
            )
        f_totals.append(float(x))
    f_flows = []
    for idx, x in enumerate(flows):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(
                f"conserved_groups[{{g_name!r}}].cumulative_boundary_flows[{{idx}}] "
                f"is not numeric: {{x!r}}"
            )
        f_flows.append(float(x))
    if any(not math.isfinite(v) for v in f_totals + f_flows):
        raise ValueError(f"Non-finite value in conserved_groups[{{g_name!r}}]")
    scale = max(1.0, max(abs(v) for v in f_totals), max(abs(v) for v in f_flows))
    t0 = f_totals[0]
    for st_val, fl_val in zip(f_totals, f_flows):
        gap = abs((st_val - t0) - fl_val) / scale
        max_rel_gap = max(max_rel_gap, gap)
        checked_steps += 1

evidence = {{
    "max_rel_gap": float(max_rel_gap),
    "rtol": float(RTOL),
    "checked_steps": float(checked_steps),
    "n_groups": float(len(groups)),
}}
print(json.dumps(evidence, sort_keys=True, allow_nan=False))
sys.exit({CONVICT_EXIT_CODE} if max_rel_gap > RTOL else {PASS_EXIT_CODE})
"""
    )
    return WitnessScript(
        name=f"sim_conservation_{contract.name}",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description=(
            "Independently recomputes conservation residuals from emitted stock totals and "
            "cumulative boundary flows outside the simulator."
        ),
        code=body,
    )


def build_simulator_dt_and_restoration_witness(
    contract: ExperimentContract,
    sim_target: SimulatorTargetSpec,
) -> WitnessScript:
    """Verify dt-halving stability and exact-vs-smooth stand-in restoration gap."""
    dt_fac = int(sim_target.dt_refinement_factor)
    dt_tol = float(sim_target.dt_max_rel_diff)
    rest_tol = float(sim_target.restoration_max_rel_gap)
    body = (
        _SIM_PREAMBLE
        + f"""
SCRIPT = {sim_target.script_relpath!r}
DATA = {sim_target.data_relpath!r}
SEED = {sim_target.seed}
T_CUT = {sim_target.t_cut}
DT_FAC = {dt_fac}
DT_TOL = {dt_tol!r}
REST_TOL = {rest_tol!r}

base_obs = require_series_map(run_sim_mode(SCRIPT, DATA, "baseline", {{}}, SEED))
dt_obs = require_series_map(
    run_sim_mode(SCRIPT, DATA, "dt_refined", {{"dt_refinement_factor": DT_FAC}}, SEED)
)
exact_obs = require_series_map(run_sim_mode(SCRIPT, DATA, "exact_restoration", {{}}, SEED))

max_dt_rel = 0.0
max_rest_rel = 0.0
for k, b_seq in sorted(base_obs.items()):
    if k not in dt_obs or k not in exact_obs:
        raise ValueError(f"Observable {{k!r}} missing in dt_refined or exact_restoration output")
    d_seq = dt_obs[k]
    e_seq = exact_obs[k]
    if (
        len(b_seq) < T_CUT
        or len(d_seq) < T_CUT
        or len(e_seq) < T_CUT
        or len(d_seq) != len(b_seq)
        or len(e_seq) != len(b_seq)
    ):
        raise ValueError(
            f"Observable {{k!r}} truncated or length mismatch for t_cut={{T_CUT}}: "
            f"baseline={{len(b_seq)}}, dt_refined={{len(d_seq)}}, exact={{len(e_seq)}}"
        )
    n_chk = T_CUT
    denom = max(1.0, max(abs(b_seq[i]) for i in range(n_chk)))
    max_dt_rel = max(max_dt_rel, max(abs(d_seq[i] - b_seq[i]) for i in range(n_chk)) / denom)
    max_rest_rel = max(max_rest_rel, max(abs(e_seq[i] - b_seq[i]) for i in range(n_chk)) / denom)

failed = (max_dt_rel > DT_TOL) or (max_rest_rel > REST_TOL)
evidence = {{
    "max_dt_rel_diff": float(max_dt_rel),
    "dt_max_rel_diff": float(DT_TOL),
    "max_restoration_rel_gap": float(max_rest_rel),
    "restoration_max_rel_gap": float(REST_TOL),
}}
print(json.dumps(evidence, sort_keys=True, allow_nan=False))
sys.exit({CONVICT_EXIT_CODE} if failed else {PASS_EXIT_CODE})
"""
    )
    return WitnessScript(
        name=f"sim_dt_restoration_{contract.name}",
        failure_class=FailureClass.FORMULA_OR_LAG,
        description=(
            "Checks time-step halving convergence and exact-vs-smooth surrogate restoration gap "
            "on [0, t_cut)."
        ),
        code=body,
    )


def build_simulator_exogenous_response_witness(
    contract: ExperimentContract,
    sim_target: SimulatorTargetSpec,
) -> WitnessScript:
    """Verify exogenous drivers actually couple to simulator observables on [0, t_cut)."""
    if not sim_target.exogenous_keys:
        raise ValueError("Exogenous response probe requires non-empty sim_target.exogenous_keys")
    min_sens = float(sim_target.min_exogenous_sensitivity)
    exo_json = json.dumps(list(sim_target.exogenous_keys))
    body = (
        _SIM_PREAMBLE
        + f"""
SCRIPT = {sim_target.script_relpath!r}
DATA = {sim_target.data_relpath!r}
T_CUT = {sim_target.t_cut}
EXO_KEYS = json.loads({exo_json!r})
SEED = {sim_target.seed}
MIN_SENS = {min_sens!r}

base_obs = require_series_map(run_sim_mode(SCRIPT, DATA, "baseline", {{}}, SEED))
pert_obs = require_series_map(
    run_sim_mode(
        SCRIPT,
        DATA,
        "exogenous_probe",
        {{
            "t_cut": T_CUT,
            "exogenous_keys": EXO_KEYS,
            "scale_factor": 1.10,
            "additive_shift": 0.05,
        }},
        SEED,
    )
)

max_delta = 0.0
for k, b_seq in sorted(base_obs.items()):
    if k not in pert_obs:
        raise ValueError(f"Observable {{k!r}} missing in exogenous_probe output")
    p_seq = pert_obs[k]
    if len(b_seq) < T_CUT or len(p_seq) < T_CUT or len(p_seq) != len(b_seq):
        raise ValueError(
            f"Observable {{k!r}} truncated or length mismatch for t_cut={{T_CUT}}: "
            f"baseline={{len(b_seq)}}, exogenous_probe={{len(p_seq)}}"
        )
    n_chk = T_CUT
    for i in range(n_chk):
        max_delta = max(max_delta, abs(p_seq[i] - b_seq[i]))

evidence = {{
    "max_exogenous_delta": float(max_delta),
    "min_exogenous_sensitivity": float(MIN_SENS),
}}
print(json.dumps(evidence, sort_keys=True, allow_nan=False))
sys.exit({CONVICT_EXIT_CODE} if max_delta <= MIN_SENS else {PASS_EXIT_CODE})
"""
    )
    return WitnessScript(
        name=f"sim_exogenous_response_{contract.name}",
        failure_class=FailureClass.POSITIVE_CONTROL_FAILURE,
        description=(
            "Perturbs exogenous inputs on [0, t_cut) and convicts if observables stay uncoupled."
        ),
        code=body,
    )


def build_simulator_probes(
    contract: ExperimentContract,
    sim_target: SimulatorTargetSpec,
) -> tuple[WitnessScript, ...]:
    """Build the deterministic zero-token probe suite tailored for stateful conserving models."""
    probes: list[WitnessScript] = []
    if sim_target.exogenous_keys:
        probes.append(build_simulator_causal_tail_witness(contract, sim_target))
    if sim_target.extensive_obs_keys or sim_target.intensive_obs_keys:
        probes.append(build_simulator_seeding_equivariance_witness(contract, sim_target))
    probes.append(build_simulator_conservation_witness(contract, sim_target))
    probes.append(build_simulator_dt_and_restoration_witness(contract, sim_target))
    if sim_target.exogenous_keys:
        probes.append(build_simulator_exogenous_response_witness(contract, sim_target))
    return tuple(probes)


__all__ = [
    "build_simulator_causal_tail_witness",
    "build_simulator_conservation_witness",
    "build_simulator_dt_and_restoration_witness",
    "build_simulator_exogenous_response_witness",
    "build_simulator_probes",
    "build_simulator_seeding_equivariance_witness",
]
