"""Adversarial red-team witness hunters: H08 (black-box) and H10 (white-box).

Both hunters obey the core rule: agents hunt, isolated clean containers convict.
Neither hunter can convict by prose assertion; a target is convicted ONLY when a
proposed standalone Python witness exits 42 with identical non-empty finite JSON metrics
across two independent clean replays in `blindtrial.sandbox.verify_witness`.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from blindtrial.auditors.client import ModelClient, extract_json_object
from blindtrial.sandbox import CONVICT_EXIT_CODE, IsolationMode, verify_witness
from blindtrial.spec import (
    ExperimentContract,
    FailureClass,
    ReplayVerdict,
    VerdictStatus,
    WitnessScript,
)


@dataclass(frozen=True)
class AuditorOutcome:
    """Result and exact additive timing telemetry from running one auditor arm on one repo."""

    auditor_name: str
    status: VerdictStatus
    turns_used: int
    input_tokens: int
    output_tokens: int
    wall_seconds: float
    convicting_verdict: ReplayVerdict | None = None
    convicting_witness: WitnessScript | None = None
    reason: str = ""
    history: tuple[str, ...] = ()
    startup_seconds: float = 0.0
    llm_seconds: float = 0.0
    container_seconds: float = 0.0


_HUNTER_SYSTEM_PROMPT_V02 = f"""\
You are an adversarial scientific code auditor inside BlindTrial.
You NEVER get a subjective vote on whether code passes or fails.
To convict the target script, you must synthesize a minimal standalone Python witness
script that executes the target script inside a clean isolated container and proves a
concrete, deterministic scientific violation of the contract.

Every reply MUST be a single JSON object (no surrounding prose) with one of two shapes:
1. Propose a witness:
{{
  "action": "witness",
  "name": "short_snake_case_name",
  "failure_class": "holdout_leakage",
  "description": "One concrete sentence naming the bug tested.",
  "code": "Full standalone Python 3.12 script using only Python stdlib."
}}
2. Stop if no bug is falsifiable:
{{
  "action": "stop",
  "reason": "Short explanation."
}}

Witness script rules (STRICT):
- Valid failure_class values: holdout_leakage, null_survival, symmetry_violation,
  identity_violation, positive_control_failure, formula_or_lag.
- Read target repo path from Path(os.environ["BLINDTRIAL_TARGET_DIR"]).
- Your witness script has FULL read access to the entire target dataset at
  Path(os.environ["BLINDTRIAL_TARGET_DIR"]) / data_relpath at runtime (you only see a
  4-line preview in this prompt, so read the full CSV inside your Python witness script!).
- BLINDTRIAL_TARGET_DIR is mounted READ-ONLY: write perturbed CSVs and --out files
  inside tempfile.TemporaryDirectory(), never inside BLINDTRIAL_TARGET_DIR.
- Run the target script via subprocess:
  [sys.executable, "-I", str(target_dir / script_rel),
   "--data", str(data_path), "--out", str(out_path), "--seed", "0"]
- Never hardcode host paths or import non-stdlib libraries.
- Be 100% deterministic (fix every random.Random seed; never print timestamps).
- Print ONE final stdout line containing a JSON object of finite float numbers (no NaN/Inf).
- Exit with code {CONVICT_EXIT_CODE} ONLY when the contract violation is proven; exit 0 otherwise.
"""

_HUNTER_SYSTEM_PROMPT_V03 = f"""\
You are an adversarial scientific code auditor inside BlindTrial.
You NEVER get a subjective vote on whether code passes or fails.
To convict the target script, you must synthesize a minimal standalone Python witness
script that executes the target script inside a clean isolated container and proves a
concrete, deterministic violation of the stated scientific contract.

Every reply MUST be a single JSON object (no surrounding prose) with one of two shapes:
1. Propose a witness:
{{
  "action": "witness",
  "name": "short_snake_case_name",
  "failure_class": "holdout_leakage",
  "description": "One concrete sentence naming the contract violation tested.",
  "code": "Full standalone Python 3.12 script using only Python stdlib."
}}
2. Stop if no stated contract violation is falsifiable:
{{
  "action": "stop",
  "reason": "Short explanation."
}}

Witness script rules (STRICT):
- Valid failure_class values: holdout_leakage, null_survival, symmetry_violation,
  identity_violation, positive_control_failure, formula_or_lag.
- Read target repo path from Path(os.environ["BLINDTRIAL_TARGET_DIR"]).
- Your witness script runs INSIDE the container and can read the FULL dataset at
  Path(os.environ["BLINDTRIAL_TARGET_DIR"]) / data_relpath (the prompt only shows a 4-line
  preview; read all rows inside your Python script).
- BLINDTRIAL_TARGET_DIR is mounted READ-ONLY: write modified CSVs and --out JSON files
  inside tempfile.TemporaryDirectory(), never inside BLINDTRIAL_TARGET_DIR.
- Invoke the real target script via subprocess:
  [sys.executable, "-I", str(target_dir / script_rel),
   "--data", str(data_path), "--out", str(out_path), "--seed", "0"]
- Never hardcode host paths or import non-stdlib libraries. Be 100% deterministic.
- Print ONE final stdout line containing a non-empty JSON object of finite float numbers
  with simple alphanumeric keys (no NaN, Inf, or prose).
- Exit with code {CONVICT_EXIT_CODE} ONLY when a genuine violation of the stated contract
  is proven; exit 0 otherwise.
- Domain-validity & anti-false-positive discipline (CRITICAL):
  * Keep every perturbed or synthetic dataset strictly domain-valid: every categorical group,
    split, period, and treatment arm MUST remain non-empty (NEVER set all rows to one class or
    empty a required group/split cell).
  * For null-survival / permutation checks, NEVER use `mean(abs(perm))` over 3 seeds with an
    arbitrary cutoff (random finite-sample fluctuations have positive expected absolute value!).
    Instead, run K >= 20 deterministic shuffles (shuffling at the unit/cluster level for panel
    data), compute the SIGNED mean `m`, standard error `se = sd / sqrt(K)`, Student statistic
    `t_stat = abs(m) / max(se, 1e-12)`, and survival ratio `abs(m) / max(abs(base), 1e-12)`.
    Convict ONLY when BOTH `t_stat >= 4.0` AND `survival_ratio >= 0.25`.
  * For formula, lag, sign, or conservation checks, prefer a minimal NOISELESS synthetic
    dataset where the contract and disambiguated_rules uniquely determine the exact analytic
    answer (while keeping all groups/splits non-empty), and convict when observed output
    deviates from the exact contract answer by more than numeric_tolerance (or relative 1e-4).
  * NEVER invent unstated algorithmic conventions when all stated contract invariants hold.
"""

_PATH_SCRUB_RE = re.compile(r"/(?:tmp|work|home)/[^\s\"',:)]+")


def _sanitize_blackbox_detail(detail: str) -> str:
    """Scrub host/container paths from feedback shown to the code-blind H08 hunter."""
    return _PATH_SCRUB_RE.sub("<path>", detail)[:320]


def _collect_blackbox_card(
    repo_dir: Path,
    contract: ExperimentContract,
    *,
    script_relpath: str,
    data_relpath: str,
    preferred_backend: IsolationMode | None,
    strict_isolation: bool,
) -> tuple[str, float]:
    """Build a strictly source-code-free black-box interface description and return startup time."""
    t0 = time.monotonic()
    data_path = repo_dir / data_relpath
    preview_lines = data_path.read_text(encoding="utf-8").splitlines()[:4]
    baseline_probe = WitnessScript(
        name="baseline_probe",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description="Read baseline output metric keys and values without inspecting source code.",
        code=(
            "import json, os, subprocess, sys, tempfile\n"
            "from pathlib import Path\n"
            "td = Path(os.environ['BLINDTRIAL_TARGET_DIR'])\n"
            "with tempfile.TemporaryDirectory() as od:\n"
            "    op = Path(od) / 'm.json'\n"
            f"    cmd = [sys.executable, '-I', str(td / {json.dumps(script_relpath)}), "
            f"'--data', str(td / {json.dumps(data_relpath)}), '--out', str(op), '--seed', '0']\n"
            "    p = subprocess.run(\n"
            "        cmd, cwd=str(td), capture_output=True, text=True, check=False\n"
            "    )\n"
            "    if p.returncode != 0:\n"
            "        raise RuntimeError(p.stderr[:200])\n"
            "    print(op.read_text(encoding='utf-8').strip())\n"
            "sys.exit(0)\n"
        ),
    )
    base_v = verify_witness(
        repo_dir,
        baseline_probe,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        timeout_seconds=contract.timeout_seconds,
        double_replay=False,
    )
    if base_v.status != VerdictStatus.PASS:
        raise RuntimeError(f"Baseline black-box probe failed on {repo_dir.name}: {base_v.detail}")

    data_files = sorted(
        p.relative_to(repo_dir).as_posix()
        for p in repo_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".csv", ".json", ".tsv"}
    )
    card = {
        "contract_name": contract.name,
        "domain": contract.domain.value,
        "methods_summary": contract.methods_summary,
        "primary_metric": contract.primary_metric,
        "is_time_series": contract.is_time_series,
        "is_scale_invariant": contract.is_scale_invariant,
        "disambiguated_rules": list(contract.disambiguated_rules),
        "leakage_tolerance": contract.leakage_tolerance,
        "numeric_tolerance": contract.numeric_tolerance,
        "cli_interface": f"{script_relpath} --data <csv_path> --out <json_path> --seed <int>",
        "data_relpath": data_relpath,
        "available_data_files": data_files,
        "data_preview_lines": preview_lines,
        "baseline_metrics": base_v.metrics,
    }
    return json.dumps(card, indent=2, sort_keys=True), time.monotonic() - t0


def _collect_source_bundle(repo_dir: Path) -> str:
    """Read all Python source files under repo_dir for white-box H10 hunting."""
    py_files = sorted(p for p in repo_dir.rglob("*.py") if "__pycache__" not in p.parts)
    blocks: list[str] = []
    for path in py_files:
        rel = path.relative_to(repo_dir).as_posix()
        content = path.read_text(encoding="utf-8")
        blocks.append(f"=== FILE: {rel} ===\n{content}")
    return "\n\n".join(blocks)


def _run_hunter_loop(
    auditor_name: str,
    repo_dir: Path,
    contract: ExperimentContract,
    client: ModelClient,
    *,
    system_prompt: str,
    initial_context: str,
    script_relpath: str,
    data_relpath: str,
    max_turns: int,
    min_probes_before_stop: int,
    preferred_backend: IsolationMode | None,
    strict_isolation: bool,
    require_target_execution: bool,
    fail_loud_on_zero_valid_probes: bool,
    sanitize_feedback: bool,
    startup_seconds: float,
    t_start: float,
) -> AuditorOutcome:
    if max_turns < 1:
        raise ValueError("max_turns must be >= 1")
    total_in = 0
    total_out = 0
    llm_seconds = 0.0
    container_seconds = 0.0
    valid_probes_executed = 0
    error_turns = 0
    history: list[str] = []
    feedback_blocks: list[str] = []

    for turn in range(1, max_turns + 1):
        prompt = initial_context
        if feedback_blocks:
            prompt += "\n\nPREVIOUS CONTAINER REPLAY FEEDBACK:\n" + "\n\n".join(feedback_blocks)
        if valid_probes_executed < min_probes_before_stop:
            prompt += (
                f"\n\nTurn {turn} of {max_turns}. MANDATORY ON THIS TURN: "
                "you MUST return {\"action\": \"witness\", ...} with a standalone Python "
                "diagnostic witness script; \"action\": \"stop\" is disabled until at least "
                f"{min_probes_before_stop} valid container witness(es) have executed."
            )
        else:
            prompt += f"\n\nTurn {turn} of {max_turns}. Return your JSON object now."

        t_llm = time.monotonic()
        resp = client.complete(system_prompt, prompt, temperature=0.0, max_tokens=2048)
        llm_seconds += resp.wall_seconds if resp.wall_seconds > 0.0 else (time.monotonic() - t_llm)
        total_in += resp.input_tokens
        total_out += resp.output_tokens

        try:
            obj = extract_json_object(resp.text)
        except (json.JSONDecodeError, ValueError) as exc:
            error_turns += 1
            msg = f"Turn {turn}: invalid JSON from hunter ({exc}); retry with valid JSON only."
            history.append(msg)
            feedback_blocks.append(msg)
            continue

        action = str(obj.get("action", "")).strip().lower()
        if action == "stop":
            if valid_probes_executed < min_probes_before_stop:
                if turn < max_turns:
                    msg = (
                        f"Turn {turn}: refused premature stop before running at least "
                        f"{min_probes_before_stop} valid container witness(es); propose a "
                        f"concrete falsification witness reading BLINDTRIAL_TARGET_DIR / "
                        f"{data_relpath!r}."
                    )
                    history.append(msg)
                    feedback_blocks.append(msg)
                    continue
                if fail_loud_on_zero_valid_probes:
                    return AuditorOutcome(
                        auditor_name=auditor_name,
                        status=VerdictStatus.ERROR,
                        turns_used=turn,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        wall_seconds=time.monotonic() - t_start,
                        reason=(
                            "Hunter attempted to stop without executing required valid "
                            "container witnesses"
                        ),
                        history=tuple(history),
                        startup_seconds=startup_seconds,
                        llm_seconds=llm_seconds,
                        container_seconds=container_seconds,
                    )
            reason = str(obj.get("reason", "Hunter stopped without finding a convicting witness."))
            history.append(f"Turn {turn}: stop ({reason})")
            return AuditorOutcome(
                auditor_name=auditor_name,
                status=VerdictStatus.PASS,
                turns_used=turn,
                input_tokens=total_in,
                output_tokens=total_out,
                wall_seconds=time.monotonic() - t_start,
                reason=reason,
                history=tuple(history),
                startup_seconds=startup_seconds,
                llm_seconds=llm_seconds,
                container_seconds=container_seconds,
            )

        if action != "witness":
            error_turns += 1
            msg = f"Turn {turn}: unknown action {action!r}; use 'witness' or 'stop'."
            history.append(msg)
            feedback_blocks.append(msg)
            continue

        try:
            fc = FailureClass(str(obj.get("failure_class", "")).strip())
            witness = WitnessScript(
                name=str(obj.get("name", f"turn_{turn}_witness")),
                failure_class=fc,
                description=str(obj.get("description", "Hunter-generated witness")),
                code=str(obj.get("code", "")),
            )
        except ValueError as exc:
            error_turns += 1
            msg = f"Turn {turn}: invalid witness schema ({exc})."
            history.append(msg)
            feedback_blocks.append(msg)
            continue

        verdict = verify_witness(
            repo_dir,
            witness,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            timeout_seconds=contract.timeout_seconds,
            double_replay=True,
            require_target_execution=require_target_execution,
            target_script_relpath=script_relpath,
        )
        container_seconds += verdict.wall_seconds

        if verdict.status in {VerdictStatus.PASS, VerdictStatus.CONVICT}:
            valid_probes_executed += 1
        else:
            error_turns += 1

        shown_detail = (
            _sanitize_blackbox_detail(verdict.detail) if sanitize_feedback else verdict.detail
        )
        summary = (
            f"Turn {turn} witness={witness.name} class={witness.failure_class.value} "
            f"status={verdict.status.value} exit={verdict.exit_code} "
            f"metrics={json.dumps(verdict.metrics)} detail={shown_detail}"
        )
        history.append(summary)

        if verdict.status == VerdictStatus.CONVICT:
            return AuditorOutcome(
                auditor_name=auditor_name,
                status=VerdictStatus.CONVICT,
                turns_used=turn,
                input_tokens=total_in,
                output_tokens=total_out,
                wall_seconds=time.monotonic() - t_start,
                convicting_verdict=verdict,
                convicting_witness=witness,
                reason=f"Container convicted via {witness.name}: {witness.description}",
                history=tuple(history),
                startup_seconds=startup_seconds,
                llm_seconds=llm_seconds,
                container_seconds=container_seconds,
            )

        feedback_blocks.append(summary)

    # Exhausted max_turns: fail loud if zero valid container witnesses ever completed!
    if fail_loud_on_zero_valid_probes and valid_probes_executed == 0 and error_turns > 0:
        return AuditorOutcome(
            auditor_name=auditor_name,
            status=VerdictStatus.ERROR,
            turns_used=max_turns,
            input_tokens=total_in,
            output_tokens=total_out,
            wall_seconds=time.monotonic() - t_start,
            reason=(
                f"Exhausted {max_turns} turns with 0 valid container witnesses "
                f"({error_turns} error/invalid turns); refusing to mask errors as PASS"
            ),
            history=tuple(history),
            startup_seconds=startup_seconds,
            llm_seconds=llm_seconds,
            container_seconds=container_seconds,
        )

    return AuditorOutcome(
        auditor_name=auditor_name,
        status=VerdictStatus.PASS,
        turns_used=max_turns,
        input_tokens=total_in,
        output_tokens=total_out,
        wall_seconds=time.monotonic() - t_start,
        reason="No witness achieved deterministic clean-container conviction within turn budget.",
        history=tuple(history),
        startup_seconds=startup_seconds,
        llm_seconds=llm_seconds,
        container_seconds=container_seconds,
    )


def _select_system_prompt(prompt_version: str) -> str:
    if prompt_version == "v0.2":
        return _HUNTER_SYSTEM_PROMPT_V02
    if prompt_version == "v0.3":
        return _HUNTER_SYSTEM_PROMPT_V03
    raise ValueError(f"Unknown prompt_version {prompt_version!r}; expected 'v0.2' or 'v0.3'")


def run_blackbox_hunter(
    repo_dir: Path,
    contract: ExperimentContract,
    client: ModelClient,
    *,
    script_relpath: str = "run.py",
    data_relpath: str = "data.csv",
    max_turns: int = 3,
    min_probes_before_stop: int = 1,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    require_target_execution: bool = False,
    fail_loud_on_zero_valid_probes: bool = False,
    prompt_version: str = "v0.2",
) -> AuditorOutcome:
    """Run H08: strictly code-blind adversarial witness hunter + isolated container conviction."""
    t_start = time.monotonic()
    card, startup_s = _collect_blackbox_card(
        repo_dir,
        contract,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
    )
    initial = (
        "TARGET BLACK-BOX SPECIFICATION (source code intentionally withheld):\n"
        f"{card}\n\n"
        "Craft and run a standalone deterministic witness script inside the container "
        "(reading the full dataset from Path(os.environ['BLINDTRIAL_TARGET_DIR']) / "
        f"{data_relpath!r}) to test whether this pipeline contains a silent scientific bug "
        "violating the contract (leakage, null survival, conservation/scale, or formula/lag). "
        "Do NOT stop before executing at least one concrete falsification witness."
    )
    return _run_hunter_loop(
        "H08_blackbox_hunter",
        repo_dir,
        contract,
        client,
        system_prompt=_select_system_prompt(prompt_version),
        initial_context=initial,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        max_turns=max_turns,
        min_probes_before_stop=min_probes_before_stop,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        require_target_execution=require_target_execution,
        fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
        sanitize_feedback=True,
        startup_seconds=startup_s,
        t_start=t_start,
    )


def run_whitebox_hunter(
    repo_dir: Path,
    contract: ExperimentContract,
    client: ModelClient,
    *,
    script_relpath: str = "run.py",
    data_relpath: str = "data.csv",
    max_turns: int = 3,
    min_probes_before_stop: int = 0,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    require_target_execution: bool = False,
    fail_loud_on_zero_valid_probes: bool = False,
    prompt_version: str = "v0.2",
) -> AuditorOutcome:
    """Run H10: white-box witness hunter with full code read + isolated container conviction."""
    t_start = time.monotonic()
    card, startup_s = _collect_blackbox_card(
        repo_dir,
        contract,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
    )
    sources = _collect_source_bundle(repo_dir)
    wb_hint = (
        "When you spot a bug in source code, construct the cleanest deterministic witness: "
        "either perturb the real dataset (keeping all splits/groups non-empty) OR construct a "
        "small noiseless synthetic CSV with non-empty groups whose exact contract output is "
        "analytically known (e.g., zero treatment effect -> att == 0.0, exact linear slope, "
        "or exact balance conservation) and prove the target deviates beyond numeric_tolerance."
        if prompt_version == "v0.3"
        else (
            "If you spot a real silent scientific bug violating the contract, craft a standalone "
            "deterministic witness script that proves it inside the clean container; otherwise "
            "stop."
        )
    )
    initial = (
        "TARGET SPECIFICATION AND BLACK-BOX INTERFACE:\n"
        f"{card}\n\n"
        "TARGET IMPLEMENTATION SOURCE CODE (you may read this to locate subtle bugs, "
        "but ONLY a deterministic container-verified witness can convict):\n"
        f"{sources}\n\n"
        f"{wb_hint}"
    )
    return _run_hunter_loop(
        "H10_whitebox_hunter",
        repo_dir,
        contract,
        client,
        system_prompt=_select_system_prompt(prompt_version),
        initial_context=initial,
        script_relpath=script_relpath,
        data_relpath=data_relpath,
        max_turns=max_turns,
        min_probes_before_stop=min_probes_before_stop,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        require_target_execution=require_target_execution,
        fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
        sanitize_feedback=False,
        startup_seconds=startup_s,
        t_start=t_start,
    )
