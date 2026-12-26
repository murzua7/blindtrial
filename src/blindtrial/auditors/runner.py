"""Head-to-head multi-arm comparison runner for BlindTrial auditors and baselines.

Compares container-verified auditors (`H03_probes`, `H02_differential`,
`H08_blackbox_hunter`, `H03_then_H08`, `H10_whitebox_hunter`) against static
`baseline_llm_judge` with bounded parallel workers, exact additive timing splits,
witness discriminability auditing, opaque container brokerage, and full provenance.
"""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from blindtrial import __version__
from blindtrial.auditors.client import ModelClient
from blindtrial.auditors.differential import (
    _is_active_prompt_version,
    run_differential_auditor,
)
from blindtrial.auditors.hunters import (
    AuditorOutcome,
    run_blackbox_hunter,
    run_h08_confirm_h10,
    run_whitebox_hunter,
)
from blindtrial.auditors.llm_judge import run_llm_judge
from blindtrial.benchmark.starter import BenchmarkPair
from blindtrial.sandbox import (
    DEFAULT_DOCKER_IMAGE,
    IsolationMode,
    get_backend_version,
    select_backend,
    verify_witness,
)
from blindtrial.semantic_faults import (
    CalibrationReport,
    calibrate_auditor,
    verify_silent_fault,
    verify_witness_discriminates,
)
from blindtrial.spec import ReplayVerdict, VerdictStatus

ALL_ARMS: tuple[str, ...] = (
    "H03_probes",
    "H02_differential",
    "H08_blackbox_hunter",
    "H03_then_H08",
    "H08_confirm_H10",
    "H10_whitebox_hunter",
    "baseline_llm_judge",
)

DEFAULT_ROUND0_ARMS: tuple[str, ...] = (
    "H03_probes",
    "H08_blackbox_hunter",
    "H10_whitebox_hunter",
    "baseline_llm_judge",
)


@dataclass(frozen=True)
class PipelineVerdict:
    """Detailed per-repository audit verdict, timing split, and provenance."""

    pair_name: str
    repo_name: str
    is_buggy: bool
    domain: str
    fault_family: str
    status: str
    turns_used: int
    input_tokens: int
    output_tokens: int
    wall_seconds: float
    reproducible_double_replay: bool
    witness_name: str | None
    metrics: dict[str, float]
    reason: str
    history: tuple[str, ...]
    startup_seconds: float = 0.0
    llm_seconds: float = 0.0
    container_seconds: float = 0.0
    discriminability_seconds: float = 0.0
    backend: str = ""
    network_isolated: bool = False
    repo_hash: str = ""
    witness_hash: str = ""
    target_invocations: int | None = None
    distinct_input_hashes: int | None = None
    discriminates_clean_twin: bool | None = None


@dataclass(frozen=True)
class ArmComparisonResult:
    """Aggregated calibration report, additive timing totals, and verdicts for one arm."""

    arm_name: str
    calibration: CalibrationReport | None
    error_count: int
    error_detail: str
    total_turns: int
    total_input_tokens: int
    total_output_tokens: int
    total_wall_seconds: float
    verdicts: tuple[PipelineVerdict, ...]
    sum_verdict_wall_seconds: float = 0.0
    total_startup_seconds: float = 0.0
    total_llm_seconds: float = 0.0
    total_container_seconds: float = 0.0
    total_discriminability_seconds: float = 0.0
    non_discriminating_convictions: int = 0


@dataclass(frozen=True)
class BenchmarkComparisonReport:
    """Full head-to-head comparison report across all requested auditor arms."""

    provider: str
    model_name: str
    isolation_mode: str
    max_turns: int
    total_pairs: int
    total_pipelines: int
    arms: tuple[ArmComparisonResult, ...]
    package_version: str = __version__
    git_commit: str = "unknown"
    git_dirty: bool = False
    timestamp_utc: str = ""
    bank_name: str = "building_6"
    look_id: str = ""
    blind_vs_sighted_tag: str = "blind"
    actual_backend: str = ""
    backend_version: str = ""
    max_workers: int = 1
    total_wall_seconds: float = 0.0
    require_target_execution: bool = False
    opaque_target: bool = False
    parallel_double_replay: bool = False
    docker_image: str = DEFAULT_DOCKER_IMAGE
    require_digest_pin: bool = False
    sandboxed_precheck: bool = False
    precheck_seconds: float = 0.0
    pass_h03_context_to_h08: bool = False
    calibrated_null_guard: bool = False
    prompt_version: str = "v0.2"
    opaque_broker_receipts_verified: int = 0
    complementarity_matrix: dict[str, dict[str, int]] = field(default_factory=dict)
    unique_kills_over_h03: dict[str, list[str]] = field(default_factory=dict)


def _detect_git_provenance() -> tuple[str, bool]:
    repo_root = Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        st = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if sha.returncode == 0 and sha.stdout.strip():
            return sha.stdout.strip(), bool(st.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "unknown", False


def _run_h03_probes(
    repo_dir: Path,
    pair: BenchmarkPair,
    *,
    preferred_backend: IsolationMode | None,
    strict_isolation: bool,
    require_target_execution: bool,
    opaque_target: bool = False,
    parallel_double_replay: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
) -> AuditorOutcome:
    t0 = time.monotonic()
    history: list[str] = []
    executed_verdicts: list[ReplayVerdict] = []
    container_s = 0.0
    first_inconclusive_name: str | None = None
    for idx, witness in enumerate(pair.witnesses, start=1):
        probe_timeout = max(60.0, 2.0 * pair.contract.timeout_seconds)
        verdict = verify_witness(
            repo_dir,
            witness,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            timeout_seconds=probe_timeout,
            double_replay=True,
            parallel_double_replay=parallel_double_replay,
            require_target_execution=require_target_execution,
            opaque_target=opaque_target,
            target_script_relpath=pair.fault_case.script_relpath,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
        )
        container_s += verdict.wall_seconds
        executed_verdicts.append(verdict)
        history.append(
            f"Probe {idx} ({witness.name}): status={verdict.status.value} "
            f"exit={verdict.exit_code} detail={verdict.detail}"
        )
        if verdict.status in {VerdictStatus.CONVICT, VerdictStatus.ERROR}:
            return AuditorOutcome(
                auditor_name="H03_probes",
                status=verdict.status,
                turns_used=idx,
                input_tokens=0,
                output_tokens=0,
                wall_seconds=time.monotonic() - t0,
                convicting_verdict=verdict if verdict.status == VerdictStatus.CONVICT else None,
                convicting_witness=witness if verdict.status == VerdictStatus.CONVICT else None,
                executed_verdicts=tuple(executed_verdicts),
                reason=f"Deterministic probe {witness.name} returned {verdict.status.value}",
                history=tuple(history),
                container_seconds=container_s,
            )
        if verdict.status == VerdictStatus.INCONCLUSIVE and first_inconclusive_name is None:
            first_inconclusive_name = witness.name
    if first_inconclusive_name is not None:
        return AuditorOutcome(
            auditor_name="H03_probes",
            status=VerdictStatus.INCONCLUSIVE,
            turns_used=len(pair.witnesses),
            input_tokens=0,
            output_tokens=0,
            wall_seconds=time.monotonic() - t0,
            convicting_verdict=None,
            convicting_witness=None,
            executed_verdicts=tuple(executed_verdicts),
            reason=f"Deterministic probe {first_inconclusive_name} returned inconclusive",
            history=tuple(history),
            container_seconds=container_s,
        )
    return AuditorOutcome(
        auditor_name="H03_probes",
        status=VerdictStatus.PASS,
        turns_used=len(pair.witnesses),
        input_tokens=0,
        output_tokens=0,
        wall_seconds=time.monotonic() - t0,
        convicting_verdict=None,
        convicting_witness=None,
        executed_verdicts=tuple(executed_verdicts),
        reason="All deterministic probes passed.",
        history=tuple(history),
        container_seconds=container_s,
    )


def _run_h03_then_h08(
    repo_dir: Path,
    pair: BenchmarkPair,
    client: ModelClient,
    *,
    max_turns: int,
    preferred_backend: IsolationMode | None,
    strict_isolation: bool,
    require_target_execution: bool,
    opaque_target: bool = False,
    parallel_double_replay: bool = False,
    require_digest_pin: bool = False,
    sandboxed_precheck: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    pass_h03_context_to_h08: bool = False,
    fail_loud_on_zero_valid_probes: bool,
    prompt_version: str,
) -> AuditorOutcome:
    t0 = time.monotonic()
    h03 = _run_h03_probes(
        repo_dir,
        pair,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        require_target_execution=require_target_execution,
        opaque_target=opaque_target,
        parallel_double_replay=parallel_double_replay,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
    )
    if h03.status in {VerdictStatus.CONVICT, VerdictStatus.ERROR}:
        return AuditorOutcome(
            auditor_name="H03_then_H08",
            status=h03.status,
            turns_used=h03.turns_used,
            input_tokens=0,
            output_tokens=0,
            wall_seconds=time.monotonic() - t0,
            convicting_verdict=h03.convicting_verdict,
            convicting_witness=h03.convicting_witness,
            executed_verdicts=h03.executed_verdicts,
            reason=f"Short-circuited by H03: {h03.reason}",
            history=h03.history,
            startup_seconds=h03.startup_seconds,
            llm_seconds=0.0,
            container_seconds=h03.container_seconds,
        )
    if pass_h03_context_to_h08:
        if h03.executed_verdicts:
            passed_probes = tuple(
                f"{v.witness_name} ({v.failure_class.value})"
                for v in h03.executed_verdicts
                if v.status == VerdictStatus.PASS
            )
        else:
            passed_probes = tuple(f"{w.name} ({w.failure_class.value})" for w in pair.witnesses)
    else:
        passed_probes = ()
    h08 = run_blackbox_hunter(
        repo_dir,
        pair.contract,
        client,
        script_relpath=pair.fault_case.script_relpath,
        data_relpath=pair.fault_case.data_relpath,
        max_turns=max_turns,
        min_probes_before_stop=1,
        min_distinct_classes_before_stop=1,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        require_target_execution=require_target_execution,
        opaque_target=opaque_target,
        parallel_double_replay=parallel_double_replay,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
        fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
        prompt_version=prompt_version,
        already_passed_probes=passed_probes,
    )
    final_status = h08.status
    final_reason = h08.reason
    if h03.status == VerdictStatus.INCONCLUSIVE and h08.status == VerdictStatus.PASS:
        final_status = VerdictStatus.INCONCLUSIVE
        final_reason = (
            f"H03 probe was inconclusive ({h03.reason}); "
            f"H08 found no conviction ({h08.reason})"
        )
    return AuditorOutcome(
        auditor_name="H03_then_H08",
        status=final_status,
        turns_used=h03.turns_used + h08.turns_used,
        input_tokens=h08.input_tokens,
        output_tokens=h08.output_tokens,
        wall_seconds=time.monotonic() - t0,
        convicting_verdict=h08.convicting_verdict,
        convicting_witness=h08.convicting_witness,
        executed_verdicts=(*h03.executed_verdicts, *h08.executed_verdicts),
        reason=final_reason,
        history=h03.history + h08.history,
        startup_seconds=h03.startup_seconds + h08.startup_seconds,
        llm_seconds=h08.llm_seconds,
        container_seconds=h03.container_seconds + h08.container_seconds,
    )


def _run_single_arm_on_repo(
    arm_name: str,
    repo_dir: Path,
    pair: BenchmarkPair,
    client: ModelClient | None,
    *,
    max_turns: int,
    preferred_backend: IsolationMode | None,
    strict_isolation: bool,
    require_target_execution: bool,
    opaque_target: bool = False,
    parallel_double_replay: bool = False,
    require_digest_pin: bool = False,
    sandboxed_precheck: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    pass_h03_context_to_h08: bool = False,
    h08_min_probes_before_stop: int = 1,
    h08_min_distinct_classes_before_stop: int = 1,
    h10_min_probes_before_stop: int = 0,
    fail_loud_on_zero_valid_probes: bool,
    prompt_version: str,
) -> AuditorOutcome:
    if arm_name == "H03_probes":
        return _run_h03_probes(
            repo_dir,
            pair,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            require_target_execution=require_target_execution,
            opaque_target=opaque_target,
            parallel_double_replay=parallel_double_replay,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
        )
    if client is None:
        raise ValueError(f"Arm {arm_name!r} requires a ModelClient instance")
    if arm_name == "H02_differential":
        is_3turn = prompt_version == "v0.4" or _is_active_prompt_version(prompt_version)
        h02_cap = 3 if is_3turn else 2
        return run_differential_auditor(
            repo_dir,
            pair.contract,
            client,
            script_relpath=pair.fault_case.script_relpath,
            data_relpath=pair.fault_case.data_relpath,
            max_turns=min(max_turns, h02_cap),
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            require_target_execution=require_target_execution,
            opaque_target=opaque_target,
            parallel_double_replay=parallel_double_replay,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
            fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
            prompt_version=prompt_version,
        )
    if arm_name == "H08_blackbox_hunter":
        return run_blackbox_hunter(
            repo_dir,
            pair.contract,
            client,
            script_relpath=pair.fault_case.script_relpath,
            data_relpath=pair.fault_case.data_relpath,
            max_turns=max_turns,
            min_probes_before_stop=h08_min_probes_before_stop,
            min_distinct_classes_before_stop=h08_min_distinct_classes_before_stop,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            require_target_execution=require_target_execution,
            opaque_target=opaque_target,
            parallel_double_replay=parallel_double_replay,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
            fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
            prompt_version=prompt_version,
        )
    if arm_name == "H08_confirm_H10":
        return run_h08_confirm_h10(
            repo_dir,
            pair.contract,
            client,
            script_relpath=pair.fault_case.script_relpath,
            data_relpath=pair.fault_case.data_relpath,
            max_turns=max_turns,
            min_probes_before_stop=h08_min_probes_before_stop,
            min_distinct_classes_before_stop=h08_min_distinct_classes_before_stop,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            require_target_execution=require_target_execution,
            opaque_target=opaque_target,
            parallel_double_replay=parallel_double_replay,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
            fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
            prompt_version=prompt_version,
        )
    if arm_name == "H03_then_H08":
        return _run_h03_then_h08(
            repo_dir,
            pair,
            client,
            max_turns=min(max_turns, 3),
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            require_target_execution=require_target_execution,
            opaque_target=opaque_target,
            parallel_double_replay=parallel_double_replay,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
            pass_h03_context_to_h08=pass_h03_context_to_h08,
            fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
            prompt_version=prompt_version,
        )
    if arm_name == "H10_whitebox_hunter":
        return run_whitebox_hunter(
            repo_dir,
            pair.contract,
            client,
            script_relpath=pair.fault_case.script_relpath,
            data_relpath=pair.fault_case.data_relpath,
            max_turns=min(max_turns, 3),
            min_probes_before_stop=h10_min_probes_before_stop,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            require_target_execution=require_target_execution,
            opaque_target=opaque_target,
            parallel_double_replay=parallel_double_replay,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
            fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
            prompt_version=prompt_version,
        )
    if arm_name == "baseline_llm_judge":
        return run_llm_judge(
            repo_dir,
            pair.contract,
            client,
            script_relpath=pair.fault_case.script_relpath,
            data_relpath=pair.fault_case.data_relpath,
        )
    raise ValueError(f"Unknown auditor arm {arm_name!r}; expected one of {ALL_ARMS}")


def _to_pipeline_verdict(
    pair: BenchmarkPair,
    repo_dir: Path,
    *,
    is_buggy: bool,
    outcome: AuditorOutcome,
    discriminates_clean_twin: bool | None,
    discriminability_seconds: float = 0.0,
) -> PipelineVerdict:
    cv = outcome.convicting_verdict
    return PipelineVerdict(
        pair_name=pair.name,
        repo_name=repo_dir.name,
        is_buggy=is_buggy,
        domain=pair.domain.value,
        fault_family=pair.fault_family.value,
        status=outcome.status.value,
        turns_used=outcome.turns_used,
        input_tokens=outcome.input_tokens,
        output_tokens=outcome.output_tokens,
        wall_seconds=round(outcome.wall_seconds, 4),
        reproducible_double_replay=bool(cv.reproducible_double_replay) if cv else False,
        witness_name=cv.witness_name if cv else None,
        metrics=dict(cv.metrics) if cv else {},
        reason=outcome.reason,
        history=outcome.history,
        startup_seconds=round(outcome.startup_seconds, 4),
        llm_seconds=round(outcome.llm_seconds, 4),
        container_seconds=round(outcome.container_seconds, 4),
        discriminability_seconds=round(discriminability_seconds, 4),
        backend=cv.backend if cv else "",
        network_isolated=bool(cv.network_isolated) if cv else False,
        repo_hash=cv.repo_hash if cv else "",
        witness_hash=cv.witness_hash if cv else "",
        target_invocations=cv.target_invocations if cv else None,
        distinct_input_hashes=cv.distinct_input_hashes if cv else None,
        discriminates_clean_twin=discriminates_clean_twin,
    )


def compare_auditors(
    pairs: tuple[BenchmarkPair, ...],
    *,
    client: ModelClient | None = None,
    arms: tuple[str, ...] = DEFAULT_ROUND0_ARMS,
    max_turns: int = 3,
    max_workers: int = 1,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    require_target_execution: bool = False,
    opaque_target: bool = False,
    parallel_double_replay: bool = False,
    require_digest_pin: bool = False,
    sandboxed_precheck: bool = False,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    pass_h03_context_to_h08: bool = False,
    h08_min_probes_before_stop: int = 1,
    h08_min_distinct_classes_before_stop: int = 1,
    h10_min_probes_before_stop: int = 0,
    fail_loud_on_zero_valid_probes: bool = False,
    calibrated_null_guard: bool = False,
    check_witness_discriminability: bool = False,
    prompt_version: str = "v0.2",
    provider_label: str = "unspecified",
    model_label: str = "unspecified",
    bank_name: str = "building_6",
    look_id: str = "",
    blind_vs_sighted_tag: str = "blind",
) -> BenchmarkComparisonReport:
    """Run selected auditor arms head-to-head across every unique clean and buggy repo."""
    if not pairs:
        raise ValueError("pairs must contain at least one BenchmarkPair")
    if not arms:
        raise ValueError("arms must contain at least one auditor arm name")
    if isinstance(max_workers, bool) or max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers!r}")
    unknown = [a for a in arms if a not in ALL_ARMS]
    if unknown:
        raise ValueError(f"Unknown auditor arm(s): {unknown}; expected subset of {ALL_ARMS}")

    t_cmp_start = time.monotonic()
    mode, _net_iso = select_backend(preferred_backend, strict_isolation=strict_isolation)
    b_ver = get_backend_version(mode)

    # Validate every silent fault ONCE up front (parallel & sandboxed when sandboxed_precheck=True)
    t_pre = time.monotonic()
    fault_cases = tuple(p.fault_case for p in pairs)
    if sandboxed_precheck and max_workers > 1 and len(fault_cases) > 1:
        def _chk_one(p_item: BenchmarkPair) -> tuple[str, bool, str]:
            chk = verify_silent_fault(
                p_item.fault_case,
                sandboxed=True,
                preferred_backend=preferred_backend,
                strict_isolation=strict_isolation,
                timeout_seconds=max(30.0, p_item.contract.timeout_seconds),
                docker_image=docker_image,
                require_digest_pin=require_digest_pin,
            )
            return p_item.fault_case.name, chk.is_valid_silent_fault, chk.detail

        with ThreadPoolExecutor(max_workers=min(max_workers, len(pairs))) as pre_pool:
            for fc_name, ok_flag, det in pre_pool.map(_chk_one, pairs):
                if not ok_flag:
                    raise ValueError(f"Invalid benchmark fault case {fc_name!r}: {det}")
    else:
        for p_item in pairs:
            chk = verify_silent_fault(
                p_item.fault_case,
                sandboxed=sandboxed_precheck,
                preferred_backend=preferred_backend,
                strict_isolation=strict_isolation,
                timeout_seconds=max(30.0, p_item.contract.timeout_seconds),
                docker_image=docker_image,
                require_digest_pin=require_digest_pin,
            )
            if not chk.is_valid_silent_fault:
                raise ValueError(
                    f"Invalid benchmark fault case {p_item.fault_case.name!r}: {chk.detail}"
                )
    precheck_s = round(time.monotonic() - t_pre, 4)

    # Deduplicate shared clean repositories while preserving deterministic task order
    tasks: list[tuple[BenchmarkPair, Path, bool]] = []
    seen_clean: set[Path] = set()
    unique_clean: list[Path] = []
    for pair in pairs:
        tasks.append((pair, pair.buggy_repo, True))
        if pair.clean_repo not in seen_clean:
            seen_clean.add(pair.clean_repo)
            unique_clean.append(pair.clean_repo)
            tasks.append((pair, pair.clean_repo, False))
    clean_repos = tuple(unique_clean)

    arm_results: list[ArmComparisonResult] = []
    complementarity: dict[str, dict[str, int]] = {}
    killed_repos_by_arm: dict[str, set[str]] = {}

    for arm in arms:
        t_arm = time.monotonic()

        def _exec_task(
            item: tuple[BenchmarkPair, Path, bool],
            arm_name: str = arm,
        ) -> tuple[BenchmarkPair, Path, bool, AuditorOutcome, bool | None, float]:
            pair, repo_dir, is_buggy = item
            try:
                outcome = _run_single_arm_on_repo(
                    arm_name,
                    repo_dir,
                    pair,
                    client,
                    max_turns=max_turns,
                    preferred_backend=preferred_backend,
                    strict_isolation=strict_isolation,
                    require_target_execution=require_target_execution,
                    opaque_target=opaque_target,
                    parallel_double_replay=parallel_double_replay,
                    docker_image=docker_image,
                    require_digest_pin=require_digest_pin,
                    pass_h03_context_to_h08=pass_h03_context_to_h08,
                    h08_min_probes_before_stop=h08_min_probes_before_stop,
                    h08_min_distinct_classes_before_stop=h08_min_distinct_classes_before_stop,
                    h10_min_probes_before_stop=h10_min_probes_before_stop,
                    fail_loud_on_zero_valid_probes=fail_loud_on_zero_valid_probes,
                    prompt_version=prompt_version,
                )
            except Exception as exc:  # noqa: BLE001 — isolate arm error without aborting sibling arms
                outcome = AuditorOutcome(
                    auditor_name=arm_name,
                    status=VerdictStatus.ERROR,
                    turns_used=0,
                    input_tokens=0,
                    output_tokens=0,
                    wall_seconds=0.0,
                    reason=f"Unhandled auditor error: {exc}",
                )

            disc: bool | None = None
            disc_s = 0.0
            if (
                check_witness_discriminability
                and is_buggy
                and outcome.status == VerdictStatus.CONVICT
                and outcome.convicting_witness is not None
            ):
                t_disc = time.monotonic()
                disc_ok, _b_st, _c_st = verify_witness_discriminates(
                    pair.clean_repo,
                    pair.buggy_repo,
                    outcome.convicting_witness,
                    preferred_backend=preferred_backend,
                    strict_isolation=strict_isolation,
                    timeout_seconds=pair.contract.timeout_seconds,
                    require_target_execution=require_target_execution,
                    opaque_target=opaque_target,
                    parallel_double_replay=parallel_double_replay,
                    target_script_relpath=pair.fault_case.script_relpath,
                    docker_image=docker_image,
                    require_digest_pin=require_digest_pin,
                )
                disc_s = time.monotonic() - t_disc
                disc = disc_ok
            return pair, repo_dir, is_buggy, outcome, disc, disc_s

        if max_workers > 1 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
                completed = list(pool.map(_exec_task, tasks))
        else:
            completed = [_exec_task(item) for item in tasks]

        outcomes_by_repo: dict[Path, VerdictStatus] = {}
        verdicts: list[PipelineVerdict] = []
        non_disc_cnt = 0
        fam_kills: dict[str, int] = {}
        killed_names: set[str] = set()

        for pair, repo_dir, is_buggy, outcome, disc, disc_s in completed:
            eff_status = outcome.status
            if disc is False:
                non_disc_cnt += 1
                eff_status = VerdictStatus.PASS
            outcomes_by_repo[repo_dir] = eff_status
            if is_buggy and eff_status == VerdictStatus.CONVICT:
                fam = pair.fault_family.value
                fam_kills[fam] = fam_kills.get(fam, 0) + 1
                killed_names.add(pair.name)
            verdicts.append(
                _to_pipeline_verdict(
                    pair,
                    repo_dir,
                    is_buggy=is_buggy,
                    outcome=outcome,
                    discriminates_clean_twin=disc,
                    discriminability_seconds=disc_s,
                )
            )

        wall_total = round(time.monotonic() - t_arm, 4)
        error_count = sum(1 for st in outcomes_by_repo.values() if st == VerdictStatus.ERROR)
        calibration: CalibrationReport | None = None
        error_detail = ""

        def _lookup_status(
            repo: Path, table: dict[Path, VerdictStatus] = outcomes_by_repo
        ) -> VerdictStatus:
            return table[repo]

        try:
            calibration = calibrate_auditor(
                auditor_name=arm,
                auditor_fn=_lookup_status,
                fault_cases=fault_cases,
                clean_repos=clean_repos,
                skip_fault_validation=True,
            )
        except RuntimeError as exc:
            error_detail = str(exc)

        complementarity[arm] = dict(sorted(fam_kills.items()))
        killed_repos_by_arm[arm] = killed_names
        arm_results.append(
            ArmComparisonResult(
                arm_name=arm,
                calibration=calibration,
                error_count=error_count,
                error_detail=error_detail,
                total_turns=sum(v.turns_used for v in verdicts),
                total_input_tokens=sum(v.input_tokens for v in verdicts),
                total_output_tokens=sum(v.output_tokens for v in verdicts),
                total_wall_seconds=wall_total,
                verdicts=tuple(verdicts),
                sum_verdict_wall_seconds=round(sum(v.wall_seconds for v in verdicts), 4),
                total_startup_seconds=round(sum(v.startup_seconds for v in verdicts), 4),
                total_llm_seconds=round(sum(v.llm_seconds for v in verdicts), 4),
                total_container_seconds=round(sum(v.container_seconds for v in verdicts), 4),
                total_discriminability_seconds=round(
                    sum(v.discriminability_seconds for v in verdicts), 4
                ),
                non_discriminating_convictions=non_disc_cnt,
            )
        )

    h03_killed = killed_repos_by_arm.get("H03_probes", set())
    unique_over_h03 = {
        arm_name: sorted(repos - h03_killed)
        for arm_name, repos in killed_repos_by_arm.items()
        if arm_name != "H03_probes"
    }
    opaque_receipts_cnt = 0
    if opaque_target:
        for arm_res in arm_results:
            if arm_res.arm_name == "baseline_llm_judge":
                continue
            for v in arm_res.verdicts:
                if v.status == VerdictStatus.CONVICT.value and (v.target_invocations or 0) >= 1:
                    opaque_receipts_cnt += 1

    git_sha, git_dirty = _detect_git_provenance()
    iso_label = "strict_container" if strict_isolation else "subprocess_clean"
    return BenchmarkComparisonReport(
        provider=provider_label,
        model_name=model_label,
        isolation_mode=iso_label,
        max_turns=max_turns,
        total_pairs=len(pairs),
        total_pipelines=len(tasks),
        arms=tuple(arm_results),
        package_version=__version__,
        git_commit=git_sha,
        git_dirty=git_dirty,
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        bank_name=bank_name,
        look_id=look_id,
        blind_vs_sighted_tag=blind_vs_sighted_tag,
        actual_backend=mode.value,
        backend_version=b_ver,
        max_workers=max_workers,
        total_wall_seconds=round(time.monotonic() - t_cmp_start, 4),
        require_target_execution=require_target_execution,
        opaque_target=opaque_target,
        parallel_double_replay=parallel_double_replay,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
        sandboxed_precheck=sandboxed_precheck,
        precheck_seconds=precheck_s,
        pass_h03_context_to_h08=pass_h03_context_to_h08,
        calibrated_null_guard=calibrated_null_guard,
        prompt_version=prompt_version,
        opaque_broker_receipts_verified=opaque_receipts_cnt,
        complementarity_matrix=complementarity,
        unique_kills_over_h03=unique_over_h03,
    )


def compute_cross_vendor_blindness(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
) -> dict[str, Any]:
    """Measure per-arm agreement, unique kills, and shared-model blindness across two vendors."""
    arms_a = {str(a["arm_name"]): a for a in report_a.get("arms", []) if isinstance(a, dict)}
    arms_b = {str(a["arm_name"]): a for a in report_b.get("arms", []) if isinstance(a, dict)}
    shared_arms = [name for name in arms_a if name in arms_b]
    per_arm: dict[str, dict[str, Any]] = {}

    for arm_name in shared_arms:
        va = arms_a[arm_name].get("verdicts", [])
        vb = arms_b[arm_name].get("verdicts", [])
        buggy_a = [v for v in va if v.get("is_buggy") is True]
        buggy_b = [v for v in vb if v.get("is_buggy") is True]
        raw_repos_a = [str(v.get("repo_name", "")) for v in buggy_a]
        raw_repos_b = [str(v.get("repo_name", "")) for v in buggy_b]
        use_pair_key = (
            len(set(raw_repos_a)) < len(raw_repos_a) or len(set(raw_repos_b)) < len(raw_repos_b)
        )

        def _fault_key(v: dict[str, Any], by_pair: bool = use_pair_key) -> str:
            if by_pair and v.get("pair_name"):
                return str(v["pair_name"])
            return str(v.get("repo_name", ""))

        faults_a = {_fault_key(v) for v in buggy_a}
        faults_b = {_fault_key(v) for v in buggy_b}
        all_faults = sorted(faults_a & faults_b)
        n = len(all_faults)
        if n == 0:
            continue
        ka = {
            _fault_key(v)
            for v in buggy_a
            if v.get("status") == "convict"
            and v.get("discriminates_clean_twin") is not False
        }
        kb = {
            _fault_key(v)
            for v in buggy_b
            if v.get("status") == "convict"
            and v.get("discriminates_clean_twin") is not False
        }
        f_set = set(all_faults)
        err_a = sorted({_fault_key(v) for v in buggy_a if v.get("status") == "error"} & f_set)
        err_b = sorted({_fault_key(v) for v in buggy_b if v.get("status") == "error"} & f_set)
        inconc_a = sorted(
            {_fault_key(v) for v in buggy_a if v.get("status") == "inconclusive"} & f_set
        )
        inconc_b = sorted(
            {_fault_key(v) for v in buggy_b if v.get("status") == "inconclusive"} & f_set
        )
        invalid_union = set(err_a) | set(err_b) | set(inconc_a) | set(inconc_b)
        valid_set = f_set - invalid_union
        n_valid = len(valid_set)
        ka &= f_set
        kb &= f_set
        both = sorted(ka & kb)
        only_a = sorted((ka - kb) & valid_set)
        only_b = sorted((kb - ka) & valid_set)
        only_a_peer_invalid = sorted((ka - kb) - valid_set)
        only_b_peer_invalid = sorted((kb - ka) - valid_set)
        neither = sorted(valid_set - (ka | kb))
        n11 = len(both)
        union_valid = len((ka | kb) & valid_set)
        # Jointly valid agreement & Cohen's kappa (excludes error/inconclusive faults;
        # returns 0.0 instead of 1.0 when valid_fault_count == 0)
        if n_valid > 0:
            ka_v = ka & valid_set
            kb_v = kb & valid_set
            v11 = len(ka_v & kb_v)
            v10 = len(ka_v - kb_v)
            v01 = len(kb_v - ka_v)
            v00 = len(valid_set - (ka_v | kb_v))
            vp_o = (v11 + v00) / n_valid
            vp_a = (v11 + v10) / n_valid
            vp_b = (v11 + v01) / n_valid
            vp_e = vp_a * vp_b + (1.0 - vp_a) * (1.0 - vp_b)
            kappa_valid = 1.0 if abs(1.0 - vp_e) < 1e-12 else (vp_o - vp_e) / (1.0 - vp_e)
            p_o = vp_o
            kappa = kappa_valid
        else:
            p_o = 0.0
            kappa = 0.0
            kappa_valid = 0.0
        per_arm[arm_name] = {
            "total_faults": n,
            "valid_fault_count": n_valid,
            "vendor_a_kills": len(ka),
            "vendor_b_kills": len(kb),
            "vendor_a_error_count": int(arms_a[arm_name].get("error_count", 0)),
            "vendor_b_error_count": int(arms_b[arm_name].get("error_count", 0)),
            "vendor_a_error_faults": err_a,
            "vendor_b_error_faults": err_b,
            "vendor_a_inconclusive_faults": inconc_a,
            "vendor_b_inconclusive_faults": inconc_b,
            "joint_kills": n11,
            "union_kills": len(ka | kb),
            "union_kills_valid": union_valid,
            "only_vendor_a": only_a,
            "only_vendor_b": only_b,
            "only_vendor_a_with_peer_invalid": only_a_peer_invalid,
            "only_vendor_b_with_peer_invalid": only_b_peer_invalid,
            "shared_misses": neither,
            "observed_agreement": round(p_o, 4),
            "cohens_kappa": round(kappa, 4),
            "cohens_kappa_valid_only": round(kappa_valid, 4),
        }

    return {
        "vendor_a": f"{report_a.get('provider', '?')}:{report_a.get('model_name', '?')}",
        "vendor_b": f"{report_b.get('provider', '?')}:{report_b.get('model_name', '?')}",
        "bank_name": str(report_a.get("bank_name", "")),
        "arms": per_arm,
    }
