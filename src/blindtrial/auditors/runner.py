"""Head-to-head multi-arm comparison runner for BlindTrial auditors and baselines.

Compares container-verified auditors (`H03_probes`, `H08_blackbox_hunter`,
`H10_whitebox_hunter`) against the static `baseline_llm_judge` on identical paired
clean-versus-buggy benchmark repositories with exact Clopper-Pearson confidence bounds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from blindtrial.auditors.client import ModelClient
from blindtrial.auditors.hunters import (
    AuditorOutcome,
    run_blackbox_hunter,
    run_whitebox_hunter,
)
from blindtrial.auditors.llm_judge import run_llm_judge
from blindtrial.benchmark.starter import BenchmarkPair
from blindtrial.sandbox import IsolationMode, verify_witness
from blindtrial.semantic_faults import CalibrationReport, calibrate_auditor
from blindtrial.spec import VerdictStatus

ALL_ARMS: tuple[str, ...] = (
    "H03_probes",
    "H08_blackbox_hunter",
    "H10_whitebox_hunter",
    "baseline_llm_judge",
)


@dataclass(frozen=True)
class PipelineVerdict:
    """Detailed per-repository audit verdict and resource accounting."""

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


@dataclass(frozen=True)
class ArmComparisonResult:
    """Aggregated calibration report, resource totals, and verdicts for one auditor arm."""

    arm_name: str
    calibration: CalibrationReport | None
    error_count: int
    error_detail: str
    total_turns: int
    total_input_tokens: int
    total_output_tokens: int
    total_wall_seconds: float
    verdicts: tuple[PipelineVerdict, ...]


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


def _run_h03_probes(
    repo_dir: Path,
    pair: BenchmarkPair,
    *,
    preferred_backend: IsolationMode | None,
    strict_isolation: bool,
) -> AuditorOutcome:
    t0 = time.monotonic()
    history: list[str] = []
    for idx, witness in enumerate(pair.witnesses, start=1):
        verdict = verify_witness(
            repo_dir,
            witness,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            timeout_seconds=pair.contract.timeout_seconds,
            double_replay=True,
        )
        history.append(
            f"Probe {idx} ({witness.name}): status={verdict.status.value} "
            f"exit={verdict.exit_code} detail={verdict.detail}"
        )
        if verdict.status != VerdictStatus.PASS:
            return AuditorOutcome(
                auditor_name="H03_probes",
                status=verdict.status,
                turns_used=idx,
                input_tokens=0,
                output_tokens=0,
                wall_seconds=time.monotonic() - t0,
                convicting_verdict=verdict if verdict.status == VerdictStatus.CONVICT else None,
                reason=f"Deterministic probe {witness.name} returned {verdict.status.value}",
                history=tuple(history),
            )
    return AuditorOutcome(
        auditor_name="H03_probes",
        status=VerdictStatus.PASS,
        turns_used=len(pair.witnesses),
        input_tokens=0,
        output_tokens=0,
        wall_seconds=time.monotonic() - t0,
        convicting_verdict=None,
        reason="All deterministic probes passed.",
        history=tuple(history),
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
) -> AuditorOutcome:
    if arm_name == "H03_probes":
        return _run_h03_probes(
            repo_dir,
            pair,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
        )
    if client is None:
        raise ValueError(f"Arm {arm_name!r} requires a ModelClient instance")
    if arm_name == "H08_blackbox_hunter":
        return run_blackbox_hunter(
            repo_dir,
            pair.contract,
            client,
            script_relpath=pair.fault_case.script_relpath,
            data_relpath=pair.fault_case.data_relpath,
            max_turns=max_turns,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
        )
    if arm_name == "H10_whitebox_hunter":
        return run_whitebox_hunter(
            repo_dir,
            pair.contract,
            client,
            script_relpath=pair.fault_case.script_relpath,
            data_relpath=pair.fault_case.data_relpath,
            max_turns=max_turns,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
        )
    if arm_name == "baseline_llm_judge":
        return run_llm_judge(
            repo_dir,
            pair.contract,
            client,
            data_relpath=pair.fault_case.data_relpath,
        )
    raise ValueError(f"Unknown auditor arm {arm_name!r}; expected one of {ALL_ARMS}")


def _to_pipeline_verdict(
    pair: BenchmarkPair,
    repo_dir: Path,
    *,
    is_buggy: bool,
    outcome: AuditorOutcome,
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
    )


def compare_auditors(
    pairs: tuple[BenchmarkPair, ...],
    *,
    client: ModelClient | None = None,
    arms: tuple[str, ...] = ALL_ARMS,
    max_turns: int = 3,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    provider_label: str = "unspecified",
    model_label: str = "unspecified",
) -> BenchmarkComparisonReport:
    """Run selected auditor arms head-to-head across every paired clean and buggy repo."""
    if not pairs:
        raise ValueError("pairs must contain at least one BenchmarkPair")
    if not arms:
        raise ValueError("arms must contain at least one auditor arm name")
    unknown = [a for a in arms if a not in ALL_ARMS]
    if unknown:
        raise ValueError(f"Unknown auditor arm(s): {unknown}; expected subset of {ALL_ARMS}")

    arm_results: list[ArmComparisonResult] = []
    fault_cases = tuple(p.fault_case for p in pairs)
    clean_repos = tuple(p.clean_repo for p in pairs)

    for arm in arms:
        outcomes_by_repo: dict[Path, AuditorOutcome] = {}
        verdicts: list[PipelineVerdict] = []
        t0 = time.monotonic()

        for pair in pairs:
            for repo_dir, is_buggy in ((pair.buggy_repo, True), (pair.clean_repo, False)):
                outcome = _run_single_arm_on_repo(
                    arm,
                    repo_dir,
                    pair,
                    client,
                    max_turns=max_turns,
                    preferred_backend=preferred_backend,
                    strict_isolation=strict_isolation,
                )
                outcomes_by_repo[repo_dir] = outcome
                verdicts.append(
                    _to_pipeline_verdict(pair, repo_dir, is_buggy=is_buggy, outcome=outcome)
                )

        wall_total = round(time.monotonic() - t0, 4)
        error_count = sum(1 for o in outcomes_by_repo.values() if o.status == VerdictStatus.ERROR)
        calibration: CalibrationReport | None = None
        error_detail = ""
        def _lookup_status(
            repo: Path, table: dict[Path, AuditorOutcome] = outcomes_by_repo
        ) -> VerdictStatus:
            return table[repo].status

        try:
            calibration = calibrate_auditor(
                auditor_name=arm,
                auditor_fn=_lookup_status,
                fault_cases=fault_cases,
                clean_repos=clean_repos,
            )
        except RuntimeError as exc:
            error_detail = str(exc)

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
            )
        )

    iso_label = "strict_container" if strict_isolation else "subprocess_clean"
    return BenchmarkComparisonReport(
        provider=provider_label,
        model_name=model_label,
        isolation_mode=iso_label,
        max_turns=max_turns,
        total_pairs=len(pairs),
        total_pipelines=2 * len(pairs),
        arms=tuple(arm_results),
    )
