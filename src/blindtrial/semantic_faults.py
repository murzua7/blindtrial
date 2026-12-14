"""Pipeline-level semantic fault verification and meta-audit calibration (H05).

Every semantic fault used to grade an auditor must first pass `verify_silent_fault`:
1. Both clean and faulty pipelines exit with code 0 and finite numeric metrics
   (confirming the fault is genuinely silent rather than a crash).
2. At least one declared scientific metric shifts beyond `min_metric_shift`
   (confirming the fault is non-equivalent).

Every kill rate carries exact Clopper-Pearson binomial confidence bounds computed in pure
Python so small calibration suites cannot hide statistical uncertainty.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from blindtrial.spec import VerdictStatus, assert_finite_mapping


class FaultFamily(StrEnum):
    DATA_LEAKAGE = "data_leakage"
    EVALUATION_SHORTCUT = "evaluation_shortcut"
    FORMULA_OR_LAG = "formula_or_lag"
    CONSERVATION_OR_SCALE = "conservation_or_scale"


@dataclass(frozen=True)
class SilentFaultCase:
    """One paired clean-versus-faulty experimental repository for auditor calibration."""

    name: str
    family: FaultFamily
    clean_repo: Path
    faulty_repo: Path
    script_relpath: str
    data_relpath: str
    watched_metric: str
    min_metric_shift: float = 1e-6
    seed: int = 0


@dataclass(frozen=True)
class FaultCheckResult:
    case_name: str
    is_valid_silent_fault: bool
    clean_value: float
    faulty_value: float
    abs_shift: float
    detail: str


@dataclass(frozen=True)
class CalibrationReport:
    """Meta-audit calibration summary with exact Clopper-Pearson 95% confidence bounds."""

    auditor_name: str
    killed: int
    total_faults: int
    kill_rate: float
    ci_low: float
    ci_high: float
    clean_false_positives: int
    total_clean: int
    false_positive_rate: float
    per_family_recall: dict[str, float]
    underpowered_warning: bool


def _binomial_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_c = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(log_c + k * math.log(p) + (n - k) * math.log(1.0 - p))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Return exact two-sided (1 - alpha) Clopper-Pearson confidence interval for k/n."""
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must lie in [0, {n}], got {k}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    half_alpha = alpha / 2.0

    if k == 0:
        low = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            upper_tail = sum(_binomial_pmf(i, n, mid) for i in range(k, n + 1))
            if upper_tail < half_alpha:
                lo = mid
            else:
                hi = mid
        low = 0.5 * (lo + hi)

    if k == n:
        high = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            lower_tail = sum(_binomial_pmf(i, n, mid) for i in range(0, k + 1))
            if lower_tail < half_alpha:
                hi = mid
            else:
                lo = mid
        high = 0.5 * (lo + hi)

    return low, high


def _run_target_metrics(
    repo_dir: Path, script_relpath: str, data_relpath: str, seed: int, timeout_s: float = 30.0
) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="bt_sf_") as td:
        out_path = Path(td) / "metrics.json"
        cmd = [
            sys.executable,
            "-I",
            str(repo_dir / script_relpath),
            "--data",
            str(repo_dir / data_relpath),
            "--out",
            str(out_path),
            "--seed",
            str(seed),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Pipeline crashed with exit {proc.returncode} (not silent): "
                f"{proc.stderr.strip()[:200]}"
            )
        raw = json.loads(out_path.read_text(encoding="utf-8"))
        return assert_finite_mapping(raw, context=f"metrics({repo_dir.name})")


def verify_silent_fault(case: SilentFaultCase) -> FaultCheckResult:
    """Confirm a planted fault exits cleanly (code 0) yet measurably shifts scientific output."""
    if not math.isfinite(case.min_metric_shift) or case.min_metric_shift <= 0.0:
        raise ValueError("min_metric_shift must be finite and > 0")
    try:
        clean_m = _run_target_metrics(
            case.clean_repo, case.script_relpath, case.data_relpath, case.seed
        )
        faulty_m = _run_target_metrics(
            case.faulty_repo, case.script_relpath, case.data_relpath, case.seed
        )
    except (RuntimeError, ValueError, json.JSONDecodeError, subprocess.TimeoutExpired) as exc:
        return FaultCheckResult(
            case_name=case.name,
            is_valid_silent_fault=False,
            clean_value=math.nan,
            faulty_value=math.nan,
            abs_shift=math.nan,
            detail=f"Fault validation failed: {exc}",
        )

    if case.watched_metric not in clean_m or case.watched_metric not in faulty_m:
        return FaultCheckResult(
            case_name=case.name,
            is_valid_silent_fault=False,
            clean_value=math.nan,
            faulty_value=math.nan,
            abs_shift=math.nan,
            detail=f"Watched metric {case.watched_metric!r} missing from pipeline output",
        )

    c_val = clean_m[case.watched_metric]
    f_val = faulty_m[case.watched_metric]
    shift = abs(f_val - c_val)
    valid = shift >= case.min_metric_shift
    detail = (
        f"Verified silent fault (exit 0, shift={shift:.6g} >= {case.min_metric_shift:.6g})"
        if valid
        else f"Equivalent/dead mutant (shift={shift:.6g} < {case.min_metric_shift:.6g})"
    )
    return FaultCheckResult(
        case_name=case.name,
        is_valid_silent_fault=valid,
        clean_value=c_val,
        faulty_value=f_val,
        abs_shift=shift,
        detail=detail,
    )


def calibrate_auditor(
    auditor_name: str,
    auditor_fn: Callable[[Path], VerdictStatus],
    fault_cases: tuple[SilentFaultCase, ...],
    *,
    clean_repos: tuple[Path, ...] = (),
    alpha: float = 0.05,
) -> CalibrationReport:
    """Measure an auditor's Semantic Fault Kill Rate and false-positive rate with exact CI."""
    if not fault_cases:
        raise ValueError("fault_cases must contain at least one SilentFaultCase")

    family_hits: dict[str, int] = {}
    family_totals: dict[str, int] = {}
    killed = 0

    for case in fault_cases:
        check = verify_silent_fault(case)
        if not check.is_valid_silent_fault:
            raise ValueError(f"Invalid calibration case {case.name!r}: {check.detail}")
        fam = case.family.value
        family_totals[fam] = family_totals.get(fam, 0) + 1
        verdict = auditor_fn(case.faulty_repo)
        if verdict == VerdictStatus.ERROR:
            raise RuntimeError(
                f"Auditor {auditor_name!r} returned ERROR on fault case {case.name!r}; "
                "refusing to silently score broken infrastructure as a missed bug"
            )
        if verdict == VerdictStatus.CONVICT:
            killed += 1
            family_hits[fam] = family_hits.get(fam, 0) + 1

    clean_fp = 0
    for repo in clean_repos:
        clean_verdict = auditor_fn(repo)
        if clean_verdict == VerdictStatus.ERROR:
            raise RuntimeError(
                f"Auditor {auditor_name!r} returned ERROR on clean repo {repo.name!r}"
            )
        if clean_verdict == VerdictStatus.CONVICT:
            clean_fp += 1

    total = len(fault_cases)
    ci_low, ci_high = clopper_pearson_ci(killed, total, alpha=alpha)
    per_family = {
        fam: family_hits.get(fam, 0) / cnt for fam, cnt in sorted(family_totals.items())
    }
    fp_rate = clean_fp / len(clean_repos) if clean_repos else 0.0
    return CalibrationReport(
        auditor_name=auditor_name,
        killed=killed,
        total_faults=total,
        kill_rate=killed / total,
        ci_low=ci_low,
        ci_high=ci_high,
        clean_false_positives=clean_fp,
        total_clean=len(clean_repos),
        false_positive_rate=fp_rate,
        per_family_recall=per_family,
        underpowered_warning=(total < 15),
    )
