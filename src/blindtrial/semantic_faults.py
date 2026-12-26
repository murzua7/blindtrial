"""Pipeline-level semantic fault verification and meta-audit calibration (H05).

Every semantic fault used to grade an auditor must first pass `verify_silent_fault`:
1. Both clean and faulty pipelines exit with code 0 and identical sets of finite metrics
   (confirming the fault is genuinely silent rather than a crash or schema change).
2. At least one declared scientific metric shifts beyond `min_metric_shift`
   (confirming the fault is non-equivalent).
3. Source files contain zero giveaway fault comments (`silent bug`, `planted bug`).

Every kill rate, false-positive rate, and per-family recall carries exact pure-Python
Clopper-Pearson binomial confidence bounds so small suites never hide uncertainty.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from blindtrial.sandbox import (
    DEFAULT_DOCKER_IMAGE,
    IsolationMode,
    run_target_script_isolated,
    verify_witness,
)
from blindtrial.spec import VerdictStatus, WitnessScript, assert_finite_mapping, hash_directory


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
    clean_value: float | None
    faulty_value: float | None
    abs_shift: float | None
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
    false_positive_rate: float | None
    per_family_recall: dict[str, float]
    underpowered_warning: bool
    fpr_ci_low: float | None = None
    fpr_ci_high: float | None = None
    per_family_counts: dict[str, tuple[int, int]] = field(default_factory=dict)
    per_family_ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    inconclusive_count: int = 0


def _binomial_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_c = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(log_c + k * math.log(p) + (n - k) * math.log(1.0 - p))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Return exact two-sided (1 - alpha) Clopper-Pearson confidence interval for k/n."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an int (not bool), got {k!r}")
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int (not bool), got {n!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError(f"alpha must be a float (not bool), got {alpha!r}")
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must lie in [0, {n}], got {k}")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and lie in (0, 1), got {alpha}")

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
        if not out_path.is_file():
            raise RuntimeError(f"Pipeline exited 0 without writing --out file {out_path.name}")
        raw = json.loads(out_path.read_text(encoding="utf-8"))
        return assert_finite_mapping(raw, context=f"metrics({repo_dir.name})")


def _check_no_giveaway_comments(repo_dir: Path) -> str | None:
    forbidden = ("silent bug", "planted bug", "injected fault")
    for py_path in sorted(repo_dir.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        low = py_path.read_text(encoding="utf-8").lower()
        for token in forbidden:
            if token in low:
                return f"Giveaway token {token!r} found in {py_path.name}"
    return None


def verify_silent_fault(
    case: SilentFaultCase,
    *,
    sandboxed: bool = False,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    timeout_seconds: float = 30.0,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
) -> FaultCheckResult:
    """Confirm a planted fault exits cleanly (code 0), matches schema, and shifts output."""
    if isinstance(case.min_metric_shift, bool) or not math.isfinite(case.min_metric_shift):
        raise ValueError("min_metric_shift must be finite real")
    if case.min_metric_shift <= 0.0:
        raise ValueError("min_metric_shift must be > 0")

    giveaway = _check_no_giveaway_comments(case.faulty_repo)
    if giveaway is not None:
        return FaultCheckResult(
            case_name=case.name,
            is_valid_silent_fault=False,
            clean_value=None,
            faulty_value=None,
            abs_shift=None,
            detail=giveaway,
        )

    try:
        if hash_directory(case.clean_repo) == hash_directory(case.faulty_repo):
            return FaultCheckResult(
                case_name=case.name,
                is_valid_silent_fault=False,
                clean_value=None,
                faulty_value=None,
                abs_shift=0.0,
                detail=(
                    "Equivalent/dead mutant: clean_repo and faulty_repo have identical "
                    "SHA-256 hashes (zero fault)"
                ),
            )
    except OSError as exc:
        return FaultCheckResult(
            case_name=case.name,
            is_valid_silent_fault=False,
            clean_value=None,
            faulty_value=None,
            abs_shift=None,
            detail=f"Fault validation failed hashing repos: {exc}",
        )

    def _run_once(repo: Path) -> dict[str, float]:
        if sandboxed:
            return run_target_script_isolated(
                repo,
                case.script_relpath,
                case.data_relpath,
                seed=case.seed,
                timeout_seconds=timeout_seconds,
                preferred_backend=preferred_backend,
                strict_isolation=strict_isolation,
                docker_image=docker_image,
                require_digest_pin=require_digest_pin,
            )
        return _run_target_metrics(
            repo,
            case.script_relpath,
            case.data_relpath,
            case.seed,
            timeout_s=timeout_seconds,
        )

    try:
        clean_m = _run_once(case.clean_repo)
        clean_m2 = _run_once(case.clean_repo)
        faulty_m = _run_once(case.faulty_repo)
        faulty_m2 = _run_once(case.faulty_repo)
    except (
        OSError,
        RuntimeError,
        ValueError,
        json.JSONDecodeError,
        subprocess.TimeoutExpired,
    ) as exc:
        return FaultCheckResult(
            case_name=case.name,
            is_valid_silent_fault=False,
            clean_value=None,
            faulty_value=None,
            abs_shift=None,
            detail=f"Fault validation failed: {exc}",
        )

    if set(clean_m.keys()) != set(clean_m2.keys()) or any(
        abs(clean_m[k] - clean_m2[k]) > 1e-12 for k in clean_m
    ):
        return FaultCheckResult(
            case_name=case.name,
            is_valid_silent_fault=False,
            clean_value=None,
            faulty_value=None,
            abs_shift=None,
            detail="clean_repo is non-deterministic across two fixed-seed runs",
        )
    if set(faulty_m.keys()) != set(faulty_m2.keys()) or any(
        abs(faulty_m[k] - faulty_m2[k]) > 1e-12 for k in faulty_m
    ):
        return FaultCheckResult(
            case_name=case.name,
            is_valid_silent_fault=False,
            clean_value=None,
            faulty_value=None,
            abs_shift=None,
            detail="faulty_repo is non-deterministic across two fixed-seed runs",
        )

    if set(clean_m.keys()) != set(faulty_m.keys()):
        return FaultCheckResult(
            case_name=case.name,
            is_valid_silent_fault=False,
            clean_value=None,
            faulty_value=None,
            abs_shift=None,
            detail=(
                f"Metric key schema mismatch between clean {sorted(clean_m.keys())} "
                f"and faulty {sorted(faulty_m.keys())}"
            ),
        )

    if case.watched_metric not in clean_m:
        return FaultCheckResult(
            case_name=case.name,
            is_valid_silent_fault=False,
            clean_value=None,
            faulty_value=None,
            abs_shift=None,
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


def verify_witness_discriminates(
    clean_repo: Path,
    buggy_repo: Path,
    witness: WitnessScript,
    *,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    timeout_seconds: float = 30.0,
    require_target_execution: bool = False,
    opaque_target: bool = False,
    parallel_double_replay: bool = False,
    target_script_relpath: str = "run.py",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
) -> tuple[bool, VerdictStatus, VerdictStatus]:
    """Check that a convicting witness convicts `buggy_repo` while PASSING `clean_repo`."""
    bug_v = verify_witness(
        buggy_repo,
        witness,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        timeout_seconds=timeout_seconds,
        double_replay=True,
        parallel_double_replay=parallel_double_replay,
        require_target_execution=require_target_execution,
        opaque_target=opaque_target,
        target_script_relpath=target_script_relpath,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
    )
    clean_v = verify_witness(
        clean_repo,
        witness,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        timeout_seconds=timeout_seconds,
        double_replay=True,
        parallel_double_replay=parallel_double_replay,
        require_target_execution=require_target_execution,
        opaque_target=opaque_target,
        target_script_relpath=target_script_relpath,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
    )
    discriminates = (bug_v.status == VerdictStatus.CONVICT) and (
        clean_v.status == VerdictStatus.PASS
    )
    return discriminates, bug_v.status, clean_v.status


def calibrate_auditor(
    auditor_name: str,
    auditor_fn: Callable[[Path], VerdictStatus],
    fault_cases: tuple[SilentFaultCase, ...],
    *,
    clean_repos: tuple[Path, ...] = (),
    alpha: float = 0.05,
    skip_fault_validation: bool = False,
    allow_inconclusive: bool = False,
) -> CalibrationReport:
    """Measure an auditor's Semantic Fault Kill Rate and false-positive rate with exact CIs."""
    if not fault_cases:
        raise ValueError("fault_cases must contain at least one SilentFaultCase")

    family_hits: dict[str, int] = {}
    family_totals: dict[str, int] = {}
    killed = 0
    inconclusive_count = 0

    for case in fault_cases:
        if not skip_fault_validation:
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
        if verdict == VerdictStatus.INCONCLUSIVE:
            inconclusive_count += 1
            if not allow_inconclusive:
                raise RuntimeError(
                    f"Auditor {auditor_name!r} returned INCONCLUSIVE on fault case {case.name!r}; "
                    "refusing to silently score non-reproducible run as a clean miss"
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
        if clean_verdict == VerdictStatus.INCONCLUSIVE:
            inconclusive_count += 1
            if not allow_inconclusive:
                raise RuntimeError(
                    f"Auditor {auditor_name!r} returned INCONCLUSIVE on clean repo {repo.name!r}"
                )
        if clean_verdict == VerdictStatus.CONVICT:
            clean_fp += 1

    total = len(fault_cases)
    ci_low, ci_high = clopper_pearson_ci(killed, total, alpha=alpha)
    per_family_recall: dict[str, float] = {}
    per_family_counts: dict[str, tuple[int, int]] = {}
    per_family_ci: dict[str, tuple[float, float]] = {}
    for fam, cnt in sorted(family_totals.items()):
        hits = family_hits.get(fam, 0)
        per_family_recall[fam] = hits / cnt
        per_family_counts[fam] = (hits, cnt)
        per_family_ci[fam] = clopper_pearson_ci(hits, cnt, alpha=alpha)

    if clean_repos:
        fp_rate: float | None = clean_fp / len(clean_repos)
        fpr_lo, fpr_hi = clopper_pearson_ci(clean_fp, len(clean_repos), alpha=alpha)
        fpr_ci_low: float | None = fpr_lo
        fpr_ci_high: float | None = fpr_hi
    else:
        fp_rate = None
        fpr_ci_low = None
        fpr_ci_high = None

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
        per_family_recall=per_family_recall,
        underpowered_warning=(total < 12 or len(clean_repos) < 6),
        fpr_ci_low=fpr_ci_low,
        fpr_ci_high=fpr_ci_high,
        per_family_counts=per_family_counts,
        per_family_ci=per_family_ci,
        inconclusive_count=inconclusive_count,
    )
