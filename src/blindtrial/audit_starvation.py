"""Stripped lean Audit Starvation guard (P0-24, Fakhreddine 2026, Wave A).

Reports worst-family recall ratio D_min / B, enforces a mandatory 5% uniform random
audit reserve floor with worker-identity checks, validates input mass conservation,
and refuses Horvitz-Thompson estimation whenever any propensity pi_k <= 0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from blindtrial.judge_calibration_guards import assert_independent_grader


class WorkerMismatchError(ValueError):
    """Raised when an audit policy calibrated for one worker is applied to another."""


@dataclass(frozen=True)
class StarvationReport:
    """Per-violation-type audit recall summary under fixed budget B."""

    budget_b: float
    aggregate_recall: float
    worst_type: str
    worst_type_recall: float
    worst_type_ratio: float
    severe_starvation: bool
    per_type_ratio: dict[str, float]


def _check_finite_real(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    return float(val)


def compute_starvation_report(
    *,
    per_type_recall: Mapping[str, float],
    type_weights: Mapping[str, float],
    budget_b: float,
    severe_ratio_cutoff: float = 0.45,
) -> StarvationReport:
    """Compute aggregate recall, worst-type recall, D_min / B, and severe starvation flag."""
    b = _check_finite_real(budget_b, "budget_b")
    if not (0.0 < b <= 1.0):
        raise ValueError(f"budget_b must lie in (0, 1], got {b}")
    if not per_type_recall or set(per_type_recall) != set(type_weights):
        raise ValueError("per_type_recall and type_weights must be non-empty with identical keys")

    w_sum = 0.0
    agg = 0.0
    ratios: dict[str, float] = {}
    for t, rec_raw in per_type_recall.items():
        rec = _check_finite_real(rec_raw, f"per_type_recall[{t}]")
        wt = _check_finite_real(type_weights[t], f"type_weights[{t}]")
        if not (0.0 <= rec <= 1.0) or wt < 0.0:
            raise ValueError(f"Invalid recall/weight for type {t}: recall={rec}, weight={wt}")
        w_sum += wt
        agg += wt * rec
        ratios[t] = rec / b
    if abs(w_sum - 1.0) > 1e-9:
        raise ValueError(f"type_weights must sum to 1.0, got {w_sum}")

    worst_t = min(per_type_recall, key=lambda k: float(per_type_recall[k]))
    worst_rec = float(per_type_recall[worst_t])
    worst_ratio = worst_rec / b
    return StarvationReport(
        budget_b=b,
        aggregate_recall=agg,
        worst_type=worst_t,
        worst_type_recall=worst_rec,
        worst_type_ratio=worst_ratio,
        severe_starvation=bool(worst_ratio <= severe_ratio_cutoff),
        per_type_ratio=ratios,
    )


def apply_random_reserve_floor(
    stratum_probs: Sequence[float],
    stratum_masses: Sequence[float],
    *,
    budget_b: float,
    eps_floor: float = 0.05,
    calibrated_worker_id: str | None = None,
    active_worker_id: str | None = None,
    generator_id: str | None = None,
    grader_id: str | None = None,
) -> list[float]:
    """Mix targeted stratum audit probabilities with a mandatory >= 5% uniform random floor."""
    b = _check_finite_real(budget_b, "budget_b")
    eps = _check_finite_real(eps_floor, "eps_floor")
    if not (0.0 < b <= 1.0):
        raise ValueError(f"budget_b must lie in (0, 1], got {b}")
    if eps < 0.05 or eps > 1.0:
        raise ValueError(f"eps_floor must lie in [0.05, 1.0] to protect novel classes, got {eps}")
    if calibrated_worker_id is not None and active_worker_id is not None:
        if calibrated_worker_id != active_worker_id:
            raise WorkerMismatchError(
                f"Audit policy calibrated for '{calibrated_worker_id}' cannot transfer to "
                f"'{active_worker_id}' without recalibration."
            )
    if generator_id is not None and grader_id is not None:
        assert_independent_grader(generator_id, grader_id)

    if len(stratum_probs) == 0 or len(stratum_probs) != len(stratum_masses):
        raise ValueError("stratum_probs and stratum_masses must be non-empty and equal length")

    probs = [_check_finite_real(p, f"stratum_probs[{i}]") for i, p in enumerate(stratum_probs)]
    masses = [_check_finite_real(m, f"stratum_masses[{i}]") for i, m in enumerate(stratum_masses)]
    if any(p < 0.0 or p > 1.0 for p in probs):
        raise ValueError("All stratum_probs must lie in [0, 1]")
    if any(m < 0.0 for m in masses):
        raise ValueError("All stratum_masses must be >= 0")
    mass_sum = sum(masses)
    if abs(mass_sum - 1.0) > 1e-9:
        raise ValueError(f"stratum_masses must sum to 1.0, got {mass_sum}")

    # Normalize targeted component to budget b if needed, then mix (1 - eps) * pi + eps * b
    spent = sum(m * p for m, p in zip(masses, probs, strict=True))
    scale = 1.0 if spent <= b + 1e-12 else (b / spent)
    out = [min(1.0, (1.0 - eps) * (p * scale) + eps * b) for p in probs]
    return out


def estimate_horvitz_thompson_recall(
    violation_audited_hits: Sequence[int | float],
    propensities: Sequence[float],
) -> float:
    """Unbiased Horvitz-Thompson recall estimator; refuses pi_k <= 0 or non-finite inputs."""
    if len(violation_audited_hits) == 0 or len(violation_audited_hits) != len(propensities):
        raise ValueError("violation_audited_hits and propensities must be non-empty equal length")
    num = 0.0
    den = 0.0
    for i, (hit_raw, pi_raw) in enumerate(zip(violation_audited_hits, propensities, strict=True)):
        hit = _check_finite_real(hit_raw, f"hit[{i}]")
        pi = _check_finite_real(pi_raw, f"propensity[{i}]")
        if hit not in (0.0, 1.0):
            raise ValueError(f"hit[{i}] must be 0 or 1, got {hit_raw!r}")
        if pi <= 0.0 or pi > 1.0:
            raise ValueError(f"propensity[{i}] must be strictly positive in (0, 1], got {pi}")
        inv_p = 1.0 / pi
        num += hit * inv_p
        den += inv_p
    return num / den


__all__ = [
    "StarvationReport",
    "WorkerMismatchError",
    "apply_random_reserve_floor",
    "compute_starvation_report",
    "estimate_horvitz_thompson_recall",
]
