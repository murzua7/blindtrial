"""TaskBoot task-clustered selective automation certification (Gan et al., ICLR 2027).

Zero third-party runtime dependencies: every statistical primitive (normal CDF/PPF,
regularized incomplete beta and inverse for exact Clopper-Pearson bounds, Student-t
quantiles, log-sum-exp, cluster bootstrap, and exact betting e-value martingale) is
implemented in exact 64-bit Python standard library math. When optional ``numpy`` is
installed, hot bootstrap and permutation loops accelerate automatically while keeping
an identical pure-stdlib fallback.

Implements:
- Algorithm 1 (TaskBoot): task-level cluster bootstrap over an empirical quantile grid
  with Bonferroni accounting and the ``k_min = 3`` error-bearing-task evidence switch,
  plus optional small-G corrections (``sqrt(G / (G - 1))`` and ``t_{G-1} / z``).
- Proposition 1: hard small-task floor ``G >= ceil(log(delta) / log(1 - alpha))``
  (``G >= 29`` at ``alpha = 0.10``, ``delta = 0.05``) and maximum certification bound.
- Proposition 2: exact rank-invariance verifier under strictly increasing warps.
- Appendix U exact betting e-value martingale certificate (Waudby-Smith & Ramdas, 2022)
  with predictable growth-rate bets averaged over random task permutations.
- Naive i.i.d. Clopper-Pearson baseline, ANOVA cluster ICC/DEFF diagnostics, and
  synthetic clustered benchmark generators.

All entry points reject ``NaN`` and ``Inf`` loudly with ``ValueError``.
"""

from __future__ import annotations

import bisect
import importlib
import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

Side = Literal["reject", "release"]
SmallGCorrection = Literal["none", "dof", "t_over_z"]

DEFAULT_ALPHA: float = 0.10
DEFAULT_DELTA: float = 0.05
DEFAULT_N_GRID: int = 40
DEFAULT_N_BOOT: int = 10_000
DEFAULT_K_MIN: int = 3
DEFAULT_BET_ORDERS: int = 64
DEFAULT_BET_CAP: float = 0.75

_SQRT_2: float = math.sqrt(2.0)
_SQRT_2PI: float = math.sqrt(2.0 * math.pi)


class InsufficientTasksError(ValueError):
    """Raised when task cluster count G violates Proposition 1's minimum floor."""


@dataclass(frozen=True)
class ClusterDiagnostics:
    """Cluster correlation and design-effect diagnostics for binary outcomes."""

    n_tasks: int
    n_samples: int
    mean_cluster_size: float
    size_weighted_mean_cluster_size: float
    max_cluster_size: int
    success_rate: float
    icc_rho: float
    deff: float
    n_eff: float
    predicted_naive_per_threshold_false_cert: float


@dataclass(frozen=True)
class TaskBootResult:
    """Result of TaskBoot, unswitched cluster bootstrap, or naive i.i.d. CP."""

    method: str
    certified: bool
    threshold: float | None
    threshold_index: int | None
    certified_coverage: float
    empirical_error: float | None
    n_tasks: int
    n_samples: int
    n_covered_samples: int
    n_covered_tasks: int
    n_error_tasks_at_selected: int
    switch_triggered_count: int
    switch_active_at_selected: bool
    prop1_min_tasks: int
    prop1_max_cert_prob: float
    alpha: float
    delta: float
    side: Side
    k_min: int
    small_g_correction: SmallGCorrection
    thresholds: tuple[float, ...]
    upper_bounds: tuple[float, ...]
    coverages: tuple[float, ...]


@dataclass(frozen=True)
class BettingResult:
    """Result of the exact finite-sample betting e-value martingale certificate."""

    certified: bool
    threshold: float | None
    threshold_index: int | None
    certified_coverage: float
    max_log_e_value: float
    log_threshold: float
    n_tasks: int
    n_samples: int
    max_attempts_per_task: int
    data_independent_grid: bool
    alpha: float
    delta: float
    side: Side
    n_orders: int
    thresholds: tuple[float, ...]
    log_e_values: tuple[float, ...]
    coverages: tuple[float, ...]


@dataclass(frozen=True)
class RankInvarianceEntry:
    """Exact comparison between baseline and strictly monotonically transformed scores."""

    name: str
    exact_match: bool
    coverage_diff: float
    max_upper_bound_diff: float
    threshold_index_match: bool
    error_task_count_match: bool


@dataclass(frozen=True)
class RankInvarianceReport:
    """Summary of Proposition 2 rank-invariance verification across transforms."""

    all_exact_match: bool
    baseline_coverage: float
    baseline_threshold_index: int | None
    entries: tuple[RankInvarianceEntry, ...]


# ---------------------------------------------------------------------------
# Pure-stdlib 64-bit special functions (zero scipy / zero numpy required)
# ---------------------------------------------------------------------------


def _normal_cdf(x: float) -> float:
    """Exact standard normal CDF Phi(x) via math.erfc."""
    return 0.5 * math.erfc(-x / _SQRT_2)


def _normal_ppf(p: float) -> float:
    """Exact standard normal quantile Phi^{-1}(p) via Acklam + Halley refinement."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1), got {p}")

    a1 = -3.969683028665376e01
    a2 = 2.209460984245205e02
    a3 = -2.759285104469687e02
    a4 = 1.383577518672690e02
    a5 = -3.066479806614716e01
    a6 = 2.506628277459239e00

    b1 = -5.447609879822406e01
    b2 = 1.615858368580409e02
    b3 = -1.556989798598866e02
    b4 = 6.680131188771972e01
    b5 = -1.328068155288572e01

    c1 = -7.784894002430293e-03
    c2 = -3.223964580411365e-01
    c3 = -2.400758277161838e00
    c4 = -2.549732539343734e00
    c5 = 4.374664141464968e00
    c6 = 2.938163982698783e00

    d1 = 7.784695709041462e-03
    d2 = 3.224671290700398e-01
    d3 = 2.445134137142996e00
    d4 = 3.754408661907416e00

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (
            (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6)
            * q
            / (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )

    # Two Halley refinement steps achieve full float64 precision (~1e-16).
    for _ in range(2):
        err = _normal_cdf(x) - p
        pdf = math.exp(-0.5 * x * x) / _SQRT_2PI
        if pdf == 0.0:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return x


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for the regularized incomplete beta."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m_f = float(m)
        m2 = 2.0 * m_f
        aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) in exact float64."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt) if log_bt > -745.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, max(0.0, bt * _betacf(a, b, x) / a))
    return min(1.0, max(0.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def _betaincinv(a: float, b: float, p: float) -> float:
    """Exact monotone inverse of I_x(a, b) = p via 64-step bisection."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lo = 0.0
    hi = 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _student_t_ppf(q: float, df: int) -> float:
    """Exact Student-t quantile via regularized incomplete beta inversion."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"q must lie strictly in (0, 1), got {q}")
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if q == 0.5:
        return 0.0
    if q < 0.5:
        return -_student_t_ppf(1.0 - q, df)
    x = _betaincinv(0.5 * float(df), 0.5, 2.0 * (1.0 - q))
    return math.sqrt(float(df) * (1.0 - x) / max(x, 1.0e-300))


def _logsumexp(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("values must be non-empty")
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def _try_load_numpy(use_numpy: bool) -> Any | None:
    if not use_numpy:
        return None
    try:
        return importlib.import_module("numpy")
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Input validation (accepts plain Python sequences AND optional numpy arrays)
# ---------------------------------------------------------------------------


def _is_int_like(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    # Accept numpy integer scalars without importing numpy.
    cls_name = type(value).__module__
    return cls_name == "numpy" and hasattr(value, "__index__")


def _is_real_like(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    cls_name = type(value).__module__
    return cls_name == "numpy" and hasattr(value, "__float__")


def _require_finite_scalar(name: str, value: Any) -> float:
    if not _is_real_like(value):
        raise ValueError(f"{name} must be a real finite number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_alpha_delta(alpha: float, delta: float) -> tuple[float, float]:
    alpha_f = _require_finite_scalar("alpha", alpha)
    delta_f = _require_finite_scalar("delta", delta)
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha_f}")
    if not (0.0 < delta_f < 1.0):
        raise ValueError(f"delta must lie strictly in (0, 1), got {delta_f}")
    return alpha_f, delta_f


def _validate_side(side: str) -> Side:
    if side == "reject":
        return "reject"
    if side == "release":
        return "release"
    raise ValueError(f"side must be 'reject' or 'release', got {side!r}")


def _to_1d_list(values: Any, name: str) -> list[Any]:
    if hasattr(values, "ndim"):
        if int(values.ndim) != 1:
            raise ValueError(f"{name} must be 1D, got shape {values.shape}")
        return list(values.tolist())
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a 1D sequence, not {type(values).__name__}")
    if not isinstance(values, Iterable):
        raise ValueError(f"{name} must be a 1D sequence, got {type(values).__name__}")
    items = list(values)
    for item in items:
        if isinstance(item, (list, tuple)) or (hasattr(item, "ndim") and int(item.ndim) > 0):
            raise ValueError(f"{name} must be 1D, found nested sequence")
    return items


def _validate_task_ids(task_ids: Any, expected_len: int) -> tuple[list[int], int]:
    items = _to_1d_list(task_ids, "task_ids")
    if len(items) != expected_len:
        raise ValueError(
            f"task_ids length ({len(items)}) must match scores length ({expected_len})"
        )
    if not items:
        raise ValueError("task_ids must be non-empty")

    mapping: dict[Any, int] = {}
    group_idx: list[int] = []
    for item in items:
        if item is None:
            raise ValueError("task_ids must not contain None values")
        if _is_real_like(item) and not _is_int_like(item):
            fval = float(item)
            if not math.isfinite(fval):
                raise ValueError("task_ids must not contain NaN or Inf values")
            key: Any = fval
        elif _is_int_like(item):
            key = int(item)
        else:
            key = item
        idx = mapping.get(key)
        if idx is None:
            idx = len(mapping)
            mapping[key] = idx
        group_idx.append(idx)
    return group_idx, len(mapping)


def _validate_binary_labels(labels: Any) -> list[int]:
    items = _to_1d_list(labels, "labels")
    if not items:
        raise ValueError("labels must be a non-empty 1D sequence")
    out: list[int] = []
    for item in items:
        if isinstance(item, bool):
            out.append(1 if item else 0)
            continue
        if not _is_real_like(item):
            raise ValueError("labels must be convertible to binary numeric values")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError("labels contains NaN or Inf; non-finite labels are strictly rejected")
        if fval == 0.0:
            out.append(0)
        elif fval == 1.0:
            out.append(1)
        else:
            raise ValueError("labels must contain only binary values 0 and 1")
    return out


def _validate_scores_labels_tasks(
    scores: Any,
    labels: Any,
    task_ids: Any,
) -> tuple[list[float], list[int], list[int], int]:
    raw_scores = _to_1d_list(scores, "scores")
    if not raw_scores:
        raise ValueError("scores must be a non-empty 1D sequence")
    scores_f: list[float] = []
    for item in raw_scores:
        if not _is_real_like(item):
            raise ValueError("scores must be convertible to float64")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError("scores contains NaN or Inf; non-finite scores are strictly rejected")
        scores_f.append(fval)

    labels_i = _validate_binary_labels(labels)
    if len(labels_i) != len(scores_f):
        raise ValueError(
            f"labels length ({len(labels_i)}) must match scores length ({len(scores_f)})"
        )
    group_idx, n_tasks = _validate_task_ids(task_ids, len(scores_f))
    return scores_f, labels_i, group_idx, n_tasks


# ---------------------------------------------------------------------------
# Proposition 1, exact Clopper-Pearson, and cluster diagnostics
# ---------------------------------------------------------------------------


def proposition1_min_tasks(
    alpha: float = DEFAULT_ALPHA,
    delta: float = DEFAULT_DELTA,
) -> int:
    """Return Proposition 1's minimum task count ceil(log(delta) / log(1 - alpha))."""
    alpha_f, delta_f = _validate_alpha_delta(alpha, delta)
    raw = math.log(delta_f) / math.log(1.0 - alpha_f)
    return int(math.ceil(raw))


def proposition1_max_cert_prob(
    n_tasks: int,
    alpha: float = DEFAULT_ALPHA,
    delta: float = DEFAULT_DELTA,
) -> float:
    """Return Proposition 1's upper bound min(1, delta * (1 - alpha)^(-G))."""
    if not _is_int_like(n_tasks):
        raise ValueError(f"n_tasks must be a positive integer, got {n_tasks!r}")
    g_int = int(n_tasks)
    if g_int < 1:
        raise ValueError(f"n_tasks must be >= 1, got {g_int}")
    alpha_f, delta_f = _validate_alpha_delta(alpha, delta)
    log_bound = math.log(delta_f) - g_int * math.log(1.0 - alpha_f)
    if log_bound >= 0.0:
        return 1.0
    return float(math.exp(log_bound))


def clopper_pearson_upper(k: int, n: int, gamma: float) -> float:
    """Exact one-sided (1 - gamma) Clopper-Pearson upper bound for k errors in n trials."""
    if not _is_int_like(k):
        raise ValueError(f"k must be an integer, got {k!r}")
    if not _is_int_like(n):
        raise ValueError(f"n must be an integer, got {n!r}")
    gamma_f = _require_finite_scalar("gamma", gamma)
    if not (0.0 < gamma_f < 1.0):
        raise ValueError(f"gamma must lie strictly in (0, 1), got {gamma_f}")
    k_int = int(k)
    n_int = int(n)
    if n_int < 0 or k_int < 0 or k_int > n_int:
        raise ValueError(f"invalid binomial counts k={k_int}, n={n_int}")
    if n_int == 0 or k_int == n_int:
        return 1.0
    if k_int == 0:
        return float(1.0 - math.exp(math.log(gamma_f) / float(n_int)))
    bound = _betaincinv(float(k_int + 1), float(n_int - k_int), 1.0 - gamma_f)
    if not math.isfinite(bound):
        raise RuntimeError(f"non-finite Clopper-Pearson bound for k={k_int}, n={n_int}")
    return min(1.0, max(0.0, bound))


def compute_cluster_diagnostics(
    labels: Any,
    task_ids: Any,
    *,
    delta: float = DEFAULT_DELTA,
    n_grid: int = DEFAULT_N_GRID,
) -> ClusterDiagnostics:
    """Compute one-way ANOVA ICC rho, design effect DEFF, effective sample size, and bridge rate."""
    delta_f = _require_finite_scalar("delta", delta)
    if not (0.0 < delta_f < 1.0):
        raise ValueError(f"delta must lie strictly in (0, 1), got {delta_f}")
    if not _is_int_like(n_grid) or int(n_grid) < 1:
        raise ValueError(f"n_grid must be an integer >= 1, got {n_grid!r}")
    n_grid_int = int(n_grid)

    labels_i = _validate_binary_labels(labels)
    group_idx, n_tasks = _validate_task_ids(task_ids, len(labels_i))
    n_samples = len(labels_i)

    counts = [0] * n_tasks
    sums = [0.0] * n_tasks
    for g, y in zip(group_idx, labels_i, strict=True):
        counts[g] += 1
        sums[g] += float(y)

    grand_mean = sum(sums) / float(n_samples)
    mean_cluster_size = float(n_samples) / float(n_tasks)
    sum_c2 = float(sum(c * c for c in counts))
    size_weighted_mean = sum_c2 / float(n_samples)
    max_cluster_size = max(counts)

    ss_total = sum((float(y) - grand_mean) ** 2 for y in labels_i)
    if n_tasks <= 1 or n_samples <= n_tasks or ss_total == 0.0:
        icc_rho = 0.0
    else:
        ss_between = sum(
            float(c) * ((s / float(c)) - grand_mean) ** 2
            for c, s in zip(counts, sums, strict=True)
        )
        ss_within = max(0.0, ss_total - ss_between)
        msb = ss_between / float(n_tasks - 1)
        msw = ss_within / float(n_samples - n_tasks)
        m0 = (float(n_samples) - sum_c2 / float(n_samples)) / float(n_tasks - 1)
        denom = msb + (m0 - 1.0) * msw
        icc_rho = 0.0 if denom <= 0.0 else min(1.0, max(-1.0, (msb - msw) / denom))

    deff = max(1.0, 1.0 + (size_weighted_mean - 1.0) * max(0.0, icc_rho))
    n_eff = float(n_samples) / deff
    z_crit = _normal_ppf(1.0 - delta_f / float(n_grid_int))
    predicted_naive = 1.0 - _normal_cdf(z_crit / math.sqrt(deff))

    return ClusterDiagnostics(
        n_tasks=n_tasks,
        n_samples=n_samples,
        mean_cluster_size=mean_cluster_size,
        size_weighted_mean_cluster_size=size_weighted_mean,
        max_cluster_size=max_cluster_size,
        success_rate=grand_mean,
        icc_rho=icc_rho,
        deff=deff,
        n_eff=n_eff,
        predicted_naive_per_threshold_false_cert=predicted_naive,
    )


# ---------------------------------------------------------------------------
# Quantile grid, per-task count tables, and bootstrap / betting engines
# ---------------------------------------------------------------------------


def _linspace_floats(start: float, stop: float, num: int) -> list[float]:
    if num == 1:
        return [start]
    step = (stop - start) / float(num - 1)
    return [start + step * float(i) for i in range(num)]


def _empirical_quantile_grid(scores: list[float], n_grid: int) -> list[float]:
    """Exact inverse empirical CDF F_n^{-1}(p) = s_(ceil(p*n) - 1) (Proposition 2)."""
    levels = _linspace_floats(0.02, 0.98, n_grid)
    sorted_scores = sorted(scores)
    n = len(sorted_scores)
    out: list[float] = []
    for lv in levels:
        idx = int(math.ceil(lv * float(n))) - 1
        idx = min(n - 1, max(0, idx))
        out.append(sorted_scores[idx])
    return out


def _per_task_counts(
    scores: list[float],
    labels: list[int],
    group_idx: list[int],
    n_tasks: int,
    thresholds: list[float],
    side: Side,
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute per-task covered counts N[g][m] and error counts K[g][m]."""
    n_grid = len(thresholds)
    n_mat = [[0.0] * n_grid for _ in range(n_tasks)]
    k_mat = [[0.0] * n_grid for _ in range(n_tasks)]

    if side == "reject":
        for s, y, g in zip(scores, labels, group_idx, strict=True):
            start = bisect.bisect_left(thresholds, s)
            if start < n_grid:
                n_mat[g][start] += 1.0
                if y == 1:
                    k_mat[g][start] += 1.0
        for g in range(n_tasks):
            acc_n = 0.0
            acc_k = 0.0
            row_n = n_mat[g]
            row_k = k_mat[g]
            for m in range(n_grid):
                acc_n += row_n[m]
                acc_k += row_k[m]
                row_n[m] = acc_n
                row_k[m] = acc_k
    else:
        for s, y, g in zip(scores, labels, group_idx, strict=True):
            end = bisect.bisect_right(thresholds, s) - 1
            if end >= 0:
                n_mat[g][end] += 1.0
                if y == 0:
                    k_mat[g][end] += 1.0
        for g in range(n_tasks):
            acc_n = 0.0
            acc_k = 0.0
            row_n = n_mat[g]
            row_k = k_mat[g]
            for m in range(n_grid - 1, -1, -1):
                acc_n += row_n[m]
                acc_k += row_k[m]
                row_n[m] = acc_n
                row_k[m] = acc_k

    return n_mat, k_mat


def _bootstrap_quantiles_stdlib(
    n_mat: list[list[float]],
    k_mat: list[list[float]],
    *,
    n_boot: int,
    q_level: float,
    seed: int,
) -> list[float]:
    """Pure-stdlib task-cluster bootstrap upper quantiles across all thresholds."""
    n_tasks = len(n_mat)
    n_grid = len(n_mat[0])
    rng = random.Random(seed)
    cols: list[list[float]] = [[] for _ in range(n_grid)]

    for _ in range(n_boot):
        counts = [0] * n_tasks
        for _ in range(n_tasks):
            counts[rng.randrange(n_tasks)] += 1
        active = [(g, float(w)) for g, w in enumerate(counts) if w > 0]
        for m in range(n_grid):
            bn = 0.0
            bk = 0.0
            for g, w in active:
                bn += w * n_mat[g][m]
                bk += w * k_mat[g][m]
            cols[m].append((bk / bn) if bn > 0.0 else 1.0)

    pos = q_level * float(n_boot - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - float(lo)
    out: list[float] = []
    for m in range(n_grid):
        col = sorted(cols[m])
        out.append(col[lo] if lo == hi else col[lo] + frac * (col[hi] - col[lo]))
    return out


def _bootstrap_quantiles(
    n_mat: list[list[float]],
    k_mat: list[list[float]],
    *,
    n_boot: int,
    q_level: float,
    seed: int | Any,
    use_numpy: bool = True,
    chunk_size: int = 5_000,
) -> list[float]:
    """Cluster bootstrap quantiles (vectorized via optional numpy, pure-stdlib fallback)."""
    np_mod = _try_load_numpy(use_numpy)
    if np_mod is None:
        if not _is_int_like(seed):
            raise ValueError("pure-stdlib bootstrap requires an integer seed")
        return _bootstrap_quantiles_stdlib(
            n_mat, k_mat, n_boot=n_boot, q_level=q_level, seed=int(seed)
        )

    if isinstance(seed, np_mod.random.Generator):
        rng = seed
    elif _is_int_like(seed):
        rng = np_mod.random.default_rng(int(seed))
    else:
        raise ValueError(f"seed must be an int or numpy Generator, got {seed!r}")

    n_arr = np_mod.asarray(n_mat, dtype=np_mod.float64)
    k_arr = np_mod.asarray(k_mat, dtype=np_mod.float64)
    n_tasks, n_grid = n_arr.shape
    ratios = np_mod.empty((n_boot, n_grid), dtype=np_mod.float64)

    offset_base = np_mod.arange(chunk_size, dtype=np_mod.int64)[:, None] * n_tasks
    done = 0
    while done < n_boot:
        cur = min(chunk_size, n_boot - done)
        idx = rng.integers(0, n_tasks, size=(cur, n_tasks), dtype=np_mod.int64)
        flat = (idx + offset_base[:cur]).ravel()
        weights = (
            np_mod.bincount(flat, minlength=cur * n_tasks)
            .reshape(cur, n_tasks)
            .astype(np_mod.float64)
        )
        boot_n = weights @ n_arr
        boot_k = weights @ k_arr
        safe_n = np_mod.where(boot_n > 0.0, boot_n, 1.0)
        ratios[done : done + cur] = np_mod.where(boot_n > 0.0, boot_k / safe_n, 1.0)
        done += cur

    pos = q_level * float(n_boot - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - float(lo)
    if lo == hi:
        part = np_mod.partition(ratios, lo, axis=0)
        return [float(x) for x in part[lo].tolist()]
    part = np_mod.partition(ratios, (lo, hi), axis=0)
    vals = part[lo] + frac * (part[hi] - part[lo])
    return [float(x) for x in vals.tolist()]


def _apply_small_g_correction(
    q_raw: list[float],
    sample_err: list[float],
    *,
    n_tasks: int,
    gamma: float,
    correction: SmallGCorrection,
) -> list[float]:
    if correction == "none":
        return list(q_raw)
    if n_tasks < 2:
        raise ValueError(f"small_g_correction={correction!r} requires n_tasks >= 2")
    if correction == "dof":
        factor = math.sqrt(float(n_tasks) / float(n_tasks - 1))
    elif correction == "t_over_z":
        if gamma >= 0.5:
            raise ValueError(
                "small_g_correction='t_over_z' requires per-grid tail level "
                f"gamma = delta / n_grid < 0.5 (so z_crit > 0), got gamma={gamma}"
            )
        z_crit = _normal_ppf(1.0 - gamma)
        t_crit = _student_t_ppf(1.0 - gamma, df=n_tasks - 1)
        factor = t_crit / z_crit
    else:
        raise ValueError(f"unknown small_g_correction: {correction!r}")
    return [
        min(1.0, err + factor * max(0.0, qr - err))
        for qr, err in zip(q_raw, sample_err, strict=True)
    ]


def _build_taskboot_result(
    *,
    method: str,
    thresholds: list[float],
    upper_bounds: list[float],
    n_mat: list[list[float]],
    k_mat: list[list[float]],
    switch_mask: list[bool],
    n_tasks: int,
    n_samples: int,
    alpha: float,
    delta: float,
    side: Side,
    k_min: int,
    small_g_correction: SmallGCorrection,
) -> TaskBootResult:
    n_grid = len(thresholds)
    total_n = [sum(n_mat[g][m] for g in range(n_tasks)) for m in range(n_grid)]
    total_k = [sum(k_mat[g][m] for g in range(n_tasks)) for m in range(n_grid)]
    coverages = [tn / float(n_samples) for tn in total_n]
    err_tasks = [sum(1 for g in range(n_tasks) if k_mat[g][m] > 0.0) for m in range(n_grid)]
    cov_tasks = [sum(1 for g in range(n_tasks) if n_mat[g][m] > 0.0) for m in range(n_grid)]

    certified_indices = [m for m, ub in enumerate(upper_bounds) if ub <= alpha]
    if not certified_indices:
        certified = False
        best_idx: int | None = None
        best_theta: float | None = None
        best_cov = 0.0
        emp_err: float | None = None
        n_cov_samples = 0
        n_cov_tasks = 0
        n_err_tasks = 0
        switch_at_sel = False
    else:
        certified = True
        max_cov = max(coverages[m] for m in certified_indices)
        best_idx = next(m for m in certified_indices if coverages[m] == max_cov)
        best_theta = thresholds[best_idx]
        best_cov = coverages[best_idx]
        n_cov_samples = int(round(total_n[best_idx]))
        n_cov_tasks = cov_tasks[best_idx]
        n_err_tasks = err_tasks[best_idx]
        emp_err = (total_k[best_idx] / total_n[best_idx]) if n_cov_samples > 0 else 1.0
        switch_at_sel = switch_mask[best_idx]

    return TaskBootResult(
        method=method,
        certified=certified,
        threshold=best_theta,
        threshold_index=best_idx,
        certified_coverage=best_cov,
        empirical_error=emp_err,
        n_tasks=n_tasks,
        n_samples=n_samples,
        n_covered_samples=n_cov_samples,
        n_covered_tasks=n_cov_tasks,
        n_error_tasks_at_selected=n_err_tasks,
        switch_triggered_count=sum(1 for flag in switch_mask if flag),
        switch_active_at_selected=switch_at_sel,
        prop1_min_tasks=proposition1_min_tasks(alpha, delta),
        prop1_max_cert_prob=proposition1_max_cert_prob(n_tasks, alpha, delta),
        alpha=alpha,
        delta=delta,
        side=side,
        k_min=k_min,
        small_g_correction=small_g_correction,
        thresholds=tuple(thresholds),
        upper_bounds=tuple(upper_bounds),
        coverages=tuple(coverages),
    )


# ---------------------------------------------------------------------------
# Public certification entry points
# ---------------------------------------------------------------------------


def taskboot_certify(
    scores: Any,
    labels: Any,
    task_ids: Any,
    *,
    alpha: float = DEFAULT_ALPHA,
    delta: float = DEFAULT_DELTA,
    side: Side = "reject",
    n_grid: int = DEFAULT_N_GRID,
    n_boot: int = DEFAULT_N_BOOT,
    k_min: int = DEFAULT_K_MIN,
    enforce_prop1_floor: bool = True,
    small_g_correction: SmallGCorrection = "none",
    seed: int | Any = 0,
    use_numpy: bool = True,
) -> TaskBootResult:
    """Certify a selective-automation threshold via Algorithm 1 (TaskBoot).

    Enforces Proposition 1's minimum task floor ``G >= ceil(log(delta)/log(1-alpha))``
    by default, raising ``InsufficientTasksError`` if violated. Set ``k_min = 0`` to
    reproduce the unswitched cluster bootstrap baseline.
    """
    alpha_f, delta_f = _validate_alpha_delta(alpha, delta)
    side_v = _validate_side(side)
    if not _is_int_like(n_grid) or int(n_grid) < 1:
        raise ValueError(f"n_grid must be an integer >= 1, got {n_grid!r}")
    if not _is_int_like(n_boot) or int(n_boot) < 1:
        raise ValueError(f"n_boot must be an integer >= 1, got {n_boot!r}")
    if not _is_int_like(k_min) or int(k_min) < 0:
        raise ValueError(f"k_min must be an integer >= 0, got {k_min!r}")
    if small_g_correction not in ("none", "dof", "t_over_z"):
        raise ValueError(
            f"small_g_correction must be 'none', 'dof', or 't_over_z', got {small_g_correction!r}"
        )

    n_grid_int = int(n_grid)
    n_boot_int = int(n_boot)
    k_min_int = int(k_min)

    scores_f, labels_i, group_idx, n_tasks = _validate_scores_labels_tasks(scores, labels, task_ids)
    if n_tasks < 2:
        raise InsufficientTasksError(
            f"TaskBoot requires at least 2 distinct task clusters, got G={n_tasks}"
        )

    min_tasks = proposition1_min_tasks(alpha_f, delta_f)
    if enforce_prop1_floor and n_tasks < min_tasks:
        max_prob = proposition1_max_cert_prob(n_tasks, alpha_f, delta_f)
        raise InsufficientTasksError(
            f"Proposition 1 violation: G={n_tasks} < G_min={min_tasks} "
            f"for alpha={alpha_f}, delta={delta_f} "
            f"(uniformly valid zero-error certification probability <= {max_prob:.4f})"
        )

    thresholds = _empirical_quantile_grid(scores_f, n_grid_int)
    n_mat, k_mat = _per_task_counts(scores_f, labels_i, group_idx, n_tasks, thresholds, side_v)

    gamma = delta_f / float(n_grid_int)
    q_level = 1.0 - gamma
    q_raw = _bootstrap_quantiles(
        n_mat,
        k_mat,
        n_boot=n_boot_int,
        q_level=q_level,
        seed=seed,
        use_numpy=use_numpy,
    )

    total_n = [sum(n_mat[g][m] for g in range(n_tasks)) for m in range(n_grid_int)]
    total_k = [sum(k_mat[g][m] for g in range(n_tasks)) for m in range(n_grid_int)]
    sample_err = [
        (total_k[m] / total_n[m]) if total_n[m] > 0.0 else 1.0 for m in range(n_grid_int)
    ]
    q_corr = _apply_small_g_correction(
        q_raw, sample_err, n_tasks=n_tasks, gamma=gamma, correction=small_g_correction
    )

    err_tasks = [sum(1 for g in range(n_tasks) if k_mat[g][m] > 0.0) for m in range(n_grid_int)]
    cov_tasks = [sum(1 for g in range(n_tasks) if n_mat[g][m] > 0.0) for m in range(n_grid_int)]
    switch_mask = [et < k_min_int for et in err_tasks]
    upper_bounds = list(q_corr)
    if k_min_int > 0:
        for m, switched in enumerate(switch_mask):
            if switched:
                cp_ub = clopper_pearson_upper(err_tasks[m], cov_tasks[m], gamma)
                upper_bounds[m] = max(upper_bounds[m], cp_ub)

    method_name = "taskboot" if k_min_int > 0 else "unswitched_bootstrap"
    return _build_taskboot_result(
        method=method_name,
        thresholds=thresholds,
        upper_bounds=upper_bounds,
        n_mat=n_mat,
        k_mat=k_mat,
        switch_mask=switch_mask,
        n_tasks=n_tasks,
        n_samples=len(scores_f),
        alpha=alpha_f,
        delta=delta_f,
        side=side_v,
        k_min=k_min_int,
        small_g_correction=small_g_correction,
    )


def naive_iid_cp_certify(
    scores: Any,
    labels: Any,
    task_ids: Any,
    *,
    alpha: float = DEFAULT_ALPHA,
    delta: float = DEFAULT_DELTA,
    side: Side = "reject",
    n_grid: int = DEFAULT_N_GRID,
) -> TaskBootResult:
    """Naive i.i.d. trajectory-level Clopper-Pearson baseline (Gan et al., Section 3)."""
    alpha_f, delta_f = _validate_alpha_delta(alpha, delta)
    side_v = _validate_side(side)
    if not _is_int_like(n_grid) or int(n_grid) < 1:
        raise ValueError(f"n_grid must be an integer >= 1, got {n_grid!r}")
    n_grid_int = int(n_grid)

    scores_f, labels_i, group_idx, n_tasks = _validate_scores_labels_tasks(scores, labels, task_ids)
    thresholds = _empirical_quantile_grid(scores_f, n_grid_int)
    n_mat, k_mat = _per_task_counts(scores_f, labels_i, group_idx, n_tasks, thresholds, side_v)
    gamma = delta_f / float(n_grid_int)

    upper_bounds = [
        clopper_pearson_upper(
            int(round(sum(k_mat[g][m] for g in range(n_tasks)))),
            int(round(sum(n_mat[g][m] for g in range(n_tasks)))),
            gamma,
        )
        for m in range(n_grid_int)
    ]
    return _build_taskboot_result(
        method="naive_iid_cp",
        thresholds=thresholds,
        upper_bounds=upper_bounds,
        n_mat=n_mat,
        k_mat=k_mat,
        switch_mask=[False] * n_grid_int,
        n_tasks=n_tasks,
        n_samples=len(scores_f),
        alpha=alpha_f,
        delta=delta_f,
        side=side_v,
        k_min=0,
        small_g_correction="none",
    )


def exact_betting_certify(
    scores: Any,
    labels: Any,
    task_ids: Any,
    *,
    alpha: float = DEFAULT_ALPHA,
    delta: float = DEFAULT_DELTA,
    side: Side = "reject",
    max_attempts_per_task: int,
    thresholds: Any | None = None,
    n_grid: int = DEFAULT_N_GRID,
    n_orders: int = DEFAULT_BET_ORDERS,
    bet_cap: float = DEFAULT_BET_CAP,
    seed: int | Any = 0,
    use_numpy: bool = True,
) -> BettingResult:
    """Exact finite-sample betting e-value martingale certificate (Appendix U)."""
    alpha_f, delta_f = _validate_alpha_delta(alpha, delta)
    side_v = _validate_side(side)
    if not _is_int_like(max_attempts_per_task) or int(max_attempts_per_task) < 1:
        raise ValueError(
            f"max_attempts_per_task must be an integer >= 1, got {max_attempts_per_task!r}"
        )
    max_m = int(max_attempts_per_task)
    if not _is_int_like(n_orders) or int(n_orders) < 1:
        raise ValueError(f"n_orders must be an integer >= 1, got {n_orders!r}")
    n_orders_int = int(n_orders)
    bet_cap_f = _require_finite_scalar("bet_cap", bet_cap)
    if not (0.0 < bet_cap_f < 1.0):
        raise ValueError(f"bet_cap must lie strictly in (0, 1), got {bet_cap_f}")

    scores_f, labels_i, group_idx, n_tasks = _validate_scores_labels_tasks(scores, labels, task_ids)
    counts = [0] * n_tasks
    for g in group_idx:
        counts[g] += 1
    observed_max = max(counts)
    if observed_max > max_m:
        raise ValueError(
            f"observed max attempts per task ({observed_max}) exceeds "
            f"max_attempts_per_task ({max_m}); boundedness Z_g in [0, 1] would fail"
        )

    if thresholds is None:
        if not _is_int_like(n_grid) or int(n_grid) < 1:
            raise ValueError(f"n_grid must be an integer >= 1, got {n_grid!r}")
        grid = _linspace_floats(0.02, 0.98, int(n_grid))
    else:
        raw_grid = _to_1d_list(thresholds, "thresholds")
        if not raw_grid:
            raise ValueError("thresholds must be a non-empty 1D sequence")
        grid = []
        for val in raw_grid:
            grid.append(_require_finite_scalar("thresholds", val))
        grid.sort()

    n_grid_int = len(grid)
    n_mat, k_mat = _per_task_counts(scores_f, labels_i, group_idx, n_tasks, grid, side_v)

    lam_upper = bet_cap_f / (1.0 - alpha_f)
    prior_second_moment = 0.25
    np_mod = _try_load_numpy(use_numpy)

    if np_mod is not None:
        n_arr = np_mod.asarray(n_mat, dtype=np_mod.float64)
        k_arr = np_mod.asarray(k_mat, dtype=np_mod.float64)
        x_arr = (alpha_f * n_arr - k_arr) / float(max_m)
        if isinstance(seed, np_mod.random.Generator):
            rng = seed
        elif _is_int_like(seed):
            rng = np_mod.random.default_rng(int(seed))
        else:
            raise ValueError(f"seed must be an int or numpy Generator, got {seed!r}")
        log_wealth = np_mod.empty((n_orders_int, n_grid_int), dtype=np_mod.float64)
        batch_size = min(n_orders_int, 16)
        done = 0
        while done < n_orders_int:
            cur = min(batch_size, n_orders_int - done)
            perms = np_mod.empty((cur, n_tasks), dtype=np_mod.int64)
            for r in range(cur):
                perms[r] = rng.permutation(n_tasks)
            x_ord = x_arr[perms]
            cum_x = np_mod.cumsum(x_ord, axis=1)
            cum_x2 = np_mod.cumsum(x_ord * x_ord, axis=1)
            prev_x = np_mod.zeros_like(x_ord)
            prev_x2 = np_mod.zeros_like(x_ord)
            if n_tasks > 1:
                prev_x[:, 1:, :] = cum_x[:, :-1, :]
                prev_x2[:, 1:, :] = cum_x2[:, :-1, :]
            lam = np_mod.clip(prev_x / (prior_second_moment + prev_x2), 0.0, lam_upper)
            log_wealth[done : done + cur] = np_mod.sum(np_mod.log1p(lam * x_ord), axis=1)
            done += cur
        max_lw = np_mod.max(log_wealth, axis=0)
        lse = max_lw + np_mod.log(np_mod.sum(np_mod.exp(log_wealth - max_lw[None, :]), axis=0))
        log_e_values = [float(v - math.log(float(n_orders_int))) for v in lse.tolist()]
    else:
        if not _is_int_like(seed):
            raise ValueError("pure-stdlib exact_betting_certify requires an integer seed")
        py_rng = random.Random(int(seed))
        x_mat = [
            [(alpha_f * n_mat[g][m] - k_mat[g][m]) / float(max_m) for m in range(n_grid_int)]
            for g in range(n_tasks)
        ]
        lw_cols: list[list[float]] = [[] for _ in range(n_grid_int)]
        order_base = list(range(n_tasks))
        for _ in range(n_orders_int):
            perm = list(order_base)
            py_rng.shuffle(perm)
            for m in range(n_grid_int):
                px = 0.0
                px2 = 0.0
                acc = 0.0
                for g in perm:
                    xg = x_mat[g][m]
                    lam_g = min(lam_upper, max(0.0, px / (prior_second_moment + px2)))
                    acc += math.log1p(lam_g * xg)
                    px += xg
                    px2 += xg * xg
                lw_cols[m].append(acc)
        log_orders = math.log(float(n_orders_int))
        log_e_values = [_logsumexp(col) - log_orders for col in lw_cols]

    log_threshold = math.log(float(n_grid_int) / delta_f)
    coverages = [
        sum(n_mat[g][m] for g in range(n_tasks)) / float(len(scores_f)) for m in range(n_grid_int)
    ]
    cert_indices = [m for m, le in enumerate(log_e_values) if le >= log_threshold]

    if not cert_indices:
        certified = False
        best_idx: int | None = None
        best_theta: float | None = None
        best_cov = 0.0
    else:
        certified = True
        max_cov = max(coverages[m] for m in cert_indices)
        best_idx = next(m for m in cert_indices if coverages[m] == max_cov)
        best_theta = grid[best_idx]
        best_cov = coverages[best_idx]

    return BettingResult(
        certified=certified,
        threshold=best_theta,
        threshold_index=best_idx,
        certified_coverage=best_cov,
        max_log_e_value=max(log_e_values),
        log_threshold=log_threshold,
        n_tasks=n_tasks,
        n_samples=len(scores_f),
        max_attempts_per_task=max_m,
        data_independent_grid=True,
        alpha=alpha_f,
        delta=delta_f,
        side=side_v,
        n_orders=n_orders_int,
        thresholds=tuple(grid),
        log_e_values=tuple(log_e_values),
        coverages=tuple(coverages),
    )


def verify_rank_invariance(
    scores: Any,
    labels: Any,
    task_ids: Any,
    transforms: Mapping[str, Callable[[Any], Any]],
    *,
    alpha: float = DEFAULT_ALPHA,
    delta: float = DEFAULT_DELTA,
    side: Side = "reject",
    n_grid: int = DEFAULT_N_GRID,
    n_boot: int = DEFAULT_N_BOOT,
    k_min: int = DEFAULT_K_MIN,
    enforce_prop1_floor: bool = True,
    seed: int = 0,
    use_numpy: bool = True,
) -> RankInvarianceReport:
    """Verify Proposition 2: exact rank invariance under strictly increasing transforms."""
    if not transforms:
        raise ValueError("transforms mapping must be non-empty")

    scores_f, labels_i, _, _ = _validate_scores_labels_tasks(scores, labels, task_ids)
    baseline = taskboot_certify(
        scores_f,
        labels_i,
        task_ids,
        alpha=alpha,
        delta=delta,
        side=side,
        n_grid=n_grid,
        n_boot=n_boot,
        k_min=k_min,
        enforce_prop1_floor=enforce_prop1_floor,
        seed=seed,
        use_numpy=use_numpy,
    )

    order = sorted(range(len(scores_f)), key=lambda i: scores_f[i])
    s_sorted = [scores_f[i] for i in order]
    np_mod = _try_load_numpy(use_numpy)

    entries: list[RankInvarianceEntry] = []
    for name, fn in transforms.items():
        arg = (
            np_mod.asarray(scores_f, dtype=np_mod.float64)
            if np_mod is not None
            else list(scores_f)
        )
        raw_t = fn(arg)
        t_list = _to_1d_list(raw_t, f"transform[{name}]")
        if len(t_list) != len(scores_f):
            raise ValueError(
                f"transform {name!r} changed score length from {len(scores_f)} to {len(t_list)}"
            )
        transformed: list[float] = []
        for v in t_list:
            transformed.append(_require_finite_scalar(f"transform[{name}]", v))

        t_sorted = [transformed[i] for i in order]
        for i in range(len(s_sorted) - 1):
            if s_sorted[i + 1] > s_sorted[i]:
                if t_sorted[i + 1] <= t_sorted[i]:
                    raise ValueError(
                        f"transform {name!r} is not strictly increasing on distinct scores"
                    )
            elif t_sorted[i + 1] != t_sorted[i]:
                raise ValueError(f"transform {name!r} broke equality on tied scores")

        res = taskboot_certify(
            transformed,
            labels_i,
            task_ids,
            alpha=alpha,
            delta=delta,
            side=side,
            n_grid=n_grid,
            n_boot=n_boot,
            k_min=k_min,
            enforce_prop1_floor=enforce_prop1_floor,
            seed=seed,
            use_numpy=use_numpy,
        )
        cov_diff = abs(res.certified_coverage - baseline.certified_coverage)
        max_ub_diff = max(
            abs(a - b)
            for a, b in zip(res.upper_bounds, baseline.upper_bounds, strict=True)
        )
        idx_match = res.threshold_index == baseline.threshold_index
        err_match = res.n_error_tasks_at_selected == baseline.n_error_tasks_at_selected
        exact = (cov_diff == 0.0) and (max_ub_diff == 0.0) and idx_match and err_match

        entries.append(
            RankInvarianceEntry(
                name=name,
                exact_match=exact,
                coverage_diff=cov_diff,
                max_upper_bound_diff=max_ub_diff,
                threshold_index_match=idx_match,
                error_task_count_match=err_match,
            )
        )

    return RankInvarianceReport(
        all_exact_match=all(e.exact_match for e in entries),
        baseline_coverage=baseline.certified_coverage,
        baseline_threshold_index=baseline.threshold_index,
        entries=tuple(entries),
    )


def evaluate_threshold_error(
    scores: Any,
    labels: Any,
    threshold: float,
    *,
    side: Side = "reject",
) -> tuple[float, float]:
    """Evaluate (coverage, realized_selective_error) on a held-out evaluation split."""
    side_v = _validate_side(side)
    theta_f = _require_finite_scalar("threshold", threshold)
    raw_scores = _to_1d_list(scores, "scores")
    if not raw_scores:
        raise ValueError("scores must be a non-empty 1D sequence")
    scores_f = [_require_finite_scalar("scores", v) for v in raw_scores]
    labels_i = _validate_binary_labels(labels)
    if len(labels_i) != len(scores_f):
        raise ValueError("labels length must match scores length")

    n_cov = 0
    n_err = 0
    for s, y in zip(scores_f, labels_i, strict=True):
        is_cov = (s <= theta_f) if side_v == "reject" else (s >= theta_f)
        if is_cov:
            n_cov += 1
            if (side_v == "reject" and y == 1) or (side_v == "release" and y == 0):
                n_err += 1
    cov = float(n_cov) / float(len(scores_f))
    if n_cov == 0:
        return 0.0, 0.0
    return cov, float(n_err) / float(n_cov)


# ---------------------------------------------------------------------------
# Pure-stdlib synthetic clustered benchmark generators
# ---------------------------------------------------------------------------


def _as_py_rng(rng: int | random.Random | Any) -> random.Random:
    if isinstance(rng, random.Random):
        return rng
    if _is_int_like(rng):
        return random.Random(int(rng))
    if hasattr(rng, "integers"):
        return random.Random(int(rng.integers(0, 2**63 - 1)))
    raise ValueError(f"rng must be an int, random.Random, or numpy Generator, got {type(rng)}")


def simulate_sparse_active_clusters(
    rng: int | random.Random | Any,
    *,
    n_tasks: int = 32,
    rollouts_per_task: int = 10,
    true_error: float = 0.105,
    rho: float = 0.80,
) -> tuple[list[float], list[int], list[int]]:
    """Simulate Gan et al. Table 6 sparse-active correlated clusters with exact ICC = rho."""
    e_f = _require_finite_scalar("true_error", true_error)
    rho_f = _require_finite_scalar("rho", rho)
    if not (0.0 < e_f < 1.0):
        raise ValueError(f"true_error must lie in (0, 1), got {e_f}")
    if not (0.0 <= rho_f <= 1.0):
        raise ValueError(f"rho must lie in [0, 1], got {rho_f}")
    if not _is_int_like(n_tasks) or int(n_tasks) < 2:
        raise ValueError(f"n_tasks must be an integer >= 2, got {n_tasks!r}")
    if not _is_int_like(rollouts_per_task) or int(rollouts_per_task) < 1:
        raise ValueError(f"rollouts_per_task must be an integer >= 1, got {rollouts_per_task!r}")
    n_tasks_int = int(n_tasks)
    rollouts_int = int(rollouts_per_task)

    py_rng = _as_py_rng(rng)
    q_active = e_f + rho_f * (1.0 - e_f)
    p_active = e_f / q_active
    scores: list[float] = []
    labels: list[int] = []
    task_ids: list[int] = []
    for g in range(n_tasks_int):
        is_active = py_rng.random() < p_active
        for _ in range(rollouts_int):
            y = 1 if (is_active and py_rng.random() < q_active) else 0
            scores.append(py_rng.random())
            labels.append(y)
            task_ids.append(g)
    return scores, labels, task_ids


def simulate_two_point_clusters(
    rng: int | random.Random | Any,
    *,
    n_tasks: int = 32,
    rollouts_per_task: int = 10,
    true_error: float = 0.105,
) -> tuple[list[float], list[int], list[int]]:
    """Simulate Gan et al. Proposition 1 / Table 6 two-point lower-bound clusters."""
    e_f = _require_finite_scalar("true_error", true_error)
    if not (0.0 < e_f < 1.0):
        raise ValueError(f"true_error must lie in (0, 1), got {e_f}")
    if not _is_int_like(n_tasks) or int(n_tasks) < 2:
        raise ValueError(f"n_tasks must be an integer >= 2, got {n_tasks!r}")
    if not _is_int_like(rollouts_per_task) or int(rollouts_per_task) < 1:
        raise ValueError(f"rollouts_per_task must be an integer >= 1, got {rollouts_per_task!r}")
    n_tasks_int = int(n_tasks)
    rollouts_int = int(rollouts_per_task)

    py_rng = _as_py_rng(rng)
    scores: list[float] = []
    labels: list[int] = []
    task_ids: list[int] = []
    for g in range(n_tasks_int):
        bad = 1 if py_rng.random() < e_f else 0
        for _ in range(rollouts_int):
            scores.append(py_rng.random())
            labels.append(bad)
            task_ids.append(g)
    return scores, labels, task_ids


def simulate_informative_clustered_judge(
    rng: int | random.Random | Any,
    *,
    n_tasks: int = 50,
    rollouts_per_task: int = 10,
    base_logit: float = -0.8,
    discrimination: float = 2.2,
    task_score_weight: float = 0.9,
    task_effect_std: float = 5.0,
) -> tuple[list[float], list[int], list[int]]:
    """Simulate Gan et al. Appendix B task-clustered judge with a certifiable region."""
    if not _is_int_like(n_tasks) or int(n_tasks) < 2:
        raise ValueError(f"n_tasks must be an integer >= 2, got {n_tasks!r}")
    if not _is_int_like(rollouts_per_task) or int(rollouts_per_task) < 1:
        raise ValueError(f"rollouts_per_task must be an integer >= 1, got {rollouts_per_task!r}")
    base_logit_f = _require_finite_scalar("base_logit", base_logit)
    disc_f = _require_finite_scalar("discrimination", discrimination)
    tsw_f = _require_finite_scalar("task_score_weight", task_score_weight)
    tes_f = _require_finite_scalar("task_effect_std", task_effect_std)
    if tes_f < 0.0:
        raise ValueError(f"task_effect_std must be >= 0, got {tes_f}")
    n_tasks_int = int(n_tasks)
    rollouts_int = int(rollouts_per_task)
    py_rng = _as_py_rng(rng)
    scores: list[float] = []
    labels: list[int] = []
    task_ids: list[int] = []
    for g in range(n_tasks_int):
        u_g = py_rng.gauss(0.0, tes_f)
        logit_y = min(30.0, max(-30.0, base_logit_f + u_g))
        p_y = 1.0 / (1.0 + math.exp(-logit_y))
        for _ in range(rollouts_int):
            y = 1 if py_rng.random() < p_y else 0
            eps = py_rng.gauss(0.0, 1.0)
            logit_s = min(
                30.0,
                max(-30.0, disc_f * (2.0 * float(y) - 1.0) + tsw_f * u_g + eps),
            )
            scores.append(1.0 / (1.0 + math.exp(-logit_s)))
            labels.append(y)
            task_ids.append(g)
    return scores, labels, task_ids


def _evaluate_null_trial_all_methods(
    scores: list[float],
    labels: list[int],
    task_ids: list[int],
    *,
    alpha: float,
    delta: float,
    n_grid: int,
    n_boot: int,
    k_min: int,
    seed: int | Any,
    use_numpy: bool = True,
) -> tuple[bool, bool, bool, bool]:
    """Evaluate naive CP, unswitched bootstrap, TaskBoot, and t_{G-1}/z on one null trial."""
    scores_f, labels_i, group_idx, n_tasks = _validate_scores_labels_tasks(scores, labels, task_ids)
    thresholds = _empirical_quantile_grid(scores_f, n_grid)
    n_mat, k_mat = _per_task_counts(scores_f, labels_i, group_idx, n_tasks, thresholds, "reject")
    gamma = delta / float(n_grid)
    q_level = 1.0 - gamma

    total_n = [sum(n_mat[g][m] for g in range(n_tasks)) for m in range(n_grid)]
    total_k = [sum(k_mat[g][m] for g in range(n_tasks)) for m in range(n_grid)]
    err_tasks = [sum(1 for g in range(n_tasks) if k_mat[g][m] > 0.0) for m in range(n_grid)]
    cov_tasks = [sum(1 for g in range(n_tasks) if n_mat[g][m] > 0.0) for m in range(n_grid)]

    naive_cert = any(
        clopper_pearson_upper(int(round(total_k[m])), int(round(total_n[m])), gamma) <= alpha
        for m in range(n_grid)
    )

    q_raw = _bootstrap_quantiles(
        n_mat, k_mat, n_boot=n_boot, q_level=q_level, seed=seed, use_numpy=use_numpy
    )
    unswitched_cert = any(q <= alpha for q in q_raw)

    sample_err = [(total_k[m] / total_n[m]) if total_n[m] > 0.0 else 1.0 for m in range(n_grid)]
    q_tz = _apply_small_g_correction(
        q_raw, sample_err, n_tasks=n_tasks, gamma=gamma, correction="t_over_z"
    )

    q_tb = list(q_raw)
    q_tb_tz = list(q_tz)
    for m in range(n_grid):
        if err_tasks[m] < k_min:
            cp_val = clopper_pearson_upper(err_tasks[m], cov_tasks[m], gamma)
            q_tb[m] = max(q_tb[m], cp_val)
            q_tb_tz[m] = max(q_tb_tz[m], cp_val)

    return (
        naive_cert,
        unswitched_cert,
        any(q <= alpha for q in q_tb),
        any(q <= alpha for q in q_tb_tz),
    )


def run_correlated_cluster_comparison(
    *,
    n_trials: int = 400,
    n_tasks: int = 32,
    rollouts_per_task: int = 10,
    rho: float = 0.80,
    alpha: float = DEFAULT_ALPHA,
    delta: float = DEFAULT_DELTA,
    true_error: float = 0.105,
    n_grid: int = DEFAULT_N_GRID,
    n_boot: int = DEFAULT_N_BOOT,
    k_min: int = DEFAULT_K_MIN,
    seed: int = 202701,
    use_numpy: bool = True,
) -> dict[str, float | int]:
    """Compare TaskBoot vs naive i.i.d. CP and unswitched bootstrap on correlated clusters."""
    alpha_f, delta_f = _validate_alpha_delta(alpha, delta)
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    py_rng = random.Random(seed)
    np_mod = _try_load_numpy(use_numpy)
    boot_seed: Any = (
        np_mod.random.default_rng(seed + 10_000) if np_mod is not None else seed + 10_000
    )

    naive_viol = 0
    unswitched_viol = 0
    taskboot_viol = 0
    taskboot_tz_viol = 0
    icc_vals: list[float] = []
    deff_vals: list[float] = []

    for trial_idx in range(n_trials):
        scores, labels, task_ids = simulate_sparse_active_clusters(
            py_rng,
            n_tasks=n_tasks,
            rollouts_per_task=rollouts_per_task,
            true_error=true_error,
            rho=rho,
        )
        diag = compute_cluster_diagnostics(labels, task_ids, delta=delta_f, n_grid=n_grid)
        if diag.success_rate > 0.0:
            icc_vals.append(diag.icc_rho)
            deff_vals.append(diag.deff)
        trial_seed = boot_seed if np_mod is not None else (seed + 10_000 + trial_idx)
        n_v, u_v, tb_v, tz_v = _evaluate_null_trial_all_methods(
            scores,
            labels,
            task_ids,
            alpha=alpha_f,
            delta=delta_f,
            n_grid=n_grid,
            n_boot=n_boot,
            k_min=k_min,
            seed=trial_seed,
            use_numpy=use_numpy,
        )
        naive_viol += int(n_v)
        unswitched_viol += int(u_v)
        taskboot_viol += int(tb_v)
        taskboot_tz_viol += int(tz_v)

    theoretical_deff = 1.0 + float(rollouts_per_task - 1) * rho
    z_crit = _normal_ppf(1.0 - delta_f / float(n_grid))
    predicted_bridge = 1.0 - _normal_cdf(z_crit / math.sqrt(theoretical_deff))

    return {
        "n_trials": int(n_trials),
        "n_tasks": int(n_tasks),
        "rollouts_per_task": int(rollouts_per_task),
        "target_rho": float(rho),
        "theoretical_deff": float(theoretical_deff),
        "mean_empirical_icc_nonzero_trials": (
            sum(icc_vals) / float(len(icc_vals)) if icc_vals else 0.0
        ),
        "mean_empirical_deff_nonzero_trials": (
            sum(deff_vals) / float(len(deff_vals)) if deff_vals else 1.0
        ),
        "alpha": alpha_f,
        "delta": delta_f,
        "true_error": float(true_error),
        "n_boot": int(n_boot),
        "k_min": int(k_min),
        "predicted_naive_per_threshold_bridge": predicted_bridge,
        "naive_iid_cp_violation_rate": float(naive_viol) / float(n_trials),
        "unswitched_bootstrap_violation_rate": float(unswitched_viol) / float(n_trials),
        "taskboot_violation_rate": float(taskboot_viol) / float(n_trials),
        "taskboot_t_over_z_violation_rate": float(taskboot_tz_viol) / float(n_trials),
    }


def run_two_point_lower_bound_sweep(
    task_counts: Sequence[int] = (20, 29, 50, 84),
    *,
    n_trials: int = 400,
    rollouts_per_task: int = 10,
    alpha: float = DEFAULT_ALPHA,
    delta: float = DEFAULT_DELTA,
    true_error: float = 0.105,
    n_grid: int = DEFAULT_N_GRID,
    n_boot: int = 4_000,
    k_min: int = DEFAULT_K_MIN,
    seed: int = 202702,
    use_numpy: bool = True,
) -> list[dict[str, float | int | bool]]:
    """Run Gan et al. Table 6 two-point lower-bound sweep across G in task_counts."""
    alpha_f, delta_f = _validate_alpha_delta(alpha, delta)
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    min_g = proposition1_min_tasks(alpha_f, delta_f)
    np_mod = _try_load_numpy(use_numpy)
    rows: list[dict[str, float | int | bool]] = []

    for idx_g, g_val in enumerate(task_counts):
        g_int = int(g_val)
        py_rng = random.Random(seed + 100 * idx_g)
        boot_rng: Any = (
            np_mod.random.default_rng(seed + 10_000 + 100 * idx_g)
            if np_mod is not None
            else (seed + 10_000 + 100 * idx_g)
        )

        naive_viol = 0
        unswitched_viol = 0
        taskboot_viol = 0
        taskboot_tz_viol = 0
        zero_bad_count = 0

        for trial_idx in range(n_trials):
            scores, labels, task_ids = simulate_two_point_clusters(
                py_rng,
                n_tasks=g_int,
                rollouts_per_task=rollouts_per_task,
                true_error=true_error,
            )
            if sum(labels) == 0:
                zero_bad_count += 1
            trial_seed = (
                boot_rng if np_mod is not None else (seed + 10_000 + 100 * idx_g + trial_idx)
            )
            n_v, u_v, tb_v, tz_v = _evaluate_null_trial_all_methods(
                scores,
                labels,
                task_ids,
                alpha=alpha_f,
                delta=delta_f,
                n_grid=n_grid,
                n_boot=n_boot,
                k_min=k_min,
                seed=trial_seed,
                use_numpy=use_numpy,
            )
            naive_viol += int(n_v)
            unswitched_viol += int(u_v)
            taskboot_viol += int(tb_v)
            taskboot_tz_viol += int(tz_v)

        rows.append(
            {
                "n_tasks": g_int,
                "prop1_floor_met": bool(g_int >= min_g),
                "prop1_min_tasks": int(min_g),
                "prop1_max_cert_prob": proposition1_max_cert_prob(g_int, alpha_f, delta_f),
                "theoretical_prob_no_bad_task": float((1.0 - true_error) ** g_int),
                "empirical_prob_no_bad_task": float(zero_bad_count) / float(n_trials),
                "n_trials": int(n_trials),
                "n_boot": int(n_boot),
                "naive_iid_cp_violation_rate": float(naive_viol) / float(n_trials),
                "unswitched_bootstrap_violation_rate": float(unswitched_viol) / float(n_trials),
                "taskboot_violation_rate": float(taskboot_viol) / float(n_trials),
                "taskboot_t_over_z_violation_rate": float(taskboot_tz_viol) / float(n_trials),
            }
        )
    return rows


__all__ = [
    "BettingResult",
    "ClusterDiagnostics",
    "DEFAULT_ALPHA",
    "DEFAULT_BET_CAP",
    "DEFAULT_BET_ORDERS",
    "DEFAULT_DELTA",
    "DEFAULT_K_MIN",
    "DEFAULT_N_BOOT",
    "DEFAULT_N_GRID",
    "InsufficientTasksError",
    "RankInvarianceEntry",
    "RankInvarianceReport",
    "Side",
    "SmallGCorrection",
    "TaskBootResult",
    "clopper_pearson_upper",
    "compute_cluster_diagnostics",
    "evaluate_threshold_error",
    "exact_betting_certify",
    "naive_iid_cp_certify",
    "proposition1_max_cert_prob",
    "proposition1_min_tasks",
    "run_correlated_cluster_comparison",
    "run_two_point_lower_bound_sweep",
    "simulate_informative_clustered_judge",
    "simulate_sparse_active_clusters",
    "simulate_two_point_clusters",
    "taskboot_certify",
    "verify_rank_invariance",
]
