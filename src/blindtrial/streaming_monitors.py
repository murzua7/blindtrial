"""Pure-stdlib anytime-valid streaming monitors and hard-coverage conformal controllers.

Zero third-party runtime dependencies: every mathematical, linear-algebra, and order-statistic
primitive is implemented in exact 64-bit Python standard library math.

Implements two ICLR 2027 streaming verification mechanisms for ``blindtrial``:

1. **Martingalized U-statistics sequential inference (Li, Cai & Hu, ICLR 2027, arXiv:2611.00753):**
   - Algorithm 1 scalar ``MG-GM`` (``O(1)`` online state per row average) and vector ``VEC-GM``
     (``O(d^2)`` online state + ``O(d^3)`` Cholesky Mahalanobis ellipsoid) row-normalized
     martingalized U-statistics evolving on the harmonic variance clock
     ``T_n = sum_{r=1}^{n-1} 1/r``.
   - Robbins two-sided (Eq. 1) and one-sided (Remark 2) Gaussian-mixture boundaries, exact
     Gaussian-mixture martingale e-process wealth on the harmonic clock, and ``VEC-GM`` radial
     boundaries (Eq. 4) with singular-covariance fallback to ``R^d`` (Eq. 6).
   - Explicit small-``N`` / ``VEC-WWR-LIL`` finite-horizon guard refusing ``VEC-WWR-LIL`` at
     ``N <= 2000`` unless explicitly opted in (because its ``~4.02x`` wider boundary destroys
     detection power at finite monitoring horizons) and burn-in ``m`` diagnostics.

2. **Horizon-free Barrier + Empirical Ranks hard miscoverage control (Liu, ICLR 2027,
   arXiv:2611.22646):**
   - Algorithm 2 (``Barrier``, ``O(1)`` scalar state ``(t, M_t, G_t)``) paired with Algorithm 3
     (``Empirical ranks``, ``O(log t)`` sorted insertion via ``bisect``) enforcing the hard
     pathwise quota ``M_t <= floor(alpha * t)`` across every prefix on arbitrary streams.
   - Mandatory non-empty fallback floor and loud ``EmptySetGamingError`` refusal whenever a
     caller attempts to enable empty-set gaming or submit a zero-size prediction set.
   - Reference ``UnguardedACIController`` baseline (Gibbs & Candes, 2021) for direct paired
     prefix-breach comparisons.

Every public entry point rejects ``NaN`` and ``Inf`` loudly with ``ValueError``.
"""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

BoundaryKind = Literal["vec_gm", "vec_wwr_lil"]

_SQRT_2: float = math.sqrt(2.0)
_SQRT_2PI: float = math.sqrt(2.0 * math.pi)
_ONE_SIDED_GM_ALPHA_MAX: float = 0.5 + 1.0 / math.pi

DEFAULT_ALPHA: float = 0.05
DEFAULT_MIN_START_M: int = 30
DEFAULT_SMALL_N_LIMIT: int = 2000
DEFAULT_BARRIER_BASE: int = 4
DEFAULT_BARRIER_SCALE: float = 1.0
DEFAULT_MIN_THRESHOLD_FLOOR: float = 1e-6


class EmptySetGamingError(ValueError):
    """Raised when a caller attempts empty-set gaming or disables the non-empty floor."""


class SmallNBoundaryGuardError(ValueError):
    """Raised when VEC-WWR-LIL is requested at a finite horizon where it destroys power."""


def _require_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_alpha(alpha: float, *, upper: float = 1.0, name: str = "alpha") -> float:
    val = _require_finite_float(alpha, name)
    if not (0.0 < val < upper):
        raise ValueError(f"{name} must lie strictly in (0, {upper}), got {val!r}")
    return val


def _require_positive_int(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_finite_vector(values: Sequence[float], name: str) -> tuple[float, ...]:
    if len(values) == 0:
        raise ValueError(f"{name} must be non-empty")
    out: list[float] = []
    for idx, v in enumerate(values):
        out.append(_require_finite_float(v, f"{name}[{idx}]"))
    return tuple(out)


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def _riemann_zeta(s: float) -> float:
    """Compute Riemann zeta(s) for s > 1 via 3rd-order Euler-Maclaurin summation."""
    val = _require_finite_float(s, "s")
    if val <= 1.0:
        raise ValueError(f"Riemann zeta argument s must be > 1, got {val!r}")
    cutoff = 64
    total = 0.0
    for k in range(1, cutoff):
        total += math.pow(float(k), -val)
    m_f = float(cutoff)
    total += math.pow(m_f, 1.0 - val) / (val - 1.0)
    total += 0.5 * math.pow(m_f, -val)
    total += (val / 12.0) * math.pow(m_f, -val - 1.0)
    total -= (val * (val + 1.0) * (val + 2.0) / 720.0) * math.pow(m_f, -val - 3.0)
    return float(total)


def harmonic_number(n: int) -> float:
    """Compute the harmonic variance clock ``T_n = sum_{r=1}^{n-1} 1/r`` for ``n >= 1``."""
    count = _require_positive_int(n, "n", minimum=1)
    total = 0.0
    for r in range(1, count):
        total += 1.0 / float(r)
    return total


def robbins_gm_two_sided_g(a: float) -> float:
    """Robbins two-sided Gaussian-mixture function ``g(a) = 2(1 - Phi(a) + a * phi(a))``."""
    val = _require_finite_float(a, "a")
    if val < 0.0:
        raise ValueError(f"a must be >= 0, got {val!r}")
    return 2.0 * (1.0 - _norm_cdf(val) + val * _norm_pdf(val))


def robbins_gm_two_sided_inv(alpha: float) -> float:
    """Exact inverse ``g^{-1}(alpha)`` for ``0 < alpha < 1`` by monotone bisection."""
    a_val = _require_alpha(alpha, upper=1.0)
    lo = 0.0
    hi = 1.0
    while robbins_gm_two_sided_g(hi) > a_val:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if robbins_gm_two_sided_g(mid) > a_val:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def robbins_gm_one_sided_g_plus(a: float) -> float:
    """One-sided Robbins Gaussian-mixture function ``g_+(a)`` (Li et al., Remark 2)."""
    val = _require_finite_float(a, "a")
    if val < 0.0:
        raise ValueError(f"a must be >= 0, got {val!r}")
    phi = _norm_pdf(val)
    cdf = _norm_cdf(val)
    return 1.0 - cdf + val * phi + (phi * phi) / cdf


def robbins_gm_one_sided_inv(alpha: float) -> float:
    """Exact inverse ``g_+^{-1}(alpha)`` for ``0 < alpha < 1/2 + 1/pi`` by bisection."""
    a_val = _require_alpha(alpha, upper=_ONE_SIDED_GM_ALPHA_MAX)
    lo = 0.0
    hi = 1.0
    while robbins_gm_one_sided_g_plus(hi) > a_val:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if robbins_gm_one_sided_g_plus(mid) > a_val:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def scalar_gm_boundary(
    t: float,
    t0: float,
    alpha: float = DEFAULT_ALPHA,
    *,
    one_sided: bool = True,
) -> float:
    """Compute Li et al. (2027) scalar Gaussian-mixture boundary (Eq. 1 / Remark 2)."""
    t_val = _require_finite_float(t, "t")
    t0_val = _require_finite_float(t0, "t0")
    if t0_val <= 0.0:
        raise ValueError(f"t0 must be > 0, got {t0_val!r}")
    if t_val < t0_val:
        raise ValueError(f"t must be >= t0 ({t0_val!r}), got {t_val!r}")
    c_val = (
        robbins_gm_one_sided_inv(alpha)
        if one_sided
        else robbins_gm_two_sided_inv(alpha)
    )
    return math.sqrt(t_val * (c_val * c_val + math.log(t_val / t0_val)))


def scalar_gm_e_value(
    scaled_stat: float,
    tau_hat: float,
    t: float,
    t0: float,
    *,
    one_sided: bool = True,
) -> float:
    """Compute exact Gaussian-mixture martingale wealth on the harmonic clock.

    For standard Brownian motion ``W(t)`` approximated by ``Z = scaled_stat / tau_hat``,
    the two-sided ``N(0, 1/t0)`` mixture martingale is
    ``sqrt(t0 / (t + t0)) * exp(Z^2 / (2 * (t + t0)))`` and the one-sided half-normal
    ``N_+(0, 1/t0)`` mixture martingale is
    ``2 * sqrt(t0 / (t + t0)) * exp(Z^2 / (2 * (t + t0))) * Phi(Z / sqrt(t + t0))``.
    Both satisfy ``E[M_t] = 1`` at every ``t >= 0`` under the null Gaussian coupling.
    """
    stat = _require_finite_float(scaled_stat, "scaled_stat")
    tau = _require_finite_float(tau_hat, "tau_hat")
    t_val = _require_finite_float(t, "t")
    t0_val = _require_finite_float(t0, "t0")
    if tau < 0.0:
        raise ValueError(f"tau_hat must be >= 0, got {tau!r}")
    if t0_val <= 0.0 or t_val < 0.0:
        raise ValueError(f"Require t0 > 0 and t >= 0, got t={t_val!r}, t0={t0_val!r}")
    if tau == 0.0:
        return 1.0
    z = stat / tau
    denom = t_val + t0_val
    sqrt_scale = math.sqrt(t0_val / denom)
    exponent = min(0.5 * z * z / denom, 700.0)
    if not one_sided:
        return sqrt_scale * math.exp(exponent)
    u = z / math.sqrt(denom)
    if u < -30.0:
        # Asymptotic tail: exp(u^2 / 2) * Phi(u) ~ 1 / (sqrt(2*pi) * |u|)
        return 2.0 * sqrt_scale / (_SQRT_2PI * abs(u))
    return 2.0 * sqrt_scale * math.exp(exponent) * _norm_cdf(u)


def vector_gm_boundary(
    t: float,
    t0: float,
    dim: int,
    alpha: float = DEFAULT_ALPHA,
) -> float:
    """Compute Li et al. (2027) Eq. 4 VEC-GM radial Gaussian-mixture boundary."""
    t_val = _require_finite_float(t, "t")
    t0_val = _require_finite_float(t0, "t0")
    d = _require_positive_int(dim, "dim", minimum=1)
    a_val = _require_alpha(alpha, upper=1.0)
    if t0_val <= 0.0:
        raise ValueError(f"t0 must be > 0, got {t0_val!r}")
    if t_val < t0_val:
        raise ValueError(f"t must be >= t0 ({t0_val!r}), got {t_val!r}")
    inner = float(d) * math.log(1.0 + t_val / t0_val) + 2.0 * math.log(1.0 / a_val)
    return math.sqrt((t_val + t0_val) * inner)


def vector_wwr_lil_boundary(
    t: float,
    t0: float,
    dim: int,
    alpha: float = DEFAULT_ALPHA,
    *,
    a: float = 2.0,
    beta: float = 2.0,
    eps: float = 0.5,
    q: float = 1.4,
) -> float:
    """Compute Li et al. (2027) Eq. 5 VEC-WWR-LIL radial boundary (diagnostic reference)."""
    t_val = _require_finite_float(t, "t")
    t0_val = _require_finite_float(t0, "t0")
    d = _require_positive_int(dim, "dim", minimum=1)
    a_alpha = _require_alpha(alpha, upper=1.0)
    a_param = _require_finite_float(a, "a")
    beta_param = _require_finite_float(beta, "beta")
    eps_param = _require_finite_float(eps, "eps")
    q_param = _require_finite_float(q, "q")
    if t0_val <= 0.0 or t_val < t0_val:
        raise ValueError(f"Require t >= t0 > 0, got t={t_val!r}, t0={t0_val!r}")
    if a_param <= 1.0 or beta_param <= 1.0 or not (0.0 < eps_param < 1.0) or q_param <= 1.0:
        raise ValueError("Require a > 1, beta > 1, 0 < eps < 1, q > 1")
    ratio = t_val / t0_val
    log_a_ratio = math.log(ratio) / math.log(a_param)
    term_1 = q_param * math.log(1.0 + log_a_ratio)
    term_2 = math.log(_riemann_zeta(q_param) * beta_param / (a_alpha * (1.0 - 1.0 / beta_param)))
    term_3 = float(d) * math.log(3.0 * beta_param / eps_param)
    return (math.sqrt(2.0 * a_param * t_val) / (1.0 - eps_param)) * math.sqrt(
        term_1 + term_2 + term_3
    )


@dataclass(frozen=True)
class VectorBoundaryAudit:
    """Diagnostic audit comparing VEC-GM and VEC-WWR-LIL radial boundaries at a horizon."""

    boundary_choice: BoundaryKind
    max_n: int
    start_m: int
    dim: int
    alpha: float
    vec_gm_radius: float
    vec_wwr_lil_radius: float
    inflation_ratio: float
    small_m_warning: bool


def validate_vector_boundary_choice(
    boundary: BoundaryKind,
    *,
    max_n: int,
    start_m: int = DEFAULT_MIN_START_M,
    dim: int = 3,
    alpha: float = DEFAULT_ALPHA,
    small_n_limit: int = DEFAULT_SMALL_N_LIMIT,
    allow_conservative_wwr_lil: bool = False,
) -> VectorBoundaryAudit:
    """Guard against deploying VEC-WWR-LIL at finite horizons where it destroys power.

    Li et al. (2027, Section 6.2) show that at ``d = 3, m = 30, N = 2000, alpha = 0.05``,
    ``VEC-WWR-LIL`` reaches radial boundary ``~42.76`` vs ``~10.65`` for ``VEC-GM``
    (``~4.02x`` wider), producing near-zero detection power through ``delta = 0.4``.
    """
    if boundary not in ("vec_gm", "vec_wwr_lil"):
        raise ValueError(f"Unsupported boundary kind: {boundary!r}")
    m_val = _require_positive_int(start_m, "start_m", minimum=2)
    n_val = _require_positive_int(max_n, "max_n", minimum=m_val)
    d_val = _require_positive_int(dim, "dim", minimum=1)
    lim_val = _require_positive_int(small_n_limit, "small_n_limit", minimum=2)
    a_val = _require_alpha(alpha, upper=1.0)
    t0 = harmonic_number(m_val)
    t_end = harmonic_number(n_val)
    gm_r = vector_gm_boundary(t_end, t0, d_val, a_val)
    lil_r = vector_wwr_lil_boundary(t_end, t0, d_val, a_val)
    ratio = lil_r / gm_r
    if boundary == "vec_wwr_lil" and n_val <= lim_val and not allow_conservative_wwr_lil:
        raise SmallNBoundaryGuardError(
            f"Refusing VEC-WWR-LIL at finite horizon max_n={n_val} <= {lim_val}: "
            f"radial boundary {lil_r:.2f} is {ratio:.2f}x wider than VEC-GM ({gm_r:.2f}), "
            f"destroying finite-horizon power (Li et al., ICLR 2027 Sec. 6.2). "
            f"Use 'vec_gm' or pass allow_conservative_wwr_lil=True explicitly."
        )
    return VectorBoundaryAudit(
        boundary_choice=boundary,
        max_n=n_val,
        start_m=m_val,
        dim=d_val,
        alpha=a_val,
        vec_gm_radius=gm_r,
        vec_wwr_lil_radius=lil_r,
        inflation_ratio=ratio,
        small_m_warning=m_val < DEFAULT_MIN_START_M,
    )


def _sq_euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} vs {len(b)}")
    total = 0.0
    for x, y in zip(a, b, strict=True):
        dx = _require_finite_float(x, "a") - _require_finite_float(y, "b")
        total += dx * dx
    return total


def _rbf_scalar(a: Sequence[float], b: Sequence[float], bandwidth: float) -> float:
    bw = _require_finite_float(bandwidth, "bandwidth")
    if bw <= 0.0:
        raise ValueError(f"bandwidth must be > 0, got {bw!r}")
    return math.exp(-_sq_euclidean(a, b) / (2.0 * bw * bw))


def rbf_mmd_pair_kernel(
    pair_a: tuple[Sequence[float], Sequence[float]],
    pair_b: tuple[Sequence[float], Sequence[float]],
    *,
    bandwidth: float = 1.0,
) -> float:
    """Degenerate two-sample RBF-MMD paired kernel ``h((x1, y1), (x2, y2))``."""
    x1, y1 = pair_a
    x2, y2 = pair_b
    return (
        _rbf_scalar(x1, x2, bandwidth)
        + _rbf_scalar(y1, y2, bandwidth)
        - _rbf_scalar(x1, y2, bandwidth)
        - _rbf_scalar(y1, x2, bandwidth)
    )


def multi_bandwidth_mmd_kernel(
    pair_a: tuple[Sequence[float], Sequence[float]],
    pair_b: tuple[Sequence[float], Sequence[float]],
    *,
    bandwidths: Sequence[float] = (0.5, 1.0, 2.0),
) -> tuple[float, ...]:
    """Multi-bandwidth vector RBF-MMD kernel for ``VEC-GM`` monitoring."""
    if len(bandwidths) == 0:
        raise ValueError("bandwidths must be non-empty")
    return tuple(rbf_mmd_pair_kernel(pair_a, pair_b, bandwidth=bw) for bw in bandwidths)


def three_sample_homogeneity_kernel(
    triple_a: tuple[Sequence[float], Sequence[float], Sequence[float]],
    triple_b: tuple[Sequence[float], Sequence[float], Sequence[float]],
    *,
    bandwidth: float = 1.0,
) -> tuple[float, float, float]:
    """Three-sample pairwise MMD homogeneity kernel (Li et al., Sec. 6.2)."""
    x1, y1, z1 = triple_a
    x2, y2, z2 = triple_b
    return (
        rbf_mmd_pair_kernel((x1, y1), (x2, y2), bandwidth=bandwidth),
        rbf_mmd_pair_kernel((x1, z1), (x2, z2), bandwidth=bandwidth),
        rbf_mmd_pair_kernel((y1, z1), (y2, z2), bandwidth=bandwidth),
    )


def _cholesky_mahalanobis_sq(
    diff: Sequence[float],
    cov: Sequence[Sequence[float]],
    *,
    tol: float = 1e-12,
) -> float | None:
    """Return ``diff^T cov^{-1} diff`` via exact Cholesky, or ``None`` if singular."""
    d = len(diff)
    chol: list[list[float]] = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i + 1):
            acc = cov[i][j]
            for k in range(j):
                acc -= chol[i][k] * chol[j][k]
            if i == j:
                if not math.isfinite(acc) or acc <= tol:
                    return None
                chol[i][j] = math.sqrt(acc)
            else:
                chol[i][j] = acc / chol[j][j]
    # Forward substitution L y = diff
    y: list[float] = [0.0] * d
    for i in range(d):
        acc = diff[i]
        for k in range(i):
            acc -= chol[i][k] * y[k]
        y[i] = acc / chol[i][i]
    quad = 0.0
    for val in y:
        quad += val * val
    return quad if math.isfinite(quad) else None


@dataclass(frozen=True)
class ScalarMGMUpdate:
    """Single-step output of Algorithm 1 scalar ``MG-GM`` sequential monitor."""

    n: int
    row_average: float
    u_tilde: float
    centered_ss: float
    harmonic_clock: float
    tau_hat: float
    boundary: float | None
    half_width: float | None
    ci_lower: float | None
    ci_upper: float | None
    e_value: float
    max_e_value: float
    monitoring_active: bool
    rejected: bool
    ever_rejected: bool
    small_m_warning: bool


class MartingaleUStatMonitor[T]:
    """Algorithm 1 scalar ``MG-GM`` O(1)-state martingalized U-statistic monitor.

    Implements Li, Cai & Hu (ICLR 2027, Algorithm 1) with Robbins Gaussian-mixture
    boundaries (Eq. 1 two-sided / Remark 2 one-sided) and exact harmonic-clock mixture
    martingale wealth.
    """

    def __init__(
        self,
        *,
        alpha: float = DEFAULT_ALPHA,
        start_m: int = DEFAULT_MIN_START_M,
        theta_0: float = 0.0,
        one_sided: bool = True,
        kernel: Callable[[T, T], float] | None = None,
    ) -> None:
        upper = _ONE_SIDED_GM_ALPHA_MAX if one_sided else 1.0
        self.alpha: float = _require_alpha(alpha, upper=upper)
        self.start_m: int = _require_positive_int(start_m, "start_m", minimum=2)
        self.theta_0: float = _require_finite_float(theta_0, "theta_0")
        self.one_sided: bool = bool(one_sided)
        self._kernel: Callable[[T, T], float] | None = kernel
        self._observations: list[T] = []
        self.n: int = 0
        self.u_tilde: float = 0.0
        self.centered_ss: float = 0.0
        self.harmonic_clock: float = 0.0
        self.t0: float | None = None
        self.max_e_value: float = 1.0
        self.ever_rejected: bool = False
        self.first_rejection_n: int | None = None

    def update_from_row_average(self, row_average: float) -> ScalarMGMUpdate:
        """Advance O(1) Algorithm 1 state given precomputed row average ``a_n`` (``n >= 2``)."""
        a_n = _require_finite_float(row_average, "row_average")
        if self.n == 0:
            # Caller streams directly from n = 2 using precomputed row averages.
            self.n = 1
        self.n += 1
        k = float(self.n - 1)
        delta = a_n - self.u_tilde
        self.u_tilde += delta / k
        self.centered_ss += ((k - 1.0) / k) * delta * delta
        self.harmonic_clock += 1.0 / k
        tau_sq = max(0.0, self.centered_ss / self.harmonic_clock)
        tau_hat = math.sqrt(tau_sq)

        if self.n == self.start_m:
            self.t0 = self.harmonic_clock

        monitoring = self.n >= self.start_m and self.t0 is not None
        boundary: float | None = None
        half_width: float | None = None
        ci_lower: float | None = None
        ci_upper: float | None = None
        e_val = 1.0
        rejected = False

        if monitoring and self.t0 is not None:
            boundary = scalar_gm_boundary(
                self.harmonic_clock,
                self.t0,
                self.alpha,
                one_sided=self.one_sided,
            )
            half_width = tau_hat * boundary / k
            ci_lower = self.u_tilde - half_width
            ci_upper = self.u_tilde + half_width
            scaled_stat = k * (self.u_tilde - self.theta_0)
            e_val = scalar_gm_e_value(
                scaled_stat,
                tau_hat,
                self.harmonic_clock,
                self.t0,
                one_sided=self.one_sided,
            )
            if e_val > self.max_e_value:
                self.max_e_value = e_val
            if tau_hat > 0.0:
                if self.one_sided:
                    rejected = scaled_stat > tau_hat * boundary
                else:
                    rejected = abs(scaled_stat) > tau_hat * boundary
            if rejected and not self.ever_rejected:
                self.ever_rejected = True
                self.first_rejection_n = self.n

        return ScalarMGMUpdate(
            n=self.n,
            row_average=a_n,
            u_tilde=self.u_tilde,
            centered_ss=self.centered_ss,
            harmonic_clock=self.harmonic_clock,
            tau_hat=tau_hat,
            boundary=boundary,
            half_width=half_width,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            e_value=e_val,
            max_e_value=self.max_e_value,
            monitoring_active=monitoring,
            rejected=rejected,
            ever_rejected=self.ever_rejected,
            small_m_warning=self.start_m < DEFAULT_MIN_START_M,
        )

    def update(self, observation: T) -> ScalarMGMUpdate | None:
        """Observe ``X_n`` using the configured symmetric kernel; returns ``None`` for ``n = 1``."""
        if self._kernel is None:
            raise ValueError("Cannot call update(observation) without a configured kernel")
        if self.n == 0:
            # Validate observation on first arrival via self-kernel evaluation.
            _require_finite_float(self._kernel(observation, observation), "kernel(x1, x1)")
            self._observations.append(observation)
            self.n = 1
            return None
        row_sum = 0.0
        for prev in self._observations:
            row_sum += _require_finite_float(self._kernel(observation, prev), "kernel(xn, xj)")
        row_avg = row_sum / float(len(self._observations))
        self._observations.append(observation)
        return self.update_from_row_average(row_avg)


@dataclass(frozen=True)
class VectorMGMUpdate:
    """Single-step output of Algorithm 1 vector ``VEC-GM`` sequential monitor."""

    n: int
    u_tilde: tuple[float, ...]
    harmonic_clock: float
    mahalanobis_sq: float | None
    boundary: float | None
    e_value: float
    max_e_value: float
    singular_cov: bool
    monitoring_active: bool
    rejected: bool
    ever_rejected: bool
    small_m_warning: bool


class VectorMartingaleUStatMonitor[T]:
    """Algorithm 1 vector ``VEC-GM`` O(d^2)-state martingalized U-statistic monitor.

    Computes Mahalanobis confidence ellipsoids (Eq. 6) using the Gaussian-mixture radial
    boundary ``VEC-GM`` (Eq. 4) by default, falls back cleanly to ``R^d`` whenever
    ``Omega_hat_n`` is singular, and enforces the finite-horizon ``VEC-WWR-LIL`` guard.
    """

    def __init__(
        self,
        dim: int,
        *,
        alpha: float = DEFAULT_ALPHA,
        start_m: int = DEFAULT_MIN_START_M,
        theta_0: Sequence[float] | None = None,
        boundary: BoundaryKind = "vec_gm",
        expected_max_n: int = DEFAULT_SMALL_N_LIMIT,
        allow_conservative_wwr_lil: bool = False,
        kernel: Callable[[T, T], Sequence[float]] | None = None,
    ) -> None:
        self.dim: int = _require_positive_int(dim, "dim", minimum=1)
        self.alpha: float = _require_alpha(alpha, upper=1.0)
        self.start_m: int = _require_positive_int(start_m, "start_m", minimum=2)
        self.boundary_audit: VectorBoundaryAudit = validate_vector_boundary_choice(
            boundary,
            max_n=max(expected_max_n, self.start_m),
            start_m=self.start_m,
            dim=self.dim,
            alpha=self.alpha,
            allow_conservative_wwr_lil=allow_conservative_wwr_lil,
        )
        self.boundary_kind: BoundaryKind = boundary
        if theta_0 is None:
            self.theta_0: tuple[float, ...] = tuple(0.0 for _ in range(self.dim))
        else:
            vec = _require_finite_vector(theta_0, "theta_0")
            if len(vec) != self.dim:
                raise ValueError(f"theta_0 must have length {self.dim}, got {len(vec)}")
            self.theta_0 = vec
        self._kernel: Callable[[T, T], Sequence[float]] | None = kernel
        self._observations: list[T] = []
        self.n: int = 0
        self._u_tilde: list[float] = [0.0] * self.dim
        self._s_mat: list[list[float]] = [[0.0] * self.dim for _ in range(self.dim)]
        self.harmonic_clock: float = 0.0
        self.t0: float | None = None
        self.max_e_value: float = 1.0
        self.ever_rejected: bool = False
        self.first_rejection_n: int | None = None

    def covariance_estimate(self) -> tuple[tuple[float, ...], ...]:
        """Return current online covariance plug-in ``Omega_hat_n = S_n / T_n``."""
        if self.harmonic_clock <= 0.0:
            return tuple(tuple(0.0 for _ in range(self.dim)) for _ in range(self.dim))
        inv_t = 1.0 / self.harmonic_clock
        return tuple(
            tuple(self._s_mat[i][j] * inv_t for j in range(self.dim))
            for i in range(self.dim)
        )

    def update_from_row_average(self, row_average: Sequence[float]) -> VectorMGMUpdate:
        """Advance O(d^2) Algorithm 1 vector state given row average ``a_n``."""
        a_n = _require_finite_vector(row_average, "row_average")
        if len(a_n) != self.dim:
            raise ValueError(f"row_average must have length {self.dim}, got {len(a_n)}")
        if self.n == 0:
            self.n = 1
        self.n += 1
        k = float(self.n - 1)
        deltas = [a_n[i] - self._u_tilde[i] for i in range(self.dim)]
        for i in range(self.dim):
            self._u_tilde[i] += deltas[i] / k
        weight = (k - 1.0) / k
        for i in range(self.dim):
            di = deltas[i]
            for j in range(self.dim):
                self._s_mat[i][j] += weight * di * deltas[j]
        self.harmonic_clock += 1.0 / k

        if self.n == self.start_m:
            self.t0 = self.harmonic_clock

        monitoring = self.n >= self.start_m and self.t0 is not None
        boundary: float | None = None
        mahal_sq: float | None = None
        singular = False
        e_val = 1.0
        rejected = False

        if monitoring and self.t0 is not None:
            if self.boundary_kind == "vec_gm":
                boundary = vector_gm_boundary(
                    self.harmonic_clock,
                    self.t0,
                    self.dim,
                    self.alpha,
                )
            else:
                boundary = vector_wwr_lil_boundary(
                    self.harmonic_clock,
                    self.t0,
                    self.dim,
                    self.alpha,
                )
            cov = self.covariance_estimate()
            scaled_diff = [k * (self._u_tilde[i] - self.theta_0[i]) for i in range(self.dim)]
            mahal_sq = _cholesky_mahalanobis_sq(scaled_diff, cov)
            if mahal_sq is None:
                singular = True
                # Eq. 6 convention: ellipsoid defaults to R^d when Omega_hat_n is singular.
                rejected = False
                e_val = 1.0
            else:
                denom = self.harmonic_clock + self.t0
                scale = (self.t0 / denom) ** (0.5 * float(self.dim))
                exponent = min(0.5 * mahal_sq / denom, 700.0)
                e_val = scale * math.exp(exponent)
                if e_val > self.max_e_value:
                    self.max_e_value = e_val
                rejected = mahal_sq > boundary * boundary
                if rejected and not self.ever_rejected:
                    self.ever_rejected = True
                    self.first_rejection_n = self.n

        return VectorMGMUpdate(
            n=self.n,
            u_tilde=tuple(self._u_tilde),
            harmonic_clock=self.harmonic_clock,
            mahalanobis_sq=mahal_sq,
            boundary=boundary,
            e_value=e_val,
            max_e_value=self.max_e_value,
            singular_cov=singular,
            monitoring_active=monitoring,
            rejected=rejected,
            ever_rejected=self.ever_rejected,
            small_m_warning=self.start_m < DEFAULT_MIN_START_M,
        )

    def update(self, observation: T) -> VectorMGMUpdate | None:
        """Observe ``X_n`` with the configured vector kernel; returns ``None`` for ``n = 1``."""
        if self._kernel is None:
            raise ValueError("Cannot call update(observation) without a configured kernel")
        if self.n == 0:
            init_vec = _require_finite_vector(
                self._kernel(observation, observation), "kernel(x1, x1)"
            )
            if len(init_vec) != self.dim:
                raise ValueError(f"Kernel returned dim {len(init_vec)}, expected {self.dim}")
            self._observations.append(observation)
            self.n = 1
            return None
        row_sum = [0.0] * self.dim
        for prev in self._observations:
            kvec = _require_finite_vector(self._kernel(observation, prev), "kernel(xn, xj)")
            if len(kvec) != self.dim:
                raise ValueError(f"Kernel returned dim {len(kvec)}, expected {self.dim}")
            for i in range(self.dim):
                row_sum[i] += kvec[i]
        inv_prev = 1.0 / float(len(self._observations))
        row_avg = [val * inv_prev for val in row_sum]
        self._observations.append(observation)
        return self.update_from_row_average(row_avg)


def validate_prediction_set_non_empty(
    set_size: float,
    *,
    min_set_floor: float = DEFAULT_MIN_THRESHOLD_FLOOR,
) -> float:
    """Refuse empty-set gaming loudly whenever a prediction set collapses to zero size."""
    size = _require_finite_float(set_size, "set_size")
    floor = _require_finite_float(min_set_floor, "min_set_floor")
    if floor <= 0.0:
        raise EmptySetGamingError(
            f"min_set_floor must be strictly positive to prevent empty-set gaming, got {floor!r}"
        )
    if size < floor:
        raise EmptySetGamingError(
            f"Empty-set gaming refused: prediction set size {size!r} < floor {floor!r}"
        )
    return size


def barrier_request_probability(
    t: int,
    slack_prev: float,
    alpha: float,
    *,
    barrier_base: int = DEFAULT_BARRIER_BASE,
    barrier_scale: float = DEFAULT_BARRIER_SCALE,
) -> tuple[float, float]:
    """Compute Liu (ICLR 2027, Algorithm 2) Barrier request ``q_t`` and width ``L_t``."""
    step = _require_positive_int(t, "t", minimum=1)
    g_prev = _require_finite_float(slack_prev, "slack_prev")
    a_val = _require_alpha(alpha, upper=1.0)
    base = _require_positive_int(barrier_base, "barrier_base", minimum=2)
    scale = _require_finite_float(barrier_scale, "barrier_scale")
    if scale <= 0.0:
        raise ValueError(f"barrier_scale must be > 0, got {scale!r}")

    width = float(base + math.ceil(scale * (float(step) ** (1.0 / 3.0))))

    def _phi(z: float) -> float:
        if z <= 1e-12 or z >= width:
            return 0.0
        return z * (width - z)

    z0 = g_prev + a_val
    z1 = g_prev + a_val - 1.0
    w0 = (1.0 - a_val) * _phi(z0)
    w1 = a_val * _phi(z1)
    denom = w0 + w1
    if denom <= 0.0:
        q_t = 0.0 if z1 <= 1e-12 else 1.0
    else:
        q_t = w1 / denom
    return q_t, width


@dataclass(frozen=True)
class BarrierStepResult:
    """Single-round record from ``BarrierConformalController``."""

    t: int
    score: float
    requested_q: float
    barrier_width: float
    selected_rank: int
    threshold: float
    is_full_set: bool
    empty_floor_clamped: bool
    miscovered: bool
    cumulative_miscoverages: int
    budget: int
    slack: float
    prefix_breach: bool


@dataclass(frozen=True)
class ControllerSummary:
    """Aggregate compliance and efficiency metrics over a conformal stream."""

    n_rounds: int
    alpha: float
    total_miscoverages: int
    prefix_breaches: int
    max_excess_over_budget: int
    full_set_count: int
    full_set_rate: float
    empty_set_count: int
    empty_floor_clamped_count: int
    mean_threshold: float


class BarrierConformalController:
    """O(1)-state Barrier + Empirical Ranks horizon-free hard-coverage controller.

    Implements Liu (ICLR 2027, Algorithms 2 and 3) with a mandatory non-empty fallback
    floor that refuses empty-set gaming while guaranteeing zero prefix quota breaches
    ``M_t <= floor(alpha * t)`` across every round ``t >= 1``.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        domain_bound: float = 1.0,
        min_threshold_floor: float = DEFAULT_MIN_THRESHOLD_FLOOR,
        barrier_base: int = DEFAULT_BARRIER_BASE,
        barrier_scale: float = DEFAULT_BARRIER_SCALE,
        allow_empty_set: bool = False,
        seed: int = 0,
    ) -> None:
        if allow_empty_set:
            raise EmptySetGamingError(
                "allow_empty_set=True is forbidden: empty-set gaming is disallowed by "
                "blindtrial's mandatory non-empty fallback floor."
            )
        self.alpha: float = _require_alpha(alpha, upper=1.0)
        self.domain_bound: float = _require_finite_float(domain_bound, "domain_bound")
        self.min_threshold_floor: float = _require_finite_float(
            min_threshold_floor, "min_threshold_floor"
        )
        if self.domain_bound <= 0.0:
            raise ValueError(f"domain_bound must be > 0, got {self.domain_bound!r}")
        if self.min_threshold_floor <= 0.0:
            raise EmptySetGamingError(
                f"min_threshold_floor must be > 0 to forbid empty sets, "
                f"got {self.min_threshold_floor!r}"
            )
        if self.min_threshold_floor >= self.domain_bound:
            raise ValueError(
                f"min_threshold_floor ({self.min_threshold_floor!r}) must be < "
                f"domain_bound ({self.domain_bound!r})"
            )
        self.barrier_base: int = _require_positive_int(barrier_base, "barrier_base", minimum=2)
        self.barrier_scale: float = _require_finite_float(barrier_scale, "barrier_scale")
        if self.barrier_scale <= 0.0:
            raise ValueError(f"barrier_scale must be > 0, got {self.barrier_scale!r}")

        self._rng: random.Random = random.Random(seed)
        self.t: int = 0
        self.cumulative_miscoverages: int = 0
        self.slack: float = 0.0
        self._sorted_scores: list[float] = []
        self._full_set_count: int = 0
        self._empty_floor_clamped_count: int = 0
        self._prefix_breaches: int = 0
        self._max_excess: int = 0
        self._threshold_sum: float = 0.0

    def step(self, score: float) -> BarrierStepResult:
        """Issue a non-empty prediction threshold for round ``t`` and observe ``score``."""
        s_val = _require_finite_float(score, "score")
        if s_val < 0.0 or s_val > self.domain_bound:
            raise ValueError(
                f"score must lie in [0, domain_bound={self.domain_bound!r}], got {s_val!r}"
            )

        next_t = self.t + 1
        budget = int(math.floor(self.alpha * float(next_t) + 1e-12))
        q_t, width = barrier_request_probability(
            next_t,
            self.slack,
            self.alpha,
            barrier_base=self.barrier_base,
            barrier_scale=self.barrier_scale,
        )
        # Ironclad pathwise feasibility guard against floating-point edge rounding.
        if self.cumulative_miscoverages + 1 > budget:
            q_t = 0.0

        # Algorithm 3: randomized empirical rank J_t in {0, ..., next_t}.
        scaled = float(next_t) * (1.0 - q_t)
        r_t = int(math.floor(scaled))
        theta_t = scaled - float(r_t)
        rank = r_t + (1 if self._rng.random() < theta_t else 0)
        rank = max(0, min(next_t, rank))

        is_full_set = False
        empty_floor_clamped = False
        if rank >= next_t:
            is_full_set = True
            threshold = self.domain_bound
            self._full_set_count += 1
        elif rank == 0:
            # Mandatory non-empty fallback floor: clamp J_t = 0 so zero empty sets are emitted.
            empty_floor_clamped = True
            self._empty_floor_clamped_count += 1
            if self._sorted_scores:
                threshold = max(self.min_threshold_floor, self._sorted_scores[0])
            else:
                threshold = self.min_threshold_floor
        else:
            threshold = max(self.min_threshold_floor, self._sorted_scores[rank - 1])

        validate_prediction_set_non_empty(threshold, min_set_floor=self.min_threshold_floor)
        miscovered = (not is_full_set) and (s_val > threshold)

        self.t = next_t
        if miscovered:
            self.cumulative_miscoverages += 1
        self.slack = self.alpha * float(self.t) - float(self.cumulative_miscoverages)
        excess = self.cumulative_miscoverages - budget
        breach = excess > 0
        if breach:
            self._prefix_breaches += 1
            if excess > self._max_excess:
                self._max_excess = excess
        self._threshold_sum += threshold
        bisect.insort(self._sorted_scores, s_val)

        return BarrierStepResult(
            t=self.t,
            score=s_val,
            requested_q=q_t,
            barrier_width=width,
            selected_rank=rank,
            threshold=threshold,
            is_full_set=is_full_set,
            empty_floor_clamped=empty_floor_clamped,
            miscovered=miscovered,
            cumulative_miscoverages=self.cumulative_miscoverages,
            budget=budget,
            slack=self.slack,
            prefix_breach=breach,
        )

    def run_stream(
        self, scores: Sequence[float]
    ) -> tuple[list[BarrierStepResult], ControllerSummary]:
        """Run the Barrier controller across a sequence of finite scores."""
        if len(scores) == 0:
            raise ValueError("scores must be non-empty")
        results = [self.step(s) for s in scores]
        return results, self.summary()

    def summary(self) -> ControllerSummary:
        """Return aggregate prefix-compliance and efficiency diagnostics."""
        n = self.t
        return ControllerSummary(
            n_rounds=n,
            alpha=self.alpha,
            total_miscoverages=self.cumulative_miscoverages,
            prefix_breaches=self._prefix_breaches,
            max_excess_over_budget=self._max_excess,
            full_set_count=self._full_set_count,
            full_set_rate=(float(self._full_set_count) / float(n)) if n > 0 else 0.0,
            empty_set_count=0,
            empty_floor_clamped_count=self._empty_floor_clamped_count,
            mean_threshold=(self._threshold_sum / float(n)) if n > 0 else 0.0,
        )


class UnguardedACIController:
    """Reference unguarded Adaptive Conformal Inference (Gibbs & Candes, 2021) baseline.

    Maintains ``alpha_{t+1} = alpha_t + gamma * (alpha - E_t)`` without a pathwise hard
    quota guard, demonstrating prefix miscoverage breaches against ``BarrierConformalController``.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        gamma: float = 0.005,
        domain_bound: float = 1.0,
        min_threshold_floor: float = DEFAULT_MIN_THRESHOLD_FLOOR,
    ) -> None:
        self.alpha: float = _require_alpha(alpha, upper=1.0)
        self.gamma: float = _require_finite_float(gamma, "gamma")
        if self.gamma <= 0.0:
            raise ValueError(f"gamma must be > 0, got {self.gamma!r}")
        self.domain_bound: float = _require_finite_float(domain_bound, "domain_bound")
        self.min_threshold_floor: float = _require_finite_float(
            min_threshold_floor, "min_threshold_floor"
        )
        if self.domain_bound <= 0.0 or self.min_threshold_floor <= 0.0:
            raise ValueError("domain_bound and min_threshold_floor must be > 0")
        self.alpha_t: float = self.alpha
        self.t: int = 0
        self.cumulative_miscoverages: int = 0
        self._sorted_scores: list[float] = []
        self._full_set_count: int = 0
        self._empty_set_count: int = 0
        self._prefix_breaches: int = 0
        self._max_excess: int = 0
        self._threshold_sum: float = 0.0

    def step(self, score: float) -> bool:
        """Advance one round of unguarded ACI; returns ``True`` if a prefix breach occurs."""
        s_val = _require_finite_float(score, "score")
        if s_val < 0.0 or s_val > self.domain_bound:
            raise ValueError(
                f"score must lie in [0, domain_bound={self.domain_bound!r}], got {s_val!r}"
            )
        next_t = self.t + 1
        budget = int(math.floor(self.alpha * float(next_t) + 1e-12))
        if self.alpha_t <= 0.0 or len(self._sorted_scores) == 0:
            is_full = True
            threshold = self.domain_bound
            self._full_set_count += 1
        elif self.alpha_t >= 1.0:
            is_full = False
            threshold = self.min_threshold_floor
        else:
            is_full = False
            q_idx = int(math.ceil((1.0 - self.alpha_t) * float(len(self._sorted_scores)))) - 1
            q_idx = max(0, min(len(self._sorted_scores) - 1, q_idx))
            threshold = max(self.min_threshold_floor, self._sorted_scores[q_idx])

        miscovered = (not is_full) and (s_val > threshold)
        err = 1.0 if miscovered else 0.0
        self.alpha_t += self.gamma * (self.alpha - err)
        self.t = next_t
        if miscovered:
            self.cumulative_miscoverages += 1
        excess = self.cumulative_miscoverages - budget
        breach = excess > 0
        if breach:
            self._prefix_breaches += 1
            if excess > self._max_excess:
                self._max_excess = excess
        self._threshold_sum += threshold
        bisect.insort(self._sorted_scores, s_val)
        return breach

    def run_stream(self, scores: Sequence[float]) -> ControllerSummary:
        """Run unguarded ACI over a finite score stream and return summary metrics."""
        if len(scores) == 0:
            raise ValueError("scores must be non-empty")
        for s in scores:
            self.step(s)
        n = self.t
        return ControllerSummary(
            n_rounds=n,
            alpha=self.alpha,
            total_miscoverages=self.cumulative_miscoverages,
            prefix_breaches=self._prefix_breaches,
            max_excess_over_budget=self._max_excess,
            full_set_count=self._full_set_count,
            full_set_rate=(float(self._full_set_count) / float(n)) if n > 0 else 0.0,
            empty_set_count=self._empty_set_count,
            empty_floor_clamped_count=0,
            mean_threshold=(self._threshold_sum / float(n)) if n > 0 else 0.0,
        )


__all__ = [
    "BarrierConformalController",
    "BarrierStepResult",
    "BoundaryKind",
    "ControllerSummary",
    "DEFAULT_ALPHA",
    "DEFAULT_BARRIER_BASE",
    "DEFAULT_BARRIER_SCALE",
    "DEFAULT_MIN_START_M",
    "DEFAULT_MIN_THRESHOLD_FLOOR",
    "DEFAULT_SMALL_N_LIMIT",
    "EmptySetGamingError",
    "MartingaleUStatMonitor",
    "ScalarMGMUpdate",
    "SmallNBoundaryGuardError",
    "UnguardedACIController",
    "VectorBoundaryAudit",
    "VectorMGMUpdate",
    "VectorMartingaleUStatMonitor",
    "barrier_request_probability",
    "harmonic_number",
    "multi_bandwidth_mmd_kernel",
    "rbf_mmd_pair_kernel",
    "robbins_gm_one_sided_g_plus",
    "robbins_gm_one_sided_inv",
    "robbins_gm_two_sided_g",
    "robbins_gm_two_sided_inv",
    "scalar_gm_boundary",
    "scalar_gm_e_value",
    "three_sample_homogeneity_kernel",
    "validate_prediction_set_non_empty",
    "validate_vector_boundary_choice",
    "vector_gm_boundary",
    "vector_wwr_lil_boundary",
]
