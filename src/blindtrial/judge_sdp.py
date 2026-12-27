"""Pure-stdlib Shared Judge Divergence Percentage (P0-21, Thakur & Vedula 2026).

Includes 64-node Gauss-Legendre + Brent tetrachoric correlation, Eq. (3) contaminated-rater
partial-identification bounds, and an explicit Heywood contract prohibiting silent clamping
of negative SDP values to 0.0.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SDPReport:
    """Shared Judge Divergence Percentage (SDP) report with explicit Heywood and power status."""

    rho_jj: float
    rho_jh: float
    rho_hh: float
    rho_star: float
    sdp: float
    correlation_ceiling: float | None
    effective_independent_votes: float | None
    heywood_violation: bool
    power_status: str


def _check_finite(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    return float(val)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF via bisection to 1e-13 accuracy (pure stdlib)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must lie in (0, 1), got {p}")
    lo, hi = -10.0, 10.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@functools.lru_cache(maxsize=4)
def _gauss_legendre_nodes_weights(n: int = 64) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute n-point Gauss-Legendre nodes and weights on [-1, 1] in pure stdlib FP64."""
    nodes: list[float] = []
    weights: list[float] = []
    m = (n + 1) // 2
    for i in range(1, m + 1):
        z = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(40):
            p1 = 1.0
            p2 = 0.0
            for j in range(1, n + 1):
                p3 = p2
                p2 = p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j
            pp = n * (z * p1 - p2) / (z * z - 1.0)
            dz = p1 / pp
            z -= dz
            if abs(dz) < 1e-15:
                break
        w = 2.0 / ((1.0 - z * z) * pp * pp)
        nodes.append(-z)
        weights.append(w)
        if i != n + 1 - i:
            nodes.append(z)
            weights.append(w)
    pairs = sorted(zip(nodes, weights, strict=True))
    return tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)


def _bvn_upper_tail(h: float, k: float, rho: float) -> float:
    """Bivariate normal P(X > h, Y > k) via Drezner-Wesolowsky 64-node Gauss-Legendre."""
    nodes, weights = _gauss_legendre_nodes_weights(64)
    base = (1.0 - _norm_cdf(h)) * (1.0 - _norm_cdf(k))
    if abs(rho) < 1e-15:
        return base
    # Integrate d/dr BVN(h,k;r) = (1/(2 pi sqrt(1-r^2))) exp(-(h^2 - 2 r h k + k^2)/(2(1-r^2)))
    half = 0.5 * rho
    inv_2pi = 1.0 / (2.0 * math.pi)
    acc = 0.0
    for x_i, w_i in zip(nodes, weights, strict=True):
        r = half * (x_i + 1.0)
        omr2 = max(1e-15, 1.0 - r * r)
        expo = -(h * h - 2.0 * r * h * k + k * k) / (2.0 * omr2)
        acc += w_i * inv_2pi * math.exp(expo) / math.sqrt(omr2)
    return base + half * acc


def tetrachoric_correlation_stdlib(n00: int, n01: int, n10: int, n11: int) -> float:
    """Compute exact FP64 tetrachoric correlation for a 2x2 contingency table in pure stdlib."""
    for name, v in (("n00", n00), ("n01", n01), ("n10", n10), ("n11", n11)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {v!r}")
    total = n00 + n01 + n10 + n11
    if total == 0:
        raise ValueError("Contingency table cannot be empty")
    p1_row = (n10 + n11) / total
    p1_col = (n01 + n11) / total
    if p1_row <= 0.0 or p1_row >= 1.0 or p1_col <= 0.0 or p1_col >= 1.0:
        raise ValueError("Degenerate single-class margin in 2x2 contingency table")
    p11_obs = n11 / total
    h = _norm_ppf(1.0 - p1_row)
    k = _norm_ppf(1.0 - p1_col)

    lo, hi = -0.999999, 0.999999
    f_lo = _bvn_upper_tail(h, k, lo) - p11_obs
    f_hi = _bvn_upper_tail(h, k, hi) - p11_obs
    if f_lo >= 0.0:
        return lo
    if f_hi <= 0.0:
        return hi
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        fm = _bvn_upper_tail(h, k, mid) - p11_obs
        if abs(fm) < 1e-13 or (hi - lo) < 1e-13:
            return mid
        if fm < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def eq3_contaminated_rater_bounds(sdp_fraction: float, gamma: float) -> tuple[float, float]:
    """Sharp contaminated-rater partial-identification interval (Eq. 3, Thakur & Vedula 2026)."""
    s = _check_finite(sdp_fraction, "sdp_fraction")
    g = _check_finite(gamma, "gamma")
    if not (0.0 <= s <= 1.0):
        raise ValueError(f"sdp_fraction must lie in [0, 1], got {s}")
    if not (0.0 <= g <= 1.0):
        raise ValueError(f"gamma must lie in [0, 1], got {g}")
    a = math.sqrt(s * (1.0 - g))
    b = math.sqrt(g * (1.0 - s))
    lo = (a - b) ** 2 if a >= b else 0.0
    hi = min(1.0, (a + b) ** 2)
    return lo, hi


def compute_sdp_from_correlations(
    *,
    rho_jj: float,
    rho_jh: float,
    rho_hh: float,
    n_judges: int | None = None,
    n_items: int | None = None,
    strict_heywood: bool = False,
) -> SDPReport:
    """Compute Shared Judge Divergence Percentage with explicit Heywood and power flags."""
    rjj = _check_finite(rho_jj, "rho_jj")
    rjh = _check_finite(rho_jh, "rho_jh")
    rhh = _check_finite(rho_hh, "rho_hh")
    if not (0.0 < rjj <= 1.0) or not (0.0 < rhh <= 1.0) or not (-1.0 <= rjh <= 1.0):
        raise ValueError("Require 0 < rho_jj <= 1, 0 < rho_hh <= 1, and -1 <= rho_jh <= 1")

    rho_star = rjh / math.sqrt(rjj * rhh)
    rho_star_sq = rho_star * rho_star
    sdp = 100.0 * (1.0 - rho_star_sq)
    heywood = bool(rho_star_sq > 1.0)
    if heywood and strict_heywood:
        raise ValueError(
            f"Heywood violation: rho*^2 = {rho_star_sq:.6f} > 1.0 yields negative SDP = {sdp:.3f}%"
        )
    ceiling = None if heywood else math.sqrt(max(0.0, 1.0 - sdp / 100.0))

    eff_votes: float | None = None
    if n_judges is not None:
        if isinstance(n_judges, bool) or n_judges < 1:
            raise ValueError(f"n_judges must be >= 1, got {n_judges!r}")
        eff_votes = float(n_judges) / (1.0 + (n_judges - 1) * rjj)

    if n_items is None:
        power_status = "SAMPLE_SIZE_UNSPECIFIED"
    elif n_items < 160:
        power_status = "UNDERPOWERED_FOR_DETECTION"
    elif n_items < 957:
        power_status = "UNDERPOWERED_TO_CERTIFY_BELOW_15PCT"
    else:
        power_status = "CERTIFIABLE"

    return SDPReport(
        rho_jj=rjj,
        rho_jh=rjh,
        rho_hh=rhh,
        rho_star=rho_star,
        sdp=sdp,
        correlation_ceiling=ceiling,
        effective_independent_votes=eff_votes,
        heywood_violation=heywood,
        power_status=power_status,
    )


__all__ = [
    "SDPReport",
    "compute_sdp_from_correlations",
    "eq3_contaminated_rater_bounds",
    "tetrachoric_correlation_stdlib",
]
