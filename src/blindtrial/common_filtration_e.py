"""Exact integer-arithmetic e-processes in a common filtration (P0-22, Tavyrikov 2026)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class KappaExactCertificate:
    """Exact rational/integer certificate for common-filtration Simes constant kappa_K."""

    k_max: int
    rate_a: Fraction
    scale_d: int
    sum_m: int
    kappa_upper: float
    masses: tuple[int, ...]


def exact_small_k_kappa(k: int) -> Fraction:
    """Return proved exact sharp common-filtration constants for K in {1, 2, 3}."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if k == 1:
        return Fraction(1, 1)
    if k == 2:
        return Fraction(4, 3)
    if k == 3:
        return Fraction(3, 2)
    raise ValueError(
        "Closed-form exact kappa_K is tabulated for K in {1, 2, 3}; use certify_kappa_exact_integer"
    )


def certify_kappa_exact_integer(
    k_max: int,
    *,
    a_num: int = 601,
    a_den: int = 250,
    scale_d: int = 10**12,
) -> KappaExactCertificate:
    """Run Appendix G.3 exact integer backward recursion certifying kappa_{k_max}.

    Uses ``A_{r,j} = (1 - a/j)^{-r} - 1`` and ``B_{r,j} = floor(D * A_{r,j})`` in exact
    arbitrary-precision integer arithmetic, reproducing sum(M_j) = 721444545784 and
    kappa_200 <= 4.138352688064736 < 4.14 at k_max=200, a=601/250, D=10^12.
    """
    if isinstance(k_max, bool) or k_max < 2:
        raise ValueError(f"k_max must be an integer >= 2, got {k_max!r}")
    if a_num <= 0 or a_den <= 0 or scale_d <= 0:
        raise ValueError("a_num, a_den, and scale_d must be strictly positive integers")
    a_frac = Fraction(a_num, a_den)
    if a_frac >= k_max:
        raise ValueError("Require 0 < a < k_max")

    j0 = (a_num // a_den) + 1
    b_mat: dict[tuple[int, int], int] = {}
    for r in range(j0, k_max + 1):
        for j in range(r, k_max + 1):
            num_base = a_den * j
            den_base = a_den * j - a_num
            num = pow(num_base, r) - pow(den_base, r)
            den = pow(den_base, r)
            b_mat[(r, j)] = (scale_d * num) // den

    d2 = scale_d * scale_d
    m_vals: dict[int, int] = {}
    for r in range(k_max, j0 - 1, -1):
        above = sum(b_mat[(r, j)] * m_vals[j] for j in range(r + 1, k_max + 1))
        rem = d2 - above
        if rem <= 0:
            m_vals[r] = 0
        else:
            brr = b_mat[(r, r)]
            m_vals[r] = (rem + brr - 1) // brr

    total_m = sum(m_vals.values())
    kappa_upper = float(a_frac) * (1.0 + total_m / float(scale_d))
    ordered = tuple(m_vals[r] for r in range(j0, k_max + 1))
    return KappaExactCertificate(
        k_max=k_max,
        rate_a=a_frac,
        scale_d=scale_d,
        sum_m=total_m,
        kappa_upper=kappa_upper,
        masses=ordered,
    )


def common_filtration_simes_test(
    p_values: Sequence[float],
    *,
    alpha: float = 0.05,
    kappa_k: float | None = None,
) -> bool:
    """Common-filtration Simes test rejecting if min_j (K * kappa_K * p_(j) / j) <= alpha."""
    if not p_values:
        raise ValueError("p_values must be non-empty")
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    ps: list[float] = []
    for i, p in enumerate(p_values):
        if isinstance(p, bool) or not math.isfinite(float(p)):
            raise ValueError(f"p_values[{i}] must be finite, got {p!r}")
        fp = float(p)
        if not (0.0 <= fp <= 1.0):
            raise ValueError(f"p_values[{i}] must lie in [0, 1], got {fp}")
        ps.append(fp)

    k = len(ps)
    if kappa_k is None:
        if k <= 3:
            kap = float(exact_small_k_kappa(k))
        else:
            kap = certify_kappa_exact_integer(k).kappa_upper
    else:
        if isinstance(kappa_k, bool) or not math.isfinite(float(kappa_k)) or float(kappa_k) < 1.0:
            raise ValueError(f"kappa_k must be finite and >= 1.0, got {kappa_k!r}")
        kap = float(kappa_k)

    ps.sort()
    return any((k * kap * p_j) / (j + 1) <= float(alpha) for j, p_j in enumerate(ps))


def check_unit_aligned_filtration(unit_events: Sequence[Mapping[str, object]]) -> None:
    """Enforce Remark 2.3: refuse mid-unit stopping or cross-coordinate same-unit betting."""
    for idx, ev in enumerate(unit_events):
        if bool(ev.get("stopped_mid_unit", False)):
            raise ValueError(
                f"Remark 2.3 filtration violation at index {idx}: mid-unit stopping breaks joint "
                "validity across correlated coordinates."
            )
        if bool(ev.get("cross_coord_bet", False)):
            raise ValueError(
                f"Remark 2.3 filtration violation at index {idx}: betting on nuisance estimates "
                "from sibling coordinates of the same unit breaks joint validity."
            )


__all__ = [
    "KappaExactCertificate",
    "certify_kappa_exact_integer",
    "check_unit_aligned_filtration",
    "common_filtration_simes_test",
    "exact_small_k_kappa",
]
