"""Pure-stdlib LLM-judge calibration guards and co-evolving evaluator isolation controls.

Zero third-party runtime dependencies: every statistical, optimization, incomplete-beta,
linear-algebra, and bootstrap primitive is implemented in exact 64-bit Python standard
library math.

Implements two ICLR 2027 auditing safety suites for ``blindtrial``:

1. **Noisy LLM-judge calibration guards (Li, ICLR 2027, arXiv:2605.09702):**
   - **Monotone-calibrator constant-target sanity gate:** Explicitly detects the ``z_t = 1``
     constant-target encoding collapse uncovered in Li arXiv v1 (Tables 10-12, Appendices
     H.8/H.9/H.15): single-class or severely unbalanced targets, calibrated binary accuracy
     exceeding the exact raw 1D monotone-threshold oracle, clipping-floor NLL collapse
     (``-log(1 - eps)``), and one-sided confidence-bin pileup.
   - **Appendix C anti-expert sign-flipping:** Fits Laplace-smoothed accuracy and Bayes-optimal
     log-odds weights ``log(p_k / (1 - p_k))`` strictly on a held-out calibration split,
     identifying anti-expert judges (``p_k < 0.5``) and safely inverting their votes to
     harvest their positive Bhattacharyya capacity
     ``C_k = -0.5 * log(1 - (2 p_k - 1)^2) > 0``.
   - **Appendix G multi-budget Gaussian multiplier bootstrap (Chernozhukov et al., 2013):**
     Simultaneous max-t familywise inference and confidence bands across correlated label
     budgets, with Cholesky acceleration and exact singular-correlation fallback.

2. **RQGM co-evolving evaluator isolation guards (Iacob et al., ICLR 2027, arXiv:2606.26294):**
   - **Own-grader self-scoring ban:** Loudly refuses any verdict where
     ``generator_id == grader_id`` to prevent the ``+1.10/7`` own-grader inflation observed
     in RQGM Table 10.
   - **``dep(z)`` selective-erasure dependency ledger (Algorithm 1 ``Erase_m``):** Erases
     only records whose dependency set includes an upgraded evaluator slot while preserving
     deterministic evaluator-independent anchor records (``dep(z) = empty``) and raw cached
     artifacts bit-identically.
   - **Power-of-two (``rho = 2``) anchor-gated checkpointing (Proposition 6):** Exponential
     checkpoint schedule verifying cumulative reprocessing work ``<= rho * B / (rho - 1)``
     (``<= 2B`` for ``rho = 2``) and Beta lower ``epsilon``-quantile best-belief
     (``BB_epsilon``, ``epsilon = 0.05``) challenger promotion with incumbent tie retention
     and minimum anchor sample floor (``>= 5``).
   - **Adversarial false-accept replay pool check (Section 3, Table 15):** Evaluates
     candidate evaluators on positive anchors, negative anchors, and planted failing patches
     wrongly accepted by displaced evaluators via ``Q_P(e) = p+/2 + p-/4 + r_P/4``, blocking
     regressing or over-lenient evaluators that accept planted failing patches or suffer
     positive-anchor recall collapse.

Every public entry point rejects ``NaN`` and ``Inf`` loudly with ``ValueError``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

Alternative = Literal["two-sided", "greater"]

_SQRT_2: float = math.sqrt(2.0)

DEFAULT_CLIP_EPS: float = 0.001
DEFAULT_MIN_CLASS_FRACTION: float = 0.20
DEFAULT_MIN_PARSE_RATE: float = 0.90
DEFAULT_BB_EPSILON: float = 0.05
DEFAULT_MIN_ANCHOR_OUTCOMES: int = 5
DEFAULT_CHECKPOINT_RHO: int = 2
DEFAULT_MAX_FALSE_ACCEPT_RATE: float = 0.20
DEFAULT_MIN_POSITIVE_ANCHOR_ACCURACY: float = 0.70


class ConstantTargetCollapseError(ValueError):
    """Raised when a monotone calibrator exhibits constant-target collapse artifacts."""


class SelfScoringViolationError(ValueError):
    """Raised when a generator attempts to score or grade its own output."""


class EvaluatorRegressionError(ValueError):
    """Raised when a challenger evaluator fails the adversarial false-accept replay pool."""


def _require_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_unit_prob(value: float, name: str) -> float:
    out = _require_finite_float(value, name)
    if not (0.0 <= out <= 1.0):
        raise ValueError(f"{name} must lie in [0, 1], got {out!r}")
    return out


def _require_binary_int(value: int, name: str) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    if not isinstance(value, int) or value not in (0, 1):
        raise ValueError(f"{name} must be binary 0 or 1, got {value!r}")
    return value


def _require_nonempty_id(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _require_int_ge(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF by monotone bisection (exact to ~1e-13)."""
    val = _require_finite_float(p, "p")
    if not (0.0 < val < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1), got {val!r}")
    lo = -10.0
    hi = 10.0
    while _norm_cdf(lo) > val:
        lo *= 2.0
    while _norm_cdf(hi) < val:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < val:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta."""
    max_iter = 200
    eps = 3e-15
    fpmin = 1e-300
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


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function ``I_x(a, b)`` in pure FP64 stdlib."""
    a_val = _require_finite_float(a, "a")
    b_val = _require_finite_float(b, "b")
    x_val = _require_unit_prob(x, "x")
    if a_val <= 0.0 or b_val <= 0.0:
        raise ValueError(f"Beta shape parameters must be > 0, got a={a_val!r}, b={b_val!r}")
    if x_val == 0.0:
        return 0.0
    if x_val == 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a_val + b_val)
        - math.lgamma(a_val)
        - math.lgamma(b_val)
        + a_val * math.log(x_val)
        + b_val * math.log(1.0 - x_val)
    )
    bt = math.exp(log_bt)
    if x_val < (a_val + 1.0) / (a_val + b_val + 2.0):
        return min(1.0, max(0.0, bt * _betacf(a_val, b_val, x_val) / a_val))
    return min(1.0, max(0.0, 1.0 - bt * _betacf(b_val, a_val, 1.0 - x_val) / b_val))


def beta_lower_quantile(
    successes: int,
    failures: int,
    epsilon: float = DEFAULT_BB_EPSILON,
) -> float:
    """Compute RQGM ``BB_epsilon(S, F)``: lower ``epsilon``-quantile of ``Beta(1+S, 1+F)``."""
    s_val = _require_int_ge(successes, "successes", 0)
    f_val = _require_int_ge(failures, "failures", 0)
    eps = _require_finite_float(epsilon, "epsilon")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"epsilon must lie strictly in (0, 1), got {eps!r}")
    a = float(1 + s_val)
    b = float(1 + f_val)
    lo = 0.0
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if regularized_incomplete_beta(a, b, mid) < eps:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Part 1: Li (ICLR 2027) Calibrate, Don't Curate guards
# ---------------------------------------------------------------------------


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    n = len(values)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * float(i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / float(n)
    my = sum(ry) / float(n)
    num = 0.0
    dx2 = 0.0
    dy2 = 0.0
    for a, b in zip(rx, ry, strict=True):
        da = a - mx
        db = b - my
        num += da * db
        dx2 += da * da
        dy2 += db * db
    if dx2 <= 0.0 or dy2 <= 0.0:
        return 0.0
    return num / math.sqrt(dx2 * dy2)


def compute_monotone_oracle_accuracy(
    raw_scores: Sequence[float],
    targets: Sequence[int],
) -> float:
    """Exact maximum accuracy attainable by ANY 1D monotone threshold on ``raw_scores``."""
    if len(raw_scores) == 0 or len(raw_scores) != len(targets):
        raise ValueError("raw_scores and targets must be non-empty and equal length")
    scores = [_require_finite_float(s, f"raw_scores[{i}]") for i, s in enumerate(raw_scores)]
    ys = [_require_binary_int(y, f"targets[{i}]") for i, y in enumerate(targets)]
    n = len(scores)
    total_pos = sum(ys)
    total_neg = n - total_pos

    order = sorted(zip(scores, ys, strict=True), key=lambda pair: pair[0])
    best_correct = max(total_pos, total_neg)

    # Sweep all distinct score thresholds; ties must receive the same predicted class
    # under any deterministic 1D function g(raw_score).
    prefix_pos = 0
    prefix_neg = 0
    idx = 0
    while idx < n:
        val = order[idx][0]
        while idx < n and order[idx][0] == val:
            if order[idx][1] == 1:
                prefix_pos += 1
            else:
                prefix_neg += 1
            idx += 1
        # Increasing rule: predict 1 for strictly greater scores, 0 for <= val.
        corr_inc = prefix_neg + (total_pos - prefix_pos)
        # Decreasing rule: predict 1 for <= val, 0 for strictly greater scores.
        corr_dec = prefix_pos + (total_neg - prefix_neg)
        if corr_inc > best_correct:
            best_correct = corr_inc
        if corr_dec > best_correct:
            best_correct = corr_dec
    return float(best_correct) / float(n)


@dataclass(frozen=True)
class CalibratorSanityReport:
    """Audit report from the Li (ICLR 2027) monotone-calibrator constant-target gate."""

    passed: bool
    findings: tuple[str, ...]
    n_items: int
    positive_rate: float
    raw_accuracy: float
    raw_monotone_oracle_accuracy: float
    calibrated_accuracy: float
    calibrated_nll: float
    nll_clip_floor: float
    spearman_rank_corr: float
    high_conf_fraction: float
    low_conf_fraction: float


def check_monotone_calibrator_sanity(
    raw_scores: Sequence[float],
    calibrated_probs: Sequence[float],
    targets: Sequence[int],
    *,
    raw_threshold: float = 0.5,
    clip_eps: float = DEFAULT_CLIP_EPS,
    min_class_fraction: float = DEFAULT_MIN_CLASS_FRACTION,
    accuracy_tol: float = 1e-9,
    nll_floor_multiplier: float = 1.5,
    raise_on_failure: bool = True,
) -> CalibratorSanityReport:
    """Detect the constant-target (``z_t = 1``) monotone-calibrator collapse artifact.

    Checks four independent invariants uncovered in the audit of Li (arXiv:2605.09702v1):
    1. Binary target balance: refuses single-class or severely unbalanced labels.
    2. Monotone accuracy bound: a 1D rank-preserving calibrator cannot exceed the exact
       best accuracy of any 1D monotone threshold on ``raw_scores``.
    3. Clipping-floor NLL collapse: flags calibrated NLL collapsing to ``-log(1 - clip_eps)``
       when raw accuracy is imperfect (e.g. ``70.4% -> NLL = 0.001``).
    4. One-sided confidence pileup: flags calibrated probabilities concentrated exclusively
       at one extreme (``> 0.8`` with zero ``< 0.2``, or vice versa).
    """
    n = len(raw_scores)
    if n == 0 or len(calibrated_probs) != n or len(targets) != n:
        raise ValueError("raw_scores, calibrated_probs, and targets must have identical length > 0")
    raw_thr = _require_finite_float(raw_threshold, "raw_threshold")
    eps = _require_finite_float(clip_eps, "clip_eps")
    if not (0.0 < eps < 0.5):
        raise ValueError(f"clip_eps must lie in (0, 0.5), got {eps!r}")
    min_frac = _require_finite_float(min_class_fraction, "min_class_fraction")
    if not (0.0 < min_frac <= 0.5):
        raise ValueError(f"min_class_fraction must lie in (0, 0.5], got {min_frac!r}")
    tol = _require_finite_float(accuracy_tol, "accuracy_tol")
    if tol < 0.0:
        raise ValueError(f"accuracy_tol must be >= 0, got {tol!r}")
    mult = _require_finite_float(nll_floor_multiplier, "nll_floor_multiplier")
    if mult < 1.0:
        raise ValueError(f"nll_floor_multiplier must be >= 1.0, got {mult!r}")

    raw = [_require_finite_float(x, f"raw_scores[{i}]") for i, x in enumerate(raw_scores)]
    probs = [
        _require_unit_prob(p, f"calibrated_probs[{i}]")
        for i, p in enumerate(calibrated_probs)
    ]
    ys = [_require_binary_int(y, f"targets[{i}]") for i, y in enumerate(targets)]

    pos_rate = float(sum(ys)) / float(n)
    raw_acc = float(
        sum(1 for x, y in zip(raw, ys, strict=True) if (1 if x >= raw_thr else 0) == y)
    ) / float(n)
    oracle_acc = compute_monotone_oracle_accuracy(raw, ys)
    cal_acc = float(
        sum(1 for p, y in zip(probs, ys, strict=True) if (1 if p >= 0.5 else 0) == y)
    ) / float(n)

    nll_sum = 0.0
    high_conf = 0
    low_conf = 0
    for p, y in zip(probs, ys, strict=True):
        pc = min(1.0 - eps, max(eps, p))
        nll_sum += -math.log(pc) if y == 1 else -math.log(1.0 - pc)
        if p > 0.8:
            high_conf += 1
        elif p < 0.2:
            low_conf += 1
    cal_nll = nll_sum / float(n)
    nll_floor = -math.log(1.0 - eps)
    high_frac = float(high_conf) / float(n)
    low_frac = float(low_conf) / float(n)
    rho = _spearman_corr(raw, probs)

    findings: list[str] = []
    if pos_rate == 0.0 or pos_rate == 1.0:
        findings.append(
            f"CONSTANT_TARGET_COLLAPSE: targets are single-class (positive_rate={pos_rate:.4f})"
        )
    elif pos_rate < min_frac or pos_rate > 1.0 - min_frac:
        findings.append(
            f"IMBALANCED_TARGET_ENCODING: positive_rate={pos_rate:.4f} outside "
            f"[{min_frac:.2f}, {1.0 - min_frac:.2f}]"
        )

    if cal_acc > oracle_acc + tol:
        findings.append(
            f"MONOTONE_ACCURACY_IMPOSSIBILITY: calibrated_accuracy={cal_acc:.4f} exceeds "
            f"exact 1D raw monotone oracle={oracle_acc:.4f}"
        )

    if cal_nll <= nll_floor * mult and raw_acc < 0.99:
        findings.append(
            f"CLIPPING_FLOOR_NLL_COLLAPSE: calibrated_nll={cal_nll:.6f} collapsed near "
            f"clipping floor {nll_floor:.6f} despite raw_accuracy={raw_acc:.4f}"
        )

    if (high_frac >= 0.80 and low_frac == 0.0) or (low_frac >= 0.80 and high_frac == 0.0):
        findings.append(
            f"ONE_SIDED_CONFIDENCE_PILEUP: high_conf(>0.8)={high_frac:.4f}, "
            f"low_conf(<0.2)={low_frac:.4f}"
        )

    report = CalibratorSanityReport(
        passed=len(findings) == 0,
        findings=tuple(findings),
        n_items=n,
        positive_rate=pos_rate,
        raw_accuracy=raw_acc,
        raw_monotone_oracle_accuracy=oracle_acc,
        calibrated_accuracy=cal_acc,
        calibrated_nll=cal_nll,
        nll_clip_floor=nll_floor,
        spearman_rank_corr=rho,
        high_conf_fraction=high_frac,
        low_conf_fraction=low_frac,
    )
    if raise_on_failure and not report.passed:
        raise ConstantTargetCollapseError("; ".join(report.findings))
    return report


def bhattacharyya_capacity(accuracy: float) -> float:
    """Compute Theorem 1 Bhattacharyya capacity ``C_k = -0.5 * log(1 - (2 p_k - 1)^2)``."""
    p = _require_finite_float(accuracy, "accuracy")
    if not (0.0 < p < 1.0):
        raise ValueError(f"accuracy must lie strictly in (0, 1), got {p!r}")
    margin = 2.0 * p - 1.0
    return -0.5 * math.log(1.0 - margin * margin)


@dataclass(frozen=True)
class JudgeCalibrationProfile:
    """Calibration statistics and Appendix C sign-flip profile for one judge."""

    judge_id: str
    n_total: int
    n_observed: int
    n_correct: int
    parse_rate: float
    estimated_accuracy: float
    log_odds_weight: float
    is_anti_expert: bool
    bhattacharyya_capacity: float
    retained: bool


@dataclass(frozen=True)
class CalibratedJudgePanel:
    """Held-out calibrated judge panel supporting anti-expert sign-flipping."""

    profiles: tuple[JudgeCalibrationProfile, ...]
    prior_log_odds: float
    min_parse_rate: float
    clip_eps: float

    @property
    def anti_expert_ids(self) -> tuple[str, ...]:
        """Return IDs of retained judges identified as anti-experts (``p_k < 0.5``)."""
        return tuple(p.judge_id for p in self.profiles if p.retained and p.is_anti_expert)

    @property
    def total_bhattacharyya_capacity(self) -> float:
        """Sum of Theorem 1 Bhattacharyya capacities across all retained judges."""
        return sum(p.bhattacharyya_capacity for p in self.profiles if p.retained)

    def predict_proba(
        self,
        eval_votes: Mapping[str, Sequence[int | None]],
    ) -> tuple[float, ...]:
        """Predict Bayes-optimal log-odds calibrated probabilities on held-out items.

        Anti-expert judges carry negative ``log_odds_weight = log(p_k / (1 - p_k)) < 0``,
        automatically flipping their votes without leaking evaluation targets.
        """
        retained = [p for p in self.profiles if p.retained]
        if not retained:
            raise ValueError("No retained judges in panel")
        n_items: int | None = None
        for prof in retained:
            if prof.judge_id not in eval_votes:
                raise ValueError(f"Missing eval votes for retained judge {prof.judge_id!r}")
            votes = eval_votes[prof.judge_id]
            if n_items is None:
                n_items = len(votes)
            elif len(votes) != n_items:
                raise ValueError(
                    f"Vote length mismatch for judge {prof.judge_id!r}: "
                    f"{len(votes)} vs {n_items}"
                )
        if n_items is None or n_items == 0:
            raise ValueError("eval_votes must contain at least one item")

        preds: list[float] = []
        for idx in range(n_items):
            logit = self.prior_log_odds
            for prof in retained:
                v = eval_votes[prof.judge_id][idx]
                if v is None:
                    continue
                b = _require_binary_int(v, f"eval_votes[{prof.judge_id!r}][{idx}]")
                sign = 1.0 if b == 1 else -1.0
                logit += sign * prof.log_odds_weight
            if logit >= 0.0:
                z = math.exp(-min(logit, 700.0))
                prob = 1.0 / (1.0 + z)
            else:
                z = math.exp(max(logit, -700.0))
                prob = z / (1.0 + z)
            preds.append(min(1.0 - self.clip_eps, max(self.clip_eps, prob)))
        return tuple(preds)

    def predict(self, eval_votes: Mapping[str, Sequence[int | None]]) -> tuple[int, ...]:
        """Return binary predictions thresholded at 0.5."""
        return tuple(1 if p >= 0.5 else 0 for p in self.predict_proba(eval_votes))


def fit_anti_expert_panel(
    cal_votes: Mapping[str, Sequence[int | None]],
    cal_targets: Sequence[int],
    *,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    min_parse_rate: float = DEFAULT_MIN_PARSE_RATE,
    clip_eps: float = DEFAULT_CLIP_EPS,
    use_empirical_prior: bool = False,
) -> CalibratedJudgePanel:
    """Fit Li (ICLR 2027, Appendix C) log-odds panel with anti-expert sign-flipping.

    Estimates each judge's smoothed accuracy ``p_hat_k = (c_k + a) / (n_k + a + b)`` on
    the held-out calibration split, assigns Bayes-optimal weight ``log(p_hat_k / (1 - p_hat_k))``
    (negative for anti-experts ``p_hat_k < 0.5``), and drops judges failing ``P1`` parseability.
    """
    if not cal_votes:
        raise ValueError("cal_votes must be non-empty")
    n_items = len(cal_targets)
    if n_items == 0:
        raise ValueError("cal_targets must be non-empty")
    a_p = _require_finite_float(prior_alpha, "prior_alpha")
    b_p = _require_finite_float(prior_beta, "prior_beta")
    if a_p <= 0.0 or b_p <= 0.0:
        raise ValueError("prior_alpha and prior_beta must be > 0")
    min_parse = _require_unit_prob(min_parse_rate, "min_parse_rate")
    eps = _require_finite_float(clip_eps, "clip_eps")
    if not (0.0 < eps < 0.5):
        raise ValueError(f"clip_eps must lie in (0, 0.5), got {eps!r}")

    ys = [_require_binary_int(y, f"cal_targets[{i}]") for i, y in enumerate(cal_targets)]
    if sum(ys) == 0 or sum(ys) == n_items:
        raise ConstantTargetCollapseError(
            "Calibration targets are single-class; balanced binary labels are required."
        )

    prior_log_odds = 0.0
    if use_empirical_prior:
        p1 = (float(sum(ys)) + a_p) / (float(n_items) + a_p + b_p)
        prior_log_odds = math.log(p1 / (1.0 - p1))

    profiles: list[JudgeCalibrationProfile] = []
    for raw_jid in sorted(cal_votes.keys()):
        jid = _require_nonempty_id(raw_jid, "judge_id")
        votes = cal_votes[raw_jid]
        if len(votes) != n_items:
            raise ValueError(
                f"cal_votes[{jid!r}] length {len(votes)} != cal_targets length {n_items}"
            )
        n_obs = 0
        n_corr = 0
        for idx, (v, y) in enumerate(zip(votes, ys, strict=True)):
            if v is None:
                continue
            b = _require_binary_int(v, f"cal_votes[{jid!r}][{idx}]")
            n_obs += 1
            if b == y:
                n_corr += 1
        parse_rate = float(n_obs) / float(n_items)
        est_acc = (float(n_corr) + a_p) / (float(n_obs) + a_p + b_p)
        weight = math.log(est_acc / (1.0 - est_acc))
        cap = bhattacharyya_capacity(est_acc)
        retained = parse_rate >= min_parse and n_obs > 0
        profiles.append(
            JudgeCalibrationProfile(
                judge_id=jid,
                n_total=n_items,
                n_observed=n_obs,
                n_correct=n_corr,
                parse_rate=parse_rate,
                estimated_accuracy=est_acc,
                log_odds_weight=weight,
                is_anti_expert=est_acc < 0.5,
                bhattacharyya_capacity=cap,
                retained=retained,
            )
        )
    return CalibratedJudgePanel(
        profiles=tuple(profiles),
        prior_log_odds=prior_log_odds,
        min_parse_rate=min_parse,
        clip_eps=eps,
    )


def _cholesky_factor(
    mat: Sequence[Sequence[float]],
    *,
    tol: float = 1e-12,
) -> list[list[float]] | None:
    d = len(mat)
    chol: list[list[float]] = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i + 1):
            acc = mat[i][j]
            for k in range(j):
                acc -= chol[i][k] * chol[j][k]
            if i == j:
                if not math.isfinite(acc) or acc <= tol:
                    return None
                chol[i][j] = math.sqrt(acc)
            else:
                chol[i][j] = acc / chol[j][j]
    return chol


@dataclass(frozen=True)
class MultiplierBootstrapResult:
    """Simultaneous multi-budget Gaussian multiplier bootstrap result (Li, Appendix G)."""

    budgets: tuple[int, ...]
    means: tuple[float, ...]
    std_errors: tuple[float, ...]
    t_stats: tuple[float, ...]
    m_obs: float
    critical_value: float
    c_095: float
    c_099: float
    c_0999: float
    bonferroni_critical_value: float
    p_joint: float
    rejected: bool
    simultaneous_ci_low: tuple[float, ...]
    simultaneous_ci_high: tuple[float, ...]
    n_splits: int
    n_boot: int
    alpha: float
    used_direct_multiplier_fallback: bool


def _empirical_quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    pos = max(0, min(n - 1, int(math.ceil(q * float(n))) - 1))
    return sorted_vals[pos]


def multi_budget_multiplier_bootstrap(
    split_diffs: Sequence[Sequence[float]],
    budgets: Sequence[int] | None = None,
    *,
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int = 0,
    alternative: Alternative = "two-sided",
) -> MultiplierBootstrapResult:
    """Chernozhukov et al. (2013) Gaussian multiplier bootstrap across label budgets.

    Implements Li (ICLR 2027, Appendix G) simultaneous familywise inference over a grid of
    ``M`` correlated label budgets ``T = {tau_1, ..., tau_M}`` from ``B`` splits of per-budget
    metric differences ``T_b(tau)``. Uses Cholesky sampling of ``N(0, Corr_hat)`` when
    strictly positive definite and automatically falls back to exact direct Gaussian
    multipliers ``(1 / sqrt(B - 1)) sum_b e_b R_{b, j}`` when ``Corr_hat`` is singular.
    """
    b_count = len(split_diffs)
    if b_count < 2:
        raise ValueError(f"Need at least 2 splits for multiplier bootstrap, got {b_count}")
    a_val = _require_finite_float(alpha, "alpha")
    if not (0.0 < a_val < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {a_val!r}")
    boot_count = _require_int_ge(n_boot, "n_boot", 100)
    if alternative not in ("two-sided", "greater"):
        raise ValueError(f"Unsupported alternative: {alternative!r}")

    m_count = len(split_diffs[0])
    if m_count == 0:
        raise ValueError("Each split row must contain at least one budget value")
    rows: list[list[float]] = []
    for b_idx, row in enumerate(split_diffs):
        if len(row) != m_count:
            raise ValueError(f"split_diffs[{b_idx}] has length {len(row)}, expected {m_count}")
        clean_row = [
            _require_finite_float(v, f"split_diffs[{b_idx}][{j}]")
            for j, v in enumerate(row)
        ]
        rows.append(clean_row)

    if budgets is None:
        budget_tuple = tuple(range(1, m_count + 1))
    else:
        if len(budgets) != m_count:
            raise ValueError(f"budgets length {len(budgets)} != {m_count}")
        budget_tuple = tuple(
            _require_int_ge(val, f"budgets[{i}]", 1) for i, val in enumerate(budgets)
        )

    means: list[float] = []
    stds: list[float] = []
    t_stats: list[float] = []
    sqrt_b = math.sqrt(float(b_count))
    for j in range(m_count):
        col = [rows[b][j] for b in range(b_count)]
        mu = sum(col) / float(b_count)
        var = sum((x - mu) * (x - mu) for x in col) / float(b_count - 1)
        sd = math.sqrt(max(0.0, var))
        if sd <= 1e-15:
            raise ValueError(
                f"Zero variance across splits at budget index {j} (budget={budget_tuple[j]})"
            )
        means.append(mu)
        stds.append(sd)
        t_stats.append(sqrt_b * mu / sd)

    if alternative == "two-sided":
        m_obs = max(abs(t) for t in t_stats)
        bonf_crit = _norm_ppf(1.0 - a_val / (2.0 * float(m_count)))
    else:
        m_obs = max(t_stats)
        bonf_crit = _norm_ppf(1.0 - a_val / float(m_count))

    # Standardized residuals R_{b, j}
    res: list[list[float]] = [
        [(rows[b][j] - means[j]) / stds[j] for j in range(m_count)]
        for b in range(b_count)
    ]
    denom = float(b_count - 1)
    corr: list[list[float]] = [[0.0] * m_count for _ in range(m_count)]
    for i in range(m_count):
        corr[i][i] = 1.0
        for j in range(i):
            c_ij = sum(res[b][i] * res[b][j] for b in range(b_count)) / denom
            corr[i][j] = c_ij
            corr[j][i] = c_ij

    chol = _cholesky_factor(corr)
    rng = random.Random(seed)
    boot_max: list[float] = []
    used_fallback = chol is None

    if chol is not None:
        for _ in range(boot_count):
            z_vec = [rng.gauss(0.0, 1.0) for _ in range(m_count)]
            cur_max = -math.inf
            for i in range(m_count):
                row_c = chol[i]
                xi = 0.0
                for k in range(i + 1):
                    xi += row_c[k] * z_vec[k]
                val = abs(xi) if alternative == "two-sided" else xi
                if val > cur_max:
                    cur_max = val
            boot_max.append(cur_max)
    else:
        inv_sqrt_df = 1.0 / math.sqrt(denom)
        for _ in range(boot_count):
            e_vec = [rng.gauss(0.0, 1.0) for _ in range(b_count)]
            cur_max = -math.inf
            for j in range(m_count):
                xi = 0.0
                for b in range(b_count):
                    xi += e_vec[b] * res[b][j]
                xi *= inv_sqrt_df
                val = abs(xi) if alternative == "two-sided" else xi
                if val > cur_max:
                    cur_max = val
            boot_max.append(cur_max)

    boot_max.sort()
    crit = _empirical_quantile(boot_max, 1.0 - a_val)
    c_095 = _empirical_quantile(boot_max, 0.95)
    c_099 = _empirical_quantile(boot_max, 0.99)
    c_0999 = _empirical_quantile(boot_max, 0.999)
    exceed = sum(1 for val in boot_max if val >= m_obs)
    p_joint = float(exceed + 1) / float(boot_count + 1)

    ci_low = tuple(means[j] - crit * stds[j] / sqrt_b for j in range(m_count))
    ci_high = tuple(means[j] + crit * stds[j] / sqrt_b for j in range(m_count))

    return MultiplierBootstrapResult(
        budgets=budget_tuple,
        means=tuple(means),
        std_errors=tuple(stds),
        t_stats=tuple(t_stats),
        m_obs=m_obs,
        critical_value=crit,
        c_095=c_095,
        c_099=c_099,
        c_0999=c_0999,
        bonferroni_critical_value=bonf_crit,
        p_joint=p_joint,
        rejected=m_obs > crit,
        simultaneous_ci_low=ci_low,
        simultaneous_ci_high=ci_high,
        n_splits=b_count,
        n_boot=boot_count,
        alpha=a_val,
        used_direct_multiplier_fallback=used_fallback,
    )


# ---------------------------------------------------------------------------
# Part 2: Iacob et al. (ICLR 2027) RQGM co-evolving evaluator isolation guards
# ---------------------------------------------------------------------------


def assert_independent_grader(generator_id: str, grader_id: str) -> None:
    """Enforce the RQGM own-grader self-scoring ban (Table 10 ``+1.10/7`` inflation guard)."""
    gen = _require_nonempty_id(generator_id, "generator_id")
    grd = _require_nonempty_id(grader_id, "grader_id")
    if gen == grd:
        raise SelfScoringViolationError(
            f"Own-grader self-scoring ban violated: generator_id={gen!r} == grader_id={grd!r}. "
            f"Co-evolved or identical graders cannot score their own outputs."
        )


@dataclass(frozen=True)
class VerdictRecord:
    """Dependency-tagged evaluation record ``z`` with ``dep(z)`` and ``kappa(z)``."""

    record_id: str
    artifact_id: str
    generator_id: str
    grader_id: str
    passed: bool
    score: float
    dep_slots: frozenset[str]
    criterion_version: str
    epoch: int


@dataclass(frozen=True)
class SelectiveErasureReport:
    """Audit receipt returned by ``EvaluatorDependencyLedger.erase_slot``."""

    slot_id: str
    new_epoch: int
    erased_record_ids: tuple[str, ...]
    preserved_anchor_count: int
    preserved_other_count: int
    cached_artifact_count: int


class EvaluatorDependencyLedger:
    """RQGM ``dep(z)`` selective-erasure dependency ledger (Iacob et al., Algorithm 1).

    Tracks evaluation verdicts tagged with evaluator slot dependencies ``dep(z)``, enforces
    the own-grader self-scoring ban on every insertion, preserves evaluator-independent
    deterministic anchors (``dep(z) = empty``) and raw cached artifacts across ``Erase_m``,
    and accounts for cumulative lazy reprocessing work.
    """

    def __init__(self) -> None:
        self._records: dict[str, VerdictRecord] = {}
        self._artifact_cache: dict[str, str] = {}
        self._slot_epochs: dict[str, int] = {}
        self.total_recorded_verdicts: int = 0
        self.total_reprocessed_verdicts: int = 0
        self.total_erased_verdicts: int = 0

    def record_verdict(
        self,
        *,
        record_id: str,
        artifact_id: str,
        generator_id: str,
        grader_id: str,
        passed: bool,
        score: float,
        dep_slots: Sequence[str] | frozenset[str] = (),
        criterion_version: str = "v1",
        artifact_payload: str = "",
        is_reprocessed: bool = False,
    ) -> VerdictRecord:
        """Record a dependency-tagged verdict after enforcing own-grader isolation."""
        rid = _require_nonempty_id(record_id, "record_id")
        aid = _require_nonempty_id(artifact_id, "artifact_id")
        assert_independent_grader(generator_id, grader_id)
        if not isinstance(passed, bool):
            raise ValueError(f"passed must be bool, got {type(passed).__name__}")
        sc = _require_finite_float(score, "score")
        cver = _require_nonempty_id(criterion_version, "criterion_version")

        clean_deps = frozenset(_require_nonempty_id(s, "dep_slot") for s in dep_slots)
        epoch = max((self._slot_epochs.get(slot, 0) for slot in clean_deps), default=0)

        rec = VerdictRecord(
            record_id=rid,
            artifact_id=aid,
            generator_id=generator_id.strip(),
            grader_id=grader_id.strip(),
            passed=passed,
            score=sc,
            dep_slots=clean_deps,
            criterion_version=cver,
            epoch=epoch,
        )
        self._records[rid] = rec
        if aid not in self._artifact_cache or artifact_payload:
            self._artifact_cache[aid] = artifact_payload
        self.total_recorded_verdicts += 1
        if is_reprocessed:
            self.total_reprocessed_verdicts += 1
        return rec

    def erase_slot(self, slot_id: str) -> SelectiveErasureReport:
        """Execute Algorithm 1 ``Erase_m``: delete only records with ``slot_id in dep(z)``."""
        slot = _require_nonempty_id(slot_id, "slot_id")
        new_epoch = self._slot_epochs.get(slot, 0) + 1
        self._slot_epochs[slot] = new_epoch

        erased: list[str] = []
        preserved_anchors = 0
        preserved_other = 0
        for rid, rec in list(self._records.items()):
            if slot in rec.dep_slots:
                del self._records[rid]
                erased.append(rid)
            elif len(rec.dep_slots) == 0:
                preserved_anchors += 1
            else:
                preserved_other += 1
        erased.sort()
        self.total_erased_verdicts += len(erased)
        return SelectiveErasureReport(
            slot_id=slot,
            new_epoch=new_epoch,
            erased_record_ids=tuple(erased),
            preserved_anchor_count=preserved_anchors,
            preserved_other_count=preserved_other,
            cached_artifact_count=len(self._artifact_cache),
        )

    def active_records(self) -> tuple[VerdictRecord, ...]:
        """Return all currently valid records sorted by ``record_id``."""
        return tuple(self._records[k] for k in sorted(self._records.keys()))

    def anchor_records(self) -> tuple[VerdictRecord, ...]:
        """Return evaluator-independent deterministic anchor records (``dep(z) = empty``)."""
        return tuple(
            self._records[k]
            for k in sorted(self._records.keys())
            if len(self._records[k].dep_slots) == 0
        )

    def cached_artifacts(self) -> Mapping[str, str]:
        """Return raw cached artifacts preserved across selective erasure for lazy re-scoring."""
        return dict(self._artifact_cache)


def is_power_of_two_checkpoint(step: int, *, rho: int = DEFAULT_CHECKPOINT_RHO) -> bool:
    """Return ``True`` iff ``step`` is an exponential checkpoint ``rho^k`` (``k >= 0``)."""
    n = _require_int_ge(step, "step", 1)
    r = _require_int_ge(rho, "rho", 2)
    cur = 1
    while cur < n:
        cur *= r
    return cur == n


def exponential_reprocessing_bound(
    total_budget: int,
    *,
    rho: int = DEFAULT_CHECKPOINT_RHO,
) -> float:
    """Proposition 6 upper bound on cumulative reprocessed records: ``rho * B / (rho - 1)``."""
    b_val = _require_int_ge(total_budget, "total_budget", 1)
    r = _require_int_ge(rho, "rho", 2)
    return float(r * b_val) / float(r - 1)


@dataclass(frozen=True)
class CheckpointPromotionDecision:
    """Anchor-gated ``BB_epsilon`` evaluator checkpoint promotion verdict."""

    step: int
    is_checkpoint: bool
    promoted: bool
    reason: str
    incumbent_bb: float
    challenger_bb: float
    epsilon: float


def evaluate_anchor_checkpoint_promotion(
    *,
    step: int,
    incumbent_successes: int,
    incumbent_failures: int,
    challenger_successes: int,
    challenger_failures: int,
    rho: int = DEFAULT_CHECKPOINT_RHO,
    epsilon: float = DEFAULT_BB_EPSILON,
    min_anchor_outcomes: int = DEFAULT_MIN_ANCHOR_OUTCOMES,
) -> CheckpointPromotionDecision:
    """Evaluate power-of-two checkpoint promotion via Beta ``BB_epsilon`` anchor gate.

    Implements Algorithm 1:
    - Evaluators stay frozen between exponential checkpoints ``step = rho^k``.
    - Challenger must have at least ``min_anchor_outcomes`` (default 5) anchor evaluations.
    - Promotion requires strictly higher ``BB_epsilon``; ties are retained by the incumbent.
    """
    n = _require_int_ge(step, "step", 1)
    inc_s = _require_int_ge(incumbent_successes, "incumbent_successes", 0)
    inc_f = _require_int_ge(incumbent_failures, "incumbent_failures", 0)
    chl_s = _require_int_ge(challenger_successes, "challenger_successes", 0)
    chl_f = _require_int_ge(challenger_failures, "challenger_failures", 0)
    min_n = _require_int_ge(min_anchor_outcomes, "min_anchor_outcomes", 1)
    eps = _require_finite_float(epsilon, "epsilon")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"epsilon must lie strictly in (0, 1), got {eps!r}")

    inc_bb = beta_lower_quantile(inc_s, inc_f, epsilon=eps)
    chl_bb = beta_lower_quantile(chl_s, chl_f, epsilon=eps)
    at_ckpt = is_power_of_two_checkpoint(n, rho=rho)

    if not at_ckpt:
        return CheckpointPromotionDecision(
            step=n,
            is_checkpoint=False,
            promoted=False,
            reason="FROZEN_WITHIN_EPOCH: evaluator updates are only permitted at checkpoints",
            incumbent_bb=inc_bb,
            challenger_bb=chl_bb,
            epsilon=eps,
        )
    if (chl_s + chl_f) < min_n:
        return CheckpointPromotionDecision(
            step=n,
            is_checkpoint=True,
            promoted=False,
            reason=(
                f"INSUFFICIENT_ANCHOR_OUTCOMES: challenger has {chl_s + chl_f} < {min_n}"
            ),
            incumbent_bb=inc_bb,
            challenger_bb=chl_bb,
            epsilon=eps,
        )
    if chl_bb > inc_bb:
        return CheckpointPromotionDecision(
            step=n,
            is_checkpoint=True,
            promoted=True,
            reason="PROMOTED: challenger strictly exceeds incumbent BB_epsilon on anchor",
            incumbent_bb=inc_bb,
            challenger_bb=chl_bb,
            epsilon=eps,
        )
    return CheckpointPromotionDecision(
        step=n,
        is_checkpoint=True,
        promoted=False,
        reason="INCUMBENT_RETAINED: ties and lower BB_epsilon stay with incumbent",
        incumbent_bb=inc_bb,
        challenger_bb=chl_bb,
        epsilon=eps,
    )


@dataclass(frozen=True)
class AdversarialPoolAuditResult:
    """Result of evaluating a candidate evaluator on the adversarial false-accept pool."""

    evaluator_id: str
    passed: bool
    findings: tuple[str, ...]
    positive_anchor_accuracy: float
    negative_anchor_accuracy: float
    pool_rejection_rate: float
    pool_false_accept_rate: float
    q_p_score: float
    incumbent_q_p_score: float | None


def check_adversarial_replay_pool(
    *,
    evaluator_id: str,
    positive_anchor_accepts: Sequence[bool],
    negative_anchor_rejects: Sequence[bool],
    adversarial_pool_rejects: Sequence[bool],
    incumbent_q_p_score: float | None = None,
    max_false_accept_rate: float = DEFAULT_MAX_FALSE_ACCEPT_RATE,
    min_positive_anchor_accuracy: float = DEFAULT_MIN_POSITIVE_ANCHOR_ACCURACY,
    raise_on_block: bool = True,
) -> AdversarialPoolAuditResult:
    """Block regressing or over-lenient evaluators using RQGM's adversarial replay pool.

    Computes ``Q_P(e) = 0.5 * p+(e) + 0.25 * p-(e) + 0.25 * r_P(e)`` (Iacob et al., Sec. 3)
    and rejects any candidate evaluator that:
    - Accepts too many planted failing patches in ``P[m]`` (``1 - r_P(e) > max_false_accept_rate``),
      blocking the Table 15 failure mode (reviewers accepting 81.8%-100% of failing patches),
    - Suffers positive-anchor recall collapse (``p+(e) < min_positive_anchor_accuracy``),
      blocking the APReS harshness drift (88% -> 80%), or
    - Fails to strictly beat ``incumbent_q_p_score`` when provided.
    """
    eid = _require_nonempty_id(evaluator_id, "evaluator_id")
    if (
        len(positive_anchor_accepts) == 0
        or len(negative_anchor_rejects) == 0
        or len(adversarial_pool_rejects) == 0
    ):
        raise ValueError(
            "positive_anchor_accepts, negative_anchor_rejects, and "
            "adversarial_pool_rejects must all be non-empty"
        )
    max_fa = _require_unit_prob(max_false_accept_rate, "max_false_accept_rate")
    min_pos = _require_unit_prob(min_positive_anchor_accuracy, "min_positive_anchor_accuracy")
    inc_qp: float | None = None
    if incumbent_q_p_score is not None:
        inc_qp = _require_unit_prob(incumbent_q_p_score, "incumbent_q_p_score")

    for i, flag in enumerate(positive_anchor_accepts):
        if not isinstance(flag, bool):
            raise ValueError(f"positive_anchor_accepts[{i}] must be bool")
    for i, flag in enumerate(negative_anchor_rejects):
        if not isinstance(flag, bool):
            raise ValueError(f"negative_anchor_rejects[{i}] must be bool")
    for i, flag in enumerate(adversarial_pool_rejects):
        if not isinstance(flag, bool):
            raise ValueError(f"adversarial_pool_rejects[{i}] must be bool")

    p_plus = float(sum(1 for x in positive_anchor_accepts if x)) / float(
        len(positive_anchor_accepts)
    )
    p_minus = float(sum(1 for x in negative_anchor_rejects if x)) / float(
        len(negative_anchor_rejects)
    )
    r_pool = float(sum(1 for x in adversarial_pool_rejects if x)) / float(
        len(adversarial_pool_rejects)
    )
    false_accept_rate = 1.0 - r_pool
    q_p = 0.5 * p_plus + 0.25 * p_minus + 0.25 * r_pool

    findings: list[str] = []
    if false_accept_rate > max_fa:
        findings.append(
            f"ADVERSARIAL_FALSE_ACCEPT_REGRESSION: false_accept_rate={false_accept_rate:.4f} "
            f"> max_false_accept_rate={max_fa:.4f} on planted failing pool"
        )
    if p_plus < min_pos:
        findings.append(
            f"POSITIVE_ANCHOR_RECALL_COLLAPSE: p+={p_plus:.4f} < min={min_pos:.4f}"
        )
    if inc_qp is not None and q_p <= inc_qp:
        findings.append(
            f"NO_Q_P_IMPROVEMENT: candidate Q_P={q_p:.4f} <= incumbent Q_P={inc_qp:.4f}"
        )

    result = AdversarialPoolAuditResult(
        evaluator_id=eid,
        passed=len(findings) == 0,
        findings=tuple(findings),
        positive_anchor_accuracy=p_plus,
        negative_anchor_accuracy=p_minus,
        pool_rejection_rate=r_pool,
        pool_false_accept_rate=false_accept_rate,
        q_p_score=q_p,
        incumbent_q_p_score=inc_qp,
    )
    if raise_on_block and not result.passed:
        raise EvaluatorRegressionError(f"Evaluator {eid!r} blocked: " + "; ".join(result.findings))
    return result


__all__ = [
    "AdversarialPoolAuditResult",
    "Alternative",
    "CalibratedJudgePanel",
    "CalibratorSanityReport",
    "CheckpointPromotionDecision",
    "ConstantTargetCollapseError",
    "DEFAULT_BB_EPSILON",
    "DEFAULT_CHECKPOINT_RHO",
    "DEFAULT_CLIP_EPS",
    "DEFAULT_MAX_FALSE_ACCEPT_RATE",
    "DEFAULT_MIN_ANCHOR_OUTCOMES",
    "DEFAULT_MIN_CLASS_FRACTION",
    "DEFAULT_MIN_PARSE_RATE",
    "DEFAULT_MIN_POSITIVE_ANCHOR_ACCURACY",
    "EvaluatorDependencyLedger",
    "EvaluatorRegressionError",
    "JudgeCalibrationProfile",
    "MultiplierBootstrapResult",
    "SelectiveErasureReport",
    "SelfScoringViolationError",
    "VerdictRecord",
    "assert_independent_grader",
    "beta_lower_quantile",
    "bhattacharyya_capacity",
    "check_adversarial_replay_pool",
    "check_monotone_calibrator_sanity",
    "compute_monotone_oracle_accuracy",
    "evaluate_anchor_checkpoint_promotion",
    "exponential_reprocessing_bound",
    "fit_anti_expert_panel",
    "is_power_of_two_checkpoint",
    "multi_budget_multiplier_bootstrap",
    "regularized_incomplete_beta",
]
