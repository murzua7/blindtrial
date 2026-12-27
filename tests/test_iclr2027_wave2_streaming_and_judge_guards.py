"""Failing-first tests for ICLR 2027 Wave 2 pure-stdlib streaming & judge guards.

Covers:
- Pure-stdlib AST check and ``sys.modules['numpy'] = None; sys.modules['scipy'] = None``
  runtime import isolation check.
- Li, Cai & Hu (ICLR 2027, #77): MG-GM scalar and VEC-GM vector martingalized U-statistics,
  exact Algorithm 1 parity, null Type-I control, mean/variance shift detection, singular
  covariance fallback, and finite-horizon VEC-WWR-LIL guard.
- Liu (ICLR 2027, #06): O(1)-state Barrier + Empirical Ranks zero prefix breaches vs
  unguarded ACI breaches, low full-set fallback rate, and loud refusal of empty-set gaming.
- Li (ICLR 2027, #72): monotone-calibrator constant-target sanity gate, Appendix C
  anti-expert sign-flipping on held-out splits, and Appendix G multi-budget multiplier
  bootstrap (including singular-correlation direct multiplier fallback).
- Iacob et al. (ICLR 2027, #75): RQGM own-grader self-scoring ban, dep(z) selective
  erasure ledger, rho = 2 power-of-two anchor-gated checkpointing (<= 2B reprocessing
  bound), and adversarial false-accept replay pool check.
- Strict NaN/Inf ValueError rejection on every public entry point.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import math
import random
import sys
from pathlib import Path
from typing import Any

import pytest

import blindtrial.judge_calibration_guards as jcg
import blindtrial.streaming_monitors as sm
from blindtrial.judge_calibration_guards import (
    ConstantTargetCollapseError,
    EvaluatorDependencyLedger,
    EvaluatorRegressionError,
    SelfScoringViolationError,
    assert_independent_grader,
    beta_lower_quantile,
    bhattacharyya_capacity,
    check_adversarial_replay_pool,
    check_monotone_calibrator_sanity,
    compute_monotone_oracle_accuracy,
    evaluate_anchor_checkpoint_promotion,
    exponential_reprocessing_bound,
    fit_anti_expert_panel,
    is_power_of_two_checkpoint,
    multi_budget_multiplier_bootstrap,
    regularized_incomplete_beta,
)
from blindtrial.streaming_monitors import (
    BarrierConformalController,
    EmptySetGamingError,
    MartingaleUStatMonitor,
    SmallNBoundaryGuardError,
    UnguardedACIController,
    VectorMartingaleUStatMonitor,
    barrier_request_probability,
    harmonic_number,
    multi_bandwidth_mmd_kernel,
    rbf_mmd_pair_kernel,
    robbins_gm_one_sided_g_plus,
    robbins_gm_one_sided_inv,
    robbins_gm_two_sided_g,
    robbins_gm_two_sided_inv,
    scalar_gm_boundary,
    scalar_gm_e_value,
    three_sample_homogeneity_kernel,
    validate_prediction_set_non_empty,
    validate_vector_boundary_choice,
    vector_gm_boundary,
    vector_wwr_lil_boundary,
)


def _binary_nll(probs: tuple[float, ...], targets: list[int], eps: float = 1e-3) -> float:
    total = 0.0
    for p, y in zip(probs, targets, strict=True):
        pc = min(1.0 - eps, max(eps, p))
        total += -math.log(pc) if y == 1 else -math.log(1.0 - pc)
    return total / float(len(targets))


# ---------------------------------------------------------------------------
# Pure-stdlib AST and runtime isolation checks
# ---------------------------------------------------------------------------


def test_pure_stdlib_ast_imports() -> None:
    """Both production modules must import strictly from Python's stdlib."""
    allowed = set(sys.stdlib_module_names) | {"__future__"}
    for mod in (sm, jcg):
        src_path = Path(inspect.getfile(mod))
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.add(node.module.split(".")[0])
        non_stdlib = imported - allowed
        assert non_stdlib == set(), f"{src_path.name} imported non-stdlib modules: {non_stdlib}"


def test_pure_stdlib_import_with_numpy_and_scipy_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh import must succeed when numpy and scipy are explicitly blocked."""
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.delitem(sys.modules, "blindtrial.streaming_monitors", raising=False)
    monkeypatch.delitem(sys.modules, "blindtrial.judge_calibration_guards", raising=False)
    fresh_sm = importlib.import_module("blindtrial.streaming_monitors")
    fresh_jcg = importlib.import_module("blindtrial.judge_calibration_guards")
    assert fresh_sm.__all__ == sorted(fresh_sm.__all__)
    assert fresh_jcg.__all__ == sorted(fresh_jcg.__all__)
    assert fresh_sm.harmonic_number(5) > 2.0
    assert fresh_jcg.bhattacharyya_capacity(0.75) > 0.0


# ---------------------------------------------------------------------------
# #77 Li, Cai & Hu (ICLR 2027): MG-GM & VEC-GM martingalized U-statistics
# ---------------------------------------------------------------------------


def test_mggm_algorithm1_exact_parity_with_bruteforce() -> None:
    """Algorithm 1 online O(1) updates must match brute-force row-average formulas to 1e-12."""
    rng = random.Random(101)
    xs: list[tuple[list[float], list[float]]] = [
        ([rng.gauss(0.0, 1.0)], [rng.gauss(0.0, 1.0)]) for _ in range(35)
    ]
    mon: MartingaleUStatMonitor[tuple[list[float], list[float]]] = MartingaleUStatMonitor(
        alpha=0.05,
        start_m=10,
        one_sided=True,
        kernel=lambda a, b: rbf_mmd_pair_kernel(a, b, bandwidth=1.0),
    )
    row_avgs: list[float] = []
    last = None
    for i, x in enumerate(xs):
        last = mon.update(x)
        if i >= 1:
            avg = sum(rbf_mmd_pair_kernel(x, xs[j], bandwidth=1.0) for j in range(i)) / float(i)
            row_avgs.append(avg)
    assert last is not None
    expected_u = sum(row_avgs) / float(len(row_avgs))
    expected_ss = sum((a - expected_u) ** 2 for a in row_avgs)
    expected_t = sum(1.0 / float(r) for r in range(1, len(xs)))
    expected_tau = math.sqrt(expected_ss / expected_t)
    assert abs(last.u_tilde - expected_u) < 1e-12
    assert abs(last.centered_ss - expected_ss) < 1e-12
    assert abs(last.harmonic_clock - expected_t) < 1e-12
    assert abs(last.tau_hat - expected_tau) < 1e-12
    assert last.small_m_warning is True


def test_mggm_null_type1_and_shift_detection() -> None:
    """Scalar MG-GM controls null Type-I <= alpha and detects mean and variance shifts."""
    rng = random.Random(2027)
    alpha = 0.05
    n_null_paths = 60
    n_steps = 80
    false_rejections = 0
    for _ in range(n_null_paths):
        mon: MartingaleUStatMonitor[tuple[list[float], list[float]]] = MartingaleUStatMonitor(
            alpha=alpha,
            start_m=20,
            one_sided=True,
            kernel=lambda a, b: rbf_mmd_pair_kernel(a, b, bandwidth=1.0),
        )
        for _step in range(n_steps):
            x = [rng.gauss(0.0, 1.0)]
            y = [rng.gauss(0.0, 1.0)]
            mon.update((x, y))
        if mon.ever_rejected:
            false_rejections += 1
    assert false_rejections / float(n_null_paths) <= alpha

    mean_mon: MartingaleUStatMonitor[tuple[list[float], list[float]]] = MartingaleUStatMonitor(
        alpha=alpha,
        start_m=20,
        one_sided=True,
        kernel=lambda a, b: rbf_mmd_pair_kernel(a, b, bandwidth=1.0),
    )
    for _ in range(90):
        mean_mon.update(([rng.gauss(0.0, 1.0)], [rng.gauss(1.0, 1.0)]))
    assert mean_mon.ever_rejected is True
    assert mean_mon.first_rejection_n is not None
    assert mean_mon.first_rejection_n <= 90
    assert mean_mon.max_e_value > 1.0 / alpha

    var_mon: MartingaleUStatMonitor[tuple[list[float], list[float]]] = MartingaleUStatMonitor(
        alpha=alpha,
        start_m=20,
        one_sided=True,
        kernel=lambda a, b: rbf_mmd_pair_kernel(a, b, bandwidth=1.0),
    )
    for _ in range(100):
        var_mon.update(([rng.gauss(0.0, 1.0)], [rng.gauss(0.0, 2.5)]))
    assert var_mon.ever_rejected is True
    assert var_mon.max_e_value > 1.0 / alpha


def test_vecgm_boundaries_wwr_lil_guard_and_homogeneity() -> None:
    """VEC-GM matches Li et al. Sec. 6.2 radii (10.65 vs 42.76) and refuses WWR-LIL at N<=2000."""
    t0 = harmonic_number(30)
    t_end = harmonic_number(2000)
    gm_r = vector_gm_boundary(t_end, t0, dim=3, alpha=0.05)
    lil_r = vector_wwr_lil_boundary(t_end, t0, dim=3, alpha=0.05)
    assert abs(gm_r - 10.65) < 0.05
    assert abs(lil_r - 42.76) < 0.05
    assert lil_r / gm_r > 3.9

    with pytest.raises(SmallNBoundaryGuardError):
        validate_vector_boundary_choice("vec_wwr_lil", max_n=2000, start_m=30, dim=3, alpha=0.05)
    with pytest.raises(SmallNBoundaryGuardError):
        VectorMartingaleUStatMonitor(
            dim=3, alpha=0.05, start_m=30, boundary="vec_wwr_lil", expected_max_n=2000
        )

    # Explicit opt-in succeeds and reports the inflation ratio.
    audit = validate_vector_boundary_choice(
        "vec_wwr_lil",
        max_n=2000,
        start_m=30,
        dim=3,
        alpha=0.05,
        allow_conservative_wwr_lil=True,
    )
    assert audit.inflation_ratio > 3.9

    rng = random.Random(303)
    Triple = tuple[list[float], list[float], list[float]]
    Pair = tuple[list[float], list[float]]

    null_vec: VectorMartingaleUStatMonitor[Triple] = VectorMartingaleUStatMonitor(
        dim=3,
        alpha=0.05,
        start_m=25,
        kernel=lambda a, b: three_sample_homogeneity_kernel(a, b, bandwidth=1.0),
    )
    for _ in range(70):
        obs = ([rng.gauss(0.0, 1.0)], [rng.gauss(0.0, 1.0)], [rng.gauss(0.0, 1.0)])
        null_vec.update(obs)
    assert null_vec.ever_rejected is False

    alt_vec: VectorMartingaleUStatMonitor[Pair] = VectorMartingaleUStatMonitor(
        dim=3,
        alpha=0.05,
        start_m=20,
        kernel=lambda a, b: multi_bandwidth_mmd_kernel(a, b, bandwidths=(0.5, 1.0, 2.0)),
    )
    for _ in range(85):
        alt_vec.update(([rng.gauss(0.0, 1.0)], [rng.gauss(1.2, 1.0)]))
    assert alt_vec.ever_rejected is True
    assert alt_vec.max_e_value > 1.0 / 0.05


def test_vecgm_singular_covariance_fallback_to_rd() -> None:
    """Rank-deficient covariance falls back to R^d (no crash, no false rejection)."""
    mon: VectorMartingaleUStatMonitor[object] = VectorMartingaleUStatMonitor(
        dim=2, alpha=0.05, start_m=5
    )
    last = None
    for step in range(1, 15):
        val = float(step) * 0.1
        # Perfectly collinear coordinates -> rank-1 singular covariance.
        last = mon.update_from_row_average((val, val))
    assert last is not None
    assert last.monitoring_active is True
    assert last.singular_cov is True
    assert last.mahalanobis_sq is None
    assert last.rejected is False


# ---------------------------------------------------------------------------
# #06 Liu (ICLR 2027): Barrier + Empirical Ranks hard coverage controller
# ---------------------------------------------------------------------------


def test_barrier_zero_prefix_breaches_vs_unguarded_aci_and_low_full_set() -> None:
    """Barrier achieves 0 prefix breaches on stationary & shifted streams while ACI breaches."""
    rng = random.Random(42)
    stat_scores = [rng.random() for _ in range(500)]
    shift_scores = [rng.random() * 0.7 for _ in range(200)] + [
        min(1.0, 0.2 + rng.random() * 0.8) for _ in range(200)
    ]

    # Stationary stream: 0 prefix breaches and low full-set fallback rate.
    b_stat = BarrierConformalController(
        alpha=0.10, domain_bound=1.0, min_threshold_floor=1e-4, seed=7
    )
    stat_steps, b_stat_sum = b_stat.run_stream(stat_scores)
    aci_stat_sum = UnguardedACIController(alpha=0.10, gamma=0.005, domain_bound=1.0).run_stream(
        stat_scores
    )
    assert b_stat_sum.prefix_breaches == 0
    assert b_stat_sum.max_excess_over_budget == 0
    assert b_stat_sum.empty_set_count == 0
    assert all(s.cumulative_miscoverages <= s.budget for s in stat_steps)
    assert all(s.threshold >= 1e-4 for s in stat_steps)
    assert b_stat_sum.full_set_rate < 0.08
    assert aci_stat_sum.prefix_breaches > 0

    # Abrupt upward shift: Barrier still guarantees 0 prefix breaches; ACI breaches heavily.
    b_shift = BarrierConformalController(
        alpha=0.10, domain_bound=1.0, min_threshold_floor=1e-4, seed=7
    )
    shift_steps, b_shift_sum = b_shift.run_stream(shift_scores)
    aci_shift_sum = UnguardedACIController(alpha=0.10, gamma=0.005, domain_bound=1.0).run_stream(
        shift_scores
    )
    assert b_shift_sum.prefix_breaches == 0
    assert b_shift_sum.empty_set_count == 0
    assert all(s.cumulative_miscoverages <= s.budget for s in shift_steps)
    assert aci_shift_sum.prefix_breaches > 0
    assert aci_shift_sum.max_excess_over_budget >= 5


def test_barrier_refuses_empty_set_gaming_and_clamps_upper_barrier() -> None:
    """Empty-set gaming is refused loudly; upper-barrier J_t=0 clamps to non-empty floor."""
    with pytest.raises(EmptySetGamingError):
        BarrierConformalController(alpha=0.10, allow_empty_set=True)
    with pytest.raises(EmptySetGamingError):
        BarrierConformalController(alpha=0.10, min_threshold_floor=0.0)
    with pytest.raises(EmptySetGamingError):
        validate_prediction_set_non_empty(0.0, min_set_floor=1e-6)
    with pytest.raises(EmptySetGamingError):
        validate_prediction_set_non_empty(0.5, min_set_floor=0.0)

    # All-zero scores drive slack G_t up to L_t, triggering J_t = 0 -> clamped non-empty!
    ctrl = BarrierConformalController(
        alpha=0.25, domain_bound=1.0, min_threshold_floor=0.05, seed=0
    )
    steps, summary = ctrl.run_stream([0.0] * 80)
    assert summary.prefix_breaches == 0
    assert summary.empty_set_count == 0
    assert summary.empty_floor_clamped_count > 0
    assert all(s.threshold >= 0.05 for s in steps)


# ---------------------------------------------------------------------------
# #72 Li (ICLR 2027): Calibrate, Don't Curate guards
# ---------------------------------------------------------------------------


def test_monotone_calibrator_constant_target_and_accuracy_impossibility_gate() -> None:
    """Detects z_t=1 collapse and 70.4%->100% monotone impossibility, passes valid calibration."""
    rng = random.Random(72)
    n = 120
    # Defect 1: Constant-target encoding z_t = 1 with clipping-floor NLL ~ 0.001.
    raw_const = [0.3 + 0.6 * rng.random() for _ in range(n)]
    cal_const = [0.999 for _ in range(n)]
    targets_const = [1] * n
    with pytest.raises(ConstantTargetCollapseError) as exc_const:
        check_monotone_calibrator_sanity(raw_const, cal_const, targets_const)
    msg = str(exc_const.value)
    assert "CONSTANT_TARGET_COLLAPSE" in msg
    assert "CLIPPING_FLOOR_NLL_COLLAPSE" in msg
    assert "ONE_SIDED_CONFIDENCE_PILEUP" in msg

    # Defect 2: Balanced targets where raw score has ~70% monotone oracle, yet
    # "calibrated" probs claim 100% accuracy (impossible for any 1D monotone map).
    targets_bal = [0] * (n // 2) + [1] * (n // 2)
    raw_noisy = [0.25 if i < n // 2 else 0.75 for i in range(n)]
    # Plant 30% label-flipped raw scores so oracle accuracy is strictly <= 0.70.
    for i in range(0, 18):
        raw_noisy[i] = 0.75
        raw_noisy[n // 2 + i] = 0.25
    oracle = compute_monotone_oracle_accuracy(raw_noisy, targets_bal)
    assert oracle == pytest.approx(0.70)
    cheating_probs = [0.05 if y == 0 else 0.95 for y in targets_bal]
    report_imp = check_monotone_calibrator_sanity(
        raw_noisy, cheating_probs, targets_bal, raise_on_failure=False
    )
    assert report_imp.passed is False
    assert any("MONOTONE_ACCURACY_IMPOSSIBILITY" in f for f in report_imp.findings)

    # Valid balanced calibration passes cleanly.
    valid_probs = [0.25 if s < 0.5 else 0.75 for s in raw_noisy]
    ok = check_monotone_calibrator_sanity(raw_noisy, valid_probs, targets_bal)
    assert ok.passed is True
    assert ok.findings == ()
    assert ok.calibrated_accuracy <= ok.raw_monotone_oracle_accuracy + 1e-12


def test_anti_expert_sign_flipping_beats_majority_and_pruning_on_heldout() -> None:
    """Appendix C log-odds sign-flipping harvests anti-experts (p < 0.5) on held-out splits."""
    rng = random.Random(7201)
    true_accs = {
        "expert_a": 0.72,
        "expert_b": 0.74,
        "anti_1": 0.20,
        "anti_2": 0.18,
        "anti_3": 0.22,
        "broken_parser": 0.80,
    }

    def _sample_split(n: int) -> tuple[dict[str, list[int | None]], list[int]]:
        targets = [0] * (n // 2) + [1] * (n // 2)
        rng.shuffle(targets)
        votes: dict[str, list[int | None]] = {}
        for jid, acc in true_accs.items():
            col: list[int | None] = []
            for y in targets:
                if jid == "broken_parser" and rng.random() < 0.40:
                    col.append(None)
                else:
                    col.append(y if rng.random() < acc else 1 - y)
            votes[jid] = col
        return votes, targets

    cal_votes, cal_targets = _sample_split(300)
    eval_votes, eval_targets = _sample_split(300)

    panel = fit_anti_expert_panel(cal_votes, cal_targets, min_parse_rate=0.90)
    prof_by_id = {p.judge_id: p for p in panel.profiles}
    assert prof_by_id["broken_parser"].retained is False
    assert set(panel.anti_expert_ids) == {"anti_1", "anti_2", "anti_3"}
    for aid in panel.anti_expert_ids:
        assert prof_by_id[aid].log_odds_weight < 0.0
        assert prof_by_id[aid].bhattacharyya_capacity > 0.10

    flipped_probs = panel.predict_proba(eval_votes)
    flipped_preds = panel.predict(eval_votes)
    flipped_acc = sum(
        1 for p, y in zip(flipped_preds, eval_targets, strict=True) if p == y
    ) / float(len(eval_targets))
    flipped_nll = _binary_nll(flipped_probs, eval_targets)

    # Compare against (a) naive majority vote over all retained judges and
    # (b) accuracy-pruned panel keeping only p > 0.5 judges.
    pruned_votes = {k: cal_votes[k] for k in ("expert_a", "expert_b")}
    pruned_panel = fit_anti_expert_panel(pruned_votes, cal_targets, min_parse_rate=0.90)
    pruned_probs = pruned_panel.predict_proba(
        {k: eval_votes[k] for k in ("expert_a", "expert_b")}
    )
    pruned_nll = _binary_nll(pruned_probs, eval_targets)

    retained_ids = [p.judge_id for p in panel.profiles if p.retained]
    mv_correct = 0
    for i, y in enumerate(eval_targets):
        ones = sum(1 for jid in retained_ids if eval_votes[jid][i] == 1)
        pred = 1 if ones * 2 >= len(retained_ids) else 0
        if pred == y:
            mv_correct += 1
    mv_acc = float(mv_correct) / float(len(eval_targets))

    assert flipped_acc > mv_acc + 0.25
    assert flipped_acc > 0.85
    assert flipped_nll < pruned_nll


def test_multi_budget_multiplier_bootstrap_correlated_and_singular() -> None:
    """Appendix G bootstrap beats Bonferroni under correlation and handles rank loss."""
    rng = random.Random(7202)
    budgets = (20, 30, 50, 75, 100, 150)

    # Null correlated splits: shared latent factor -> tighter than Bonferroni, no false reject.
    null_splits: list[list[float]] = []
    for _ in range(120):
        common = rng.gauss(0.0, 0.9)
        null_splits.append([common + rng.gauss(0.0, 0.2) for _ in budgets])
    res_null = multi_budget_multiplier_bootstrap(
        null_splits, budgets=budgets, alpha=0.05, n_boot=1500, seed=11
    )
    assert res_null.used_direct_multiplier_fallback is False
    assert res_null.critical_value < res_null.bonferroni_critical_value
    assert res_null.rejected is False
    assert res_null.p_joint > 0.05

    # Alternative with positive NLL reduction across budgets -> loud simultaneous rejection.
    alt_splits = [[val + 0.45 for val in row] for row in null_splits]
    res_alt = multi_budget_multiplier_bootstrap(
        alt_splits, budgets=budgets, alpha=0.05, n_boot=1500, seed=11
    )
    assert res_alt.rejected is True
    assert res_alt.p_joint < 0.01
    assert all(lo > 0.0 for lo in res_alt.simultaneous_ci_low)

    # Singular (collinear) budget columns trigger exact direct Gaussian multiplier fallback.
    singular_splits = [[row[0], row[0], row[1]] for row in null_splits[:40]]
    res_sing = multi_budget_multiplier_bootstrap(
        singular_splits, budgets=(10, 20, 30), alpha=0.05, n_boot=500, seed=19
    )
    assert res_sing.used_direct_multiplier_fallback is True
    assert math.isfinite(res_sing.critical_value)


# ---------------------------------------------------------------------------
# #75 Iacob et al. (ICLR 2027): RQGM co-evolving evaluator isolation guards
# ---------------------------------------------------------------------------


def test_rqgm_own_grader_self_scoring_ban() -> None:
    """Self-scoring (generator_id == grader_id) is loudly refused everywhere."""
    with pytest.raises(SelfScoringViolationError):
        assert_independent_grader("prover_v3", "prover_v3")
    with pytest.raises(SelfScoringViolationError):
        assert_independent_grader(" prover_v3 ", "prover_v3")

    ledger = EvaluatorDependencyLedger()
    with pytest.raises(SelfScoringViolationError):
        ledger.record_verdict(
            record_id="r1",
            artifact_id="patch_1",
            generator_id="coder_7",
            grader_id="coder_7",
            passed=True,
            score=4.95,
            dep_slots=("review_slot",),
        )
    assert len(ledger.active_records()) == 0


def test_rqgm_dep_selective_erasure_and_power_of_two_reprocessing_bound() -> None:
    """Erase_m isolates dep(z) records, keeps anchors/artifacts, and rho=2 caps work <= 2B."""
    ledger = EvaluatorDependencyLedger()
    # Deterministic evaluator-independent anchor records (dep_slots empty).
    a1 = ledger.record_verdict(
        record_id="anchor_1",
        artifact_id="patch_1",
        generator_id="coder_a",
        grader_id="tier0_conservation_suite",
        passed=True,
        score=1.0,
        dep_slots=(),
        artifact_payload="diff --git a/sim.py b/sim.py",
    )
    # Records depending on slot_review and slot_style.
    ledger.record_verdict(
        record_id="rev_1",
        artifact_id="patch_1",
        generator_id="coder_a",
        grader_id="reviewer_v1",
        passed=True,
        score=0.8,
        dep_slots=("slot_review",),
    )
    other = ledger.record_verdict(
        record_id="style_1",
        artifact_id="patch_1",
        generator_id="coder_a",
        grader_id="style_v1",
        passed=True,
        score=0.9,
        dep_slots=("slot_style",),
    )

    receipt = ledger.erase_slot("slot_review")
    assert receipt.erased_record_ids == ("rev_1",)
    assert receipt.preserved_anchor_count == 1
    assert receipt.preserved_other_count == 1
    assert receipt.new_epoch == 1
    assert ledger.anchor_records() == (a1,)
    assert ledger.active_records() == (a1, other)
    assert ledger.cached_artifacts()["patch_1"] == "diff --git a/sim.py b/sim.py"

    # Simulate B = 64 steps with power-of-two checkpoints (rho = 2) and anchor-gated promotions.
    total_budget = 64
    sim_ledger = EvaluatorDependencyLedger()
    inc_s, inc_f = 6, 4
    reprocessed = 0
    for step in range(1, total_budget + 1):
        sim_ledger.record_verdict(
            record_id=f"slot_{step}",
            artifact_id=f"art_{step}",
            generator_id="gen_1",
            grader_id=f"eval_epoch_{step}",
            passed=True,
            score=0.7,
            dep_slots=("slot_m",),
            artifact_payload=f"payload_{step}",
        )
        # Try promoting a stronger challenger at every step.
        decision = evaluate_anchor_checkpoint_promotion(
            step=step,
            incumbent_successes=inc_s,
            incumbent_failures=inc_f,
            challenger_successes=inc_s + 2,
            challenger_failures=inc_f,
            rho=2,
        )
        if not is_power_of_two_checkpoint(step, rho=2):
            assert decision.promoted is False
            assert "FROZEN_WITHIN_EPOCH" in decision.reason
        else:
            assert decision.promoted is True
            erased = sim_ledger.erase_slot("slot_m")
            reprocessed += len(erased.erased_record_ids)
            for idx, aid in enumerate(sorted(sim_ledger.cached_artifacts().keys())):
                sim_ledger.record_verdict(
                    record_id=f"re_{step}_{idx}",
                    artifact_id=aid,
                    generator_id="gen_1",
                    grader_id=f"eval_new_{step}",
                    passed=True,
                    score=0.75,
                    dep_slots=("slot_m",),
                    is_reprocessed=True,
                )
            inc_s += 2

    bound = exponential_reprocessing_bound(total_budget, rho=2)
    assert bound == pytest.approx(2.0 * float(total_budget))
    assert float(reprocessed) <= bound
    assert float(sim_ledger.total_reprocessed_verdicts) <= bound

    # Verify minimum anchor outcome floor (< 5) and incumbent tie retention.
    too_few = evaluate_anchor_checkpoint_promotion(
        step=8,
        incumbent_successes=5,
        incumbent_failures=5,
        challenger_successes=4,
        challenger_failures=0,
        min_anchor_outcomes=5,
    )
    assert too_few.promoted is False
    assert "INSUFFICIENT_ANCHOR_OUTCOMES" in too_few.reason

    tie = evaluate_anchor_checkpoint_promotion(
        step=8,
        incumbent_successes=10,
        incumbent_failures=2,
        challenger_successes=10,
        challenger_failures=2,
    )
    assert tie.promoted is False
    assert "INCUMBENT_RETAINED" in tie.reason
    assert beta_lower_quantile(10, 2, 0.05) == pytest.approx(tie.incumbent_bb)


def test_rqgm_adversarial_false_accept_replay_pool_blocks_regressing_evaluators() -> None:
    """Blocks lenient evaluators accepting planted failing patches and harsh recall collapse."""
    # Table 15 failure mode: lenient reviewer accepts 85% of planted failing patches.
    with pytest.raises(EvaluatorRegressionError) as exc_lenient:
        check_adversarial_replay_pool(
            evaluator_id="lenient_reviewer",
            positive_anchor_accepts=[True] * 18 + [False] * 2,
            negative_anchor_rejects=[True] * 16 + [False] * 4,
            adversarial_pool_rejects=[True] * 3 + [False] * 17,
            max_false_accept_rate=0.20,
        )
    assert "ADVERSARIAL_FALSE_ACCEPT_REGRESSION" in str(exc_lenient.value)

    # APReS harshness failure: rejects everything, collapsing positive anchor recall to 0.50.
    with pytest.raises(EvaluatorRegressionError) as exc_harsh:
        check_adversarial_replay_pool(
            evaluator_id="over_harsh_reviewer",
            positive_anchor_accepts=[True] * 10 + [False] * 10,
            negative_anchor_rejects=[True] * 20,
            adversarial_pool_rejects=[True] * 20,
            min_positive_anchor_accuracy=0.70,
        )
    assert "POSITIVE_ANCHOR_RECALL_COLLAPSE" in str(exc_harsh.value)

    # Strong challenger strictly beats incumbent Q_P and passes all guards.
    ok = check_adversarial_replay_pool(
        evaluator_id="hardened_reviewer_v2",
        positive_anchor_accepts=[True] * 17 + [False] * 3,
        negative_anchor_rejects=[True] * 18 + [False] * 2,
        adversarial_pool_rejects=[True] * 19 + [False] * 1,
        incumbent_q_p_score=0.80,
    )
    assert ok.passed is True
    assert ok.pool_false_accept_rate == pytest.approx(0.05)
    assert ok.q_p_score == pytest.approx(0.5 * 0.85 + 0.25 * 0.90 + 0.25 * 0.95)


# ---------------------------------------------------------------------------
# Strict NaN / Inf ValueError rejection across EVERY public entry point
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_strict_nan_inf_rejection_every_public_entry_point(bad: float) -> None:
    """Every public entry point in both modules must reject NaN and Inf with ValueError."""
    # streaming_monitors entry points
    with pytest.raises(ValueError):
        robbins_gm_two_sided_g(bad)
    with pytest.raises(ValueError):
        robbins_gm_two_sided_inv(bad)
    with pytest.raises(ValueError):
        robbins_gm_one_sided_g_plus(bad)
    with pytest.raises(ValueError):
        robbins_gm_one_sided_inv(bad)
    with pytest.raises(ValueError):
        scalar_gm_boundary(bad, 1.0, 0.05)
    with pytest.raises(ValueError):
        scalar_gm_e_value(bad, 1.0, 2.0, 1.0)
    with pytest.raises(ValueError):
        vector_gm_boundary(bad, 1.0, 3, 0.05)
    with pytest.raises(ValueError):
        vector_wwr_lil_boundary(bad, 1.0, 3, 0.05)
    with pytest.raises(ValueError):
        validate_vector_boundary_choice("vec_gm", max_n=100, alpha=bad)
    with pytest.raises(ValueError):
        rbf_mmd_pair_kernel(([bad], [0.0]), ([0.0], [0.0]))
    with pytest.raises(ValueError):
        multi_bandwidth_mmd_kernel(([0.0], [0.0]), ([0.0], [0.0]), bandwidths=(bad,))
    with pytest.raises(ValueError):
        three_sample_homogeneity_kernel(([bad], [0.0], [0.0]), ([0.0], [0.0], [0.0]))

    smon: MartingaleUStatMonitor[object] = MartingaleUStatMonitor(alpha=0.05, start_m=5)
    with pytest.raises(ValueError):
        smon.update_from_row_average(bad)
    with pytest.raises(ValueError):
        MartingaleUStatMonitor(alpha=bad)

    vmon: VectorMartingaleUStatMonitor[object] = VectorMartingaleUStatMonitor(
        dim=2, alpha=0.05, start_m=5
    )
    with pytest.raises(ValueError):
        vmon.update_from_row_average((bad, 0.0))
    with pytest.raises(ValueError):
        VectorMartingaleUStatMonitor(dim=2, theta_0=(bad, 0.0))

    with pytest.raises(ValueError):
        validate_prediction_set_non_empty(bad)
    with pytest.raises(ValueError):
        barrier_request_probability(5, bad, 0.10)
    bctrl = BarrierConformalController(alpha=0.10)
    with pytest.raises(ValueError):
        bctrl.step(bad)
    with pytest.raises(ValueError):
        BarrierConformalController(alpha=bad)
    aci = UnguardedACIController(alpha=0.10)
    with pytest.raises(ValueError):
        aci.step(bad)

    # judge_calibration_guards entry points
    with pytest.raises(ValueError):
        regularized_incomplete_beta(bad, 2.0, 0.5)
    with pytest.raises(ValueError):
        beta_lower_quantile(5, 5, epsilon=bad)
    with pytest.raises(ValueError):
        compute_monotone_oracle_accuracy([bad, 0.5], [0, 1])
    with pytest.raises(ValueError):
        check_monotone_calibrator_sanity([bad, 0.5], [0.2, 0.8], [0, 1])
    with pytest.raises(ValueError):
        check_monotone_calibrator_sanity([0.2, 0.8], [bad, 0.8], [0, 1])
    with pytest.raises(ValueError):
        bhattacharyya_capacity(bad)
    with pytest.raises(ValueError):
        fit_anti_expert_panel({"j1": [0, 1]}, [0, 1], prior_alpha=bad)
    with pytest.raises(ValueError):
        multi_budget_multiplier_bootstrap([[bad, 0.1], [0.2, 0.3]])

    ledger = EvaluatorDependencyLedger()
    with pytest.raises(ValueError):
        ledger.record_verdict(
            record_id="r_bad",
            artifact_id="a_1",
            generator_id="gen",
            grader_id="grd",
            passed=True,
            score=bad,
        )
    with pytest.raises(ValueError):
        evaluate_anchor_checkpoint_promotion(
            step=4,
            incumbent_successes=5,
            incumbent_failures=5,
            challenger_successes=7,
            challenger_failures=3,
            epsilon=bad,
        )
    with pytest.raises(ValueError):
        check_adversarial_replay_pool(
            evaluator_id="ev",
            positive_anchor_accepts=[True],
            negative_anchor_rejects=[True],
            adversarial_pool_rejects=[True],
            incumbent_q_p_score=bad,
        )

    # Type-level guard sanity: boolean passed where float expected is rejected too.
    bad_bool: Any = True
    with pytest.raises(ValueError):
        scalar_gm_boundary(bad_bool, 1.0, 0.05)
