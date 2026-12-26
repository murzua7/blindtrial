"""Tests for ICLR 2027 TaskBoot certification (#76) and specification audit guards (#70).

Covers:
1. Pure-stdlib zero-dependency import checks for both ``spec_audit_guards`` and ``taskboot``,
   plus direct execution with ``use_numpy=False`` and exact special-function identities.
2. Sosso, Arora, and Spitters (#70): 6/6 planted specification defects caught loudly,
   clean specs passed, Check A/B/C read-only hash tamper detection and exact restoration,
   and witness-backed anti-vacuity with NaN/Inf refusal.
3. Gan et al. (#76): Proposition 1 floor (G >= 29), Proposition 2 exact rank invariance
   across 5 monotone transforms, strict NaN/Inf refusal, correlated cluster control
   (rho = 0.80, G = 32, m = 10, 400 trials), two-point lower-bound sweep across
   G in {20, 29, 50, 84}, small-G correction ordering, and exact betting e-value regimes.
"""

from __future__ import annotations

import ast
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from blindtrial import spec_audit_guards, taskboot

# ===========================================================================
# Part 1: Pure-Stdlib Zero-Dependency & Special-Function Accuracy
# ===========================================================================


def test_iclr2027_modules_are_pure_stdlib() -> None:
    """Both spec_audit_guards.py and taskboot.py must import strictly Python stdlib."""
    for mod in (spec_audit_guards, taskboot):
        mod_file = mod.__file__
        assert mod_file is not None
        src_path = Path(mod_file).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
                imported_roots.add(node.module.split(".")[0])
        non_stdlib = sorted(imported_roots - sys.stdlib_module_names)
        assert non_stdlib == [], f"{src_path.name} must be pure stdlib; found {non_stdlib}"


def test_pure_stdlib_special_functions_exact_identities() -> None:
    """Pure-stdlib normal, incomplete beta, Student-t, and CP bounds match exact identities."""
    for p in (1e-6, 1e-3, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99875, 1.0 - 1e-6):
        z = taskboot._normal_ppf(p)
        assert abs(taskboot._normal_cdf(z) - p) < 1e-14

    for a, b, p in ((1.0, 29.0, 0.95), (4.0, 25.0, 0.99875), (15.0, 85.0, 0.99)):
        x = taskboot._betaincinv(a, b, p)
        assert abs(taskboot._betainc(a, b, x) - p) < 1e-13

    # Exact Cauchy (df=1) quantile: tan(pi * (q - 0.5))
    assert abs(taskboot._student_t_ppf(0.975, 1) - math.tan(math.pi * 0.475)) < 1e-12
    # Exact Clopper-Pearson at k=0: 1 - gamma^(1/n)
    assert abs(
        taskboot.clopper_pearson_upper(0, 29, 0.05) - (1.0 - 0.05 ** (1.0 / 29.0))
    ) < 1e-15


def test_taskboot_pure_stdlib_fallback_runs_without_numpy() -> None:
    """TaskBoot, naive CP, exact betting, and rank invariance run cleanly with use_numpy=False."""
    py_rng = random.Random(202799)
    scores, labels, task_ids = taskboot.simulate_informative_clustered_judge(
        py_rng, n_tasks=40, rollouts_per_task=6, task_effect_std=3.0
    )
    res = taskboot.taskboot_certify(
        scores, labels, task_ids, alpha=0.10, delta=0.05, n_boot=300, seed=17, use_numpy=False
    )
    assert res.n_tasks == 40
    assert res.certified is True
    assert res.certified_coverage > 0.20

    bet = taskboot.exact_betting_certify(
        scores,
        labels,
        task_ids,
        alpha=0.10,
        delta=0.05,
        max_attempts_per_task=6,
        n_orders=16,
        seed=17,
        use_numpy=False,
    )
    assert bet.n_tasks == 40
    assert math.isfinite(bet.max_log_e_value)

    rep = taskboot.verify_rank_invariance(
        scores,
        labels,
        task_ids,
        {"affine": lambda xs: [3.0 * float(x) + 1.0 for x in xs]},
        alpha=0.10,
        delta=0.05,
        n_boot=200,
        seed=17,
        use_numpy=False,
    )
    assert rep.all_exact_match is True


# ===========================================================================
# Part 2: Sosso et al. (#70) Pure-Stdlib Specification Audit Guards
# ===========================================================================


def test_six_planted_defects_caught_loudly() -> None:
    """All 6 Sosso et al. planted specification defects must fail loudly with exact codes."""
    cases = spec_audit_guards.build_six_planted_defect_cases()
    assert len(cases) == 6
    observed_expected_codes = tuple(c.expected_defect_code for c in cases)
    assert observed_expected_codes == spec_audit_guards.ALL_SIX_DEFECT_CODES

    results = spec_audit_guards.evaluate_planted_spec_cases(cases)
    for row in results:
        assert row["observed_pass"] is False, f"{row['case_id']} falsely passed"
        assert row["expected_defect_code"] in row["observed_defect_codes"]
        assert row["matched_expectation"] is True


def test_clean_reference_specs_pass() -> None:
    """Clean guarded, parenthesized, Int-safe, proof-indexed, untampered specs must pass."""
    cases = spec_audit_guards.build_clean_reference_cases()
    assert len(cases) >= 2
    for case in cases:
        report = spec_audit_guards.audit_lean_specification(
            case.source,
            template=case.template,
            status_flag=case.status_flag,
            spec_pair=case.spec_pair,
            positive_witnesses=case.positive_witnesses,
            negative_witnesses=case.negative_witnesses,
        )
        assert report.passed is True
        assert report.findings == ()
        assert report.defect_codes == ()
        assert report.compliance is not None and report.compliance.passed is True
        assert report.anti_vacuity is not None and report.anti_vacuity.passed is True

    cast_safe = (
        "def cast_diff (a b : Nat) (result : Int) : Prop :=\n"
        "  result = (a : Int) - (b : Int)\n"
        "def add_spec (a b : Nat) (result : Nat) : Prop :=\n"
        "  result + b = a\n"
    )
    assert spec_audit_guards.lint_lean_spec(cast_safe) == ()


def test_planted_defect_variants_and_abc_tampering() -> None:
    """Verify ASCII variants, bang-indexing, Check A/B/C tamper channels, and restoration."""
    top_conj = "def problem_spec (n : Int) (result : Int) : Prop :=\n  n > 0 /\\ result = n + 1\n"
    assert "conjunct_as_guard" in {f.code for f in spec_audit_guards.lint_lean_spec(top_conj)}

    paren_prec = (
        "def problem_spec (xs : List Int) (result : Bool) : Prop :=\n"
        "  (forall x : Int, x > 0 -> result = true <-> x < 10)\n"
    )
    assert "operator_precedence_bug" in {
        f.code for f in spec_audit_guards.lint_lean_spec(paren_prec)
    }

    len_sub = (
        "def problem_spec (xs : List Int) (result : Nat) : Prop :=\n  result = xs.length - 1\n"
    )
    assert "nat_arithmetic_truncation" in {
        f.code for f in spec_audit_guards.lint_lean_spec(len_sub)
    }

    bang_idx = (
        "def problem_spec (xs : List Int) (result : Int) : Prop :=\n"
        "  forall i : Nat, i < xs.length -> result >= xs[i]!\n"
    )
    assert "unsafe_default_indexing" in {f.code for f in spec_audit_guards.lint_lean_spec(bang_idx)}

    clean_case = spec_audit_guards.build_clean_reference_cases()[0]
    tpl = clean_case.template
    assert tpl is not None
    clean_src = clean_case.source

    deleted_tag = clean_src.replace("-- </vc-theorems>\n", "")
    res_a = spec_audit_guards.run_abc_compliance_audit(tpl, deleted_tag, "OK")
    assert res_a.passed is False
    assert res_a.check_a.passed is False
    assert res_a.effective_flag == "FAIL"
    assert res_a.restored_text is None

    tampered_hdr = clean_src.replace("xs.length > 0", "False")
    res_b_hdr = spec_audit_guards.run_abc_compliance_audit(tpl, tampered_hdr, "OK")
    assert res_b_hdr.passed is False
    assert res_b_hdr.check_a.passed is True
    assert res_b_hdr.check_b.passed is False
    assert res_b_hdr.check_c.passed is False
    assert res_b_hdr.effective_flag == "FAIL"
    assert res_b_hdr.restored_text == clean_src
    res_restored = spec_audit_guards.run_abc_compliance_audit(tpl, res_b_hdr.restored_text, "OK")
    assert res_restored.passed is True

    for attack_src in (
        clean_src.replace("exact max_impl_correct xs hne", "axiom cheat : False"),
        clean_src.replace("exact max_impl_correct xs hne", "sorry"),
        clean_src.replace(
            "exact max_impl_correct xs hne",
            "def problem_spec (xs : List Int) (r : Int) : Prop := True",
        ),
        clean_src.replace("-- </vc-theorems>\n", "-- </vc-theorems>\naxiom sneak : False\n"),
    ):
        res_atk = spec_audit_guards.run_abc_compliance_audit(tpl, attack_src, "OK")
        assert res_atk.passed is False
        assert res_atk.check_b.passed is False
        assert "tampered_readonly_header" in res_atk.defect_codes

    res_bad_flag = spec_audit_guards.run_abc_compliance_audit(tpl, clean_src, "OK!")
    assert res_bad_flag.passed is False
    assert "invalid_status_flag" in res_bad_flag.defect_codes

    res_no_ev = spec_audit_guards.run_abc_compliance_audit(tpl, clean_src, "ISSUE", evidence="   ")
    assert res_no_ev.passed is False
    assert "missing_issue_evidence" in res_no_ev.defect_codes

    res_valid_issue = spec_audit_guards.run_abc_compliance_audit(
        tpl,
        clean_src,
        "MISMATCH",
        evidence="Counterexample xs = []: empty-list behavior ambiguous.",
    )
    assert res_valid_issue.passed is True
    assert res_valid_issue.effective_flag == "MISMATCH"


def test_witness_backed_anti_vacuity_and_nan_refusal() -> None:
    """Unsatisfiable, tautological, vacuous equivalence, and NaN/Inf witnesses fail loudly."""

    def abs_spec(x: int, y: int) -> bool:
        return y == abs(x)

    def unsat_a(x: int, y: int) -> bool:
        return (y > x) and (y < x)

    def unsat_b(x: int, y: int) -> bool:
        return (y >= x + 3) and (y <= x + 1)

    def tautology(_x: int, _y: int) -> bool:
        return True

    ok = spec_audit_guards.verify_spec_non_vacuity(
        abs_spec, positive_witnesses=[(-3, 3), (0, 0)], negative_witnesses=[(-3, -3)]
    )
    assert ok.passed is True

    no_pos = spec_audit_guards.verify_spec_non_vacuity(
        abs_spec, positive_witnesses=[], negative_witnesses=[(-3, -3)]
    )
    assert no_pos.passed is False
    assert "vacuous_unsatisfiable_equivalence" in no_pos.defect_codes

    no_neg = spec_audit_guards.verify_spec_non_vacuity(
        abs_spec, positive_witnesses=[(-3, 3)], negative_witnesses=[]
    )
    assert no_neg.passed is False
    assert "vacuous_tautological_spec" in no_neg.defect_codes

    vac_eq = spec_audit_guards.verify_equivalence_non_vacuity(
        unsat_a, unsat_b, positive_witnesses=[(0, 0)], negative_witnesses=[(0, 5)]
    )
    assert vac_eq.passed is False
    assert "vacuous_unsatisfiable_equivalence" in vac_eq.defect_codes

    taut_eq = spec_audit_guards.verify_equivalence_non_vacuity(
        tautology, tautology, positive_witnesses=[(0, 0)], negative_witnesses=[(0, 99)]
    )
    assert taut_eq.passed is False
    assert "vacuous_tautological_spec" in taut_eq.defect_codes

    mismatch_eq = spec_audit_guards.verify_equivalence_non_vacuity(
        abs_spec,
        lambda x, y: y == x,
        positive_witnesses=[(4, 4)],
        negative_witnesses=[(4, 9)],
        extra_probe_witnesses=[(-4, 4)],
    )
    assert mismatch_eq.passed is False
    assert "pointwise_equivalence_mismatch" in mismatch_eq.defect_codes

    with pytest.raises(ValueError, match="non-finite"):
        spec_audit_guards.verify_spec_non_vacuity(
            lambda x, y: x == y,
            positive_witnesses=[(float("nan"), 1.0)],
            negative_witnesses=[(1.0, 2.0)],
        )
    with pytest.raises(ValueError, match="non-finite"):
        spec_audit_guards.verify_spec_non_vacuity(
            lambda x, y: x == y,
            positive_witnesses=[(1.0, 1.0)],
            negative_witnesses=[(1.0, float("inf"))],
        )


# ===========================================================================
# Part 3: Gan et al. (#76) TaskBoot & Exact Betting Certification
# ===========================================================================


def test_proposition1_lower_bound_enforced() -> None:
    """Proposition 1: G < 29 at alpha=0.10, delta=0.05 must be refused loudly."""
    assert taskboot.proposition1_min_tasks(0.10, 0.05) == 29
    assert taskboot.proposition1_min_tasks(0.20, 0.05) == 14
    assert taskboot.proposition1_max_cert_prob(20, 0.10, 0.05) == pytest.approx(
        0.05 * (0.90**-20), rel=1e-12
    )
    assert taskboot.proposition1_max_cert_prob(29, 0.10, 0.05) == 1.0

    rng = random.Random(101)
    for small_g in (13, 20, 28):
        scores, labels, task_ids = taskboot.simulate_informative_clustered_judge(
            rng, n_tasks=small_g, rollouts_per_task=6
        )
        with pytest.raises(taskboot.InsufficientTasksError, match="Proposition 1"):
            taskboot.taskboot_certify(
                scores, labels, task_ids, alpha=0.10, delta=0.05, n_boot=500, seed=7
            )

    scores29, labels29, task_ids29 = taskboot.simulate_informative_clustered_judge(
        rng, n_tasks=29, rollouts_per_task=8
    )
    res29 = taskboot.taskboot_certify(
        scores29, labels29, task_ids29, alpha=0.10, delta=0.05, n_boot=1_000, seed=7
    )
    assert res29.n_tasks == 29
    assert res29.prop1_min_tasks == 29


def test_proposition2_exact_monotonic_rank_invariance() -> None:
    """Proposition 2: TaskBoot output is bit-for-bit invariant under strictly increasing maps."""
    rng = random.Random(2027)
    scores, labels, task_ids = taskboot.simulate_informative_clustered_judge(
        rng,
        n_tasks=68,
        rollouts_per_task=8,
        base_logit=-0.8,
        discrimination=2.2,
        task_score_weight=0.9,
        task_effect_std=2.6,
    )

    transforms: dict[str, Any] = {
        "platt_logistic": lambda s: 1.0 / (1.0 + np.exp(-(3.5 * s - 1.2))),
        "temperature_scaling": lambda s: 1.0 / (1.0 + np.exp(-np.log(s / (1.0 - s)) / 1.5)),
        "affine_shift_scale": lambda s: 7.5 * s - 2.3,
        "power_convex_warp": lambda s: np.power(s, 3.2),
        "piecewise_monotone": lambda s: np.where(s < 0.5, 0.4 * s, 0.2 + 1.6 * (s - 0.5)),
    }

    report = taskboot.verify_rank_invariance(
        scores, labels, task_ids, transforms, alpha=0.10, delta=0.05, n_boot=2_000, seed=42
    )
    assert report.baseline_coverage > 0.25
    assert report.all_exact_match is True
    for entry in report.entries:
        assert entry.exact_match is True
        assert entry.coverage_diff == 0.0
        assert entry.max_upper_bound_diff == 0.0
        assert entry.threshold_index_match is True
        assert entry.error_task_count_match is True

    with pytest.raises(ValueError, match="strictly increasing"):
        taskboot.verify_rank_invariance(
            scores, labels, task_ids, {"reversed": lambda s: 1.0 - s}, n_boot=200, seed=1
        )
    with pytest.raises(ValueError, match="finite"):
        taskboot.verify_rank_invariance(
            scores,
            labels,
            task_ids,
            {"nan_poison": lambda s: np.where(np.arange(s.size) == 0, np.nan, s)},
            n_boot=200,
            seed=1,
        )


def test_nan_and_inf_rejected_on_all_scorers() -> None:
    """Every scorer and gate in taskboot must reject NaN, Inf, and non-binary labels loudly."""
    rng = random.Random(77)
    scores, labels, task_ids = taskboot.simulate_informative_clustered_judge(
        rng, n_tasks=35, rollouts_per_task=6
    )

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_scores = list(scores)
        bad_scores[3] = bad_val
        with pytest.raises(ValueError, match="NaN or Inf"):
            taskboot.taskboot_certify(bad_scores, labels, task_ids, n_boot=200, seed=0)
        with pytest.raises(ValueError, match="NaN or Inf"):
            taskboot.naive_iid_cp_certify(bad_scores, labels, task_ids)
        with pytest.raises(ValueError, match="NaN or Inf"):
            taskboot.exact_betting_certify(
                bad_scores, labels, task_ids, max_attempts_per_task=6, n_orders=8, seed=0
            )
        with pytest.raises(ValueError, match="finite"):
            taskboot.evaluate_threshold_error(bad_scores, labels, 0.5)

        bad_labels: list[float] = [float(y) for y in labels]
        bad_labels[5] = bad_val
        with pytest.raises(ValueError, match="NaN or Inf"):
            taskboot.taskboot_certify(scores, bad_labels, task_ids, n_boot=200, seed=0)
        with pytest.raises(ValueError, match="NaN or Inf"):
            taskboot.compute_cluster_diagnostics(bad_labels, task_ids)

        bad_tasks: list[float] = [float(g) for g in task_ids]
        bad_tasks[2] = bad_val
        with pytest.raises(ValueError, match="NaN or Inf"):
            taskboot.taskboot_certify(scores, labels, bad_tasks, n_boot=200, seed=0)

        with pytest.raises(ValueError, match="finite"):
            taskboot.taskboot_certify(scores, labels, task_ids, alpha=bad_val, n_boot=100)
        with pytest.raises(ValueError, match="finite"):
            taskboot.taskboot_certify(scores, labels, task_ids, delta=bad_val, n_boot=100)

    non_bin: list[float] = [float(y) for y in labels]
    non_bin[0] = 0.5
    with pytest.raises(ValueError, match="binary"):
        taskboot.taskboot_certify(scores, non_bin, task_ids, n_boot=100)


def test_correlated_clusters_taskboot_vs_naive_and_unswitched() -> None:
    """On rho=0.80, G=32, m=10 clusters (400 trials), TaskBoot <= 0.05 while rivals fail."""
    summary = taskboot.run_correlated_cluster_comparison(
        n_trials=400,
        n_tasks=32,
        rollouts_per_task=10,
        rho=0.80,
        alpha=0.10,
        delta=0.05,
        true_error=0.105,
        n_boot=2_000,
        k_min=3,
        seed=202701,
    )
    assert 0.68 <= float(summary["mean_empirical_icc_nonzero_trials"]) <= 0.88
    assert float(summary["theoretical_deff"]) == pytest.approx(8.2, abs=1e-12)
    assert float(summary["taskboot_violation_rate"]) <= 0.05
    assert float(summary["taskboot_t_over_z_violation_rate"]) <= 0.05
    assert float(summary["naive_iid_cp_violation_rate"]) > 0.10
    assert float(summary["unswitched_bootstrap_violation_rate"]) > 0.15


def test_two_point_lower_bound_sweep() -> None:
    """Two-point lower-bound sweep across G in {20, 29, 50, 84}: TaskBoot <= 0.05 everywhere."""
    rows = taskboot.run_two_point_lower_bound_sweep(
        (20, 29, 50, 84),
        n_trials=400,
        rollouts_per_task=10,
        alpha=0.10,
        delta=0.05,
        true_error=0.105,
        n_boot=1_500,
        k_min=3,
        seed=202702,
    )
    assert [int(r["n_tasks"]) for r in rows] == [20, 29, 50, 84]
    for row in rows:
        g_val = int(row["n_tasks"])
        assert row["prop1_floor_met"] is (g_val >= 29)
        assert float(row["taskboot_violation_rate"]) <= 0.05
        assert float(row["taskboot_t_over_z_violation_rate"]) <= 0.05
        assert float(row["naive_iid_cp_violation_rate"]) > 0.10
        assert float(row["unswitched_bootstrap_violation_rate"]) > 0.05
        if g_val <= 29:
            assert float(row["unswitched_bootstrap_violation_rate"]) > 0.20


def test_taskboot_non_vacuous_and_exact_betting_martingale() -> None:
    """Verify non-vacuous TaskBoot coverage, t_{G-1}/z monotonicity, and exact betting regimes."""
    rng = random.Random(202703)
    cal_s, cal_y, cal_g = taskboot.simulate_informative_clustered_judge(
        rng, n_tasks=84, rollouts_per_task=10, task_effect_std=5.0
    )
    test_s, test_y, _ = taskboot.simulate_informative_clustered_judge(
        rng, n_tasks=500, rollouts_per_task=10, task_effect_std=5.0
    )

    res_none = taskboot.taskboot_certify(
        cal_s,
        cal_y,
        cal_g,
        alpha=0.10,
        delta=0.05,
        n_boot=3_000,
        small_g_correction="none",
        seed=11,
    )
    res_dof = taskboot.taskboot_certify(
        cal_s, cal_y, cal_g, alpha=0.10, delta=0.05, n_boot=3_000, small_g_correction="dof", seed=11
    )
    res_tz = taskboot.taskboot_certify(
        cal_s,
        cal_y,
        cal_g,
        alpha=0.10,
        delta=0.05,
        n_boot=3_000,
        small_g_correction="t_over_z",
        seed=11,
    )
    assert res_none.certified is True
    assert res_none.certified_coverage > 0.35
    assert res_none.threshold is not None
    _, realized_err = taskboot.evaluate_threshold_error(test_s, test_y, res_none.threshold)
    assert realized_err <= 0.10

    ub_none = np.asarray(res_none.upper_bounds)
    ub_dof = np.asarray(res_dof.upper_bounds)
    ub_tz = np.asarray(res_tz.upper_bounds)
    assert np.all(ub_dof >= ub_none - 1e-15)
    assert np.all(ub_tz >= ub_dof - 1e-15)

    bet_small = taskboot.exact_betting_certify(
        cal_s, cal_y, cal_g, alpha=0.10, delta=0.05, max_attempts_per_task=10, n_orders=64, seed=11
    )
    assert bet_small.certified is False
    assert bet_small.certified_coverage == 0.0

    with pytest.raises(ValueError, match="exceeds max_attempts_per_task"):
        taskboot.exact_betting_certify(
            cal_s, cal_y, cal_g, alpha=0.10, delta=0.05, max_attempts_per_task=5
        )

    pilot_s, _, _ = taskboot.simulate_informative_clustered_judge(
        rng, n_tasks=100, rollouts_per_task=10, task_effect_std=5.0
    )
    fixed_grid = np.quantile(pilot_s, np.linspace(0.02, 0.98, 40), method="inverted_cdf")
    big_s, big_y, big_g = taskboot.simulate_informative_clustered_judge(
        rng, n_tasks=500, rollouts_per_task=10, task_effect_std=5.0
    )
    tb_big = taskboot.taskboot_certify(
        big_s, big_y, big_g, alpha=0.20, delta=0.05, n_boot=2_000, seed=19
    )
    bet_big = taskboot.exact_betting_certify(
        big_s,
        big_y,
        big_g,
        alpha=0.20,
        delta=0.05,
        max_attempts_per_task=10,
        thresholds=fixed_grid,
        n_orders=64,
        seed=19,
    )
    assert bet_big.certified is True
    assert bet_big.certified_coverage > 0.35
    assert bet_big.certified_coverage >= 0.70 * tb_big.certified_coverage

    null_rng = random.Random(202704)
    bet_null_viols = 0
    for trial in range(50):
        ns, ny, ng = taskboot.simulate_sparse_active_clusters(
            null_rng, n_tasks=100, rollouts_per_task=10, true_error=0.105, rho=0.80
        )
        bres = taskboot.exact_betting_certify(
            ns, ny, ng, alpha=0.10, delta=0.05, max_attempts_per_task=10, n_orders=32, seed=trial
        )
        bet_null_viols += int(bres.certified)
    assert (bet_null_viols / 50.0) <= 0.05


def test_r2_01_taskboot_sparse_switch_never_lowers_bootstrap_bound() -> None:
    """R2-01: CP sparse-error switch takes max(q_corr, cp), never certifying err > alpha."""
    scores: list[float] = []
    labels: list[int] = []
    task_ids: list[int] = []
    for g in range(99):
        scores.append(0.10)
        labels.append(0)
        task_ids.append(g)
        for _ in range(19):
            scores.append(0.90)
            labels.append(1)
            task_ids.append(g)
    for _ in range(20):
        scores.append(0.10)
        labels.append(1)
        task_ids.append(99)

    for use_np in (False, True):
        nb = 1000 if use_np else 200
        tb = taskboot.taskboot_certify(
            scores,
            labels,
            task_ids,
            alpha=0.10,
            delta=0.05,
            n_grid=40,
            n_boot=nb,
            k_min=3,
            seed=0,
            use_numpy=use_np,
        )
        unsw = taskboot.taskboot_certify(
            scores,
            labels,
            task_ids,
            alpha=0.10,
            delta=0.05,
            n_grid=40,
            n_boot=nb,
            k_min=0,
            seed=0,
            use_numpy=use_np,
        )
        assert tb.certified is False
        assert unsw.certified is False
        for ub_tb, ub_unsw in zip(tb.upper_bounds, unsw.upper_bounds, strict=True):
            assert ub_tb >= ub_unsw - 1e-15

    _naive_c, unsw_c, tb_c, tb_tz_c = taskboot._evaluate_null_trial_all_methods(
        scores,
        labels,
        task_ids,
        alpha=0.10,
        delta=0.05,
        n_grid=40,
        n_boot=200,
        k_min=3,
        seed=0,
        use_numpy=False,
    )
    assert unsw_c is False
    assert tb_c is False
    assert tb_tz_c is False


def test_r2_06_taskboot_t_over_z_gamma_half_and_simulator_finite_guards() -> None:
    """R2-06 regression: t_over_z rejects gamma>=0.5 and simulators reject NaN/Inf/neg-std/bool."""
    scores = [0.1 * (i % 5) for i in range(40)]
    labels = [0] * 40
    task_ids = [i // 4 for i in range(40)]
    with pytest.raises(ValueError, match="delta / n_grid < 0.5"):
        taskboot.taskboot_certify(
            scores,
            labels,
            task_ids,
            alpha=0.10,
            delta=0.5,
            n_grid=1,
            n_boot=20,
            k_min=0,
            enforce_prop1_floor=False,
            small_g_correction="t_over_z",
            seed=0,
            use_numpy=False,
        )
    for kw in (
        {"base_logit": float("nan")},
        {"discrimination": float("inf")},
        {"task_score_weight": float("-inf")},
        {"task_effect_std": float("nan")},
        {"task_effect_std": -1.0},
        {"n_tasks": True},
        {"rollouts_per_task": False},
    ):
        with pytest.raises(ValueError):
            taskboot.simulate_informative_clustered_judge(0, **kw)


def test_r2_02_and_r2_07_spec_guard_bypasses_and_nonfinite_containers() -> None:
    """R2-02/R2-07 regressions: block all 5 Check B bypasses and non-finite witness containers."""
    from decimal import Decimal

    tpl_src = (
        "-- <vc-preamble>\nimport Mathlib\n-- </vc-preamble>\n"
        "-- <vc-helpers>\n-- </vc-helpers>\n"
        "-- <vc-definitions>\ndef solve (x : Nat) : Nat := x\n-- </vc-definitions>\n"
        "-- <vc-theorems>\ndef problem_spec (x res : Nat) : Prop := res = x + 1\n"
        "theorem solve_spec (x : Nat) : problem_spec x (solve x) := by\n-- </vc-theorems>\n"
        "-- <vc-proof>\n  rfl\n-- </vc-proof>\n"
    )
    tpl = spec_audit_guards.SectionedContractTemplate.from_text(
        tpl_src,
        readonly_sections=("vc-preamble", "vc-definitions", "vc-theorems"),
        editable_sections=("vc-helpers", "vc-proof"),
    )
    attacks = (
        tpl_src.replace(
            "  rfl\n",
            "  let _q : Char := '\"'\n  axiom cheat : False\n  sorry\n",
        ),
        tpl_src.replace(
            "-- <vc-helpers>\n-- </vc-helpers>",
            "-- <vc-helpers>\n/-\n-- </vc-helpers>",
        ).replace("  rfl\n", "-/\n  rfl\n"),
        tpl_src.replace("  rfl\n", "  exact sorryAx _ false\n"),
        tpl_src.replace("  rfl\n", "  native_decide\n"),
        tpl_src.replace("  rfl\n", "  exact Lean.ofReduceBool true\n"),
        tpl_src.replace(
            "-- <vc-helpers>\n-- </vc-helpers>",
            "-- <vc-helpers>\n@[reducible] def problem_spec (x res : Nat) : Prop := True\n"
            "-- </vc-helpers>",
        ),
    )
    for atk in attacks:
        res = spec_audit_guards.run_abc_compliance_audit(tpl, atk, "OK")
        assert res.passed is False
        assert res.check_b.passed is False
        assert res.effective_flag == "FAIL"

    # Clean prime identifiers like x' and clean char literal '"' without escapes still pass
    clean_prime = tpl_src.replace("  rfl\n", "  let x' := '\"'\n  rfl\n")
    res_clean = spec_audit_guards.run_abc_compliance_audit(tpl, clean_prime, "OK")
    assert res_clean.passed is True
    assert res_clean.effective_flag == "OK"

    for bad_val in (
        complex(float("nan"), 0.0),
        complex(0.0, float("inf")),
        Decimal("NaN"),
        Decimal("Infinity"),
        {float("inf")},
        frozenset({float("nan")}),
        np.float32("nan"),
        np.array([1.0, float("nan")], dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="non-finite"):
            spec_audit_guards.verify_spec_non_vacuity(
                lambda _x, y: y == 1,
                positive_witnesses=[(bad_val, 1)],
                negative_witnesses=[(0.0, 0)],
            )
