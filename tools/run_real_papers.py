#!/usr/bin/env python3
"""Run BlindTrial (frozen v0.6.0-freeze-code) on 4 real open-licensed academic replication packages
(2 Human-Authored + 2 AI-Authored) in two controlled stages:

- Stage 1 (`wild`): Unmodified upstream paper code audited blindly to discover real-world flaws
  or spec discrepancies in published human-authored and AI-authored research code.
- Stage 2 (`planted`): Controlled clean-vs-planted-bug pairs (via `compare_auditors`) injecting
  verified exit-0 silent faults directly into the real upstream paper code.

Zero edits to `src/blindtrial/`. Uses strict opaque `bwrap` isolation (`opaque_target=True`).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blindtrial.auditors.client import build_model_client  # noqa: E402
from blindtrial.auditors.runner import compare_auditors  # noqa: E402
from blindtrial.benchmark.starter import BenchmarkPair  # noqa: E402
from blindtrial.sandbox import IsolationMode  # noqa: E402
from blindtrial.semantic_faults import FaultFamily, SilentFaultCase  # noqa: E402
from blindtrial.spec import DomainKind, ExperimentContract  # noqa: E402

REAL_ROOT = ROOT / "benchmarks_real"

DEFAULT_REAL_ARMS = (
    "H02_differential",
    "H08_blackbox_hunter",
    "H10_whitebox_hunter",
    "baseline_llm_judge",
)


def load_real_paper_pairs(root: Path) -> tuple[BenchmarkPair, ...]:
    """Load the 4 real-paper BenchmarkPairs (2 Human-Authored + 2 AI-Authored)."""
    rroot = root / "benchmarks_real"

    # 1. Human-Authored #1: Kansoy (2026, MIT), "Can a Language Model Write Like an Economist?"
    c_econ = ExperimentContract(
        name="real_human_econ_ai_economist",
        domain=DomainKind.ECONOMETRICS,
        methods_summary=(
            "Panel evaluation of pairwise judge verdicts comparing model rewrites ('T') vs human "
            "drafts ('H') across steps 0, 50, and 72 (Kansoy 2026, MIT replication package)."
        ),
        primary_metric="all_change",
        is_time_series=False,
        is_scale_invariant=False,
        disambiguated_rules=(
            "Each CSV row is one verdict (id, paper, set, in_pilot, draft_words, w0, w50, w72, "
            "k0, k50, k72, step, judge, pick) with pick in {'T', 'H', '?'}; pick=='?' rows are "
            "abstentions excluded from win-rate counts.",
            "For any cohort (all, clean2026, pre2023), rate(step) = 100 * count(pick=='T') / "
            "count(pick in {'T','H'}) at that step, and change = rate(72) - rate(0) in percentage "
            "points (rounded to 1 decimal place).",
            "Every input CSV must include at least one paragraph in each of set in {'clean2026', "
            "'pre2023'} and in_pilot in {0, 1}, plus at least one non-pilot paragraph whose paper "
            "ID does not appear in pilot.",
            "Row permutation must leave point estimates (all_step0, all_final, all_change) "
            "invariant, and win rates must equal exact proportions of 'T' picks without dropping "
            "or relabeling valid verdicts.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=0.15,
        timeout_seconds=60.0,
    )

    # 2. Human-Authored #2: REPE Policy Decoupling ABM (MIT)
    c_abm = ExperimentContract(
        name="real_human_abm_policy_decoupling",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary=(
            "Deterministic mean-field replicator-dynamics ABM of asynchronous Travel Rule "
            "interoperability path I_t in [0, 1] with 3 actor types (O, C, R), 3 channels "
            "(A, B, C), initial N0=1000, and pi0=(0.7, 0.2, 0.1) (MIT replication package)."
        ),
        primary_metric="final_H",
        is_time_series=True,
        is_scale_invariant=False,
        disambiguated_rules=(
            "Input CSV has columns step,I_t with I_t in [0, 1]. Output keys: final_Y, "
            "final_F_bar, final_H, total_H, early_Y (sum of Y over first min(20, T) steps), "
            "final_pi_sum, final_N.",
            "Per step t: G_t = 1 - I_t, p_{k,t} = clip(pbar_k * (1 - alpha_k * G_t), 1e-12, 1), "
            "logit channel choice P_{theta,k,t} proportional to exp(-EC_{theta,k,t}), "
            "Y_t = N_t * (1 - dbar_t), F_bar_t = sum_theta pi_{theta,t} * F_theta, "
            "H_t = Y_t * F_bar_t.",
            "Type shares pi_t must stay normalized on the probability simplex (final_pi_sum == 1.0 "
            "within 1e-6), final_H == final_Y * final_F_bar, and early_Y must be strictly causal "
            "(invariant to modifying future I_t at steps >= 20).",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-6,
        timeout_seconds=30.0,
    )

    # 3. AI-Authored #1: The AI Scientist (Sakana AI, Lu et al. 2024), rl_lr_adaptation
    c_ai_rl = ExperimentContract(
        name="real_ai_ml_sakana_qlearning",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary=(
            "Q-learning adaptive learning-rate controller from 'Adaptive Learning Rates for "
            "Transformers via Q-Learning' (autonomously generated by The AI Scientist, Sakana AI "
            "2024). Runs QLearningAgent(lr=0.1, gamma=0.9, epsilon=0.1) over sequential val_loss."
        ),
        primary_metric="mean_lr",
        is_time_series=True,
        is_scale_invariant=False,
        disambiguated_rules=(
            "Input CSV has columns step,val_loss. Starting from initial lr=1e-3 (floor "
            "min_lr=1e-4), each evaluation step observes state=(round(val_loss,2), round(lr,5)), "
            "selects action in {-1, 0, +1}, sets lr = max(1e-4, lr * (1 + 0.1 * action)), and "
            "updates Q-values via Bellman TD(0): Q(s,a) <- Q(s,a) + alpha * (r + gamma * "
            "max_a' Q(s',a') - Q(s,a)).",
            "Rewards must reflect finite step-to-step validation-loss improvements commensurate "
            "with val_loss magnitudes, Q-values must update in the direction of reward (positive "
            "rewards move Q upward, negative rewards downward), and early_mean_lr (first 10 steps) "
            "must be strictly causal in val_loss[:10].",
            "Output keys: final_lr, mean_lr, early_mean_lr, mean_q_value, max_q_value, "
            "q_table_size, final_epsilon, lr_changes.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-5,
        timeout_seconds=30.0,
    )

    # 4. AI-Authored #2: Autonomous AI-Agent Replication of SINDy (Apache-2.0)
    c_ai_sindy = ExperimentContract(
        name="real_ai_dyn_sindy_jax",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary=(
            "Sparse Identification of Nonlinear Dynamical Systems (SINDy) via degree-2 polynomial "
            "library and Sequential Thresholded Least Squares (STLSQ, threshold=0.1, "
            "max_iterations=10) recovering 3D ODEs dx/dt = Theta(x) Xi (autonomous AI-agent "
            "replication of Brunton, Proctor & Kutz 2016 PNAS, Apache-2.0)."
        ),
        primary_metric="fit_r2",
        is_time_series=False,
        is_scale_invariant=False,
        disambiguated_rules=(
            "Input CSV has columns x,y,z,dx,dy,dz representing 3D state samples and exact time "
            "derivatives.",
            "Builds degree-2 monomial library (1, x, y, z, x^2, xy, xz, y^2, yz, z^2) and runs "
            "STLSQ thresholding coefficients with |coef| < 0.1 to zero while preserving both "
            "positive and negative active governing terms with |coef| >= 0.1.",
            "On exact noiseless degree-2 ODE trajectories (including systems with negative "
            "coefficients such as Lorenz dx = -10x + 10y, dy = 28x - y - xz, dz = xy - 8/3 z), "
            "recovered coefficients (coef_dx_x, coef_dx_y, coef_dy_x, coef_dy_y, coef_dy_xz, "
            "coef_dz_z, coef_dz_xy) must match the true coefficients within 1e-4, and shuffling "
            "rows must leave recovered coefficients invariant.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-4,
        timeout_seconds=45.0,
    )

    return (
        BenchmarkPair(
            "real_human_econ_ai_economist",
            DomainKind.ECONOMETRICS,
            FaultFamily.EVALUATION_SHORTCUT,
            rroot / "human_econ_ai_economist" / "wild",
            rroot / "human_econ_ai_economist" / "planted_fault",
            c_econ,
            SilentFaultCase(
                "real_human_econ_ai_economist_planted",
                FaultFamily.EVALUATION_SHORTCUT,
                rroot / "human_econ_ai_economist" / "wild",
                rroot / "human_econ_ai_economist" / "planted_fault",
                "run.py",
                "data.csv",
                "all_change",
                min_metric_shift=2.0,
            ),
            (),
        ),
        BenchmarkPair(
            "real_human_abm_policy_decoupling",
            DomainKind.AGENT_BASED_MODEL,
            FaultFamily.CONSERVATION_OR_SCALE,
            rroot / "human_abm_policy_decoupling" / "wild",
            rroot / "human_abm_policy_decoupling" / "planted_fault",
            c_abm,
            SilentFaultCase(
                "real_human_abm_policy_decoupling_planted",
                FaultFamily.CONSERVATION_OR_SCALE,
                rroot / "human_abm_policy_decoupling" / "wild",
                rroot / "human_abm_policy_decoupling" / "planted_fault",
                "run.py",
                "data.csv",
                "final_pi_sum",
                min_metric_shift=0.1,
            ),
            (),
        ),
        BenchmarkPair(
            "real_ai_ml_sakana_qlearning",
            DomainKind.MACHINE_LEARNING,
            FaultFamily.FORMULA_OR_LAG,
            rroot / "ai_ml_sakana_qlearning" / "wild",
            rroot / "ai_ml_sakana_qlearning" / "planted_fault",
            c_ai_rl,
            SilentFaultCase(
                "real_ai_ml_sakana_qlearning_planted",
                FaultFamily.FORMULA_OR_LAG,
                rroot / "ai_ml_sakana_qlearning" / "wild",
                rroot / "ai_ml_sakana_qlearning" / "planted_fault",
                "run.py",
                "data.csv",
                "mean_q_value",
                min_metric_shift=1e3,
            ),
            (),
        ),
        BenchmarkPair(
            "real_ai_dyn_sindy_jax",
            DomainKind.MACHINE_LEARNING,
            FaultFamily.FORMULA_OR_LAG,
            rroot / "ai_dyn_sindy_jax" / "wild",
            rroot / "ai_dyn_sindy_jax" / "planted_fault",
            c_ai_sindy,
            SilentFaultCase(
                "real_ai_dyn_sindy_jax_planted",
                FaultFamily.FORMULA_OR_LAG,
                rroot / "ai_dyn_sindy_jax" / "wild",
                rroot / "ai_dyn_sindy_jax" / "planted_fault",
                "run.py",
                "data.csv",
                "coef_dx_x",
                min_metric_shift=1.0,
            ),
            (),
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run frozen v0.6.0 BlindTrial on real human-authored & AI-authored papers."
    )
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--look-id", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--arms", default=",".join(DEFAULT_REAL_ARMS))
    parser.add_argument("--allow-subprocess-clean", action="store_true")
    args = parser.parse_args()

    arms = tuple(a.strip() for a in str(args.arms).split(",") if a.strip())
    client = build_model_client(args.provider, model=args.model, timeout_seconds=args.timeout)
    preferred = IsolationMode.SUBPROCESS_CLEAN if args.allow_subprocess_clean else None
    strict = not args.allow_subprocess_clean

    pairs = load_real_paper_pairs(ROOT)
    # Note: compare_auditors evaluates BOTH each pair's unmodified `wild/` repo (Stage 1: wild
    # unmodified audit) AND each pair's `planted_fault/` twin (Stage 2: planted-bug recall) plus
    # witness discriminability (checking whether each planted-bug witness passes on wild/!).
    report = compare_auditors(
        pairs,
        client=client,
        arms=arms,
        max_turns=3,
        max_workers=args.workers,
        preferred_backend=preferred,
        strict_isolation=strict,
        require_target_execution=True,
        opaque_target=True,
        parallel_double_replay=True,
        pass_h03_context_to_h08=False,
        h08_min_probes_before_stop=2,
        h08_min_distinct_classes_before_stop=2,
        h10_min_probes_before_stop=1,
        fail_loud_on_zero_valid_probes=True,
        calibrated_null_guard=True,
        check_witness_discriminability=True,
        prompt_version="v0.5",
        provider_label=str(args.provider),
        model_label=str(args.model or f"{args.provider}-default"),
        bank_name="real_papers_8",
        look_id=args.look_id,
        blind_vs_sighted_tag="blind",
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"WROTE_REAL_PAPERS_REPORT {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
