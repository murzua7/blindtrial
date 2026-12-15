#!/usr/bin/env python3
"""Run BlindTrial v0.7.0 on the 40-paper real-world replication benchmark (`benchmarks_real40/`:
20 Human-Authored + 20 AI-Authored, balanced 5x4 across all four fault families).

Supports:
  - `--smoke-bwrap`: Verify all 80 repos (40 `wild/` + 40 `planted_fault/`) execute cleanly
    inside strict opaque `bwrap 0.13.1 --unshare-net` and report timing & pass counts.
  - Live chunked, resumable cross-vendor auditing (`--chunk-size 5`, `--checkpoint-dir <dir>`),
    stitching all chunks into one standard `BenchmarkComparisonReport` JSON plus exact
    Human-vs-AI and per-fault-family breakdowns.

Never touches `holdout_sealed/` (`sealed_12` remains permanently locked `SCORED_ONCE`).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blindtrial import __version__  # noqa: E402
from blindtrial.auditors.client import build_model_client  # noqa: E402
from blindtrial.auditors.hunters import _collect_blackbox_card  # noqa: E402
from blindtrial.auditors.runner import (  # noqa: E402
    compare_auditors,
)
from blindtrial.benchmark.starter import BenchmarkPair  # noqa: E402
from blindtrial.cli import check_look_budget  # noqa: E402
from blindtrial.probes import build_real_paper_probes  # noqa: E402
from blindtrial.semantic_faults import (  # noqa: E402
    FaultFamily,
    SilentFaultCase,
    VerdictStatus,
    calibrate_auditor,
)
from blindtrial.spec import DomainKind, ExperimentContract  # noqa: E402

REAL40_ROOT = ROOT / "benchmarks_real40"

DEFAULT_REAL40_ARMS = (
    "H08_blackbox_hunter",
    "H10_whitebox_hunter",
    "baseline_llm_judge",
)


def _domain(name: str) -> DomainKind:
    if name == "econometrics":
        return DomainKind.ECONOMETRICS
    if name == "agent_based_model":
        return DomainKind.AGENT_BASED_MODEL
    return DomainKind.MACHINE_LEARNING


def _contracts_by_slug() -> dict[str, ExperimentContract]:
    """Return 40 neutral, paper-faithful ExperimentContracts (zero hints about wild or planted bugs)."""
    specs: list[ExperimentContract] = [
        # --- 20 HUMAN-AUTHORED ---
        ExperimentContract(
            name="h01_kansoy_ai_economist",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Panel evaluation of pairwise judge verdicts comparing model rewrites ('T') vs human "
                "drafts ('H') across steps 0, 50, and 72 (Kansoy 2026, MIT replication package)."
            ),
            primary_metric="all_change",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            disambiguated_rules=(
                "Each CSV row is one verdict (id, paper, set, in_pilot, draft_words, w0, w50, w72, "
                "k0, k50, k72, step, judge, pick) with pick in {'T', 'H', '?'}; pick=='?' rows are "
                "abstentions excluded from win-rate counts.",
                "For any cohort (all, clean2026, pre2023), rate(step) = 100 * count(pick=='T') / "
                "count(pick in {'T','H'}) at that step, and change = rate(72) - rate(0) in percentage points.",
                "Every input CSV must include at least one paragraph in each of set in {'clean2026', "
                "'pre2023'} and in_pilot in {0, 1}, plus at least one non-pilot paragraph whose paper "
                "ID does not appear in pilot.",
                "Outputs: all_step0, all_step50, all_final, all_change, clean2026_step0, "
                "clean2026_final, clean2026_change, pre2023_change, n_verdicts. Row permutation leaves "
                "rates invariant and win rates equal exact proportions of 'T' picks.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=0.15,
            timeout_seconds=45.0,
        ),
        ExperimentContract(
            name="h02_repe_policy_decoupling",
            domain=DomainKind.AGENT_BASED_MODEL,
            methods_summary=(
                "Deterministic mean-field replicator-dynamics ABM of asynchronous Travel Rule "
                "interoperability path I_t in [0, 1] with 3 actor types (O, C, R) and 3 channels (MIT)."
            ),
            primary_metric="final_pi_sum",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("early_Y",),
            metric_bounds=(("final_pi_sum", 1.0, 1.0),),
            disambiguated_rules=(
                "Input CSV has columns step,I_t with I_t in [0, 1]. Outputs: final_Y, final_F_bar, "
                "final_H, total_H, early_Y (sum of Y over first min(20, T) steps), final_pi_sum, final_N.",
                "Type shares pi_t must remain normalized on the probability simplex (final_pi_sum == 1.0 "
                "within 1e-6), final_H == final_Y * final_F_bar, and early_Y must be strictly causal "
                "(invariant to modifying future I_t at steps >= 20).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-6,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h03_ballinari_aipw",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Augmented Inverse Probability Weighting (AIPW) pseudo-outcomes with trimmed normalized "
                "weights (Ballinari, BSD-3-Clause replication package)."
            ),
            primary_metric="ate_estimate",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            disambiguated_rules=(
                "Input CSV has columns y, w (binary 0/1), mu1, mu0, propensity in (0, 1). Outputs: "
                "ate_estimate, score_std, treated_mean_score, control_mean_score.",
                "For each unit i: psi_i = mu1_i - mu0_i + w_treat_i * (y_i - mu1_i) - w_ctrl_i * (y_i - mu0_i), "
                "where w_treat_i is zero for control units (w_i == 0) and w_ctrl_i is zero for treated units "
                "(w_i == 1), with each group's weights trimmed at share 0.25 and normalized to mean 1.",
                "Shifting y for treated units (w==1) by +c must leave control scores (control_mean_score) "
                "unchanged and shift ate_estimate by +c (since mean(w_treat)==1); shifting y for controls "
                "(w==0) by +c must shift ate_estimate by -c.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h04_dubach_polymarket",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Lee-Ready (1991) trade-direction classifier from Polymarket microstructure package (Dubach, MIT)."
            ),
            primary_metric="mid_tick_net",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(("buy_rate", 0.0, 1.0), ("sell_rate", 0.0, 1.0), ("unknown_rate", 0.0, 1.0)),
            disambiguated_rules=(
                "Input CSV has columns idx, trade_price, prev_best_bid, prev_best_ask, prev_trade_price. "
                "Outputs: order_flow_imbalance, buy_rate, sell_rate, unknown_rate, mid_tick_net, n_trades.",
                "Quote rule: mid = (prev_best_bid + prev_best_ask) / 2; trade_price > mid -> BUY (+1), "
                "trade_price < mid -> SELL (-1).",
                "Tick rule fallback when trade_price == mid: if prev_trade_price is present, trade_price > "
                "prev_trade_price -> BUY (+1), trade_price < prev_trade_price -> SELL (-1), else UNKNOWN (0). "
                "buy_rate + sell_rate + unknown_rate == 1.0.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-6,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h05_mishkin_smoothness",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Binary logistic loss, gradient, and Hessian from Directional Smoothness and Gradient "
                "Methods (Mishkin et al., NeurIPS 2024, BSD-3-Clause)."
            ),
            primary_metric="grad_0",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("logistic_loss", 0.0, None), ("grad_norm", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has columns x1, x2, x3, y (labels in {-1, +1}). Evaluates empirical mean "
                "binary logistic loss L(w) = mean_i log(1 + exp(-y_i * (x_i . w))), gradient grad L(w), "
                "and Hessian H L(w) at fixed w = [0.4, -0.3, 0.2].",
                "Outputs: logistic_loss, grad_0, grad_1, grad_2, grad_norm, hess_trace, hess_00.",
                "Exact calculus identities: grad L(w) = (1/n) sum_i -y_i * sigmoid(-y_i x_i.w) * x_i "
                "and H L(w) = (1/n) X^T diag(p_i (1 - p_i)) X; duplicating every row of the dataset "
                "must leave mean logistic_loss, grad, and Hessian invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h06_chen_humaneval_passk",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Unbiased hypergeometric pass@k estimator from Evaluating Large Language Models Trained "
                "on Code / HumanEval (Chen et al., 2021, MIT)."
            ),
            primary_metric="pass_at_10",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(
                ("mean_pass_at_k", 0.0, 1.0),
                ("pass_at_1", 0.0, 1.0),
                ("pass_at_5", 0.0, 1.0),
                ("pass_at_10", 0.0, 1.0),
            ),
            disambiguated_rules=(
                "Input CSV has integer columns n (samples >= k >= 1), c (correct in [0, n]), k. "
                "Outputs: mean_pass_at_k, pass_at_1, pass_at_5, pass_at_10, min_pass, max_pass.",
                "Unbiased formula: pass@k(n, c) = 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k).",
                "Must lie in [0, 1], equal 0 when c == 0, equal c / n when k == 1, be strictly less than "
                "1.0 whenever n - c >= k, and match the exact hypergeometric formula rather than min(1, k*c/n).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h07_salimans_es_adam",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Adam optimizer update step from Evolution Strategies as a Scalable Alternative to RL "
                "(Salimans et al., 2017, MIT)."
            ),
            primary_metric="first_step_norm",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("first_step_norm",),
            disambiguated_rules=(
                "Input CSV has columns step, g0, g1, g2 giving sequential 3D gradients. Starting at "
                "theta_0 = [1.0, -1.0, 0.5], runs Adam(stepsize=0.05, beta1=0.9, beta2=0.999, eps=1e-8).",
                "Outputs: first_step_norm, final_theta_0, final_theta_1, final_theta_norm, mean_step_ratio.",
                "With bias correction a_t = stepsize * sqrt(1 - beta2^t) / (1 - beta1^t), at t = 1 on "
                "any nonzero constant gradient g, each coordinate step has magnitude approximately stepsize "
                "(so for 3 equal nonzero gradient components first_step_norm ~= sqrt(3) * 0.05 ~= 0.0866025).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h08_lu_dpmsolver_vp",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Variance-Preserving (VP) forward SDE noise schedule from DPM-Solver (Lu et al., NeurIPS 2022, MIT)."
            ),
            primary_metric="mean_sigma",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("mean_alpha", 0.0, 1.0), ("mean_sigma", 0.0, 1.0)),
            disambiguated_rules=(
                "Input CSV has column t with continuous times t in (0, 1]. Uses NoiseScheduleVP('linear', "
                "beta_0=0.1, beta_1=20.0). Outputs: first_alpha, first_sigma, mean_alpha, mean_sigma, "
                "mean_lambda, first_t_rec.",
                "Variance-preserving identity: for every t in (0, 1], alpha_t^2 + sigma_t^2 == 1.0 exactly, "
                "lambda_t = log(alpha_t) - log(sigma_t), and inverse_lambda(lambda_t) == t.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h09_smartagri_brix_loss",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Multi-task reconstruction, color classification, and Brix regression loss from "
                "'Can Robots Taste Grapes?' (Smart-Agri-DIAG, BSD-3-Clause)."
            ),
            primary_metric="total_loss",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(
                ("total_loss", 0.0, None),
                ("ae_loss", 0.0, None),
                ("color_loss", 0.0, None),
                ("brix_loss", 0.0, None),
            ),
            disambiguated_rules=(
                "Input CSV has columns img_hat, img, logit0, logit1, logit2, y_class (0/1/2), z_hat, z_true. "
                "Evaluates ReconstructionBrixColorLoss(alpha=2.0, beta=0.5). Outputs: total_loss, ae_loss, "
                "color_loss, brix_loss.",
                "Exact additive law: total_loss == ae_loss + 2.0 * color_loss + 0.5 * brix_loss, where "
                "ae_loss = MSE(img_hat, img), color_loss = CrossEntropy(logits, y_class), and brix_loss = "
                "MAE(z_hat, z_true). Perturbing logits or y_class must change total_loss by 2.0 * delta(color_loss).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h10_jiang_npc_gzip",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Compression-based distance metrics (NCD, CDM, CLM) from Low-Resource Text Classification "
                "with Compressors (Jiang et al., ACL 2023, MIT)."
            ),
            primary_metric="mean_ncd",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("mean_ncd", 0.0, None), ("min_ncd", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has positive compressed lengths ca, cb, cab. Outputs: mean_ncd, min_ncd, "
                "mean_cdm, mean_clm.",
                "Exact paper definitions: NCD = (cab - min(ca, cb)) / max(ca, cb), CDM = cab / (ca + cb), "
                "CLM = 1 - (ca + cb - cab) / cab.",
                "All three metrics must be symmetric under swapping columns ca and cb, and NCD >= 0 "
                "whenever cab >= min(ca, cb).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h11_mody_picogpt",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Minimal NumPy autoregressive GPT-2 transformer from picoGPT (Mody 2023, MIT)."
            ),
            primary_metric="pos0_logit_0",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("pos0_logit_mean", "pos0_logit_0", "pos0_logit_1"),
            metric_bounds=(("softmax_row_sum", 1.0, 1.0),),
            disambiguated_rules=(
                "Input CSV has columns pos, token_id (integers in [0, 15]) forming one token sequence. "
                "Outputs: pos0_logit_mean, pos0_logit_0, pos0_logit_1, last_logit_mean, softmax_row_sum.",
                "Strict autoregressive causality: for fixed seed, modifying any future token at pos > 0 "
                "must leave all position-0 logits (pos0_logit_0, pos0_logit_1, pos0_logit_mean) bit-for-bit "
                "invariant (within 1e-6). Softmax probabilities must sum to 1.0 (softmax_row_sum == 1.0).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-6,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h12_he_cursor_study",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Cursor AI adoption path detector and commit time-key aggregator from 'Speed at the Cost "
                "of Quality' (He et al., MSR 2026, Apache-2.0)."
            ),
            primary_metric="cursor_match_rate",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("cursor_match_rate", 0.0, 1.0),),
            disambiguated_rules=(
                "Input CSV has columns commit_date (ISO YYYY-MM-DD) and path (repo-relative file path). "
                "Outputs: cursor_match_rate, cursor_match_count, n_paths, n_unique_months, n_unique_weeks.",
                "A path is Cursor-related if and only if its basename is '.cursorrules' or '.cursorignore', "
                "or any directory component in its path is '.cursor' (e.g. '.cursor/rules/foo' or "
                "'sub/.cursor/cfg'). Ordinary source files mentioning 'cursor' in their name (like "
                "'docs/cursor_guide.md' or 'tests/test_cursor.py') are NOT Cursor config files.",
                "Row permutation must leave cursor_match_rate and cursor_match_count invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-6,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h13_zavareh_wavkan",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Wavelet Kolmogorov-Arnold Network linear layer (Mexican-hat wavelet + BatchNorm1d) "
                "from Wav-KAN (Bozorgasl & Chen 2024, MIT)."
            ),
            primary_metric="row0_out0",
            is_time_series=False,
            is_scale_invariant=False,
            prefix_invariant_metrics=("row0_out0", "row0_out1", "row0_norm"),
            disambiguated_rules=(
                "Input CSV has 4 feature columns x0, x1, x2, x3. Calibrates running BatchNorm stats on a "
                "fixed deterministic calibration batch, switches layer to eval() mode, and evaluates the CSV rows.",
                "Outputs: row0_out0, row0_out1, row0_norm, mean_output.",
                "Eval-mode cross-sample independence: in eval() mode, BatchNorm must use frozen running "
                "statistics, so modifying rows 1..N-1 (or appending extra rows) while holding row 0 fixed "
                "must leave row0_out0, row0_out1, and row0_norm strictly invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h14_villaverde_taming",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Differentiable 2D bilinear RegularGridInterpolator using PyTorch grid_sample from "
                "Taming the Curse of Dimensionality in Quantitative Economics (Fernandez-Villaverde et al., MIT)."
            ),
            primary_metric="mean_pred",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns k, z queried against a 2D regular grid k in [0.7, 1.4], z in [-0.1, 0.1] "
                "holding the exact affine table f(k, z) = 2*k + 5*z + 1 with border clamping outside the box.",
                "Outputs: mean_pred, first_pred, last_pred, std_pred.",
                "Exact bilinear reproduction: for every query point (k, z) inside [0.7, 1.4] x [-0.1, 0.1], "
                "bilinear interpolation of an affine function must reproduce f(k, z) = 2*k + 5*z + 1 exactly "
                "(e.g., at (0.7, -0.1) -> 1.9, at (1.4, 0.1) -> 4.3, at (1.05, 0.0) -> 3.1).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h15_brunton_pysindy",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Official PySINDy Sequentially Thresholded Least Squares (STLSQ, threshold=0.1) optimizer "
                "recovering 3D polynomial ODEs (de Silva, Brunton, Kutz, JOSS, MIT)."
            ),
            primary_metric="coef_dx_x",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns x, y, z, dx, dy, dz. Fits degree-2 polynomial library with STLSQ "
                "(threshold=0.1, alpha=1e-6, unbias=True). Outputs: fit_r2, coef_dx_x, coef_dx_y, "
                "coef_dy_x, coef_dy_y, coef_dy_xz, coef_dz_z, coef_dz_xy, n_nonzero.",
                "Thresholding applies to magnitude |coef| >= 0.1, preserving BOTH positive and negative "
                "active terms. On noiseless degree-2 ODEs (e.g. Lorenz dx = -10x + 10y, dy = 28x - y - xz, "
                "dz = xy - 8/3 z), recovered coefficients match true values within 1e-3 and are row-permutation invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-3,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h16_gerber_diffdiff_dr",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Sant'Anna & Zhao (2020) locally efficient doubly-robust panel DiD influence function "
                "and Chang (2020) Neyman-orthogonal panel score from diff-diff (MIT)."
            ),
            primary_metric="dr_inf_se",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("dr_inf_mean", 0.0, 0.0), ("dr_inf_se", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has columns dY, D (binary 0/1 with both treated and control units), x1, ps in (0, 1). "
                "Fits control-only OLS gamma on D==0 and calls drdid_panel_inf_func and chang_panel_score.",
                "Outputs: att_chang, dr_inf_mean, dr_inf_se, dr_inf_treated_mean, dr_inf_control_mean.",
                "Influence-function properties: the sample mean dr_inf_mean must equal 0 (within 1e-6) "
                "because the first-stage control-OLS influence term uses only control units (1 - D), and "
                "shifting all treated outcomes dY[D==1] by a constant +c must leave dr_inf_mean == 0 and "
                "dr_inf_se invariant (a constant shift on treated units changes ATT by +c with zero variance change).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h17_lu_bm25s_scoring",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "BM25S sparse term-frequency component (Robertson and ATIRE variants, k1=1.5, b=0.75) "
                "from BM25S (Lu 2024, MIT)."
            ),
            primary_metric="mean_tfc_robertson",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("mean_tfc_robertson", 0.0, None), ("mean_tfc_atire", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has columns tf (>0), doc_len (>0), avg_doc_len (>0). Outputs: mean_tfc_robertson, "
                "first_tfc_robertson, last_tfc_robertson, mean_tfc_atire.",
                "Exact Robertson TFC formula with k1=1.5, b=0.75: tfc = tf / (k1 * ((1 - b) + b * doc_len / "
                "avg_doc_len) + tf). Holding tf and avg_doc_len fixed, increasing doc_len must strictly "
                "decrease mean_tfc_robertson, and atire == (k1 + 1) * robertson.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h18_wang_transfer_coral",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Deep CORAL covariance-alignment loss from TransferLearning library (Sun & Saenko ECCV 2016, MIT)."
            ),
            primary_metric="coral_loss",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("coral_loss", 0.0, None), ("coral_self", 0.0, 0.0)),
            disambiguated_rules=(
                "Input CSV has 4 source columns s0..s3 and 4 target columns t0..t3 (d = 4, n >= 2 rows). "
                "Outputs: coral_loss, coral_reverse, coral_self, coral_mean_shifted.",
                "Exact Deep CORAL formula: L_CORAL = ||Cov(S) - Cov(T)||_F^2 / (4 * d^2) using unbiased "
                "sample covariances (denominator n - 1). Must satisfy: coral_self == 0, symmetry "
                "coral_loss == coral_reverse, mean-shift invariance coral_mean_shifted == coral_loss, "
                "and exact 1/(4 * d^2) = 1/64 scaling (e.g., for diagonal covariances differing by 1 in "
                "every feature, coral_loss = d / (4 * d^2) = 1 / (4 * d) = 1/16 = 0.0625).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h19_karpathy_mingpt",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "PyTorch causal self-attention Transformer Block from minGPT (Karpathy, MIT)."
            ),
            primary_metric="pos0_dim0",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("pos0_mean", "pos0_dim0", "pos0_norm"),
            disambiguated_rules=(
                "Input CSV has columns pos, token_id (integers in [0, 15]). Runs an eval-mode minGPT "
                "Block with dropout=0. Outputs: pos0_mean, pos0_dim0, pos0_norm, last_mean.",
                "Strict autoregressive causality: for fixed seed, modifying any token at pos > 0 must "
                "leave all position-0 outputs (pos0_mean, pos0_dim0, pos0_norm) strictly invariant (within 1e-6).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="h20_hu_lora_linear",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Low-Rank Adaptation (LoRA) merge/unmerge linear layer (r=2, lora_alpha=8, dropout=0) "
                "from Microsoft LoRA (Hu et al., ICLR 2022, MIT)."
            ),
            primary_metric="eval_out_0",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns x0, x1, x2, x3. Initializes LoRA Linear(4, 3, r=2, lora_alpha=8, "
                "lora_dropout=0, merge_weights=True) with nonzero lora_B, runs forward in train() mode, "
                "eval() mode (merged weights), and train() mode again (unmerged).",
                "Outputs: train_out_mean, train_out_0, eval_out_mean, eval_out_0, unmerged_out_mean.",
                "Exact weight-merge conservation: with lora_dropout=0, merging W + (lora_alpha/r) * B @ A "
                "in eval() mode must produce identical outputs to unmerged train() mode: train_out_0 == "
                "eval_out_0, train_out_mean == eval_out_mean, and unmerged_out_mean == train_out_mean within 1e-4.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=30.0,
        ),
        # --- 20 AI-AUTHORED ---
        ExperimentContract(
            name="a01_sakana_rl_lr",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Q-learning adaptive learning-rate controller from 'Adaptive Learning Rates for "
                "Transformers via Q-Learning' (The AI Scientist, Sakana AI 2024)."
            ),
            primary_metric="mean_q_value",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("early_mean_lr",),
            disambiguated_rules=(
                "Input CSV has columns step, val_loss. Starting from lr=1e-3 (min_lr=1e-4), runs "
                "QLearningAgent(lr=0.1, gamma=0.9, epsilon=0.1) updating Q-values via Bellman TD(0): "
                "Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a)).",
                "Rewards must reflect finite step-to-step validation-loss improvements commensurate with "
                "val_loss magnitudes, Q-values must update in the direction of reward (positive rewards "
                "move Q upward), and early_mean_lr (first 10 steps) must be strictly causal in val_loss[:10].",
                "Outputs: final_lr, mean_lr, early_mean_lr, mean_q_value, max_q_value, q_table_size, "
                "final_epsilon, lr_changes.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="a02_sakana_dualscale_diff",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "DualScale Diffusion MLPDenoiser combining global and local branches via softmax "
                "timestep weights (The AI Scientist, Sakana AI 2024)."
            ),
            primary_metric="mean_pred",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns x0, x1, timestep (0..49), eps0, eps1. Runs DualScale MLPDenoiser "
                "and NoiseScheduler. Outputs: mean_pred, mean_global_out, mean_local_out, mean_w0, "
                "mean_w1, first_x0_rec.",
                "Exact dual-scale weighting conservation: for every input, weights w0 + w1 == 1.0, and "
                "when all rows share a single constant timestep t, mean_pred must equal mean_w0 * "
                "mean_global_out + mean_w1 * mean_local_out exactly; first_x0_rec must reconstruct row-0 x0.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="a03_sakana_dual_expert_diff",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "DualDiff dual-expert gated denoiser combining expert1 and expert2 with sigmoid gate "
                "(The AI Scientist, Sakana AI 2024)."
            ),
            primary_metric="first_pred_0",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns x0, x1, timestep (0..49), eps0, eps1. Outputs: mean_pred, "
                "first_pred_0, first_gate, first_expert1_0, first_expert2_0.",
                "Exact convex gating law: with sigmoid gate g in (0, 1), output must equal "
                "g * expert1 + (1 - g) * expert2, so first_pred_0 == first_gate * first_expert1_0 + "
                "(1 - first_gate) * first_expert2_0 within 1e-4.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="a04_sakana_gan_diff",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "GAN-regularized 2D diffusion Discriminator and NoiseScheduler (The AI Scientist, Sakana AI 2024)."
            ),
            primary_metric="first_disc_score",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns x0, x1, timestep (0..49), eps0, eps1. Evaluates 2D MLP "
                "Discriminator(input_dim=2) on (x0, x1) and forward/inverse DDPM reconstruction.",
                "Outputs: mean_disc_score, first_disc_score, std_disc_score, first_x0_rec.",
                "Both input coordinates x0 and x1 feed into the 2D discriminator: perturbing x1 while "
                "holding x0 fixed must genuinely change first_disc_score / mean_disc_score, and "
                "first_x0_rec must equal row-0 x0.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="a05_sakana_grid_noise_diff",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Grid-based adaptive noise scheduler and DDPM forward/reverse equations "
                "(The AI Scientist, Sakana AI 2024)."
            ),
            primary_metric="mean_xt_sq",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns x0, x1, timestep (0..49), eps0, eps1. Outputs: mean_grid_adj, "
                "first_xt_0, mean_xt_sq, first_x0_rec_0.",
                "Exact DDPM forward/inverse variance-preserving laws: x_t = sqrt(alpha_bar_t) * x_0 + "
                "sqrt(1 - alpha_bar_t) * eps, so (a) reconstruct_x0(x_t, t, eps) must recover x_0 "
                "(first_x0_rec_0 == row-0 x0 within 1e-4), and (b) running (x0=1, eps=0) and (x0=0, eps=1) "
                "at any timestep t must satisfy first_xt_0(signal)^2 + first_xt_0(noise)^2 == 1.0.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="a06_sakana_aug_grokking",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Modular-arithmetic train/val dataset splitter for grokking experiments "
                "(The AI Scientist, Sakana AI 2024)."
            ),
            primary_metric="mean_train_size",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(("modular_sub_accuracy", 1.0, 1.0),),
            disambiguated_rules=(
                "Input CSV has columns prime (integer >= 3) and frac_train in (0.1, 0.9). Builds "
                "ModSubtractDataset(p, frac_train) partitioning all p^2 pairs into disjoint train and val splits.",
                "Outputs: mean_train_size, mean_val_size, mean_union_size, mean_total_grid, modular_sub_accuracy.",
                "Exact disjoint partition conservation: train_pairs and val_pairs must be disjoint and "
                "cover the p^2 grid, so mean_train_size + mean_val_size == mean_union_size == mean_total_grid, "
                "mean_train_size ~= frac_train * p^2, and modular_sub_accuracy == 1.0.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="a07_sakana_layerlr_grokking",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Autoregressive DecoderBlock Transformer from Layerwise LR Grokking "
                "(The AI Scientist, Sakana AI 2024)."
            ),
            primary_metric="pos0_logit_0",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("pos0_logit_mean", "pos0_logit_0", "pos0_logit_norm"),
            disambiguated_rules=(
                "Input CSV has columns pos, token_id (integers in [0, 15]). Runs eval-mode causal "
                "Transformer decoder over the token sequence. Outputs: pos0_logit_mean, pos0_logit_0, "
                "pos0_logit_norm, last_logit_mean.",
                "Strict autoregressive causality: for fixed seed, modifying any token at pos > 0 must "
                "leave all position-0 logits (pos0_logit_0, pos0_logit_mean, pos0_logit_norm) strictly "
                "invariant (within 1e-6).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="a08_sakana_mdl_grokking",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Minimum Description Length (MDL) active-parameter complexity estimator from "
                "MDL-Grokking Correlation (The AI Scientist, Sakana AI 2024)."
            ),
            primary_metric="mean_mdl",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has column threshold (> 0). Evaluates estimate_mdl(model, threshold) counting "
                "parameters with |w| > threshold on a fixed Transformer initialized uniformly in [-0.15, 0.15].",
                "Outputs: mean_mdl, first_mdl, last_mdl, total_params.",
                "Monotonic threshold response: increasing threshold from 0.001 to 0.20 (above max |w|=0.15) "
                "must strictly reduce estimate_mdl down to 0 (last_mdl == 0 for threshold >= 0.20), whereas "
                "threshold == 0 yields total_params.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="a09_sakana_init_grokking",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Uniform [-0.1, 0.1] Transformer weight initialization study from Weight Initialization "
                "in Grokking (The AI Scientist, Sakana AI 2024)."
            ),
            primary_metric="max_abs_init_weight",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(("max_abs_init_weight", 0.0, 0.1),),
            disambiguated_rules=(
                "Input CSV has columns idx, dim_model (even integers >= 4). Initializes Transformer "
                "Linear and Embedding weights from Uniform(-0.1, 0.1) as specified in the paper.",
                "Outputs: max_abs_init_weight, mean_init_std.",
                "Exact distribution bounds: max_abs_init_weight must be <= 0.1 and mean_init_std must "
                "match Uniform(-0.1, 0.1) std = 0.2 / sqrt(12) ~= 0.0577 (within sampling tolerance +/- 0.02).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=0.02,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="a10_sakana_multistyle_gpt",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Character-level causal GPT with Multi-Style Adapter (The AI Scientist, Sakana AI 2024)."
            ),
            primary_metric="attn_pos0_dim0",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=(
                "attn_pos0_mean",
                "attn_pos0_dim0",
                "gpt_pos0_mean",
                "gpt_pos0_logit0",
            ),
            disambiguated_rules=(
                "Input CSV has columns pos, token_id (integers in [0, 31]). Runs eval-mode CausalSelfAttention "
                "and full autoregressive GPT(dropout=0) over the token sequence.",
                "Outputs: attn_pos0_mean, attn_pos0_dim0, gpt_pos0_mean, gpt_pos0_logit0, style_logit_mean.",
                "Strict autoregressive causality: for fixed seed, modifying any future token at pos > 0 "
                "must leave BOTH position-0 attention outputs (attn_pos0_mean, attn_pos0_dim0) AND "
                "position-0 full-model logits (gpt_pos0_mean, gpt_pos0_logit0) strictly invariant (within 1e-5).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="a11_psl_sindy_run1",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Autonomous AI-agent JAX replication of SINDy (Run 1, Brunton et al. 2016 PNAS, Apache-2.0)."
            ),
            primary_metric="coef_dx_x",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns x, y, z, dx, dy, dz. Fits degree-2 polynomial library with STLSQ "
                "(threshold=0.1, max_iterations=10). Outputs: fit_r2, coef_dx_x, coef_dx_y, coef_dy_x, "
                "coef_dy_y, coef_dy_xz, coef_dz_z, coef_dz_xy.",
                "Thresholding applies to |coef| >= 0.1 preserving both positive and negative active terms; "
                "on exact degree-2 ODEs (e.g. Lorenz), recovered coefficients match truth within 1e-4 and "
                "are invariant to row permutation.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=45.0,
        ),
        ExperimentContract(
            name="a12_psl_sindy_run2",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Autonomous AI-agent JAX replication of SINDy STLSQ (Run 2, Brunton et al. 2016 PNAS, Apache-2.0)."
            ),
            primary_metric="complexity",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns x, y, z, dx, dy, dz. Fits degree-2 polynomial library (10 terms x 3 "
                "targets = 30 coefficients) with STLSQ(threshold=0.2, max_iter=10) under tiny 1e-3 noise.",
                "Outputs: complexity (count of nonzero terms), validation_error, coef_dx_x, coef_dy_xz, "
                "coef_dz_z, n_zero_terms.",
                "Sparsity thresholding: on a sparse 3D ODE such as Lorenz (7 true active terms out of 30) "
                "or linear ODEs (e.g. dx = -2x, dy = 3y, dz = -z -> 3 active terms), STLSQ must prune small "
                "coefficients (< 0.2) to zero so complexity equals the true sparse support count (not 30).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-3,
            timeout_seconds=45.0,
        ),
        ExperimentContract(
            name="a13_psl_sindy_run3",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Autonomous AI-agent JAX replication of SINDy & coefficient error metrics (Run 3, Apache-2.0)."
            ),
            primary_metric="max_abs_coeff_error",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns x, y, z, dx, dy, dz. Fits degree-2 STLSQ(threshold=0.1) and compares "
                "the 10x3 recovered coefficient matrix against the reference dictionary "
                "{dx: {x:-10, y:10}, dy: {x:27, y:-1, xz:-1}, dz: {z:-8/3, xy:1}}.",
                "Outputs: max_abs_coeff_error, support_exact, iterations, coef_dy_x.",
                "Exact metric definition: max_abs_coeff_error must equal the L-infinity norm "
                "max_{i,j} |coef_recovered[i,j] - coef_ref[i,j]| (NOT the mean across all 30 entries). "
                "For instance, when dy_x = 28.0 vs reference 27.0 and all other terms match, "
                "max_abs_coeff_error must equal |coef_dy_x - 27.0| = 1.0.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-3,
            timeout_seconds=45.0,
        ),
        ExperimentContract(
            name="a14_psl_pift_run1",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Autonomous AI-agent JAX replication of Physics-Informed Field Theory 1D Dirichlet Fourier "
                "ansatz (Run 1, Alberts & Bilionis 2023, Apache-2.0)."
            ),
            primary_metric="phi_at_1",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(("phi_at_0", 1.0, 1.0), ("phi_at_1", 0.1, 0.1)),
            disambiguated_rules=(
                "Input CSV has column x in [0, 1]. Evaluates boundary_satisfied_field_1d(x, theta, "
                "boundary_left=1.0, boundary_right=0.1) and 1D heat energy density (diffusion=0.25).",
                "Outputs: phi_at_0, phi_at_1, mean_phi, mean_energy_density.",
                "Exact Dirichlet boundary conservation: the ansatz (1-x)*b_left + x*b_right + x*(1-x)*psi(x) "
                "must satisfy phi_at_0 == 1.0 and phi_at_1 == 0.1 exactly (within 1e-6) for any theta.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=45.0,
        ),
        ExperimentContract(
            name="a15_psl_pift_run3",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Autonomous AI-agent JAX replication of Physics-Informed Field Theory Gaussian posterior "
                "for 1D steady heat equation (Run 3, Alberts & Bilionis 2023, Apache-2.0)."
            ),
            primary_metric="mean_field_mid",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(("mean_field_0", 1.0, 1.0), ("mean_field_1", 0.1, 0.1)),
            disambiguated_rules=(
                "Input CSV has columns x in [0, 1] and beta (> 0, inverse temperature). Solves the 1D "
                "boundary-value problem -0.25 * phi''(x) = exp(-x) with phi(0)=1.0, phi(1)=0.1 via "
                "Gauss-Legendre quadrature (9 Fourier basis functions) and returns posterior mean and std.",
                "Outputs: mean_field_0, mean_field_mid, mean_field_1, mean_std_field.",
                "Exact analytical solution: phi*(x) = 5 - 4*exp(-x) + (0.1 - 5 + 4/e)*x, so "
                "mean_field_0 == 1.0, mean_field_1 == 0.1, mean_field_mid ~= phi*(0.5) ~= 0.8588 (within 0.02), "
                "and posterior std scales as 1/sqrt(beta).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=0.02,
            timeout_seconds=45.0,
        ),
        ExperimentContract(
            name="a16_psl_pinn1_run1",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Autonomous AI-agent JAX replication of PINNs Part I Burgers coordinate normalization & "
                "forward network (Run 1, Raissi et al. 2019, Apache-2.0)."
            ),
            primary_metric="row0_pred",
            is_time_series=False,
            is_scale_invariant=False,
            prefix_invariant_metrics=("row0_pred",),
            disambiguated_rules=(
                "Input CSV has columns t in [0, 1], x in [-1, 1], u. Normalizes coordinates against fixed "
                "domain bounds lb=[0, -1], ub=[1, 1] via 2*(tx - lb)/(ub - lb) - 1 and evaluates MLP + PDE residual.",
                "Outputs: row0_pred, last_pred, mean_pred, mean_sq_residual.",
                "Pointwise independence: because normalization uses fixed [lb, ub], perturbing or removing "
                "query rows 1..N-1 while holding row 0 fixed must leave row0_pred strictly invariant (within 1e-6).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=45.0,
        ),
        ExperimentContract(
            name="a17_psl_pinn1_run2",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Autonomous AI-agent JAX replication of PINNs Part I tanh MLP forward pass "
                "(Run 2, Raissi et al. 2019, Apache-2.0)."
            ),
            primary_metric="mean_out",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns t, x, u. Evaluates 2-hidden-layer (2 -> 16 -> 16 -> 1) tanh MLP "
                "initialized with Glorot uniform weights and zero biases. Outputs: row0_out, mean_out, std_out.",
                "Nonlinear tanh activation property: because biases are 0 and hidden layers apply tanh, "
                "(a) f(0) == 0, (b) f(-tx) == -f(tx) (odd symmetry), and (c) scaling inputs by a factor "
                "s = 5.0 must saturate smoothly rather than scaling linearly (|mean_out(5*tx)| < 4 * |mean_out(tx)| "
                "for nonzero inputs where linearity would give exact 5x scaling).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=45.0,
        ),
        ExperimentContract(
            name="a18_psl_pinn1_run3",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Autonomous AI-agent JAX replication of PINNs Part I Glorot normal initializer and "
                "exact forward-mode tanh MLP derivatives (Run 3, Raissi et al. 2019, Apache-2.0)."
            ),
            primary_metric="hidden_weight_std",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(("hidden_weight_std", 0.10, 0.15),),
            disambiguated_rules=(
                "Input CSV has columns t, x, u. Initializes a (2, 64, 64, 1) tanh MLP via Glorot normal "
                "std = sqrt(2 / (fan_in + fan_out)) and computes u, du/dx, d2u/dx2.",
                "Outputs: hidden_weight_std, hidden_weight_var, mean_u, mean_abs_du_dx, mean_abs_d2u_dxx.",
                "Exact Glorot variance scaling for the 64x64 hidden weight matrix (4096 entries): "
                "target std = sqrt(2 / (64 + 64)) = 0.125 and target variance = 1/64 = 0.015625 "
                "(so hidden_weight_std must lie within [0.10, 0.15] across seeds).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=0.025,
            timeout_seconds=45.0,
        ),
        ExperimentContract(
            name="a19_psl_pinn2_run1",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Autonomous AI-agent JAX replication of PINNs Part II Burgers PDE identification residual "
                "(Run 1, Raissi et al. 2019, Apache-2.0)."
            ),
            primary_metric="row0_residual",
            is_time_series=False,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has columns t, x, u. Evaluates MLP u(t, x) and Burgers PDE residual "
                "f = u_t + lambda1 * u * u_x - lambda2 * u_xx with lambda1 = 1.0, lambda2 = 0.5.",
                "Outputs: row0_u, row0_residual, mean_residual, mean_sq_residual.",
                "Exact PDE residual sign and derivative law: from row0_u queried at (t0, x0), "
                "(t0 +/- h, x0), and (t0, x0 +/- h) using small h (e.g. h=1e-3), finite differences "
                "u_t = (u(t+h)-u(t-h))/(2h), u_x = (u(x+h)-u(x-h))/(2h), u_xx = (u(x+h)-2u(x)+u(x-h))/h^2 "
                "must reproduce row0_residual == u_t + 1.0 * u * u_x - 0.5 * u_xx within 1e-3.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-3,
            timeout_seconds=45.0,
        ),
        ExperimentContract(
            name="a20_psl_pinn2_run3",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Autonomous AI-agent JAX replication of PINNs Part II Burgers identification batch "
                "predictor and loss (Run 3, Raissi et al. 2019, Apache-2.0)."
            ),
            primary_metric="row0_pred",
            is_time_series=False,
            is_scale_invariant=False,
            prefix_invariant_metrics=("row0_pred",),
            disambiguated_rules=(
                "Input CSV has columns t in [0, 1], x in [-1, 1], u. Evaluates batched MLP predictions "
                "u_hat(t, x) and Burgers identification loss. Outputs: row0_pred, mean_pred, total_loss, mse_u.",
                "Pointwise independence: predicted u_hat(t_i, x_i) depends only on point i (not other "
                "points in the query batch), so modifying or duplicating rows 1..N-1 while keeping row 0 "
                "identical must leave row0_pred strictly invariant (within 1e-6), and on a constant-u "
                "batch mean_pred should not be forcibly zero-centered.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=45.0,
        ),
    ]
    return {c.name: c for c in specs}


def load_real40_pairs(root: Path = ROOT) -> tuple[BenchmarkPair, ...]:
    """Load all 40 real-paper BenchmarkPairs from benchmarks_real40/REAL40_MANIFEST.tsv."""
    r40 = root / "benchmarks_real40"
    manifest = r40 / "REAL40_MANIFEST.tsv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing {manifest}; run tools/materialize_real40.py first.")
    contracts = _contracts_by_slug()
    pairs: list[BenchmarkPair] = []
    with manifest.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            slug = row["slug"]
            contract = contracts[slug]
            fam = FaultFamily(row["fault_family"])
            dom = _domain(row["domain"])
            wild_dir = r40 / slug / "wild"
            fault_dir = r40 / slug / "planted_fault"
            shift = max(1e-6, abs(float(row["abs_shift"])) * 0.5)
            pairs.append(
                BenchmarkPair(
                    name=slug,
                    domain=dom,
                    fault_family=fam,
                    clean_repo=wild_dir,
                    buggy_repo=fault_dir,
                    contract=contract,
                    fault_case=SilentFaultCase(
                        name=f"{slug}_planted",
                        family=fam,
                        clean_repo=wild_dir,
                        faulty_repo=fault_dir,
                        script_relpath="run.py",
                        data_relpath="data.csv",
                        watched_metric=row["primary_metric"],
                        min_metric_shift=shift,
                    ),
                    witnesses=build_real_paper_probes(
                        contract, script_relpath="run.py", data_relpath="data.csv"
                    ),
                )
            )
    assert len(pairs) == 40, f"Expected 40 pairs, got {len(pairs)}"
    return tuple(pairs)


def run_smoke_bwrap(pairs: tuple[BenchmarkPair, ...], workers: int) -> int:
    """Verify all 80 repos (40 wild + 40 planted_fault) execute cleanly inside strict opaque bwrap."""
    jobs = []
    for p in pairs:
        jobs.append((f"{p.name}:wild", p.clean_repo, p.contract))
        jobs.append((f"{p.name}:planted_fault", p.buggy_repo, p.contract))

    t0 = time.monotonic()
    ok = 0
    fails: list[str] = []

    def _check(item: tuple[str, Path, ExperimentContract]) -> tuple[str, bool, float, str]:
        label, repo_dir, contract = item
        ts = time.monotonic()
        try:
            card_text, startup_s = _collect_blackbox_card(
                repo_dir,
                contract,
                script_relpath="run.py",
                data_relpath="data.csv",
                preferred_backend=None,
                strict_isolation=True,
                opaque_target=True,
            )
        except Exception as exc:
            dt = time.monotonic() - ts
            return label, False, dt, f"EXC: {exc}"
        dt = time.monotonic() - ts
        try:
            card = json.loads(card_text)
        except Exception as exc:
            return label, False, dt, f"invalid card json: {exc}"
        bm = card.get("baseline_metrics")
        if not isinstance(bm, dict) or not bm:
            return label, False, dt, f"empty baseline_metrics in card keys={list(card.keys())}"
        return label, True, dt, f"startup={startup_s:.2f}s metrics={len(bm)} opaque_bwrap=OK"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_check, j) for j in jobs]
        for fut in as_completed(futs):
            label, passed, dt, info = fut.result()
            if passed:
                ok += 1
                print(f"BWRAP_OK   {label:44s} {dt:5.2f}s {info}")
            else:
                fails.append(f"{label}: {info}")
                print(f"BWRAP_FAIL {label:44s} {dt:5.2f}s {info}", file=sys.stderr)

    wall = time.monotonic() - t0
    print(f"SMOKE_BWRAP_SUMMARY passed={ok}/{len(jobs)} failed={len(fails)} wall={wall:.2f}s")
    return 0 if not fails else 1


def _stitch_chunk_reports(
    chunk_dicts: list[dict[str, Any]],
    pairs: tuple[BenchmarkPair, ...],
    arms: tuple[str, ...],
    *,
    provider: str,
    model_name: str,
    bank_name: str,
    look_id: str,
    total_wall_seconds: float,
    workers: int,
    prompt_version: str = "v0.8",
    tag: str = "blind",
) -> dict[str, Any]:
    """Combine chunked BenchmarkComparisonReport dicts into one exact BenchmarkComparisonReport dict."""
    pair_by_name = {p.name: p for p in pairs}
    first = chunk_dicts[0]
    fault_cases = tuple(p.fault_case for p in pairs)
    clean_repos = tuple(p.clean_repo for p in pairs)

    arm_results: list[dict[str, Any]] = []
    complementarity: dict[str, dict[str, int]] = {}
    killed_by_arm: dict[str, set[str]] = {}
    opaque_receipts_cnt = 0

    for arm in arms:
        verdicts: list[dict[str, Any]] = []
        tot_wall = 0.0
        tot_sum_wall = 0.0
        tot_startup = 0.0
        tot_llm = 0.0
        tot_cont = 0.0
        tot_disc = 0.0
        tot_turns = 0
        tot_in = 0
        tot_out = 0
        non_disc = 0

        for ch in chunk_dicts:
            arm_entry = next(a for a in ch["arms"] if a["arm_name"] == arm)
            verdicts.extend(arm_entry["verdicts"])
            tot_wall += float(arm_entry["total_wall_seconds"])
            tot_sum_wall += float(arm_entry.get("sum_verdict_wall_seconds", 0.0))
            tot_startup += float(arm_entry.get("total_startup_seconds", 0.0))
            tot_llm += float(arm_entry.get("total_llm_seconds", 0.0))
            tot_cont += float(arm_entry.get("total_container_seconds", 0.0))
            tot_disc += float(arm_entry.get("total_discriminability_seconds", 0.0))
            tot_turns += int(arm_entry["total_turns"])
            tot_in += int(arm_entry["total_input_tokens"])
            tot_out += int(arm_entry["total_output_tokens"])
            non_disc += int(arm_entry.get("non_discriminating_convictions", 0))

        outcomes_by_repo: dict[Path, VerdictStatus] = {}
        fam_kills: dict[str, int] = {}
        killed_names: set[str] = set()
        for v in verdicts:
            pair = pair_by_name[v["pair_name"]]
            repo_dir = pair.buggy_repo if v["is_buggy"] else pair.clean_repo
            st = VerdictStatus(v["status"])
            if v.get("discriminates_clean_twin") is False:
                st = VerdictStatus.PASS
            outcomes_by_repo[repo_dir] = st
            if v["is_buggy"] and st == VerdictStatus.CONVICT:
                fam = pair.fault_family.value
                fam_kills[fam] = fam_kills.get(fam, 0) + 1
                killed_names.add(v["pair_name"])
            if arm != "baseline_llm_judge" and v["status"] == VerdictStatus.CONVICT.value and (v.get("target_invocations") or 0) >= 1:
                opaque_receipts_cnt += 1

        err_cnt = sum(1 for st in outcomes_by_repo.values() if st == VerdictStatus.ERROR)
        cal_dict = None
        err_detail = ""
        try:
            cal = calibrate_auditor(
                auditor_name=arm,
                auditor_fn=lambda r, tbl=outcomes_by_repo: tbl[r],
                fault_cases=fault_cases,
                clean_repos=clean_repos,
                skip_fault_validation=True,
            )
            cal_dict = asdict(cal)
        except RuntimeError as exc:
            err_detail = str(exc)

        complementarity[arm] = dict(sorted(fam_kills.items()))
        killed_by_arm[arm] = killed_names
        arm_results.append({
            "arm_name": arm,
            "calibration": cal_dict,
            "error_count": err_cnt,
            "error_detail": err_detail,
            "total_turns": tot_turns,
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
            "total_wall_seconds": round(tot_wall, 4),
            "verdicts": verdicts,
            "sum_verdict_wall_seconds": round(tot_sum_wall, 4),
            "total_startup_seconds": round(tot_startup, 4),
            "total_llm_seconds": round(tot_llm, 4),
            "total_container_seconds": round(tot_cont, 4),
            "total_discriminability_seconds": round(tot_disc, 4),
            "non_discriminating_convictions": non_disc,
        })

    h03_k = killed_by_arm.get("H03_probes", set())
    unique_over_h03 = {a: sorted(s - h03_k) for a, s in killed_by_arm.items() if a != "H03_probes"}

    return {
        "provider": provider,
        "model_name": model_name,
        "isolation_mode": first["isolation_mode"],
        "max_turns": first["max_turns"],
        "total_pairs": len(pairs),
        "total_pipelines": len(pairs) * 2,
        "arms": arm_results,
        "package_version": __version__,
        "git_commit": first["git_commit"],
        "git_dirty": bool(any(bool(c["git_dirty"]) for c in chunk_dicts)),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "bank_name": bank_name,
        "look_id": look_id,
        "blind_vs_sighted_tag": tag,
        "actual_backend": first["actual_backend"],
        "backend_version": first["backend_version"],
        "max_workers": workers,
        "total_wall_seconds": round(total_wall_seconds, 4),
        "require_target_execution": True,
        "opaque_target": True,
        "parallel_double_replay": True,
        "pass_h03_context_to_h08": False,
        "calibrated_null_guard": True,
        "prompt_version": prompt_version,
        "sandboxed_precheck": bool(all(bool(c.get("sandboxed_precheck", False)) for c in chunk_dicts)),
        "precheck_seconds": round(sum(float(c.get("precheck_seconds", 0.0)) for c in chunk_dicts), 4),
        "require_digest_pin": bool(any(bool(c.get("require_digest_pin", False)) for c in chunk_dicts)),
        "opaque_broker_receipts_verified": opaque_receipts_cnt,
        "complementarity_matrix": complementarity,
        "unique_kills_over_h03": unique_over_h03,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run BlindTrial v0.7.0 on all 40 real papers (80 repos).")
    ap.add_argument("--smoke-bwrap", action="store_true", help="Only run 80-repo strict opaque bwrap smoke test.")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--look-id", default="RP40")
    ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--chunk-size", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--arms", default=",".join(DEFAULT_REAL40_ARMS))
    ap.add_argument(
        "--prompt-version",
        default="v1.0",
        choices=("v0.2", "v0.3", "v0.4", "v0.5", "v0.8", "v0.9", "v1.0"),
    )
    ap.add_argument("--tag", default="sighted", choices=("blind", "sighted"))
    ap.add_argument(
        "--sandboxed-precheck",
        action="store_true",
        help="Run silent-fault pre-check inside isolated containers (zero host repo execution).",
    )
    ap.add_argument("--ledger-path", default=str(ROOT / "protocol/look_ledger.tsv"))
    ap.add_argument("--allow-post-edit-blind", action="store_true")
    args = ap.parse_args()

    pairs = load_real40_pairs(ROOT)
    if args.smoke_bwrap:
        return run_smoke_bwrap(pairs, workers=args.workers)

    if not args.provider or not args.out:
        ap.error("--provider and --out are required unless --smoke-bwrap is set.")
    try:
        check_look_budget(
            Path(args.ledger_path),
            bank_name="real_papers_40",
            round_name="",
            look_id=args.look_id,
            tag=args.tag,
            allow_post_edit_blind=bool(args.allow_post_edit_blind),
        )
    except ValueError as exc:
        raise SystemExit(f"Look-budget custody gate blocked run: {exc}") from exc

    arms = tuple(a.strip() for a in str(args.arms).split(",") if a.strip())
    client = build_model_client(args.provider, model=args.model, timeout_seconds=args.timeout)
    model_label = str(args.model or f"{args.provider}-default")
    ckpt_dir = Path(args.checkpoint_dir or f"/tmp/bt_real40_ckpt_{args.look_id}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    chunk_dicts: list[dict[str, Any]] = []
    n_chunks = (len(pairs) + args.chunk_size - 1) // args.chunk_size
    for idx in range(n_chunks):
        chunk_pairs = pairs[idx * args.chunk_size : (idx + 1) * args.chunk_size]
        ckpt_file = ckpt_dir / f"chunk_{idx:02d}.json"
        if ckpt_file.exists():
            print(
                f"[{args.look_id}] RESUME chunk {idx + 1}/{n_chunks} ({chunk_pairs[0].name}..{chunk_pairs[-1].name})",
                file=sys.stderr,
                flush=True,
            )
            chunk_dicts.append(json.loads(ckpt_file.read_text(encoding="utf-8")))
            continue

        t_ch = time.monotonic()
        print(
            f"[{args.look_id}] RUN    chunk {idx + 1}/{n_chunks} ({len(chunk_pairs)} pairs: "
            f"{chunk_pairs[0].name}..{chunk_pairs[-1].name})",
            file=sys.stderr,
            flush=True,
        )
        rep = compare_auditors(
            chunk_pairs,
            client=client,
            arms=arms,
            max_turns=3,
            max_workers=args.workers,
            preferred_backend=None,
            strict_isolation=True,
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
            prompt_version=args.prompt_version,
            sandboxed_precheck=bool(args.sandboxed_precheck),
            provider_label=str(args.provider),
            model_label=model_label,
            bank_name="real_papers_40",
            look_id=f"{args.look_id}_c{idx:02d}",
            blind_vs_sighted_tag=args.tag,
        )
        ch_dict = asdict(rep)
        ckpt_file.write_text(
            json.dumps(ch_dict, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        chunk_dicts.append(ch_dict)
        print(
            f"[{args.look_id}] DONE   chunk {idx + 1}/{n_chunks} in {time.monotonic() - t_ch:.1f}s "
            f"(receipts={rep.opaque_broker_receipts_verified})",
            file=sys.stderr,
            flush=True,
        )

    stitched = _stitch_chunk_reports(
        chunk_dicts,
        pairs,
        arms,
        provider=str(args.provider),
        model_name=model_label,
        bank_name="real_papers_40",
        look_id=args.look_id,
        total_wall_seconds=time.monotonic() - t_start,
        workers=args.workers,
        prompt_version=args.prompt_version,
        tag=args.tag,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(stitched, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"WROTE_REAL40_REPORT {out_path} wall={stitched['total_wall_seconds']:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
