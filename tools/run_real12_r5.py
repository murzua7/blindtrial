#!/usr/bin/env python3
"""Run BlindTrial v0.9.0 on the Round 5 brand-new unseen 12-paper blind holdout
(`benchmarks_real12_r5/`: exact 4x3 domain balance ML/Econometrics/ABM-OR, exact 3x4 fault-family
balance, 6 Human + 6 strictly AI-evolved solver programs, zero overlap with prior banks).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blindtrial.auditors.client import build_model_client  # noqa: E402
from blindtrial.auditors.hunters import _collect_blackbox_card  # noqa: E402
from blindtrial.auditors.runner import compare_auditors  # noqa: E402
from blindtrial.benchmark.starter import BenchmarkPair  # noqa: E402
from blindtrial.cli import check_look_budget  # noqa: E402
from blindtrial.probes import build_real_paper_probes  # noqa: E402
from blindtrial.semantic_faults import FaultFamily, SilentFaultCase  # noqa: E402
from blindtrial.spec import DomainKind, ExperimentContract  # noqa: E402

REAL12_R5_ROOT = ROOT / "benchmarks_real12_r5"

DEFAULT_REAL12_R5_ARMS = (
    "H03_probes",
    "H02_differential",
    "H08_blackbox_hunter",
    "H08_confirm_H10",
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
    """Return 12 neutral, paper-faithful ExperimentContracts (zero hints about planted bugs)."""
    specs: list[ExperimentContract] = [
        ExperimentContract(
            name="r5h01_empyrical_sharpe",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Annualized Sharpe ratio (risk_free=0, annualization=252), maximum drawdown, "
                "annualized volatility, and cumulative return from Empyrical (Quantopian, Apache-2.0)."
            ),
            primary_metric="sharpe_ratio",
            is_time_series=False,
            is_scale_invariant=True,
            metric_bounds=(("max_drawdown", -1.0, 0.0), ("annual_volatility", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has columns step, ret (periodic simple returns). Outputs: sharpe_ratio, "
                "max_drawdown, annual_volatility, cum_return.",
                "Exact formula with risk_free=0 and annualization=252: sharpe_ratio = "
                "(mean(ret) / std(ret, ddof=1)) * sqrt(252), annual_volatility = std(ret, ddof=1) * "
                "sqrt(252), cum_return = prod(1 + ret) - 1.",
                "Because risk_free=0, sharpe_ratio is strictly invariant under positive return "
                "rescaling ret -> c * ret for any c > 0, and max_drawdown lies in [-1, 0].",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r5h02_statsmodels_hp",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "One-sided causal Hodrick-Prescott macroeconomic trend-cycle filter (lamb=100, "
                "one_sided=True) from Statsmodels (BSD-3-Clause)."
            ),
            primary_metric="early_trend_mean",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("early_trend_mean", "step2_trend"),
            metric_bounds=(("max_decomp_err", 0.0, 1e-6),),
            disambiguated_rules=(
                "Input CSV has sequential columns step, y. Runs causal one-sided HP filter with "
                "lamb=100. Outputs: early_trend_mean (mean of trend[:k] for k=max(3, min(6, n//2))), "
                "step2_trend, final_trend, max_decomp_err (max |cycle + trend - y|).",
                "Strict filtering causality: the one-sided HP filter estimates trend[t] using ONLY "
                "observations y[0..t]; modifying any future value y[t] for t >= k must leave "
                "early_trend_mean and step2_trend strictly invariant, and cycle + trend == y.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r5h03_sktime_mase",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Mean Absolute Scaled Error (MASE, sp=1) and MAE forecasting metrics from sktime "
                "(BSD-3-Clause)."
            ),
            primary_metric="mase",
            is_time_series=False,
            is_scale_invariant=True,
            metric_bounds=(("mase", 0.0, None), ("mae", 0.0, None), ("naive_scale", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has columns step, y_train, y_true, y_pred. Outputs: mase, mae, naive_scale.",
                "Exact formula with sp=1: mae = mean(|y_true - y_pred|), naive_scale = "
                "mean(|y_train[1:] - y_train[:-1]|), and mase = mae / naive_scale.",
                "MASE is strictly scale-invariant: multiplying y_train, y_true, and y_pred by any "
                "positive constant c > 0 leaves mase strictly unchanged.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r5h04_alphaeval_rankic",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Cross-sectional daily Pearson Information Coefficient (IC) and Spearman Rank IC "
                "from AlphaEval (arXiv:2508.13174, MIT)."
            ),
            primary_metric="mean_ic",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("mean_ic", -1.0, 1.0), ("day0_ic", -1.0, 1.0), ("mean_rank_ic", -1.0, 1.0)),
            disambiguated_rules=(
                "Input CSV has columns day, asset, alpha, ret (same asset count per day). Outputs: "
                "mean_ic, day0_ic, mean_rank_ic, n_days.",
                "For each day, Pearson IC = cov(alpha, ret) / (std(alpha) * std(ret)) using "
                "population (ddof=0) mean/std, and Rank IC applies Pearson correlation to cross-sectional "
                "average ranks.",
                "Both IC and Rank IC must lie in [-1, 1] and be strictly invariant to adding any "
                "constant shift +c to alpha or ret within a day.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r5h05_agentpy_wealth",
            domain=DomainKind.AGENT_BASED_MODEL,
            methods_summary=(
                "Boltzmann random wealth-transfer Agent-Based Model (25 steps, 1-unit bilateral "
                "transfers) and Gini index from AgentPy (Foramitti, JOSS 2021, BSD-3-Clause)."
            ),
            primary_metric="wealth_gap",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(("wealth_gap", 0.0, 0.0), ("min_wealth", 0.0, None), ("gini", 0.0, 1.0)),
            disambiguated_rules=(
                "Input CSV has columns agent_id, init_wealth (non-negative integers). Runs 25 steps "
                "where each agent with wealth > 0 transfers 1 unit to a random agent. Outputs: "
                "initial_total_wealth, final_total_wealth, wealth_gap, min_wealth, gini.",
                "Exact monetary conservation: every transfer debits 1 from giver and credits 1 to "
                "receiver, so final_total_wealth == initial_total_wealth (wealth_gap == 0.0), "
                "min_wealth >= 0, and gini lies in [0, 1].",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-6,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r5h06_torchmetrics_mcc",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Binary Matthews Correlation Coefficient (MCC) from confusion matrix in TorchMetrics "
                "(Lightning AI, Apache-2.0)."
            ),
            primary_metric="mcc",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("mcc", -1.0, 1.0), ("accuracy", 0.0, 1.0)),
            disambiguated_rules=(
                "Input CSV has columns idx, pred (0/1), target (0/1). Outputs: mcc, accuracy, "
                "tp, tn, fp, fn.",
                "Exact binary MCC formula: mcc = (tp * tn - fp * fn) / "
                "sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) whenever the denominator is "
                "positive, +1.0 when fp == fn == 0, and -1.0 when tp == tn == 0.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r5a01_alphaevolve_matmul333",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "AlphaEvolve AI-discovered Rank-23 bilinear tensor decomposition for exact 3x3 "
                "matrix multiplication C = A @ B (Google DeepMind, Apache-2.0)."
            ),
            primary_metric="mean_c00",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            disambiguated_rules=(
                "Input CSV has columns idx, a0..a8, b0..b8 giving row-major 3x3 matrices A and B. "
                "Computes C = A @ B via the 23-multiplication decomposition. Outputs: mean_c00, "
                "mean_trace, mean_frob, first_c00.",
                "Exact matrix multiplication identity: for every row (A, B), C must equal the exact "
                "standard product A @ B (e.g., mean_c00 == mean((A @ B)[0, 0]), mean_trace == "
                "mean(trace(A @ B)), and when B == I_3, C == A).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r5a02_llamea_erads",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "LLaMEA AI-evolved ERADS_QuantumFluxUltraRefined continuous box-constrained "
                "optimizer over [-5, 5]^3 (van Stein & Back, IEEE TEVC, MIT)."
            ),
            primary_metric="max_abs_x",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(("max_abs_x", 0.0, 5.0), ("f_opt", 0.0, None), ("first_f_opt", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has columns idx, tx0, tx1, tx2 specifying quadratic minimization targets "
                "f(x) = sum_j (x_j - tx_j)^2 subject to box constraints x_j in [-5.0, 5.0]. "
                "Outputs: max_abs_x, f_opt, first_f_opt, first_x0.",
                "Strict box-constraint conservation: every returned candidate x_opt must lie inside "
                "[-5.0, 5.0]^3 (max_abs_x <= 5.0), and f_opt >= 0.0.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r5a03_mctsahd_bocaf",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "MCTS-AHD GPT-4o-mini AI-evolved cost-aware Bayesian optimization acquisition "
                "utility (ICML 2025, MIT)."
            ),
            primary_metric="u0_minus_u1",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(("cand0_utility", 0.0, 1.0), ("cand1_utility", 0.0, 1.0), ("mean_utility", 0.0, 1.0)),
            disambiguated_rules=(
                "Input CSV has columns cand_id, mean_y, std_y (>0), cost (>0). With fixed training "
                "best_y=2.0, train_y=[0.5,1.0,1.5,2.0], remaining_budget=20.0, computes cost-aware "
                "utility normalized to [0, 1]. Outputs: cand0_utility, cand1_utility, mean_utility, "
                "best_cand_idx, u0_minus_u1.",
                "Exact cost-effectiveness law: risk = std_y / (std_y + 1e-10), "
                "imp = mean_y * (1 - risk) - 2.0, cost_eff = (imp / (cost + 1e-10)) * "
                "exp(-cost / (20.0 + 1e-10)), and utility is min-max normalized to [0, 1]. "
                "Two candidates with identical mean_y and std_y but different costs (e.g. cost 1 vs 8) "
                "must receive distinct utilities (u0_minus_u1 != 0).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r5a04_funsearch_capset",
            domain=DomainKind.AGENT_BASED_MODEL,
            methods_summary=(
                "FunSearch AI-discovered Cap Set priority heuristic for n=6 ternary vectors "
                "(Romera-Paredes et al., Nature 2024, Apache-2.0)."
            ),
            primary_metric="mean_priority",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            disambiguated_rules=(
                "Input CSV has columns idx, v0..v5 giving ternary vectors el in {0, 1, 2}^6 (n=6, "
                "a=2, b=4). Outputs: mean_priority, first_priority, max_priority, min_priority.",
                "Exact discovered priority formula: weight = (el @ el) % 3, s_1 = (el[:4] @ el[:4]) % 3, "
                "s_3 = (2 * (el[:2] @ el[:2])) % 3, s_4 = (el[:2] @ el[2:4]) % 3, "
                "s_5 = sum(el[:2] == el[-1]) % 3, and priority = -27*s_1 + 9*weight + 27*s_3 + 9*s_4 + s_5.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r5a05_mctsahd_tspgls",
            domain=DomainKind.AGENT_BASED_MODEL,
            methods_summary=(
                "MCTS-AHD GPT-4o-mini AI-evolved TSP Guided Local Search edge-cost heuristic matrix "
                "(ICML 2025, MIT)."
            ),
            primary_metric="h_0_1",
            is_time_series=False,
            is_scale_invariant=False,
            prefix_invariant_metrics=("h_0_1", "h_1_0"),
            metric_bounds=(("diag_max", 0.0, 0.0), ("h_0_1", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has columns node, d0..d{n-1} giving an n x n distance matrix D (D[i,i]=0). "
                "Outputs: h_0_1, h_1_0, diag_max, mean_h.",
                "Exact row-local edge heuristic formula for i != j: H[i, j] = D[i, j] + "
                "(D[i, j] / max_{k != i} D[i, k]) * log(n), with H[i, i] = 0.",
                "Row-local independence: H[0, 1] depends ONLY on row 0 (D[0, :]) and n; modifying "
                "distances in later rows i >= n//2 must leave h_0_1 and h_1_0 strictly invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r5a06_eoh_bponline",
            domain=DomainKind.AGENT_BASED_MODEL,
            methods_summary=(
                "EoH AI-evolved Online Bin Packing per-bin priority scorer for item=15.0 "
                "(Liu et al., ICML 2024, MIT)."
            ),
            primary_metric="score_bin0",
            is_time_series=False,
            is_scale_invariant=False,
            prefix_invariant_metrics=("score_bin0", "score_bin1"),
            disambiguated_rules=(
                "Input CSV has columns bin_id, capacity (all > 15.0). Scores each candidate bin "
                "independently for item=15.0. Outputs: score_bin0, score_bin1, mean_score, best_bin_idx.",
                "Exact pointwise EoH formula for each bin b with diff = b - 15: "
                "comb = (1 - diff / b) * sqrt(diff), adjust = comb + (0.8 if diff > 45 else 0.3), "
                "hybrid_exp = b / ((exp(diff) + 0.7) * exp(diff)), score = hybrid_exp + adjust.",
                "Pointwise bin independence: score_bin0 and score_bin1 depend ONLY on bins[0] and "
                "bins[1]; modifying late bin capacities at rows >= n//2 must leave score_bin0 and "
                "score_bin1 strictly invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
    ]
    return {c.name: c for c in specs}


def load_real12_r5_pairs(root: Path = ROOT) -> tuple[BenchmarkPair, ...]:
    r12 = root / "benchmarks_real12_r5"
    manifest = r12 / "REAL12_R5_MANIFEST.tsv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing {manifest}; run tools/build_real12_r5.py first.")
    contracts = _contracts_by_slug()
    pairs: list[BenchmarkPair] = []
    scale_cols_map = {
        "r5h01_empyrical_sharpe": ("ret",),
        "r5h03_sktime_mase": ("y_train", "y_true", "y_pred"),
    }
    with manifest.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            slug = row["slug"]
            contract = contracts[slug]
            fam = FaultFamily(row["fault_family"])
            dom = _domain(row["domain"])
            wild_dir = r12 / slug / "wild"
            fault_dir = r12 / slug / "planted_fault"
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
                        contract,
                        script_relpath="run.py",
                        data_relpath="data.csv",
                        csv_scale_cols=scale_cols_map.get(slug, ()),
                    ),
                )
            )
    assert len(pairs) == 12, f"Expected 12 pairs, got {len(pairs)}"
    return tuple(pairs)


def run_smoke_bwrap(pairs: tuple[BenchmarkPair, ...], workers: int) -> int:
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
            card = json.loads(card_text)
        except Exception as exc:
            return label, False, time.monotonic() - ts, f"EXC: {exc}"
        bm = card.get("baseline_metrics")
        if not isinstance(bm, dict) or not bm:
            return label, False, time.monotonic() - ts, "empty baseline_metrics"
        return label, True, time.monotonic() - ts, f"startup={startup_s:.2f}s metrics={len(bm)}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_check, j) for j in jobs]
        for fut in as_completed(futs):
            label, passed, dt, info = fut.result()
            if passed:
                ok += 1
                print(f"BWRAP_OK   {label:42s} {dt:5.2f}s {info}")
            else:
                fails.append(f"{label}: {info}")
                print(f"BWRAP_FAIL {label:42s} {dt:5.2f}s {info}", file=sys.stderr)
    print(f"SMOKE_BWRAP_REAL12_R5 passed={ok}/{len(jobs)} failed={len(fails)} wall={time.monotonic()-t0:.2f}s")
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Run BlindTrial v0.9.0 on Round 5 unseen 12 real papers.")
    ap.add_argument("--smoke-bwrap", action="store_true")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--look-id", default="RP12R5")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--arms", default=",".join(DEFAULT_REAL12_R5_ARMS))
    ap.add_argument("--prompt-version", default="v1.0", choices=("v0.5", "v0.8", "v0.9", "v1.0"))
    ap.add_argument("--tag", default="sighted", choices=("blind", "sighted"))
    ap.add_argument("--sandboxed-precheck", action="store_true")
    ap.add_argument("--ledger-path", default=str(ROOT / "protocol/look_ledger.tsv"))
    ap.add_argument("--allow-post-edit-blind", action="store_true")
    args = ap.parse_args()

    pairs = load_real12_r5_pairs(ROOT)
    if args.smoke_bwrap:
        return run_smoke_bwrap(pairs, workers=args.workers)
    if not args.provider or not args.out:
        ap.error("--provider and --out are required unless --smoke-bwrap is set.")
    try:
        check_look_budget(
            Path(args.ledger_path),
            bank_name="real_papers_12_r5",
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
    rep = compare_auditors(
        pairs,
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
        bank_name="real_papers_12_r5",
        look_id=args.look_id,
        blind_vs_sighted_tag=args.tag,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(asdict(rep), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"WROTE_REAL12_R5_REPORT {out_path} wall={rep.total_wall_seconds:.1f}s "
        f"receipts={rep.opaque_broker_receipts_verified}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
