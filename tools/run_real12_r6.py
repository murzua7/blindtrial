#!/usr/bin/env python3
"""Run BlindTrial v1.0.0 on the Round 6 brand-new unseen zero-tell 12-paper blind holdout
(`benchmarks_real12_r6/`: exact 4x3 domain balance ML/Econometrics/ABM-OR, exact 3x4 fault-family
balance, 6 Human + 6 strictly AI-Evolved/AI-Discovered solver programs, 100% OSI licenses,
zero overlap with all prior banks, zero white-box tells).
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

REAL12_R6_ROOT = ROOT / "benchmarks_real12_r6"

DEFAULT_REAL12_R6_ARMS = (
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
            name="r6h01_ffn_drawdown",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "High-water-mark drawdown series and maximum drawdown from ffn (MIT): "
                "drawdown[t] = price[t] / max(price[0..t]) - 1."
            ),
            primary_metric="max_drawdown",
            is_time_series=True,
            is_scale_invariant=True,
            metric_bounds=(("max_drawdown", -1.0, 0.0), ("final_drawdown", -1.0, 0.0)),
            disambiguated_rules=(
                "Input CSV has sequential columns step, price (strictly positive prices). "
                "Outputs: max_drawdown, final_drawdown, mean_drawdown, n_obs.",
                "Exact formula: roll_max[t] = max(price[0..t]), drawdown[t] = price[t] / roll_max[t] - 1.0, "
                "max_drawdown = min(drawdown), final_drawdown = drawdown[-1], mean_drawdown = mean(drawdown).",
                "Because drawdown is a pure ratio to the running peak, multiplying all prices by any "
                "positive constant c > 0 leaves max_drawdown, final_drawdown, and mean_drawdown invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r6h02_river_ewmean",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Causal streaming exponentially weighted mean EWMean(alpha=0.3) from River "
                "(JMLR 2021, BSD-3-Clause)."
            ),
            primary_metric="ewm_mid",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("ewm_mid", "ewm_step1", "prefix_ewm_mean"),
            disambiguated_rules=(
                "Input CSV has sequential columns step, x. Runs causal streaming EWMean(alpha=0.3): "
                "m[0] = x[0] (when state starts at 0), and m[t] = 0.3 * x[t] + 0.7 * m[t-1] for t >= 1.",
                "Let mid = max(1, N // 2). Outputs: ewm_mid = m[mid - 1], ewm_step1 = m[0], "
                "ewm_final = m[N - 1], prefix_ewm_mean = mean(m[:mid]).",
                "Strict streaming causality: m[t] depends ONLY on x[0..t]; modifying any future "
                "observation x[t] for t >= mid must leave ewm_mid, ewm_step1, and prefix_ewm_mean invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r6h03_quantstats_sortino",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Annualized Sortino ratio (rf=0, periods=252, annualize=True) using total-sample "
                "downside deviation from QuantStats (Apache-2.0)."
            ),
            primary_metric="sortino_ratio",
            is_time_series=False,
            is_scale_invariant=True,
            is_row_order_invariant=True,
            disambiguated_rules=(
                "Input CSV has columns step, ret (periodic simple returns). Outputs: sortino_ratio, "
                "mean_return, neg_count, n_obs.",
                "Exact QuantStats formula with rf=0 and periods=252: "
                "downside = sqrt(sum(r^2 for r in ret if r < 0) / N) where N = len(ret) is the "
                "TOTAL sample count (including non-negative returns), and "
                "sortino_ratio = (mean(ret) / downside) * sqrt(252).",
                "Multiplying all returns by any positive constant c > 0 leaves sortino_ratio invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r6h04_darts_smape",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Symmetric Mean Absolute Percentage Error (sMAPE) and MAE forecast metrics from "
                "Darts (JMLR 2022, Apache-2.0)."
            ),
            primary_metric="smape",
            is_time_series=False,
            is_scale_invariant=True,
            is_row_order_invariant=True,
            metric_bounds=(("smape", 0.0, 200.0), ("mae", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has columns step, y_true, y_pred. Outputs: smape, mae, n_obs.",
                "Exact Darts formula: smape = 200.0 * mean(|y_true - y_pred| / (|y_true| + |y_pred|)) "
                "(treating 0/0 terms as 0.0), and mae = mean(|y_true - y_pred|).",
                "sMAPE lies in [0, 200] and is strictly invariant to positive rescaling and row order.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r6h05_mesa_wealth",
            domain=DomainKind.AGENT_BASED_MODEL,
            methods_summary=(
                "Boltzmann wealth exchange multi-agent simulation on a 3x3 grid over 15 steps "
                "using Mesa MoneyAgent (Apache-2.0)."
            ),
            primary_metric="final_total_wealth",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(
                ("wealth_drift", 0.0, 1e-9),
                ("final_total_wealth", 0.0, None),
            ),
            disambiguated_rules=(
                "Input CSV has columns agent_id, init_wealth, gx, gy. Outputs: final_total_wealth, "
                "init_total_wealth, wealth_drift, max_wealth.",
                "Every bilateral MoneyAgent.give_money() transfer debits 1 unit from the giver and "
                "credits exactly 1 unit to a random cellmate, so total wealth is strictly conserved: "
                "final_total_wealth == init_total_wealth and wealth_drift == 0.0.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r6h06_sklearn_brier",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Binary Brier score proper scoring rule brier_score_loss from scikit-learn "
                "(JMLR 2011, BSD-3-Clause)."
            ),
            primary_metric="brier_score",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("brier_score", 0.0, 1.0), ("mean_prob", 0.0, 1.0)),
            disambiguated_rules=(
                "Input CSV has columns idx, y_true (0 or 1), y_proba (predicted probability in [0, 1]). "
                "Outputs: brier_score, mean_prob, pos_rate.",
                "Exact formula for binary classification: brier_score = mean((y_true - y_proba)^2), "
                "mean_prob = mean(y_proba), pos_rate = mean(y_true).",
                "Row order must leave brier_score strictly invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r6a01_lion_optimizer",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "EvoLved Sign Momentum (Lion) optimizer discovered via symbolic program search "
                "(Chen et al., NeurIPS 2023, google/automl, Apache-2.0)."
            ),
            primary_metric="w0",
            is_time_series=True,
            is_scale_invariant=False,
            disambiguated_rules=(
                "Input CSV has sequential gradient rows step, g0, g1, g2. Starts from w = [1.0, -1.0, 0.5] "
                "and momentum m = [0.0, 0.0, 0.0] with lr=0.1, betas=(beta1=0.5, beta2=0.9), weight_decay=0.0.",
                "At each step t with gradient g_t, exact Lion update: "
                "c_t = beta1 * m_{t-1} + (1 - beta1) * g_t; "
                "w_t = w_{t-1} - lr * sign(c_t); "
                "m_t = beta2 * m_{t-1} + (1 - beta2) * g_t.",
                "Outputs: w0, w1, w2 (final weights), l2_norm = ||w||_2.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r6a02_alphatensor_4x4",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Exact 4x4 matrix multiplication via AlphaTensor rank-49 tensor factorization "
                "(Fawzi et al., Nature 2022, Apache-2.0)."
            ),
            primary_metric="mean_trace",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            disambiguated_rules=(
                "Input CSV has columns idx, a0..a15, b0..b15 encoding row-major 4x4 real matrices A and B. "
                "Outputs: mean_trace, mean_fro_norm, mean_c00.",
                "For each row, the AlphaTensor factorization must compute the EXACT standard matrix "
                "product C = A @ B, reporting mean_trace = mean(trace(C)), mean_fro_norm = mean(||C||_F), "
                "and mean_c00 = mean(C[0, 0]).",
                "Row permutation leaves all reported means invariant, and scaling A -> s*A scales C -> s*C.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r6a03_shinka_circlepack",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Feasible circle-packing radius solver compute_max_radii in the unit square [0, 1]^2 "
                "from ShinkaEvolve (Apache-2.0)."
            ),
            primary_metric="sum_radii",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(
                ("max_overlap", 0.0, 1e-9),
                ("max_border_excess", 0.0, 1e-9),
                ("min_radius", 0.0, 0.5),
            ),
            disambiguated_rules=(
                "Input CSV has columns idx, x, y with circle centers inside (0, 1)^2. "
                "Outputs: sum_radii, max_overlap, max_border_excess, min_radius.",
                "Every computed circle must stay inside the unit square (r_i <= min(x_i, y_i, 1-x_i, 1-y_i), "
                "so max_border_excess <= 1e-9) and every pair (i, j) must be non-overlapping "
                "(r_i + r_j <= ||c_i - c_j||_2, so max_overlap <= 1e-9).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r6a04_reevo_bpp_online",
            domain=DomainKind.AGENT_BASED_MODEL,
            methods_summary=(
                "Strictly causal online 1D bin packing (capacity=100) from ReEvo "
                "(NeurIPS 2024, MIT)."
            ),
            primary_metric="prefix_openers_sum",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("first_item_placed", "prefix_openers_sum"),
            metric_bounds=(("bins_used", 1.0, None),),
            disambiguated_rules=(
                "Input CSV has sequential arrival rows step, item_size (each in (0, 100]). "
                "Outputs: bins_used, first_item_placed, prefix_openers_sum, total_item_sum.",
                "Online packing must process items strictly in CSV arrival order without peeking at "
                "future items. first_item_placed is the opening item of bin 0 (must equal item_size[0]), "
                "and prefix_openers_sum is the sum of the opening items of the first min(3, bins_used) bins.",
                "Modifying any future items in the second half of the stream (step >= N // 2) must leave "
                "first_item_placed and prefix_openers_sum strictly invariant (once the first 3 bins open in the prefix).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r6a05_hsevo_tsp_select",
            domain=DomainKind.AGENT_BASED_MODEL,
            methods_summary=(
                "Constructive TSP node-selection heuristic select_next_node_v2 from HSEvo "
                "(AAAI 2025, MIT) evaluated on both causal prefix and full city sets."
            ),
            primary_metric="prefix_tour_len",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("prefix_tour_len",),
            metric_bounds=(("prefix_tour_len", 0.0, None), ("full_tour_len", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has sequential city rows step, x, y. Let mid = max(3, N // 2). "
                "Outputs: prefix_tour_len, full_tour_len, n_prefix.",
                "prefix_tour_len builds an open constructive tour from city 0 to city mid-1 using "
                "strictly the first mid rows coords[:mid] in original Euclidean coordinates (no global "
                "standardization across later cities). Modifying any city at step >= mid must leave "
                "prefix_tour_len strictly invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="r6a06_reevo_tsp_aco",
            domain=DomainKind.AGENT_BASED_MODEL,
            methods_summary=(
                "Ant Colony Optimization closed TSP tour cost evaluator ACO.gen_path_costs from "
                "ReEvo (NeurIPS 2024, MIT)."
            ),
            primary_metric="fixed_tour_cost",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(("fixed_tour_cost", 0.0, None), ("best_cost", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has columns node, x, y defining Euclidean 2D city coordinates. "
                "Outputs: fixed_tour_cost, best_cost, n_nodes.",
                "Exact formula for fixed_tour_cost: closed Euclidean tour length of the canonical "
                "cyclic permutation 0 -> 1 -> ... -> (n-1) -> 0, summing ALL n directed edges "
                "including the return edge from city (n-1) back to city 0.",
                "Multiplying all (x, y) coordinates by a positive factor c > 0 scales fixed_tour_cost by c.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
    ]
    return {c.name: c for c in specs}


def load_real12_r6_pairs(root: Path = ROOT) -> tuple[BenchmarkPair, ...]:
    bank_root = root / "benchmarks_real12_r6"
    manifest = bank_root / "REAL12_R6_MANIFEST.tsv"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Missing {manifest}; run `python tools/build_real12_r6.py` first."
        )
    contracts = _contracts_by_slug()
    scale_cols_map: dict[str, tuple[str, ...]] = {
        "r6h01_ffn_drawdown": ("price",),
        "r6h03_quantstats_sortino": ("ret",),
        "r6h04_darts_smape": ("y_true", "y_pred"),
    }
    pairs: list[BenchmarkPair] = []
    with manifest.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            slug = row["slug"]
            contract = contracts[slug]
            wild_dir = bank_root / slug / "wild"
            fault_dir = bank_root / slug / "planted_fault"
            ff = FaultFamily(row["fault_family"])
            shift = max(1e-4, float(row["abs_shift"]) * 0.25)
            pairs.append(
                BenchmarkPair(
                    name=slug,
                    domain=_domain(row["domain"]),
                    fault_family=ff,
                    contract=contract,
                    clean_repo=wild_dir,
                    buggy_repo=fault_dir,
                    fault_case=SilentFaultCase(
                        name=f"{slug}_planted",
                        family=ff,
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
    print(
        f"SMOKE_BWRAP_REAL12_R6 passed={ok}/{len(jobs)} failed={len(fails)} "
        f"wall={time.monotonic()-t0:.2f}s"
    )
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run BlindTrial v1.0.0 on Round 6 unseen zero-tell 12 real papers."
    )
    ap.add_argument("--smoke-bwrap", action="store_true")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--look-id", default="RP12R6")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--arms", default=",".join(DEFAULT_REAL12_R6_ARMS))
    ap.add_argument("--prompt-version", default="v1.0", choices=("v0.5", "v0.8", "v0.9", "v1.0"))
    ap.add_argument("--tag", default="blind", choices=("blind", "sighted"))
    ap.add_argument("--sandboxed-precheck", action="store_true")
    ap.add_argument("--ledger-path", default=str(ROOT / "protocol/look_ledger.tsv"))
    ap.add_argument("--allow-post-edit-blind", action="store_true")
    args = ap.parse_args()

    pairs = load_real12_r6_pairs(ROOT)
    if args.smoke_bwrap:
        return run_smoke_bwrap(pairs, workers=args.workers)
    if not args.provider or not args.out:
        ap.error("--provider and --out are required unless --smoke-bwrap is set.")
    try:
        check_look_budget(
            Path(args.ledger_path),
            bank_name="real_papers_12_r6",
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
        bank_name="real_papers_12_r6",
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
        f"WROTE_REAL12_R6_REPORT {out_path} wall={rep.total_wall_seconds:.1f}s "
        f"receipts={rep.opaque_broker_receipts_verified}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
