#!/usr/bin/env python3
"""Run BlindTrial v0.8.0 truly BLIND on the 12 brand-new unseen real open-licensed GitHub papers
(`benchmarks_real12_blind/`: 6 Human + 6 AI from 4 independent AI-discovery repos, 3x4 balanced).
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

REAL12_ROOT = ROOT / "benchmarks_real12_blind"

DEFAULT_REAL12_ARMS = (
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
            name="bh01_guo_ece",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Expected Calibration Error (_ECELoss, 10 equal-width bins) from On Calibration of "
                "Modern Neural Networks (Guo et al., ICML 2017, MIT)."
            ),
            primary_metric="ece",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("ece", 0.0, 1.0), ("accuracy", 0.0, 1.0), ("mean_confidence", 0.0, 1.0)),
            disambiguated_rules=(
                "Input CSV has columns logit0, logit1, logit2, label (integer in {0, 1, 2}). "
                "Outputs: ece, accuracy, mean_confidence, n_samples.",
                "Computes softmax confidences c_i = max_k p_{i,k} and binary correctness a_i across "
                "10 bins (0, 0.1], ..., (0.9, 1.0]: ECE = sum_b (n_b / N) * |mean(c_b) - mean(a_b)|.",
                "ECE lies in [0, 1], equals 0 when every non-empty bin has exact calibration "
                "mean(c_b) == mean(a_b), and equals the weighted sum of bin calibration gaps.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-4,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="bh02_agarwal_rliable",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Aggregate RL evaluation estimators (IQM, mean, median, optimality gap) from "
                "rliable (Agarwal et al., NeurIPS 2021, Apache-2.0)."
            ),
            primary_metric="iqm",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            disambiguated_rules=(
                "Input CSV has columns run_id, task0, task1, task2, task3 giving a (num_runs x 4) "
                "score matrix. Outputs: iqm, mean, median, optimality_gap.",
                "IQM is the 25% two-sided trimmed mean over all flattened entries of the score matrix "
                "(discarding the bottom 25% and top 25% of entries before averaging the middle 50%).",
                "For every score matrix, iqm equals the arithmetic mean of the middle 50% of "
                "sorted entries, mean equals the arithmetic mean of per-task run means, median "
                "equals the median of per-task run means, and optimality_gap equals "
                "mean(max(0, 1 - scores)).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="bh03_quantecon_gini",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "Gini inequality coefficient and Lorenz curve from QuantEcon.py "
                "(Sargent & Stachurski, MIT)."
            ),
            primary_metric="gini",
            is_time_series=False,
            is_scale_invariant=True,
            is_row_order_invariant=True,
            metric_bounds=(("gini", 0.0, 1.0), ("lorenz_start", 0.0, 0.0), ("lorenz_end", 1.0, 1.0)),
            disambiguated_rules=(
                "Input CSV has positive column income. Outputs: gini, lorenz_start, lorenz_mid, "
                "lorenz_end.",
                "Exact Gini formula on sorted y_(1) <= ... <= y_(n): "
                "G = (2 * sum_{i=1}^n i * y_(i)) / (n * sum_i y_(i)) - (n + 1) / n.",
                "Gini is strictly scale-invariant (multiplying all incomes by c > 0 leaves gini "
                "unchanged), lies in [0, 1), equals 0 when all incomes are equal, and lorenz_start==0, "
                "lorenz_end==1.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-6,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="bh04_labbe_kalman",
            domain=DomainKind.ECONOMETRICS,
            methods_summary=(
                "1D causal linear-Gaussian Kalman filter recursion (predict then update) from "
                "FilterPy (Labbe, MIT)."
            ),
            primary_metric="early_x_mean",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("early_x_mean", "step0_x"),
            disambiguated_rules=(
                "Input CSV has sequential columns step, z. Runs 1D Kalman filter with x0=0, P0=1, "
                "F=1, Q=0.2, H=1, R=0.5 (predict then update at each step). Outputs: early_x_mean "
                "(mean of filtered x[:k] for k=max(1, min(4, n//2))), step0_x, final_x, final_var.",
                "Strict filtering causality: filtered state estimates at steps 0..k-1 (step0_x and "
                "early_x_mean) may depend ONLY on observations z[0..k-1]; modifying any future "
                "measurement z[t] for t >= k must leave early_x_mean and step0_x bit-identical.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-6,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="bh05_karpathy_micrograd",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Scalar reverse-mode automatic differentiation Value engine from micrograd "
                "(Karpathy, MIT)."
            ),
            primary_metric="mean_dx",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            disambiguated_rules=(
                "Input CSV has columns x, w. For each row evaluates f(x, w) = x^3 + 2 * x * w "
                "and runs reverse-mode backward(). Outputs: mean_val, first_val, mean_dx, first_dx, mean_dw.",
                "Exact calculus identities: df/dx = 3 * x^2 + 2 * w and df/dw = 2 * x for every row, "
                "so mean_dx == mean(3*x^2 + 2*w), first_dx == 3*x0^2 + 2*w0, and mean_dw == mean(2*x).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-6,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="bh06_deepmind_optax_huber",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Huber regression loss (delta=1.0 and delta=2.0) and squared error from DeepMind "
                "Optax (Apache-2.0)."
            ),
            primary_metric="mean_huber_d2",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(
                ("mean_huber_d1", 0.0, None),
                ("mean_huber_d2", 0.0, None),
                ("mean_sq_error", 0.0, None),
            ),
            disambiguated_rules=(
                "Input CSV has columns pred, target. Outputs: mean_huber_d1, mean_huber_d2, "
                "first_huber_d2, last_huber_d2, mean_sq_error.",
                "Exact Huber formula for residual e = pred - target and threshold delta > 0: "
                "L_delta(e) = 0.5 * e^2 if |e| <= delta, else 0.5 * delta^2 + delta * (|e| - delta).",
                "Huber loss is continuously differentiable across |e| = delta (value 0.5*delta^2 "
                "and slope delta), and squared_error equals e^2.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=45.0,
        ),
        ExperimentContract(
            name="ba01_openevolve_psd",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "AI-evolved positive semidefinite (PSD) cone projection X = V diag(max(lambda, 0)) V^T "
                "from OpenEvolve AlgoTune (Apache-2.0)."
            ),
            primary_metric="min_proj_eigval",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("min_proj_eigval", -1e-6, None), ("mean_frob_dist", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has columns a00, a01, a02, a11, a12, a22 specifying symmetric 3x3 matrices A. "
                "Outputs: min_proj_eigval, mean_proj_trace, mean_frob_dist, first_x00.",
                "Exact PSD cone projection: for any symmetric matrix A, projected X must have all "
                "eigenvalues >= 0 (min_proj_eigval >= -1e-6), trace(X) == sum(max(eig(A), 0)), and "
                "if A is already PSD then X == A (mean_frob_dist == 0).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="ba02_openevolve_fftconv",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "AI-evolved linear 1D FFT convolution (mode='full', length len(x) + len(h) - 1) "
                "from OpenEvolve AlgoTune (Apache-2.0)."
            ),
            primary_metric="y0",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("y0", "y1", "prefix_sum"),
            disambiguated_rules=(
                "Input CSV has columns t, x, h forming two length-N signals. Computes exact full linear "
                "convolution y[k] = sum_{j=0}^k x[j] * h[k - j] of length 2*N - 1. "
                "Outputs: y0, y1, prefix_sum (sum of y[:4]), total_sum, conv_len.",
                "Strict linear convolution causality (zero circular wrap-around): y0 == x[0] * h[0] "
                "and prefix_sum == sum(y[:4]) depend ONLY on x[:4] and h[:4]; modifying late samples "
                "x[t] or h[t] for t >= 4 must leave y0, y1, and prefix_sum strictly invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="ba03_llm4ad_circle_lp",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "AI-discovered primal simplex LP solver maximizing sum of non-overlapping circle radii "
                "inside [0, 1]^2 from LLM4AD_Next (BSD-3-Clause)."
            ),
            primary_metric="sum_radii",
            is_time_series=False,
            is_scale_invariant=False,
            is_row_order_invariant=True,
            metric_bounds=(("sum_radii", 0.0, None), ("min_radius", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has columns x, y in (0, 1) giving N circle centers. Solves max sum_i r_i "
                "subject to r_i >= 0, r_i <= min(x_i, 1-x_i, y_i, 1-y_i), and r_i + r_j <= ||c_i - c_j|| "
                "for all i < j. Outputs: sum_radii, first_radius, max_radius, min_radius.",
                "Every returned radius satisfies box containment and pairwise non-overlap "
                "r_i + r_j <= ||c_i - c_j|| for all i != j, and sum_radii == sum_i r_i.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="ba04_codeevolve_c1",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "First autocorrelation inequality constant C1 = 2 * n * max(a * a) / (sum(a))^2 "
                "from CodeEvolve / AlphaEvolve (Apache-2.0)."
            ),
            primary_metric="c1",
            is_time_series=False,
            is_scale_invariant=True,
            metric_bounds=(("c1", 0.0, None),),
            disambiguated_rules=(
                "Input CSV has positive column a (values clipped to [0, 1000] with sum >= 0.01). "
                "Outputs: c1, seq_length, density, conv_concentration.",
                "Exact scale-invariant definition: with discrete autoconvolution b = convolve(a, a), "
                "c1 = 2 * n * max(b) / (sum(a)^2). Multiplying every entry a_i by a moderate positive "
                "constant c (such as c = 2.0 or 5.0 staying below 1000) must leave c1 strictly invariant.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="ba05_codeevolve_bponline",
            domain=DomainKind.AGENT_BASED_MODEL,
            methods_summary=(
                "Online bin packing stream evaluator (capacity=100, best-fit priority heuristic) "
                "from CodeEvolve / EoH (Apache-2.0)."
            ),
            primary_metric="first_bin_first_item",
            is_time_series=True,
            is_scale_invariant=False,
            prefix_invariant_metrics=("first_bin_first_item",),
            disambiguated_rules=(
                "Input CSV has sequential columns step, item_size (positive integers <= 100). "
                "Processes items strictly online in arrival order into bins of capacity 100. "
                "Outputs: n_bins_used, first_bin_first_item, first_bin_load, total_packed_mass.",
                "Strict online arrival causality: the very first arriving item items[0] opens bin 0, "
                "so first_bin_first_item MUST always equal items[0] regardless of any larger items "
                "arriving later in the stream (modifying future arrivals items[1:] must never replace "
                "first_bin_first_item), and total_packed_mass == sum(items).",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-6,
            timeout_seconds=30.0,
        ),
        ExperimentContract(
            name="ba06_thetaevolve_c2",
            domain=DomainKind.MACHINE_LEARNING,
            methods_summary=(
                "Piecewise-linear L2 norm squared ||f*f||_2^2 and analytic gradient w.r.t. "
                "autoconvolution from ThetaEvolve (Apache-2.0)."
            ),
            primary_metric="grad_conv_0",
            is_time_series=False,
            is_scale_invariant=False,
            metric_bounds=(("l2_sq", 0.0, None), ("c2", 0.0, None)),
            disambiguated_rules=(
                "Input CSV has positive column f. Computes b = convolve(f, f, mode='full') of length M, "
                "pads y = [0, b, 0] with dx = 1/(M+1), evaluates l2_sq = (dx/3)*sum(y_i^2 + y_i*y_{i+1} + "
                "y_{i+1}^2) and exact analytic gradient grad_conv[j] = d(l2_sq)/d(b[j]). "
                "Outputs: l2_sq, grad_conv_0, grad_conv_mid, c2.",
                "Exact gradient identity: grad_conv[0] = (dx / 3) * (4 * b[0] + b[1]) and "
                "grad_conv[j] = (dx / 3) * (4 * b[j] + b[j-1] + b[j+1]) for interior j, matching "
                "centered finite differences of l2_sq with respect to b.",
            ),
            leakage_tolerance=0.0,
            numeric_tolerance=1e-5,
            timeout_seconds=30.0,
        ),
    ]
    return {c.name: c for c in specs}


def load_real12_pairs(root: Path = ROOT) -> tuple[BenchmarkPair, ...]:
    r12 = root / "benchmarks_real12_blind"
    manifest = r12 / "REAL12_MANIFEST.tsv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing {manifest}; run tools/build_real12_blind.py first.")
    contracts = _contracts_by_slug()
    pairs: list[BenchmarkPair] = []
    scale_cols_map = {"bh03_quantecon_gini": ("income",), "ba04_codeevolve_c1": ("a",)}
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
                print(f"BWRAP_OK   {label:40s} {dt:5.2f}s {info}")
            else:
                fails.append(f"{label}: {info}")
                print(f"BWRAP_FAIL {label:40s} {dt:5.2f}s {info}", file=sys.stderr)
    print(f"SMOKE_BWRAP_REAL12 passed={ok}/{len(jobs)} failed={len(fails)} wall={time.monotonic()-t0:.2f}s")
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Run BlindTrial v0.8.0 BLIND on 12 unseen real papers.")
    ap.add_argument("--smoke-bwrap", action="store_true")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--look-id", default="RP12B")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--arms", default=",".join(DEFAULT_REAL12_ARMS))
    ap.add_argument("--prompt-version", default="v1.0", choices=("v0.5", "v0.8", "v0.9", "v1.0"))
    ap.add_argument("--tag", default="sighted", choices=("blind", "sighted"))
    ap.add_argument(
        "--sandboxed-precheck",
        action="store_true",
        help="Run silent-fault pre-check inside isolated containers (zero host repo execution).",
    )
    ap.add_argument("--ledger-path", default=str(ROOT / "protocol/look_ledger.tsv"))
    ap.add_argument("--allow-post-edit-blind", action="store_true")
    args = ap.parse_args()

    pairs = load_real12_pairs(ROOT)
    if args.smoke_bwrap:
        return run_smoke_bwrap(pairs, workers=args.workers)
    if not args.provider or not args.out:
        ap.error("--provider and --out are required unless --smoke-bwrap is set.")
    try:
        check_look_budget(
            Path(args.ledger_path),
            bank_name="real_papers_12_blind",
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
        bank_name="real_papers_12_blind",
        look_id=args.look_id,
        blind_vs_sighted_tag=args.tag,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(asdict(rep), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"WROTE_REAL12_REPORT {out_path} wall={rep.total_wall_seconds:.1f}s receipts={rep.opaque_broker_receipts_verified}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
