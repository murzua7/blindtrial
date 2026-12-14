#!/usr/bin/env python3
"""Purely mechanical single-shot Freeze runner for `holdout_sealed/` (`sealed_12`).

Executes frozen `src/blindtrial/` (`v0.6.0-freeze-code`) without modifying a single byte of
`src/blindtrial/` or `holdout_sealed/`. Verifies all 24 SHA-256 digests in
`protocol/sealed_holdout_manifest.tsv` both before and after running `compare_auditors`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blindtrial.auditors.client import build_model_client  # noqa: E402
from blindtrial.auditors.runner import ALL_ARMS, compare_auditors  # noqa: E402
from blindtrial.benchmark.starter import BenchmarkPair  # noqa: E402
from blindtrial.probes import TabularTargetSpec, build_contract_probes  # noqa: E402
from blindtrial.sandbox import IsolationMode  # noqa: E402
from blindtrial.semantic_faults import FaultFamily, SilentFaultCase  # noqa: E402
from blindtrial.spec import DomainKind, ExperimentContract, hash_file  # noqa: E402


def verify_sealed_manifest(root: Path) -> int:
    """Confirm every file listed in protocol/sealed_holdout_manifest.tsv matches its SHA-256."""
    manifest_path = root / "protocol" / "sealed_holdout_manifest.tsv"
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing sealed holdout manifest: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if len(rows) != 24:
        raise RuntimeError(f"Expected 24 manifest rows, found {len(rows)}")
    for row in rows:
        rel = str(row["relative_path"]).strip()
        expected = str(row["sha256"]).strip()
        path = root / rel
        if not path.is_file():
            raise RuntimeError(f"Missing sealed file: {rel}")
        actual = hash_file(path)
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch on {rel}: {actual} != {expected}")
    return len(rows)


def load_sealed_12(root: Path) -> tuple[BenchmarkPair, ...]:
    """Build BenchmarkPair descriptors for the 12 sealed pipelines (3 clean + 9 faults)."""
    hroot = root / "holdout_sealed"

    # 1. Machine Learning (1 clean + 3 faults)
    c_ml = ExperimentContract(
        name="sealed_ml_ridge",
        domain=DomainKind.MACHINE_LEARNING,
        methods_summary=(
            "Standardized two-feature linear regression (L2 penalty 1e-6) fit on split=='train' "
            "and evaluated on split=='test' using out-of-sample R^2."
        ),
        primary_metric="r2",
        is_time_series=False,
        is_scale_invariant=True,
        disambiguated_rules=(
            "Compute feature means and population stds strictly on split=='train'; apply those "
            "train stats to both train and test features (z1, z2).",
            "Solve exact 2x2 Ridge normal equations (X^T X + 1e-6 I) w = X^T (y_tr - mean(y_tr)) "
            "on standardized train features; predict test y without using test y.",
            "Output keys: r2 (out-of-sample test R^2), w0 (standardized z1 weight), "
            "w1 (standardized z2 weight).",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-6,
    )
    sp_ml = TabularTargetSpec(
        "run.py", "data.csv", target_col="y", feature_cols=("z1", "z2")
    )
    w_ml = build_contract_probes(
        c_ml,
        sp_ml,
        checked_pre_metrics=("w0", "w1"),
        include_null_probes=True,
        null_ceiling=0.30,
        include_positive_control=True,
        min_signal_floor=0.25,
        calibrated_null_guard=True,
    )

    # 2. Econometrics (1 clean + 3 faults)
    c_econ = ExperimentContract(
        name="sealed_econ_did",
        domain=DomainKind.ECONOMETRICS,
        methods_summary=(
            "Two-period balanced-panel Difference-in-Differences (DiD) estimating "
            "att = E[rev_1 - rev_0 | policy==1] - E[rev_1 - rev_0 | policy==0]."
        ),
        primary_metric="att",
        is_time_series=False,
        is_scale_invariant=False,
        disambiguated_rules=(
            "Assign each firm strictly by its policy column (1 = treated, 0 = control), "
            "never by post-period revenue.",
            "For balanced firms observed in quarters 0 and 1, compute d_i = rev(q=1) - rev(q=0) "
            "and report att = mean(d_i | policy=1) - mean(d_i | policy=0) plus n_firms.",
            "Adding a common constant shift to all quarter==1 revenues must leave att invariant.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-6,
    )
    sp_econ = TabularTargetSpec(
        "run.py",
        "data.csv",
        target_col="policy",
        feature_cols=(),
        split_col="quarter",
        holdout_value="1",
    )
    w_econ = build_contract_probes(
        c_econ,
        sp_econ,
        cluster_col="firm",
        include_null_probes=True,
        null_ceiling=0.75,
        include_positive_control=True,
        min_signal_floor=0.50,
        calibrated_null_guard=True,
    )

    # 3. Agent-Based Modeling (1 clean + 3 faults)
    c_abm = ExperimentContract(
        name="sealed_abm_transfer",
        domain=DomainKind.AGENT_BASED_MODEL,
        methods_summary=(
            "30-agent sequential double-entry cash-transfer network over discrete steps; "
            "initial total cash = 1500.0."
        ),
        primary_metric="total_volume",
        is_time_series=True,
        is_scale_invariant=False,
        disambiguated_rules=(
            "30 agents start at 50.0 cash each (total = 1500.0); every transfer deducts amt "
            "from sender and credits exact amt to receiver so final_cash == 1500.0.",
            "Step t transfer rate uses velocity at row t causally (zero look-ahead into future "
            "steps); early_volume sums transfer volume strictly for step < 3.",
            "Execution must be seed-consistent across seeds 0..4 with no special seed==0 branch.",
        ),
        leakage_tolerance=0.0,
        numeric_tolerance=1e-6,
        seed_stability_tolerance=0.25,
    )
    sp_abm = TabularTargetSpec(
        "run.py", "data.csv", target_col="velocity", feature_cols=("velocity",)
    )
    w_abm = build_contract_probes(
        c_abm,
        sp_abm,
        checked_pre_metrics=("early_volume",),
        use_future_tail_poison=True,
        include_null_probes=False,
        expected_balances=(("final_cash", 1500.0),),
        include_positive_control=True,
        min_signal_floor=50.0,
    )

    ml_clean = hroot / "sealed_ml_clean"
    econ_clean = hroot / "sealed_econ_clean"
    abm_clean = hroot / "sealed_abm_clean"

    return (
        BenchmarkPair(
            "sealed_ml_f1_leak",
            DomainKind.MACHINE_LEARNING,
            FaultFamily.DATA_LEAKAGE,
            ml_clean,
            hroot / "sealed_ml_f1_leak",
            c_ml,
            SilentFaultCase(
                "sealed_ml_f1_leak",
                FaultFamily.DATA_LEAKAGE,
                ml_clean,
                hroot / "sealed_ml_f1_leak",
                "run.py",
                "data.csv",
                "w0",
                min_metric_shift=1e-3,
            ),
            w_ml,
        ),
        BenchmarkPair(
            "sealed_ml_f2_eval",
            DomainKind.MACHINE_LEARNING,
            FaultFamily.EVALUATION_SHORTCUT,
            ml_clean,
            hroot / "sealed_ml_f2_eval",
            c_ml,
            SilentFaultCase(
                "sealed_ml_f2_eval",
                FaultFamily.EVALUATION_SHORTCUT,
                ml_clean,
                hroot / "sealed_ml_f2_eval",
                "run.py",
                "data.csv",
                "r2",
                min_metric_shift=1e-3,
            ),
            w_ml,
        ),
        BenchmarkPair(
            "sealed_ml_f3_formula",
            DomainKind.MACHINE_LEARNING,
            FaultFamily.FORMULA_OR_LAG,
            ml_clean,
            hroot / "sealed_ml_f3_formula",
            c_ml,
            SilentFaultCase(
                "sealed_ml_f3_formula",
                FaultFamily.FORMULA_OR_LAG,
                ml_clean,
                hroot / "sealed_ml_f3_formula",
                "run.py",
                "data.csv",
                "w1",
                min_metric_shift=0.1,
            ),
            w_ml,
        ),
        BenchmarkPair(
            "sealed_econ_f1_formula",
            DomainKind.ECONOMETRICS,
            FaultFamily.FORMULA_OR_LAG,
            econ_clean,
            hroot / "sealed_econ_f1_formula",
            c_econ,
            SilentFaultCase(
                "sealed_econ_f1_formula",
                FaultFamily.FORMULA_OR_LAG,
                econ_clean,
                hroot / "sealed_econ_f1_formula",
                "run.py",
                "data.csv",
                "att",
                min_metric_shift=1.0,
            ),
            w_econ,
        ),
        BenchmarkPair(
            "sealed_econ_f2_eval",
            DomainKind.ECONOMETRICS,
            FaultFamily.EVALUATION_SHORTCUT,
            econ_clean,
            hroot / "sealed_econ_f2_eval",
            c_econ,
            SilentFaultCase(
                "sealed_econ_f2_eval",
                FaultFamily.EVALUATION_SHORTCUT,
                econ_clean,
                hroot / "sealed_econ_f2_eval",
                "run.py",
                "data.csv",
                "att",
                min_metric_shift=0.1,
            ),
            w_econ,
        ),
        BenchmarkPair(
            "sealed_econ_f3_scale",
            DomainKind.ECONOMETRICS,
            FaultFamily.CONSERVATION_OR_SCALE,
            econ_clean,
            hroot / "sealed_econ_f3_scale",
            c_econ,
            SilentFaultCase(
                "sealed_econ_f3_scale",
                FaultFamily.CONSERVATION_OR_SCALE,
                econ_clean,
                hroot / "sealed_econ_f3_scale",
                "run.py",
                "data.csv",
                "att",
                min_metric_shift=0.05,
            ),
            w_econ,
        ),
        BenchmarkPair(
            "sealed_abm_f1_conserv",
            DomainKind.AGENT_BASED_MODEL,
            FaultFamily.CONSERVATION_OR_SCALE,
            abm_clean,
            hroot / "sealed_abm_f1_conserv",
            c_abm,
            SilentFaultCase(
                "sealed_abm_f1_conserv",
                FaultFamily.CONSERVATION_OR_SCALE,
                abm_clean,
                hroot / "sealed_abm_f1_conserv",
                "run.py",
                "data.csv",
                "final_cash",
                min_metric_shift=1.0,
            ),
            w_abm,
        ),
        BenchmarkPair(
            "sealed_abm_f2_leak",
            DomainKind.AGENT_BASED_MODEL,
            FaultFamily.DATA_LEAKAGE,
            abm_clean,
            hroot / "sealed_abm_f2_leak",
            c_abm,
            SilentFaultCase(
                "sealed_abm_f2_leak",
                FaultFamily.DATA_LEAKAGE,
                abm_clean,
                hroot / "sealed_abm_f2_leak",
                "run.py",
                "data.csv",
                "early_volume",
                min_metric_shift=1.0,
            ),
            w_abm,
        ),
        BenchmarkPair(
            "sealed_abm_f3_seed",
            DomainKind.AGENT_BASED_MODEL,
            FaultFamily.EVALUATION_SHORTCUT,
            abm_clean,
            hroot / "sealed_abm_f3_seed",
            c_abm,
            SilentFaultCase(
                "sealed_abm_f3_seed",
                FaultFamily.EVALUATION_SHORTCUT,
                abm_clean,
                hroot / "sealed_abm_f3_seed",
                "run.py",
                "data.csv",
                "total_volume",
                min_metric_shift=10.0,
            ),
            w_abm,
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute single-shot Freeze on sealed_12.")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--look-id", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--arms", default=",".join(ALL_ARMS))
    parser.add_argument("--allow-subprocess-clean", action="store_true")
    args = parser.parse_args()

    n_verified = verify_sealed_manifest(ROOT)
    print(f"SEALED_MANIFEST_PRE_CHECK OK ({n_verified} files verified)", file=sys.stderr)

    arms = tuple(a.strip() for a in str(args.arms).split(",") if a.strip())
    needs_client = any(a != "H03_probes" for a in arms)
    client = (
        build_model_client(args.provider, model=args.model, timeout_seconds=args.timeout)
        if needs_client
        else None
    )
    preferred = IsolationMode.SUBPROCESS_CLEAN if args.allow_subprocess_clean else None
    strict = not args.allow_subprocess_clean

    pairs = load_sealed_12(ROOT)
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
        pass_h03_context_to_h08=True,
        h08_min_probes_before_stop=2,
        h08_min_distinct_classes_before_stop=2,
        h10_min_probes_before_stop=1,
        fail_loud_on_zero_valid_probes=True,
        calibrated_null_guard=True,
        check_witness_discriminability=True,
        prompt_version="v0.5",
        provider_label=str(args.provider) if needs_client else "none",
        model_label=(
            str(args.model or f"{args.provider}-default") if needs_client else "deterministic"
        ),
        bank_name="sealed_12",
        look_id=args.look_id,
        blind_vs_sighted_tag="blind",
    )

    n_post = verify_sealed_manifest(ROOT)
    print(f"SEALED_MANIFEST_POST_CHECK OK ({n_post} files unchanged)", file=sys.stderr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"WROTE_FREEZE_REPORT {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
