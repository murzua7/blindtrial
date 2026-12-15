"""Command-line entry point for blindtrial (strict nonzero exit on failure or conviction)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from blindtrial.auditors.client import ModelClient, build_model_client
from blindtrial.auditors.runner import ALL_ARMS, DEFAULT_ROUND0_ARMS, compare_auditors
from blindtrial.benchmark.checking import materialize_checking_18
from blindtrial.benchmark.starter import BenchmarkPair, materialize_starter_benchmark
from blindtrial.sandbox import (
    CONVICT_EXIT_CODE,
    DEFAULT_DOCKER_IMAGE,
    IsolationMode,
    verify_witness,
)
from blindtrial.semantic_faults import calibrate_auditor
from blindtrial.spec import FailureClass, VerdictStatus, WitnessScript

MAX_CHECKING_LOOKS_PER_ROUND = 2
MAX_CHECKING_LOOKS_TOTAL = 8


def _positive_finite_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected positive finite number, got {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"Expected positive finite number, got {raw!r}")
    return val


def _non_negative_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer >= 0, got {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"Expected integer >= 0, got {raw!r}")
    return val


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer >= 1, got {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"Expected integer >= 1, got {raw!r}")
    return val


def check_look_budget(
    ledger_path: Path,
    *,
    bank_name: str,
    round_name: str,
    look_id: str,
    tag: str = "sighted",
    allow_post_edit_blind: bool = False,
) -> None:
    """Enforce RMI look-budget caps, sealed single-shot lock, and blind/sighted tag discipline."""
    bank_key = bank_name.strip().lower()
    if bank_key == "building_6":
        return
    clean_look_id = look_id.strip()
    if bank_key == "checking_18" and not clean_look_id:
        raise ValueError(
            "Checking bank runs with --enforce-look-budget require non-empty --look-id"
        )
    if not ledger_path.is_file():
        if bank_key == "checking_18":
            raise ValueError(f"Look ledger not found at {ledger_path}")
        return
    with ledger_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    existing_ids = {str(r.get("look_id", "")).strip() for r in rows}
    if clean_look_id and clean_look_id in existing_ids:
        raise ValueError(f"Duplicate look_id {clean_look_id!r} already recorded in {ledger_path}")
    bank_rows = [r for r in rows if str(r.get("bank", "")).strip().lower() == bank_key]
    if bank_key == "sealed_12" and bank_rows:
        raise ValueError(
            f"Refusing repeat look on single-shot locked bank 'sealed_12' "
            f"({len(bank_rows)} prior look(s) already recorded in {ledger_path})"
        )
    if bank_key == "checking_18":
        if len(bank_rows) >= MAX_CHECKING_LOOKS_TOTAL:
            raise ValueError(
                f"Total checking look cap ({MAX_CHECKING_LOOKS_TOTAL}) reached "
                f"({len(bank_rows)} spent)"
            )
    if tag.strip().lower() == "blind" and len(bank_rows) >= 1 and not allow_post_edit_blind:
        raise ValueError(
            f"Refusing --tag blind after {len(bank_rows)} prior {bank_name} look(s) in "
            f"{ledger_path}; pass --tag sighted (or explicit --allow-post-edit-blind)"
        )
    if bank_key == "checking_18" and round_name.strip():
        rnd_cnt = sum(
            1 for r in bank_rows if str(r.get("round", "")).strip() == round_name.strip()
        )
        if rnd_cnt >= MAX_CHECKING_LOOKS_PER_ROUND:
            raise ValueError(
                f"Per-round checking look cap ({MAX_CHECKING_LOOKS_PER_ROUND}) reached for "
                f"{round_name!r} ({rnd_cnt} spent)"
            )


def _audit_repo_with_pair(
    repo_dir: Path,
    pair: BenchmarkPair,
    *,
    preferred_backend: IsolationMode | None,
    strict_isolation: bool,
) -> VerdictStatus:
    for witness in pair.witnesses:
        verdict = verify_witness(
            repo_dir,
            witness,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            timeout_seconds=pair.contract.timeout_seconds,
        )
        if verdict.status != VerdictStatus.PASS:
            return verdict.status
    return VerdictStatus.PASS


def _cmd_demo(args: argparse.Namespace) -> int:
    preferred = IsolationMode.SUBPROCESS_CLEAN if args.allow_subprocess_clean else None
    strict = not args.allow_subprocess_clean

    with tempfile.TemporaryDirectory(prefix="blindtrial_demo_") as td:
        pairs = materialize_starter_benchmark(Path(td), calibrated_null_guard=True)
        pair_by_repo: dict[Path, BenchmarkPair] = {}
        for p in pairs:
            pair_by_repo[p.clean_repo] = p
            pair_by_repo[p.buggy_repo] = p

        report = calibrate_auditor(
            auditor_name="blindtrial_starter_deterministic",
            auditor_fn=lambda r: _audit_repo_with_pair(
                r,
                pair_by_repo[r],
                preferred_backend=preferred,
                strict_isolation=strict,
            ),
            fault_cases=tuple(p.fault_case for p in pairs),
            clean_repos=tuple(p.clean_repo for p in pairs),
        )
        print(json.dumps(asdict(report), indent=2, sort_keys=True, allow_nan=False))
        ok = (report.killed == report.total_faults) and (report.clean_false_positives == 0)
        return 0 if ok else 1


def _cmd_verify_witness(args: argparse.Namespace) -> int:
    preferred = IsolationMode.SUBPROCESS_CLEAN if args.allow_subprocess_clean else None
    strict = not args.allow_subprocess_clean
    repo_path = Path(args.repo)
    witness_path = Path(args.witness)
    if not repo_path.is_dir():
        raise SystemExit(f"Target repository directory not found: {repo_path}")
    if not witness_path.is_file():
        raise SystemExit(f"Witness script file not found: {witness_path}")
    witness = WitnessScript(
        name=witness_path.stem,
        failure_class=FailureClass(args.failure_class),
        description=f"Standalone witness loaded from {witness_path.name}",
        code=witness_path.read_text(encoding="utf-8"),
    )
    verdict = verify_witness(
        repo_path,
        witness,
        preferred_backend=preferred,
        strict_isolation=strict,
        timeout_seconds=args.timeout,
        parallel_double_replay=args.parallel_double_replay,
        require_target_execution=args.require_target_execution,
        opaque_target=args.opaque_target,
        docker_image=args.docker_image,
        require_digest_pin=args.require_digest_pin,
    )
    print(json.dumps(asdict(verdict), indent=2, sort_keys=True, allow_nan=False))
    if verdict.status == VerdictStatus.PASS:
        return 0
    if verdict.status == VerdictStatus.CONVICT:
        return CONVICT_EXIT_CODE
    return 1


def _cmd_compare(args: argparse.Namespace) -> int:
    preferred = IsolationMode.SUBPROCESS_CLEAN if args.allow_subprocess_clean else None
    strict = not args.allow_subprocess_clean
    arms = tuple(a.strip() for a in str(args.arms).split(",") if a.strip())
    if not arms:
        raise SystemExit("--arms must specify at least one auditor arm")
    unknown = [a for a in arms if a not in ALL_ARMS]
    if unknown:
        raise SystemExit(f"Unknown auditor arm(s): {unknown}; allowed: {list(ALL_ARMS)}")

    if args.enforce_look_budget:
        default_ledger = Path(__file__).resolve().parents[2] / "protocol" / "look_ledger.tsv"
        ledger_p = Path(args.ledger_path) if args.ledger_path else default_ledger
        try:
            check_look_budget(
                ledger_p,
                bank_name=args.bank,
                round_name=args.round_name,
                look_id=args.look_id,
                tag=args.tag,
                allow_post_edit_blind=args.allow_post_edit_blind,
            )
        except ValueError as exc:
            raise SystemExit(f"Look-budget custody gate blocked run: {exc}") from exc

    needs_client = any(a != "H03_probes" for a in arms)
    client: ModelClient | None = None
    provider_label = "none"
    model_label = "deterministic"
    if needs_client:
        if not args.provider:
            raise SystemExit("--provider is required whenever LLM-backed arms are selected")
        client = build_model_client(
            args.provider,
            model=args.model,
            base_url=args.base_url,
            timeout_seconds=args.timeout,
        )
        provider_label = str(args.provider)
        model_label = str(args.model or f"{args.provider}-default")

    with tempfile.TemporaryDirectory(prefix="blindtrial_compare_") as td:
        if args.bank == "checking_18":
            pairs = materialize_checking_18(
                Path(td), calibrated_null_guard=args.calibrated_null_guard
            )
        else:
            pairs = materialize_starter_benchmark(
                Path(td), calibrated_null_guard=args.calibrated_null_guard
            )
        report = compare_auditors(
            pairs,
            client=client,
            arms=arms,
            max_turns=args.max_turns,
            max_workers=args.workers,
            preferred_backend=preferred,
            strict_isolation=strict,
            require_target_execution=args.require_target_execution,
            opaque_target=args.opaque_target,
            parallel_double_replay=args.parallel_double_replay,
            require_digest_pin=args.require_digest_pin,
            sandboxed_precheck=args.sandboxed_precheck,
            docker_image=args.docker_image,
            pass_h03_context_to_h08=args.pass_h03_context_to_h08,
            h08_min_probes_before_stop=args.h08_min_probes,
            h08_min_distinct_classes_before_stop=args.h08_min_classes,
            h10_min_probes_before_stop=args.h10_min_probes,
            fail_loud_on_zero_valid_probes=args.fail_loud_on_zero_valid_probes,
            calibrated_null_guard=args.calibrated_null_guard,
            check_witness_discriminability=args.check_discriminability,
            prompt_version=args.prompt_version,
            provider_label=provider_label,
            model_label=model_label,
            bank_name=args.bank,
            look_id=args.look_id,
            blind_vs_sighted_tag=args.tag,
        )
    payload = json.dumps(asdict(report), indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    all_clean = all(arm.error_count == 0 and arm.calibration is not None for arm in report.arms)
    return 0 if all_clean else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blindtrial",
        description="Audit agent-written scientific code without reading source code.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Run the 6-pipeline cross-domain building benchmark.")
    demo.add_argument(
        "--allow-subprocess-clean",
        action="store_true",
        help="Allow non-network-isolated subprocess backend inside nested sandboxes.",
    )
    demo.set_defaults(func=_cmd_demo)

    vw = sub.add_parser("verify-witness", help="Replay a standalone witness script on a repo.")
    vw.add_argument("repo", help="Path to target experimental repository.")
    vw.add_argument("witness", help="Path to standalone Python witness script.")
    vw.add_argument(
        "--failure-class",
        default=FailureClass.HOLDOUT_LEAKAGE.value,
        choices=[fc.value for fc in FailureClass],
    )
    vw.add_argument("--timeout", type=_positive_finite_float, default=30.0)
    vw.add_argument("--require-target-execution", action="store_true")
    vw.add_argument("--opaque-target", action="store_true")
    vw.add_argument("--parallel-double-replay", action="store_true")
    vw.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    vw.add_argument("--require-digest-pin", action="store_true")
    vw.add_argument("--allow-subprocess-clean", action="store_true")
    vw.set_defaults(func=_cmd_verify_witness)

    cmp_p = sub.add_parser(
        "compare",
        help="Run head-to-head comparison of H03, H02, H08, H03_then_H08, H10, and LLM judge.",
    )
    cmp_p.add_argument(
        "--bank",
        default="building_6",
        choices=("building_6", "checking_18"),
        help="Benchmark split to evaluate (sealed_12 is strictly excluded from CLI).",
    )
    cmp_p.add_argument(
        "--provider",
        default=None,
        help="Provider: cli:claude, cli:gemini, cli:codex, cli:agy, anthropic, openai, gemini.",
    )
    cmp_p.add_argument("--model", default=None, help="Optional model override for the provider.")
    cmp_p.add_argument(
        "--base-url",
        default=None,
        help="Optional base URL for OpenAI-compatible HTTP providers.",
    )
    cmp_p.add_argument(
        "--arms",
        default=",".join(DEFAULT_ROUND0_ARMS),
        help=f"Comma-separated list of auditor arms (allowed: {','.join(ALL_ARMS)}).",
    )
    cmp_p.add_argument("--max-turns", type=_positive_int, default=3)
    cmp_p.add_argument("--workers", type=_positive_int, default=1)
    cmp_p.add_argument("--timeout", type=_positive_finite_float, default=180.0)
    cmp_p.add_argument("--require-target-execution", action="store_true")
    cmp_p.add_argument("--opaque-target", action="store_true")
    cmp_p.add_argument("--parallel-double-replay", action="store_true")
    cmp_p.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    cmp_p.add_argument("--require-digest-pin", action="store_true")
    cmp_p.add_argument("--sandboxed-precheck", action="store_true")
    cmp_p.add_argument("--pass-h03-context-to-h08", action="store_true")
    cmp_p.add_argument("--h08-min-probes", type=_positive_int, default=1)
    cmp_p.add_argument("--h08-min-classes", type=_positive_int, default=1)
    cmp_p.add_argument("--h10-min-probes", type=_non_negative_int, default=0)
    cmp_p.add_argument("--fail-loud-on-zero-valid-probes", action="store_true")
    cmp_p.add_argument("--calibrated-null-guard", action="store_true")
    cmp_p.add_argument("--check-discriminability", action="store_true")
    cmp_p.add_argument(
        "--prompt-version", default="v0.2", choices=("v0.2", "v0.3", "v0.4", "v0.5", "v0.8", "v0.9")
    )
    cmp_p.add_argument("--enforce-look-budget", action="store_true")
    cmp_p.add_argument("--allow-post-edit-blind", action="store_true")
    cmp_p.add_argument("--ledger-path", default=None)
    cmp_p.add_argument("--round-name", default="")
    cmp_p.add_argument("--look-id", default="")
    cmp_p.add_argument("--tag", default="blind", choices=("blind", "sighted"))
    cmp_p.add_argument("--out", default=None, help="Optional path to save JSON comparison report.")
    cmp_p.add_argument("--allow-subprocess-clean", action="store_true")
    cmp_p.set_defaults(func=_cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
