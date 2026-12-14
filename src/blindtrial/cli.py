"""Command-line entry point for blindtrial (strict nonzero exit on failure or conviction)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from blindtrial.auditors.client import ModelClient, build_model_client
from blindtrial.auditors.runner import ALL_ARMS, compare_auditors
from blindtrial.benchmark.starter import BenchmarkPair, materialize_starter_benchmark
from blindtrial.sandbox import CONVICT_EXIT_CODE, IsolationMode, verify_witness
from blindtrial.semantic_faults import calibrate_auditor
from blindtrial.spec import FailureClass, VerdictStatus, WitnessScript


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
        pairs = materialize_starter_benchmark(Path(td))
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
        print(json.dumps(asdict(report), indent=2, sort_keys=True))
        ok = (report.killed == report.total_faults) and (report.clean_false_positives == 0)
        return 0 if ok else 1


def _cmd_verify_witness(args: argparse.Namespace) -> int:
    preferred = IsolationMode.SUBPROCESS_CLEAN if args.allow_subprocess_clean else None
    strict = not args.allow_subprocess_clean
    witness_path = Path(args.witness)
    witness = WitnessScript(
        name=witness_path.stem,
        failure_class=FailureClass(args.failure_class),
        description=f"Standalone witness loaded from {witness_path.name}",
        code=witness_path.read_text(encoding="utf-8"),
    )
    verdict = verify_witness(
        Path(args.repo),
        witness,
        preferred_backend=preferred,
        strict_isolation=strict,
        timeout_seconds=args.timeout,
    )
    print(json.dumps(asdict(verdict), indent=2, sort_keys=True))
    if verdict.status == VerdictStatus.PASS:
        return 0
    if verdict.status == VerdictStatus.CONVICT:
        return CONVICT_EXIT_CODE
    return 1


def _cmd_compare(args: argparse.Namespace) -> int:
    preferred = IsolationMode.SUBPROCESS_CLEAN if args.allow_subprocess_clean else None
    strict = not args.allow_subprocess_clean
    arms = tuple(a.strip() for a in str(args.arms).split(",") if a.strip())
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
        pairs = materialize_starter_benchmark(Path(td))
        report = compare_auditors(
            pairs,
            client=client,
            arms=arms,
            max_turns=args.max_turns,
            preferred_backend=preferred,
            strict_isolation=strict,
            provider_label=provider_label,
            model_label=model_label,
        )
    payload = json.dumps(asdict(report), indent=2, sort_keys=True)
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

    demo = sub.add_parser("demo", help="Run the 6-pipeline cross-domain starter benchmark.")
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
    vw.add_argument("--timeout", type=float, default=30.0)
    vw.add_argument("--allow-subprocess-clean", action="store_true")
    vw.set_defaults(func=_cmd_verify_witness)

    cmp_p = sub.add_parser(
        "compare",
        help="Run head-to-head comparison of H03, H08, H10, and static LLM-as-a-judge.",
    )
    cmp_p.add_argument(
        "--provider",
        default=None,
        help="Model provider: cli:claude, cli:gemini, cli:codex, anthropic, openai, or gemini.",
    )
    cmp_p.add_argument("--model", default=None, help="Optional model override for the provider.")
    cmp_p.add_argument(
        "--base-url",
        default=None,
        help="Optional base URL for OpenAI-compatible HTTP providers.",
    )
    cmp_p.add_argument(
        "--arms",
        default=",".join(ALL_ARMS),
        help="Comma-separated list of auditor arms to run.",
    )
    cmp_p.add_argument("--max-turns", type=int, default=3)
    cmp_p.add_argument("--timeout", type=float, default=180.0)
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
