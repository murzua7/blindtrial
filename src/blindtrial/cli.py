"""Command-line entry point for blindtrial (strict nonzero exit on failure or conviction)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from blindtrial.audit import (
    AUDIT_MODES,
    audit_repository,
    diagnose_repository,
    scaffold_repository,
)
from blindtrial.auditors.client import ModelClient, build_model_client
from blindtrial.auditors.runner import ALL_ARMS, DEFAULT_ROUND0_ARMS, compare_auditors
from blindtrial.autodiff_probes import AUTODIFF_FRAMEWORKS
from blindtrial.benchmark.checking import materialize_checking_18
from blindtrial.benchmark.starter import BenchmarkPair, materialize_starter_benchmark
from blindtrial.courtroom import audit_module, replay_witness_suite, verify_cure
from blindtrial.sandbox import (
    CONVICT_EXIT_CODE,
    DEFAULT_DOCKER_IMAGE,
    ISOLATION_CHOICES,
    IsolationMode,
    parse_isolation_option,
    verify_witness,
)
from blindtrial.semantic_faults import calibrate_auditor
from blindtrial.spec import FailureClass, VerdictStatus, WitnessScript
from blindtrial.static_detectors import (
    StaticFinding,
    list_detectors,
    scan_repository,
    scan_source,
)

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
    if bank_key in ("checking_18", "sealed_12") and not clean_look_id:
        raise ValueError(
            f"Bank {bank_name!r} with --enforce-look-budget requires non-empty --look-id"
        )
    if bank_key == "checking_18" and not round_name.strip():
        raise ValueError(
            "Checking bank runs with --enforce-look-budget require non-empty --round-name"
        )
    tag_key = tag.strip().lower()
    if tag_key not in {"blind", "sighted"}:
        raise ValueError(f"tag must be 'blind' or 'sighted', got {tag!r}")
    if not ledger_path.is_file():
        raise ValueError(
            f"Look ledger not found at {ledger_path} (required for non-building bank {bank_name!r})"
        )
    with ledger_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fieldnames = set(reader.fieldnames or ())
        required_cols = {"look_id", "bank", "round", "tag"}
        if not required_cols.issubset(fieldnames):
            raise ValueError(
                f"Malformed look ledger header in {ledger_path}: missing required tab-separated "
                f"columns {sorted(required_cols - fieldnames)}"
            )
        rows = list(reader)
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
    if tag_key == "blind" and len(bank_rows) >= 1 and not allow_post_edit_blind:
        raise ValueError(
            f"Refusing --tag blind after {len(bank_rows)} prior {bank_name} look(s) in "
            f"{ledger_path}; pass --tag sighted (or explicit --allow-post-edit-blind)"
        )
    if bank_key == "checking_18" and round_name.strip():
        round_key = round_name.strip().lower()
        rnd_cnt = sum(
            1 for r in bank_rows if str(r.get("round", "")).strip().lower() == round_key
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
    preferred, strict = parse_isolation_option(
        args.isolation, allow_subprocess_clean=args.allow_subprocess_clean
    )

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
    preferred, strict = parse_isolation_option(
        args.isolation, allow_subprocess_clean=args.allow_subprocess_clean
    )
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
        target_script_relpath=args.target_script,
        docker_image=args.docker_image,
        require_digest_pin=args.require_digest_pin,
        forbidden_globs=tuple(args.forbidden_glob or ()),
    )
    print(json.dumps(asdict(verdict), indent=2, sort_keys=True, allow_nan=False))
    if verdict.status == VerdictStatus.PASS:
        return 0
    if verdict.status == VerdictStatus.CONVICT:
        return CONVICT_EXIT_CODE
    return 1


def _cmd_replay_suite(args: argparse.Namespace) -> int:
    preferred, strict = parse_isolation_option(
        args.isolation, allow_subprocess_clean=args.allow_subprocess_clean
    )
    try:
        report = replay_witness_suite(
            Path(args.repo),
            [Path(p) for p in args.witnesses],
            failure_class=FailureClass(args.failure_class),
            preferred_backend=preferred,
            strict_isolation=strict,
            timeout_seconds=args.timeout,
            max_workers=args.workers,
            docker_image=args.docker_image,
            require_digest_pin=args.require_digest_pin,
            forbidden_globs=tuple(args.forbidden_glob or ()),
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"blindtrial replay-suite failed: {exc}") from exc

    payload = report.to_json()
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if report.counts.get(VerdictStatus.CONVICT.value, 0) > 0:
        return CONVICT_EXIT_CODE
    if (
        report.counts.get(VerdictStatus.ERROR.value, 0) > 0
        or report.counts.get(VerdictStatus.INCONCLUSIVE.value, 0) > 0
    ):
        return 1
    return 0


def _cmd_verify_cure(args: argparse.Namespace) -> int:
    preferred, strict = parse_isolation_option(
        args.isolation, allow_subprocess_clean=args.allow_subprocess_clean
    )
    try:
        cert = verify_cure(
            Path(args.before_repo),
            Path(args.after_repo),
            [Path(p) for p in args.witnesses],
            failure_class=FailureClass(args.failure_class),
            preferred_backend=preferred,
            strict_isolation=strict,
            timeout_seconds=args.timeout,
            max_workers=args.workers,
            docker_image=args.docker_image,
            require_digest_pin=args.require_digest_pin,
            forbidden_globs=tuple(args.forbidden_glob or ()),
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"blindtrial verify-cure failed: {exc}") from exc

    payload = cert.to_json()
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if cert.cured else 1


def _cmd_audit_module(args: argparse.Namespace) -> int:
    preferred, strict = parse_isolation_option(
        args.isolation, allow_subprocess_clean=args.allow_subprocess_clean
    )
    try:
        report = audit_module(
            Path(args.repo),
            args.symbol,
            framework=args.framework,
            input_dim=args.input_dim,
            check_fp64=not args.no_fp64_check,
            preferred_backend=preferred,
            strict_isolation=strict,
            timeout_seconds=args.timeout,
            max_workers=args.workers,
            docker_image=args.docker_image,
            require_digest_pin=args.require_digest_pin,
            forbidden_globs=tuple(args.forbidden_glob or ()),
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"blindtrial audit-module failed: {exc}") from exc

    payload = report.to_json()
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if report.counts.get(VerdictStatus.CONVICT.value, 0) > 0:
        return CONVICT_EXIT_CODE
    if (
        report.counts.get(VerdictStatus.ERROR.value, 0) > 0
        or report.counts.get(VerdictStatus.INCONCLUSIVE.value, 0) > 0
    ):
        return 1
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    preferred, strict = parse_isolation_option(
        args.isolation, allow_subprocess_clean=args.allow_subprocess_clean
    )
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


def _parse_env_pairs(raw_items: list[str] | None) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for item in raw_items or []:
        if "=" not in item:
            raise SystemExit(f"--env must use KEY=VALUE format, got {item!r}")
        k, v = item.split("=", 1)
        pairs.append((k.strip(), v))
    return tuple(pairs)


def _cmd_init(args: argparse.Namespace) -> int:
    cmd_tokens = tuple(shlex.split(args.command)) if args.command else ()
    env_pairs = _parse_env_pairs(args.env)
    try:
        res = scaffold_repository(
            Path(args.repo),
            script=args.script,
            command=cmd_tokens,
            entrypoint=args.entrypoint,
            data=args.data,
            domain=args.domain,
            env=env_pairs,
            allow_subprocess_clean=args.allow_subprocess_clean,
            isolation=args.isolation,
            docker_image=args.docker_image,
            write_github_action=args.github_action,
            overwrite=args.overwrite,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(f"blindtrial init failed: {exc}") from exc

    if args.json:
        payload = {
            "repo_dir": str(res.repo_dir),
            "config_path": str(res.config_path),
            "workflow_path": str(res.workflow_path) if res.workflow_path else None,
            "backend_used": res.backend_used,
            "observed_metrics": res.observed_metrics,
            "baseline_error": res.baseline_error,
            "review_notes": list(res.review_notes),
        }
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        return 0

    print(f"Created {res.config_path}")
    if res.workflow_path is not None:
        print(f"Created {res.workflow_path}")
    if res.observed_metrics:
        preview = ", ".join(f"{k}={v:.6g}" for k, v in sorted(res.observed_metrics.items())[:6])
        print(f"Baseline metrics ({res.backend_used}): {preview}")
    elif res.baseline_error:
        print(f"Baseline probe skipped or failed: {res.baseline_error}")
    for note in res.review_notes:
        print(f"Note: {note}")
    print("Next steps:")
    print(f"  1. Review and tighten methods_summary / invariants in {res.config_path.name}")
    print(f"  2. Run `blindtrial doctor {args.repo}`")
    print(f"  3. Run `blindtrial audit {args.repo}`")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    try:
        rep = diagnose_repository(
            Path(args.repo),
            allow_subprocess_clean=args.allow_subprocess_clean,
            isolation=args.isolation,
            docker_image=args.docker_image,
        )
    except FileNotFoundError as exc:
        raise SystemExit(f"blindtrial doctor failed: {exc}") from exc

    if args.json:
        print(rep.to_json(), end="")
        return 0 if rep.healthy else 1

    status_lbl = "HEALTHY" if rep.healthy else "NEEDS ATTENTION"
    print(f"BlindTrial Doctor: {status_lbl}")
    print(f"  Config: {rep.config_path}")
    print(
        f"  Isolation: backend={rep.selected_backend} ({rep.backend_version}), "
        f"strict={rep.strict_isolation}, bwrap={rep.bwrap_available}, "
        f"seatbelt={rep.seatbelt_available}, docker={rep.docker_available}, "
        f"podman={rep.podman_available}"
    )
    if rep.baseline_ok:
        preview = ", ".join(f"{k}={v:.6g}" for k, v in sorted(rep.baseline_metrics.items())[:6])
        print(f"  Baseline: OK (2x deterministic={rep.baseline_deterministic}) [{preview}]")
    else:
        print(f"  Baseline: FAILED ({rep.baseline_error or 'see findings below'})")
    for f in rep.lint_findings:
        print(f"  [{f.severity.upper()}] {f.code}: {f.message}")
    for g in rep.guidance:
        print(f"  Tip: {g}")
    return 0 if rep.healthy else 1


def _cmd_scan(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if not target.exists():
        raise SystemExit(f"blindtrial scan failed: target path does not exist: {target}")
    if target.is_file():
        src = target.read_text(encoding="utf-8", errors="replace")
        findings: list[StaticFinding] = scan_source(src, target.name, tier=args.tier)
    elif target.is_dir():
        findings = scan_repository(
            target,
            tier=args.tier,
            include_tests=bool(args.include_tests),
            max_file_bytes=int(args.max_file_bytes),
        )
    else:
        raise SystemExit(f"blindtrial scan failed: unsupported target path: {target}")

    payload = {
        "target": str(target.resolve()),
        "tier": args.tier,
        "detectors_run": len(list_detectors(args.tier)),
        "include_tests": bool(args.include_tests),
        "finding_count": len(findings),
        "findings": [f.to_dict() for f in findings],
    }
    encoded = json.dumps(payload, indent=2) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(encoded, encoding="utf-8")

    if args.json:
        print(encoded, end="")
    else:
        print(
            f"BlindTrial Static Scan [tier={args.tier}, detectors={payload['detectors_run']}]: "
            f"{len(findings)} finding(s)"
        )
        for item in findings:
            print(
                f"  [{item.tier.upper()}] {item.rel_path}:{item.line} "
                f"({item.detector_id}, {item.symbol}): {item.message}"
            )
    if findings and args.fail_on_findings:
        return CONVICT_EXIT_CODE
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    save_w = Path(args.save_witness) if args.save_witness else None
    try:
        rep = audit_repository(
            Path(args.repo),
            mode=args.mode,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            max_turns=args.max_turns,
            timeout_seconds=args.timeout,
            docker_image=args.docker_image,
            require_digest_pin=args.require_digest_pin,
            allow_subprocess_clean=args.allow_subprocess_clean,
            isolation=args.isolation,
            save_witness_path=save_w,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"blindtrial audit failed: {exc}") from exc

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rep.to_json(), encoding="utf-8")
    if args.html_out:
        html_p = Path(args.html_out)
        html_p.parent.mkdir(parents=True, exist_ok=True)
        html_p.write_text(rep.to_html(), encoding="utf-8")

    if args.json:
        print(rep.to_json(), end="")
    else:
        print(
            f"BlindTrial Audit [{rep.overall_status.value.upper()}]: "
            f"{rep.certificate.contract_name}"
        )
        print(f"  Summary: {rep.summary}")
        print(
            f"  Backend: {rep.backend} ({rep.backend_version}, "
            f"network_isolated={rep.network_isolated}), wall={rep.wall_seconds:.2f}s"
        )
        print(
            f"  Stages: {', '.join(rep.stages_run)} "
            f"(tokens: {rep.input_tokens:,} in / {rep.output_tokens:,} out)"
        )
        if rep.provider and rep.provider != "none":
            print(f"  Provider: {rep.provider} ({rep.model_name})")
        print(f"  Repo SHA-256: {rep.certificate.repo_hash[:16]}...")
        overturned_idx_set = set(rep.overturned_verdict_indices)
        overturned_hash_set = set(rep.overturned_witness_hashes)
        overturned_name_set = set(rep.overturned_witness_names)
        for idx, v in enumerate(rep.certificate.verdicts):
            v_lbl = v.status.value.upper()
            if v.status == VerdictStatus.CONVICT:
                if overturned_idx_set:
                    is_overturned = idx in overturned_idx_set
                elif overturned_hash_set:
                    is_overturned = v.witness_hash in overturned_hash_set
                else:
                    is_overturned = v.witness_name in overturned_name_set
                if is_overturned:
                    v_lbl = "CONVICT (overturned by Stage 2)"
            print(
                f"  - {v.witness_name} ({v.failure_class.value}): "
                f"{v_lbl} [2x={v.reproducible_double_replay}, "
                f"calls={v.target_invocations}]"
            )
        if rep.saved_witness_path:
            print(f"  Saved replayable witness: {rep.saved_witness_path}")
        if args.out:
            print(f"  Saved JSON certificate: {args.out}")
        if args.html_out:
            print(f"  Saved HTML report: {args.html_out}")

    if rep.overall_status == VerdictStatus.PASS:
        return 0
    if rep.overall_status == VerdictStatus.CONVICT:
        return CONVICT_EXIT_CODE
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blindtrial",
        description="Audit scientific code inside isolated containers with replayable proofs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser(
        "init",
        help="Auto-discover target script and metrics and write a starter blindtrial.toml.",
    )
    init_p.add_argument("repo", nargs="?", default=".", help="Repository directory (default: .).")
    init_p.add_argument("--script", default=None, help="Explicit Python target script path.")
    init_p.add_argument(
        "--command",
        default=None,
        help="Arbitrary command template (e.g. 'Rscript run.R {data} {out} {seed}').",
    )
    init_p.add_argument(
        "--entrypoint",
        default=None,
        help="Python module:function entrypoint (e.g. 'my_pkg.eval:run_experiment').",
    )
    init_p.add_argument("--data", default=None, help="Relative path to input dataset file.")
    init_p.add_argument(
        "--domain",
        default=None,
        choices=("machine_learning", "econometrics", "agent_based_model"),
        help="Scientific domain override.",
    )
    init_p.add_argument(
        "--env",
        action="append",
        default=None,
        help="Repeatable KEY=VALUE environment override (e.g. --env FAST_MODE=1).",
    )
    init_p.add_argument(
        "--github-action",
        action="store_true",
        help="Also write .github/workflows/blindtrial.yml for automated CI auditing.",
    )
    init_p.add_argument("--overwrite", action="store_true", help="Overwrite existing config.")
    init_p.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    init_p.add_argument(
        "--isolation",
        default="auto",
        choices=ISOLATION_CHOICES,
        help="Isolation backend: auto (bwrap/seatbelt/docker/podman) or explicit backend/local.",
    )
    init_p.add_argument("--allow-subprocess-clean", action="store_true")
    init_p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    init_p.set_defaults(func=_cmd_init)

    doc_p = sub.add_parser(
        "doctor",
        help="Check isolation backend, lint blindtrial.toml, and verify baseline determinism.",
    )
    doc_p.add_argument("repo", nargs="?", default=".", help="Repo directory or blindtrial.toml.")
    doc_p.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    doc_p.add_argument(
        "--isolation",
        default="auto",
        choices=ISOLATION_CHOICES,
        help="Isolation backend: auto (bwrap/seatbelt/docker/podman) or explicit backend/local.",
    )
    doc_p.add_argument("--allow-subprocess-clean", action="store_true")
    doc_p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    doc_p.set_defaults(func=_cmd_doctor)

    aud_p = sub.add_parser(
        "audit",
        help="Audit a repository configured with blindtrial.toml (exits 0 PASS, 42 CONVICT).",
    )
    aud_p.add_argument("repo", nargs="?", default=".", help="Repo directory or blindtrial.toml.")
    aud_p.add_argument(
        "--mode",
        default="fast",
        choices=AUDIT_MODES,
        help="fast (0-token H03 probes), standard (H03 + H08_confirm_H10), or deep (+ H02).",
    )
    aud_p.add_argument(
        "--provider",
        default=None,
        help="Optional LLM provider for standard/deep mode (auto-detected from env/PATH if unset).",
    )
    aud_p.add_argument("--model", default=None, help="Optional model name override.")
    aud_p.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL.")
    aud_p.add_argument("--max-turns", type=_positive_int, default=3)
    aud_p.add_argument("--timeout", type=_positive_finite_float, default=None)
    aud_p.add_argument("--out", default=None, help="Path to write JSON AuditCertificate report.")
    aud_p.add_argument("--html-out", default=None, help="Path to write self-contained HTML report.")
    aud_p.add_argument(
        "--save-witness",
        default=None,
        help="Path to save the replayable Python witness script if a bug is convicted.",
    )
    aud_p.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    aud_p.add_argument("--require-digest-pin", action="store_true")
    aud_p.add_argument(
        "--isolation",
        default="auto",
        choices=ISOLATION_CHOICES,
        help="Isolation backend: auto (bwrap/seatbelt/docker/podman) or explicit backend/local.",
    )
    aud_p.add_argument("--allow-subprocess-clean", action="store_true")
    aud_p.add_argument("--json", action="store_true", help="Emit JSON report to stdout.")
    aud_p.set_defaults(func=_cmd_audit)

    demo = sub.add_parser("demo", help="Run the 6-pipeline cross-domain building benchmark.")
    demo.add_argument(
        "--isolation",
        default="auto",
        choices=ISOLATION_CHOICES,
        help="Isolation backend: auto (bwrap/seatbelt/docker/podman) or explicit backend/local.",
    )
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
    vw.add_argument("--target-script", default="run.py")
    vw.add_argument("--parallel-double-replay", action="store_true")
    vw.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    vw.add_argument("--require-digest-pin", action="store_true")
    vw.add_argument(
        "--isolation",
        default="auto",
        choices=ISOLATION_CHOICES,
        help="Isolation backend: auto (bwrap/seatbelt/docker/podman) or explicit backend/local.",
    )
    vw.add_argument(
        "--forbidden-glob",
        action="append",
        default=None,
        help="Repeatable glob excluded before staging (e.g. 'holdout_sealed/**').",
    )
    vw.add_argument("--allow-subprocess-clean", action="store_true")
    vw.set_defaults(func=_cmd_verify_witness)

    rs = sub.add_parser(
        "replay-suite",
        help="Replay a directory or list of witness scripts in parallel with 2x clean replay.",
    )
    rs.add_argument("repo", help="Path to target repository directory.")
    rs.add_argument("witnesses", nargs="+", help="One or more witness files or directories.")
    rs.add_argument(
        "--failure-class",
        default=FailureClass.FORMULA_OR_LAG.value,
        choices=[fc.value for fc in FailureClass],
    )
    rs.add_argument("--workers", type=_positive_int, default=4)
    rs.add_argument("--timeout", type=_positive_finite_float, default=45.0)
    rs.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    rs.add_argument("--require-digest-pin", action="store_true")
    rs.add_argument(
        "--isolation",
        default="auto",
        choices=ISOLATION_CHOICES,
        help="Isolation backend: auto (bwrap/seatbelt/docker/podman) or explicit backend/local.",
    )
    rs.add_argument(
        "--forbidden-glob",
        action="append",
        default=None,
        help="Repeatable glob excluded before staging (e.g. 'holdout_sealed/**').",
    )
    rs.add_argument("--out", default=None, help="Optional JSON output path.")
    rs.add_argument("--allow-subprocess-clean", action="store_true")
    rs.set_defaults(func=_cmd_replay_suite)

    vc = sub.add_parser(
        "verify-cure",
        help="Certify N/N witness convictions on before_repo become N/N passes on after_repo.",
    )
    vc.add_argument("before_repo", help="Path to buggy (pre-patch) repository directory.")
    vc.add_argument("after_repo", help="Path to fixed (post-patch) repository directory.")
    vc.add_argument("witnesses", nargs="+", help="One or more witness files or directories.")
    vc.add_argument(
        "--failure-class",
        default=FailureClass.FORMULA_OR_LAG.value,
        choices=[fc.value for fc in FailureClass],
    )
    vc.add_argument("--workers", type=_positive_int, default=4)
    vc.add_argument("--timeout", type=_positive_finite_float, default=45.0)
    vc.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    vc.add_argument("--require-digest-pin", action="store_true")
    vc.add_argument(
        "--isolation",
        default="auto",
        choices=ISOLATION_CHOICES,
        help="Isolation backend: auto (bwrap/seatbelt/docker/podman) or explicit backend/local.",
    )
    vc.add_argument(
        "--forbidden-glob",
        action="append",
        default=None,
        help="Repeatable glob excluded before staging (e.g. 'holdout_sealed/**').",
    )
    vc.add_argument("--out", default=None, help="Optional JSON CureCertificate output path.")
    vc.add_argument("--allow-subprocess-clean", action="store_true")
    vc.set_defaults(func=_cmd_verify_cure)

    am = sub.add_parser(
        "audit-module",
        help="Audit a Python callable (pkg.mod:fn) with zero-token autodiff and numeric probes.",
    )
    am.add_argument("repo", help="Path to target repository directory.")
    am.add_argument("symbol", help="Target callable as 'pkg.mod:fn'.")
    am.add_argument(
        "--framework",
        default="auto",
        choices=AUTODIFF_FRAMEWORKS,
        help="Numerical framework to probe (auto, jax, torch, or numpy).",
    )
    am.add_argument("--input-dim", type=_positive_int, default=4)
    am.add_argument("--no-fp64-check", action="store_true")
    am.add_argument("--workers", type=_positive_int, default=4)
    am.add_argument("--timeout", type=_positive_finite_float, default=45.0)
    am.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    am.add_argument("--require-digest-pin", action="store_true")
    am.add_argument(
        "--isolation",
        default="auto",
        choices=ISOLATION_CHOICES,
        help="Isolation backend: auto (bwrap/seatbelt/docker/podman) or explicit backend/local.",
    )
    am.add_argument(
        "--forbidden-glob",
        action="append",
        default=None,
        help="Repeatable glob excluded before staging (e.g. 'holdout_sealed/**').",
    )
    am.add_argument("--out", default=None, help="Optional JSON output path.")
    am.add_argument("--allow-subprocess-clean", action="store_true")
    am.set_defaults(func=_cmd_audit_module)

    sc = sub.add_parser(
        "scan",
        help="Run zero-token pure-Python-stdlib static scientific bug detectors on a repo or file.",
    )
    sc.add_argument("target", help="Path to target repository directory or single Python file.")
    sc.add_argument(
        "--tier",
        default="gold",
        choices=("gold", "clean"),
        help="Detector tier: gold (18 default high-precision rules) or clean (80 zero-FP rules).",
    )
    sc.add_argument(
        "--include-tests",
        action="store_true",
        help="Include tests, examples, benchmarks, and docs directories during repository scan.",
    )
    sc.add_argument(
        "--max-file-bytes",
        type=_positive_int,
        default=512_000,
        help="Skip individual Python files larger than this byte limit (default: 512000).",
    )
    sc.add_argument("--json", action="store_true", help="Emit JSON output to stdout.")
    sc.add_argument("--out", default=None, help="Optional JSON output file path.")
    sc.add_argument(
        "--fail-on-findings",
        action="store_true",
        help="Exit with code 42 when one or more static findings are reported.",
    )
    sc.set_defaults(func=_cmd_scan)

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
        "--prompt-version",
        default="v0.2",
        choices=("v0.2", "v0.3", "v0.4", "v0.5", "v0.8", "v0.9", "v1.0"),
    )
    cmp_p.add_argument("--enforce-look-budget", action="store_true")
    cmp_p.add_argument("--allow-post-edit-blind", action="store_true")
    cmp_p.add_argument("--ledger-path", default=None)
    cmp_p.add_argument("--round-name", default="")
    cmp_p.add_argument("--look-id", default="")
    cmp_p.add_argument("--tag", default="blind", choices=("blind", "sighted"))
    cmp_p.add_argument("--out", default=None, help="Optional path to save JSON comparison report.")
    cmp_p.add_argument(
        "--isolation",
        default="auto",
        choices=ISOLATION_CHOICES,
        help="Isolation backend: auto (bwrap/seatbelt/docker/podman) or explicit backend/local.",
    )
    cmp_p.add_argument("--allow-subprocess-clean", action="store_true")
    cmp_p.set_defaults(func=_cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
