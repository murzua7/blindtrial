"""Zero-friction researcher workflow: `init`, `doctor`, and `audit` for any repository.

Provides single-command onboarding, contract and isolation diagnostics, layered
auditing (zero-token H03 probes first, optional H08_confirm_H10 and H02_differential),
replayable failing witness export, and self-contained HTML certificate reports.
"""

from __future__ import annotations

import ast
import html
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from blindtrial import __version__
from blindtrial.adapter import ADAPTER_FILENAME, build_adapter_source, prepare_staged_target
from blindtrial.auditors.client import DEFAULT_AGY_MODEL, ModelClient, build_model_client
from blindtrial.auditors.differential import run_differential_auditor
from blindtrial.auditors.hunters import run_h08_confirm_h10
from blindtrial.config import (
    DEFAULT_CONFIG_FILENAME,
    LintFinding,
    ProjectConfig,
    TargetSpec,
    lint_project_config,
    load_project_config,
    render_project_config_toml,
    resolve_config_path,
)
from blindtrial.probes import build_real_paper_probes
from blindtrial.sandbox import (
    DEFAULT_DOCKER_IMAGE,
    IsolationMode,
    get_backend_version,
    parse_isolation_option,
    probe_backend,
    run_target_script_isolated,
    select_backend,
    verify_witness,
)
from blindtrial.spec import (
    AuditCertificate,
    DomainKind,
    ExperimentContract,
    ReplayVerdict,
    VerdictStatus,
    WitnessScript,
    hash_directory,
)

AUDIT_MODES: tuple[str, ...] = ("fast", "standard", "deep")

_UNIT_INTERVAL_METRICS: frozenset[str] = frozenset(
    {
        "accuracy",
        "acc",
        "auc",
        "roc_auc",
        "auroc",
        "auprc",
        "pr_auc",
        "f1",
        "f1_score",
        "precision",
        "recall",
        "ece",
        "brier",
        "brier_score",
        "pass_at_1",
        "mean_pass_at_k",
        "coverage",
        "win_rate",
    }
)
_SIGNED_UNIT_METRICS: frozenset[str] = frozenset(
    {
        "corr",
        "correlation",
        "pearson_r",
        "spearman_rho",
        "rank_ic",
        "ic",
        "mcc",
        "kappa",
        "cohens_kappa",
    }
)
_NON_NEGATIVE_METRICS: frozenset[str] = frozenset(
    {
        "mse",
        "rmse",
        "mae",
        "mape",
        "loss",
        "nll",
        "cross_entropy",
        "perplexity",
        "variance",
        "std",
        "gini",
        "error",
        "l1_error",
        "l2_error",
    }
)

_PREFERRED_SCRIPTS: tuple[str, ...] = (
    "run.py",
    "evaluate.py",
    "experiment.py",
    "main.py",
    "train.py",
    "run.R",
    "main.R",
    "run.jl",
    "main.jl",
)
_PREFERRED_DATA_FILES: tuple[str, ...] = (
    "data.csv",
    "data/data.csv",
    "dataset.csv",
    "data/dataset.csv",
    "input.csv",
    "data.jsonl",
    "data.tsv",
)
_SKIP_SCAN_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        ".github",
    }
)

GITHUB_ACTION_STARTER_YAML = """\
name: BlindTrial Scientific Audit

on:
  pull_request:
  push:
    branches: [main]
  workflow_dispatch:

jobs:
  blindtrial-fast-probes:
    name: Zero-Token Scientific Probes (H03)
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Run BlindTrial container-isolated audit
        uses: murzua7/blindtrial@v1
        with:
          repo-path: "."
          mode: "fast"
          python-version: "3.12"
"""


@dataclass(frozen=True)
class InitResult:
    """Result returned by `scaffold_repository` (`blindtrial init`)."""

    repo_dir: Path
    config_path: Path
    workflow_path: Path | None
    config: ProjectConfig
    observed_metrics: dict[str, float] = field(default_factory=dict)
    baseline_error: str = ""
    backend_used: str = ""
    review_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DoctorReport:
    """Diagnostic health report returned by `diagnose_repository` (`blindtrial doctor`)."""

    repo_dir: str
    config_path: str
    healthy: bool
    bwrap_available: bool
    docker_available: bool
    selected_backend: str
    backend_version: str
    strict_isolation: bool
    baseline_ok: bool
    baseline_deterministic: bool
    baseline_metrics: dict[str, float] = field(default_factory=dict)
    baseline_error: str = ""
    lint_findings: tuple[LintFinding, ...] = ()
    guidance: tuple[str, ...] = ()
    seatbelt_available: bool = False
    podman_available: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, allow_nan=False) + "\n"


@dataclass(frozen=True)
class SingleRepoAuditReport:
    """Complete result returned by `audit_repository` (`blindtrial audit`)."""

    package_version: str
    timestamp_utc: str
    repo_dir: str
    config_path: str
    mode: str
    provider: str
    model_name: str
    backend: str
    backend_version: str
    network_isolated: bool
    overall_status: VerdictStatus
    stages_run: tuple[str, ...]
    certificate: AuditCertificate
    wall_seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    failing_stage: str = ""
    failing_witness_name: str = ""
    failing_witness_code: str = ""
    saved_witness_path: str = ""
    summary: str = ""
    lint_findings: tuple[LintFinding, ...] = ()
    stage_history: tuple[str, ...] = ()
    overturned_witness_names: tuple[str, ...] = ()
    overturned_witness_hashes: tuple[str, ...] = ()
    overturned_verdict_indices: tuple[int, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, allow_nan=False) + "\n"

    def to_html(self) -> str:
        return render_audit_report_html(self)


def _iter_repo_files_shallow(repo_dir: Path, *, max_depth: int = 3) -> list[Path]:
    found: list[Path] = []
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(repo_dir)
        if len(rel.parts) > max_depth:
            continue
        if any(part in _SKIP_SCAN_DIRS for part in rel.parts[:-1]):
            continue
        found.append(p)
    return found


def detect_target_and_data(repo_dir: Path) -> tuple[TargetSpec, DomainKind, tuple[str, ...]]:
    """Heuristically discover target script/command, dataset file, and domain from `repo_dir`."""
    notes: list[str] = []
    files = _iter_repo_files_shallow(repo_dir)
    rel_set = {p.relative_to(repo_dir).as_posix() for p in files}

    chosen_script: str | None = None
    chosen_cmd: tuple[str, ...] = ()
    for cand in _PREFERRED_SCRIPTS:
        if cand in rel_set:
            if cand.endswith(".R"):
                chosen_cmd = (
                    "Rscript",
                    cand,
                    "--data",
                    "{data}",
                    "--out",
                    "{out}",
                    "--seed",
                    "{seed}",
                )
            elif cand.endswith(".jl"):
                chosen_cmd = (
                    "julia",
                    cand,
                    "--data",
                    "{data}",
                    "--out",
                    "{out}",
                    "--seed",
                    "{seed}",
                )
            else:
                chosen_script = cand
            break
    if chosen_script is None and not chosen_cmd:
        py_top = [
            p.relative_to(repo_dir).as_posix()
            for p in files
            if len(p.relative_to(repo_dir).parts) == 1
            and p.suffix == ".py"
            and not p.name.startswith(("test_", "_"))
            and p.name != "setup.py"
        ]
        if py_top:
            chosen_script = py_top[0]
            if len(py_top) > 1:
                notes.append(
                    f"Multiple Python scripts found ({', '.join(py_top[:4])}); "
                    f"selected {chosen_script!r}. Edit [target] to pick another entrypoint."
                )
        else:
            r_top = [
                p.relative_to(repo_dir).as_posix()
                for p in files
                if len(p.relative_to(repo_dir).parts) == 1 and p.suffix == ".R"
            ]
            jl_top = [
                p.relative_to(repo_dir).as_posix()
                for p in files
                if len(p.relative_to(repo_dir).parts) == 1 and p.suffix == ".jl"
            ]
            if r_top:
                chosen_cmd = (
                    "Rscript",
                    r_top[0],
                    "--data",
                    "{data}",
                    "--out",
                    "{out}",
                    "--seed",
                    "{seed}",
                )
            elif jl_top:
                chosen_cmd = (
                    "julia",
                    jl_top[0],
                    "--data",
                    "{data}",
                    "--out",
                    "{out}",
                    "--seed",
                    "{seed}",
                )
            else:
                chosen_script = "run.py"
                notes.append(
                    "No top-level script found; defaulted target.script = 'run.py'. "
                    "Set target.script, target.entrypoint, or target.command in blindtrial.toml."
                )

    chosen_data: str | None = None
    for cand in _PREFERRED_DATA_FILES:
        if cand in rel_set:
            chosen_data = cand
            break
    if chosen_data is None:
        data_cands = [
            p.relative_to(repo_dir).as_posix()
            for p in files
            if p.suffix.lower() in {".csv", ".tsv", ".jsonl"}
        ]
        if data_cands:
            chosen_data = data_cands[0]
        else:
            chosen_data = "data.csv"
            notes.append(
                "No CSV/TSV/JSONL dataset found; defaulted target.data = 'data.csv'. "
                "Update target.data to point to your benchmark input file."
            )

    # Lightweight domain hint from README and script text
    hint_blob = ""
    for name in ("README.md", "readme.md", chosen_script or ""):
        if name and (repo_dir / name).is_file():
            snippet = (repo_dir / name).read_text(encoding="utf-8", errors="replace")[:4000]
            hint_blob += "\n" + snippet
    low = hint_blob.lower()
    if any(k in low for k in ("agentpy", "mesa", "agent-based", "gini", "wealth", "ledger")):
        domain = DomainKind.AGENT_BASED_MODEL
    elif any(
        k in low
        for k in (
            "statsmodels",
            "econometric",
            "diff-in-diff",
            "instrumental",
            "panel",
            "ols",
            "var(",
        )
    ):
        domain = DomainKind.ECONOMETRICS
    else:
        domain = DomainKind.MACHINE_LEARNING

    target = TargetSpec(
        script=chosen_script,
        command=chosen_cmd,
        data=chosen_data,
    )
    return target, domain, tuple(notes)


def detect_default_provider() -> tuple[str, str | None] | None:
    """Auto-detect an available LLM provider from environment keys or local headless CLIs."""
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return ("gemini", None)
    if os.environ.get("OPENAI_API_KEY"):
        return ("openai", None)
    if os.environ.get("ANTHROPIC_API_KEY"):
        return ("anthropic", None)
    for cli_bin, prov, default_model in (
        ("agy", "cli:agy", DEFAULT_AGY_MODEL),
        ("codex", "cli:codex", None),
        ("claude", "cli:claude", None),
        ("gemini", "cli:gemini", None),
    ):
        if shutil.which(cli_bin) is not None:
            return (prov, default_model)
    return None


def suggest_safe_metric_bounds(
    metrics: dict[str, float],
) -> tuple[tuple[str, float | None, float | None], ...]:
    """Suggest mathematically safe metric bounds verified against the observed baseline output."""
    bounds: list[tuple[str, float | None, float | None]] = []
    for key, val in sorted(metrics.items()):
        low = key.lower()
        if low in _UNIT_INTERVAL_METRICS and 0.0 <= val <= 1.0:
            bounds.append((key, 0.0, 1.0))
        elif low in _SIGNED_UNIT_METRICS and -1.0 <= val <= 1.0:
            bounds.append((key, -1.0, 1.0))
        elif low in _NON_NEGATIVE_METRICS and val >= 0.0:
            bounds.append((key, 0.0, None))
    return tuple(bounds)


def _select_backend_for_user(
    *,
    allow_subprocess_clean: bool,
    isolation: str = "auto",
) -> tuple[IsolationMode | None, bool, str]:
    preferred, strict_iso = parse_isolation_option(
        isolation, allow_subprocess_clean=allow_subprocess_clean
    )
    if preferred is not None:
        if preferred == IsolationMode.SUBPROCESS_CLEAN:
            return (
                IsolationMode.SUBPROCESS_CLEAN,
                False,
                "Running in local mode (--isolation local / --allow-subprocess-clean; no kernel "
                "network isolation). Use Linux bwrap, macOS sandbox-exec (Seatbelt), Docker, "
                "Podman, or GitHub Actions for strict OS/container network isolation.",
            )
        if probe_backend(preferred):
            return preferred, True, ""
        return (
            None,
            True,
            f"Requested isolation backend {preferred.value!r} is unavailable on this machine.",
        )

    for cand in (
        IsolationMode.BWRAP,
        IsolationMode.SEATBELT,
        IsolationMode.DOCKER,
        IsolationMode.PODMAN,
    ):
        if probe_backend(cand):
            return cand, True, ""
    return (
        None,
        True,
        "No strict OS or container isolation backend (Linux bwrap, macOS sandbox-exec, Docker, or "
        "Podman) is active on this machine. On macOS, native sandbox-exec works out of the box; "
        "on Windows, install Docker/Podman Desktop, run `blindtrial init --github-action` for "
        "GitHub Actions Linux auditing, or pass `--isolation local` for zero-container local runs.",
    )


def scaffold_repository(
    repo_dir: Path,
    *,
    script: str | None = None,
    command: tuple[str, ...] = (),
    entrypoint: str | None = None,
    data: str | None = None,
    domain: str | None = None,
    env: tuple[tuple[str, str], ...] = (),
    allow_subprocess_clean: bool = False,
    isolation: str = "auto",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    write_github_action: bool = False,
    overwrite: bool = False,
) -> InitResult:
    """Auto-discover a repository's target and metrics and write a starter `blindtrial.toml`."""
    repo_root = repo_dir.resolve()
    if not repo_root.is_dir():
        raise FileNotFoundError(f"Repository directory does not exist: {repo_dir}")
    cfg_path = repo_root / DEFAULT_CONFIG_FILENAME
    if cfg_path.exists() and not overwrite:
        raise FileExistsError(
            f"{cfg_path} already exists; pass overwrite=True (or --overwrite) to replace it."
        )

    detected_target, detected_domain, det_notes = detect_target_and_data(repo_root)
    notes = list(det_notes)

    if command:
        target = TargetSpec(
            script=None,
            command=command,
            entrypoint=None,
            data=data or detected_target.data,
            env=env,
        )
    elif entrypoint:
        target = TargetSpec(
            script=None,
            command=(),
            entrypoint=entrypoint,
            data=data or detected_target.data,
            env=env,
        )
    elif script:
        target = TargetSpec(
            script=script,
            command=(),
            entrypoint=None,
            data=data or detected_target.data,
            env=env,
        )
    else:
        target = TargetSpec(
            script=detected_target.script,
            command=detected_target.command,
            entrypoint=detected_target.entrypoint,
            data=data or detected_target.data,
            env=env,
        )

    dom_val = DomainKind(domain.strip()) if domain else detected_domain

    observed: dict[str, float] = {}
    baseline_err = ""
    backend_used = "not_run"
    mode, strict_iso, iso_note = _select_backend_for_user(
        allow_subprocess_clean=allow_subprocess_clean,
        isolation=isolation,
    )
    if iso_note:
        notes.append(iso_note)
    if mode is not None and (repo_root / target.data).is_file():
        backend_used = mode.value
        try:
            with tempfile.TemporaryDirectory(prefix="blindtrial_init_") as td:
                eff_repo, eff_script, eff_data = prepare_staged_target(
                    repo_root, target, Path(td)
                )
                observed = run_target_script_isolated(
                    eff_repo,
                    eff_script,
                    eff_data,
                    seed=target.seed,
                    preferred_backend=mode,
                    strict_isolation=strict_iso,
                    timeout_seconds=30.0,
                    docker_image=docker_image,
                )
        except Exception as exc:
            baseline_err = str(exc)
            notes.append(
                f"Baseline probe did not complete during init ({baseline_err[:160]}); "
                "adjust [target] in blindtrial.toml and run `blindtrial doctor .`."
            )

    primary_metric = next(iter(observed.keys())) if observed else "score"
    suggested_bounds = suggest_safe_metric_bounds(observed)
    if suggested_bounds:
        notes.append(
            "Review auto-suggested [invariants].metric_bounds and set "
            "is_row_order_invariant / prefix_invariant_metrics before auditing."
        )
    else:
        notes.append(
            "Add your mathematical [invariants] (metric_bounds, is_row_order_invariant, "
            "or prefix_invariant_metrics) to unlock additional zero-token probes."
        )

    summary_text = (
        f"TODO: Describe {repo_root.name} in 1 to 2 exact sentences naming the estimator, "
        f"data split, and primary metric ({primary_metric})."
    )
    contract = ExperimentContract(
        name=repo_root.name,
        domain=dom_val,
        methods_summary=summary_text,
        primary_metric=primary_metric,
        metric_bounds=suggested_bounds,
    )
    config = ProjectConfig(contract=contract, target=target, source_path=cfg_path)
    cfg_path.write_text(
        render_project_config_toml(
            config,
            observed_metrics=observed or None,
            review_notes=tuple(notes),
        ),
        encoding="utf-8",
    )

    workflow_path: Path | None = None
    if write_github_action:
        wf_dir = repo_root / ".github" / "workflows"
        wf_dir.mkdir(parents=True, exist_ok=True)
        workflow_path = wf_dir / "blindtrial.yml"
        workflow_path.write_text(GITHUB_ACTION_STARTER_YAML, encoding="utf-8")

    return InitResult(
        repo_dir=repo_root,
        config_path=cfg_path,
        workflow_path=workflow_path,
        config=config,
        observed_metrics=observed,
        baseline_error=baseline_err,
        backend_used=backend_used,
        review_notes=tuple(notes),
    )


def diagnose_repository(
    repo_or_toml: Path,
    *,
    allow_subprocess_clean: bool = False,
    isolation: str = "auto",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
) -> DoctorReport:
    """Verify isolation backend, `blindtrial.toml` validity, and 2-run baseline determinism."""
    repo_dir, cfg_path = resolve_config_path(repo_or_toml)
    bwrap_ok = probe_backend(IsolationMode.BWRAP)
    seatbelt_ok = probe_backend(IsolationMode.SEATBELT)
    docker_ok = probe_backend(IsolationMode.DOCKER)
    podman_ok = probe_backend(IsolationMode.PODMAN)
    guidance: list[str] = []

    mode, strict_iso, iso_note = _select_backend_for_user(
        allow_subprocess_clean=allow_subprocess_clean,
        isolation=isolation,
    )
    if iso_note:
        guidance.append(iso_note)
    backend_str = mode.value if mode is not None else "none"
    backend_ver = get_backend_version(mode) if mode is not None else "unavailable"

    try:
        config = load_project_config(cfg_path)
    except (FileNotFoundError, ValueError) as exc:
        return DoctorReport(
            repo_dir=str(repo_dir),
            config_path=str(cfg_path),
            healthy=False,
            bwrap_available=bwrap_ok,
            docker_available=docker_ok,
            seatbelt_available=seatbelt_ok,
            podman_available=podman_ok,
            selected_backend=backend_str,
            backend_version=backend_ver,
            strict_isolation=strict_iso,
            baseline_ok=False,
            baseline_deterministic=False,
            baseline_error=str(exc),
            lint_findings=(LintFinding("error", "config_load_error", str(exc)),),
            guidance=tuple(guidance),
        )

    lint_findings = list(lint_project_config(repo_dir, config))
    has_lint_errors = any(f.severity == "error" for f in lint_findings)

    baseline_ok = False
    baseline_det = False
    baseline_metrics: dict[str, float] = {}
    baseline_err = ""

    if mode is not None and not has_lint_errors:
        try:
            with tempfile.TemporaryDirectory(prefix="blindtrial_doctor_") as td:
                eff_repo, eff_script, eff_data = prepare_staged_target(
                    repo_dir, config.target, Path(td)
                )
                m1 = run_target_script_isolated(
                    eff_repo,
                    eff_script,
                    eff_data,
                    seed=config.target.seed,
                    preferred_backend=mode,
                    strict_isolation=strict_iso,
                    timeout_seconds=config.contract.timeout_seconds,
                    docker_image=docker_image,
                    forbidden_globs=config.target.forbidden_globs,
                )
                m2 = run_target_script_isolated(
                    eff_repo,
                    eff_script,
                    eff_data,
                    seed=config.target.seed,
                    preferred_backend=mode,
                    strict_isolation=strict_iso,
                    timeout_seconds=config.contract.timeout_seconds,
                    docker_image=docker_image,
                    forbidden_globs=config.target.forbidden_globs,
                )
            baseline_metrics = m1
            baseline_ok = True
            tol = config.contract.numeric_tolerance
            if set(m1.keys()) == set(m2.keys()) and all(
                math.isclose(m1[k], m2[k], rel_tol=0.0, abs_tol=tol) for k in m1
            ):
                baseline_det = True
            else:
                lint_findings.append(
                    LintFinding(
                        severity="error",
                        code="baseline_nondeterministic",
                        message=(
                            "Two identical fixed-seed runs produced different metrics "
                            f"(run1={m1}, run2={m2}); fix random seeds before auditing."
                        ),
                    )
                )
            pm = config.contract.primary_metric
            if pm not in m1:
                lint_findings.append(
                    LintFinding(
                        severity="error",
                        code="missing_primary_metric",
                        message=(
                            f"primary_metric {pm!r} not in target output keys {sorted(m1.keys())}"
                        ),
                    )
                )
            for m_name, lo, hi in config.contract.metric_bounds:
                if m_name not in m1:
                    lint_findings.append(
                        LintFinding(
                            severity="warning",
                            code="bound_metric_absent",
                            message=f"metric_bounds metric {m_name!r} absent from baseline output",
                        )
                    )
                    continue
                val = m1[m_name]
                if (lo is not None and val < lo - tol) or (hi is not None and val > hi + tol):
                    lint_findings.append(
                        LintFinding(
                            severity="warning",
                            code="baseline_violates_declared_bound",
                            message=(
                                f"Baseline metric {m_name}={val} already falls outside "
                                f"declared bound [{lo}, {hi}]"
                            ),
                        )
                    )
            if config.contract.disambiguated_rules and len(m1) > 1:
                referenced = (
                    {pm}
                    | {m for m, _, _ in config.contract.metric_bounds}
                    | set(config.contract.prefix_invariant_metrics)
                )
                rules_blob = " ".join(config.contract.disambiguated_rules)
                unref = sorted(k for k in m1 if k not in referenced and k not in rules_blob)
                if unref:
                    guidance.append(
                        f"Secondary baseline metrics ({', '.join(unref[:6])}) are not named in "
                        "metric_bounds or disambiguated_rules; naming exact output keys in rules "
                        "or bounds lets BlindTrial check them reliably."
                    )
        except Exception as exc:
            baseline_err = str(exc)
            lint_findings.append(
                LintFinding("error", "baseline_execution_failed", f"Baseline run failed: {exc}")
            )

    healthy = (
        mode is not None
        and baseline_ok
        and baseline_det
        and not any(f.severity == "error" for f in lint_findings)
    )
    return DoctorReport(
        repo_dir=str(repo_dir),
        config_path=str(cfg_path),
        healthy=healthy,
        bwrap_available=bwrap_ok,
        docker_available=docker_ok,
        seatbelt_available=seatbelt_ok,
        podman_available=podman_ok,
        selected_backend=backend_str,
        backend_version=backend_ver,
        strict_isolation=strict_iso,
        baseline_ok=baseline_ok,
        baseline_deterministic=baseline_det,
        baseline_metrics=baseline_metrics,
        baseline_error=baseline_err,
        lint_findings=tuple(lint_findings),
        guidance=tuple(guidance),
    )


def _self_contain_adapter_witness(witness_code: str, target: TargetSpec) -> str:
    """Wrap an exported witness referencing `_blindtrial_adapter.py` so it replays standalone."""
    if not target.needs_adapter or ADAPTER_FILENAME not in witness_code:
        return witness_code
    adapter_src = build_adapter_source(target)
    bootstrap = (
        "# BlindTrial self-contained adapter bootstrap (recreates ephemeral adapter in /tmp)\n"
        "import atexit as _bt_atexit\n"
        "import os as _bt_os\n"
        "import shutil as _bt_shutil\n"
        "import tempfile as _bt_tempfile\n"
        "from pathlib import Path as _bt_Path\n\n"
        f"_BT_ADAPTER_SRC = {adapter_src!r}\n"
        "_bt_orig_dir = _bt_Path(_bt_os.environ['BLINDTRIAL_TARGET_DIR'])\n"
        f"if not (_bt_orig_dir / {ADAPTER_FILENAME!r}).is_file():\n"
        "    _bt_stage_dir = _bt_Path(_bt_tempfile.mkdtemp(prefix='bt_replay_adp_'))\n"
        "    _bt_atexit.register(_bt_shutil.rmtree, _bt_stage_dir, True)\n"
        "    for _bt_child in _bt_orig_dir.iterdir():\n"
        "        _bt_dst = _bt_stage_dir / _bt_child.name\n"
        "        try:\n"
        "            _bt_dst.symlink_to(_bt_child.resolve())\n"
        "        except OSError:\n"
        "            if _bt_child.is_dir():\n"
        "                _bt_shutil.copytree(_bt_child, _bt_dst)\n"
        "            else:\n"
        "                _bt_shutil.copy2(_bt_child, _bt_dst)\n"
        f"    (_bt_stage_dir / {ADAPTER_FILENAME!r}).write_text(\n"
        "        _BT_ADAPTER_SRC, encoding='utf-8'\n"
        "    )\n"
        "    _bt_os.environ['BLINDTRIAL_TARGET_DIR'] = str(_bt_stage_dir)\n\n"
    )
    # Place bootstrap AFTER any leading shebang, module docstring, and `from __future__` imports
    lines = witness_code.splitlines(keepends=True)
    insert_at = 0
    try:
        tree = ast.parse(witness_code)
    except SyntaxError:
        tree = None
    if tree is not None and tree.body:
        body_idx = 0
        first = tree.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            insert_at = getattr(first, "end_lineno", 0) or insert_at
            body_idx = 1
        while body_idx < len(tree.body):
            stmt = tree.body[body_idx]
            if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
                insert_at = getattr(stmt, "end_lineno", insert_at) or insert_at
                body_idx += 1
            else:
                break
    if insert_at == 0:
        for idx, ln in enumerate(lines):
            stripped = ln.strip()
            if idx == 0 and stripped.startswith("#!"):
                insert_at = idx + 1
                continue
            if stripped.startswith("from __future__ import "):
                insert_at = idx + 1
                continue
            if stripped == "" or stripped.startswith("#"):
                continue
            break
    return "".join(lines[:insert_at]) + bootstrap + "".join(lines[insert_at:])


def _run_h03_stage(
    eff_repo: Path,
    eff_script: str,
    eff_data: str,
    config: ProjectConfig,
    *,
    target_spec: TargetSpec | None = None,
    preferred_backend: IsolationMode | None,
    strict_isolation: bool,
    docker_image: str,
    require_digest_pin: bool,
) -> tuple[list[ReplayVerdict], WitnessScript | None, tuple[str, ...]]:
    active_target = target_spec or config.target
    probes = build_real_paper_probes(
        config.contract,
        script_relpath=eff_script,
        data_relpath=eff_data,
        seed=active_target.seed,
        csv_scale_cols=active_target.csv_scale_cols,
    )
    verdicts: list[ReplayVerdict] = []
    passed_names: list[str] = []
    probe_timeout = max(config.contract.timeout_seconds * 2.0, 60.0)
    for probe in probes:
        verdict = verify_witness(
            eff_repo,
            probe,
            preferred_backend=preferred_backend,
            strict_isolation=strict_isolation,
            timeout_seconds=probe_timeout,
            parallel_double_replay=True,
            require_target_execution=True,
            opaque_target=True,
            target_script_relpath=eff_script,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
            forbidden_globs=active_target.forbidden_globs,
        )
        verdicts.append(verdict)
        if verdict.status == VerdictStatus.CONVICT:
            return verdicts, probe, tuple(passed_names)
        if verdict.status in (VerdictStatus.ERROR, VerdictStatus.INCONCLUSIVE):
            return verdicts, None, tuple(passed_names)
        if verdict.status == VerdictStatus.PASS:
            passed_names.append(probe.name)
    return verdicts, None, tuple(passed_names)


def audit_repository(
    repo_or_toml: Path,
    *,
    mode: str = "fast",
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    client: ModelClient | None = None,
    max_turns: int = 3,
    timeout_seconds: float | None = None,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    allow_subprocess_clean: bool = False,
    isolation: str = "auto",
    save_witness_path: Path | None = None,
) -> SingleRepoAuditReport:
    """Audit a single research repository using `blindtrial.toml`.

    Modes:
      - `fast` (default, 0 tokens): runs H03 universal deterministic probes only.
      - `standard`: runs H03 probes first, then two-stage H08_confirm_H10 if H03 passes.
      - `deep`: runs H03, then H08_confirm_H10, then H02_differential if still passing.
    """
    if mode not in AUDIT_MODES:
        raise ValueError(f"Unknown audit mode {mode!r}; expected one of {list(AUDIT_MODES)}")

    t0 = time.monotonic()
    repo_dir, cfg_path = resolve_config_path(repo_or_toml)
    config = load_project_config(cfg_path)
    lint_findings = lint_project_config(repo_dir, config)
    blocking = [f for f in lint_findings if f.severity == "error"]
    if blocking:
        msgs = "; ".join(f.message for f in blocking)
        raise ValueError(f"Repository failed pre-audit checks: {msgs}")

    preferred, strict_iso = parse_isolation_option(
        isolation, allow_subprocess_clean=allow_subprocess_clean
    )
    chosen_backend, net_iso = select_backend(preferred=preferred, strict_isolation=strict_iso)
    backend_ver = get_backend_version(chosen_backend)
    real_repo_hash = hash_directory(repo_dir)

    resolved_client = client
    provider_label = "none"
    model_label = "deterministic"
    if mode in {"standard", "deep"}:
        if resolved_client is None:
            if provider is None:
                auto = detect_default_provider()
                if auto is None:
                    raise ValueError(
                        f"--mode {mode} requires an LLM provider, and no API key "
                        "(GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY) or CLI "
                        "(agy, codex, claude, gemini) was detected. Set one key, pass "
                        "--provider, or use --mode fast for zero-token deterministic probes."
                    )
                provider, auto_model = auto
                if model is None:
                    model = auto_model
            if provider.strip().lower() == "cli:agy" and model is None:
                model = DEFAULT_AGY_MODEL
            llm_timeout = timeout_seconds or max(config.contract.timeout_seconds * 4.0, 180.0)
            resolved_client = build_model_client(
                provider,
                model=model,
                base_url=base_url,
                timeout_seconds=llm_timeout,
            )
            provider_label = provider
            model_label = model or f"{provider}-default"
        else:
            provider_label = provider or "custom_client"
            model_label = model or "custom"

    all_verdicts: list[ReplayVerdict] = []
    stages_run: list[str] = []
    stage_history: list[str] = []
    overturned_witness_names: list[str] = []
    overturned_witness_hashes: list[str] = []
    overturned_verdict_indices: list[int] = []
    total_in = 0
    total_out = 0
    overall = VerdictStatus.PASS
    failing_stage = ""
    failing_witness: WitnessScript | None = None
    summary = "All executed probes and auditors passed with zero contract violations."

    failing_target: TargetSpec = config.target
    multi_target = len(config.all_targets) > 1
    with tempfile.TemporaryDirectory(prefix="blindtrial_audit_") as td:
        eff_repo, eff_script, eff_data = prepare_staged_target(repo_dir, config.target, Path(td))

        # Layer 1: Zero-token deterministic probes (H03) across primary and any [[targets]]
        stages_run.append("H03_probes")
        passed_h03: tuple[str, ...] = ()
        for t_idx, t_spec in enumerate(config.all_targets):
            if t_idx == 0:
                t_eff_repo, t_eff_script, t_eff_data = eff_repo, eff_script, eff_data
            else:
                t_stage = Path(td) / f"extra_target_{t_idx}"
                t_stage.mkdir(parents=True, exist_ok=True)
                t_eff_repo, t_eff_script, t_eff_data = prepare_staged_target(
                    repo_dir, t_spec, t_stage
                )
            h03_verdicts, h03_witness, t_passed = _run_h03_stage(
                t_eff_repo,
                t_eff_script,
                t_eff_data,
                config,
                target_spec=t_spec,
                preferred_backend=chosen_backend,
                strict_isolation=strict_iso,
                docker_image=docker_image,
                require_digest_pin=require_digest_pin,
            )
            t_lbl = t_spec.name or f"target_{t_idx}"
            if multi_target:
                h03_verdicts = [
                    replace(v, witness_name=f"{t_lbl}:{v.witness_name}") for v in h03_verdicts
                ]
            all_verdicts.extend(h03_verdicts)
            if t_idx == 0:
                passed_h03 = t_passed
            if h03_witness is not None:
                overall = VerdictStatus.CONVICT
                failing_stage = "H03_probes"
                failing_witness = h03_witness
                failing_target = t_spec
                lbl_suffix = f" on target {t_lbl!r}" if multi_target else ""
                summary = (
                    f"Zero-token probe {h03_witness.name!r} ({h03_witness.failure_class.value}) "
                    f"convicted the repository{lbl_suffix} inside {chosen_backend.value}."
                )
                break
            if any(v.status == VerdictStatus.ERROR for v in h03_verdicts):
                err_v = next(v for v in h03_verdicts if v.status == VerdictStatus.ERROR)
                overall = VerdictStatus.ERROR
                failing_stage = "H03_probes"
                summary = f"H03 probe {err_v.witness_name!r} errored: {err_v.detail[:240]}"
                break
            if any(v.status == VerdictStatus.INCONCLUSIVE for v in h03_verdicts):
                inc_v = next(v for v in h03_verdicts if v.status == VerdictStatus.INCONCLUSIVE)
                overall = VerdictStatus.INCONCLUSIVE
                failing_stage = "H03_probes"
                summary = f"H03 probe {inc_v.witness_name!r} was inconclusive: {inc_v.detail[:240]}"
                break

        # Layer 2: Two-stage H08_confirm_H10 (strictly blind discovery + source confirmation)
        if overall == VerdictStatus.PASS and mode in {"standard", "deep"}:
            assert resolved_client is not None
            stages_run.append("H08_confirm_H10")
            h08_min_probes = (
                2 if (len(config.contract.disambiguated_rules) >= 2 and max_turns >= 2) else 1
            )
            out_h08 = run_h08_confirm_h10(
                eff_repo,
                config.contract,
                resolved_client,
                script_relpath=eff_script,
                data_relpath=eff_data,
                max_turns=max_turns,
                min_probes_before_stop=h08_min_probes,
                preferred_backend=chosen_backend,
                strict_isolation=strict_iso,
                require_target_execution=True,
                opaque_target=True,
                parallel_double_replay=True,
                docker_image=docker_image,
                require_digest_pin=require_digest_pin,
                fail_loud_on_zero_valid_probes=True,
                prompt_version="v1.0",
                already_passed_probes=passed_h03,
            )
            total_in += out_h08.input_tokens
            total_out += out_h08.output_tokens
            base_idx = len(all_verdicts)
            if out_h08.executed_verdicts:
                all_verdicts.extend(out_h08.executed_verdicts)
                if out_h08.status == VerdictStatus.PASS:
                    for offset, ev in enumerate(out_h08.executed_verdicts):
                        if ev.status == VerdictStatus.CONVICT:
                            overturned_witness_names.append(ev.witness_name)
                            overturned_witness_hashes.append(ev.witness_hash)
                            overturned_verdict_indices.append(base_idx + offset)
            elif out_h08.convicting_verdict is not None:
                all_verdicts.append(out_h08.convicting_verdict)
            stage_history.extend(f"[H08_confirm_H10] {line}" for line in out_h08.history)
            if out_h08.status == VerdictStatus.CONVICT:
                overall = VerdictStatus.CONVICT
                failing_stage = "H08_confirm_H10"
                failing_witness = out_h08.convicting_witness
                summary = out_h08.reason or "H08_confirm_H10 convicted the repository."
            elif out_h08.status == VerdictStatus.ERROR:
                overall = VerdictStatus.ERROR
                failing_stage = "H08_confirm_H10"
                summary = out_h08.reason or "H08_confirm_H10 encountered an error."
            elif out_h08.status == VerdictStatus.INCONCLUSIVE:
                overall = VerdictStatus.INCONCLUSIVE
                failing_stage = "H08_confirm_H10"
                summary = out_h08.reason or "H08_confirm_H10 produced an inconclusive verdict."

        # Layer 3: Cross-paradigm differential oracle (H02) in --mode deep
        if overall == VerdictStatus.PASS and mode == "deep":
            assert resolved_client is not None
            stages_run.append("H02_differential")
            out_h02 = run_differential_auditor(
                eff_repo,
                config.contract,
                resolved_client,
                script_relpath=eff_script,
                data_relpath=eff_data,
                max_turns=max_turns,
                preferred_backend=chosen_backend,
                strict_isolation=strict_iso,
                require_target_execution=True,
                opaque_target=True,
                parallel_double_replay=True,
                docker_image=docker_image,
                require_digest_pin=require_digest_pin,
                fail_loud_on_zero_valid_probes=True,
                prompt_version="v1.0",
            )
            total_in += out_h02.input_tokens
            total_out += out_h02.output_tokens
            if out_h02.executed_verdicts:
                all_verdicts.extend(out_h02.executed_verdicts)
            elif out_h02.convicting_verdict is not None:
                all_verdicts.append(out_h02.convicting_verdict)
            stage_history.extend(f"[H02_differential] {line}" for line in out_h02.history)
            if out_h02.status == VerdictStatus.CONVICT:
                overall = VerdictStatus.CONVICT
                failing_stage = "H02_differential"
                failing_witness = out_h02.convicting_witness
                summary = out_h02.reason or "H02_differential convicted the repository."
            elif out_h02.status == VerdictStatus.ERROR:
                overall = VerdictStatus.ERROR
                failing_stage = "H02_differential"
                summary = out_h02.reason or "H02_differential encountered an error."
            elif out_h02.status == VerdictStatus.INCONCLUSIVE:
                overall = VerdictStatus.INCONCLUSIVE
                failing_stage = "H02_differential"
                summary = out_h02.reason or "H02_differential produced an inconclusive verdict."

    if any(t_item.needs_adapter for t_item in config.all_targets):
        all_verdicts = [replace(v, repo_hash=real_repo_hash) for v in all_verdicts]

    exported_witness_code = (
        _self_contain_adapter_witness(failing_witness.code, failing_target)
        if failing_witness is not None
        else ""
    )
    saved_witness_str = ""
    if failing_witness is not None and save_witness_path is not None:
        save_witness_path.parent.mkdir(parents=True, exist_ok=True)
        save_witness_path.write_text(exported_witness_code, encoding="utf-8")
        saved_witness_str = str(save_witness_path)

    cert = AuditCertificate(
        contract_name=config.contract.name,
        contract_hash=config.contract.content_hash(),
        repo_hash=real_repo_hash,
        overall_status=overall,
        verdicts=tuple(all_verdicts),
    )
    return SingleRepoAuditReport(
        package_version=__version__,
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        repo_dir=str(repo_dir),
        config_path=str(cfg_path),
        mode=mode,
        provider=provider_label,
        model_name=model_label,
        backend=chosen_backend.value,
        backend_version=backend_ver,
        network_isolated=net_iso,
        overall_status=overall,
        stages_run=tuple(stages_run),
        certificate=cert,
        wall_seconds=round(time.monotonic() - t0, 3),
        input_tokens=total_in,
        output_tokens=total_out,
        failing_stage=failing_stage,
        failing_witness_name=failing_witness.name if failing_witness is not None else "",
        failing_witness_code=exported_witness_code,
        saved_witness_path=saved_witness_str,
        summary=summary,
        lint_findings=lint_findings,
        stage_history=tuple(stage_history),
        overturned_witness_names=tuple(overturned_witness_names),
        overturned_witness_hashes=tuple(overturned_witness_hashes),
        overturned_verdict_indices=tuple(overturned_verdict_indices),
    )


def render_audit_report_html(report: SingleRepoAuditReport) -> str:
    """Render a clean, self-contained HTML certificate report for one audited repository."""
    st = report.overall_status.value.upper()
    badge_bg = "#1e8449" if st == "PASS" else ("#b03a2e" if st == "CONVICT" else "#b7950b")
    overturned_idx_set = set(report.overturned_verdict_indices)
    overturned_hash_set = set(report.overturned_witness_hashes)
    overturned_name_set = set(report.overturned_witness_names)
    rows: list[str] = []
    for idx, v in enumerate(report.certificate.verdicts):
        m_str = ", ".join(f"{k}={val:.6g}" for k, val in sorted(v.metrics.items())[:6]) or "none"
        status_label = v.status.value.upper()
        if v.status == VerdictStatus.CONVICT:
            if overturned_idx_set:
                is_overturned = idx in overturned_idx_set
            elif overturned_hash_set:
                is_overturned = v.witness_hash in overturned_hash_set
            else:
                is_overturned = v.witness_name in overturned_name_set
            if is_overturned:
                status_label = "CONVICT (overturned by Stage 2)"
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(v.witness_name)}</code></td>"
            f"<td>{html.escape(v.failure_class.value)}</td>"
            f"<td><strong>{html.escape(status_label)}</strong></td>"
            f"<td>{v.reproducible_double_replay}</td>"
            f"<td>{v.target_invocations if v.target_invocations is not None else 'n/a'}</td>"
            f"<td><code>{html.escape(m_str)}</code></td>"
            f"<td>{v.wall_seconds:.2f}s</td>"
            "</tr>"
        )
    if not rows:
        rows.append('<tr><td colspan="7">No container verdicts recorded.</td></tr>')

    witness_block = ""
    if report.failing_witness_code:
        witness_block = (
            "<h2>Replayable Failing Witness Script</h2>"
            f"<p>Stage: <code>{html.escape(report.failing_stage)}</code>, "
            f"witness: <code>{html.escape(report.failing_witness_name)}</code></p>"
            f"<pre><code>{html.escape(report.failing_witness_code)}</code></pre>"
        )

    lint_block = ""
    if report.lint_findings:
        items = "".join(
            f"<li><strong>{html.escape(f.severity.upper())}</strong> "
            f"(<code>{html.escape(f.code)}</code>): {html.escape(f.message)}</li>"
            for f in report.lint_findings
        )
        lint_block = f"<h2>Contract Lint Notes</h2><ul>{items}</ul>"

    trace_block = ""
    if report.stage_history:
        trace_items = "".join(
            f"<li><code>{html.escape(line)}</code></li>" for line in report.stage_history
        )
        trace_block = f"<h2>Auditor Turn Trace</h2><ul>{trace_items}</ul>"

    provider_item = ""
    if report.provider and report.provider != "none":
        provider_item = (
            f"<li>Provider / model: <code>{html.escape(report.provider)}</code> "
            f"(<code>{html.escape(report.model_name)}</code>)</li>\n"
        )

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        f"<title>BlindTrial Certificate: {html.escape(report.certificate.contract_name)}</title>\n"
        "<style>\n"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:28px auto;"
        "padding:0 20px;color:#1a1a1a;line-height:1.55;background:#fafafa;}\n"
        ".card{background:#fff;border:1px solid #d9dee3;border-radius:10px;padding:24px 28px;}\n"
        f".badge{{display:inline-block;padding:4px 12px;border-radius:999px;color:#fff;"
        f"font-weight:700;background:{badge_bg};font-size:13px;}}\n"
        "table{width:100%;border-collapse:collapse;font-size:13px;margin:14px 0;}\n"
        "th,td{border-bottom:1px solid #e1e5ea;padding:8px;text-align:left;}\n"
        "th{background:#f2f5f8;}\n"
        "pre{background:#111827;color:#f3f4f6;padding:14px;border-radius:8px;overflow-x:auto;"
        "font-size:12px;}\n"
        "code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:0.9em;}\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        '<div class="card">\n'
        f'<span class="badge">{html.escape(st)}</span>\n'
        f"<h1>BlindTrial Audit Certificate: {html.escape(report.certificate.contract_name)}</h1>\n"
        f"<p>{html.escape(report.summary)}</p>\n"
        "<h2>Provenance and Isolation</h2>\n"
        "<ul>\n"
        f"<li>Timestamp (UTC): <code>{html.escape(report.timestamp_utc)}</code></li>\n"
        f"<li>Mode and stages: <code>{html.escape(report.mode)}</code> "
        f"({html.escape(', '.join(report.stages_run))})</li>\n"
        + provider_item
        + f"<li>Backend: <code>{html.escape(report.backend)}</code> "
        f"(<code>{html.escape(report.backend_version)}</code>, "
        f"network_isolated=<code>{report.network_isolated}</code>)</li>\n"
        f"<li>Repository SHA-256: <code>{html.escape(report.certificate.repo_hash)}</code></li>\n"
        f"<li>Contract SHA-256: <code>{html.escape(report.certificate.contract_hash)}</code></li>\n"
        f"<li>Wall time: <code>{report.wall_seconds:.2f}s</code>, "
        f"tokens: <code>{report.input_tokens:,}</code> in / "
        f"<code>{report.output_tokens:,}</code> out</li>\n"
        "</ul>\n"
        "<h2>Executed Container Verdicts</h2>\n"
        "<table><thead><tr>"
        "<th>Witness</th><th>Failure Class</th><th>Status</th><th>2x Replay</th>"
        "<th>Target Calls</th><th>Metrics</th><th>Wall</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>\n"
        + witness_block
        + trace_block
        + lint_block
        + "</div>\n"
        "</body>\n"
        "</html>\n"
    )


def render_github_step_summary(report: SingleRepoAuditReport | dict[str, object]) -> str:
    """Render a compact Markdown summary table for GitHub Actions `$GITHUB_STEP_SUMMARY`."""
    data = asdict(report) if isinstance(report, SingleRepoAuditReport) else dict(report)
    raw_status = str(data.get("overall_status", "error")).strip().upper()
    cert = data.get("certificate")
    cert_map = cert if isinstance(cert, dict) else {}
    contract_name = str(cert_map.get("contract_name", "repository"))
    repo_hash = str(cert_map.get("repo_hash", ""))
    backend = str(data.get("backend", "unknown"))
    backend_ver = str(data.get("backend_version", ""))
    net_iso = bool(data.get("network_isolated", False))
    mode = str(data.get("mode", "fast"))
    raw_wall = data.get("wall_seconds", 0.0)
    wall_s = float(raw_wall) if isinstance(raw_wall, (int, float)) else 0.0
    summary = str(data.get("summary", ""))
    verdicts_raw = cert_map.get("verdicts", [])
    verdicts = verdicts_raw if isinstance(verdicts_raw, list) else []

    if raw_status == "PASS":
        badge = "PASS"
    elif raw_status == "CONVICT":
        badge = "CONVICT (EXIT 42)"
    else:
        badge = raw_status
    hash_cell = f"`{repo_hash[:16]}`" if repo_hash else "`n/a`"
    lines = [
        f"## BlindTrial Scientific Audit: `{badge}` (`{contract_name}`)",
        "",
        summary,
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Mode | `{mode}` |",
        f"| Isolation backend | `{backend}` (`{backend_ver}`, network_isolated=`{net_iso}`) |",
        f"| Repository SHA-256 | {hash_cell} |",
        f"| Wall time | `{wall_s:.2f}s` |",
        f"| Executed witnesses | `{len(verdicts)}` |",
        "",
    ]
    if verdicts:
        lines.extend(
            [
                "| Witness | Failure Class | Verdict | Double Replay | Wall |",
                "| :--- | :--- | :--- | :---: | ---: |",
            ]
        )
        for v in verdicts:
            if not isinstance(v, dict):
                continue
            wname = str(v.get("witness_name", ""))
            fcls = str(v.get("failure_class", ""))
            vst = str(v.get("status", "")).upper()
            dbl = str(bool(v.get("reproducible_double_replay", False)))
            raw_vw = v.get("wall_seconds", 0.0)
            vw = float(raw_vw) if isinstance(raw_vw, (int, float)) else 0.0
            lines.append(f"| `{wname}` | `{fcls}` | **{vst}** | `{dbl}` | `{vw:.2f}s` |")
        lines.append("")
    saved_w = str(data.get("saved_witness_path", ""))
    if raw_status == "CONVICT" and saved_w:
        lines.append(
            f"Replay locally: `blindtrial verify-witness . {saved_w} "
            "--opaque-target --require-target-execution`"
        )
        lines.append("")
    return "\n".join(lines)
