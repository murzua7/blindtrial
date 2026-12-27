"""Standard `blindtrial.toml` configuration loader, serializer, and contract linter.

Uses only Python 3.12 standard library (`tomllib`), keeping zero runtime dependencies.
Fails loud on unknown keys, path traversal, invalid bounds, or ambiguous target specs.
"""

from __future__ import annotations

import json
import re
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from blindtrial.spec import DomainKind, ExperimentContract

DEFAULT_CONFIG_FILENAME = "blindtrial.toml"
_ENTRYPOINT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_VAGUE_RULE_RE = re.compile(
    r"\b(?:roughly|approximately|around|etc\.?|usually|standard way|somehow|maybe)\b",
    re.IGNORECASE,
)

_ALLOWED_TOP_SECTIONS: frozenset[str] = frozenset({"project", "target", "targets", "invariants"})
_ALLOWED_PROJECT_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "domain",
        "primary_metric",
        "methods_summary",
        "timeout_seconds",
        "numeric_tolerance",
        "leakage_tolerance",
        "seed_stability_tolerance",
    }
)
_ALLOWED_TARGET_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "script",
        "command",
        "entrypoint",
        "data",
        "env",
        "csv_scale_cols",
        "seed",
        "forbidden_globs",
    }
)
_ALLOWED_INVARIANT_KEYS: frozenset[str] = frozenset(
    {
        "is_time_series",
        "is_scale_invariant",
        "is_row_order_invariant",
        "prefix_invariant_metrics",
        "prefix_cutoff_row",
        "future_tail_fraction",
        "metric_bounds",
        "disambiguated_rules",
    }
)


def _validate_safe_relpath(raw: str, *, field_name: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty relative path")
    p = Path(cleaned)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(
            f"{field_name} must be a safe relative path inside the repository, got {raw!r}"
        )
    return p.as_posix()


@dataclass(frozen=True)
class TargetSpec:
    """How BlindTrial invokes a researcher's pipeline inside an isolated container."""

    script: str | None = "run.py"
    command: tuple[str, ...] = ()
    entrypoint: str | None = None
    data: str = "data.csv"
    env: tuple[tuple[str, str], ...] = ()
    csv_scale_cols: tuple[str, ...] = ()
    seed: int = 0
    forbidden_globs: tuple[str, ...] = ()
    name: str = ""

    def __post_init__(self) -> None:
        modes_set = sum(
            [
                1 if (self.script is not None and self.script.strip()) else 0,
                1 if bool(self.command) else 0,
                1 if (self.entrypoint is not None and self.entrypoint.strip()) else 0,
            ]
        )
        if modes_set != 1:
            raise ValueError(
                "TargetSpec must specify exactly one of `script`, `command`, or `entrypoint`"
            )
        if self.script is not None:
            _validate_safe_relpath(self.script, field_name="target.script")
        if self.command:
            for idx, tok in enumerate(self.command):
                if not isinstance(tok, str) or not tok.strip():
                    raise ValueError(f"target.command[{idx}] must be a non-empty string")
        if self.entrypoint is not None and not _ENTRYPOINT_RE.match(self.entrypoint.strip()):
            raise ValueError(
                f"target.entrypoint must match 'module.path:callable_name', got {self.entrypoint!r}"
            )
        _validate_safe_relpath(self.data, field_name="target.data")
        for k, v in self.env:
            if not _ENV_KEY_RE.match(k):
                raise ValueError(f"Invalid target.env variable name: {k!r}")
            if not isinstance(v, str):
                raise ValueError(f"target.env[{k!r}] must be a string")
        for col in self.csv_scale_cols:
            if not col.strip():
                raise ValueError("target.csv_scale_cols entries must be non-empty")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"target.seed must be an integer, got {self.seed!r}")
        for pat in self.forbidden_globs:
            if not pat.strip():
                raise ValueError("target.forbidden_globs entries must be non-empty")

    @property
    def needs_adapter(self) -> bool:
        """True when BlindTrial must inject its lightweight ephemeral adapter shim."""
        return bool(self.command) or (self.entrypoint is not None) or bool(self.env)


@dataclass(frozen=True)
class ProjectConfig:
    """Complete parsed `blindtrial.toml` configuration for auditing one repository."""

    contract: ExperimentContract
    target: TargetSpec
    source_path: Path | None = None
    extra_targets: tuple[TargetSpec, ...] = ()

    @property
    def all_targets(self) -> tuple[TargetSpec, ...]:
        """All configured targets (single `[target]` or multi-target `[[targets]]` suite)."""
        return (self.target, *self.extra_targets)


@dataclass(frozen=True)
class LintFinding:
    """Actionable contract or setup diagnostic surfaced before auditing."""

    severity: str  # "error" or "warning"
    code: str
    message: str


def _expect_str(mapping: dict[str, Any], key: str, *, section: str, required: bool = True) -> str:
    val = mapping.get(key)
    if val is None:
        if required:
            raise ValueError(f"Missing required key [{section}].{key} in blindtrial.toml")
        return ""
    if not isinstance(val, str):
        raise ValueError(f"[{section}].{key} must be a string, got {type(val).__name__}")
    return val


def _expect_bool(mapping: dict[str, Any], key: str, *, section: str, default: bool) -> bool:
    val = mapping.get(key, default)
    if not isinstance(val, bool):
        raise ValueError(f"[{section}].{key} must be a boolean, got {type(val).__name__}")
    return val


def _expect_opt_float(
    mapping: dict[str, Any], key: str, *, section: str, default: float | None = None
) -> float | None:
    if key not in mapping or mapping[key] is None:
        return default
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"[{section}].{key} must be a number, got {type(val).__name__}")
    return float(val)


def _expect_opt_int(
    mapping: dict[str, Any], key: str, *, section: str, default: int | None = None
) -> int | None:
    if key not in mapping or mapping[key] is None:
        return default
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"[{section}].{key} must be an integer, got {type(val).__name__}")
    return int(val)


def _expect_str_tuple(
    mapping: dict[str, Any], key: str, *, section: str
) -> tuple[str, ...]:
    val = mapping.get(key, [])
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ValueError(f"[{section}].{key} must be a list of strings")
    return tuple(x.strip() for x in val)


def resolve_config_path(repo_or_toml: Path) -> tuple[Path, Path]:
    """Resolve `(repo_dir, config_path)` from either a directory or explicit `.toml` file."""
    p = repo_or_toml.resolve()
    if p.is_file():
        return p.parent, p
    if p.is_dir():
        return p, p / DEFAULT_CONFIG_FILENAME
    raise FileNotFoundError(f"Path does not exist: {repo_or_toml}")


def _parse_target_table(tgt: dict[str, Any], *, section: str) -> TargetSpec:
    unknown_tgt = set(tgt.keys()) - _ALLOWED_TARGET_KEYS
    if unknown_tgt:
        raise ValueError(f"Unknown key(s) in [{section}]: {sorted(unknown_tgt)}")
    has_script = "script" in tgt and tgt["script"] is not None
    has_cmd = "command" in tgt and tgt["command"] is not None
    has_ep = "entrypoint" in tgt and tgt["entrypoint"] is not None
    script_val: str | None = None
    cmd_val: tuple[str, ...] = ()
    ep_val: str | None = None
    if has_script:
        script_val = _validate_safe_relpath(
            _expect_str(tgt, "script", section=section), field_name=f"{section}.script"
        )
    if has_cmd:
        raw_cmd = tgt["command"]
        if not isinstance(raw_cmd, list) or not raw_cmd or not all(
            isinstance(x, str) for x in raw_cmd
        ):
            raise ValueError(f"[{section}].command must be a non-empty list of strings")
        cmd_val = tuple(raw_cmd)
    if has_ep:
        ep_val = _expect_str(tgt, "entrypoint", section=section).strip()
    if not (has_script or has_cmd or has_ep):
        script_val = "run.py"

    data_val = _validate_safe_relpath(
        _expect_str(tgt, "data", section=section, required=False) or "data.csv",
        field_name=f"{section}.data",
    )
    raw_env = tgt.get("env", {})
    if not isinstance(raw_env, dict):
        raise ValueError(f"[{section}].env must be a table of string key/value pairs")
    env_pairs: list[tuple[str, str]] = []
    for ek, ev in sorted(raw_env.items()):
        if not isinstance(ev, str):
            raise ValueError(f"[{section}].env.{ek} must be a string, got {type(ev).__name__}")
        env_pairs.append((str(ek), ev))

    raw_seed = tgt.get("seed", 0)
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        raise ValueError(f"[{section}].seed must be an integer, got {raw_seed!r}")
    name_val = _expect_str(tgt, "name", section=section, required=False).strip()
    return TargetSpec(
        script=script_val,
        command=cmd_val,
        entrypoint=ep_val,
        data=data_val,
        env=tuple(env_pairs),
        csv_scale_cols=_expect_str_tuple(tgt, "csv_scale_cols", section=section),
        seed=raw_seed,
        forbidden_globs=_expect_str_tuple(tgt, "forbidden_globs", section=section),
        name=name_val,
    )


def load_project_config(repo_or_toml: Path) -> ProjectConfig:
    """Load and strictly validate `blindtrial.toml`."""
    _, cfg_path = resolve_config_path(repo_or_toml)
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {cfg_path}. "
            "Run `blindtrial init <repo>` to generate a starter blindtrial.toml."
        )
    raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("blindtrial.toml root must be a TOML table")
    unknown_top = set(raw.keys()) - _ALLOWED_TOP_SECTIONS
    if unknown_top:
        raise ValueError(
            f"Unknown top-level section(s) in {cfg_path.name}: {sorted(unknown_top)}; "
            f"allowed: {sorted(_ALLOWED_TOP_SECTIONS)}"
        )

    proj = raw.get("project")
    if not isinstance(proj, dict):
        raise ValueError(f"Missing required [project] table in {cfg_path.name}")
    unknown_proj = set(proj.keys()) - _ALLOWED_PROJECT_KEYS
    if unknown_proj:
        raise ValueError(f"Unknown key(s) in [project]: {sorted(unknown_proj)}")

    if "target" in raw and "targets" in raw:
        raise ValueError("Specify either [target] or [[targets]] in blindtrial.toml, not both")

    inv = raw["invariants"] if "invariants" in raw else {}
    if not isinstance(inv, dict):
        raise ValueError("[invariants] must be a TOML table")
    unknown_inv = set(inv.keys()) - _ALLOWED_INVARIANT_KEYS
    if unknown_inv:
        raise ValueError(f"Unknown key(s) in [invariants]: {sorted(unknown_inv)}")

    domain_raw = _expect_str(proj, "domain", section="project")
    try:
        domain = DomainKind(domain_raw.strip())
    except ValueError as exc:
        allowed_domains = [d.value for d in DomainKind]
        raise ValueError(
            f"Invalid [project].domain {domain_raw!r}; expected one of {allowed_domains}"
        ) from exc

    raw_bounds = inv.get("metric_bounds", [])
    if not isinstance(raw_bounds, list):
        raise ValueError("[invariants].metric_bounds must be a list of inline tables")
    parsed_bounds: list[tuple[str, float | None, float | None]] = []
    for idx, entry in enumerate(raw_bounds):
        if not isinstance(entry, dict):
            raise ValueError(f"[invariants].metric_bounds[{idx}] must be a table")
        unknown_b = set(entry.keys()) - {"metric", "min", "max"}
        if unknown_b:
            raise ValueError(
                f"Unknown key(s) in metric_bounds[{idx}]: {sorted(unknown_b)}; "
                "allowed: ['max', 'metric', 'min']"
            )
        m_name = _expect_str(entry, "metric", section=f"invariants.metric_bounds[{idx}]")
        lo = _expect_opt_float(entry, "min", section=f"invariants.metric_bounds[{idx}]")
        hi = _expect_opt_float(entry, "max", section=f"invariants.metric_bounds[{idx}]")
        parsed_bounds.append((m_name.strip(), lo, hi))

    timeout_val = _expect_opt_float(proj, "timeout_seconds", section="project", default=30.0)
    num_tol = _expect_opt_float(proj, "numeric_tolerance", section="project", default=1e-8)
    leak_tol = _expect_opt_float(proj, "leakage_tolerance", section="project", default=0.0)
    seed_tol = _expect_opt_float(proj, "seed_stability_tolerance", section="project", default=None)
    assert timeout_val is not None and num_tol is not None and leak_tol is not None

    contract = ExperimentContract(
        name=_expect_str(proj, "name", section="project").strip(),
        domain=domain,
        methods_summary=_expect_str(proj, "methods_summary", section="project").strip(),
        primary_metric=_expect_str(proj, "primary_metric", section="project").strip(),
        is_time_series=_expect_bool(inv, "is_time_series", section="invariants", default=False),
        is_scale_invariant=_expect_bool(
            inv, "is_scale_invariant", section="invariants", default=False
        ),
        is_row_order_invariant=_expect_bool(
            inv, "is_row_order_invariant", section="invariants", default=False
        ),
        prefix_invariant_metrics=_expect_str_tuple(
            inv, "prefix_invariant_metrics", section="invariants"
        ),
        prefix_cutoff_row=_expect_opt_int(inv, "prefix_cutoff_row", section="invariants"),
        future_tail_fraction=_expect_opt_float(
            inv, "future_tail_fraction", section="invariants"
        ),
        metric_bounds=tuple(parsed_bounds),
        disambiguated_rules=_expect_str_tuple(inv, "disambiguated_rules", section="invariants"),
        leakage_tolerance=leak_tol,
        numeric_tolerance=num_tol,
        timeout_seconds=timeout_val,
        seed_stability_tolerance=seed_tol,
    )

    if "targets" in raw:
        raw_targets = raw["targets"]
        if (
            not isinstance(raw_targets, list)
            or not raw_targets
            or not all(isinstance(item, dict) for item in raw_targets)
        ):
            raise ValueError("[[targets]] must be a non-empty array of TOML tables")
        parsed_targets = [
            _parse_target_table(item, section=f"targets[{idx}]")
            for idx, item in enumerate(raw_targets)
        ]
        seen_names: set[str] = set()
        for pt in parsed_targets:
            if pt.name:
                if pt.name in seen_names:
                    raise ValueError(f"Duplicate target name {pt.name!r} in [[targets]]")
                seen_names.add(pt.name)
        return ProjectConfig(
            contract=contract,
            target=parsed_targets[0],
            source_path=cfg_path,
            extra_targets=tuple(parsed_targets[1:]),
        )

    tgt = raw["target"] if "target" in raw else {}
    if not isinstance(tgt, dict):
        raise ValueError("[target] must be a TOML table")
    target = _parse_target_table(tgt, section="target")
    return ProjectConfig(contract=contract, target=target, source_path=cfg_path)


def _toml_str(val: str) -> str:
    return json.dumps(val, ensure_ascii=False)


def _toml_str_list(vals: tuple[str, ...]) -> str:
    if not vals:
        return "[]"
    return "[" + ", ".join(_toml_str(v) for v in vals) + "]"


def _toml_float(val: float) -> str:
    """Format an IEEE-754 float with full round-trip precision for TOML."""
    return repr(float(val))


def render_project_config_toml(
    config: ProjectConfig,
    *,
    observed_metrics: dict[str, float] | None = None,
    review_notes: tuple[str, ...] = (),
) -> str:
    """Serialize a `ProjectConfig` into a clean, well-commented `blindtrial.toml`."""
    c = config.contract
    t = config.target
    lines: list[str] = [
        "# BlindTrial repository configuration (https://github.com/murzua7/blindtrial)",
        "# Run `blindtrial doctor .` to check setup and `blindtrial audit .` to run probes.",
    ]
    for note in review_notes:
        note_lines = note.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        for idx, note_ln in enumerate(note_lines):
            prefix = "# NOTE: " if idx == 0 else "#       "
            lines.append(f"{prefix}{note_ln}")
    if observed_metrics:
        preview = ", ".join(f"{k}={v:.6g}" for k, v in sorted(observed_metrics.items())[:8])
        lines.append(f"# Observed baseline metrics: {preview}")
    lines.extend(
        [
            "",
            "[project]",
            f"name = {_toml_str(c.name)}",
            f"domain = {_toml_str(c.domain.value)}",
            f"primary_metric = {_toml_str(c.primary_metric)}",
            f"methods_summary = {_toml_str(c.methods_summary)}",
            f"timeout_seconds = {_toml_float(c.timeout_seconds)}",
            f"numeric_tolerance = {_toml_float(c.numeric_tolerance)}",
            f"leakage_tolerance = {_toml_float(c.leakage_tolerance)}",
        ]
    )
    if c.seed_stability_tolerance is not None:
        lines.append(f"seed_stability_tolerance = {_toml_float(c.seed_stability_tolerance)}")

    def _append_target_lines(header: str, tgt: TargetSpec) -> None:
        lines.extend(["", header])
        if tgt.name:
            lines.append(f"name = {_toml_str(tgt.name)}")
        if tgt.script is not None:
            lines.append(f"script = {_toml_str(tgt.script)}")
        elif tgt.command:
            lines.append(f"command = {_toml_str_list(tgt.command)}")
        elif tgt.entrypoint is not None:
            lines.append(f"entrypoint = {_toml_str(tgt.entrypoint)}")
        lines.append(f"data = {_toml_str(tgt.data)}")
        lines.append(f"seed = {tgt.seed}")
        if tgt.csv_scale_cols:
            lines.append(f"csv_scale_cols = {_toml_str_list(tgt.csv_scale_cols)}")
        if tgt.forbidden_globs:
            lines.append(f"forbidden_globs = {_toml_str_list(tgt.forbidden_globs)}")
        if tgt.env:
            env_items = ", ".join(f"{k} = {_toml_str(v)}" for k, v in tgt.env)
            lines.append(f"env = {{ {env_items} }}")

    if config.extra_targets:
        for tgt_item in config.all_targets:
            _append_target_lines("[[targets]]", tgt_item)
    else:
        _append_target_lines("[target]", t)

    lines.extend(
        [
            "",
            "[invariants]",
            f"is_time_series = {'true' if c.is_time_series else 'false'}",
            f"is_scale_invariant = {'true' if c.is_scale_invariant else 'false'}",
            f"is_row_order_invariant = {'true' if c.is_row_order_invariant else 'false'}",
            f"prefix_invariant_metrics = {_toml_str_list(c.prefix_invariant_metrics)}",
        ]
    )
    if c.prefix_cutoff_row is not None:
        lines.append(f"prefix_cutoff_row = {c.prefix_cutoff_row}")
    if c.future_tail_fraction is not None:
        lines.append(f"future_tail_fraction = {_toml_float(c.future_tail_fraction)}")
    if c.metric_bounds:
        lines.append("metric_bounds = [")
        for m_name, lo, hi in c.metric_bounds:
            parts = [f"metric = {_toml_str(m_name)}"]
            if lo is not None:
                parts.append(f"min = {_toml_float(lo)}")
            if hi is not None:
                parts.append(f"max = {_toml_float(hi)}")
            lines.append("  { " + ", ".join(parts) + " },")
        lines.append("]")
    else:
        lines.append("metric_bounds = []")

    if c.disambiguated_rules:
        lines.append("disambiguated_rules = [")
        for rule in c.disambiguated_rules:
            lines.append(f"  {_toml_str(rule)},")
        lines.append("]")
    else:
        lines.append("disambiguated_rules = []")

    return "\n".join(lines) + "\n"


def lint_project_config(repo_dir: Path, config: ProjectConfig) -> tuple[LintFinding, ...]:
    """Inspect a `ProjectConfig` against `repo_dir` for broken paths or ambiguous contract text."""
    findings: list[LintFinding] = []
    c = config.contract
    t = config.target

    for idx, t_item in enumerate(config.all_targets):
        t_lbl = t_item.name or (f"targets[{idx}]" if config.extra_targets else "target")
        data_path = repo_dir / t_item.data
        if not data_path.is_file():
            findings.append(
                LintFinding(
                    severity="error",
                    code="missing_data_file",
                    message=f"Configured {t_lbl}.data file does not exist: {t_item.data}",
                )
            )

        if t_item.script is not None:
            script_path = repo_dir / t_item.script
            if not script_path.is_file():
                findings.append(
                    LintFinding(
                        severity="error",
                        code="missing_target_script",
                        message=f"Configured {t_lbl}.script file does not exist: {t_item.script}",
                    )
                )
        elif t_item.command:
            exe = t_item.command[0]
            if exe not in {"python", "python3"}:
                local_exe = repo_dir / exe
                if not local_exe.is_file() and shutil.which(exe) is None:
                    findings.append(
                        LintFinding(
                            severity="error",
                            code="missing_command_executable",
                            message=f"Command executable {exe!r} not found in repo or PATH",
                        )
                    )

    if len(c.methods_summary) < 30 or "TODO" in c.methods_summary.upper():
        findings.append(
            LintFinding(
                severity="warning",
                code="vague_methods_summary",
                message=(
                    "methods_summary is short or contains TODO; write 1 to 2 exact sentences "
                    "stating the estimator, split, and output metric to reduce false alarms"
                ),
            )
        )
    if c.is_time_series and c.is_row_order_invariant:
        findings.append(
            LintFinding(
                severity="warning",
                code="conflicting_time_series_invariance",
                message=(
                    "Both is_time_series=true and is_row_order_invariant=true are set; "
                    "row-permutation probes are automatically skipped for time series"
                ),
            )
        )
    if c.is_scale_invariant and not t.csv_scale_cols:
        findings.append(
            LintFinding(
                severity="warning",
                code="missing_csv_scale_cols",
                message=(
                    "is_scale_invariant=true without target.csv_scale_cols disables the "
                    "zero-token scale invariance probe"
                ),
            )
        )
    if (
        c.is_time_series
        and c.prefix_invariant_metrics
        and c.prefix_cutoff_row is None
        and c.future_tail_fraction is None
    ):
        findings.append(
            LintFinding(
                severity="warning",
                code="default_future_tail_split",
                message=(
                    "prefix_invariant_metrics is set on a time series without prefix_cutoff_row "
                    "or future_tail_fraction; the zero-token probe defaults to perturbing the "
                    "second 50% of CSV rows, so set prefix_cutoff_row (0-based first future row) "
                    "or future_tail_fraction (e.g. 0.2) if training uses more than 50% of rows"
                ),
            )
        )
    if not c.metric_bounds:
        findings.append(
            LintFinding(
                severity="warning",
                code="no_metric_bounds",
                message=(
                    "No [invariants].metric_bounds declared; add mathematical bounds "
                    "(such as [0, 1] for probabilities or >= 0 for errors) to unlock zero-token "
                    "bounds checks"
                ),
            )
        )
    else:
        seen_bounds: dict[str, int] = {}
        for m_name, _lo, _hi in c.metric_bounds:
            seen_bounds[m_name] = seen_bounds.get(m_name, 0) + 1
        for m_name, cnt in sorted(seen_bounds.items()):
            if cnt > 1:
                findings.append(
                    LintFinding(
                        severity="warning",
                        code="duplicate_metric_bounds",
                        message=(
                            f"metric_bounds declares {cnt} entries for {m_name!r}; "
                            "consolidate into a single [min, max] interval"
                        ),
                    )
                )
    for idx, rule in enumerate(c.disambiguated_rules):
        if _VAGUE_RULE_RE.search(rule):
            findings.append(
                LintFinding(
                    severity="warning",
                    code="vague_disambiguated_rule",
                    message=(
                        f"disambiguated_rules[{idx}] uses imprecise phrasing ({rule!r}); "
                        "state exact formulas, denominators, or tie-break conventions"
                    ),
                )
            )
    return tuple(findings)
