"""Pure domain contracts, provenance hashing, and fail-loud numeric validation.

Dependencies point strictly inward: this module imports only the Python standard library.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

MAX_METRIC_KEYS = 32
MAX_METRIC_KEY_LENGTH = 64
_METRIC_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class DomainKind(StrEnum):
    MACHINE_LEARNING = "machine_learning"
    ECONOMETRICS = "econometrics"
    AGENT_BASED_MODEL = "agent_based_model"


class FailureClass(StrEnum):
    NULL_SURVIVAL = "null_survival"
    SYMMETRY_VIOLATION = "symmetry_violation"
    HOLDOUT_LEAKAGE = "holdout_leakage"
    IDENTITY_VIOLATION = "identity_violation"
    POSITIVE_CONTROL_FAILURE = "positive_control_failure"
    FORMULA_OR_LAG = "formula_or_lag"


class VerdictStatus(StrEnum):
    PASS = "pass"
    CONVICT = "convict"
    INCONCLUSIVE = "inconclusive"
    ERROR = "error"


def _is_finite_real(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def assert_finite_mapping(metrics: dict[str, Any], context: str = "metrics") -> dict[str, float]:
    """Validate bounded safe keys and finite float values; fail loud on NaN, Inf, or bool."""
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError(f"{context} must be a non-empty mapping")
    if len(metrics) > MAX_METRIC_KEYS:
        raise ValueError(
            f"{context} has {len(metrics)} keys; maximum allowed is {MAX_METRIC_KEYS}"
        )
    cleaned: dict[str, float] = {}
    for raw_key, value in metrics.items():
        key = str(raw_key)
        if not key or len(key) > MAX_METRIC_KEY_LENGTH or not _METRIC_KEY_RE.match(key):
            raise ValueError(
                f"{context} key {key!r} violates safe identifier rules "
                f"(len <= {MAX_METRIC_KEY_LENGTH}, [A-Za-z0-9_.-]+)"
            )
        if key in cleaned:
            raise ValueError(f"{context} contains duplicate normalized key {key!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{context}[{key!r}] must be a finite number, got {value!r}")
        try:
            fval = float(value)
        except OverflowError as exc:
            raise ValueError(f"{context}[{key!r}] overflows float64: {value!r}") from exc
        if not math.isfinite(fval):
            raise ValueError(f"{context}[{key!r}] is non-finite ({fval!r}); silent NaN/Inf refused")
        cleaned[key] = fval
    return cleaned


def hash_text(text: str) -> str:
    """Return canonical SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_file(path: Path) -> str:
    """Return SHA-256 hex digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_directory(root: Path) -> str:
    """Return deterministic SHA-256 digest over all relative file paths and contents under root."""
    if not root.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    digest = hashlib.sha256()
    ignore_parts = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and not (set(p.relative_to(root).parts) & ignore_parts)
    )
    for file_path in files:
        rel = file_path.relative_to(root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(hash_file(file_path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True)
class ExperimentContract:
    """Short human-approved scientific contract approved without reading source code."""

    name: str
    domain: DomainKind
    methods_summary: str
    primary_metric: str
    is_time_series: bool = False
    is_scale_invariant: bool = False
    disambiguated_rules: tuple[str, ...] = ()
    leakage_tolerance: float = 0.0
    numeric_tolerance: float = 1e-8
    timeout_seconds: float = 30.0
    seed_stability_tolerance: float | None = None
    is_row_order_invariant: bool = False
    prefix_invariant_metrics: tuple[str, ...] = ()
    prefix_cutoff_row: int | None = None
    future_tail_fraction: float | None = None
    metric_bounds: tuple[tuple[str, float | None, float | None], ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Contract name must be non-empty")
        if not self.methods_summary.strip():
            raise ValueError("methods_summary must be non-empty")
        if not self.primary_metric.strip():
            raise ValueError("primary_metric must be non-empty")
        if len(self.disambiguated_rules) > 5:
            raise ValueError(
                "disambiguated_rules is capped at 5 choices to protect human review time"
            )
        if not _is_finite_real(self.leakage_tolerance) or self.leakage_tolerance < 0.0:
            raise ValueError("leakage_tolerance must be a finite real number >= 0")
        if not _is_finite_real(self.numeric_tolerance) or self.numeric_tolerance < 0.0:
            raise ValueError("numeric_tolerance must be a finite real number >= 0")
        if not _is_finite_real(self.timeout_seconds) or self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be a finite real number > 0")
        if self.seed_stability_tolerance is not None and (
            not _is_finite_real(self.seed_stability_tolerance)
            or self.seed_stability_tolerance < 0.0
        ):
            raise ValueError("seed_stability_tolerance must be None or a finite real number >= 0")
        for p_name in self.prefix_invariant_metrics:
            if not p_name.strip():
                raise ValueError("prefix_invariant_metrics entries must be non-empty")
        if self.prefix_cutoff_row is not None and self.future_tail_fraction is not None:
            raise ValueError(
                "Specify at most one of prefix_cutoff_row or future_tail_fraction, not both"
            )
        if self.prefix_cutoff_row is not None and (
            isinstance(self.prefix_cutoff_row, bool)
            or not isinstance(self.prefix_cutoff_row, int)
            or self.prefix_cutoff_row < 1
        ):
            raise ValueError("prefix_cutoff_row must be an integer >= 1 when set")
        if self.future_tail_fraction is not None and (
            not _is_finite_real(self.future_tail_fraction)
            or not (0.0 < float(self.future_tail_fraction) < 1.0)
        ):
            raise ValueError(
                "future_tail_fraction must be a finite number strictly between 0 and 1"
            )
        bound_intervals: dict[str, tuple[float | None, float | None]] = {}
        for m_name, lo, hi in self.metric_bounds:
            if not m_name.strip():
                raise ValueError("metric_bounds metric name must be non-empty")
            if lo is None and hi is None:
                raise ValueError(f"metric_bounds[{m_name!r}] must specify at least one bound")
            if lo is not None and not _is_finite_real(lo):
                raise ValueError(f"metric_bounds[{m_name!r}] lower bound must be finite")
            if hi is not None and not _is_finite_real(hi):
                raise ValueError(f"metric_bounds[{m_name!r}] upper bound must be finite")
            if lo is not None and hi is not None and lo > hi:
                raise ValueError(f"metric_bounds[{m_name!r}] lower bound > upper bound")
            prev_lo, prev_hi = bound_intervals.get(m_name, (None, None))
            eff_lo = lo if prev_lo is None else (prev_lo if lo is None else max(prev_lo, lo))
            eff_hi = hi if prev_hi is None else (prev_hi if hi is None else min(prev_hi, hi))
            if eff_lo is not None and eff_hi is not None and eff_lo > eff_hi:
                raise ValueError(
                    f"metric_bounds[{m_name!r}] has contradictory intervals with empty "
                    f"intersection (effective min {eff_lo} > effective max {eff_hi})"
                )
            bound_intervals[m_name] = (eff_lo, eff_hi)

    def content_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hash_text(payload)


@dataclass(frozen=True)
class WitnessScript:
    """Minimal standalone falsification script claiming one concrete failure class."""

    name: str
    failure_class: FailureClass
    code: str
    description: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Witness name must be non-empty")
        if not self.code.strip():
            raise ValueError("Witness script code must be non-empty")

    def content_hash(self) -> str:
        return hash_text(f"{self.failure_class.value}\n{self.code}")


@dataclass(frozen=True)
class ReplayVerdict:
    """Deterministic result of replaying a witness or probe inside an isolated environment."""

    witness_name: str
    failure_class: FailureClass
    status: VerdictStatus
    backend: str
    network_isolated: bool
    reproducible_double_replay: bool
    exit_code: int
    repo_hash: str
    witness_hash: str
    metrics: dict[str, float] = field(default_factory=dict)
    detail: str = ""
    wall_seconds: float = 0.0
    target_invocations: int | None = None
    distinct_input_hashes: int | None = None

    def __post_init__(self) -> None:
        if not _is_finite_real(self.wall_seconds) or self.wall_seconds < 0.0:
            raise ValueError(f"wall_seconds must be finite >= 0, got {self.wall_seconds!r}")
        if self.metrics:
            assert_finite_mapping(self.metrics, context="ReplayVerdict.metrics")


@dataclass(frozen=True)
class SimulatorTargetSpec:
    """Typed contract parameters for auditing a stateful conserving simulator in isolation."""

    script_relpath: str = "run_sim.py"
    data_relpath: str = "building_data.json"
    t_cut: int = 1
    exogenous_keys: tuple[str, ...] = ()
    extensive_obs_keys: tuple[str, ...] = ()
    intensive_obs_keys: tuple[str, ...] = ()
    seeding_scales: tuple[float, ...] = (0.5, 2.0)
    dt_refinement_factor: int = 2
    conservation_rtol: float = 1e-9
    restoration_max_rel_gap: float = 0.05
    dt_max_rel_diff: float = 0.15
    min_exogenous_sensitivity: float = 1e-9
    seed: int = 0
    xla_cache_dir: str | None = None
    memory_mb: int = 4096
    timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        if not self.script_relpath.strip():
            raise ValueError("script_relpath must be non-empty")
        if not self.data_relpath.strip():
            raise ValueError("data_relpath must be non-empty")
        if isinstance(self.t_cut, bool) or not isinstance(self.t_cut, int) or self.t_cut < 1:
            raise ValueError(f"t_cut must be an integer >= 1, got {self.t_cut!r}")
        for key in (*self.exogenous_keys, *self.extensive_obs_keys, *self.intensive_obs_keys):
            if not key.strip():
                raise ValueError("SimulatorTargetSpec keys must be non-empty strings")
        for s_val in self.seeding_scales:
            if not _is_finite_real(s_val) or float(s_val) <= 0.0 or math.isclose(float(s_val), 1.0):
                raise ValueError(
                    f"seeding_scales entries must be finite, > 0, and != 1.0, got {s_val!r}"
                )
        if (
            isinstance(self.dt_refinement_factor, bool)
            or not isinstance(self.dt_refinement_factor, int)
            or self.dt_refinement_factor < 2
        ):
            raise ValueError(
                f"dt_refinement_factor must be an integer >= 2, got {self.dt_refinement_factor!r}"
            )
        if not _is_finite_real(self.conservation_rtol) or self.conservation_rtol <= 0.0:
            raise ValueError("conservation_rtol must be a finite real number > 0")
        if not _is_finite_real(self.restoration_max_rel_gap) or self.restoration_max_rel_gap < 0.0:
            raise ValueError("restoration_max_rel_gap must be a finite real number >= 0")
        if not _is_finite_real(self.dt_max_rel_diff) or self.dt_max_rel_diff < 0.0:
            raise ValueError("dt_max_rel_diff must be a finite real number >= 0")
        if (
            not _is_finite_real(self.min_exogenous_sensitivity)
            or self.min_exogenous_sensitivity < 0.0
        ):
            raise ValueError("min_exogenous_sensitivity must be a finite real number >= 0")
        if (
            isinstance(self.memory_mb, bool)
            or not isinstance(self.memory_mb, int)
            or self.memory_mb < 128
        ):
            raise ValueError(f"memory_mb must be an integer >= 128, got {self.memory_mb!r}")
        if not _is_finite_real(self.timeout_seconds) or self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be a finite real number > 0")

    def content_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hash_text(payload)


@dataclass(frozen=True)
class TypedProofReceipt:
    """Three-part receipt separating proved, assumed, and out-of-scope claims (P0-23/P0-25)."""

    proved: tuple[str, ...] = ()
    assumed: tuple[str, ...] = ()
    out_of_scope: tuple[str, ...] = ()


@dataclass(frozen=True)
class AuditCertificate:
    """Machine-readable audit record binding contract, repo hash, verdicts, and known limits."""

    contract_name: str
    contract_hash: str
    repo_hash: str
    overall_status: VerdictStatus
    verdicts: tuple[ReplayVerdict, ...]
    calibration_kill_rate: float | None = None
    calibration_ci_low: float | None = None
    calibration_ci_high: float | None = None
    unverified_boundaries: tuple[str, ...] = (
        "Does not prove scientific correctness of formulas approved in the contract.",
        "Does not guarantee absence of finite statistical drift at untested production scales.",
    )
    proof_receipt: TypedProofReceipt | None = None
    canonical_archive_sha256: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, allow_nan=False) + "\n"
