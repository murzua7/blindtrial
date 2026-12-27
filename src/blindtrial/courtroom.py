"""Batch courtroom witness replay (`replay-suite`) and patch cure certification (`verify-cure`).

Inward dependencies only: imports strictly from `spec` and `sandbox` (zero runtime deps).
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from blindtrial.autodiff_probes import build_autodiff_probes
from blindtrial.sandbox import (
    DEFAULT_DOCKER_IMAGE,
    IsolationMode,
    get_backend_version,
    select_backend,
    verify_witness,
)
from blindtrial.spec import (
    FailureClass,
    ReplayVerdict,
    VerdictStatus,
    WitnessScript,
    hash_directory,
    hash_text,
)


def _discover_witness_files(paths: Sequence[Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = raw.resolve()
        if p.is_dir():
            cands = sorted(f for f in p.glob("*.py") if f.is_file() and not f.name.startswith("_"))
        elif p.is_file():
            cands = [p]
        else:
            raise FileNotFoundError(f"Witness path does not exist: {raw}")
        for c in cands:
            if c not in seen:
                seen.add(c)
                found.append(c)
    if not found:
        raise ValueError("No Python witness files found to execute")
    return found


def _load_witness(path: Path, failure_class: FailureClass) -> WitnessScript:
    return WitnessScript(
        name=path.stem,
        failure_class=failure_class,
        description=f"Loaded from {path.name}",
        code=path.read_text(encoding="utf-8"),
    )


@dataclass(frozen=True)
class WitnessSuiteReport:
    """Result of executing a batch of standalone witness scripts inside clean double replay."""

    timestamp_utc: str
    repo_dir: str
    repo_hash: str
    backend: str
    backend_version: str
    network_isolated: bool
    custody_verified: bool
    forbidden_globs: tuple[str, ...]
    total_witnesses: int
    counts: dict[str, int]
    convicted_names: tuple[str, ...]
    wall_seconds: float
    verdicts: tuple[ReplayVerdict, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, allow_nan=False) + "\n"


@dataclass(frozen=True)
class CurePairResult:
    """Before/after deterministic replay verdict pair for a single witness script."""

    witness_name: str
    witness_hash: str
    before_status: VerdictStatus
    after_status: VerdictStatus
    before_reproducible: bool
    after_reproducible: bool
    cured: bool
    before_metrics: dict[str, float]
    after_metrics: dict[str, float]
    before_detail: str
    after_detail: str


@dataclass(frozen=True)
class CureCertificate:
    """Signed proof that N/N witnesses convicted `before_repo` and 0/N convicted `after_repo`."""

    timestamp_utc: str
    before_repo_dir: str
    after_repo_dir: str
    before_repo_hash: str
    after_repo_hash: str
    backend: str
    backend_version: str
    network_isolated: bool
    custody_verified: bool
    forbidden_globs: tuple[str, ...]
    total_witnesses: int
    before_convicted: int
    after_passed: int
    cured: bool
    wall_seconds: float
    results: tuple[CurePairResult, ...]
    certificate_hash: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, allow_nan=False) + "\n"


def replay_witness_suite(
    repo_dir: Path,
    witness_paths: Sequence[Path],
    *,
    failure_class: FailureClass = FailureClass.FORMULA_OR_LAG,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    timeout_seconds: float = 45.0,
    max_workers: int = 4,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    python_bin: str = sys.executable,
    forbidden_globs: Sequence[str] = (),
) -> WitnessSuiteReport:
    """Execute a directory or list of standalone witnesses in parallel with 2x clean replay."""
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers!r}")
    repo_root = repo_dir.resolve()
    if not repo_root.is_dir():
        raise FileNotFoundError(f"Repository directory does not exist: {repo_dir}")
    files = _discover_witness_files(witness_paths)
    witnesses = [_load_witness(f, failure_class) for f in files]

    mode, net_iso = select_backend(
        preferred_backend, strict_isolation=strict_isolation, python_bin=python_bin
    )
    backend_ver = get_backend_version(mode)
    repo_hash = hash_directory(repo_root)
    globs_tuple = tuple(g.strip() for g in forbidden_globs if g.strip())

    t0 = time.monotonic()

    def _run_one(w: WitnessScript) -> ReplayVerdict:
        return verify_witness(
            repo_root,
            w,
            preferred_backend=mode,
            strict_isolation=strict_isolation,
            timeout_seconds=timeout_seconds,
            double_replay=True,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
            python_bin=python_bin,
            forbidden_globs=globs_tuple,
        )

    if max_workers == 1 or len(witnesses) == 1:
        verdicts = [_run_one(w) for w in witnesses]
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(witnesses))) as pool:
            verdicts = list(pool.map(_run_one, witnesses))

    counts = {st.value: 0 for st in VerdictStatus}
    for v in verdicts:
        counts[v.status.value] = counts.get(v.status.value, 0) + 1
    convicted = tuple(v.witness_name for v in verdicts if v.status == VerdictStatus.CONVICT)

    return WitnessSuiteReport(
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        repo_dir=str(repo_root),
        repo_hash=repo_hash,
        backend=mode.value,
        backend_version=backend_ver,
        network_isolated=net_iso,
        custody_verified=True,
        forbidden_globs=globs_tuple,
        total_witnesses=len(verdicts),
        counts=counts,
        convicted_names=convicted,
        wall_seconds=round(time.monotonic() - t0, 3),
        verdicts=tuple(verdicts),
    )


def verify_cure(
    before_repo: Path,
    after_repo: Path,
    witness_paths: Sequence[Path],
    *,
    failure_class: FailureClass = FailureClass.FORMULA_OR_LAG,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    timeout_seconds: float = 45.0,
    max_workers: int = 4,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    python_bin: str = sys.executable,
    forbidden_globs: Sequence[str] = (),
) -> CureCertificate:
    """Prove N/N double-replayed convictions on `before_repo` become N/N passes on `after_repo`."""
    t0 = time.monotonic()
    before_report = replay_witness_suite(
        before_repo,
        witness_paths,
        failure_class=failure_class,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        timeout_seconds=timeout_seconds,
        max_workers=max_workers,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
        python_bin=python_bin,
        forbidden_globs=forbidden_globs,
    )
    after_report = replay_witness_suite(
        after_repo,
        witness_paths,
        failure_class=failure_class,
        preferred_backend=preferred_backend,
        strict_isolation=strict_isolation,
        timeout_seconds=timeout_seconds,
        max_workers=max_workers,
        docker_image=docker_image,
        require_digest_pin=require_digest_pin,
        python_bin=python_bin,
        forbidden_globs=forbidden_globs,
    )

    pairs: list[CurePairResult] = []
    for vb, va in zip(before_report.verdicts, after_report.verdicts, strict=True):
        pair_cured = (
            vb.status == VerdictStatus.CONVICT
            and vb.reproducible_double_replay
            and va.status == VerdictStatus.PASS
            and va.reproducible_double_replay
        )
        pairs.append(
            CurePairResult(
                witness_name=vb.witness_name,
                witness_hash=vb.witness_hash,
                before_status=vb.status,
                after_status=va.status,
                before_reproducible=vb.reproducible_double_replay,
                after_reproducible=va.reproducible_double_replay,
                cured=pair_cured,
                before_metrics=vb.metrics,
                after_metrics=va.metrics,
                before_detail=vb.detail,
                after_detail=va.detail,
            )
        )

    before_convicted = sum(
        1 for p in pairs if p.before_status == VerdictStatus.CONVICT and p.before_reproducible
    )
    after_passed = sum(
        1 for p in pairs if p.after_status == VerdictStatus.PASS and p.after_reproducible
    )
    all_cured = bool(pairs) and all(p.cured for p in pairs)
    canonical = json.dumps(
        {
            "before_repo_hash": before_report.repo_hash,
            "after_repo_hash": after_report.repo_hash,
            "backend": before_report.backend,
            "network_isolated": before_report.network_isolated,
            "cured": all_cured,
            "results": [asdict(p) for p in pairs],
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return CureCertificate(
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        before_repo_dir=before_report.repo_dir,
        after_repo_dir=after_report.repo_dir,
        before_repo_hash=before_report.repo_hash,
        after_repo_hash=after_report.repo_hash,
        backend=before_report.backend,
        backend_version=before_report.backend_version,
        network_isolated=before_report.network_isolated,
        custody_verified=True,
        forbidden_globs=before_report.forbidden_globs,
        total_witnesses=len(pairs),
        before_convicted=before_convicted,
        after_passed=after_passed,
        cured=all_cured,
        wall_seconds=round(time.monotonic() - t0, 3),
        results=tuple(pairs),
        certificate_hash=hash_text(canonical),
    )


def audit_module(
    repo_dir: Path,
    symbol: str,
    *,
    framework: str = "auto",
    input_dim: int = 4,
    check_fp64: bool = True,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    timeout_seconds: float = 45.0,
    max_workers: int = 4,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    python_bin: str = sys.executable,
    forbidden_globs: Sequence[str] = (),
) -> WitnessSuiteReport:
    """Audit one Python callable (`pkg.mod:fn`) directly with zero-token autodiff/numeric probes."""
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers!r}")
    repo_root = repo_dir.resolve()
    if not repo_root.is_dir():
        raise FileNotFoundError(f"Repository directory does not exist: {repo_dir}")
    probes = build_autodiff_probes(
        symbol,
        framework=framework,
        input_dim=input_dim,
        check_fp64=check_fp64,
    )
    mode, net_iso = select_backend(
        preferred_backend, strict_isolation=strict_isolation, python_bin=python_bin
    )
    backend_ver = get_backend_version(mode)
    repo_hash = hash_directory(repo_root)
    globs_tuple = tuple(g.strip() for g in forbidden_globs if g.strip())

    t0 = time.monotonic()

    def _run_one(w: WitnessScript) -> ReplayVerdict:
        return verify_witness(
            repo_root,
            w,
            preferred_backend=mode,
            strict_isolation=strict_isolation,
            timeout_seconds=timeout_seconds,
            double_replay=True,
            docker_image=docker_image,
            require_digest_pin=require_digest_pin,
            python_bin=python_bin,
            forbidden_globs=globs_tuple,
        )

    if max_workers == 1 or len(probes) == 1:
        verdicts = [_run_one(w) for w in probes]
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(probes))) as pool:
            verdicts = list(pool.map(_run_one, probes))

    counts = {st.value: 0 for st in VerdictStatus}
    for v in verdicts:
        counts[v.status.value] = counts.get(v.status.value, 0) + 1
    convicted = tuple(v.witness_name for v in verdicts if v.status == VerdictStatus.CONVICT)
    return WitnessSuiteReport(
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        repo_dir=str(repo_root),
        repo_hash=repo_hash,
        backend=mode.value,
        backend_version=backend_ver,
        network_isolated=net_iso,
        custody_verified=True,
        forbidden_globs=globs_tuple,
        total_witnesses=len(verdicts),
        counts=counts,
        convicted_names=convicted,
        wall_seconds=round(time.monotonic() - t0, 3),
        verdicts=tuple(verdicts),
    )
