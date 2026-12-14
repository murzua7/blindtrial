"""Clean isolated witness execution runner ("containers convict").

Enforces three non-negotiable guarantees:
1. Target repositories are copied into fresh read-only/isolated temporary directories so
   a witness never mutates host files or reads leftover cached artifacts.
2. Isolation truth is never faked: `strict_isolation=True` refuses to run unless real
   network isolation (`docker --network=none` or `bwrap --unshare-net`) works.
3. A witness can emit `CONVICT` only if two independent clean replays exit identically
   with the explicit conviction code (42) and identical finite JSON evidence.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from blindtrial.spec import (
    ReplayVerdict,
    VerdictStatus,
    WitnessScript,
    assert_finite_mapping,
    hash_directory,
)

CONVICT_EXIT_CODE = 42
PASS_EXIT_CODE = 0


class IsolationMode(StrEnum):
    DOCKER = "docker"
    BWRAP = "bwrap"
    SUBPROCESS_CLEAN = "subprocess_clean"


@dataclass(frozen=True)
class SingleRunResult:
    exit_code: int
    stdout: str
    stderr: str
    wall_seconds: float
    timed_out: bool


class IsolationUnavailableError(RuntimeError):
    """Raised when strict network isolation was requested but no real backend is usable."""


def probe_backend(mode: IsolationMode, python_bin: str = sys.executable) -> bool:
    """Verify live whether an isolation backend actually works on this host."""
    if mode == IsolationMode.SUBPROCESS_CLEAN:
        return Path(python_bin).exists()
    if mode == IsolationMode.BWRAP:
        if shutil.which("bwrap") is None:
            return False
        cmd = [
            "bwrap",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--unshare-net",
            "--",
            python_bin,
            "-c",
            "print('ok')",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        return proc.returncode == 0 and proc.stdout.strip() == "ok"
    if mode == IsolationMode.DOCKER:
        if shutil.which("docker") is None:
            return False
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    return False


def select_backend(
    preferred: IsolationMode | None = None,
    *,
    strict_isolation: bool = True,
    python_bin: str = sys.executable,
) -> tuple[IsolationMode, bool]:
    """Select an isolation backend; fail loud under strict_isolation if none isolates network."""
    if preferred is not None:
        if not probe_backend(preferred, python_bin=python_bin):
            raise IsolationUnavailableError(f"Requested backend {preferred.value!r} is unavailable")
        net_iso = preferred in (IsolationMode.DOCKER, IsolationMode.BWRAP)
        if strict_isolation and not net_iso:
            raise IsolationUnavailableError(
                "strict_isolation=True forbids subprocess_clean (no network namespace isolation)"
            )
        return preferred, net_iso

    for candidate in (IsolationMode.BWRAP, IsolationMode.DOCKER):
        if probe_backend(candidate, python_bin=python_bin):
            return candidate, True
    if strict_isolation:
        raise IsolationUnavailableError(
            "Neither bwrap (--unshare-net) nor docker (--network=none) is usable on this host; "
            "pass strict_isolation=False only for explicit nested-sandbox local tests"
        )
    return IsolationMode.SUBPROCESS_CLEAN, False


def _copy_repo_clean(src: Path, dst: Path) -> None:
    ignore = shutil.ignore_patterns(
        "__pycache__", "*.pyc", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache"
    )
    shutil.copytree(src, dst, ignore=ignore)


def _execute_once(
    repo_dir: Path,
    witness: WitnessScript,
    mode: IsolationMode,
    timeout_seconds: float,
    python_bin: str,
    docker_image: str = "python:3.12-slim",
) -> SingleRunResult:
    with tempfile.TemporaryDirectory(prefix="blindtrial_run_") as tmp_str:
        tmp = Path(tmp_str)
        staged_repo = tmp / "target"
        _copy_repo_clean(repo_dir, staged_repo)
        witness_file = tmp / "witness.py"
        witness_file.write_text(witness.code, encoding="utf-8")

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "BLINDTRIAL_TARGET_DIR": str(staged_repo),
        }

        if mode == IsolationMode.SUBPROCESS_CLEAN:
            cmd = [python_bin, "-I", str(witness_file)]
            cwd = str(staged_repo)
        elif mode == IsolationMode.BWRAP:
            cmd = [
                "bwrap",
                "--ro-bind",
                "/usr",
                "/usr",
                "--symlink",
                "usr/bin",
                "/bin",
                "--symlink",
                "usr/lib",
                "/lib",
                "--symlink",
                "usr/lib64",
                "/lib64",
                "--tmpfs",
                "/tmp",
                "--bind",
                str(tmp),
                str(tmp),
                "--unshare-net",
                "--die-with-parent",
                "--chdir",
                str(staged_repo),
                "--",
                python_bin,
                "-I",
                str(witness_file),
            ]
            cwd = None
        else:
            env["BLINDTRIAL_TARGET_DIR"] = "/work/target"
            cmd = [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=256m",
                "-v",
                f"{staged_repo}:/work/target:ro",
                "-v",
                f"{witness_file}:/work/witness.py:ro",
                "-e",
                "BLINDTRIAL_TARGET_DIR=/work/target",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "PYTHONHASHSEED=0",
                "-w",
                "/work/target",
                docker_image,
                "python",
                "-I",
                "/work/witness.py",
            ]
            cwd = None

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=env if mode != IsolationMode.DOCKER else None,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            return SingleRunResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                wall_seconds=time.monotonic() - t0,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            return SingleRunResult(
                exit_code=-1,
                stdout=exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or ""),
                stderr=exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or ""),
                wall_seconds=time.monotonic() - t0,
                timed_out=True,
            )


def _parse_witness_evidence(stdout: str) -> dict[str, float]:
    """Parse final JSON line emitted by a witness script and enforce finite numbers."""
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        return {}
    raw = json.loads(lines[-1])
    if not isinstance(raw, dict):
        raise ValueError("Witness JSON evidence line must be a JSON object")
    return assert_finite_mapping(raw, context="witness_evidence")


def verify_witness(
    repo_dir: Path,
    witness: WitnessScript,
    *,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    timeout_seconds: float = 30.0,
    double_replay: bool = True,
    python_bin: str = sys.executable,
) -> ReplayVerdict:
    """Execute a witness in clean isolation and require deterministic replay to convict."""
    mode, net_isolated = select_backend(
        preferred_backend,
        strict_isolation=strict_isolation,
        python_bin=python_bin,
    )
    repo_hash = hash_directory(repo_dir)
    witness_hash = witness.content_hash()

    run1 = _execute_once(repo_dir, witness, mode, timeout_seconds, python_bin)
    if run1.timed_out:
        return ReplayVerdict(
            witness_name=witness.name,
            failure_class=witness.failure_class,
            status=VerdictStatus.ERROR,
            backend=mode.value,
            network_isolated=net_isolated,
            reproducible_double_replay=False,
            exit_code=run1.exit_code,
            repo_hash=repo_hash,
            witness_hash=witness_hash,
            detail=f"Witness timed out after {timeout_seconds:.1f}s",
            wall_seconds=run1.wall_seconds,
        )

    try:
        metrics1 = _parse_witness_evidence(run1.stdout) if run1.stdout.strip() else {}
    except (json.JSONDecodeError, ValueError) as exc:
        return ReplayVerdict(
            witness_name=witness.name,
            failure_class=witness.failure_class,
            status=VerdictStatus.ERROR,
            backend=mode.value,
            network_isolated=net_isolated,
            reproducible_double_replay=False,
            exit_code=run1.exit_code,
            repo_hash=repo_hash,
            witness_hash=witness_hash,
            detail=f"Invalid or non-finite witness evidence: {exc}",
            wall_seconds=run1.wall_seconds,
        )

    total_wall = run1.wall_seconds
    reproducible = True
    if double_replay:
        run2 = _execute_once(repo_dir, witness, mode, timeout_seconds, python_bin)
        total_wall += run2.wall_seconds
        if run2.timed_out or run2.exit_code != run1.exit_code:
            reproducible = False
        else:
            try:
                metrics2 = _parse_witness_evidence(run2.stdout) if run2.stdout.strip() else {}
            except (json.JSONDecodeError, ValueError):
                reproducible = False
            else:
                reproducible = metrics1 == metrics2

        if not reproducible:
            return ReplayVerdict(
                witness_name=witness.name,
                failure_class=witness.failure_class,
                status=VerdictStatus.INCONCLUSIVE,
                backend=mode.value,
                network_isolated=net_isolated,
                reproducible_double_replay=False,
                exit_code=run1.exit_code,
                repo_hash=repo_hash,
                witness_hash=witness_hash,
                metrics=metrics1,
                detail="Witness failed deterministic double-replay consistency check",
                wall_seconds=total_wall,
            )

    if run1.exit_code == CONVICT_EXIT_CODE:
        status = VerdictStatus.CONVICT
        detail = f"Deterministic conviction reproduced ({witness.failure_class.value})"
    elif run1.exit_code == PASS_EXIT_CODE:
        status = VerdictStatus.PASS
        detail = "Witness did not falsify target"
    else:
        status = VerdictStatus.ERROR
        detail = f"Unexpected witness exit code {run1.exit_code}: {run1.stderr.strip()[:240]}"

    return ReplayVerdict(
        witness_name=witness.name,
        failure_class=witness.failure_class,
        status=status,
        backend=mode.value,
        network_isolated=net_isolated,
        reproducible_double_replay=reproducible,
        exit_code=run1.exit_code,
        repo_hash=repo_hash,
        witness_hash=witness_hash,
        metrics=metrics1,
        detail=detail,
        wall_seconds=total_wall,
    )
