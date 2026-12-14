"""Clean isolated witness execution runner ("containers convict").

Enforces four non-negotiable guarantees:
1. Target repositories are staged into fresh read-only isolated namespaces (`--ro-bind` in
   `bwrap`, `:ro` in `docker`) and host directory hashes are verified unchanged after every run.
2. Isolation truth is never faked: `strict_isolation=True` refuses to run unless real
   network isolation (`bwrap --unshare-net` or `docker --network=none`) works.
3. A witness can emit `CONVICT` only if two independent clean replays exit identically
   with exit code 42 and identical non-empty finite JSON evidence.
4. When `require_target_execution=True` (opt-in zero-nesting switch), exit-42 convictions
   require harness-recorded target invocations (and >= 2 distinct input hashes for
   perturbation failure classes), blocking zero-execution exit-42 bluffs.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from blindtrial.spec import (
    FailureClass,
    ReplayVerdict,
    VerdictStatus,
    WitnessScript,
    assert_finite_mapping,
    hash_directory,
)

CONVICT_EXIT_CODE = 42
PASS_EXIT_CODE = 0

_PERTURBATION_CLASSES: frozenset[FailureClass] = frozenset(
    {
        FailureClass.HOLDOUT_LEAKAGE,
        FailureClass.NULL_SURVIVAL,
        FailureClass.SYMMETRY_VIOLATION,
    }
)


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
    target_invocations: int | None = None
    distinct_input_hashes: int | None = None


class IsolationUnavailableError(RuntimeError):
    """Raised when strict network isolation was requested but no real backend is usable."""


_PROBE_CACHE_LOCK = threading.Lock()
_BACKEND_PROBE_CACHE: dict[tuple[IsolationMode, str], bool] = {}
_BACKEND_VERSION_CACHE: dict[IsolationMode, str] = {}


def clear_backend_probe_cache() -> None:
    """Clear cached backend probe results (used by tests and environment changes)."""
    with _PROBE_CACHE_LOCK:
        _BACKEND_PROBE_CACHE.clear()
        _BACKEND_VERSION_CACHE.clear()


def _bwrap_extra_ro_binds(python_bin: str) -> list[str]:
    """Mount non-/usr virtualenvs read-only inside bwrap when python_bin lives outside /usr."""
    binds: list[str] = []
    seen: set[str] = set()
    for raw in (python_bin, sys.prefix, sys.base_prefix):
        resolved = Path(raw).resolve()
        if resolved.is_file():
            resolved = resolved.parent.parent
        s = str(resolved)
        if not s.startswith("/usr") and resolved.exists() and s not in seen:
            seen.add(s)
            binds.extend(["--ro-bind", s, s])
    return binds


def probe_backend(mode: IsolationMode, python_bin: str = sys.executable) -> bool:
    """Verify live whether an isolation backend actually works on this host (cached)."""
    cache_key = (mode, python_bin)
    with _PROBE_CACHE_LOCK:
        cached = _BACKEND_PROBE_CACHE.get(cache_key)
        if cached is not None:
            return cached

    ok = _probe_backend_uncached(mode, python_bin)
    with _PROBE_CACHE_LOCK:
        _BACKEND_PROBE_CACHE[cache_key] = ok
    return ok


def _probe_backend_uncached(mode: IsolationMode, python_bin: str) -> bool:
    if mode == IsolationMode.SUBPROCESS_CLEAN:
        return Path(python_bin).exists()
    if mode == IsolationMode.BWRAP:
        if shutil.which("bwrap") is None:
            return False
        real_py = str(Path(python_bin).resolve())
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
            *_bwrap_extra_ro_binds(real_py),
            "--unshare-net",
            "--",
            real_py,
            "-c",
            "print('ok')",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        except (subprocess.TimeoutExpired, OSError):
            return False
        return proc.returncode == 0 and proc.stdout.strip() == "ok"
    if mode == IsolationMode.DOCKER:
        if shutil.which("docker") is None:
            return False
        try:
            proc = subprocess.run(
                ["docker", "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return False
        return proc.returncode == 0
    return False


def get_backend_version(mode: IsolationMode) -> str:
    """Return concrete version string for provenance logging."""
    with _PROBE_CACHE_LOCK:
        cached = _BACKEND_VERSION_CACHE.get(mode)
        if cached is not None:
            return cached
    if mode == IsolationMode.BWRAP:
        try:
            p = subprocess.run(
                ["bwrap", "--version"], capture_output=True, text=True, timeout=5, check=False
            )
            ver = p.stdout.strip() or "bwrap"
        except (subprocess.TimeoutExpired, OSError):
            ver = "bwrap"
    elif mode == IsolationMode.DOCKER:
        try:
            p = subprocess.run(
                ["docker", "info", "--format", "docker {{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            ver = p.stdout.strip() or "docker"
        except (subprocess.TimeoutExpired, OSError):
            ver = "docker"
    else:
        ver = f"subprocess_clean (python {sys.version.split()[0]})"
    with _PROBE_CACHE_LOCK:
        _BACKEND_VERSION_CACHE[mode] = ver
    return ver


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


def _install_receipt_wrapper(
    staged_repo: Path,
    real_dir: Path,
    target_script_relpath: str,
    receipt_log_container_path: str,
    real_script_container_path: str,
) -> bool:
    """Wrap staged target entry script to record genuine executions and input CSV SHA-256."""
    entry = staged_repo / target_script_relpath
    if not entry.is_file():
        return False
    real_dir.mkdir(parents=True, exist_ok=True)
    real_copy = real_dir / "entry_script.py"
    real_copy.write_bytes(entry.read_bytes())
    wrapper_code = (
        "import hashlib, json, runpy, sys\n"
        "from pathlib import Path\n"
        "_HERE = str(Path(__file__).resolve().parent)\n"
        "if _HERE not in sys.path:\n"
        "    sys.path.insert(0, _HERE)\n"
        "_data_hash = 'none'\n"
        "_seed_val = '0'\n"
        "for _i, _arg in enumerate(sys.argv[1:]):\n"
        "    if _arg == '--data' and _i + 2 < len(sys.argv):\n"
        "        _dp = Path(sys.argv[_i + 2])\n"
        "        if _dp.is_file():\n"
        "            _data_hash = hashlib.sha256(_dp.read_bytes()).hexdigest()\n"
        "    elif _arg == '--seed' and _i + 2 < len(sys.argv):\n"
        "        _seed_val = str(sys.argv[_i + 2])\n"
        f"with open({receipt_log_container_path!r}, 'a', encoding='utf-8') as _rf:\n"
        "    _rf.write(json.dumps({'data_sha256': f'{_data_hash}:{_seed_val}'}) + '\\n')\n"
        f"runpy.run_path({real_script_container_path!r}, run_name='__main__')\n"
    )
    entry.write_text(wrapper_code, encoding="utf-8")
    return True


def _read_receipts(receipt_host_path: Path) -> tuple[int, int]:
    if not receipt_host_path.is_file():
        return 0, 0
    invocations = 0
    hashes: set[str] = set()
    for line in receipt_host_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            invocations += 1
            h = str(obj.get("data_sha256", ""))
            if h and h != "none":
                hashes.add(h)
    return invocations, len(hashes)


def _format_stderr_excerpt(stderr: str) -> str:
    """Keep both head and tail of stderr so Python exception types at traceback end stay visible."""
    cleaned = stderr.strip()
    if len(cleaned) <= 440:
        return cleaned
    return f"{cleaned[:120]} ... {cleaned[-300:]}"


def _execute_once(
    repo_dir: Path,
    witness: WitnessScript,
    mode: IsolationMode,
    timeout_seconds: float,
    python_bin: str,
    *,
    require_target_execution: bool = False,
    target_script_relpath: str = "run.py",
    docker_image: str = "python:3.12-slim",
) -> SingleRunResult:
    with tempfile.TemporaryDirectory(prefix="blindtrial_run_") as tmp_str:
        tmp = Path(tmp_str)
        staged_repo = tmp / "target"
        _copy_repo_clean(repo_dir, staged_repo)
        witness_file = tmp / "witness.py"
        witness_file.write_text(witness.code, encoding="utf-8")

        receipt_nonce = secrets.token_hex(8)
        receipts_host_dir = tmp / f"rcpt_{receipt_nonce}"
        receipts_host_file = receipts_host_dir / "invocations.jsonl"
        real_host_dir = tmp / "real_target"
        wrapped = False

        if mode == IsolationMode.SUBPROCESS_CLEAN:
            if require_target_execution:
                receipts_host_dir.mkdir(parents=True, exist_ok=True)
                wrapped = _install_receipt_wrapper(
                    staged_repo,
                    real_host_dir,
                    target_script_relpath,
                    str(receipts_host_file),
                    str(real_host_dir / "entry_script.py"),
                )
            target_env_dir = str(staged_repo)
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "BLINDTRIAL_TARGET_DIR": target_env_dir,
            }
            cmd = [python_bin, "-I", str(witness_file)]
            cwd: str | None = str(staged_repo)
        elif mode == IsolationMode.BWRAP:
            real_py = str(Path(python_bin).resolve())
            container_target = "/work/target"
            container_witness = "/work/witness.py"
            container_rcpt_dir = f"/work/.bt_r_{receipt_nonce}"
            container_real_dir = f"/work/.bt_t_{receipt_nonce}"
            extra_binds: list[str] = []
            if require_target_execution:
                receipts_host_dir.mkdir(parents=True, exist_ok=True)
                wrapped = _install_receipt_wrapper(
                    staged_repo,
                    real_host_dir,
                    target_script_relpath,
                    f"{container_rcpt_dir}/invocations.jsonl",
                    f"{container_real_dir}/entry_script.py",
                )
                if wrapped:
                    extra_binds.extend(
                        [
                            "--bind",
                            str(receipts_host_dir),
                            container_rcpt_dir,
                            "--ro-bind",
                            str(real_host_dir),
                            container_real_dir,
                        ]
                    )
            env = {
                "PATH": "/usr/bin:/bin",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "BLINDTRIAL_TARGET_DIR": container_target,
            }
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
                *_bwrap_extra_ro_binds(real_py),
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--ro-bind",
                str(staged_repo),
                container_target,
                "--ro-bind",
                str(witness_file),
                container_witness,
                *extra_binds,
                "--unshare-net",
                "--unshare-pid",
                "--unshare-ipc",
                "--unshare-uts",
                "--new-session",
                "--die-with-parent",
                "--chdir",
                container_target,
                "--",
                real_py,
                "-I",
                container_witness,
            ]
            cwd = None
        else:
            container_rcpt_dir = f"/work/.bt_r_{receipt_nonce}"
            container_real_dir = f"/work/.bt_t_{receipt_nonce}"
            docker_extra: list[str] = []
            if require_target_execution:
                receipts_host_dir.mkdir(parents=True, exist_ok=True)
                wrapped = _install_receipt_wrapper(
                    staged_repo,
                    real_host_dir,
                    target_script_relpath,
                    f"{container_rcpt_dir}/invocations.jsonl",
                    f"{container_real_dir}/entry_script.py",
                )
                if wrapped:
                    docker_extra.extend(
                        [
                            "-v",
                            f"{receipts_host_dir}:{container_rcpt_dir}:rw",
                            "-v",
                            f"{real_host_dir}:{container_real_dir}:ro",
                        ]
                    )
            env = {}
            cmd = [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "--read-only",
                "--pids-limit=128",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=256m",
                "-v",
                f"{staged_repo}:/work/target:ro",
                "-v",
                f"{witness_file}:/work/witness.py:ro",
                *docker_extra,
                "-e",
                "BLINDTRIAL_TARGET_DIR=/work/target",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "PYTHONHASHSEED=0",
                "-e",
                "OMP_NUM_THREADS=1",
                "-e",
                "OPENBLAS_NUM_THREADS=1",
                "-e",
                "MKL_NUM_THREADS=1",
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
            inv_cnt, hash_cnt = (
                _read_receipts(receipts_host_file)
                if (require_target_execution and wrapped)
                else (None, None)
            )
            return SingleRunResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                wall_seconds=time.monotonic() - t0,
                timed_out=False,
                target_invocations=inv_cnt,
                distinct_input_hashes=hash_cnt,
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
    """Parse final JSON line emitted by a witness script and enforce bounded finite floats."""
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
    require_target_execution: bool = False,
    target_script_relpath: str = "run.py",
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

    run1 = _execute_once(
        repo_dir,
        witness,
        mode,
        timeout_seconds,
        python_bin,
        require_target_execution=require_target_execution,
        target_script_relpath=target_script_relpath,
    )
    if hash_directory(repo_dir) != repo_hash:
        raise RuntimeError(f"Host repository {repo_dir} mutated during isolated witness execution")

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
            target_invocations=run1.target_invocations,
            distinct_input_hashes=run1.distinct_input_hashes,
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
            target_invocations=run1.target_invocations,
            distinct_input_hashes=run1.distinct_input_hashes,
        )

    # Require non-empty finite JSON evidence for CONVICT (blocks empty-stdout exit-42 bypass)
    if run1.exit_code == CONVICT_EXIT_CODE and not metrics1:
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
            detail="Witness exited 42 without emitting non-empty finite JSON metrics",
            wall_seconds=run1.wall_seconds,
            target_invocations=run1.target_invocations,
            distinct_input_hashes=run1.distinct_input_hashes,
        )

    # Opt-in anti-bluff gate: verify target script was actually invoked inside the container
    if run1.exit_code == CONVICT_EXIT_CODE and require_target_execution:
        inv_cnt = run1.target_invocations or 0
        hash_cnt = run1.distinct_input_hashes or 0
        if inv_cnt < 1:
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
                metrics=metrics1,
                detail="bluff_detected: witness exited 42 without invoking target script",
                wall_seconds=run1.wall_seconds,
                target_invocations=inv_cnt,
                distinct_input_hashes=hash_cnt,
            )
        if witness.failure_class in _PERTURBATION_CLASSES and hash_cnt < 2:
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
                metrics=metrics1,
                detail=(
                    f"bluff_detected: {witness.failure_class.value} requires >= 2 distinct "
                    f"input datasets, observed {hash_cnt}"
                ),
                wall_seconds=run1.wall_seconds,
                target_invocations=inv_cnt,
                distinct_input_hashes=hash_cnt,
            )

    total_wall = run1.wall_seconds
    reproducible = False
    if double_replay:
        run2 = _execute_once(
            repo_dir,
            witness,
            mode,
            timeout_seconds,
            python_bin,
            require_target_execution=require_target_execution,
            target_script_relpath=target_script_relpath,
        )
        if hash_directory(repo_dir) != repo_hash:
            raise RuntimeError(
                f"Host repository {repo_dir} mutated during second isolated witness replay"
            )
        total_wall += run2.wall_seconds
        inconc_reason = "Witness failed deterministic double-replay consistency check"
        if run2.timed_out:
            inconc_reason = f"Second witness replay timed out after {timeout_seconds:.1f}s"
            reproducible = False
        elif run2.exit_code != run1.exit_code:
            inconc_reason = (
                f"Second replay exit code {run2.exit_code} disagreed with first {run1.exit_code}"
            )
            reproducible = False
        else:
            try:
                metrics2 = _parse_witness_evidence(run2.stdout) if run2.stdout.strip() else {}
            except (json.JSONDecodeError, ValueError) as exc:
                inconc_reason = f"Second replay emitted invalid evidence: {exc}"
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
                detail=inconc_reason,
                wall_seconds=total_wall,
                target_invocations=run1.target_invocations,
                distinct_input_hashes=run1.distinct_input_hashes,
            )

    if run1.exit_code == CONVICT_EXIT_CODE:
        status = VerdictStatus.CONVICT
        detail = f"Deterministic conviction reproduced ({witness.failure_class.value})"
    elif run1.exit_code == PASS_EXIT_CODE:
        status = VerdictStatus.PASS
        detail = "Witness did not falsify target"
    else:
        status = VerdictStatus.ERROR
        detail = (
            f"Unexpected witness exit code {run1.exit_code}: "
            f"{_format_stderr_excerpt(run1.stderr)}"
        )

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
        target_invocations=run1.target_invocations,
        distinct_input_hashes=run1.distinct_input_hashes,
    )
