"""Clean isolated witness execution runner ("containers convict").

Enforces five non-negotiable guarantees:
1. Target repositories are staged into fresh read-only isolated namespaces (`--ro-bind` in
   `bwrap`, `:ro` in `docker`) and host directory hashes are verified unchanged after every run.
2. Isolation truth is never faked: `strict_isolation=True` refuses to run unless real
   network isolation (`bwrap --unshare-net` or `docker --network=none`) works.
3. A witness can emit `CONVICT` only if two independent clean replays exit identically
   with exit code 42 and identical non-empty finite JSON evidence.
4. When `require_target_execution=True` (opt-in zero-nesting switch), exit-42 convictions
   require harness-recorded target invocations across both replays (and >= 2 distinct input
   hashes for perturbation failure classes), blocking zero-execution exit-42 bluffs.
5. When `opaque_target=True` (opt-in zero-nesting switch), target Python source files are
   never mounted inside the witness container; the witness invokes a minimal Unix-domain
   socket stub handled by a host-side broker running the real target in a separate read-only
   container while recording tamper-proof receipts strictly in host memory.
"""

from __future__ import annotations

import base64
import fnmatch
import hashlib
import json
import math
import os
import posixpath
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any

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
DEFAULT_DOCKER_IMAGE = "python:3.12-slim"
_DOCKER_DIGEST_PIN_RE = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
_MAX_BROKER_FRAME_BYTES = 16 * 1024 * 1024

_PERTURBATION_CLASSES: frozenset[FailureClass] = frozenset(
    {
        FailureClass.HOLDOUT_LEAKAGE,
        FailureClass.NULL_SURVIVAL,
        FailureClass.SYMMETRY_VIOLATION,
    }
)


class IsolationMode(StrEnum):
    DOCKER = "docker"
    PODMAN = "podman"
    BWRAP = "bwrap"
    SEATBELT = "seatbelt"
    SUBPROCESS_CLEAN = "subprocess_clean"


ISOLATION_CHOICES: tuple[str, ...] = ("auto", "bwrap", "seatbelt", "docker", "podman", "local")
_STRICT_NETWORK_MODES: frozenset[IsolationMode] = frozenset(
    {
        IsolationMode.DOCKER,
        IsolationMode.PODMAN,
        IsolationMode.BWRAP,
        IsolationMode.SEATBELT,
    }
)
_OCI_MODES: frozenset[IsolationMode] = frozenset({IsolationMode.DOCKER, IsolationMode.PODMAN})


def parse_isolation_option(
    isolation: str = "auto",
    *,
    allow_subprocess_clean: bool = False,
) -> tuple[IsolationMode | None, bool]:
    """Map CLI/API isolation string + legacy flag to ``(preferred_backend, strict_isolation)``."""
    key = isolation.strip().lower()
    if key not in ISOLATION_CHOICES:
        raise ValueError(
            f"Unknown isolation mode {isolation!r}; expected one of {list(ISOLATION_CHOICES)}"
        )
    if key == "local" or (key == "auto" and allow_subprocess_clean):
        return IsolationMode.SUBPROCESS_CLEAN, False
    if key == "auto":
        return None, True
    return IsolationMode(key), True


def _oci_binary(mode: IsolationMode) -> str:
    return "podman" if mode == IsolationMode.PODMAN else "docker"


_WINDOWS_ESSENTIAL_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "TEMP",
    "TMP",
    "PATHEXT",
    "USERPROFILE",
    "LOCALAPPDATA",
)


def _clean_local_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build a minimal deterministic environment safe on Linux, macOS, and Windows."""
    base: dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    if os.name == "nt":
        for key in _WINDOWS_ESSENTIAL_ENV_KEYS:
            val = os.environ.get(key)
            if val is not None:
                base[key] = val
    else:
        base["PATH"] = os.environ.get("PATH", "/usr/bin:/bin")
    return _merge_extra_env(base, extra)


def _escape_sbpl_path(path: Path) -> str:
    """Escape a resolved filesystem path for safe embedding inside a macOS Seatbelt profile."""
    raw = str(path.resolve())
    if any(ch in raw for ch in ("\n", "\r", "\x00")):
        raise ValueError(f"Unsafe control character in Seatbelt path: {raw!r}")
    return raw.replace("\\", "\\\\").replace('"', '\\"')


def _build_seatbelt_profile(writable_dirs: Sequence[Path]) -> str:
    """Build a macOS Seatbelt (`sandbox-exec`) profile denying network and host writes."""
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
        '(allow file-write* (literal "/dev/null"))',
    ]
    seen: set[str] = set()
    for d in writable_dirs:
        esc = _escape_sbpl_path(d)
        if esc not in seen:
            seen.add(esc)
            lines.append(f'(allow file-write* (subpath "{esc}"))')
    return "\n".join(lines) + "\n"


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


def _validate_timeout_seconds(timeout_seconds: float) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError(
            f"timeout_seconds must be a positive finite number, got {timeout_seconds!r}"
        )
    val = float(timeout_seconds)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"timeout_seconds must be a positive finite number, got {timeout_seconds!r}"
        )
    return val


def validate_docker_digest_pin(docker_image: str) -> str:
    """Require an immutable `@sha256:<64-hex>` image digest when digest pinning is enabled."""
    cleaned = docker_image.strip()
    if not _DOCKER_DIGEST_PIN_RE.match(cleaned):
        raise ValueError(
            f"Docker image {docker_image!r} is not pinned to an immutable @sha256:<64-hex> digest"
        )
    return cleaned


def _bwrap_python_exec(python_bin: str) -> str:
    """Preserve venv symlink path when pyvenv.cfg is present so read-only venv packages import."""
    p = Path(python_bin).absolute()
    if (p.parent.parent / "pyvenv.cfg").is_file():
        return str(p)
    return str(p.resolve())


_BWRAP_FORBIDDEN_RO_ROOTS: frozenset[str] = frozenset(
    {
        "/",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/etc",
        "/home",
        "/root",
        "/tmp",
        "/var",
        "/opt",
        "/usr",
        "/proc",
        "/sys",
        "/dev",
        "/run",
    }
)


def _is_safe_extra_ro_bind(cand: Path) -> bool:
    """Reject broad system, temp, or user-home root directories from extra bwrap RO mounts."""
    try:
        resolved = cand.resolve()
    except OSError:
        return False
    norm = str(resolved)
    if norm in _BWRAP_FORBIDDEN_RO_ROOTS or norm.startswith("/usr"):
        return False
    if str(cand) in _BWRAP_FORBIDDEN_RO_ROOTS or str(cand).startswith("/usr"):
        return False
    try:
        home = Path.home().resolve()
        if resolved == home or resolved == home.parent or home.is_relative_to(resolved):
            return False
        if resolved.is_relative_to(home):
            rel_parts = resolved.relative_to(home).parts
            denied_roots = {".local", ".config", ".cache", ".ssh", ".gnupg", ".aws"}
            if rel_parts and rel_parts[0] in denied_roots:
                # Allow only deep dedicated Python runtime dirs (e.g. ~/.local/share/uv/python/...)
                if len(rel_parts) < 3 or rel_parts[:2] != (".local", "share"):
                    return False
                if rel_parts[2] != "uv":
                    return False
    except (OSError, RuntimeError):
        pass
    if len(resolved.parts) < 3:
        return False
    return cand.exists()


def _is_safe_rw_cache_dir(cand: Path) -> bool:
    """Allow dedicated writable cache directories (e.g. XLA compile cache) while blocking roots."""
    try:
        resolved = cand.resolve()
    except OSError:
        return False
    norm = str(resolved)
    if norm in _BWRAP_FORBIDDEN_RO_ROOTS or norm.startswith("/usr"):
        return False
    try:
        home = Path.home().resolve()
        if resolved == home or resolved == home.parent or home.is_relative_to(resolved):
            return False
        if resolved.is_relative_to(home):
            rel_parts = resolved.relative_to(home).parts
            denied = {".ssh", ".gnupg", ".aws", ".config"}
            if rel_parts and rel_parts[0] in denied:
                return False
    except (OSError, RuntimeError):
        pass
    return len(resolved.parts) >= 2 and cand.is_dir()


_PROTECTED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "BLINDTRIAL_TARGET_DIR",
        "BLINDTRIAL_BROKER_SOCK",
        "BLINDTRIAL_BROKER_DIR",
        "PYTHONHASHSEED",
    }
)


def _merge_extra_env(
    base_env: dict[str, str], extra_env: Mapping[str, str] | None
) -> dict[str, str]:
    merged = dict(base_env)
    if extra_env:
        for k, v in extra_env.items():
            ks = str(k)
            if ks in _PROTECTED_ENV_KEYS:
                raise ValueError(f"extra_env cannot override protected key {ks!r}")
            merged[ks] = str(v)
    return merged


_FORBIDDEN_CONTAINER_WORK_EXACT: frozenset[str] = frozenset(
    {
        "/work",
        "/work/target",
        "/work/io",
        "/work/witness.py",
        "/work/task.py",
        "/work/real_entry",
        "/work/receipts",
        "/work/sock",
    }
)
_FORBIDDEN_CONTAINER_WORK_PREFIXES: tuple[str, ...] = (
    "/work/target/",
    "/work/io/",
    "/work/real_entry/",
    "/work/receipts/",
    "/work/sock/",
    "/work/.bt_",
)


def _validate_container_mount_dst(dst: str) -> str:
    """Canonicalize container mount destination and forbid system or reserved /work paths."""
    if not isinstance(dst, str) or not dst.startswith("/"):
        raise ValueError(f"Unsafe container mount destination: {dst!r}")
    norm = "/" + posixpath.normpath(dst).lstrip("/")
    if norm == "/" or norm in _BWRAP_FORBIDDEN_RO_ROOTS:
        raise ValueError(f"Unsafe container mount destination: {dst!r}")
    for root in _BWRAP_FORBIDDEN_RO_ROOTS:
        if root != "/" and norm.startswith(root + "/"):
            raise ValueError(f"Unsafe container mount destination: {dst!r}")
    if norm in _FORBIDDEN_CONTAINER_WORK_EXACT or norm.startswith(
        _FORBIDDEN_CONTAINER_WORK_PREFIXES
    ):
        raise ValueError(f"Unsafe container mount destination: {dst!r}")
    return norm


def _build_extra_bwrap_mounts(
    extra_ro_binds: Sequence[Path],
    extra_rw_binds: Sequence[tuple[Path, str]],
) -> list[str]:
    args: list[str] = []
    seen_ro: set[str] = set()
    for p in extra_ro_binds:
        resolved = p.resolve()
        if not _is_safe_extra_ro_bind(resolved):
            raise ValueError(f"Unsafe or missing extra_ro_bind directory: {p}")
        s = str(resolved)
        if s not in seen_ro:
            seen_ro.add(s)
            args.extend(["--ro-bind", s, s])
    for host_dir, container_dst in extra_rw_binds:
        resolved = host_dir.resolve()
        if not _is_safe_rw_cache_dir(resolved):
            raise ValueError(f"Unsafe or missing extra_rw_bind directory: {host_dir}")
        norm_dst = _validate_container_mount_dst(container_dst)
        args.extend(["--bind", str(resolved), norm_dst])
    return args


def _bwrap_extra_ro_binds(python_bin: str) -> list[str]:
    """Mount non-/usr virtualenvs read-only inside bwrap when python_bin lives outside /usr."""
    binds: list[str] = []
    seen: set[str] = set()
    candidates: list[Path] = []
    p_cur = Path(python_bin).absolute()
    if (p_cur.parent.parent / "pyvenv.cfg").is_file():
        candidates.append(p_cur.parent.parent)
    # Walk every hop of a multi-hop symlink chain (e.g., uv python3.12 -> cpython-3.12 -> 3.12.15)
    for _ in range(8):
        if not p_cur.is_symlink():
            break
        raw_target = os.readlink(p_cur)
        nxt = Path(raw_target) if os.path.isabs(raw_target) else (p_cur.parent / raw_target)
        if nxt.parent.exists():
            hop_root = nxt.parent.parent if nxt.parent.name == "bin" else nxt.parent
            candidates.append(hop_root)
        p_cur = nxt
    for raw in (python_bin, sys.prefix, sys.base_prefix):
        resolved = Path(raw).resolve()
        if resolved.is_file():
            resolved = resolved.parent.parent
        candidates.append(resolved)
    for cand in candidates:
        s = str(cand)
        if _is_safe_extra_ro_bind(cand) and s not in seen:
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
        real_py = _bwrap_python_exec(python_bin)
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
            *_bwrap_extra_ro_binds(python_bin),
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
    if mode == IsolationMode.SEATBELT:
        if sys.platform != "darwin" or shutil.which("sandbox-exec") is None:
            return False
        profile = "(version 1)\n(allow default)\n(deny network*)\n"
        check_code = (
            "import socket\n"
            "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "s.settimeout(1.0)\n"
            "try:\n"
            "    s.connect(('1.1.1.1', 80))\n"
            "except OSError:\n"
            "    print('ok')\n"
            "else:\n"
            "    raise SystemExit(99)\n"
            "finally:\n"
            "    s.close()\n"
        )
        cmd = ["sandbox-exec", "-p", profile, python_bin, "-I", "-c", check_code]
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
    if mode == IsolationMode.PODMAN:
        if shutil.which("podman") is None:
            return False
        try:
            proc = subprocess.run(
                ["podman", "info", "--format", "{{.Version.Version}}"],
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
    elif mode == IsolationMode.SEATBELT:
        ver = f"macOS sandbox-exec (Seatbelt, python {sys.version.split()[0]})"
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
    elif mode == IsolationMode.PODMAN:
        try:
            p = subprocess.run(
                ["podman", "info", "--format", "podman {{.Version.Version}}"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            ver = p.stdout.strip() or "podman"
        except (subprocess.TimeoutExpired, OSError):
            ver = "podman"
    else:
        ver = f"subprocess_clean ({sys.platform}, python {sys.version.split()[0]})"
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
        net_iso = preferred in _STRICT_NETWORK_MODES
        if strict_isolation and not net_iso:
            raise IsolationUnavailableError(
                "strict_isolation=True forbids subprocess_clean (no network namespace isolation)"
            )
        return preferred, net_iso

    for candidate in (
        IsolationMode.BWRAP,
        IsolationMode.SEATBELT,
        IsolationMode.DOCKER,
        IsolationMode.PODMAN,
    ):
        if probe_backend(candidate, python_bin=python_bin):
            return candidate, True
    if strict_isolation:
        raise IsolationUnavailableError(
            "No strict network-isolated backend (Linux bwrap, macOS sandbox-exec, Docker, or "
            "Podman) is usable on this host; install Docker/Podman Desktop, run on GitHub "
            "Actions, or pass --isolation local (strict_isolation=False) for local non-isolated "
            "execution on Windows/macOS"
        )
    return IsolationMode.SUBPROCESS_CLEAN, False


_DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
)


def _matches_forbidden_glob(rel_posix: str, globs: Sequence[str]) -> bool:
    """Return True if relative POSIX path matches any declared forbidden custody glob."""
    norm = rel_posix.strip("/")
    if not norm:
        return False
    pure = PurePosixPath(norm)
    parts = pure.parts
    for raw_pat in globs:
        pat = raw_pat.strip().strip("/")
        if not pat:
            continue
        if fnmatch.fnmatch(norm, pat) or pure.match(pat):
            return True
        if pat.endswith("/**"):
            prefix = pat[:-3].rstrip("/")
            if prefix and (norm == prefix or norm.startswith(prefix + "/")):
                return True
        if "/" not in pat and any(fnmatch.fnmatch(part, pat) for part in parts):
            return True
    return False


def _copy_repo_clean(
    src: Path,
    dst: Path,
    *,
    forbidden_globs: Sequence[str] = (),
) -> None:
    if not forbidden_globs:
        ignore = shutil.ignore_patterns(
            "__pycache__", "*.pyc", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache"
        )
        shutil.copytree(src, dst, ignore=ignore)
        return

    src_root = src.resolve()
    dst.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(src_root)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in _DEFAULT_IGNORE_DIRS:
                continue
            cand = cur / dname
            rel_posix = (rel_dir / dname).as_posix() if rel_dir != Path(".") else dname
            if _matches_forbidden_glob(rel_posix, forbidden_globs):
                continue
            if cand.is_symlink():
                target_res = cand.resolve()
                if not target_res.is_relative_to(src_root):
                    raise ValueError(
                        f"Custody violation: symlink {rel_posix!r} points outside repository"
                    )
                target_rel = target_res.relative_to(src_root).as_posix()
                if _matches_forbidden_glob(target_rel, forbidden_globs):
                    raise ValueError(
                        f"Custody violation: symlink {rel_posix!r} targets forbidden path "
                        f"{target_rel!r}"
                    )
                continue
            kept_dirs.append(dname)
            (dst / rel_posix).mkdir(parents=True, exist_ok=True)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if fname.endswith(".pyc"):
                continue
            cand = cur / fname
            rel_posix = (rel_dir / fname).as_posix() if rel_dir != Path(".") else fname
            if _matches_forbidden_glob(rel_posix, forbidden_globs):
                continue
            if cand.is_symlink():
                target_res = cand.resolve()
                if not target_res.is_relative_to(src_root):
                    raise ValueError(
                        f"Custody violation: symlink {rel_posix!r} points outside repository"
                    )
                target_rel = target_res.relative_to(src_root).as_posix()
                if _matches_forbidden_glob(target_rel, forbidden_globs):
                    raise ValueError(
                        f"Custody violation: symlink {rel_posix!r} targets forbidden path "
                        f"{target_rel!r}"
                    )
            out_file = dst / rel_posix
            out_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cand, out_file)

    # Post-staging custody verification
    for staged_item in dst.rglob("*"):
        staged_rel = staged_item.relative_to(dst).as_posix()
        if _matches_forbidden_glob(staged_rel, forbidden_globs):
            raise RuntimeError(
                f"Custody invariant violated: forbidden path {staged_rel!r} entered staged copy"
            )


_OPAQUE_SOURCE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".pyc",
        ".pyo",
        ".pyw",
        ".pyi",
        ".pyx",
        ".pxd",
        ".r",
        ".rmd",
        ".jl",
        ".ipynb",
        ".sh",
        ".bash",
        ".zsh",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hpp",
        ".cu",
        ".cuh",
        ".f",
        ".f90",
        ".f95",
        ".rs",
        ".go",
        ".java",
        ".js",
        ".ts",
        ".mjs",
        ".cjs",
        ".m",
        ".stan",
        ".lua",
        ".pl",
        ".rb",
    }
)


def _copy_opaque_data_only(src: Path, dst: Path) -> None:
    """Copy strictly non-source data files into the witness-visible target directory."""
    ignore_dirs = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.rglob("*")):
        rel = item.relative_to(src)
        if any(part in ignore_dirs for part in rel.parts):
            continue
        if item.is_file() and item.suffix.lower() not in _OPAQUE_SOURCE_SUFFIXES:
            out_p = dst / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, out_p)


_FORBIDDEN_BROKER_EXACT_FLAGS: frozenset[str] = frozenset(
    {"-h", "--help", "-V", "--version", "--data", "--out", "--seed"}
)
_FORBIDDEN_BROKER_PREFIXES: tuple[str, ...] = ("--data=", "--out=", "--seed=")


def _validate_broker_extra_args(extra_args: Sequence[str]) -> str | None:
    """Reject CLI flags that short-circuit target execution or override broker-owned arguments."""
    for tok in extra_args:
        if tok in _FORBIDDEN_BROKER_EXACT_FLAGS or tok.startswith(_FORBIDDEN_BROKER_PREFIXES):
            return (
                f"Opaque broker rejected forbidden CLI argument {tok!r} "
                "(cannot override --data/--out/--seed or invoke --help/--version)"
            )
    return None


def _install_opaque_proxy_stub(opaque_repo: Path, target_script_relpath: str) -> None:
    """Write a zero-source-code IPC proxy stub (directory or Unix socket) at target relpath."""
    entry = opaque_repo / target_script_relpath
    entry.parent.mkdir(parents=True, exist_ok=True)
    stub = """\
import base64, json, os, secrets, socket, struct, sys, time
from pathlib import Path

def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise RuntimeError("Opaque broker closed connection unexpectedly")
        buf.extend(chunk)
    return bytes(buf)

def _call_broker_dir(broker_dir, payload):
    bdir = Path(broker_dir)
    req_id = f"{os.getpid()}_{time.monotonic_ns()}_{secrets.token_hex(4)}"
    req_tmp = bdir / f"req_{req_id}.tmp"
    req_file = bdir / f"req_{req_id}.json"
    resp_file = bdir / f"resp_{req_id}.json"
    req_tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(req_tmp, req_file)
    while not resp_file.is_file():
        time.sleep(0.005)
    raw = resp_file.read_text(encoding="utf-8")
    try:
        resp_file.unlink()
    except OSError:
        pass
    return json.loads(raw)

def main():
    args = sys.argv[1:]
    data_path = None
    out_path = None
    seed_val = "0"
    mode_val = None
    config_path = None
    extra = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--data" and i + 1 < len(args):
            data_path = args[i + 1]
            i += 2
        elif a.startswith("--data="):
            data_path = a.split("=", 1)[1]
            i += 1
        elif a == "--out" and i + 1 < len(args):
            out_path = args[i + 1]
            i += 2
        elif a.startswith("--out="):
            out_path = a.split("=", 1)[1]
            i += 1
        elif a == "--seed" and i + 1 < len(args):
            seed_val = str(args[i + 1])
            i += 2
        elif a.startswith("--seed="):
            seed_val = a.split("=", 1)[1]
            i += 1
        elif a == "--mode" and i + 1 < len(args):
            mode_val = str(args[i + 1])
            i += 2
        elif a.startswith("--mode="):
            mode_val = a.split("=", 1)[1]
            i += 1
        elif a == "--config" and i + 1 < len(args):
            config_path = args[i + 1]
            i += 2
        elif a.startswith("--config="):
            config_path = a.split("=", 1)[1]
            i += 1
        else:
            extra.append(a)
            i += 1
    data_b64 = None
    if data_path is not None and Path(data_path).is_file():
        data_b64 = base64.b64encode(Path(data_path).read_bytes()).decode("ascii")
    config_b64 = None
    if config_path is not None and Path(config_path).is_file():
        config_b64 = base64.b64encode(Path(config_path).read_bytes()).decode("ascii")
    payload = {
        "data_b64": data_b64,
        "seed": seed_val,
        "mode": mode_val,
        "config_b64": config_b64,
        "extra": extra,
    }
    broker_dir = os.environ.get("BLINDTRIAL_BROKER_DIR", "")
    if broker_dir:
        resp = _call_broker_dir(broker_dir, payload)
    else:
        req = json.dumps(payload).encode("utf-8")
        sock_path = os.environ["BLINDTRIAL_BROKER_SOCK"]
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.connect(sock_path)
            s.sendall(struct.pack(">I", len(req)) + req)
            hdr = _recv_exact(s, 4)
            (resp_len,) = struct.unpack(">I", hdr)
            resp = json.loads(_recv_exact(s, resp_len).decode("utf-8"))
    if resp.get("out_b64") is not None and out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(base64.b64decode(resp["out_b64"]))
    if resp.get("stdout"):
        sys.stdout.write(resp["stdout"])
    if resp.get("stderr"):
        sys.stderr.write(resp["stderr"])
    sys.exit(int(resp.get("returncode", 1)))

if __name__ == "__main__":
    main()
"""
    entry.write_text(stub, encoding="utf-8")


def _recv_framed_json(conn: socket.socket) -> dict[str, Any]:
    hdr = bytearray()
    while len(hdr) < 4:
        chunk = conn.recv(4 - len(hdr))
        if not chunk:
            raise ValueError("EOF reading broker frame header")
        hdr.extend(chunk)
    (length,) = struct.unpack(">I", bytes(hdr))
    if length <= 0 or length > _MAX_BROKER_FRAME_BYTES:
        raise ValueError(f"Invalid broker frame length {length}")
    body = bytearray()
    while len(body) < length:
        chunk = conn.recv(length - len(body))
        if not chunk:
            raise ValueError("EOF reading broker frame body")
        body.extend(chunk)
    parsed = json.loads(bytes(body).decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Broker payload must be a JSON object")
    return parsed


def _send_framed_json(conn: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload).encode("utf-8")
    conn.sendall(struct.pack(">I", len(raw)) + raw)


class _OpaqueTargetBroker:
    """Host-side IPC broker executing the real target in a separate isolated container/sandbox."""

    def __init__(
        self,
        *,
        staged_repo: Path,
        target_script_relpath: str,
        mode: IsolationMode,
        python_bin: str,
        docker_image: str,
        sock_path: Path,
        deadline: float,
        transport: str = "auto",
    ) -> None:
        self.staged_repo = staged_repo
        self.target_script_relpath = target_script_relpath
        self.mode = mode
        self.python_bin = python_bin
        self.docker_image = docker_image
        self.sock_path = sock_path
        self.broker_dir = sock_path.parent
        self.deadline = deadline
        if transport == "auto":
            has_af_unix = hasattr(socket, "AF_UNIX")
            self.transport = "unix" if (mode == IsolationMode.BWRAP and has_af_unix) else "dir"
        else:
            self.transport = transport
        self.invocations = 0
        self.input_hashes: set[str] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.broker_dir.mkdir(parents=True, exist_ok=True)
        if self.transport == "unix":
            if self.sock_path.exists():
                self.sock_path.unlink()
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(self.sock_path))
            srv.listen(16)
            srv.settimeout(0.1)
            self._sock = srv
            self._thread = threading.Thread(target=self._serve, daemon=True)
        else:
            self._thread = threading.Thread(target=self._serve_dir, daemon=True)
        self._thread.start()

    def stop(self) -> tuple[int, int]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        try:
            if self.sock_path.exists():
                self.sock_path.unlink()
        except OSError:
            pass
        with self._lock:
            return self.invocations, len(self.input_hashes)

    def _run_target_once(
        self,
        data_bytes: bytes | None,
        seed_val: str,
        extra_args: list[str],
        *,
        mode_val: str | None = None,
        config_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        remaining = max(0.5, self.deadline - time.monotonic())
        with tempfile.TemporaryDirectory(prefix="bt_tcall_") as call_tmp:
            call_dir = Path(call_tmp)
            in_file = call_dir / "input.csv"
            out_file = call_dir / "out.json"
            cfg_file = call_dir / "config.json"
            if data_bytes is not None:
                in_file.write_bytes(data_bytes)
            if config_bytes is not None:
                cfg_file.write_bytes(config_bytes)
            if self.mode == IsolationMode.SUBPROCESS_CLEAN:
                target_root = str(self.staged_repo)
                target_entry = str(self.staged_repo / self.target_script_relpath)
                bootstrap = (
                    "import runpy, sys; "
                    f"sys.path.insert(0, {target_root!r}); "
                    f"sys.argv = [{target_entry!r}, *sys.argv[1:]]; "
                    f"runpy.run_path({target_entry!r}, run_name='__main__')"
                )
                sim_args: list[str] = []
                if mode_val is not None:
                    sim_args.extend(["--mode", mode_val])
                if config_bytes is not None:
                    sim_args.extend(["--config", str(cfg_file)])
                cmd = [
                    self.python_bin,
                    "-I",
                    "-c",
                    bootstrap,
                    "--data",
                    str(in_file),
                    "--out",
                    str(out_file),
                    "--seed",
                    seed_val,
                    *sim_args,
                    *extra_args,
                ]
                env: dict[str, str] | None = _clean_local_env()
                cwd: str | None = str(self.staged_repo)
            elif self.mode == IsolationMode.SEATBELT:
                sb_tmp = call_dir / "tmp"
                sb_tmp.mkdir(parents=True, exist_ok=True)
                profile = _build_seatbelt_profile([call_dir, sb_tmp])
                target_root = str(self.staged_repo.resolve())
                target_entry = str((self.staged_repo / self.target_script_relpath).resolve())
                bootstrap_sb = (
                    "import runpy, sys; "
                    f"sys.path.insert(0, {target_root!r}); "
                    f"sys.argv = [{target_entry!r}, *sys.argv[1:]]; "
                    f"runpy.run_path({target_entry!r}, run_name='__main__')"
                )
                sim_args_sb: list[str] = []
                if mode_val is not None:
                    sim_args_sb.extend(["--mode", mode_val])
                if config_bytes is not None:
                    sim_args_sb.extend(["--config", str(cfg_file.resolve())])
                cmd = [
                    "sandbox-exec",
                    "-p",
                    profile,
                    self.python_bin,
                    "-I",
                    "-c",
                    bootstrap_sb,
                    "--data",
                    str(in_file.resolve()),
                    "--out",
                    str(out_file.resolve()),
                    "--seed",
                    seed_val,
                    *sim_args_sb,
                    *extra_args,
                ]
                env = _clean_local_env(
                    {"TMPDIR": str(sb_tmp.resolve()), "HOME": str(sb_tmp.resolve())}
                )
                cwd = target_root
            elif self.mode == IsolationMode.BWRAP:
                real_py = _bwrap_python_exec(self.python_bin)
                container_entry = f"/work/target/{self.target_script_relpath}"
                bootstrap_bwrap = (
                    "import runpy, sys; "
                    "sys.path.insert(0, '/work/target'); "
                    f"sys.argv = [{container_entry!r}, *sys.argv[1:]]; "
                    f"runpy.run_path({container_entry!r}, run_name='__main__')"
                )
                sim_args_c: list[str] = []
                if mode_val is not None:
                    sim_args_c.extend(["--mode", mode_val])
                if config_bytes is not None:
                    sim_args_c.extend(["--config", "/work/io/config.json"])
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
                    "--ro-bind-try",
                    "/etc/alternatives",
                    "/etc/alternatives",
                    *_bwrap_extra_ro_binds(self.python_bin),
                    "--dev",
                    "/dev",
                    "--tmpfs",
                    "/tmp",
                    "--ro-bind",
                    str(self.staged_repo),
                    "/work/target",
                    "--bind",
                    str(call_dir),
                    "/work/io",
                    "--unshare-net",
                    "--unshare-pid",
                    "--unshare-ipc",
                    "--unshare-uts",
                    "--new-session",
                    "--die-with-parent",
                    "--chdir",
                    "/work/target",
                    "--",
                    real_py,
                    "-I",
                    "-c",
                    bootstrap_bwrap,
                    "--data",
                    "/work/io/input.csv",
                    "--out",
                    "/work/io/out.json",
                    "--seed",
                    seed_val,
                    *sim_args_c,
                    *extra_args,
                ]
                env = {
                    "PATH": "/usr/bin:/bin",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONHASHSEED": "0",
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                }
                cwd = None
            else:
                container_entry = f"/work/target/{self.target_script_relpath}"
                bootstrap_docker = (
                    "import runpy, sys; "
                    "sys.path.insert(0, '/work/target'); "
                    f"sys.argv = [{container_entry!r}, *sys.argv[1:]]; "
                    f"runpy.run_path({container_entry!r}, run_name='__main__')"
                )
                sim_args_d: list[str] = []
                if mode_val is not None:
                    sim_args_d.extend(["--mode", mode_val])
                if config_bytes is not None:
                    sim_args_d.extend(["--config", "/work/io/config.json"])
                cmd = [
                    _oci_binary(self.mode),
                    "run",
                    "--rm",
                    "--network=none",
                    "--read-only",
                    "--pids-limit=64",
                    "--memory=512m",
                    "--cpus=1",
                    "--tmpfs",
                    "/tmp:rw,noexec,nosuid,size=128m",
                    "-v",
                    f"{self.staged_repo}:/work/target:ro",
                    "-v",
                    f"{call_dir}:/work/io:rw",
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
                    self.docker_image,
                    "python",
                    "-I",
                    "-c",
                    bootstrap_docker,
                    "--data",
                    "/work/io/input.csv",
                    "--out",
                    "/work/io/out.json",
                    "--seed",
                    seed_val,
                    *sim_args_d,
                    *extra_args,
                ]
                env = None
                cwd = None

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=cwd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=remaining,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return {
                    "returncode": 124,
                    "stdout": "",
                    "stderr": "Target call timed out",
                    "out_b64": None,
                }

            out_b64: str | None = None
            if out_file.is_file():
                out_b64 = base64.b64encode(out_file.read_bytes()).decode("ascii")
            clean_stderr = "\n".join(
                ln
                for ln in proc.stderr.splitlines()
                if "<frozen runpy>" not in ln and 'File "<string>", line 1, in <module>' not in ln
            )
            return {
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": clean_stderr or proc.stderr,
                "out_b64": out_b64,
            }

    def _process_request(self, req: dict[str, Any]) -> dict[str, Any]:
        data_b64 = req.get("data_b64")
        data_bytes = base64.b64decode(data_b64) if isinstance(data_b64, str) else None
        seed_val = str(req.get("seed", "0"))
        raw_mode = req.get("mode")
        mode_val = str(raw_mode) if isinstance(raw_mode, str) and raw_mode else None
        cfg_b64 = req.get("config_b64")
        config_bytes = base64.b64decode(cfg_b64) if isinstance(cfg_b64, str) else None
        raw_extra = req.get("extra", [])
        extra_args = [str(x) for x in raw_extra] if isinstance(raw_extra, list) else []
        arg_err = _validate_broker_extra_args(extra_args)
        if arg_err is not None:
            return {"returncode": 2, "stdout": "", "stderr": arg_err, "out_b64": None}
        resp = self._run_target_once(
            data_bytes,
            seed_val,
            extra_args,
            mode_val=mode_val,
            config_bytes=config_bytes,
        )
        out_b64 = resp.get("out_b64")
        has_valid_out = isinstance(out_b64, str) and len(out_b64) > 0
        if int(resp.get("returncode", 1)) == 0 and has_valid_out:
            with self._lock:
                self.invocations += 1
                if data_bytes is not None:
                    h = hashlib.sha256(data_bytes).hexdigest()
                    if mode_val or config_bytes is not None:
                        cfg_h = (
                            hashlib.sha256(config_bytes).hexdigest()
                            if config_bytes is not None
                            else ""
                        )
                        self.input_hashes.add(f"{h}:{seed_val}:{mode_val or ''}:{cfg_h}")
                    else:
                        self.input_hashes.add(f"{h}:{seed_val}")
        return resp

    def _handle_conn(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(5.0)
            req = _recv_framed_json(conn)
            resp = self._process_request(req)
            _send_framed_json(conn, resp)

    def _serve_dir(self) -> None:
        while not self._stop.is_set():
            try:
                req_files = sorted(self.broker_dir.glob("req_*.json"))
            except OSError:
                break
            if not req_files:
                time.sleep(0.005)
                continue
            for rf in req_files:
                req_id = rf.stem[len("req_") :]
                resp_tmp = self.broker_dir / f"resp_{req_id}.tmp"
                resp_file = self.broker_dir / f"resp_{req_id}.json"
                try:
                    raw = rf.read_text(encoding="utf-8")
                    rf.unlink(missing_ok=True)
                    parsed = json.loads(raw)
                    if not isinstance(parsed, dict):
                        raise ValueError("Broker payload must be a JSON object")
                    resp = self._process_request(parsed)
                except Exception as exc:  # noqa: BLE001 — reply error without crashing broker loop
                    resp = {"returncode": 1, "stdout": "", "stderr": str(exc), "out_b64": None}
                try:
                    resp_tmp.write_text(json.dumps(resp), encoding="utf-8")
                    os.replace(resp_tmp, resp_file)
                except OSError:
                    pass

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            try:
                self._handle_conn(conn)
            except Exception as exc:  # noqa: BLE001 — reply error without crashing broker loop
                try:
                    _send_framed_json(
                        conn, {"returncode": 1, "stdout": "", "stderr": str(exc), "out_b64": None}
                    )
                except OSError:
                    pass


def _install_receipt_wrapper(
    staged_repo: Path,
    real_dir: Path,
    target_script_relpath: str,
    receipt_log_container_path: str,
    real_script_container_path: str,
) -> bool:
    """Wrap staged target entry script to record genuine executions and input hashes."""
    entry = staged_repo / target_script_relpath
    if not entry.is_file():
        return False
    real_dir.mkdir(parents=True, exist_ok=True)
    real_copy = real_dir / "entry_script.py"
    real_copy.write_bytes(entry.read_bytes())
    wrapper_code = (
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "_ORIG_FILE = str(Path(__file__).resolve())\n"
        "_HERE = str(Path(_ORIG_FILE).parent)\n"
        "if _HERE not in sys.path:\n"
        "    sys.path.insert(0, _HERE)\n"
        "_data_hash = 'none'\n"
        "_out_path = None\n"
        "_seed_val = '0'\n"
        "_mode_val = ''\n"
        "_cfg_hash = ''\n"
        "_has_short_circuit = False\n"
        "_argv = sys.argv[1:]\n"
        "_idx = 0\n"
        "while _idx < len(_argv):\n"
        "    _arg = _argv[_idx]\n"
        "    if _arg in ('-h', '--help', '-V', '--version'):\n"
        "        _has_short_circuit = True\n"
        "        _idx += 1\n"
        "    elif _arg == '--data' and _idx + 1 < len(_argv):\n"
        "        _dp = Path(_argv[_idx + 1])\n"
        "        if _dp.is_file():\n"
        "            _data_hash = hashlib.sha256(_dp.read_bytes()).hexdigest()\n"
        "        _idx += 2\n"
        "    elif _arg.startswith('--data='):\n"
        "        _dp = Path(_arg.split('=', 1)[1])\n"
        "        if _dp.is_file():\n"
        "            _data_hash = hashlib.sha256(_dp.read_bytes()).hexdigest()\n"
        "        _idx += 1\n"
        "    elif _arg == '--out' and _idx + 1 < len(_argv):\n"
        "        _out_path = _argv[_idx + 1]\n"
        "        _idx += 2\n"
        "    elif _arg.startswith('--out='):\n"
        "        _out_path = _arg.split('=', 1)[1]\n"
        "        _idx += 1\n"
        "    elif _arg == '--seed' and _idx + 1 < len(_argv):\n"
        "        _seed_val = str(_argv[_idx + 1])\n"
        "        _idx += 2\n"
        "    elif _arg.startswith('--seed='):\n"
        "        _seed_val = _arg.split('=', 1)[1]\n"
        "        _idx += 1\n"
        "    elif _arg == '--mode' and _idx + 1 < len(_argv):\n"
        "        _mode_val = str(_argv[_idx + 1])\n"
        "        _idx += 2\n"
        "    elif _arg.startswith('--mode='):\n"
        "        _mode_val = _arg.split('=', 1)[1]\n"
        "        _idx += 1\n"
        "    elif _arg == '--config' and _idx + 1 < len(_argv):\n"
        "        _cp = Path(_argv[_idx + 1])\n"
        "        if _cp.is_file():\n"
        "            _cfg_hash = hashlib.sha256(_cp.read_bytes()).hexdigest()\n"
        "        _idx += 2\n"
        "    elif _arg.startswith('--config='):\n"
        "        _cp = Path(_arg.split('=', 1)[1])\n"
        "        if _cp.is_file():\n"
        "            _cfg_hash = hashlib.sha256(_cp.read_bytes()).hexdigest()\n"
        "        _idx += 1\n"
        "    else:\n"
        "        _idx += 1\n"
        "if not _has_short_circuit and _out_path is not None:\n"
        "    _pre_op = Path(_out_path)\n"
        "    if _pre_op.is_file():\n"
        "        try:\n"
        "            _pre_op.unlink()\n"
        "        except OSError:\n"
        "            pass\n"
        f"_src = Path({real_script_container_path!r}).read_text(encoding='utf-8')\n"
        "_ns = {\n"
        "    '__name__': '__main__',\n"
        "    '__file__': _ORIG_FILE,\n"
        "    '__package__': None,\n"
        "    '__cached__': None,\n"
        "    '__builtins__': __builtins__,\n"
        "}\n"
        "_exit_exc = None\n"
        "_rc_ok = False\n"
        "try:\n"
        "    exec(compile(_src, _ORIG_FILE, 'exec'), _ns, _ns)\n"
        "    _rc_ok = True\n"
        "except SystemExit as _se:\n"
        "    _exit_exc = _se\n"
        "    _rc_ok = _se.code in (None, 0)\n"
        "if _rc_ok and not _has_short_circuit and _out_path is not None:\n"
        "    _op = Path(_out_path)\n"
        "    _out_ok = _op.is_file() and _op.stat().st_size > 0\n"
        "    if _out_ok:\n"
        "        if _data_hash == 'none':\n"
        "            _key = 'none'\n"
        "        elif _mode_val or _cfg_hash:\n"
        "            _key = f'{_data_hash}:{_seed_val}:{_mode_val}:{_cfg_hash}'\n"
        "        else:\n"
        "            _key = f'{_data_hash}:{_seed_val}'\n"
        f"        with open({receipt_log_container_path!r}, 'a', encoding='utf-8') as _rf:\n"
        "            _rf.write(json.dumps({'data_sha256': _key}) + '\\n')\n"
        "if _exit_exc is not None:\n"
        "    raise _exit_exc\n"
    )
    entry.write_text(wrapper_code, encoding="utf-8")
    return True


def _read_receipts(receipt_host_path: Path) -> tuple[int, int]:
    """Read receipt JSONL strictly; fail loud on malformed lines."""
    if not receipt_host_path.is_file():
        return 0, 0
    invocations = 0
    hashes: set[str] = set()
    for lineno, line in enumerate(
        receipt_host_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted receipt JSONL at line {lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Receipt entry at line {lineno} must be a JSON object")
        invocations += 1
        h = str(obj.get("data_sha256", ""))
        if h and h != "none" and not h.startswith("none:"):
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
    opaque_target: bool = False,
    target_script_relpath: str = "run.py",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    extra_ro_binds: Sequence[Path] = (),
    extra_rw_binds: Sequence[tuple[Path, str]] = (),
    extra_env: Mapping[str, str] | None = None,
    memory_mb: int = 512,
    forbidden_globs: Sequence[str] = (),
) -> SingleRunResult:
    with tempfile.TemporaryDirectory(prefix="bt_") as tmp_str:
        tmp = Path(tmp_str)
        staged_repo = tmp / "target"
        _copy_repo_clean(repo_dir, staged_repo, forbidden_globs=forbidden_globs)
        witness_file = tmp / "witness.py"
        witness_file.write_text(witness.code, encoding="utf-8")

        receipt_nonce = secrets.token_hex(6)
        receipts_host_dir = tmp / f"r_{receipt_nonce}"
        receipts_host_file = receipts_host_dir / "invocations.jsonl"
        real_host_dir = tmp / "real_target"
        wrapped = False

        use_broker = opaque_target and (staged_repo / target_script_relpath).is_file()
        broker: _OpaqueTargetBroker | None = None
        witness_target_dir = staged_repo
        sock_dir = tmp / f"s_{receipt_nonce}"
        sock_host_path = sock_dir / "b.sock"

        if use_broker:
            opaque_repo = tmp / "opaque"
            _copy_opaque_data_only(staged_repo, opaque_repo)
            _install_opaque_proxy_stub(opaque_repo, target_script_relpath)
            witness_target_dir = opaque_repo
            broker = _OpaqueTargetBroker(
                staged_repo=staged_repo,
                target_script_relpath=target_script_relpath,
                mode=mode,
                python_bin=python_bin,
                docker_image=docker_image,
                sock_path=sock_host_path,
                deadline=time.monotonic() + timeout_seconds,
            )
            broker.start()

        try:
            _build_extra_bwrap_mounts(extra_ro_binds, extra_rw_binds)
            if mode == IsolationMode.SUBPROCESS_CLEAN:
                if require_target_execution and not use_broker:
                    receipts_host_dir.mkdir(parents=True, exist_ok=True)
                    wrapped = _install_receipt_wrapper(
                        staged_repo,
                        real_host_dir,
                        target_script_relpath,
                        str(receipts_host_file),
                        str(real_host_dir / "entry_script.py"),
                    )
                env = _clean_local_env(extra_env)
                env["BLINDTRIAL_TARGET_DIR"] = str(witness_target_dir)
                if use_broker and broker is not None:
                    if broker.transport == "dir":
                        env["BLINDTRIAL_BROKER_DIR"] = str(sock_dir)
                    else:
                        env["BLINDTRIAL_BROKER_SOCK"] = str(sock_host_path)
                cmd = [python_bin, "-I", str(witness_file)]
                cwd: str | None = str(witness_target_dir)
            elif mode == IsolationMode.SEATBELT:
                sb_tmp = tmp / f"sbtmp_{receipt_nonce}"
                sb_tmp.mkdir(parents=True, exist_ok=True)
                writable_dirs: list[Path] = [sb_tmp]
                if use_broker:
                    writable_dirs.append(sock_dir)
                elif require_target_execution:
                    receipts_host_dir.mkdir(parents=True, exist_ok=True)
                    wrapped = _install_receipt_wrapper(
                        staged_repo,
                        real_host_dir,
                        target_script_relpath,
                        str(receipts_host_file.resolve()),
                        str((real_host_dir / "entry_script.py").resolve()),
                    )
                    if wrapped:
                        writable_dirs.append(receipts_host_dir)
                for p_rw, _dst_rw in extra_rw_binds:
                    res_rw = p_rw.resolve()
                    if not _is_safe_rw_cache_dir(res_rw):
                        raise ValueError(f"Unsafe or missing extra_rw_bind directory: {p_rw}")
                    writable_dirs.append(res_rw)
                profile = _build_seatbelt_profile(writable_dirs)
                env = _clean_local_env(extra_env)
                env["BLINDTRIAL_TARGET_DIR"] = str(witness_target_dir.resolve())
                env["TMPDIR"] = str(sb_tmp.resolve())
                env["HOME"] = str(sb_tmp.resolve())
                if use_broker:
                    env["BLINDTRIAL_BROKER_DIR"] = str(sock_dir.resolve())
                cmd = ["sandbox-exec", "-p", profile, python_bin, "-I", str(witness_file.resolve())]
                cwd = str(witness_target_dir.resolve())
            elif mode == IsolationMode.BWRAP:
                real_py = _bwrap_python_exec(python_bin)
                container_target = "/work/target"
                container_witness = "/work/witness.py"
                container_rcpt_dir = f"/work/.bt_r_{receipt_nonce}"
                container_real_dir = f"/work/.bt_t_{receipt_nonce}"
                container_sock_dir = f"/work/.bt_s_{receipt_nonce}"
                extra_binds: list[str] = _build_extra_bwrap_mounts(
                    extra_ro_binds, extra_rw_binds
                )
                if use_broker:
                    extra_binds.extend(["--bind", str(sock_dir), container_sock_dir])
                elif require_target_execution:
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
                env = _merge_extra_env(
                    {
                        "PATH": "/usr/bin:/bin",
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONHASHSEED": "0",
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                        "BLINDTRIAL_TARGET_DIR": container_target,
                    },
                    extra_env,
                )
                if use_broker:
                    env["BLINDTRIAL_BROKER_SOCK"] = f"{container_sock_dir}/b.sock"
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
                    "--ro-bind-try",
                    "/etc/alternatives",
                    "/etc/alternatives",
                    *_bwrap_extra_ro_binds(python_bin),
                    "--dev",
                    "/dev",
                    "--tmpfs",
                    "/tmp",
                    "--ro-bind",
                    str(witness_target_dir),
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
                container_sock_dir = f"/work/.bt_s_{receipt_nonce}"
                docker_extra: list[str] = []
                if use_broker:
                    if broker is not None and broker.transport == "dir":
                        docker_extra.extend(
                            [
                                "-v",
                                f"{sock_dir}:{container_sock_dir}:rw",
                                "-e",
                                f"BLINDTRIAL_BROKER_DIR={container_sock_dir}",
                            ]
                        )
                    else:
                        docker_extra.extend(
                            [
                                "-v",
                                f"{sock_dir}:{container_sock_dir}:rw",
                                "-e",
                                f"BLINDTRIAL_BROKER_SOCK={container_sock_dir}/b.sock",
                            ]
                        )
                elif require_target_execution:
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
                for p_ro in extra_ro_binds:
                    res_ro = p_ro.resolve()
                    if not _is_safe_extra_ro_bind(res_ro):
                        raise ValueError(f"Unsafe or missing extra_ro_bind directory: {p_ro}")
                    docker_extra.extend(["-v", f"{res_ro}:{res_ro}:ro"])
                for p_rw, dst_rw in extra_rw_binds:
                    res_rw = p_rw.resolve()
                    if not _is_safe_rw_cache_dir(res_rw):
                        raise ValueError(f"Unsafe or missing extra_rw_bind directory: {p_rw}")
                    norm_rw = _validate_container_mount_dst(dst_rw)
                    docker_extra.extend(["-v", f"{res_rw}:{norm_rw}:rw"])
                if extra_env:
                    for ek, ev in extra_env.items():
                        if str(ek) in _PROTECTED_ENV_KEYS:
                            raise ValueError(f"extra_env cannot override protected key {ek!r}")
                        docker_extra.extend(["-e", f"{ek}={ev}"])
                env = {}
                cmd = [
                    _oci_binary(mode),
                    "run",
                    "--rm",
                    "--network=none",
                    "--read-only",
                    "--pids-limit=128",
                    f"--memory={int(memory_mb)}m",
                    "--cpus=1",
                    "--tmpfs",
                    "/tmp:rw,noexec,nosuid,size=256m",
                    "-v",
                    f"{witness_target_dir}:/work/target:ro",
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
                    env=env if mode not in _OCI_MODES else None,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
                if broker is not None:
                    inv_cnt, hash_cnt = broker.stop()
                    broker = None
                elif require_target_execution and wrapped:
                    inv_cnt, hash_cnt = _read_receipts(receipts_host_file)
                else:
                    inv_cnt, hash_cnt = None, None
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
        finally:
            if broker is not None:
                broker.stop()


def _parse_witness_evidence(stdout: str) -> dict[str, float]:
    """Parse final JSON line emitted by a witness script and enforce bounded finite floats."""
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        return {}
    raw = json.loads(lines[-1])
    if not isinstance(raw, dict):
        raise ValueError("Witness JSON evidence line must be a JSON object")
    return assert_finite_mapping(raw, context="witness_evidence")


def _check_receipts_for_conviction(
    witness: WitnessScript,
    run_res: SingleRunResult,
    *,
    replay_label: str,
) -> str | None:
    inv_cnt = run_res.target_invocations or 0
    hash_cnt = run_res.distinct_input_hashes or 0
    if inv_cnt < 1:
        return f"bluff_detected ({replay_label}): witness exited 42 without invoking target script"
    if witness.failure_class in _PERTURBATION_CLASSES and hash_cnt < 2:
        return (
            f"bluff_detected ({replay_label}): {witness.failure_class.value} requires >= 2 "
            f"distinct input datasets, observed {hash_cnt}"
        )
    return None


def run_target_script_isolated(
    repo_dir: Path,
    script_relpath: str,
    data_relpath: str,
    *,
    seed: int = 0,
    timeout_seconds: float = 30.0,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    python_bin: str = sys.executable,
    forbidden_globs: Sequence[str] = (),
) -> dict[str, float]:
    """Execute a target pipeline script inside clean isolation and return finite JSON metrics."""
    timeout_val = _validate_timeout_seconds(timeout_seconds)
    if require_digest_pin and preferred_backend in _OCI_MODES:
        validate_docker_digest_pin(docker_image)
    mode, _net_iso = select_backend(
        preferred_backend,
        strict_isolation=strict_isolation,
        python_bin=python_bin,
    )
    if require_digest_pin and mode in _OCI_MODES:
        validate_docker_digest_pin(docker_image)
    data_src = repo_dir / data_relpath
    if not data_src.is_file():
        raise FileNotFoundError(f"Target data file missing: {data_src}")
    before_hash = hash_directory(repo_dir)
    with tempfile.TemporaryDirectory(prefix="bt_iso_run_") as td:
        td_path = Path(td)
        staged = td_path / "target"
        _copy_repo_clean(repo_dir, staged, forbidden_globs=forbidden_globs)
        io_dir = td_path / "io"
        io_dir.mkdir()
        out_file = io_dir / "out.json"
        if mode == IsolationMode.BWRAP:
            real_py = _bwrap_python_exec(python_bin)
            container_entry = f"/work/target/{script_relpath}"
            bootstrap = (
                "import runpy, sys; "
                "sys.path.insert(0, '/work/target'); "
                f"sys.argv = [{container_entry!r}, *sys.argv[1:]]; "
                f"runpy.run_path({container_entry!r}, run_name='__main__')"
            )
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
                "--ro-bind-try",
                "/etc/alternatives",
                "/etc/alternatives",
                *_bwrap_extra_ro_binds(python_bin),
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--ro-bind",
                str(staged),
                "/work/target",
                "--bind",
                str(io_dir),
                "/work/io",
                "--unshare-net",
                "--unshare-pid",
                "--unshare-ipc",
                "--unshare-uts",
                "--new-session",
                "--die-with-parent",
                "--chdir",
                "/work/target",
                "--",
                real_py,
                "-I",
                "-c",
                bootstrap,
                "--data",
                f"/work/target/{data_relpath}",
                "--out",
                "/work/io/out.json",
                "--seed",
                str(seed),
            ]
            env: dict[str, str] | None = {
                "PATH": "/usr/bin:/bin",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
            cwd: str | None = None
        elif mode == IsolationMode.SEATBELT:
            sb_tmp = td_path / "tmp"
            sb_tmp.mkdir(parents=True, exist_ok=True)
            profile = _build_seatbelt_profile([io_dir, sb_tmp])
            target_root = str(staged.resolve())
            target_entry = str((staged / script_relpath).resolve())
            bootstrap = (
                "import runpy, sys; "
                f"sys.path.insert(0, {target_root!r}); "
                f"sys.argv = [{target_entry!r}, *sys.argv[1:]]; "
                f"runpy.run_path({target_entry!r}, run_name='__main__')"
            )
            cmd = [
                "sandbox-exec",
                "-p",
                profile,
                python_bin,
                "-I",
                "-c",
                bootstrap,
                "--data",
                str((staged / data_relpath).resolve()),
                "--out",
                str(out_file.resolve()),
                "--seed",
                str(seed),
            ]
            env = _clean_local_env({"TMPDIR": str(sb_tmp.resolve()), "HOME": str(sb_tmp.resolve())})
            cwd = target_root
        elif mode in _OCI_MODES:
            container_entry = f"/work/target/{script_relpath}"
            bootstrap = (
                "import runpy, sys; "
                "sys.path.insert(0, '/work/target'); "
                f"sys.argv = [{container_entry!r}, *sys.argv[1:]]; "
                f"runpy.run_path({container_entry!r}, run_name='__main__')"
            )
            cmd = [
                _oci_binary(mode),
                "run",
                "--rm",
                "--network=none",
                "--read-only",
                "--pids-limit=64",
                "--memory=512m",
                "--cpus=1",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=128m",
                "-v",
                f"{staged}:/work/target:ro",
                "-v",
                f"{io_dir}:/work/io:rw",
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
                "-c",
                bootstrap,
                "--data",
                f"/work/target/{data_relpath}",
                "--out",
                "/work/io/out.json",
                "--seed",
                str(seed),
            ]
            env = None
            cwd = None
        else:
            target_root = str(staged)
            target_entry = str(staged / script_relpath)
            bootstrap = (
                "import runpy, sys; "
                f"sys.path.insert(0, {target_root!r}); "
                f"sys.argv = [{target_entry!r}, *sys.argv[1:]]; "
                f"runpy.run_path({target_entry!r}, run_name='__main__')"
            )
            cmd = [
                python_bin,
                "-I",
                "-c",
                bootstrap,
                "--data",
                str(staged / data_relpath),
                "--out",
                str(out_file),
                "--seed",
                str(seed),
            ]
            env = _clean_local_env()
            cwd = str(staged)
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_val,
            check=False,
        )
        if hash_directory(repo_dir) != before_hash:
            raise RuntimeError(
                f"Host repository {repo_dir} mutated during isolated target execution"
            )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Pipeline crashed with exit {proc.returncode} (not silent): "
                f"{proc.stderr.strip()[-300:]}"
            )
        if not out_file.is_file():
            raise RuntimeError(f"Pipeline exited 0 without writing --out file {out_file.name}")
        raw = json.loads(out_file.read_text(encoding="utf-8"))
        return assert_finite_mapping(raw, context=f"metrics({repo_dir.name})")


def run_isolated_python_task(
    script_path: Path,
    *,
    ro_mounts: Mapping[str, Path] | None = None,
    io_dir: Path,
    args: Sequence[str] = (),
    timeout_seconds: float = 120.0,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    python_bin: str = sys.executable,
    extra_ro_binds: Sequence[Path] = (),
    extra_rw_binds: Sequence[tuple[Path, str]] = (),
    extra_env: Mapping[str, str] | None = None,
    memory_mb: int = 4096,
) -> SingleRunResult:
    """Execute one standalone Python script inside OS-level read-only network isolation.

    Designed for split-isolated simulator execution (for example mounting strictly
    building-split data read-only while holding checking/locked splits outside the
    container). Raises ``IsolationUnavailableError`` if ``strict_isolation=True`` and
    neither ``bwrap`` nor ``docker`` is available.
    """
    timeout_val = _validate_timeout_seconds(timeout_seconds)
    if not script_path.is_file():
        raise FileNotFoundError(f"Task script does not exist: {script_path}")
    if not io_dir.is_dir():
        raise FileNotFoundError(f"Task io_dir does not exist: {io_dir}")
    if isinstance(memory_mb, bool) or not isinstance(memory_mb, int) or memory_mb < 128:
        raise ValueError(f"memory_mb must be an integer >= 128, got {memory_mb!r}")
    if require_digest_pin and preferred_backend in _OCI_MODES:
        validate_docker_digest_pin(docker_image)
    mode, _net_iso = select_backend(
        preferred_backend,
        strict_isolation=strict_isolation,
        python_bin=python_bin,
    )
    if require_digest_pin and mode in _OCI_MODES:
        validate_docker_digest_pin(docker_image)

    raw_mounts = {} if ro_mounts is None else dict(ro_mounts)
    mounts: dict[str, Path] = {}
    for dst_mount, src_path in raw_mounts.items():
        norm_mount = _validate_container_mount_dst(dst_mount)
        if not src_path.exists():
            raise FileNotFoundError(f"Mount source does not exist: {src_path}")
        mounts[norm_mount] = src_path

    validated_bwrap_binds = _build_extra_bwrap_mounts(extra_ro_binds, extra_rw_binds)

    base_env = (
        {
            "PATH": "/usr/bin:/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        if mode in (IsolationMode.BWRAP, IsolationMode.DOCKER, IsolationMode.PODMAN)
        else _clean_local_env()
    )
    env_map: dict[str, str] = _merge_extra_env(base_env, extra_env)
    run_env: dict[str, str] | None = env_map

    if mode == IsolationMode.BWRAP:
        real_py = _bwrap_python_exec(python_bin)
        extra_binds = list(validated_bwrap_binds)
        for dst_mount, src_path in sorted(mounts.items()):
            extra_binds.extend(["--ro-bind", str(src_path.resolve()), dst_mount])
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
            "--ro-bind-try",
            "/etc/alternatives",
            "/etc/alternatives",
            *_bwrap_extra_ro_binds(python_bin),
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--ro-bind",
            str(script_path.resolve()),
            "/work/task.py",
            "--bind",
            str(io_dir.resolve()),
            "/work/io",
            *extra_binds,
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--new-session",
            "--die-with-parent",
            "--chdir",
            "/work/io",
            "--",
            real_py,
            "-I",
            "/work/task.py",
            *[str(a) for a in args],
        ]
        cwd: str | None = None
    elif mode == IsolationMode.SEATBELT:
        writable_sb: list[Path] = [io_dir.resolve()]
        for p_rw, _dst_rw in extra_rw_binds:
            res_rw = p_rw.resolve()
            if not _is_safe_rw_cache_dir(res_rw):
                raise ValueError(f"Unsafe or missing extra_rw_bind directory: {p_rw}")
            writable_sb.append(res_rw)
        profile = _build_seatbelt_profile(writable_sb)
        cmd = [
            "sandbox-exec",
            "-p",
            profile,
            python_bin,
            "-I",
            str(script_path.resolve()),
            *[str(a) for a in args],
        ]
        cwd = str(io_dir.resolve())
    elif mode in _OCI_MODES:
        docker_extra: list[str] = []
        for dst_mount, src_path in sorted(mounts.items()):
            docker_extra.extend(["-v", f"{src_path.resolve()}:{dst_mount}:ro"])
        for p_ro in extra_ro_binds:
            res_ro = p_ro.resolve()
            if not _is_safe_extra_ro_bind(res_ro):
                raise ValueError(f"Unsafe or missing extra_ro_bind directory: {p_ro}")
            docker_extra.extend(["-v", f"{res_ro}:{res_ro}:ro"])
        for p_rw, dst_rw in extra_rw_binds:
            res_rw = p_rw.resolve()
            if not _is_safe_rw_cache_dir(res_rw):
                raise ValueError(f"Unsafe or missing extra_rw_bind directory: {p_rw}")
            norm_rw = _validate_container_mount_dst(dst_rw)
            docker_extra.extend(["-v", f"{res_rw}:{norm_rw}:rw"])
        for ek, ev in sorted(env_map.items()):
            docker_extra.extend(["-e", f"{ek}={ev}"])
        cmd = [
            _oci_binary(mode),
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--pids-limit=256",
            f"--memory={int(memory_mb)}m",
            "--cpus=2",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=512m",
            "-v",
            f"{script_path.resolve()}:/work/task.py:ro",
            "-v",
            f"{io_dir.resolve()}:/work/io:rw",
            *docker_extra,
            "-w",
            "/work/io",
            docker_image,
            "python",
            "-I",
            "/work/task.py",
            *[str(a) for a in args],
        ]
        run_env = None
        cwd = None
    else:
        cmd = [python_bin, "-I", str(script_path.resolve()), *[str(a) for a in args]]
        cwd = str(io_dir.resolve())

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=run_env,
            capture_output=True,
            text=True,
            timeout=timeout_val,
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


def verify_witness(
    repo_dir: Path,
    witness: WitnessScript,
    *,
    preferred_backend: IsolationMode | None = None,
    strict_isolation: bool = True,
    timeout_seconds: float = 30.0,
    double_replay: bool = True,
    parallel_double_replay: bool = False,
    require_target_execution: bool = False,
    opaque_target: bool = False,
    target_script_relpath: str = "run.py",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    require_digest_pin: bool = False,
    python_bin: str = sys.executable,
    extra_ro_binds: Sequence[Path] = (),
    extra_rw_binds: Sequence[tuple[Path, str]] = (),
    extra_env: Mapping[str, str] | None = None,
    memory_mb: int = 512,
    forbidden_globs: Sequence[str] = (),
) -> ReplayVerdict:
    """Execute a witness in clean isolation and require deterministic replay to convict."""
    timeout_val = _validate_timeout_seconds(timeout_seconds)
    if require_digest_pin and preferred_backend in _OCI_MODES:
        validate_docker_digest_pin(docker_image)
    mode, net_isolated = select_backend(
        preferred_backend,
        strict_isolation=strict_isolation,
        python_bin=python_bin,
    )
    if require_digest_pin and mode in _OCI_MODES:
        validate_docker_digest_pin(docker_image)
    repo_hash = hash_directory(repo_dir)
    witness_hash = witness.content_hash()

    def _run_one() -> SingleRunResult:
        return _execute_once(
            repo_dir,
            witness,
            mode,
            timeout_val,
            python_bin,
            require_target_execution=require_target_execution,
            opaque_target=opaque_target,
            target_script_relpath=target_script_relpath,
            docker_image=docker_image,
            extra_ro_binds=extra_ro_binds,
            extra_rw_binds=extra_rw_binds,
            extra_env=extra_env,
            memory_mb=memory_mb,
            forbidden_globs=forbidden_globs,
        )

    t_all = time.monotonic()
    run2: SingleRunResult | None = None
    if double_replay and parallel_double_replay:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_run_one)
            f2 = pool.submit(_run_one)
            run1 = f1.result()
            run2 = f2.result()
        if hash_directory(repo_dir) != repo_hash:
            raise RuntimeError(
                f"Host repository {repo_dir} mutated during isolated witness execution"
            )
        elapsed_total = time.monotonic() - t_all
    else:
        run1 = _run_one()
        if hash_directory(repo_dir) != repo_hash:
            raise RuntimeError(
                f"Host repository {repo_dir} mutated during isolated witness execution"
            )
        elapsed_total = run1.wall_seconds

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
            detail=f"Witness timed out after {timeout_val:.1f}s",
            wall_seconds=elapsed_total,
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
            wall_seconds=elapsed_total,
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
            wall_seconds=elapsed_total,
            target_invocations=run1.target_invocations,
            distinct_input_hashes=run1.distinct_input_hashes,
        )

    # Opt-in anti-bluff gate on run1
    enforce_receipts = require_target_execution or opaque_target
    if run1.exit_code == CONVICT_EXIT_CODE and enforce_receipts:
        bluff_err = _check_receipts_for_conviction(witness, run1, replay_label="run1")
        if bluff_err is not None:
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
                detail=bluff_err,
                wall_seconds=elapsed_total,
                target_invocations=run1.target_invocations or 0,
                distinct_input_hashes=run1.distinct_input_hashes or 0,
            )

    total_wall = elapsed_total
    reproducible = False
    if double_replay:
        if run2 is None:
            run2 = _run_one()
            if hash_directory(repo_dir) != repo_hash:
                raise RuntimeError(
                    f"Host repository {repo_dir} mutated during second isolated witness replay"
                )
            total_wall += run2.wall_seconds

        # Opt-in anti-bluff gate on run2 as well (closes Seat 1 single-replay receipt loophole)
        if run2.exit_code == CONVICT_EXIT_CODE and enforce_receipts:
            bluff_err2 = _check_receipts_for_conviction(witness, run2, replay_label="run2")
            if bluff_err2 is not None:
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
                    detail=bluff_err2,
                    wall_seconds=total_wall,
                    target_invocations=run2.target_invocations or 0,
                    distinct_input_hashes=run2.distinct_input_hashes or 0,
                )

        inconc_reason = "Witness failed deterministic double-replay consistency check"
        if run2.timed_out:
            inconc_reason = f"Second witness replay timed out after {timeout_val:.1f}s"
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
