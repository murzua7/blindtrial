"""Pure-stdlib cross-artifact archive sealing and AST seam probes (P0-25, QEDCheck Wave B split).

Covers canonical inner-ZIP member hashing, deterministic SHA-256 manifest sealing with 1-bit
tamper refusal, 3 missing Python AST seam probes, and a crashed-log-to-table refusal gate.
Live dual Z3 + Lean 4.37.1 subprocess verification remains Deferred until pinned binaries exist.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import pathlib
import zipfile
from collections.abc import Mapping, Sequence

EXCULPATED_BENIGN: str = "EXCULPATED_BENIGN"
SPLIT_BRAIN_CONFLICT: str = "SPLIT_BRAIN_CONFLICT"
SEAL_OK: str = "SEAL_OK"
SEAL_DIGEST_CORRUPT: str = "SEAL_DIGEST_CORRUPT"

_SOLVER_NAMES: frozenset[str] = frozenset(
    {
        "linear_sum_assignment",
        "linprog",
        "milp",
        "minimize",
        "solve_ivp",
        "least_squares",
    }
)


def canonical_zip_digest(zip_path: pathlib.Path | str) -> str:
    """Compute timestamp- and ordering-invariant SHA-256 digest of inner ZIP member bytes."""
    p = pathlib.Path(zip_path)
    if not p.is_file():
        raise FileNotFoundError(f"ZIP archive not found: {p}")
    h = hashlib.sha256()
    with zipfile.ZipFile(p, "r") as zf:
        names = sorted(info.filename for info in zf.infolist() if not info.is_dir())
        for name in names:
            data = zf.read(name)
            mh = hashlib.sha256(data).hexdigest()
            h.update(f"{name}\0{len(data)}\0{mh}\n".encode())
    return h.hexdigest()


def compare_zip_archives(zip_a: pathlib.Path | str, zip_b: pathlib.Path | str) -> str:
    """Distinguish benign timestamp/order ZIP repacks from semantic payload swaps."""
    return (
        EXCULPATED_BENIGN
        if canonical_zip_digest(zip_a) == canonical_zip_digest(zip_b)
        else SPLIT_BRAIN_CONFLICT
    )


def seal_manifest(files: Mapping[str, pathlib.Path | str]) -> dict[str, object]:
    """Build a deterministic SHA-256 sealed manifest over named artifact files."""
    if not files:
        raise ValueError("files mapping must be non-empty")
    digests: dict[str, dict[str, object]] = {}
    for logical_name in sorted(files):
        fp = pathlib.Path(files[logical_name])
        raw = fp.read_bytes()
        digests[logical_name] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    canonical_body = json.dumps(digests, sort_keys=True, separators=(",", ":"), allow_nan=False)
    root_digest = hashlib.sha256(canonical_body.encode("utf-8")).hexdigest()
    return {
        "schema": "blindtrial.archive_seal.v1",
        "files": digests,
        "root_sha256": root_digest,
    }


def verify_manifest_seal(
    manifest: Mapping[str, object],
    files: Mapping[str, pathlib.Path | str],
) -> str:
    """Verify every tracked file and root digest; 1-bit tamper returns SEAL_DIGEST_CORRUPT."""
    recorded = manifest.get("files")
    root_expected = manifest.get("root_sha256")
    if not isinstance(recorded, Mapping) or not isinstance(root_expected, str):
        return SEAL_DIGEST_CORRUPT
    canonical_body = json.dumps(recorded, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(canonical_body.encode("utf-8")).hexdigest() != root_expected:
        return SEAL_DIGEST_CORRUPT
    if set(recorded) != set(files):
        return SEAL_DIGEST_CORRUPT
    for name, meta in recorded.items():
        if not isinstance(meta, Mapping):
            return SEAL_DIGEST_CORRUPT
        fp = pathlib.Path(files[name])
        if not fp.is_file():
            return SEAL_DIGEST_CORRUPT
        raw = fp.read_bytes()
        if len(raw) != meta.get("bytes") or hashlib.sha256(raw).hexdigest() != meta.get("sha256"):
            return SEAL_DIGEST_CORRUPT
    return SEAL_OK


def _is_std_call(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "std":
            return True
        if isinstance(node.func, ast.Name) and node.func.id in {"std", "stdev"}:
            return True
    return False


def _is_raw_len_or_n(node: ast.AST) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len":
        return True
    return False


def scan_qedcheck_seams(source: str) -> list[dict[str, object]]:
    """Run 3 QEDCheck Python AST seam probes (std/N, fail-open .get(..., True), uncalled solver)."""
    tree = ast.parse(source)
    findings: list[dict[str, object]] = []

    imported_solvers: dict[str, int] = {}
    called_names: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name in _SOLVER_NAMES:
                    imported_solvers[local] = node.lineno
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called_names.add(node.func.attr)
                # Detect fail-open .get(key, True)
                if (
                    node.func.attr == "get"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value is True
                ):
                    findings.append(
                        {
                            "rule_id": "METRIC_DEFAULT_SUCCESS_BIAS",
                            "line": node.lineno,
                            "detail": "Fail-open .get(..., True) biases missing keys toward True.",
                        }
                    )
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if _is_std_call(node.left) and _is_raw_len_or_n(node.right):
                findings.append(
                    {
                        "rule_id": "SEM_DIVIDED_BY_N_NOT_SQRT_N",
                        "line": node.lineno,
                        "detail": "Divides std() by len(x) instead of sqrt(len(x)).",
                    }
                )

    for solver_name, lineno in sorted(imported_solvers.items()):
        if solver_name not in called_names:
            findings.append(
                {
                    "rule_id": "UNCALLED_DECLARED_SOLVER",
                    "line": lineno,
                    "detail": f"Imported solver '{solver_name}' is never called in module.",
                }
            )
    return findings


def check_crashed_log_table_gate(
    *,
    exit_code: int,
    logged_losses: Sequence[float | None],
) -> bool:
    """Refuse manuscript/table promotion if training log exited nonzero or logged NaN/Inf/None."""
    if isinstance(exit_code, bool) or int(exit_code) != 0:
        raise ValueError(f"Training log exited nonzero ({exit_code}); refusing table promotion.")
    if not logged_losses:
        raise ValueError("Training log contains zero recorded losses; refusing table promotion.")
    for i, val in enumerate(logged_losses):
        if val is None or isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"Logged loss at index {i} is not finite ({val!r}); refusing table.")
    return True


__all__ = [
    "EXCULPATED_BENIGN",
    "SEAL_DIGEST_CORRUPT",
    "SEAL_OK",
    "SPLIT_BRAIN_CONFLICT",
    "canonical_zip_digest",
    "check_crashed_log_table_gate",
    "compare_zip_archives",
    "scan_qedcheck_seams",
    "seal_manifest",
    "verify_manifest_seal",
]
