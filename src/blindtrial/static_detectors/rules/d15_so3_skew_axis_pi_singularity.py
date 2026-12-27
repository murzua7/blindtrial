"""Zero-token static detector for SO(3) axis-angle pi-singularity bugs."""

import ast
from typing import Any

DETECTOR_ID = "d15_so3_skew_axis_pi_singularity"
TITLE = "SO(3) matrix-to-axis-angle extraction normalizes skew-symmetric part without handling 180-degree (pi) singularity"
FAILURE_CLASS = "identity_violation"

_SKEW_PAIRS = frozenset({frozenset({1, 2}), frozenset({0, 2}), frozenset({0, 1})})
_NORM_FUNCS = frozenset({"normalize", "l2_normalize"})
_SCALE_DENOM_FUNCS = frozenset({"norm", "sqrt", "sin", "linalg_norm"})
_FALLBACK_CALLS = frozenset(
    {"where", "select", "cond", "masked_fill", "masked_scatter", "index_put"}
)
_EIGEN_OR_QUAT_CALLS = frozenset(
    {"eigh", "eig", "svd", "qr", "symeig", "argmax", "diag", "diagonal"}
)
_PI_GUARD_TOKENS = (
    "pi",
    "angle",
    "theta",
    "tr",
    "trace",
    "sin",
    "norm",
    "denom",
    "eps",
    "tol",
    "small",
    "singular",
    "isclose",
    "allclose",
    "degenerate",
)


def _const_int(node: ast.AST) -> int | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return node.value
    return None


def _base_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        b = _base_key(node.value)
        return f"{b}.{node.attr}" if b else None
    return None


def _extract_mat_entry(node: ast.AST) -> tuple[str, int, int] | None:
    if not isinstance(node, ast.Subscript):
        return None
    sl = node.slice
    if isinstance(sl, ast.Tuple) and len(sl.elts) >= 2:
        i_val = _const_int(sl.elts[-2])
        j_val = _const_int(sl.elts[-1])
        if i_val in (0, 1, 2) and j_val in (0, 1, 2):
            base = _base_key(node.value)
            if base is not None:
                return base, i_val, j_val
    if isinstance(node.value, ast.Subscript):
        j_val = _const_int(sl)
        i_val = _const_int(node.value.slice)
        if i_val in (0, 1, 2) and j_val in (0, 1, 2):
            base = _base_key(node.value.value)
            if base is not None:
                return base, i_val, j_val
    return None


def _call_leaf(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _expr_has_pi_guard_signal(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            low = sub.id.lower()
            if any(tok in low for tok in _PI_GUARD_TOKENS):
                return True
        elif isinstance(sub, ast.Attribute):
            low = sub.attr.lower()
            if any(tok in low for tok in _PI_GUARD_TOKENS):
                return True
        elif (
            isinstance(sub, ast.Constant)
            and isinstance(sub.value, (int, float))
            and not isinstance(sub.value, bool)
        ):
            val = float(sub.value)
            if abs(val + 1.0) < 0.05 or abs(val - 3.14159265) < 0.1 or (0.0 < abs(val) < 1e-2):
                return True
        elif isinstance(sub, ast.Compare) and len(sub.comparators) >= 1:
            lhs = _extract_mat_entry(sub.left)
            rhs = _extract_mat_entry(sub.comparators[0])
            if (
                lhs
                and rhs
                and lhs[0] == rhs[0]
                and lhs[1] == lhs[2]
                and rhs[1] == rhs[2]
                and lhs[1] != rhs[1]
            ):
                return True
    return False


def _iter_scope_nodes(fn: ast.AST) -> Any:
    stack: list[ast.AST] = list(getattr(fn, "body", []))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assert)):
            continue
        yield cur
        for child in ast.iter_child_nodes(cur):
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assert)
            ):
                stack.append(child)


def _has_symmetric_plus_identity(fn: ast.AST, mat_base: str) -> bool:
    for node in _iter_scope_nodes(fn):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            for side, other in ((node.left, node.right), (node.right, node.left)):
                entry = _extract_mat_entry(side)
                if entry and entry[0] == mat_base and entry[1] == entry[2]:
                    if (
                        isinstance(other, ast.Constant)
                        and isinstance(other.value, (int, float))
                        and not isinstance(other.value, bool)
                        and other.value == 1
                    ):
                        return True
                if _base_key(side) == mat_base and isinstance(other, ast.Call):
                    if _call_leaf(other) in ("eye", "identity"):
                        return True
    return False


def _is_transpose_diff(node: ast.BinOp) -> str | None:
    if not isinstance(node.op, ast.Sub):
        return None
    left_base = _base_key(node.left)
    if left_base is None:
        return None
    right = node.right
    if isinstance(right, ast.Attribute) and right.attr in ("T", "mT"):
        if _base_key(right.value) == left_base:
            return left_base
    if isinstance(right, ast.Call):
        leaf = _call_leaf(right)
        if leaf in ("transpose", "swapaxes", "moveaxis"):
            if isinstance(right.func, ast.Attribute) and _base_key(right.func.value) == left_base:
                return left_base
            if right.args and _base_key(right.args[0]) == left_base:
                return left_base
    return None


def _analyze_function(fn: ast.AST) -> list[dict[str, Any]]:
    assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
    nodes = list(_iter_scope_nodes(fn))
    skew_by_base: dict[str, set[frozenset[Any]]] = {}
    transpose_diff_bases: dict[str, int] = {}
    scale_denom_vars: set[str] = set()

    has_acos = False
    norm_lines: list[tuple[int, int]] = []
    has_pi_fallback = False

    for node in nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            has_scale_call = any(
                isinstance(sub, ast.Call) and _call_leaf(sub) in _SCALE_DENOM_FUNCS
                for sub in ast.walk(node.value)
            )
            if has_scale_call:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        scale_denom_vars.add(t.id)

    for node in nodes:
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Sub):
                lhs = _extract_mat_entry(node.left)
                rhs = _extract_mat_entry(node.right)
                if (
                    lhs
                    and rhs
                    and lhs[0] == rhs[0]
                    and lhs[1] == rhs[2]
                    and lhs[2] == rhs[1]
                    and lhs[1] != lhs[2]
                ):
                    base = lhs[0]
                    pair = frozenset({lhs[1], lhs[2]})
                    skew_by_base.setdefault(base, set()).add(pair)
                t_base = _is_transpose_diff(node)
                if t_base is not None:
                    transpose_diff_bases.setdefault(t_base, node.lineno)
            elif isinstance(node.op, ast.Div):
                for sub in ast.walk(node.right):
                    if isinstance(sub, ast.Call) and _call_leaf(sub) in _SCALE_DENOM_FUNCS:
                        norm_lines.append((node.lineno, node.col_offset))
                        break
                    if isinstance(sub, ast.Name) and (
                        sub.id in scale_denom_vars
                        or any(k in sub.id.lower() for k in ("norm", "sin", "denom"))
                    ):
                        norm_lines.append((node.lineno, node.col_offset))
                        break
        elif isinstance(node, ast.Call):
            leaf = _call_leaf(node)
            if leaf in ("acos", "arccos"):
                has_acos = True
            if leaf in _NORM_FUNCS:
                norm_lines.append((node.lineno, node.col_offset))
            if leaf in _EIGEN_OR_QUAT_CALLS:
                has_pi_fallback = True
            if leaf in _FALLBACK_CALLS:
                if node.args and _expr_has_pi_guard_signal(node.args[0]):
                    has_pi_fallback = True
        elif isinstance(node, (ast.If, ast.IfExp)):
            if _expr_has_pi_guard_signal(node.test):
                has_pi_fallback = True

    if has_pi_fallback or not norm_lines:
        return []

    findings: list[dict[str, Any]] = []
    matched_base: str | None = None
    report_line: int | None = None
    report_col = 0

    for base, pairs in skew_by_base.items():
        if pairs == _SKEW_PAIRS and not _has_symmetric_plus_identity(fn, base):
            matched_base = base
            report_line, report_col = min(norm_lines)
            break

    if matched_base is None and has_acos:
        for base in transpose_diff_bases:
            if not _has_symmetric_plus_identity(fn, base):
                matched_base = base
                report_line, report_col = min(norm_lines)
                break

    if matched_base is not None and report_line is not None:
        findings.append(
            {
                "line": report_line,
                "col": report_col,
                "symbol": fn.name,
                "confidence": "high",
                "message": (
                    f"SO(3) axis extraction from skew-symmetric part of '{matched_base}' normalizes "
                    f"the vee vector without a theta=pi (180-degree) fallback branch; for symmetric "
                    f"involutions R = R^T, R - R^T == 0 and normalization silently returns the zero vector."
                ),
            }
        )
    return findings


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []
    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            findings.extend(_analyze_function(node))
    findings.sort(key=lambda d: (int(d["line"]), int(d["col"])))
    return findings


SELF_TEST_POSITIVES = [
    """
import torch

def rotmat_to_axis_angle(R):
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    angle = torch.acos(((tr - 1.0) / 2.0).clamp(-1.0, 1.0))
    axis = torch.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1],
    ], dim=-1)
    axis = torch.nn.functional.normalize(axis, dim=-1)
    return axis, angle
""",
    """
import numpy as np

def so3_axis_angle(M):
    angle = np.arccos(np.clip((M[0, 0] + M[1, 1] + M[2, 2] - 1.0) / 2.0, -1.0, 1.0))
    vec = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    axis = vec / (2.0 * np.sin(angle))
    return axis, angle
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch

def rotmat_to_axis_angle_safe(R):
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    angle = torch.acos(((tr - 1.0) / 2.0).clamp(-1.0, 1.0))
    axis_skew = torch.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1],
    ], dim=-1)
    axis_skew = torch.nn.functional.normalize(axis_skew, dim=-1)
    sym = R + torch.eye(3, device=R.device)
    axis_pi = torch.nn.functional.normalize(sym[..., :, 0], dim=-1)
    axis = torch.where((tr < -0.999)[..., None], axis_pi, axis_skew)
    return axis, angle
""",
    """
import numpy as np

def skew_vee(S):
    return 0.5 * np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]])
""",
    """
import numpy as np

def rotmat_to_axis_angle_branch(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    angle = np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))
    if np.isclose(angle, np.pi):
        vals, vecs = np.linalg.eigh(R)
        return vecs[:, np.argmax(vals)], angle
    vec = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return vec / np.linalg.norm(vec), angle
""",
    """
import numpy as np

def skew_norm_diagnostic(R):
    skew = R - R.T
    angle = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    return np.linalg.norm(skew), angle
""",
]
