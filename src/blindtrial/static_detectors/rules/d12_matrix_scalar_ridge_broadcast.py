"""Static AST detector for scalar broadcast addition onto 2D matrices instead of eps * I."""

from __future__ import annotations

import ast
import re
from typing import Any

DETECTOR_ID = "d12_matrix_scalar_ridge_broadcast"
TITLE = "Scalar Regularization/Jitter Broadcast Across Entire 2D Matrix Instead of Identity Ridge (eps * I)"
FAILURE_CLASS = "identity_violation"

_UNAMBIGUOUS_SCALAR_REG_NAMES = frozenset(
    {
        "eps",
        "epsilon",
        "jitter",
        "reg_eps",
        "diag_eps",
        "min_eig",
        "min_eigenvalue",
        "eig_eps",
        "jitter_eps",
        "ridge_alpha",
    }
)

_SCALAR_REG_NAMES = _UNAMBIGUOUS_SCALAR_REG_NAMES | frozenset(
    {
        "ridge",
        "reg",
        "damp",
        "damping",
        "tikhonov",
        "lam",
        "lmbda",
        "lambda_",
    }
)

_SCALAR_REG_RE = re.compile(
    r"(?:^|_)(?:eps|epsilon|jitter|ridge|damp|damping|tikhonov)(?:_|$)", re.IGNORECASE
)
_UNAMBIGUOUS_SCALAR_REG_RE = re.compile(r"(?:^|_)(?:eps|epsilon|jitter)(?:_|$)", re.IGNORECASE)

_LINALG_2D_SINKS = frozenset(
    {
        "cholesky",
        "cho_factor",
        "inv",
        "pinv",
        "solve",
        "eigh",
        "eigvalsh",
        "slogdet",
        "det",
        "lu_factor",
        "ldl",
        "sqrtm",
    }
)

_ELEMENTWISE_SAFE_CALLS = frozenset(
    {
        "log",
        "log1p",
        "log2",
        "log10",
        "sqrt",
        "rsqrt",
        "reciprocal",
        "softmax",
        "log_softmax",
        "clip",
        "clamp",
        "maximum",
        "minimum",
        "abs",
        "fabs",
        "exp",
        "entropy",
    }
)

_MATRIX_CONSTRUCTORS = frozenset(
    {
        "cov",
        "corrcoef",
        "outer",
        "polar",
        "sqrtm",
        "expm",
        "logm",
        "inv",
        "pinv",
        "cholesky",
    }
)

_EXCLUDED_FUNC_RE = re.compile(
    r"(?:softmax|entropy|kl_|sinkhorn|pagerank|markov|transition|image|pixel|rgb|hist|psnr|ssim|iou|dice|jaccard|cosine|similarity|normalize|prob)",
    re.IGNORECASE,
)

_PSD_CONTEXT_RE = re.compile(
    r"(?:^|_)(?:psd|pd|spd|posdef|cov|covariance|gram|hess|hessian|fisher|ridge|chol|cholesky|prec|precision|corr|kalman|kernel|whiten|tikhonov|nearest_psd|nearest_pd|symmetrize)(?:$|_)",
    re.IGNORECASE,
)

_MATRIX_MAKER_CALLS = frozenset(
    {
        "eye",
        "identity",
        "diag",
        "diagflat",
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "full",
        "full_like",
        "array",
        "asarray",
        "tensor",
        "empty",
        "empty_like",
    }
)


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _is_transpose_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr in ("T", "mT", "H"):
        return True
    if isinstance(node, ast.Call) and _call_name(node) in ("transpose", "swapaxes"):
        return True
    return False


def _is_symmetrization_binop(node: ast.AST) -> bool:
    inner = node
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Mult)):
        if (
            isinstance(node.right, ast.Constant)
            and not isinstance(node.right.value, bool)
            and node.right.value in (2, 2.0, 0.5)
        ):
            inner = node.left
        elif (
            isinstance(node.left, ast.Constant)
            and not isinstance(node.left.value, bool)
            and node.left.value == 0.5
        ):
            inner = node.right
    if isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Add):
        if _is_transpose_expr(inner.left) or _is_transpose_expr(inner.right):
            return True
    return False


def _is_2d_matrix_expr(node: ast.AST, mat_vars: set[str]) -> bool:
    if isinstance(node, ast.Name) and node.id in mat_vars:
        return True
    if _is_symmetrization_binop(node):
        return True
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.MatMult):
            if _is_transpose_expr(node.left) or _is_transpose_expr(node.right):
                return True
            if _is_2d_matrix_expr(node.left, mat_vars) and _is_2d_matrix_expr(node.right, mat_vars):
                return True
            return False
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if _is_2d_matrix_expr(node.left, mat_vars) and _is_2d_matrix_expr(node.right, mat_vars):
                return True
        if isinstance(node.op, (ast.Mult, ast.Div)):
            if _is_2d_matrix_expr(node.left, mat_vars) and isinstance(node.right, ast.Constant):
                return True
            if _is_2d_matrix_expr(node.right, mat_vars) and isinstance(node.left, ast.Constant):
                return True
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Call) and _call_name(node.value) == "polar":
            return True
    if isinstance(node, ast.Call):
        name = _call_name(node)
        if name in _MATRIX_CONSTRUCTORS:
            return True
        if name in ("dot", "matmul") and len(node.args) >= 2:
            if _is_transpose_expr(node.args[0]) or _is_transpose_expr(node.args[1]):
                return True
    return False


def _is_scalar_const(node: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _collect_scalar_and_matrix_vars(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[set[str], set[str]]:
    non_scalar_vars: set[str] = set()
    scalar_reg_vars: set[str] = set()

    def _classify_param(a: ast.arg, default_node: ast.AST | None) -> None:
        ann = ast.unparse(a.annotation) if a.annotation is not None else ""
        if any(tok in ann for tok in ("Array", "ndarray", "Tensor", "Matrix", "Sequence", "List")):
            non_scalar_vars.add(a.arg)
            return
        if a.arg in _SCALAR_REG_NAMES or _SCALAR_REG_RE.search(a.arg):
            has_scalar_default = _is_scalar_const(default_node)
            has_scalar_ann = ann in (
                "float",
                "int",
                "float | None",
                "Optional[float]",
                "int | float",
                "float | int",
            )
            is_unambiguous_name = a.arg in _UNAMBIGUOUS_SCALAR_REG_NAMES or bool(
                _UNAMBIGUOUS_SCALAR_REG_RE.search(a.arg)
            )
            if has_scalar_default or has_scalar_ann or (is_unambiguous_name and ann == ""):
                scalar_reg_vars.add(a.arg)

    args = func.args
    all_args = args.posonlyargs + args.args
    default_offset = len(all_args) - len(args.defaults)
    for i, a in enumerate(all_args):
        d = args.defaults[i - default_offset] if i >= default_offset else None
        _classify_param(a, d)

    for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=False):
        _classify_param(a, d)

    mat_vars: set[str] = set()
    for node in ast.walk(func):
        target_name: str | None = None
        val: ast.AST | None = None
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            target_name, val = node.targets[0].id, node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            target_name, val = node.target.id, node.value
        if target_name is not None and val is not None:
            for sub in ast.walk(val):
                if isinstance(sub, ast.Call) and _call_name(sub) in _MATRIX_MAKER_CALLS:
                    non_scalar_vars.add(target_name)
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult):
                    non_scalar_vars.add(target_name)
            if _is_scalar_const(val):
                if target_name in _SCALAR_REG_NAMES or _SCALAR_REG_RE.search(target_name):
                    scalar_reg_vars.add(target_name)

    for _ in range(4):
        changed = False
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                name = node.targets[0].id
                if name not in mat_vars and _is_2d_matrix_expr(node.value, mat_vars):
                    mat_vars.add(name)
                    changed = True
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.value is not None
            ):
                name = node.target.id
                if name not in mat_vars and _is_2d_matrix_expr(node.value, mat_vars):
                    mat_vars.add(name)
                    changed = True
            elif (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Tuple)
            ):
                if isinstance(node.value, ast.Call) and _call_name(node.value) == "polar":
                    for elt in node.targets[0].elts:
                        if isinstance(elt, ast.Name) and elt.id not in mat_vars:
                            mat_vars.add(elt.id)
                            changed = True
        if not changed:
            break

    scalar_reg_vars -= non_scalar_vars
    scalar_reg_vars -= mat_vars
    return scalar_reg_vars, mat_vars


def _is_scalar_jitter_operand(node: ast.AST, scalar_reg_vars: set[str]) -> bool:
    if isinstance(node, ast.Name) and node.id in scalar_reg_vars:
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, float):
        if 0.0 < node.value <= 1e-2:
            return True
    return False


def _build_parent_map(root: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(root):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    return parents


def _in_safe_elementwise_context(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    cur = node
    for _ in range(4):
        p = parents.get(cur)
        if p is None:
            return False
        if isinstance(p, ast.Call) and _call_name(p) in _ELEMENTWISE_SAFE_CALLS:
            return True
        if isinstance(p, ast.BinOp) and isinstance(p.op, ast.Div) and p.right is cur:
            return True
        if isinstance(p, ast.BinOp) and isinstance(p.op, ast.Pow):
            return True
        cur = p
    return False


def _is_direct_linalg_sink_arg(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> str | None:
    p = parents.get(node)
    if isinstance(p, ast.Call) and p.args and p.args[0] is node:
        cname = _call_name(p)
        if cname in _LINALG_2D_SINKS:
            return cname
    return None


def _analyze_function(
    func: ast.FunctionDef | ast.AsyncFunctionDef, symbol: str, findings: list[dict[str, Any]]
) -> None:
    if _EXCLUDED_FUNC_RE.search(func.name):
        return
    scalar_reg_vars, mat_vars = _collect_scalar_and_matrix_vars(func)
    parents = _build_parent_map(func)
    in_psd_func = bool(_PSD_CONTEXT_RE.search(func.name))
    reported: set[int] = set()

    for node in ast.walk(func):
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
            if node.lineno not in reported and _is_scalar_jitter_operand(
                node.value, scalar_reg_vars
            ):
                if _is_2d_matrix_expr(node.target, mat_vars) and in_psd_func:
                    reported.add(node.lineno)
                    findings.append(
                        {
                            "line": node.lineno,
                            "col": node.col_offset,
                            "symbol": symbol,
                            "confidence": "high",
                            "message": (
                                f"In-place scalar addition `{ast.unparse(node)}` broadcasts rank-1 `eps * 11^T` "
                                f"across all matrix entries instead of diagonal ridge `eps * I`."
                            ),
                        }
                    )
            continue

        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)):
            continue
        if node.lineno in reported or _in_safe_elementwise_context(node, parents):
            continue

        left, right = node.left, node.right
        mat_side: ast.AST | None = None
        eps_side: ast.AST | None = None
        sink_name = _is_direct_linalg_sink_arg(node, parents)

        if _is_scalar_jitter_operand(right, scalar_reg_vars):
            if _is_2d_matrix_expr(left, mat_vars) or sink_name is not None:
                mat_side, eps_side = left, right
        elif _is_scalar_jitter_operand(left, scalar_reg_vars):
            if _is_2d_matrix_expr(right, mat_vars) or sink_name is not None:
                mat_side, eps_side = right, left

        if mat_side is None or eps_side is None:
            continue

        strong_matrix = (
            sink_name is not None
            or _is_symmetrization_binop(mat_side)
            or (
                isinstance(mat_side, ast.BinOp)
                and isinstance(mat_side.op, (ast.Add, ast.Div, ast.Mult))
                and _is_2d_matrix_expr(mat_side, mat_vars)
            )
            or in_psd_func
        )
        if not strong_matrix:
            continue

        if isinstance(mat_side, ast.Call) and _call_name(mat_side) in (
            "diag",
            "diagonal",
            "eigvalsh",
            "svdvals",
        ):
            continue

        reported.add(node.lineno)
        reason = f"inside `{sink_name}()`" if sink_name else "on a 2D matrix"
        findings.append(
            {
                "line": node.lineno,
                "col": node.col_offset,
                "symbol": symbol,
                "confidence": "high",
                "message": (
                    f"Adding scalar `{ast.unparse(eps_side)}` directly {reason} (`{ast.unparse(node)}`) "
                    f"broadcasts as rank-1 `eps * 11^T` across all entries instead of diagonal ridge `eps * I`, "
                    f"corrupting off-diagonals and failing to lift zero eigenvalues orthogonal to 1."
                ),
            }
        )


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    findings: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _analyze_function(item, f"{node.name}.{item.name}", findings)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _analyze_function(node, node.name, findings)
    return findings


SELF_TEST_POSITIVES = [
    """
import scipy.linalg as sl

def nearest_psd(A, eps=0):
    B = (A + A.T) / 2
    H = sl.polar(B)[1]
    return (B + H) / 2 + eps
""",
    """
import numpy as np

def ridge_inverse(X, ridge=1e-4):
    gram = X.T @ X
    return np.linalg.inv(gram + ridge)
""",
    """
import numpy as np

def safe_cholesky(K):
    return np.linalg.cholesky(K + 1e-6)
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np
import scipy.linalg as sl

def nearest_psd(A, eps=0):
    B = (A + A.T) / 2
    H = sl.polar(B)[1]
    return (B + H) / 2 + eps * np.eye(A.shape[0])
""",
    """
import numpy as np

def log_bilinear(A, B, eps=1e-8):
    return np.log(A @ B + eps)
""",
    """
import numpy as np

def clip_eigenvalues(A, eps=1e-6):
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, 0.0) + eps
    return vecs @ np.diag(vals) @ vecs.T
""",
    """
import numpy as np

def ridge_solve(X, y, lam=1e-3):
    reg = lam * np.eye(X.shape[1])
    return np.linalg.solve(X.T @ X + reg, X.T @ y)
""",
    """
import numpy as np

def solve_with_matrix_reg(A, reg, b):
    return np.linalg.solve(A + reg, b)
""",
    """
import numpy as np

def update_dot_score(a, b, eps=1e-8):
    s = a @ b
    return s + eps
""",
]
