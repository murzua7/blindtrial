"""Detector: Signed max() > tiny_eps numerical guard omitting abs()."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from typing import Any

DETECTOR_ID: str = "d19_signed_max_epsilon_guard"
TITLE: str = "Signed max() compared against tiny positive noise floor without abs()"
FAILURE_CLASS: str = "symmetry_violation"

_ARRAY_LIBS = frozenset({"np", "numpy", "jnp", "jax", "torch", "tf", "cp", "mx"})
_NONNEG_FUNCS = frozenset(
    {
        "abs",
        "absolute",
        "fabs",
        "norm",
        "square",
        "sqrt",
        "exp",
        "exp2",
        "expm1",
        "cosh",
        "sigmoid",
        "softmax",
        "relu",
        "softplus",
        "var",
        "std",
        "count_nonzero",
        "bincount",
        "cdist",
        "pdist",
        "hypot",
        "distance",
        "euclidean",
        "manhattan",
        "maximum",
        "clip",
        "clamp",
        "rand",
        "random",
        "random_sample",
        "chisquare",
        "exponential",
        "gamma",
        "beta",
        "poisson",
        "binomial",
        "pow",
        "sum_squares",
        "l1_norm",
        "l2_norm",
    }
)
_SIGNED_FUNCS = frozenset(
    {
        "dot",
        "matmul",
        "vdot",
        "inner",
        "tensordot",
        "einsum",
        "solve",
        "lstsq",
        "grad",
        "jacobian",
        "randn",
        "normal",
        "standard_normal",
        "diff",
    }
)
_NONNEG_NAME_RE = re.compile(
    r"(^|_)(abs|norm|dist|distance|err|error|loss|prob|probs|weight|weights|mass|area|"
    r"vol|volume|len|length|size|count|counts|density|energy|var|variance|std|mag|"
    r"magnitude|radius|scale|sigma|rate|freq|score|cost|sq|squared|pow2|mse|mae|rmse|"
    r"l1|l2|linf|tol|eps|gap|eig|sval|alpha|beta|gamma|lambda|lr|dt|dx|dy|dz|"
    r"bound|bounds|ub|lb|upper|lower|limit|slack|viol|violation|violations|feas|"
    r"margin|excess|deficit|cdf|pdf|pmf)(_|$)",
    re.IGNORECASE,
)
_BOUND_NAME_RE = re.compile(
    r"(^|_)(ub|lb|upper|lower|bound|bounds|limit|cap|min_val|max_val|vmin|vmax|lo|hi)(_|$)",
    re.IGNORECASE,
)


def _walk_without_nested_defs(root: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return out


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _extract_tiny_eps(node: ast.AST) -> str | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        try:
            v = float(node.value)
        except OverflowError:
            return None
        if 0.0 < v <= 1e-6:
            return f"{v:g}"
    if isinstance(node, ast.Attribute) and node.attr == "eps":
        if isinstance(node.value, ast.Call) and _call_name(node.value) == "finfo":
            return ast.unparse(node)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for side, other in ((node.left, node.right), (node.right, node.left)):
            if (
                isinstance(other, ast.Constant)
                and isinstance(other.value, (int, float))
                and not isinstance(other.value, bool)
            ):
                try:
                    mult_v = float(other.value)
                except OverflowError:
                    continue
                if 0.0 < mult_v <= 1e3 and _extract_tiny_eps(side) is not None:
                    return ast.unparse(node)
    return None


def _is_numeric_const(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_numeric_const(node.operand)
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _is_bound_name(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return bool(_BOUND_NAME_RE.search(node.id))
    if isinstance(node, ast.Attribute):
        return bool(_BOUND_NAME_RE.search(node.attr))
    return False


def _is_nonneg_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Call) and _call_name(node).lower() in _NONNEG_FUNCS:
        return True
    if isinstance(node, ast.BinOp):
        if (
            isinstance(node.op, ast.Pow)
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, (int, float))
            and not isinstance(node.right.value, bool)
            and node.right.value > 0
            and node.right.value % 2 == 0
        ):
            return True
        if isinstance(node.op, ast.Mult) and ast.unparse(node.left) == ast.unparse(node.right):
            return True
        if isinstance(node.op, ast.Sub):
            # Range expressions like x - x.min() or x.max() - x are inherently non-negative.
            if isinstance(node.right, ast.Call) and _call_name(node.right) in ("min", "amin"):
                return True
            if isinstance(node.left, ast.Call) and _call_name(node.left) in ("max", "amax"):
                return True
    return False


def _is_one_sided_bound_expr(node: ast.AST) -> bool:
    # (-x).max() <= eps checks x >= -eps (intentional one-sided lower bound).
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        if _is_numeric_const(node.left) or _is_numeric_const(node.right):
            return True
        if _is_bound_name(node.left) or _is_bound_name(node.right):
            return True
    return False


def _is_signed_expr(node: ast.AST) -> bool:
    if _is_one_sided_bound_expr(node):
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Sub, ast.MatMult)):
        return True
    if isinstance(node, ast.Call) and _call_name(node).lower() in _SIGNED_FUNCS:
        return True
    return False


def _extract_extremum_target(node: ast.AST, methods: set[str], bare: str) -> ast.AST | None:
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Attribute) and node.func.attr in methods:
        if not node.args and node.func.attr == bare[1:]:
            return node.func.value
        if (
            node.args
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in _ARRAY_LIBS
        ):
            return node.args[0]
    if isinstance(node.func, ast.Name) and node.func.id == bare and node.args:
        return node.args[0]
    return None


def _extract_max_target(node: ast.AST) -> ast.AST | None:
    return _extract_extremum_target(node, {"max", "amax", "reduce_max"}, "amax")


def _extract_min_target(node: ast.AST) -> ast.AST | None:
    return _extract_extremum_target(node, {"min", "amin", "reduce_min"}, "amin")


def _used_symmetrically_in_if(var_name: str, if_node: ast.If) -> bool:
    for node in ast.walk(if_node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if (
                isinstance(node.left, ast.Name)
                and node.left.id == var_name
                and isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, (int, float))
                and not isinstance(node.right.value, bool)
                and node.right.value % 2 == 0
            ):
                return True
        if isinstance(node, ast.Call):
            fn = _call_name(node).lower()
            if fn in {"square", "norm", "outer"} and any(
                isinstance(a, ast.Name) and a.id == var_name for a in node.args
            ):
                return True
            if fn in {"dot", "inner", "vdot"} and len(node.args) == 2:
                if all(isinstance(a, ast.Name) and a.id == var_name for a in node.args):
                    return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect signed max(x) > tiny_eps guards that silently fail on negative-orthant inputs."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def scan_fn(fn: ast.AST, sym_name: str) -> None:
        nodes = _walk_without_nested_defs(fn)
        defs: dict[str, list[ast.AST]] = defaultdict(list)
        if_by_cmp: dict[ast.AST, ast.If] = {}
        min_targets: set[str] = set()

        for n in nodes:
            if isinstance(n, ast.Assign):
                for tgt in n.targets:
                    if isinstance(tgt, ast.Name):
                        defs[tgt.id].append(n.value)
            elif isinstance(n, ast.AnnAssign) and n.value is not None:
                if isinstance(n.target, ast.Name):
                    defs[n.target.id].append(n.value)
            elif isinstance(n, ast.If):
                for ch in ast.walk(n.test):
                    if isinstance(ch, ast.Compare):
                        if_by_cmp[ch] = n
            elif isinstance(n, ast.Compare):
                for part in [n.left] + list(n.comparators):
                    mt = _extract_min_target(part)
                    if mt is not None:
                        min_targets.add(ast.unparse(mt))

        for n in nodes:
            if not isinstance(n, ast.Compare) or len(n.ops) != 1 or len(n.comparators) != 1:
                continue
            if not isinstance(n.ops[0], (ast.Gt, ast.GtE, ast.Lt, ast.LtE)):
                continue
            lhs, rhs = n.left, n.comparators[0]
            target, eps_str = _extract_max_target(lhs), _extract_tiny_eps(rhs)
            if target is None or eps_str is None:
                target, eps_str = _extract_max_target(rhs), _extract_tiny_eps(lhs)
            if target is None or eps_str is None:
                continue
            if _is_nonneg_expr(target) or _is_one_sided_bound_expr(target):
                continue

            t_str = ast.unparse(target)
            if t_str in min_targets:
                continue

            is_signed = _is_signed_expr(target)
            if isinstance(target, ast.Name):
                vname = target.id
                if _NONNEG_NAME_RE.search(vname):
                    continue
                vdefs = defs.get(vname, [])
                if any(_is_nonneg_expr(d) or _is_one_sided_bound_expr(d) for d in vdefs):
                    continue
                if any(_is_signed_expr(d) for d in vdefs):
                    is_signed = True
                elif n in if_by_cmp and _used_symmetrically_in_if(vname, if_by_cmp[n]):
                    is_signed = True

            if not is_signed:
                continue

            key = (n.lineno, n.col_offset)
            if key not in seen:
                seen.add(key)
                findings.append(
                    {
                        "line": n.lineno,
                        "col": n.col_offset,
                        "symbol": sym_name,
                        "confidence": "high",
                        "message": (
                            f"Signed max guard on '{t_str}' against tiny threshold {eps_str} "
                            "omits abs(); vectors in the negative orthant silently fail the "
                            "guard and violate sign symmetry."
                        ),
                    }
                )

    def walk_tree(scope: ast.AST, prefix: list[str]) -> None:
        for child in ast.iter_child_nodes(scope):
            if isinstance(child, ast.ClassDef):
                walk_tree(child, prefix + [child.name])
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scan_fn(child, ".".join(prefix + [child.name]))
                walk_tree(child, prefix + [child.name])

    walk_tree(tree, [])
    findings.sort(key=lambda d: (d["line"], d["col"]))
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
import numpy as np

def rank_one_update(inv_chol, A, alpha, beta, v):
    w = np.dot(inv_chol, v)
    if w.max() > 1e-20:
        norm_w2 = np.sum(w ** 2)
        return A + (beta / norm_w2) * np.outer(v, w)
    return A
""",
    """
import numpy as np

def converged(x_new, x_old):
    return np.max(x_new - x_old) <= 1e-8
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
import numpy as np

def rank_one_update_fixed(inv_chol, A, alpha, beta, v):
    w = np.dot(inv_chol, v)
    if np.abs(w).max() > 1e-20:
        norm_w2 = np.sum(w ** 2)
        return A + (beta / norm_w2) * np.outer(v, w)
    return A
""",
    """
import numpy as np

def converged_fixed(x_new, x_old):
    diff = np.abs(x_new - x_old)
    return diff.max() <= 1e-8
""",
    """
import numpy as np

def has_positive_residual(a, b):
    # Comparing against 0.0 is an intentional sign check, not a noise-floor magnitude guard
    return (a - b).max() > 0.0
""",
    """
import numpy as np

def check_squared_error(a, b):
    sq_err = (a - b) ** 2
    return sq_err.max() > 1e-12
""",
    """
import numpy as np

def symmetric_min_max_guard(x_new, x_old):
    diff = x_new - x_old
    return diff.max() <= 1e-8 and diff.min() >= -1e-8
""",
    """
import numpy as np

def check_box_feasibility(x, upper_bound):
    return (x - upper_bound).max() <= 1e-8 and (-x).max() <= 1e-8
""",
]
