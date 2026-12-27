"""Static detector for unguarded inverse-distance norm weights flowing into self-normalization."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from typing import Any

DETECTOR_ID: str = "d16_unguarded_inverse_norm_weights"
TITLE: str = "Unguarded Inverse-Distance Norm Weights Producing 0/0 NaN Under Self-Normalization"
FAILURE_CLASS: str = "zero_distance_singularity_nan"

_NORM_FUNCS: frozenset[str] = frozenset({"norm", "vector_norm", "cdist", "pdist"})
_GUARD_FUNCS: frozenset[str] = frozenset(
    {
        "clamp",
        "clamp_",
        "clamp_min",
        "clamp_min_",
        "clip",
        "clip_",
        "maximum",
        "fmax",
        "where",
        "nan_to_num",
        "masked_fill",
        "masked_fill_",
        "fill_diagonal",
        "fill_diagonal_",
        "isinf",
        "isfinite",
        "isnan",
        "isclose",
    }
)
_EPS_TOKENS: tuple[str, ...] = ("eps", "tol", "tiny", "zero", "min", "floor", "delta")


def _iter_fn_nodes(func: ast.AST) -> Iterator[ast.AST]:
    stack: list[ast.AST] = list(ast.iter_child_nodes(func))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _is_positive_const(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value > 0
    )


def _is_negative_const(node: ast.expr) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _is_positive_const(node.operand)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value < 0
    return False


def _is_eps_or_pos_const(node: ast.expr) -> bool:
    if _is_positive_const(node):
        return True
    if isinstance(node, ast.Name):
        lo = node.id.lower()
        return any(tok in lo for tok in _EPS_TOKENS)
    if isinstance(node, ast.Attribute):
        lo = node.attr.lower()
        return any(tok in lo for tok in _EPS_TOKENS)
    return False


def _is_sub_expr(node: ast.expr) -> bool:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        return True
    if isinstance(node, ast.Call) and _call_name(node) in ("sub", "subtract"):
        return True
    return False


def _is_sq_diff_expr(node: ast.expr | None) -> bool:
    return (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Pow)
        and _is_sub_expr(node.left)
        and isinstance(node.right, ast.Constant)
        and not isinstance(node.right.value, bool)
        and node.right.value == 2
    )


def _is_unguarded_norm_diff(expr: ast.expr) -> bool:
    """Match norm(a - b, ...) or sqrt(sum((a - b) ** 2, ...)) with no + eps or clamp."""
    if not isinstance(expr, ast.Call):
        return False
    fname = _call_name(expr)
    if fname in _NORM_FUNCS:
        if expr.args and _is_sub_expr(expr.args[0]):
            return True
        if fname in ("cdist", "pdist") and len(expr.args) >= 2:
            return True
        return False
    if fname == "sqrt" and len(expr.args) == 1:
        inner = expr.args[0]
        if isinstance(inner, ast.Call) and _call_name(inner) == "sum":
            candidates: list[ast.expr] = []
            if isinstance(inner.func, ast.Attribute):
                candidates.append(inner.func.value)
            if inner.args:
                candidates.append(inner.args[0])
            if any(_is_sq_diff_expr(c) for c in candidates):
                return True
    return False


def _collect_guarded_vars(func: ast.AST) -> set[str]:
    guarded: set[str] = set()
    for node in _iter_fn_nodes(func):
        if isinstance(node, ast.Call) and _call_name(node) in _GUARD_FUNCS:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    guarded.add(sub.id)
        elif isinstance(node, ast.Compare):
            has_small_bound = False
            for comp in [node.left, *node.comparators]:
                if (
                    isinstance(comp, ast.Constant)
                    and isinstance(comp.value, (int, float))
                    and not isinstance(comp.value, bool)
                    and abs(comp.value) <= 1e-2
                ):
                    has_small_bound = True
                elif isinstance(comp, ast.Name) and any(
                    tok in comp.id.lower() for tok in ("eps", "tol", "zero", "min")
                ):
                    has_small_bound = True
            if has_small_bound:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name):
                        guarded.add(sub.id)
        elif isinstance(node, ast.Assign):
            if (
                isinstance(node.value, ast.BinOp)
                and isinstance(node.value.op, ast.Add)
                and (
                    _is_eps_or_pos_const(node.value.left) or _is_eps_or_pos_const(node.value.right)
                )
            ):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        guarded.add(t.id)
            for t in node.targets:
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                    for sub in ast.walk(t.slice):
                        if isinstance(sub, ast.Compare):
                            guarded.add(t.value.id)
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, ast.Add)
            and isinstance(node.target, ast.Name)
            and _is_eps_or_pos_const(node.value)
        ):
            guarded.add(node.target.id)
    return guarded


def _extract_unguarded_reciprocal(
    rhs: ast.expr, norm_vars: set[str], guarded_vars: set[str]
) -> bool:
    if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Div):
        if _is_positive_const(rhs.left):
            if _is_unguarded_norm_diff(rhs.right):
                return True
            if (
                isinstance(rhs.right, ast.Name)
                and rhs.right.id in norm_vars
                and rhs.right.id not in guarded_vars
            ):
                return True
    elif isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Pow):
        if _is_negative_const(rhs.right):
            if _is_unguarded_norm_diff(rhs.left):
                return True
            if (
                isinstance(rhs.left, ast.Name)
                and rhs.left.id in norm_vars
                and rhs.left.id not in guarded_vars
            ):
                return True
    elif isinstance(rhs, ast.Call):
        fname = _call_name(rhs)
        if fname == "reciprocal" and len(rhs.args) == 1:
            a0 = rhs.args[0]
            if _is_unguarded_norm_diff(a0):
                return True
            if isinstance(a0, ast.Name) and a0.id in norm_vars and a0.id not in guarded_vars:
                return True
        elif fname in ("div", "divide", "true_divide") and len(rhs.args) >= 2:
            if _is_positive_const(rhs.args[0]):
                a1 = rhs.args[1]
                if _is_unguarded_norm_diff(a1):
                    return True
                if isinstance(a1, ast.Name) and a1.id in norm_vars and a1.id not in guarded_vars:
                    return True
    return False


def _is_sum_of(node: ast.expr, var: str) -> bool:
    if not isinstance(node, ast.Call) or _call_name(node) != "sum":
        return False
    if (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == var
    ):
        return True
    if node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == var:
        return True
    return False


def _analyze_function(func: ast.FunctionDef | ast.AsyncFunctionDef, scope: str) -> list[dict[str, Any]]:
    guarded_vars = _collect_guarded_vars(func)
    norm_vars: set[str] = set()
    inv_weight_vars: dict[str, tuple[int, int]] = {}

    for node in _iter_fn_nodes(func):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            lhs = node.targets[0].id
            if _is_unguarded_norm_diff(node.value) and lhs not in guarded_vars:
                norm_vars.add(lhs)

    for node in _iter_fn_nodes(func):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            lhs = node.targets[0].id
            if lhs not in guarded_vars and _extract_unguarded_reciprocal(
                node.value, norm_vars, guarded_vars
            ):
                inv_weight_vars[lhs] = (node.lineno, node.col_offset)

    if not inv_weight_vars:
        return []

    findings: list[dict[str, Any]] = []
    reported: set[str] = set()

    for node in _iter_fn_nodes(func):
        if (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, ast.Div)
            and isinstance(node.target, ast.Name)
        ):
            w = node.target.id
            if w in inv_weight_vars and w not in reported and _is_sum_of(node.value, w):
                reported.add(w)
                line, col = inv_weight_vars[w]
                findings.append(
                    {
                        "line": line,
                        "col": col,
                        "symbol": scope,
                        "confidence": "high",
                        "message": (
                            f"Unguarded inverse-distance weight `{w}` (line {line}) is "
                            f"self-normalized by its sum at line {node.lineno}; any "
                            "coincident point yields 1/0 = inf and inf/inf = NaN."
                        ),
                    }
                )
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            for w in list(inv_weight_vars.keys()):
                if w in reported:
                    continue
                if _is_sum_of(node.right, w):
                    left_names = {n.id for n in ast.walk(node.left) if isinstance(n, ast.Name)}
                    if w in left_names:
                        reported.add(w)
                        line, col = inv_weight_vars[w]
                        findings.append(
                            {
                                "line": line,
                                "col": col,
                                "symbol": scope,
                                "confidence": "high",
                                "message": (
                                    f"Unguarded inverse-distance weight `{w}` (line {line}) "
                                    f"is normalized by its sum at line {node.lineno}; any "
                                    "coincident point yields 1/0 = inf and inf/inf = NaN."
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

    def _walk(node: ast.AST, scope: str) -> None:
        if isinstance(node, ast.ClassDef):
            next_scope = f"{scope}.{node.name}" if scope != "<module>" else node.name
            for child in node.body:
                _walk(child, next_scope)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            next_scope = f"{scope}.{node.name}" if scope != "<module>" else node.name
            findings.extend(_analyze_function(node, next_scope))
            for child in node.body:
                _walk(child, next_scope)
            return
        for ch_node in ast.iter_child_nodes(node):
            _walk(ch_node, scope)

    _walk(tree, "<module>")
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def geometric_median(points, max_iter=100, tol=1e-5):
    guess = points.mean(dim=0)
    for _ in range(max_iter):
        prev = guess
        weights = 1 / torch.norm(points - guess, dim=1)
        weights /= weights.sum()
        guess = (weights.unsqueeze(1) * points).sum(dim=0)
        if torch.norm(guess - prev) < tol:
            break
    return guess
""",
    """
def idw_interpolate(coords, values, query):
    dists = np.linalg.norm(coords - query, axis=1)
    w = 1.0 / dists
    return np.sum(w * values) / np.sum(w)
""",
    """
def weiszfeld_step(pts, mu):
    d = np.sqrt(np.sum((pts - mu) ** 2, axis=1))
    w = d ** -1
    w = w / w.sum()
    return (w[:, None] * pts).sum(axis=0)
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def geometric_median_eps(points, eps=1e-8):
    guess = points.mean(dim=0)
    weights = 1 / (torch.norm(points - guess, dim=1) + eps)
    weights /= weights.sum()
    return (weights.unsqueeze(1) * points).sum(dim=0)
""",
    """
def geometric_median_clamped(points, eps=1e-8):
    guess = points.mean(dim=0)
    dists = torch.norm(points - guess, dim=1).clamp(min=eps)
    weights = 1.0 / dists
    weights = weights / weights.sum()
    return (weights.unsqueeze(1) * points).sum(dim=0)
""",
    """
def idw_with_zero_guard(coords, values, query):
    dists = np.linalg.norm(coords - query, axis=1)
    if np.any(dists == 0):
        return values[dists == 0][0]
    w = 1.0 / dists
    return np.sum(w * values) / np.sum(w)
""",
    """
def vardi_zhang_step(points, guess, eps=1e-12):
    dists = np.linalg.norm(points - guess, axis=1)
    w = np.where(dists > eps, 1.0 / np.maximum(dists, eps), 0.0)
    w = w / w.sum()
    return (w[:, None] * points).sum(axis=0)
""",
    """
def idw_with_inplace_eps(coords, values, query, eps=1e-8):
    dists = np.linalg.norm(coords - query, axis=1)
    dists += eps
    w = 1.0 / dists
    return np.sum(w * values) / np.sum(w)
""",
    """
def pairwise_fill_diag(X, values):
    d = cdist(X, X)
    np.fill_diagonal(d, np.inf)
    w = 1.0 / d
    return (w @ values) / w.sum()
""",
]
