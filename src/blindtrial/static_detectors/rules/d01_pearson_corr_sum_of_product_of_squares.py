"""Detect Pearson correlation denominators summing product of squares instead of product of sums."""

import ast
import re
from typing import Any, TypeGuard, cast

DETECTOR_ID = "d01_pearson_corr_sum_of_product_of_squares"
TITLE = "Pearson Correlation Denominator Sums Product of Squares Instead of Product of Sums"
FAILURE_CLASS = "formula_or_lag"

_MEAN_FUNCS = frozenset({"mean", "nanmean", "reduce_mean"})
_SUM_FUNCS = frozenset({"sum", "nansum", "reduce_sum"})
_SQRT_FUNCS = frozenset({"sqrt"})
_ARRAY_MODS = frozenset({"np", "numpy", "torch", "t", "jnp", "jax", "tf", "statistics", "stats"})
_EPS_NAMES = frozenset({"eps", "epsilon", "tiny", "small", "delta"})


def _unparse(node: ast.AST) -> str:
    return re.sub(r"\s+", "", ast.unparse(node))


def _is_num_const(node: ast.AST) -> TypeGuard[ast.Constant]:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _is_eps(node: ast.AST) -> bool:
    if _is_num_const(node):
        val = float(cast(int | float, node.value))
        return 0.0 < val < 1e-2
    if isinstance(node, ast.Name) and node.id.lower() in _EPS_NAMES:
        return True
    return False


def _mean_base(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _MEAN_FUNCS:
            if (
                len(node.args) >= 1
                and isinstance(func.value, ast.Name)
                and func.value.id in _ARRAY_MODS
            ):
                return _unparse(node.args[0])
            if (
                len(node.args) >= 1
                and isinstance(func.value, ast.Attribute)
                and func.value.attr in {"numpy", "math", "ops", "nn"}
            ):
                return _unparse(node.args[0])
            return _unparse(func.value)
        if isinstance(func, ast.Name) and func.id in _MEAN_FUNCS and len(node.args) >= 1:
            return _unparse(node.args[0])
    return None


def _centered_base(
    node: ast.AST, mean_vars: dict[str, str], centered_vars: dict[str, str]
) -> str | None:
    if isinstance(node, ast.Name) and node.id in centered_vars:
        return centered_vars[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        lu, ru = _unparse(node.left), _unparse(node.right)
        rm = _mean_base(node.right)
        if rm is not None and rm == lu:
            return lu
        lm = _mean_base(node.left)
        if lm is not None and lm == ru:
            return ru
        if isinstance(node.right, ast.Name) and mean_vars.get(node.right.id) == lu:
            return lu
        if isinstance(node.left, ast.Name) and mean_vars.get(node.left.id) == ru:
            return ru
    return None


def _sq_centered_base(
    node: ast.AST,
    mean_vars: dict[str, str],
    centered_vars: dict[str, str],
    sq_vars: dict[str, str],
) -> str | None:
    if isinstance(node, ast.Name) and node.id in sq_vars:
        return sq_vars[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        if _is_num_const(node.right) and float(cast(int | float, node.right.value)) == 2.0:
            return _centered_base(node.left, mean_vars, centered_vars)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "square" and len(node.args) == 1:
            return _centered_base(node.args[0], mean_vars, centered_vars)
        if isinstance(func, ast.Name) and func.id == "square" and len(node.args) == 1:
            return _centered_base(node.args[0], mean_vars, centered_vars)
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "pow"
            and len(node.args) == 1
            and _is_num_const(node.args[0])
            and float(cast(int | float, node.args[0].value)) == 2.0
        ):
            return _centered_base(func.value, mean_vars, centered_vars)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if _unparse(node.left) == _unparse(node.right):
            return _centered_base(node.left, mean_vars, centered_vars)
    return None


def _sum_arg(node: ast.AST) -> ast.expr | None:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _SUM_FUNCS:
            if (
                len(node.args) >= 1
                and isinstance(func.value, ast.Name)
                and func.value.id in _ARRAY_MODS
            ):
                return node.args[0]
            if (
                len(node.args) >= 1
                and isinstance(func.value, ast.Attribute)
                and func.value.attr in {"numpy", "math", "ops"}
            ):
                return node.args[0]
            return func.value
        if isinstance(func, ast.Name) and func.id in _SUM_FUNCS and len(node.args) >= 1:
            return node.args[0]
    return None


def _sqrt_arg(node: ast.AST) -> ast.expr | None:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _SQRT_FUNCS:
            return node.args[0] if len(node.args) >= 1 else func.value
        if isinstance(func, ast.Name) and func.id in _SQRT_FUNCS and len(node.args) == 1:
            return node.args[0]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        rhs = node.right
        if _is_num_const(rhs) and abs(float(cast(int | float, rhs.value)) - 0.5) < 1e-9:
            return node.left
        if (
            isinstance(rhs, ast.BinOp)
            and isinstance(rhs.op, ast.Div)
            and _is_num_const(rhs.left)
            and _is_num_const(rhs.right)
            and float(cast(int | float, rhs.left.value)) == 1.0
            and float(cast(int | float, rhs.right.value)) == 2.0
        ):
            return node.left
    return None


def _strip_eps_add(node: ast.expr) -> ast.expr:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        if _is_eps(node.right):
            return node.left
        if _is_eps(node.left):
            return node.right
    return node


def _mult_factors(node: ast.AST) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _mult_factors(node.left) + _mult_factors(node.right)
    if isinstance(node, ast.expr):
        return [node]
    return []


def _header_exprs(stmt: ast.stmt) -> list[ast.AST]:
    if isinstance(stmt, (ast.If, ast.While)):
        return [stmt.test]
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return [stmt.iter]
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return [item.context_expr for item in stmt.items]
    if isinstance(stmt, ast.Try):
        return []
    if hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar):
        return []
    if hasattr(ast, "Match") and isinstance(stmt, ast.Match):
        return [stmt.subject]
    return [stmt]


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()

    def scan_stmts(stmts: list[ast.stmt], symbol: str) -> None:
        mean_vars: dict[str, str] = {}
        centered_vars: dict[str, str] = {}
        sq_vars: dict[str, str] = {}
        bad_sum_vars: dict[str, tuple[str, str]] = {}

        def check_expr(root: ast.AST) -> None:
            for node in ast.walk(root):
                arg = _sqrt_arg(node)
                if arg is None:
                    continue
                arg = _strip_eps_add(arg)
                pair: tuple[str, str] | None = None
                if isinstance(arg, ast.Name) and arg.id in bad_sum_vars:
                    pair = bad_sum_vars[arg.id]
                else:
                    sa = _sum_arg(arg)
                    if sa is not None:
                        bases = sorted(
                            {
                                b
                                for fac in _mult_factors(sa)
                                if (b := _sq_centered_base(fac, mean_vars, centered_vars, sq_vars))
                                is not None
                            }
                        )
                        if len(bases) >= 2:
                            pair = (bases[0], bases[1])
                if pair is not None:
                    key = (int(getattr(node, "lineno", 0)), int(getattr(node, "col_offset", 0)), symbol)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            {
                                "line": int(getattr(node, "lineno", 0)),
                                "col": int(getattr(node, "col_offset", 0)),
                                "symbol": symbol,
                                "confidence": "high",
                                "message": (
                                    f"Denominator computes sqrt(sum(({pair[0]} - mean)**2 * ({pair[1]} - mean)**2)) "
                                    f"instead of sqrt(sum(({pair[0]} - mean)**2) * sum(({pair[1]} - mean)**2)), "
                                    f"violating Cauchy-Schwarz |corr| <= 1 and corr(x, x) == 1."
                                ),
                            }
                        )

        def update_var(t: str, val: ast.expr) -> None:
            mb = _mean_base(val)
            cb = _centered_base(val, mean_vars, centered_vars)
            sb = _sq_centered_base(val, mean_vars, centered_vars, sq_vars)
            sa = _sum_arg(val)
            bs: tuple[str, str] | None = None
            if sa is not None:
                bases = sorted(
                    {
                        b
                        for fac in _mult_factors(sa)
                        if (b := _sq_centered_base(fac, mean_vars, centered_vars, sq_vars))
                        is not None
                    }
                )
                if len(bases) >= 2:
                    bs = (bases[0], bases[1])

            mean_vars.pop(t, None)
            centered_vars.pop(t, None)
            sq_vars.pop(t, None)
            bad_sum_vars.pop(t, None)

            if mb is not None:
                mean_vars[t] = mb
            if cb is not None:
                centered_vars[t] = cb
            if sb is not None:
                sq_vars[t] = sb
            if bs is not None:
                bad_sum_vars[t] = bs

        def visit_block(block: list[ast.stmt]) -> None:
            for st in block:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                ):
                    check_expr(st.value)
                    update_var(st.targets[0].id, st.value)
                    continue
                if (
                    isinstance(st, ast.AnnAssign)
                    and isinstance(st.target, ast.Name)
                    and st.value is not None
                ):
                    check_expr(st.value)
                    update_var(st.target.id, st.value)
                    continue
                for hdr in _header_exprs(st):
                    check_expr(hdr)
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(st, attr, None)
                    if isinstance(sub, list):
                        visit_block(sub)
                handlers = getattr(st, "handlers", None)
                if isinstance(handlers, list):
                    for h in handlers:
                        visit_block(h.body)
                cases = getattr(st, "cases", None)
                if isinstance(cases, list):
                    for c in cases:
                        visit_block(c.body)

        visit_block(stmts)

    def walk_scope(stmts: list[ast.stmt], prefix: str) -> None:
        scan_stmts(stmts, prefix or "<module>")
        for st in stmts:
            if isinstance(st, ast.ClassDef):
                cls_prefix = f"{prefix}.{st.name}" if prefix else st.name
                walk_scope(st.body, cls_prefix)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = f"{prefix}.{st.name}" if prefix else st.name
                walk_scope(st.body, qn)

    walk_scope(tree.body, "")
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np
def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)
""",
    """
import torch
def pearson_r(x, y):
    dx = x - torch.mean(x, dim=0)
    dy = y - torch.mean(y, dim=0)
    denom = torch.sqrt(torch.sum(dx ** 2 * dy ** 2, dim=0))
    return torch.sum(dx * dy, dim=0) / denom
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np
def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2).sum(0) * ((pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)
""",
    """
import numpy as np
def weighted_std(x, w):
    return np.sqrt(np.sum(w ** 2 * (x - x.mean()) ** 2))
""",
    """
import numpy as np
def cov_standard_error(x, y):
    dx = x - x.mean()
    dy = y - y.mean()
    cov = np.mean(dx * dy)
    return np.sqrt(np.mean(dx ** 2 * dy ** 2) - cov ** 2)
""",
    """
import numpy as np
def fourth_moment_root(x):
    dx = x - x.mean()
    return np.sqrt(np.sum(dx ** 2 * dx ** 2))
""",
    """
import numpy as np
def reassigned_weights(x, y, w):
    dx = x - x.mean()
    dy = y - y.mean()
    dx = w
    return np.sqrt(np.sum(dx ** 2 * dy ** 2))
""",
]
