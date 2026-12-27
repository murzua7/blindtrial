"""Static AST detector for non-strict `>= 0` selection feeding a divisor/log."""

from __future__ import annotations

import ast
from typing import Any, TypeGuard, cast

DETECTOR_ID = "d14_non_strict_nonneg_divisor"
TITLE = "Non-Strict `>= 0` Filter/Count Admits Exact Zero Into Divisor or Logarithm"
FAILURE_CLASS = "identity_violation"

_GUARD_CALLS = {"clip", "clamp", "maximum", "fmax", "where", "select"}
_EPS_KEYWORDS = ("eps", "epsilon", "tol", "tiny", "min", "floor")
_POS_DOMAIN_FUNCS = {"log", "log2", "log10", "reciprocal"}
_LOG_FUNCS = {"log", "log2", "log10"}
_NON_MATH_LOG_RECEIVERS = frozenset(
    {
        "self",
        "cls",
        "logger",
        "logging",
        "log",
        "wandb",
        "mlflow",
        "writer",
        "tb",
        "comet",
        "neptune",
        "console",
        "stdout",
        "stderr",
    }
)


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _is_numeric_const(node: ast.AST) -> TypeGuard[ast.Constant]:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _eval_numeric_const(node: ast.AST) -> float | None:
    if _is_numeric_const(node):
        return float(cast(int | float, node.value))
    if isinstance(node, ast.UnaryOp):
        v = _eval_numeric_const(node.operand)
        if v is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return v
        if isinstance(node.op, ast.USub):
            return -v
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        lv = _eval_numeric_const(node.left)
        rv = _eval_numeric_const(node.right)
        if lv is None or rv is None:
            return None
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, ast.Div):
            return lv / rv if rv != 0.0 else None
    return None


def _extract_nonneg_var(node: ast.AST) -> str | None:
    """Match `arr >= 0` / `arr >= 0.0` / `0 <= arr` for a simple Name."""
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        op, lhs, rhs = node.ops[0], node.left, node.comparators[0]
        if (
            isinstance(op, ast.GtE)
            and _is_numeric_const(rhs)
            and rhs.value == 0
            and isinstance(lhs, ast.Name)
        ):
            return lhs.id
        if (
            isinstance(op, ast.LtE)
            and _is_numeric_const(lhs)
            and lhs.value == 0
            and isinstance(rhs, ast.Name)
        ):
            return rhs.id
    return None


def _has_positive_floor(node: ast.AST) -> bool:
    stack: list[ast.AST] = [node]
    while stack:
        sub = stack.pop()
        if isinstance(sub, ast.Call) and _call_name(sub.func) in _GUARD_CALLS:
            return True
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Add):
            for side in (sub.left, sub.right):
                if _is_numeric_const(side) and float(cast(int | float, side.value)) > 0:
                    return True
                if isinstance(side, ast.Name) and any(k in side.id.lower() for k in _EPS_KEYWORDS):
                    return True
                if isinstance(side, ast.Attribute) and any(
                    k in side.attr.lower() for k in _EPS_KEYWORDS
                ):
                    return True
        if isinstance(sub, ast.Subscript):
            stack.append(sub.value)
            continue
        stack.extend(ast.iter_child_nodes(sub))
    return False


def _is_negative_exponent(exp: ast.AST) -> bool:
    const_val = _eval_numeric_const(exp)
    if const_val is not None:
        return const_val < 0.0
    if isinstance(exp, ast.UnaryOp) and isinstance(exp.op, ast.USub):
        return True
    return False


def _is_math_pos_domain_call(node: ast.Call) -> str | None:
    fname = _call_name(node.func)
    if fname not in _POS_DOMAIN_FUNCS or not node.args:
        return None
    if fname in _LOG_FUNCS:
        if len(node.args) > 2:
            return None
        if isinstance(node.func, ast.Attribute):
            cur = node.func.value
            while isinstance(cur, ast.Attribute):
                if cur.attr.lower() in _NON_MATH_LOG_RECEIVERS:
                    return None
                cur = cur.value
            if isinstance(cur, ast.Name) and cur.id.lower() in _NON_MATH_LOG_RECEIVERS:
                return None
    return fname


def _is_divide_ignore_errstate(with_node: ast.With | ast.AsyncWith) -> bool:
    for item in with_node.items:
        ctx = item.context_expr
        if isinstance(ctx, ast.Call) and _call_name(ctx.func) == "errstate":
            for kw in ctx.keywords:
                if (
                    kw.arg in ("divide", "all")
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value == "ignore"
                ):
                    return True
    return False


def _extract_nonneg_count_arr(val: ast.AST) -> str | None:
    if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Sub):
        return None
    for call in ast.walk(val):
        if isinstance(call, ast.Call) and _call_name(call.func) in {"sum", "count_nonzero"}:
            arg_node = (
                call.args[0]
                if call.args
                else (call.func.value if isinstance(call.func, ast.Attribute) else None)
            )
            if arg_node is not None:
                v = _extract_nonneg_var(arg_node)
                if v is not None:
                    return v
    return None


def _build_parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent
    return parent_map


def _enclosing_symbol(parent_map: dict[ast.AST, ast.AST], target: ast.AST) -> str:
    cur: ast.AST | None = target
    parts: list[str] = []
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            parts.append(cur.name)
        cur = parent_map.get(cur)
    return ".".join(reversed(parts)) if parts else "<module>"


def _walk_expr_no_nested(node: ast.AST) -> Any:
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield cur
        for child in ast.iter_child_nodes(cur):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stack.append(child)


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    tree_parents = _build_parent_map(tree)
    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    scopes: list[ast.AST] = [tree] + [
        n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    trystar_cls = getattr(ast, "TryStar", None)
    match_cls = getattr(ast, "Match", None)

    for scope in scopes:
        body = scope.body if hasattr(scope, "body") else []

        def check_expr(
            expr: ast.AST,
            count_vars: dict[str, str],
            mask_vars: dict[str, str],
            floored: set[str],
            in_div_ignore: bool,
        ) -> None:
            def match_selection(e: ast.AST) -> tuple[str, str] | None:
                if (
                    isinstance(e, ast.Call)
                    and _call_name(e.func) in {"sqrt", "cbrt"}
                    and len(e.args) == 1
                ):
                    return match_selection(e.args[0])
                if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name):
                    arr_name = e.value.id
                    if arr_name in floored:
                        return None
                    if _extract_nonneg_var(e.slice) == arr_name:
                        return arr_name, "mask"
                    if isinstance(e.slice, ast.Name) and mask_vars.get(e.slice.id) == arr_name:
                        return arr_name, "mask"
                    for s in ast.walk(e.slice):
                        if isinstance(s, ast.Slice) and isinstance(s.upper, ast.Name):
                            if count_vars.get(s.upper.id) == arr_name:
                                return arr_name, "count"
                return None

            for sub in _walk_expr_no_nested(expr):
                hit: tuple[str, str] | None = None
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
                    if not _has_positive_floor(sub.right):
                        hit = match_selection(sub.right)
                elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow):
                    if _is_negative_exponent(sub.right) and not _has_positive_floor(sub.left):
                        hit = match_selection(sub.left)
                elif isinstance(sub, ast.Call):
                    fname = _is_math_pos_domain_call(sub)
                    if fname is not None:
                        if not (in_div_ignore and fname in _LOG_FUNCS):
                            if not _has_positive_floor(sub.args[0]):
                                hit = match_selection(sub.args[0])
                if hit is not None:
                    arr_name, kind = hit
                    key = (sub.lineno, sub.col_offset)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            {
                                "line": sub.lineno,
                                "col": sub.col_offset,
                                "symbol": _enclosing_symbol(tree_parents, sub),
                                "confidence": "high",
                                "message": (
                                    f"`{ast.unparse(sub)}` applies a strictly-positive-domain "
                                    f"operation to `{arr_name}` selected via non-strict "
                                    f"`{arr_name} >= 0` ({kind}); exact zero entries silently "
                                    "yield `NaN` or `inf` (use strict `> 0` or `> eps`)."
                                ),
                            }
                        )

        def walk_block(
            stmts: list[ast.stmt],
            count_vars: dict[str, str],
            mask_vars: dict[str, str],
            floored: set[str],
            in_div_ignore: bool,
        ) -> tuple[dict[str, str], dict[str, str], set[str], bool]:
            cur_counts = dict(count_vars)
            cur_masks = dict(mask_vars)
            cur_floored = set(floored)
            exited = False

            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                    if isinstance(stmt, ast.Return) and stmt.value is not None:
                        check_expr(stmt.value, cur_counts, cur_masks, cur_floored, in_div_ignore)
                    exited = True
                    break
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    val = stmt.value
                    if val is None:
                        continue
                    check_expr(val, cur_counts, cur_masks, cur_floored, in_div_ignore)
                    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    has_floor = _has_positive_floor(val)
                    nonneg_mask_arr = _extract_nonneg_var(val)
                    nonneg_cnt_arr = (
                        None if nonneg_mask_arr is not None else _extract_nonneg_count_arr(val)
                    )
                    for t in targets:
                        if isinstance(t, ast.Name):
                            if has_floor:
                                cur_floored.add(t.id)
                            else:
                                cur_floored.discard(t.id)
                            if nonneg_mask_arr is not None:
                                cur_masks[t.id] = nonneg_mask_arr
                                cur_counts.pop(t.id, None)
                            elif nonneg_cnt_arr is not None:
                                cur_counts[t.id] = nonneg_cnt_arr
                                cur_masks.pop(t.id, None)
                            else:
                                cur_masks.pop(t.id, None)
                                cur_counts.pop(t.id, None)
                elif isinstance(stmt, ast.Expr):
                    check_expr(stmt.value, cur_counts, cur_masks, cur_floored, in_div_ignore)
                elif isinstance(stmt, ast.AugAssign):
                    check_expr(stmt.value, cur_counts, cur_masks, cur_floored, in_div_ignore)
                elif isinstance(stmt, ast.If):
                    check_expr(stmt.test, cur_counts, cur_masks, cur_floored, in_div_ignore)
                    bc, bm, bf, bx = walk_block(
                        stmt.body, cur_counts, cur_masks, cur_floored, in_div_ignore
                    )
                    if stmt.orelse:
                        ec, em, ef, ex = walk_block(
                            stmt.orelse, cur_counts, cur_masks, cur_floored, in_div_ignore
                        )
                    else:
                        ec, em, ef, ex = cur_counts, cur_masks, cur_floored, False
                    if bx and ex:
                        exited = True
                        break
                    if bx:
                        cur_counts, cur_masks, cur_floored = ec, em, ef
                    elif ex:
                        cur_counts, cur_masks, cur_floored = bc, bm, bf
                    else:
                        cur_counts = {**bc, **ec}
                        cur_masks = {**bm, **em}
                        cur_floored = bf & ef
                elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                    if isinstance(stmt, ast.While):
                        check_expr(stmt.test, cur_counts, cur_masks, cur_floored, in_div_ignore)
                    bc, bm, _, _ = walk_block(
                        stmt.body, cur_counts, cur_masks, cur_floored, in_div_ignore
                    )
                    cur_counts.update(bc)
                    cur_masks.update(bm)
                    if stmt.orelse:
                        walk_block(stmt.orelse, cur_counts, cur_masks, cur_floored, in_div_ignore)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    div_ign = in_div_ignore or _is_divide_ignore_errstate(stmt)
                    cur_counts, cur_masks, cur_floored, exited = walk_block(
                        stmt.body, cur_counts, cur_masks, cur_floored, div_ign
                    )
                    if exited:
                        break
                elif isinstance(stmt, ast.Try) or (
                    trystar_cls is not None and isinstance(stmt, trystar_cls)
                ):
                    cur_counts, cur_masks, cur_floored, _ = walk_block(
                        stmt.body, cur_counts, cur_masks, cur_floored, in_div_ignore
                    )
                    for h in stmt.handlers:
                        walk_block(h.body, cur_counts, cur_masks, cur_floored, in_div_ignore)
                    if stmt.orelse:
                        walk_block(stmt.orelse, cur_counts, cur_masks, cur_floored, in_div_ignore)
                    if stmt.finalbody:
                        walk_block(
                            stmt.finalbody, cur_counts, cur_masks, cur_floored, in_div_ignore
                        )
                elif match_cls is not None and isinstance(stmt, match_cls):
                    check_expr(stmt.subject, cur_counts, cur_masks, cur_floored, in_div_ignore)
                    for case in stmt.cases:
                        walk_block(case.body, cur_counts, cur_masks, cur_floored, in_div_ignore)
            return cur_counts, cur_masks, cur_floored, exited

        walk_block(body, {}, {}, set(), False)

    findings.sort(key=lambda f: (f["line"], f["col"]))
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np

def truncated_svd_basis(U, k):
    DD, R = np.linalg.eigh(U.T @ U)
    idx = np.argsort(DD)[::-1]
    ka = min(np.sum(DD >= 0), k)
    return (U @ R[:, idx[:ka]]) / np.sqrt(DD[idx[:ka]])
""",
    """
import numpy as np

def log_nonneg_eigenvalues(eigvals):
    mask = eigvals >= 0
    return np.log(eigvals[mask]).sum()
""",
    """
import numpy as np

def whiten_positive(vals, vecs):
    return vecs[:, vals >= 0] * (vals[vals >= 0] ** -0.5)
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

def truncated_svd_basis_fixed(U, k, eps=1e-12):
    DD, R = np.linalg.eigh(U.T @ U)
    idx = np.argsort(DD)[::-1]
    ka = min(np.sum(DD > eps), k)
    return (U @ R[:, idx[:ka]]) / np.sqrt(DD[idx[:ka]])
""",
    """
import numpy as np

def sqrt_only_nonneg(vals):
    mask = vals >= 0
    return np.sqrt(vals[mask])
""",
    """
import numpy as np

def floored_inverse_sqrt(vals, eps=1e-8):
    mask = vals >= 0
    return 1.0 / np.sqrt(vals[mask] + eps)
""",
    """
import numpy as np

def strict_positive_log(eigvals):
    mask = eigvals > 0
    return np.log(eigvals[mask]).sum()
""",
    """
import numpy as np

def refined_mask_and_logger(vals, logger):
    mask = vals >= 0
    s = np.sqrt(vals[mask])
    mask = mask & (vals > 0)
    logger.log(vals[vals >= 0])
    return s, np.log(vals[mask])
""",
]
