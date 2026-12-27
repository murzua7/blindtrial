"""Static AST detector for double normalization via .mean() over unit-sum weights."""

from __future__ import annotations

import ast
import re
from typing import Any

DETECTOR_ID = "d13_unit_sum_weights_mean"
TITLE = "Double Normalization via .mean() Over Unit-Sum Normalized Weights"
FAILURE_CLASS = "identity_violation"

_ARRAY_MODULE_ROOTS = frozenset({"np", "numpy", "torch", "th", "jnp", "jax", "tf"})
_RESCALE_ATTRS = frozenset({"size", "numel", "shape"})
_INPLACE_MUTATORS = frozenset({"mul_", "div_", "add_", "sub_", "copy_", "fill_"})
_EPS_RE = re.compile(r"(?:^|_)(?:eps(?:ilon)?|tiny|tol(?:erance)?)(?:_|\d|$)")
_TRY_NODES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


def _const_or_str(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value
    return ast.unparse(node)


def _is_module_chain(node: ast.AST) -> bool:
    cur = node
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return isinstance(cur, ast.Name) and cur.id in _ARRAY_MODULE_ROOTS


def _is_small_eps_term(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return 0.0 < float(node.value) <= 1e-2
    if isinstance(node, ast.Name):
        return bool(_EPS_RE.search(node.id.lower()))
    if isinstance(node, ast.Attribute):
        return bool(_EPS_RE.search(node.attr.lower()))
    return False


def _extract_sum_axis(call: ast.Call, is_method: bool, is_builtin_sum: bool = False) -> Any:
    for kw in call.keywords:
        if kw.arg in ("axis", "dim"):
            return _const_or_str(kw.value)
    if is_builtin_sum:
        return None
    pos_idx = 0 if is_method else 1
    if len(call.args) > pos_idx:
        return _const_or_str(call.args[pos_idx])
    return None


def _match_sum_of(node: ast.AST, varname: str) -> tuple[bool, Any]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        if _is_small_eps_term(node.right):
            ok, ax = _match_sum_of(node.left, varname)
            if ok:
                return (True, ax)
        if _is_small_eps_term(node.left):
            ok, ax = _match_sum_of(node.right, varname)
            if ok:
                return (True, ax)
        return (False, None)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr in (
            "sum",
            "nansum",
            "reduce_sum",
        ):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == varname:
                return (True, _extract_sum_axis(node, is_method=True))
            if node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == varname:
                return (True, _extract_sum_axis(node, is_method=False))
        elif isinstance(node.func, ast.Name) and node.func.id in ("sum", "nansum"):
            if node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == varname:
                return (
                    True,
                    _extract_sum_axis(
                        node, is_method=False, is_builtin_sum=(node.func.id == "sum")
                    ),
                )
    return (False, None)


def _is_unit_sum_assignment(val: ast.AST) -> tuple[bool, Any]:
    if (
        isinstance(val, ast.BinOp)
        and isinstance(val.op, ast.Div)
        and isinstance(val.left, ast.Name)
    ):
        return _match_sum_of(val.right, val.left.id)
    return (False, None)


def _extract_mean_call(node: ast.Call) -> tuple[ast.AST, Any] | None:
    if not isinstance(node.func, ast.Attribute):
        return None
    if node.func.attr not in ("mean", "nanmean", "reduce_mean"):
        return None
    if _is_module_chain(node.func.value) and node.args:
        target = node.args[0]
        axis = _extract_sum_axis(node, is_method=False)
        return (target, axis)
    target = node.func.value
    axis = _extract_sum_axis(node, is_method=True)
    return (target, axis)


def _find_unit_var_in_product(expr: ast.AST, unit_vars: dict[str, Any]) -> str | None:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        for side in (expr.left, expr.right):
            if isinstance(side, ast.Name) and side.id in unit_vars:
                return side.id
        left_hit = _find_unit_var_in_product(expr.left, unit_vars)
        if left_hit is not None:
            return left_hit
        return _find_unit_var_in_product(expr.right, unit_vars)
    return None


def _is_cardinality_expr(n: ast.AST, w_name: str) -> bool:
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "len":
        if n.args and isinstance(n.args[0], ast.Name) and n.args[0].id == w_name:
            return True
    if (
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in _RESCALE_ATTRS
    ):
        if isinstance(n.func.value, ast.Name) and n.func.value.id == w_name:
            return True
    if isinstance(n, ast.Attribute) and n.attr in _RESCALE_ATTRS:
        if isinstance(n.value, ast.Name) and n.value.id == w_name:
            return True
    if (
        isinstance(n, ast.Subscript)
        and isinstance(n.value, ast.Attribute)
        and n.value.attr == "shape"
    ):
        if isinstance(n.value.value, ast.Name) and n.value.value.id == w_name:
            return True
    return False


def _product_has_cardinality_rescale(expr: ast.AST, w_name: str) -> bool:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        if _is_cardinality_expr(expr.left, w_name) or _is_cardinality_expr(expr.right, w_name):
            return True
        return _product_has_cardinality_rescale(
            expr.left, w_name
        ) or _product_has_cardinality_rescale(expr.right, w_name)
    return False


def _is_cardinality_rescale(parent: ast.AST | None, target_expr: ast.AST, w_name: str) -> bool:
    if _product_has_cardinality_rescale(target_expr, w_name):
        return True
    if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Mult):
        if _is_cardinality_expr(parent.left, w_name) or _is_cardinality_expr(parent.right, w_name):
            return True
    return False


def _walk_expr_with_parent(root: ast.AST) -> Any:
    stack: list[tuple[ast.AST, ast.AST | None]] = [(root, None)]
    while stack:
        cur, par = stack.pop()
        yield cur, par
        for child in ast.iter_child_nodes(cur):
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                stack.append((child, cur))


def _scan_expr(
    expr: ast.AST,
    fn_name: str,
    unit_vars: dict[str, Any],
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int]],
) -> None:
    if not unit_vars:
        return
    for node, parent in _walk_expr_with_parent(expr):
        if isinstance(node, ast.Call):
            extracted = _extract_mean_call(node)
            if extracted is None:
                continue
            target_expr, mean_axis = extracted
            w_name = _find_unit_var_in_product(target_expr, unit_vars)
            if w_name is None:
                continue
            w_axis = unit_vars[w_name]
            if mean_axis is None or mean_axis == w_axis:
                if _is_cardinality_rescale(parent, target_expr, w_name):
                    continue
                key = (node.lineno, node.col_offset)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        {
                            "line": node.lineno,
                            "col": node.col_offset,
                            "symbol": fn_name,
                            "confidence": "high",
                            "message": (
                                f"Weighted aggregation uses .mean() on product with unit-sum normalized "
                                f"weights '{w_name}' (sum=1), dividing by cardinality a second time; "
                                f"use .sum() instead of .mean()."
                            ),
                        }
                    )


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        def visit_block(stmts: list[ast.stmt], unit_vars: dict[str, Any]) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue

                if isinstance(st, ast.Assign):
                    _scan_expr(st.value, fn.name, unit_vars, findings, seen)
                    if len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        t_name = st.targets[0].id
                        ok, ax = _is_unit_sum_assignment(st.value)
                        if ok:
                            unit_vars[t_name] = ax
                        elif t_name in unit_vars:
                            unit_vars.pop(t_name, None)
                    continue

                if isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        _scan_expr(st.value, fn.name, unit_vars, findings, seen)
                        if isinstance(st.target, ast.Name):
                            t_name = st.target.id
                            ok, ax = _is_unit_sum_assignment(st.value)
                            if ok:
                                unit_vars[t_name] = ax
                            elif t_name in unit_vars:
                                unit_vars.pop(t_name, None)
                    continue

                if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                    _scan_expr(st.value, fn.name, unit_vars, findings, seen)
                    t_name = st.target.id
                    if isinstance(st.op, ast.Div):
                        ok, ax = _match_sum_of(st.value, t_name)
                        if ok:
                            unit_vars[t_name] = ax
                            continue
                    if t_name in unit_vars:
                        unit_vars.pop(t_name, None)
                    continue

                if isinstance(st, ast.Expr):
                    _scan_expr(st.value, fn.name, unit_vars, findings, seen)
                    if (
                        isinstance(st.value, ast.Call)
                        and isinstance(st.value.func, ast.Attribute)
                        and st.value.func.attr in _INPLACE_MUTATORS
                        and isinstance(st.value.func.value, ast.Name)
                    ):
                        unit_vars.pop(st.value.func.value.id, None)
                    continue

                if isinstance(st, ast.If):
                    _scan_expr(st.test, fn.name, unit_vars, findings, seen)
                    visit_block(st.body, dict(unit_vars))
                    visit_block(st.orelse, dict(unit_vars))
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _scan_expr(st.iter, fn.name, unit_vars, findings, seen)
                    visit_block(st.body, dict(unit_vars))
                    visit_block(st.orelse, dict(unit_vars))
                elif isinstance(st, ast.While):
                    _scan_expr(st.test, fn.name, unit_vars, findings, seen)
                    visit_block(st.body, dict(unit_vars))
                    visit_block(st.orelse, dict(unit_vars))
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _scan_expr(item.context_expr, fn.name, unit_vars, findings, seen)
                    visit_block(st.body, unit_vars)
                elif isinstance(st, _TRY_NODES):
                    visit_block(getattr(st, "body", []), dict(unit_vars))
                    for h in getattr(st, "handlers", []):
                        visit_block(h.body, dict(unit_vars))
                    visit_block(getattr(st, "orelse", []), dict(unit_vars))
                    visit_block(getattr(st, "finalbody", []), dict(unit_vars))
                else:
                    _scan_expr(st, fn.name, unit_vars, findings, seen)

        visit_block(fn.body, {})

    return findings


SELF_TEST_POSITIVES = [
    """
import torch
def weighted_metric(scores, class_weights):
    class_weights = class_weights / class_weights.sum()
    return (scores.mean(0) * class_weights).mean()
""",
    """
import numpy as np
def weighted_loss(losses, w):
    w /= np.sum(w, axis=-1, keepdims=True)
    return np.mean(losses * w, axis=-1)
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch
def weighted_metric_fixed(scores, class_weights):
    class_weights = class_weights / class_weights.sum()
    return (scores.mean(0) * class_weights).sum()
""",
    """
import torch
def mean_normalized_weights(scores, w):
    w = w / w.mean()
    return (scores * w).mean()
""",
    """
import numpy as np
def batch_mean_different_axis(scores, w):
    w = w / w.sum(axis=1, keepdims=True)
    return (scores * w).mean(axis=0)
""",
    """
import numpy as np
def explicitly_rescaled_weights(scores, w):
    w = w / w.sum()
    return (scores * w).mean() * len(w)
""",
    """
import numpy as np
def inner_cardinality_rescale(scores, w):
    w = w / w.sum()
    return (scores * w * len(w)).mean()
""",
    """
import numpy as np
def non_unit_sum_denom(scores, w):
    w = w / (1.0 + w.sum())
    return (scores * w).mean()
""",
]
