"""Detector d03_swapped_mean_sqrt_rmse: swapped mean(sqrt(x**2)) collapsing RMSE to MAE."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID: str = "d03_swapped_mean_sqrt_rmse"
TITLE: str = "Swapped mean(sqrt(x**2)) Collapsing L2 RMSE to L1 MAE"
FAILURE_CLASS: str = "formula_or_lag"

_MEAN_NAMES = frozenset({"mean", "nanmean", "average", "reduce_mean"})
_ARRAY_MODS = frozenset({"np", "numpy", "torch", "jnp", "jax", "tf", "statistics"})
_POW_NAMES = frozenset({"pow", "power"})


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<expr>"


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _is_module_ref(node: ast.AST, array_mods: set[str]) -> bool:
    cur = node
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return isinstance(cur, ast.Name) and cur.id in array_mods


def _is_half_const(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return abs(float(node.value) - 0.5) < 1e-12
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        if (
            isinstance(node.left, ast.Constant)
            and isinstance(node.right, ast.Constant)
            and isinstance(node.left.value, (int, float))
            and isinstance(node.right.value, (int, float))
            and not isinstance(node.left.value, bool)
            and not isinstance(node.right.value, bool)
            and node.right.value != 0
        ):
            return abs(float(node.left.value) / float(node.right.value) - 0.5) < 1e-12
    return False


def _is_two_const(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value) == 2.0
    return False


def _unwrap_sqrt(node: ast.AST) -> ast.AST | None:
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname == "sqrt":
            if len(node.args) == 1:
                return node.args[0]
            if isinstance(node.func, ast.Attribute) and len(node.args) == 0:
                return node.func.value
        if cname in _POW_NAMES and len(node.args) == 2 and _is_half_const(node.args[1]):
            return node.args[0]
        if (
            cname in _POW_NAMES
            and isinstance(node.func, ast.Attribute)
            and len(node.args) == 1
            and _is_half_const(node.args[0])
        ):
            return node.func.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and _is_half_const(node.right):
        return node.left
    return None


def _is_pure_square(node: ast.AST, sq_vars: set[str]) -> bool:
    if isinstance(node, ast.Name) and node.id in sq_vars:
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and _is_two_const(node.right):
        return True
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname == "square":
            if len(node.args) == 1:
                return True
            if isinstance(node.func, ast.Attribute) and len(node.args) == 0:
                return True
        if cname in _POW_NAMES:
            if len(node.args) == 2 and _is_two_const(node.args[1]):
                return True
            if (
                isinstance(node.func, ast.Attribute)
                and len(node.args) == 1
                and _is_two_const(node.args[0])
            ):
                return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        has_call = any(isinstance(sub, ast.Call) for sub in ast.walk(node.left))
        if not has_call and ast.dump(node.left) == ast.dump(node.right):
            return True
    return False


def _extract_mean_arg(call: ast.Call, array_mods: set[str]) -> ast.AST | None:
    cname = _call_name(call)
    if cname not in _MEAN_NAMES:
        return None
    if isinstance(call.func, ast.Name) and len(call.args) >= 1:
        return call.args[0]
    if isinstance(call.func, ast.Attribute):
        if _is_module_ref(call.func.value, array_mods) and len(call.args) >= 1:
            return call.args[0]
        if isinstance(call.func.value, ast.Name) and call.func.value.id in {"self", "cls"}:
            return None
        if len(call.args) == 0:
            return call.func.value
        if len(call.args) == 1:
            a0 = call.args[0]
            if (
                (isinstance(a0, ast.Constant) and (a0.value is None or isinstance(a0.value, int)))
                or (isinstance(a0, ast.UnaryOp) and isinstance(a0.op, ast.USub))
                or isinstance(a0, ast.Tuple)
            ):
                return call.func.value
    return None


def _iter_scope_nodes(body: list[ast.stmt]) -> Any:
    stack: list[ast.AST] = list(body)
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
    except SyntaxError:
        return []

    array_mods = set(_ARRAY_MODS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _ARRAY_MODS:
                    array_mods.add(alias.asname or root)

    findings: list[dict[str, Any]] = []

    def inspect_scope(
        body: list[ast.stmt], symbol: str, param_names: set[str] | None = None
    ) -> None:
        assign_counts: dict[str, int] = {p: 1 for p in (param_names or ())}
        assign_exprs: dict[str, ast.AST] = {}
        for sub in _iter_scope_nodes(body):
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name):
                        assign_counts[tgt.id] = assign_counts.get(tgt.id, 0) + 1
                        assign_exprs[tgt.id] = sub.value
            elif (
                isinstance(sub, ast.AnnAssign)
                and isinstance(sub.target, ast.Name)
                and sub.value is not None
            ):
                assign_counts[sub.target.id] = assign_counts.get(sub.target.id, 0) + 1
                assign_exprs[sub.target.id] = sub.value
            elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
                assign_counts[sub.target.id] = assign_counts.get(sub.target.id, 0) + 2

        sq_vars: set[str] = set()
        for var, cnt in assign_counts.items():
            if cnt == 1 and var in assign_exprs and _is_pure_square(assign_exprs[var], set()):
                sq_vars.add(var)

        sqrt_sq_vars: set[str] = set()
        for var, cnt in assign_counts.items():
            if cnt == 1 and var in assign_exprs:
                inner = _unwrap_sqrt(assign_exprs[var])
                if inner is not None and _is_pure_square(inner, sq_vars):
                    sqrt_sq_vars.add(var)

        class _CallVisitor(ast.NodeVisitor):
            def _fn_params(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
                p = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
                if fn.args.vararg:
                    p.add(fn.args.vararg.arg)
                if fn.args.kwarg:
                    p.add(fn.args.kwarg.arg)
                return p

            def visit_FunctionDef(self, fn: ast.FunctionDef) -> None:
                inspect_scope(fn.body, fn.name, self._fn_params(fn))

            def visit_AsyncFunctionDef(self, fn: ast.AsyncFunctionDef) -> None:
                inspect_scope(fn.body, fn.name, self._fn_params(fn))

            def visit_ClassDef(self, cls: ast.ClassDef) -> None:
                inspect_scope(cls.body, cls.name)

            def visit_Call(self, call: ast.Call) -> None:
                arg = _extract_mean_arg(call, array_mods)
                if arg is not None:
                    matched = False
                    if isinstance(arg, ast.Name) and arg.id in sqrt_sq_vars:
                        matched = True
                    else:
                        inner = _unwrap_sqrt(arg)
                        if inner is not None and _is_pure_square(inner, sq_vars):
                            matched = True
                    if matched:
                        expr_txt = _safe_unparse(call)
                        if len(expr_txt) > 70:
                            expr_txt = expr_txt[:67] + "..."
                        findings.append(
                            {
                                "line": call.lineno,
                                "col": call.col_offset,
                                "symbol": symbol,
                                "confidence": "high",
                                "message": (
                                    f"`{expr_txt}` applies mean outside sqrt of an unreduced "
                                    f"square (`mean(sqrt(r**2)) == mean(|r|) == MAE`), "
                                    f"violating Jensen's inequality for RMSE (`sqrt(mean(r**2))`)."
                                ),
                            }
                        )
                self.generic_visit(call)

        visitor = _CallVisitor()
        for stmt in body:
            visitor.visit(stmt)

    inspect_scope(tree.body, "<module>")
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
import numpy as np
def rmse_loss(y, X, w):
    return np.mean(np.sqrt((y - X @ w) ** 2))
""",
    """
import torch
def root_mean_squared_error(pred, target):
    sq = torch.square(pred - target)
    return torch.sqrt(sq).mean()
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
import numpy as np
def rmse_loss_fixed(y, X, w):
    return np.sqrt(np.mean((y - X @ w) ** 2))
""",
    """
import numpy as np
def mean_euclidean_distance(x, y):
    return np.mean(np.sqrt(np.sum((x - y) ** 2, axis=-1)))
""",
    """
import torch
def charbonnier_loss(pred, target, eps=1e-6):
    return torch.mean(torch.sqrt((pred - target) ** 2 + eps))
""",
    """
import numpy as np
def mae_loss(y, yhat):
    return np.mean(np.abs(y - yhat))
""",
    """
import numpy as np
def outer_uses_reduced_mse_param(sq):
    def inner_helper(x):
        sq = x ** 2
        return sq
    return np.mean(np.sqrt(sq))
""",
]
