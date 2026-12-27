"""Static AST detector for in-place .add_(eps) mutating persistent state tensors inside expressions."""

from __future__ import annotations

import ast
import re
from typing import Any

DETECTOR_ID = "d13_inplace_eps_on_state_tensor"
TITLE = "In-Place Epsilon Mutation of Persistent State Buffer Inside Denominator Expression"
FAILURE_CLASS = "identity_violation"

_EPS_RE = re.compile(r"(?:^|_)eps(?:ilon)?(?:_|\d|$)")
_STATE_RE = re.compile(r"(?:^|_)states?(?:_|\d|$)")
_TRY_NODES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


def _is_state_subscript(node: ast.AST) -> bool:
    if not isinstance(node, ast.Subscript):
        return False
    base = node.value
    if isinstance(base, ast.Name) and _STATE_RE.search(base.id.lower()):
        return True
    if isinstance(base, ast.Attribute) and _STATE_RE.search(base.attr.lower()):
        return True
    if isinstance(base, ast.Subscript):
        return _is_state_subscript(base)
    return False


def _is_eps_arg(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return 0.0 < float(node.value) <= 1e-4
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and _EPS_RE.search(sub.id.lower()):
            return True
        if isinstance(sub, ast.Attribute) and _EPS_RE.search(sub.attr.lower()):
            return True
        if (
            isinstance(sub, ast.Constant)
            and isinstance(sub.value, str)
            and _EPS_RE.search(sub.value.lower())
        ):
            return True
    return False


def _get_add_operand(call: ast.Call) -> ast.AST | None:
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "other":
            return kw.value
    return None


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


def _scan_expr_for_inplace_eps(
    root: ast.AST,
    fn_name: str,
    state_vars: set[str],
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int]],
) -> None:
    for node, parent in _walk_expr_with_parent(root):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_"
        ):
            continue
        if parent is None or isinstance(parent, ast.Expr):
            continue
        recv = node.func.value
        is_direct_state = (
            isinstance(recv, ast.Name) and recv.id in state_vars
        ) or _is_state_subscript(recv)
        if not is_direct_state:
            continue
        recv_str = ast.unparse(recv)
        if (
            isinstance(parent, ast.Assign)
            and len(parent.targets) == 1
            and ast.unparse(parent.targets[0]) == recv_str
        ):
            continue
        operand = _get_add_operand(node)
        if operand is None or not _is_eps_arg(operand):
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
                        f"In-place '.add_(...)' with epsilon operand directly mutates persistent state "
                        f"buffer '{recv_str}' inside a larger expression, injecting cumulative drift every "
                        f"step; use out-of-place '.add(...)' instead."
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

        def visit_block(stmts: list[ast.stmt], state_vars: set[str]) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue

                if isinstance(st, ast.Assign):
                    _scan_expr_for_inplace_eps(st, fn.name, state_vars, findings, seen)
                    if len(st.targets) == 1:
                        tgt, val = st.targets[0], st.value
                        if isinstance(tgt, ast.Name):
                            if _is_state_subscript(val) or (
                                isinstance(val, ast.Name) and val.id in state_vars
                            ):
                                state_vars.add(tgt.id)
                            else:
                                state_vars.discard(tgt.id)
                        elif (
                            isinstance(tgt, (ast.Tuple, ast.List))
                            and isinstance(val, (ast.Tuple, ast.List))
                            and len(tgt.elts) == len(val.elts)
                        ):
                            for te, ve in zip(tgt.elts, val.elts, strict=False):
                                if isinstance(te, ast.Name):
                                    if _is_state_subscript(ve) or (
                                        isinstance(ve, ast.Name) and ve.id in state_vars
                                    ):
                                        state_vars.add(te.id)
                                    else:
                                        state_vars.discard(te.id)
                    continue

                if isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        _scan_expr_for_inplace_eps(st, fn.name, state_vars, findings, seen)
                        if isinstance(st.target, ast.Name):
                            if _is_state_subscript(st.value) or (
                                isinstance(st.value, ast.Name) and st.value.id in state_vars
                            ):
                                state_vars.add(st.target.id)
                            else:
                                state_vars.discard(st.target.id)
                    continue

                if isinstance(st, ast.If):
                    _scan_expr_for_inplace_eps(st.test, fn.name, state_vars, findings, seen)
                    visit_block(st.body, set(state_vars))
                    visit_block(st.orelse, set(state_vars))
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _scan_expr_for_inplace_eps(st.iter, fn.name, state_vars, findings, seen)
                    visit_block(st.body, set(state_vars))
                    visit_block(st.orelse, set(state_vars))
                elif isinstance(st, ast.While):
                    _scan_expr_for_inplace_eps(st.test, fn.name, state_vars, findings, seen)
                    visit_block(st.body, set(state_vars))
                    visit_block(st.orelse, set(state_vars))
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _scan_expr_for_inplace_eps(
                            item.context_expr, fn.name, state_vars, findings, seen
                        )
                    visit_block(st.body, state_vars)
                elif isinstance(st, _TRY_NODES):
                    visit_block(getattr(st, "body", []), set(state_vars))
                    for h in getattr(st, "handlers", []):
                        visit_block(h.body, set(state_vars))
                    visit_block(getattr(st, "orelse", []), set(state_vars))
                    visit_block(getattr(st, "finalbody", []), set(state_vars))
                else:
                    _scan_expr_for_inplace_eps(st, fn.name, state_vars, findings, seen)

        visit_block(fn.body, set())

    return findings


SELF_TEST_POSITIVES = [
    """
import math, torch
def step(self, group, p, bias_correction2):
    state = self.state[p]
    max_v = state["max_exp_avg_var"]
    denom = (max_v.add_(group["eps"]).sqrt() / math.sqrt(bias_correction2)).add_(group["eps"])
    return denom
""",
    """
import torch
def step_direct(state, eps=1e-8):
    denom = torch.sqrt(state["v_hat"].add_(eps))
    return denom
""",
]

SELF_TEST_NEGATIVES = [
    """
import math, torch
def step_fixed_out_of_place(self, group, p, bias_correction2):
    state = self.state[p]
    max_v = state["max_exp_avg_var"]
    denom = (max_v.add(group["eps"]).sqrt() / math.sqrt(bias_correction2)).add_(group["eps"])
    return denom
""",
    """
import math, torch
def step_adam_safe_temp(self, group, p, bias_correction2):
    state = self.state[p]
    exp_avg_sq = state["exp_avg_sq"]
    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group["eps"])
    return denom
""",
    """
import torch
def step_cloned_state(state, eps=1e-8):
    v_tmp = state["v_hat"].clone()
    denom = v_tmp.add_(eps).sqrt()
    return denom
""",
    """
import torch
def step_standalone_grad_update(state, grad, beta1):
    exp_avg = state["exp_avg"]
    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
    return exp_avg
""",
    """
import torch
def step_counter_num_steps(state, num_steps):
    return state["counter"].add_(num_steps).float()
""",
    """
import torch
def step_time_increment(state):
    return state["t"].add_(0.05).clone()
""",
]
