"""Static AST detector for unscoped set_grad_enabled(False) -> set_grad_enabled(True) pairs."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d13_unscoped_set_grad_enabled"
TITLE = "Unscoped set_grad_enabled(False)/(True) Violating Autograd Re-Entrancy"
FAILURE_CLASS = "identity_violation"

_TRY_NODES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
    return None


def _is_set_grad_bool(node: ast.AST, expected: bool) -> bool:
    if not isinstance(node, ast.Call) or _call_name(node) != "set_grad_enabled":
        return False
    if (
        len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value is expected
    ):
        return True
    for kw in node.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and kw.value.value is expected:
            return True
    return False


def _has_is_grad_enabled_call(fn: ast.AST) -> bool:
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Call) and _call_name(cur) == "is_grad_enabled":
            return True
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _extract_single_guarded_call(st: ast.If) -> tuple[str, bool, ast.Call] | None:
    if st.orelse or len(st.body) != 1 or not isinstance(st.body[0], ast.Expr):
        return None
    val = st.body[0].value
    if _is_set_grad_bool(val, False):
        return (ast.unparse(st.test), False, val) if isinstance(val, ast.Call) else None
    if _is_set_grad_bool(val, True):
        return (ast.unparse(st.test), True, val) if isinstance(val, ast.Call) else None
    return None


def _has_main_guard(tree: ast.Module) -> bool:
    for st in tree.body:
        if isinstance(st, ast.If) and isinstance(st.test, ast.Compare):
            left = st.test.left
            if (
                isinstance(left, ast.Name)
                and left.id == "__name__"
                and len(st.test.comparators) == 1
                and isinstance(st.test.comparators[0], ast.Constant)
                and st.test.comparators[0].value == "__main__"
            ):
                return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    has_main_guard = _has_main_guard(tree)
    top_level_mains = {
        id(st)
        for st in tree.body
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == "main"
    }

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if has_main_guard and id(fn) in top_level_mains:
            continue
        if _has_is_grad_enabled_call(fn):
            continue

        def scan_block(
            stmts: list[ast.stmt],
            inherited_false: tuple[int, str | None] | None = None,
        ) -> tuple[int, str | None] | None:
            false_seen = inherited_false
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue

                if isinstance(st, ast.Expr):
                    if _is_set_grad_bool(st.value, False):
                        false_seen = (st.value.lineno, None)
                    elif _is_set_grad_bool(st.value, True) and false_seen is not None:
                        key = (st.value.lineno, st.value.col_offset)
                        if key not in seen:
                            seen.add(key)
                            findings.append(
                                {
                                    "line": st.value.lineno,
                                    "col": st.value.col_offset,
                                    "symbol": fn.name,
                                    "confidence": "high",
                                    "message": (
                                        f"Unconditional set_grad_enabled(True) after set_grad_enabled(False) "
                                        f"at line {false_seen[0]} silently re-enables autograd inside enclosing "
                                        f"no_grad()/inference_mode() blocks; use 'with torch.no_grad():' or "
                                        f"save/restore torch.is_grad_enabled()."
                                    ),
                                }
                            )
                        false_seen = None
                    continue

                if isinstance(st, ast.If):
                    guarded = _extract_single_guarded_call(st)
                    if guarded is not None:
                        cond_str, flag_val, call_node = guarded
                        if flag_val is False:
                            false_seen = (call_node.lineno, cond_str)
                        elif flag_val is True and false_seen is not None:
                            if false_seen[1] is None or false_seen[1] == cond_str:
                                key = (call_node.lineno, call_node.col_offset)
                                if key not in seen:
                                    seen.add(key)
                                    findings.append(
                                        {
                                            "line": call_node.lineno,
                                            "col": call_node.col_offset,
                                            "symbol": fn.name,
                                            "confidence": "high",
                                            "message": (
                                                f"Guarded set_grad_enabled(True) after set_grad_enabled(False) "
                                                f"at line {false_seen[0]} silently re-enables autograd inside "
                                                f"enclosing no_grad() blocks; use 'with torch.no_grad():' or "
                                                f"save/restore torch.is_grad_enabled()."
                                            ),
                                        }
                                    )
                                false_seen = None
                        continue
                    scan_block(st.body, false_seen)
                    scan_block(st.orelse, false_seen)
                    continue

                if isinstance(st, _TRY_NODES):
                    body_false = scan_block(getattr(st, "body", []), false_seen)
                    for h in getattr(st, "handlers", []):
                        scan_block(h.body, body_false or false_seen)
                    scan_block(getattr(st, "orelse", []), body_false or false_seen)
                    scan_block(getattr(st, "finalbody", []), body_false or false_seen)
                    continue

                if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                    scan_block(st.body, false_seen)
                    scan_block(st.orelse, false_seen)
                    continue

                if isinstance(st, (ast.With, ast.AsyncWith)):
                    scan_block(st.body, false_seen)

            return false_seen

        scan_block(fn.body, None)

    return findings


SELF_TEST_POSITIVES = [
    """
import torch
def focal_loss(x, y, disable_grad=True):
    if disable_grad:
        torch.set_grad_enabled(False)
    w = (1 - torch.sigmoid(x)) ** 2
    if disable_grad:
        torch.set_grad_enabled(True)
    return (x * w).sum()
""",
    """
import torch
def compute_weights(logits):
    torch.set_grad_enabled(False)
    p = torch.softmax(logits, dim=-1)
    torch.set_grad_enabled(True)
    return p * logits
""",
    """
import torch
def risky_finally(x):
    torch.set_grad_enabled(False)
    try:
        y = x * 2
    finally:
        torch.set_grad_enabled(True)
    return y
""",
    """
import torch
def risky_inside_try_finally(x):
    try:
        torch.set_grad_enabled(False)
        y = x * 2
    finally:
        torch.set_grad_enabled(True)
    return y
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch
def focal_loss_safe_context(x, y, disable_grad=True):
    with torch.set_grad_enabled(not disable_grad):
        w = (1 - torch.sigmoid(x)) ** 2
    return (x * w).sum()
""",
    """
import torch
def focal_loss_save_restore(x, y):
    prev = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    try:
        w = (1 - torch.sigmoid(x)) ** 2
    finally:
        torch.set_grad_enabled(prev)
    return (x * w).sum()
""",
    """
import torch
def set_eval_or_train_mode(is_train):
    if is_train:
        torch.set_grad_enabled(True)
    else:
        torch.set_grad_enabled(False)
""",
    """
import torch
def nograd_context(x):
    with torch.no_grad():
        w = (1 - torch.sigmoid(x)) ** 2
    return x * w
""",
    """
import torch
def complementary_if_guards(is_train):
    if not is_train:
        torch.set_grad_enabled(False)
    if is_train:
        torch.set_grad_enabled(True)
""",
]
