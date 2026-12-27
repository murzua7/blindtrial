"""Detector: Inverted Boolean Mask Guard Around argmin/argmax."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d08_boolean_argmin_guard_inversion"
TITLE = "Inverted Boolean Mask Guard Around argmin/argmax"
FAILURE_CLASS = "formula_or_lag"

_BOOL_ARRAY_FUNCS = frozenset(
    {
        "isnan",
        "isfinite",
        "isinf",
        "isposinf",
        "isneginf",
        "isclose",
        "isin",
        "logical_and",
        "logical_or",
        "logical_not",
        "logical_xor",
        "equal",
        "not_equal",
        "less",
        "less_equal",
        "greater",
        "greater_equal",
    }
)

_ARRAY_MODS = frozenset({"np", "numpy", "jnp", "torch", "cp", "cupy"})
_TRY_TYPES = (ast.Try, getattr(ast, "TryStar", ast.Try))


def _is_bool_dtype_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id in ("bool", "bool_"):
        return True
    if isinstance(node, ast.Attribute) and node.attr in ("bool", "bool_", "bool8"):
        return True
    if isinstance(node, ast.Constant) and node.value == "bool":
        return True
    return False


def _is_bool_expr(node: ast.AST, bool_vars: set[str]) -> bool:
    if isinstance(node, ast.Compare):
        return True
    if isinstance(node, ast.Name) and node.id in bool_vars:
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
        return _is_bool_expr(node.operand, bool_vars)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        return _is_bool_expr(node.left, bool_vars) and _is_bool_expr(node.right, bool_vars)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        attr = node.func.attr
        if attr in _BOOL_ARRAY_FUNCS:
            return True
        if attr == "bool" and not node.args:
            return True
        if attr == "astype" and node.args and _is_bool_dtype_node(node.args[0]):
            return True
        for kw in node.keywords:
            if kw.arg == "dtype" and _is_bool_dtype_node(kw.value):
                return True
    return False


def _has_non_none_axis_kw(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg in ("axis", "dim") and not (
            isinstance(kw.value, ast.Constant) and kw.value.value is None
        ):
            return True
    return False


def _extract_any_all_guard(test: ast.AST) -> tuple[str, str] | None:
    negated_outer = False
    cur = test
    if isinstance(cur, ast.UnaryOp) and isinstance(cur.op, ast.Not):
        negated_outer = True
        cur = cur.operand

    if not isinstance(cur, ast.Call):
        return None

    if _has_non_none_axis_kw(cur):
        return None

    func_name = None
    arg = None
    if isinstance(cur.func, ast.Name) and cur.func.id in ("any", "all") and len(cur.args) == 1:
        func_name = cur.func.id
        arg = cur.args[0]
    elif isinstance(cur.func, ast.Attribute) and cur.func.attr in ("any", "all"):
        if (
            isinstance(cur.func.value, ast.Name)
            and cur.func.value.id in _ARRAY_MODS
            and len(cur.args) == 1
        ):
            func_name = cur.func.attr
            arg = cur.args[0]
        elif len(cur.args) == 0:
            func_name = cur.func.attr
            arg = cur.func.value

    if func_name is None or arg is None:
        return None

    negated_inner = False
    if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.Invert):
        negated_inner = True
        arg = arg.operand
    elif (
        isinstance(arg, ast.Call)
        and isinstance(arg.func, ast.Attribute)
        and arg.func.attr == "logical_not"
        and len(arg.args) == 1
    ):
        negated_inner = True
        arg = arg.args[0]

    if not isinstance(arg, ast.Name):
        return None

    var = arg.id
    if func_name == "any":
        if not negated_outer and not negated_inner:
            return ("exists_true", var)
        if not negated_outer and negated_inner:
            return ("exists_false", var)
        if negated_outer and not negated_inner:
            return ("all_false", var)
        return ("all_true", var)
    if not negated_outer and not negated_inner:
        return ("all_true", var)
    if not negated_outer and negated_inner:
        return ("all_false", var)
    if negated_outer and not negated_inner:
        return ("exists_false", var)
    return ("exists_true", var)


def _assigns_var(stmt: ast.stmt, target_var: str) -> bool:
    if isinstance(stmt, ast.Assign):
        for tgt in stmt.targets:
            for sub in ast.walk(tgt):
                if isinstance(sub, ast.Name) and sub.id == target_var:
                    return True
    elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
        if isinstance(stmt.target, ast.Name) and stmt.target.id == target_var:
            return True
    return False


def _find_argext_calls(stmts: list[ast.stmt], target_var: str) -> list[tuple[ast.Call, str]]:
    out: list[tuple[ast.Call, str]] = []
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(st, ast.If):
            sub_guard = _extract_any_all_guard(st.test)
            if sub_guard is not None and sub_guard[1] == target_var:
                break
        if _assigns_var(st, target_var):
            break
        for sub in ast.walk(st):
            if not isinstance(sub, ast.Call):
                continue
            if _has_non_none_axis_kw(sub):
                continue
            kind = None
            arg = None
            if isinstance(sub.func, ast.Attribute) and sub.func.attr in ("argmin", "argmax"):
                if (
                    isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id in _ARRAY_MODS
                    and len(sub.args) >= 1
                ):
                    if len(sub.args) >= 2 and not (
                        isinstance(sub.args[1], ast.Constant) and sub.args[1].value is None
                    ):
                        continue
                    kind = sub.func.attr
                    arg = sub.args[0]
                elif len(sub.args) == 0:
                    kind = sub.func.attr
                    arg = sub.func.value
            if kind is not None and isinstance(arg, ast.Name) and arg.id == target_var:
                out.append((sub, kind))
    return out


def _always_exits(stmts: list[ast.stmt]) -> bool:
    return bool(stmts) and isinstance(stmts[-1], (ast.Return, ast.Raise, ast.Break, ast.Continue))


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def _emit(node: ast.AST, sym: str, msg: str) -> None:
        key = (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
        if key not in seen:
            seen.add(key)
            findings.append(
                {
                    "line": key[0],
                    "col": key[1],
                    "symbol": sym,
                    "confidence": "high",
                    "message": msg,
                }
            )

    def _scan_block(stmts: list[ast.stmt], bool_vars: set[str], sym: str) -> None:
        local_bools = set(bool_vars)
        for idx, st in enumerate(stmts):
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
            ):
                name = st.targets[0].id
                if _is_bool_expr(st.value, local_bools):
                    local_bools.add(name)
                else:
                    local_bools.discard(name)
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                name = st.target.id
                if (st.value is not None and _is_bool_expr(st.value, local_bools)) or (
                    st.annotation is not None and "bool" in ast.dump(st.annotation).lower()
                ):
                    local_bools.add(name)
                else:
                    local_bools.discard(name)

            if isinstance(st, ast.If):
                guard = _extract_any_all_guard(st.test)
                if guard is not None:
                    gkind, gvar = guard
                    if gvar in local_bools:
                        for _, ext in _find_argext_calls(st.body, gvar):
                            if ext == "argmin" and gkind in ("exists_true", "all_true"):
                                _emit(
                                    st,
                                    sym,
                                    f"Inverted boolean-mask guard: `argmin({gvar})` searches for the first False "
                                    f"entry, but is guarded by `{gkind}` instead of `any(~{gvar})` / `not all({gvar})`.",
                                )
                            elif ext == "argmax" and gkind in ("exists_false", "all_false"):
                                _emit(
                                    st,
                                    sym,
                                    f"Inverted boolean-mask guard: `argmax({gvar})` searches for the first True "
                                    f"entry, but is guarded by `{gkind}` instead of `any({gvar})`.",
                                )
                        if _always_exits(st.body) and not st.orelse:
                            rest = stmts[idx + 1 :]
                            for _, ext in _find_argext_calls(rest, gvar):
                                if ext == "argmin" and gkind == "all_false":
                                    _emit(
                                        st,
                                        sym,
                                        f"Inverted early-exit guard: checking `not any({gvar})` before `argmin({gvar})` "
                                        f"falls through when `{gvar}` is all-True (returning 0) instead of checking `all({gvar})`.",
                                    )
                                elif ext == "argmax" and gkind == "all_true":
                                    _emit(
                                        st,
                                        sym,
                                        f"Inverted early-exit guard: checking `all({gvar})` before `argmax({gvar})` "
                                        f"falls through when `{gvar}` is all-False instead of checking `not any({gvar})`.",
                                    )
                _scan_block(st.body, local_bools, sym)
                _scan_block(st.orelse, local_bools, sym)
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                _scan_block(st.body, local_bools, sym)
                _scan_block(st.orelse, local_bools, sym)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                _scan_block(st.body, local_bools, sym)
            elif isinstance(st, _TRY_TYPES):
                _scan_block(st.body, local_bools, sym)
                for h in st.handlers:
                    _scan_block(h.body, local_bools, sym)
                _scan_block(st.orelse, local_bools, sym)
                _scan_block(st.finalbody, local_bools, sym)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            init_bools: set[str] = set()
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                if arg.annotation is not None and "bool" in ast.dump(arg.annotation).lower():
                    init_bools.add(arg.arg)
            try:
                _scan_block(node.body, init_bools, node.name)
            except RecursionError:
                pass

    findings.sort(key=lambda d: (d["line"], d["col"]))
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np

def cutoff_window(taus, c):
    m = np.arange(len(taus)) < c * taus
    if np.any(m):
        return np.argmin(m)
    return len(taus) - 1
""",
    """
import numpy as np

def first_valid_index(x):
    ok = np.isfinite(x)
    if np.any(~ok):
        return np.argmax(ok)
    return -1
""",
    """
import numpy as np

def first_below_threshold(vals, thresh):
    above = vals >= thresh
    if not np.any(above):
        return len(vals) - 1
    return int(np.argmin(above))
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

def cutoff_window_fixed(taus, c):
    m = np.arange(len(taus)) < c * taus
    if np.any(~m):
        return np.argmin(m)
    return len(taus) - 1
""",
    """
import numpy as np

def first_true_index(x, thresh):
    m = x > thresh
    if np.any(m):
        return np.argmax(m)
    return -1
""",
    """
import numpy as np

def min_nonzero_numeric(scores):
    if np.any(scores):
        return np.argmin(scores)
    return 0
""",
    """
import numpy as np

def first_false_with_not_all(x, thresh):
    m = x < thresh
    if not np.all(m):
        return int(m.argmin())
    return len(x)
""",
    """
import numpy as np

def dual_guarded_argmin(vals, thresh):
    above = vals >= thresh
    if not np.any(above):
        return -1
    if np.all(above):
        return len(vals)
    return int(np.argmin(above))
""",
]
