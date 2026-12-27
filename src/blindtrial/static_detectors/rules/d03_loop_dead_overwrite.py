"""Detector d03_loop_dead_overwrite: pure-computation loop dead overwrite (unindented accumulator)."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID: str = "d03_loop_dead_overwrite"
TITLE: str = "Pure-Computation Loop Dead Overwrite (Unindented Accumulator)"
FAILURE_CLASS: str = "formula_or_lag"

_DEFAULT_PURE_MODULES = frozenset(
    {
        "math",
        "cmath",
        "np",
        "numpy",
        "jnp",
        "jax",
        "torch",
        "tf",
        "scipy",
        "sp",
    }
)

_TRIVIAL_CAST_FUNCS = frozenset({"float", "int", "complex", "bool", "len"})

_PURE_FUNCS = frozenset(
    {
        "abs",
        "min",
        "max",
        "pow",
        "round",
        "float",
        "int",
        "complex",
        "bool",
        "len",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "exp",
        "expm1",
        "exp2",
        "log",
        "log1p",
        "log2",
        "log10",
        "sqrt",
        "cbrt",
        "square",
        "power",
        "floor",
        "ceil",
        "trunc",
        "fabs",
        "hypot",
        "erf",
        "erfc",
        "gamma",
        "lgamma",
        "sign",
        "clip",
        "where",
        "maximum",
        "minimum",
        "sum",
        "mean",
        "prod",
        "dot",
        "matmul",
        "arcsin",
        "arccos",
        "arctan",
        "arctan2",
        "deg2rad",
        "rad2deg",
        "radians",
        "degrees",
        "conj",
        "real",
        "imag",
        "angle",
        "sinc",
        "copysign",
        "fmod",
        "remainder",
        "ldexp",
        "frexp",
        "modf",
        "isnan",
        "isinf",
        "isfinite",
        "reciprocal",
        "neg",
        "negative",
        "positive",
    }
)

_TRY_TYPES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def _collect_math_aliases(tree: ast.AST) -> tuple[set[str], set[str]]:
    pure_mods = set(_DEFAULT_PURE_MODULES)
    pure_fns = set(_PURE_FUNCS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _DEFAULT_PURE_MODULES:
                    pure_mods.add(alias.asname or root)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in _DEFAULT_PURE_MODULES:
                for alias in node.names:
                    if alias.name in _PURE_FUNCS:
                        pure_fns.add(alias.asname or alias.name)
    return pure_mods, pure_fns


def _is_pure_call(call: ast.Call, pure_mods: set[str], pure_fns: set[str]) -> bool:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id in pure_fns
    if isinstance(fn, ast.Attribute) and fn.attr in _PURE_FUNCS:
        base: ast.AST = fn.value
        while isinstance(base, ast.Attribute):
            base = base.value
        if isinstance(base, ast.Name) and base.id in pure_mods:
            return True
    return False


def _is_pure_expr(node: ast.AST, pure_mods: set[str], pure_fns: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)):
            return False
        if isinstance(sub, ast.Call) and not _is_pure_call(sub, pure_mods, pure_fns):
            return False
    return True


def _has_nontrivial_computation(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, (ast.BinOp, ast.UnaryOp)):
            return True
        if isinstance(sub, ast.Call):
            fn = sub.func
            cname = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if cname not in _TRIVIAL_CAST_FUNCS:
                return True
    return False


def _loaded_names_no_nested(node: ast.AST) -> set[str]:
    names: set[str] = set()
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Load):
            names.add(cur.id)
        for child in ast.iter_child_nodes(cur):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stack.append(child)
    return names


def _target_names(target: ast.AST) -> list[str] | None:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            sub = _target_names(elt)
            if sub is None:
                return None
            out.extend(sub)
        return out
    return None


def _is_nontrivial_iterable(node: ast.AST) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == "range":
            if len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
                if (
                    isinstance(node.args[0].value, int)
                    and not isinstance(node.args[0].value, bool)
                    and node.args[0].value <= 1
                ):
                    return False
            return True
        if node.func.id in ("enumerate", "zip"):
            return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts) >= 2
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        return True
    return False


def _consumed_before_overwrite(
    candidates: set[str], after_stmts: list[ast.stmt]
) -> tuple[set[str], set[str]]:
    live = set(candidates)
    consumed_all: set[str] = set()
    consumed_immediate: set[str] = set()
    for pos, st in enumerate(after_stmts):
        if not live:
            break
        if isinstance(st, ast.Assign):
            reads = _loaded_names_no_nested(st.value)
            hit = live & reads
            consumed_all |= hit
            if pos < 3:
                consumed_immediate |= hit
            for tgt in st.targets:
                tn = _target_names(tgt)
                if tn is not None:
                    live -= set(tn)
        elif isinstance(st, ast.AnnAssign):
            if st.value is not None:
                reads = _loaded_names_no_nested(st.value)
                hit = live & reads
                consumed_all |= hit
                if pos < 3:
                    consumed_immediate |= hit
                tn = _target_names(st.target)
                if tn is not None:
                    live -= set(tn)
        else:
            reads = _loaded_names_no_nested(st)
            hit = live & reads
            consumed_all |= hit
            if pos < 3:
                consumed_immediate |= hit
    return consumed_all, consumed_immediate


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    pure_mods, pure_fns = _collect_math_aliases(tree)
    findings: list[dict[str, Any]] = []

    def walk_block(stmts: list[ast.stmt], symbol: str) -> None:
        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk_block(stmt.body, stmt.name)
                continue
            if isinstance(stmt, ast.ClassDef):
                walk_block(stmt.body, stmt.name)
                continue

            if isinstance(stmt, ast.For):
                if not stmt.orelse and _is_nontrivial_iterable(stmt.iter):
                    loop_vars = _target_names(stmt.target)
                    if loop_vars and any(v != "_" for v in loop_vars):
                        loop_var_set = {v for v in loop_vars if v != "_"}
                        iter_reads = _loaded_names_no_nested(stmt.iter)
                        all_simple = True
                        written_so_far: set[str] = set()
                        all_assigned: set[str] = set()
                        pre_write_reads: set[str] = set()
                        uses_loop_var = False
                        has_math = False

                        for bstmt in stmt.body:
                            if isinstance(bstmt, ast.Assign):
                                if not _is_pure_expr(bstmt.value, pure_mods, pure_fns):
                                    all_simple = False
                                    break
                                reads = _loaded_names_no_nested(bstmt.value)
                                if reads & loop_var_set:
                                    uses_loop_var = True
                                if _has_nontrivial_computation(bstmt.value):
                                    has_math = True
                                pre_write_reads |= reads - written_so_far
                                tnames: list[str] = []
                                for tgt in bstmt.targets:
                                    tn = _target_names(tgt)
                                    if tn is None:
                                        all_simple = False
                                        break
                                    tnames.extend(tn)
                                if not all_simple:
                                    break
                                written_so_far.update(tnames)
                                all_assigned.update(tnames)
                            elif isinstance(bstmt, ast.AnnAssign) and bstmt.value is not None:
                                if not _is_pure_expr(bstmt.value, pure_mods, pure_fns):
                                    all_simple = False
                                    break
                                reads = _loaded_names_no_nested(bstmt.value)
                                if reads & loop_var_set:
                                    uses_loop_var = True
                                if _has_nontrivial_computation(bstmt.value):
                                    has_math = True
                                pre_write_reads |= reads - written_so_far
                                tn = _target_names(bstmt.target)
                                if tn is None:
                                    all_simple = False
                                    break
                                written_so_far.update(tn)
                                all_assigned.update(tn)
                            else:
                                all_simple = False
                                break

                        no_loop_carried_dep = not (pre_write_reads & all_assigned)
                        no_iter_clobber = not (iter_reads & all_assigned)
                        if (
                            all_simple
                            and all_assigned
                            and uses_loop_var
                            and has_math
                            and no_loop_carried_dep
                            and no_iter_clobber
                        ):
                            consumed_set, immediate_set = _consumed_before_overwrite(
                                all_assigned - {"_"}, stmts[idx + 1 :]
                            )
                            consumed = sorted(consumed_set)
                            if consumed:
                                conf = "high" if immediate_set else "medium"
                                findings.append(
                                    {
                                        "line": stmt.lineno,
                                        "col": stmt.col_offset,
                                        "symbol": symbol,
                                        "confidence": conf,
                                        "message": (
                                            f"Loop body purely overwrites local variable(s) "
                                            f"{', '.join(consumed)} on every iteration with no "
                                            f"accumulation or loop-carried state, then consumes "
                                            f"only the final iteration's value after the loop "
                                            f"(possible unindented accumulator)."
                                        ),
                                    }
                                )

                walk_block(stmt.body, symbol)
                walk_block(stmt.orelse, symbol)
                continue

            if isinstance(stmt, _TRY_TYPES):
                walk_block(stmt.body, symbol)
                for handler in stmt.handlers:
                    walk_block(handler.body, symbol)
                walk_block(stmt.orelse, symbol)
                walk_block(stmt.finalbody, symbol)
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    walk_block(case.body, symbol)
            else:
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(stmt, attr, None)
                    if isinstance(sub, list):
                        walk_block(sub, symbol)

    walk_block(tree.body, "<module>")
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
import math
def quad_integral(nodes, weights, asr, hk, hs):
    total = 0.0
    for i in range(len(nodes)):
        for sgn in [-1, 1]:
            sn = math.sin(asr * (sgn * nodes[i] + 1.0) / 2.0)
        total = total + weights[i] * math.exp((sn * hk - hs) / (1.0 - sn * sn))
    return total
""",
    """
import numpy as np
def symmetric_sum(xs, scale):
    acc = 0.0
    for sign in (-1.0, 1.0):
        term = np.exp(-0.5 * (sign * xs * scale) ** 2)
    acc += term
    return acc
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
import math
def quad_integral_fixed(nodes, weights, asr, hk, hs):
    total = 0.0
    for i in range(len(nodes)):
        for sgn in [-1, 1]:
            sn = math.sin(asr * (sgn * nodes[i] + 1.0) / 2.0)
            total = total + weights[i] * math.exp((sn * hk - hs) / (1.0 - sn * sn))
    return total
""",
    """
import math
def fixed_point_iter(x0, n_steps):
    x = x0
    for k in range(n_steps):
        x = math.cos(x + 0.01 * k)
    return x
""",
    """
def last_element(items):
    last = None
    for item in items:
        last = item
    return last
""",
    """
import numpy as np
def fill_grid(n, h):
    out = np.zeros(n)
    for i in range(n):
        val = np.sin(i * h)
        out[i] = val
    return out
""",
    """
def drain_last_float(stream):
    last = 0.0
    for item in stream:
        last = float(item)
    return last
""",
]
