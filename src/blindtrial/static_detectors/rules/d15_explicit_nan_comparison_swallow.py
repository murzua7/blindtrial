"""Zero-token static detector for explicit NaN swallowed by ordered comparisons."""

import ast
from typing import Any

DETECTOR_ID = "d15_explicit_nan_comparison_swallow"
TITLE = (
    "Explicitly assigned NaN flows unguarded into ordered comparison reduction or finite fallback"
)
FAILURE_CLASS = "null_survival"

_NAN_MODS = frozenset({"np", "numpy", "math", "jnp", "torch", "cp", "cupy", "xp"})
_NAN_ATTRS = frozenset({"nan", "NAN", "NaN"})
_NAN_GUARD_FUNCS = frozenset(
    {
        "isnan",
        "isfinite",
        "isna",
        "isnull",
        "is_nan",
        "is_finite",
        "notna",
        "notnull",
    }
)
_POS_FINITE_GUARD_FUNCS = frozenset({"isfinite", "is_finite", "notna", "notnull"})
_REDUCTION_METHODS = frozenset({"sum", "mean"})
_REDUCTION_FUNCS = frozenset({"sum", "mean", "nansum", "nanmean", "count_nonzero"})
_ORDERED_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def _collect_nan_imports(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in ("math", "numpy", "torch", "jax", "cupy"):
                for alias in node.names:
                    if alias.name in _NAN_ATTRS:
                        names.add(alias.asname or alias.name)
    return names


def _is_nan_expr(node: ast.AST, imported_nans: set[str]) -> bool:
    if isinstance(node, ast.Attribute) and node.attr in _NAN_ATTRS:
        if isinstance(node.value, ast.Name) and node.value.id in _NAN_MODS:
            return True
    if isinstance(node, ast.Name) and node.id in imported_nans:
        return True
    if isinstance(node, ast.Call):
        fn_name = ""
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        if fn_name in ("float", "Decimal") and len(node.args) == 1:
            arg = node.args[0]
            if (
                isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and arg.value.strip().lower() == "nan"
            ):
                return True
    if isinstance(node, ast.IfExp):
        return _is_nan_expr(node.body, imported_nans) or _is_nan_expr(node.orelse, imported_nans)
    return False


def _var_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return f"self.{node.attr}"
    return None


def _call_leaf(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _extract_nan_guard(test: ast.AST) -> tuple[set[str], set[str]]:
    finite_if_true: set[str] = set()
    finite_if_false: set[str] = set()

    def parse_atom(expr: ast.AST, negated: bool) -> None:
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.Not, ast.Invert)):
            parse_atom(expr.operand, not negated)
            return
        if isinstance(expr, ast.Call):
            leaf = _call_leaf(expr)
            if leaf == "logical_not" and expr.args:
                parse_atom(expr.args[0], not negated)
                return
            if leaf in _NAN_GUARD_FUNCS and expr.args:
                k = _var_key(expr.args[0])
                if k:
                    is_pos_finite = leaf in _POS_FINITE_GUARD_FUNCS
                    if is_pos_finite ^ negated:
                        finite_if_true.add(k)
                    else:
                        finite_if_false.add(k)
        elif isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
            lk = _var_key(expr.left)
            rk = _var_key(expr.comparators[0])
            if lk and lk == rk:
                if isinstance(expr.ops[0], ast.Eq):
                    (finite_if_false if negated else finite_if_true).add(lk)
                elif isinstance(expr.ops[0], ast.NotEq):
                    (finite_if_true if negated else finite_if_false).add(lk)

    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        for val in test.values:
            ft, _ = _extract_nan_guard(val)
            finite_if_true.update(ft)
        return finite_if_true, finite_if_false
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        for val in test.values:
            _, ff = _extract_nan_guard(val)
            finite_if_false.update(ff)
        return finite_if_true, finite_if_false
    if isinstance(test, ast.BinOp) and isinstance(test.op, ast.BitAnd):
        ft_l, _ = _extract_nan_guard(test.left)
        ft_r, _ = _extract_nan_guard(test.right)
        finite_if_true.update(ft_l | ft_r)
        return finite_if_true, finite_if_false
    if isinstance(test, ast.BinOp) and isinstance(test.op, ast.BitOr):
        _, ff_l = _extract_nan_guard(test.left)
        _, ff_r = _extract_nan_guard(test.right)
        finite_if_false.update(ff_l | ff_r)
        return finite_if_true, finite_if_false

    parse_atom(test, False)
    return finite_if_true, finite_if_false


def _compare_uses_nan_var(
    cmp_node: ast.Compare, maybe_nan: dict[str, int]
) -> tuple[str, int] | None:
    if not any(isinstance(op, _ORDERED_OPS) for op in cmp_node.ops):
        return None
    operands = [cmp_node.left] + list(cmp_node.comparators)
    for opnd in operands:
        k = _var_key(opnd)
        if k and k in maybe_nan:
            return k, maybe_nan[k]
    return None


def _is_finite_constant(node: ast.AST, imported_nans: set[str]) -> bool:
    if _is_nan_expr(node, imported_nans):
        return False
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_finite_constant(node.operand, imported_nans)
    return False


def _analyze_function(fn: ast.AST, imported_nans: set[str]) -> list[dict[str, Any]]:
    assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
    findings: list[dict[str, Any]] = []
    reported_lines: set[int] = set()
    trystar_cls = getattr(ast, "TryStar", None)
    match_cls = getattr(ast, "Match", None)

    def check_expr_sinks(
        expr: ast.AST,
        maybe_nan: dict[str, int],
        cmp_mask_vars: dict[str, tuple[str, int]],
    ) -> None:
        if not maybe_nan and not cmp_mask_vars:
            return
        if isinstance(expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return

        if isinstance(expr, ast.IfExp):
            check_expr_sinks(expr.test, maybe_nan, cmp_mask_vars)
            if isinstance(expr.test, ast.Compare):
                hit = _compare_uses_nan_var(expr.test, maybe_nan)
                if (
                    hit
                    and _is_finite_constant(expr.orelse, imported_nans)
                    and expr.lineno not in reported_lines
                ):
                    reported_lines.add(expr.lineno)
                    findings.append(
                        {
                            "line": expr.lineno,
                            "col": expr.col_offset,
                            "symbol": fn.name,
                            "confidence": "high",
                            "message": (
                                f"Variable '{hit[0]}' can be NaN (assigned NaN at line {hit[1]}) and "
                                f"is tested in an ordered comparison ternary whose else-branch returns "
                                f"a finite constant; NaN silently falls through to the finite fallback."
                            ),
                        }
                    )
            fin_t, fin_f = _extract_nan_guard(expr.test)
            body_nan = {k: v for k, v in maybe_nan.items() if k not in fin_t}
            else_nan = {k: v for k, v in maybe_nan.items() if k not in fin_f}
            check_expr_sinks(expr.body, body_nan, cmp_mask_vars)
            check_expr_sinks(expr.orelse, else_nan, cmp_mask_vars)
            return

        if isinstance(expr, ast.BoolOp):
            cur = dict(maybe_nan)
            is_and = isinstance(expr.op, ast.And)
            for val in expr.values:
                check_expr_sinks(val, cur, cmp_mask_vars)
                ft, ff = _extract_nan_guard(val)
                drop = ft if is_and else ff
                if drop:
                    cur = {k: v for k, v in cur.items() if k not in drop}
            return

        if isinstance(expr, ast.Call):
            leaf = _call_leaf(expr)
            if leaf in ("where", "select") and len(expr.args) >= 3:
                check_expr_sinks(expr.args[0], maybe_nan, cmp_mask_vars)
                fin_t, fin_f = _extract_nan_guard(expr.args[0])
                t_nan = {k: v for k, v in maybe_nan.items() if k not in fin_t}
                f_nan = {k: v for k, v in maybe_nan.items() if k not in fin_f}
                check_expr_sinks(expr.args[1], t_nan, cmp_mask_vars)
                check_expr_sinks(expr.args[2], f_nan, cmp_mask_vars)
                for extra in expr.args[3:]:
                    check_expr_sinks(extra, maybe_nan, cmp_mask_vars)
                for kw in expr.keywords:
                    check_expr_sinks(kw.value, maybe_nan, cmp_mask_vars)
                return

            hit = None
            via_method = False
            if isinstance(expr.func, ast.Attribute) and leaf in _REDUCTION_METHODS:
                recv = expr.func.value
                if isinstance(recv, ast.Compare):
                    hit = _compare_uses_nan_var(recv, maybe_nan)
                    via_method = hit is not None
                elif isinstance(recv, ast.Name) and recv.id in cmp_mask_vars:
                    vk, vline = cmp_mask_vars[recv.id]
                    if vk in maybe_nan:
                        hit = (vk, vline)
                        via_method = True
            if hit is None and leaf in _REDUCTION_FUNCS and expr.args:
                arg0 = expr.args[0]
                if isinstance(arg0, ast.Compare):
                    hit = _compare_uses_nan_var(arg0, maybe_nan)
                elif isinstance(arg0, ast.Name) and arg0.id in cmp_mask_vars:
                    vk, vline = cmp_mask_vars[arg0.id]
                    if vk in maybe_nan:
                        hit = (vk, vline)
            if hit and expr.lineno not in reported_lines:
                reported_lines.add(expr.lineno)
                op_desc = f"'.{leaf}()'" if via_method else f"'{leaf}(...)'"
                findings.append(
                    {
                        "line": expr.lineno,
                        "col": expr.col_offset,
                        "symbol": fn.name,
                        "confidence": "high",
                        "message": (
                            f"Variable '{hit[0]}' can be NaN (assigned NaN at line {hit[1]}) "
                            f"and enters an ordered comparison reduced by {op_desc} without "
                            f"an isnan/isfinite guard; IEEE-754 NaN comparisons always evaluate "
                            f"to False, silently collapsing the reduction to 0."
                        ),
                    }
                )

        for child in ast.iter_child_nodes(expr):
            check_expr_sinks(child, maybe_nan, cmp_mask_vars)

    def walk_block(
        stmts: list[ast.stmt],
        maybe_nan: dict[str, int],
        cmp_mask_vars: dict[str, tuple[str, int]],
    ) -> tuple[dict[str, int], bool]:
        cur_nan = dict(maybe_nan)
        cur_masks = dict(cmp_mask_vars)
        exited = False
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    check_expr_sinks(stmt.value, cur_nan, cur_masks)
                exited = True
                break
            if isinstance(stmt, ast.Assign):
                check_expr_sinks(stmt.value, cur_nan, cur_masks)
                val_nan = _is_nan_expr(stmt.value, imported_nans)
                rhs_key = _var_key(stmt.value)
                rhs_cmp = (
                    _compare_uses_nan_var(stmt.value, cur_nan)
                    if isinstance(stmt.value, ast.Compare)
                    else None
                )
                for tgt in stmt.targets:
                    tk = _var_key(tgt)
                    if tk is None:
                        continue
                    if val_nan:
                        cur_nan[tk] = stmt.lineno
                        cur_masks.pop(tk, None)
                    elif rhs_key and rhs_key in cur_nan:
                        cur_nan[tk] = cur_nan[rhs_key]
                        cur_masks.pop(tk, None)
                    else:
                        cur_nan.pop(tk, None)
                        if rhs_cmp and isinstance(tgt, ast.Name):
                            cur_masks[tgt.id] = rhs_cmp
                        else:
                            cur_masks.pop(tk, None)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    check_expr_sinks(stmt.value, cur_nan, cur_masks)
                    tk = _var_key(stmt.target)
                    if tk:
                        if _is_nan_expr(stmt.value, imported_nans):
                            cur_nan[tk] = stmt.lineno
                        else:
                            cur_nan.pop(tk, None)
            elif isinstance(stmt, ast.Expr):
                check_expr_sinks(stmt.value, cur_nan, cur_masks)
            elif isinstance(stmt, ast.If):
                check_expr_sinks(stmt.test, cur_nan, cur_masks)
                fin_t, fin_f = _extract_nan_guard(stmt.test)
                body_in = {k: v for k, v in cur_nan.items() if k not in fin_t}
                else_in = {k: v for k, v in cur_nan.items() if k not in fin_f}
                body_out, body_ex = walk_block(stmt.body, body_in, cur_masks)
                if stmt.orelse:
                    else_out, else_ex = walk_block(stmt.orelse, else_in, cur_masks)
                else:
                    else_out, else_ex = else_in, False
                if body_ex and else_ex:
                    exited = True
                    break
                merged: dict[str, int] = {}
                if not body_ex:
                    merged.update(body_out)
                if not else_ex:
                    for k, v in else_out.items():
                        merged.setdefault(k, v)
                cur_nan = merged
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                if isinstance(stmt, ast.While):
                    check_expr_sinks(stmt.test, cur_nan, cur_masks)
                body_out, _ = walk_block(stmt.body, cur_nan, cur_masks)
                for k, v in body_out.items():
                    cur_nan.setdefault(k, v)
                if stmt.orelse:
                    walk_block(stmt.orelse, cur_nan, cur_masks)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                cur_nan, exited = walk_block(stmt.body, cur_nan, cur_masks)
                if exited:
                    break
            elif isinstance(stmt, ast.Try) or (
                trystar_cls is not None and isinstance(stmt, trystar_cls)
            ):
                pre_nan = dict(cur_nan)
                body_out, body_ex = walk_block(stmt.body, cur_nan, cur_masks)
                merged_try: dict[str, int] = {}
                if not body_ex:
                    merged_try.update(body_out)
                all_exited = body_ex
                for h in stmt.handlers:
                    h_out, h_ex = walk_block(h.body, pre_nan, cur_masks)
                    if not h_ex:
                        all_exited = False
                        for k, v in h_out.items():
                            merged_try.setdefault(k, v)
                if stmt.orelse and not body_ex:
                    or_out, or_ex = walk_block(stmt.orelse, body_out, cur_masks)
                    if not or_ex:
                        for k, v in or_out.items():
                            merged_try.setdefault(k, v)
                cur_nan = merged_try
                if stmt.finalbody:
                    cur_nan, fin_ex = walk_block(stmt.finalbody, cur_nan, cur_masks)
                    if fin_ex:
                        exited = True
                        break
                if all_exited and stmt.handlers:
                    exited = True
                    break
            elif match_cls is not None and isinstance(stmt, match_cls):
                check_expr_sinks(stmt.subject, cur_nan, cur_masks)
                merged_m: dict[str, int] = dict(cur_nan)
                for case in stmt.cases:
                    c_out, c_ex = walk_block(case.body, cur_nan, cur_masks)
                    if not c_ex:
                        for k, v in c_out.items():
                            merged_m.setdefault(k, v)
                cur_nan = merged_m
        return cur_nan, exited

    walk_block(fn.body, {}, {})
    return findings


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []
    imported_nans = _collect_nan_imports(tree)
    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            findings.extend(_analyze_function(node, imported_nans))
    findings.sort(key=lambda d: (int(d["line"]), int(d["col"])))
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np

def perm_pvalue(obs_num, obs_den, sim_stats):
    if obs_den == 0:
        stat = np.nan
    else:
        stat = obs_num / obs_den
    larger = (sim_stats >= stat).sum()
    return (larger + 1) / (len(sim_stats) + 1)
""",
    """
import math

def edge_cost(raw_score, valid):
    weight = raw_score if valid else math.nan
    cost = -weight if weight < 0 else 0
    return cost
""",
    """
import numpy as np

def tail_prob(x, denom, null_dist):
    if denom == 0:
        val = float("nan")
    else:
        val = x / denom
    exceed = null_dist >= val
    return np.mean(exceed)
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

def perm_pvalue_guarded(obs_num, obs_den, sim_stats):
    if obs_den == 0:
        stat = np.nan
    else:
        stat = obs_num / obs_den
    if np.isnan(stat):
        return np.nan
    larger = (sim_stats >= stat).sum()
    return (larger + 1) / (len(sim_stats) + 1)
""",
    """
import numpy as np

def perm_pvalue_in_else(obs_num, obs_den, sim_stats):
    if obs_den == 0:
        stat = np.nan
        return stat
    else:
        stat = obs_num / obs_den
        larger = (sim_stats >= stat).sum()
        return (larger + 1) / (len(sim_stats) + 1)
""",
    """
import numpy as np

def perm_pvalue_isfinite(obs_num, obs_den, sim_stats):
    stat = np.nan
    if obs_den > 0:
        stat = obs_num / obs_den
    if np.isfinite(stat):
        return ((sim_stats >= stat).sum() + 1) / (len(sim_stats) + 1)
    return np.nan
""",
    """
import numpy as np

def edge_cost_guarded(raw_score, valid):
    if not valid:
        weight = np.nan
    else:
        weight = raw_score
    if np.isnan(weight):
        raise ValueError("NaN weight")
    return -weight if weight < 0 else 0
""",
    """
import numpy as np

def perm_pvalue_ternary_and_any(obs_num, obs_den, sim_stats):
    stat = np.nan if obs_den == 0 else obs_num / obs_den
    if (sim_stats >= stat).any():
        pass
    return np.nan if np.isnan(stat) else ((sim_stats >= stat).sum() + 1) / (len(sim_stats) + 1)
""",
]
