from __future__ import annotations

import ast
import math
import re
from typing import Any

DETECTOR_ID: str = "d04_quantile_residual_sign_inversion"
TITLE: str = "One-sided quantile calibration check uses inverted residual (y_pred - y_true) instead of (y_true - y_pred)"
FAILURE_CLASS: str = "formula_or_lag"

_PRED_PAT = re.compile(
    r"(^|_)(pred|preds|yhat|y_hat|mu|mean|means|forecast|est|loc|expected)($|_|\d)"
)
_TRUE_PAT = re.compile(
    r"(^|_)(true|target|targets|obs|actual|label|labels|gt|ground_truth|real)($|_|\d)"
)
_RESHAPE_METHODS = {"reshape", "flatten", "ravel", "squeeze", "view", "astype", "to"}
_TRY_TYPES: tuple[type[ast.AST], ...] = tuple(
    t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None
)
_MATCH_TYPE = getattr(ast, "Match", None)


def _const_num(node: ast.AST) -> float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        v = float(node.value)
        return v if math.isfinite(v) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v_opt = _const_num(node.operand)
        if v_opt is None:
            return None
        v = v_opt
        return -v if v is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_num(node.operand)
    return None


def _is_pred_name(name: str) -> bool:
    ln = name.lower()
    return bool(_PRED_PAT.search(ln)) and not bool(_TRUE_PAT.search(ln))


def _is_true_name(name: str) -> bool:
    ln = name.lower()
    return bool(_TRUE_PAT.search(ln)) and not bool(_PRED_PAT.search(ln))


def _is_complement_or_centered_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        lnum = _const_num(node.left)
        if lnum is not None and (abs(lnum - 0.5) < 1e-9 or abs(lnum - 1.0) < 1e-9):
            return True
    return False


def _is_one_sided_ppf_call(node: ast.AST, complement_vars: set[str]) -> ast.AST | None:
    if not isinstance(node, ast.Call):
        return None
    fn = node.func
    fname = (
        fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
    )
    if fname not in {"ppf", "icdf"} or not node.args:
        return None
    q_arg = node.args[0]
    if _is_complement_or_centered_expr(q_arg):
        return None
    if isinstance(q_arg, ast.Name) and (
        q_arg.id in complement_vars
        or any(k in q_arg.id.lower() for k in ("upper", "lower", "compl"))
    ):
        return None
    return q_arg


def _collect_two_sided_cmps(fn: ast.AST) -> set[int]:
    two_sided: set[int] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            has_ge = any(
                isinstance(v, ast.Compare)
                and any(isinstance(op, (ast.GtE, ast.Gt)) for op in v.ops)
                for v in node.values
            )
            has_le = any(
                isinstance(v, ast.Compare)
                and any(isinstance(op, (ast.LtE, ast.Lt)) for op in v.ops)
                for v in node.values
            )
            if has_ge and has_le:
                for v in node.values:
                    two_sided.add(id(v))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.Mult)):
            if isinstance(node.left, ast.Compare) and isinstance(node.right, ast.Compare):
                ops_l, ops_r = node.left.ops, node.right.ops
                if (
                    any(isinstance(op, (ast.GtE, ast.Gt)) for op in ops_l)
                    and any(isinstance(op, (ast.LtE, ast.Lt)) for op in ops_r)
                ) or (
                    any(isinstance(op, (ast.GtE, ast.Gt)) for op in ops_r)
                    and any(isinstance(op, (ast.LtE, ast.Lt)) for op in ops_l)
                ):
                    two_sided.add(id(node.left))
                    two_sided.add(id(node.right))
        elif isinstance(node, ast.Call):
            f = node.func
            fname = (
                f.attr
                if isinstance(f, ast.Attribute)
                else (f.id if isinstance(f, ast.Name) else "")
            )
            if fname == "logical_and" and len(node.args) == 2:
                a, b = node.args
                if isinstance(a, ast.Compare) and isinstance(b, ast.Compare):
                    if (
                        any(isinstance(op, (ast.GtE, ast.Gt)) for op in a.ops)
                        and any(isinstance(op, (ast.LtE, ast.Lt)) for op in b.ops)
                    ) or (
                        any(isinstance(op, (ast.GtE, ast.Gt)) for op in b.ops)
                        and any(isinstance(op, (ast.LtE, ast.Lt)) for op in a.ops)
                    ):
                        two_sided.add(id(a))
                        two_sided.add(id(b))
    return two_sided


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        two_sided_cmps = _collect_two_sided_cmps(fn)

        def is_pos_inv_expr(e: ast.AST, inv_vars: set[str]) -> bool:
            if isinstance(e, ast.Name):
                return e.id in inv_vars
            if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Sub):
                if isinstance(e.left, ast.Name) and isinstance(e.right, ast.Name):
                    if _is_pred_name(e.left.id) and _is_true_name(e.right.id):
                        return True
            if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Div):
                return is_pos_inv_expr(e.left, inv_vars)
            if (
                isinstance(e, ast.Call)
                and isinstance(e.func, ast.Attribute)
                and e.func.attr in _RESHAPE_METHODS
            ):
                return is_pos_inv_expr(e.func.value, inv_vars)
            return False

        def is_ppf_ref(e: ast.AST, ppf_vars: set[str], comp_vars: set[str]) -> bool:
            if isinstance(e, ast.Name):
                return e.id in ppf_vars
            if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Name):
                return e.value.id in ppf_vars
            return _is_one_sided_ppf_call(e, comp_vars) is not None

        def check_expr(
            root: ast.AST, inv_vars: set[str], ppf_vars: set[str], comp_vars: set[str]
        ) -> None:
            for node in ast.walk(root):
                if id(node) in two_sided_cmps:
                    continue
                if (
                    isinstance(node, ast.Compare)
                    and len(node.ops) == 1
                    and isinstance(node.ops[0], (ast.LtE, ast.Lt))
                ):
                    left, right = node.left, node.comparators[0]
                    if is_pos_inv_expr(left, inv_vars) and is_ppf_ref(right, ppf_vars, comp_vars):
                        r_lower = ast.unparse(right).lower()
                        if "upper" in r_lower or "lower" in r_lower:
                            continue
                        findings.append(
                            {
                                "line": node.lineno,
                                "col": node.col_offset,
                                "symbol": fn.name,
                                "confidence": "high",
                                "message": (
                                    f"One-sided quantile check '{ast.unparse(node)}' uses residual (y_pred - y_true) "
                                    f"instead of (y_true - y_pred), silently computing upper-tail P(Y >= Q_{{1-q}}) "
                                    f"rather than lower-tail P(Y <= Q_q)."
                                ),
                            }
                        )

        def walk_block(
            stmts: list[ast.stmt],
            inv_vars: set[str],
            ppf_vars: set[str],
            comp_vars: set[str],
        ) -> tuple[set[str], set[str], set[str]]:
            cur_inv = set(inv_vars)
            cur_ppf = set(ppf_vars)
            cur_comp = set(comp_vars)

            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue

                if isinstance(stmt, ast.Assign):
                    check_expr(stmt.value, cur_inv, cur_ppf, cur_comp)
                    if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                        tname = stmt.targets[0].id
                        if is_pos_inv_expr(stmt.value, cur_inv):
                            cur_inv.add(tname)
                        else:
                            cur_inv.discard(tname)
                        if _is_one_sided_ppf_call(stmt.value, cur_comp) is not None:
                            cur_ppf.add(tname)
                        else:
                            cur_ppf.discard(tname)
                        if _is_complement_or_centered_expr(stmt.value):
                            cur_comp.add(tname)
                        else:
                            cur_comp.discard(tname)
                elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                    check_expr(stmt.value, cur_inv, cur_ppf, cur_comp)
                    if isinstance(stmt.target, ast.Name):
                        tname = stmt.target.id
                        if is_pos_inv_expr(stmt.value, cur_inv):
                            cur_inv.add(tname)
                        else:
                            cur_inv.discard(tname)
                        if _is_one_sided_ppf_call(stmt.value, cur_comp) is not None:
                            cur_ppf.add(tname)
                        else:
                            cur_ppf.discard(tname)
                        if _is_complement_or_centered_expr(stmt.value):
                            cur_comp.add(tname)
                        else:
                            cur_comp.discard(tname)
                elif isinstance(stmt, ast.AugAssign):
                    check_expr(stmt.value, cur_inv, cur_ppf, cur_comp)
                    if isinstance(stmt.target, ast.Name):
                        cur_inv.discard(stmt.target.id)
                        cur_ppf.discard(stmt.target.id)
                        cur_comp.discard(stmt.target.id)
                elif isinstance(stmt, ast.If):
                    check_expr(stmt.test, cur_inv, cur_ppf, cur_comp)
                    i1, p1, c1 = walk_block(stmt.body, cur_inv, cur_ppf, cur_comp)
                    i2, p2, c2 = (
                        walk_block(stmt.orelse, cur_inv, cur_ppf, cur_comp)
                        if stmt.orelse
                        else (set(cur_inv), set(cur_ppf), set(cur_comp))
                    )
                    cur_inv = i1 & i2
                    cur_ppf = p1 & p2
                    cur_comp = c1 | c2
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    check_expr(stmt.iter, cur_inv, cur_ppf, cur_comp)
                    loop_inv = set(cur_inv)
                    if (
                        isinstance(stmt.target, ast.Name)
                        and isinstance(stmt.iter, ast.Name)
                        and stmt.iter.id in cur_inv
                    ):
                        loop_inv.add(stmt.target.id)
                    walk_block(stmt.body, loop_inv, cur_ppf, cur_comp)
                    if stmt.orelse:
                        walk_block(stmt.orelse, cur_inv, cur_ppf, cur_comp)
                elif isinstance(stmt, ast.While):
                    check_expr(stmt.test, cur_inv, cur_ppf, cur_comp)
                    walk_block(stmt.body, cur_inv, cur_ppf, cur_comp)
                    if stmt.orelse:
                        walk_block(stmt.orelse, cur_inv, cur_ppf, cur_comp)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        check_expr(item.context_expr, cur_inv, cur_ppf, cur_comp)
                    cur_inv, cur_ppf, cur_comp = walk_block(stmt.body, cur_inv, cur_ppf, cur_comp)
                elif isinstance(stmt, _TRY_TYPES):
                    walk_block(getattr(stmt, "body", []), cur_inv, cur_ppf, cur_comp)
                    for h in getattr(stmt, "handlers", []):
                        walk_block(h.body, cur_inv, cur_ppf, cur_comp)
                    if getattr(stmt, "orelse", []):
                        walk_block(getattr(stmt, "orelse", []), cur_inv, cur_ppf, cur_comp)
                    if getattr(stmt, "finalbody", []):
                        walk_block(getattr(stmt, "finalbody", []), cur_inv, cur_ppf, cur_comp)
                elif _MATCH_TYPE is not None and isinstance(stmt, _MATCH_TYPE):
                    check_expr(stmt.subject, cur_inv, cur_ppf, cur_comp)
                    for case in stmt.cases:
                        walk_block(case.body, cur_inv, cur_ppf, cur_comp)
                else:
                    check_expr(stmt, cur_inv, cur_ppf, cur_comp)

            return cur_inv, cur_ppf, cur_comp

        walk_block(fn.body, set(), set(), set())

    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
import numpy as np
from scipy import stats

def prop_under_quantile(y_pred, y_std, y_true, q):
    residuals = y_pred - y_true
    z = residuals / y_std
    bound = stats.norm(0, 1).ppf(q)
    return float(np.mean(z <= bound))
""",
    """
import numpy as np
from scipy.stats import norm

def empirical_cdf_check(mu_pred, sigma, y_target, quantiles):
    return np.mean(((mu_pred - y_target) / sigma).reshape(-1, 1) <= norm.ppf(quantiles), axis=0)
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
import numpy as np
from scipy import stats

def prop_under_quantile_fixed(y_pred, y_std, y_true, q):
    residuals = y_true - y_pred
    z = residuals / y_std
    bound = stats.norm(0, 1).ppf(q)
    return float(np.mean(z <= bound))
""",
    """
import numpy as np
from scipy import stats

def prop_in_interval_abs(y_pred, y_std, y_true, q):
    residuals = y_pred - y_true
    sd_mult = np.abs(residuals) / y_std
    bound = stats.norm(0, 1).ppf(0.5 + q / 2.0)
    return float(np.mean(sd_mult <= bound))
""",
    """
import numpy as np
from scipy import stats

def prop_in_interval_two_sided(y_pred, y_std, y_true, q):
    residuals = y_pred - y_true
    z = residuals / y_std
    lo = stats.norm.ppf(0.5 - q / 2.0)
    hi = stats.norm.ppf(0.5 + q / 2.0)
    return float(np.mean((z >= lo) & (z <= hi)))
""",
    """
import numpy as np
from scipy import stats

def upper_tail_explicit(y_pred, y_std, y_true, q):
    residuals = y_pred - y_true
    z = residuals / y_std
    return float(np.mean(z <= stats.norm.ppf(1.0 - q)))
""",
    """
import numpy as np
from scipy import stats

def reassigned_abs_and_complement_var(y_pred, y_std, y_true, alpha):
    residuals = y_pred - y_true
    residuals = np.abs(residuals)
    q_comp = 1.0 - alpha
    return float(np.mean(residuals / y_std <= stats.norm.ppf(q_comp)))
""",
]
