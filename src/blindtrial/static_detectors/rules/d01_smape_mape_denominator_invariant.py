"""Detect forecasting sMAPE/MAPE denominator invariant violations."""

import ast
import re
from typing import Any, TypeGuard, cast

DETECTOR_ID = "d01_smape_mape_denominator_invariant"
TITLE = "Forecasting sMAPE/MAPE Denominator Invariant Violation"
FAILURE_CLASS = "formula_or_lag"

_ABS_NAMES = frozenset({"abs", "fabs"})
_TRUE_NAMES = frozenset(
    {
        "y_true",
        "true",
        "y",
        "actual",
        "actuals",
        "target",
        "targets",
        "obs",
        "observed",
        "ground_truth",
        "gt",
        "real",
        "y_actual",
    }
)
_PRED_NAMES = frozenset(
    {
        "y_pred",
        "pred",
        "preds",
        "predicted",
        "y_hat",
        "yhat",
        "y_f",
        "forecast",
        "forecasts",
        "fitted",
        "est",
        "estimate",
        "prediction",
        "predictions",
    }
)
_EPS_NAMES = frozenset({"eps", "epsilon", "tiny", "small", "delta", "zero_division"})
_META_ATTRS = frozenset({"shape", "size", "ndim", "numel", "dtype", "device"})


def _unparse(node: ast.AST) -> str:
    return re.sub(r"\s+", "", ast.unparse(node))


def _is_num_const(node: ast.AST) -> TypeGuard[ast.Constant]:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _abs_inner(node: ast.AST) -> ast.expr | None:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id in _ABS_NAMES and len(node.args) == 1:
            return node.args[0]
        if isinstance(func, ast.Attribute) and func.attr in _ABS_NAMES:
            if len(node.args) == 1:
                return node.args[0]
            if len(node.args) == 0:
                return func.value
    return None


def _is_eps(node: ast.AST) -> bool:
    if _is_num_const(node):
        val = float(cast(int | float, node.value))
        return 0.0 < val < 1e-2
    if isinstance(node, ast.Name) and node.id.lower() in _EPS_NAMES:
        return True
    return False


def _add_terms(node: ast.AST) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _add_terms(node.left) + _add_terms(node.right)
    if isinstance(node, ast.expr):
        return [node]
    return []


def _diff_pair(node: ast.AST) -> tuple[str, str] | None:
    inner = _abs_inner(node)
    if inner is not None:
        node = inner
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        a, b = _unparse(node.left), _unparse(node.right)
        if a != b:
            return (a, b) if a < b else (b, a)
    return None


def _strip_const_mult(node: ast.expr) -> tuple[float | None, ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if _is_num_const(node.left):
            return float(cast(int | float, node.left.value)), node.right
        if _is_num_const(node.right):
            return float(cast(int | float, node.right.value)), node.left
    return None, node


def _sum_pair_no_abs(node: ast.AST) -> tuple[tuple[str, str], bool] | None:
    raw_terms = _add_terms(node)
    eps_inside = any(_is_eps(t) for t in raw_terms)
    terms = [t for t in raw_terms if not _is_eps(t)]
    if len(terms) != 2:
        return None
    if _abs_inner(terms[0]) is not None or _abs_inner(terms[1]) is not None:
        return None
    a, b = _unparse(terms[0]), _unparse(terms[1])
    if a == b:
        return None
    pair = (a, b) if a < b else (b, a)
    return pair, eps_inside


def _den_abs_sum_pair(den: ast.expr) -> tuple[tuple[str, str] | None, bool, bool]:
    half = False
    cur = den
    for _ in range(3):
        if isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
            if _is_num_const(cur.right) and float(cast(int | float, cur.right.value)) == 2.0:
                half = True
                cur = cur.left
                continue
        elif isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Mult):
            c, rest = _strip_const_mult(cur)
            if c == 0.5:
                half = True
                cur = rest
                continue
        elif isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Add):
            if _is_eps(cur.right):
                cur = cur.left
                continue
            if _is_eps(cur.left):
                cur = cur.right
                continue
        break
    inner = _abs_inner(cur)
    if inner is None:
        return None, half, False
    res = _sum_pair_no_abs(inner)
    if res is None:
        return None, half, False
    pair, eps_inside = res
    return pair, half, eps_inside


def _collect_target_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(node, ast.Assign):
        for t in node.targets:
            for sub in ast.walk(t):
                if isinstance(sub, ast.Name):
                    names.add(sub.id.lower())
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        names.add(node.target.id.lower())
    return names


def _value_names(node: ast.AST) -> set[str]:
    names: set[str] = set()

    def visit(n: ast.AST) -> None:
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id == "len":
                return
            if isinstance(n.func, ast.Attribute) and n.func.attr in ("numel", "count_nonzero"):
                return
        if isinstance(n, ast.Attribute) and n.attr in _META_ATTRS:
            return
        if isinstance(n, ast.Name):
            names.add(n.id)
            return
        for child in ast.iter_child_nodes(n):
            visit(child)

    visit(node)
    return names


def _contains_div_by(node: ast.AST, targets: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
            if _value_names(sub.right) & targets:
                return True
    return False


def _walk_same_scope(root: ast.AST) -> Any:
    stack = [root]
    while stack:
        cur = stack.pop()
        yield cur
        for child in ast.iter_child_nodes(cur):
            if cur is not root and isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            stack.append(child)


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()

    def add(node: ast.AST, symbol: str, confidence: str, message: str) -> None:
        line = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0)
        key = (line, col, symbol)
        if key not in seen:
            seen.add(key)
            findings.append(
                {
                    "line": line,
                    "col": col,
                    "symbol": symbol,
                    "confidence": confidence,
                    "message": message,
                }
            )

    def scan_expr_tree(root: ast.AST, symbol: str, smape_ctx: bool) -> None:
        for sub in _walk_same_scope(root):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
                c, num_body = _strip_const_mult(sub.left)
                has2 = c in (2.0, 200.0)
                dp = _diff_pair(num_body)
                sp, half, eps_inside = _den_abs_sum_pair(sub.right)
                if dp is not None and sp is not None and dp == sp and (has2 or half or smape_ctx):
                    extra = (
                        " and places positive epsilon inside abs(), shifting the zero singularity"
                        if eps_inside
                        else ""
                    )
                    add(
                        sub,
                        symbol,
                        "high",
                        f"sMAPE denominator takes abs({sp[0]} + {sp[1]}) instead of abs({sp[0]}) + abs({sp[1]}), causing sign-flip cancellation{extra}.",
                    )
            inner = _abs_inner(sub)
            if inner is not None and isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Div):
                c, num_body = _strip_const_mult(inner.left)
                has2 = c in (2.0, 200.0)
                dp = _diff_pair(num_body)
                sp_res = _sum_pair_no_abs(inner.right)
                if (
                    dp is not None
                    and sp_res is not None
                    and dp == sp_res[0]
                    and (has2 or smape_ctx)
                ):
                    add(
                        sub,
                        symbol,
                        "high",
                        f"sMAPE denominator takes abs({dp[0]} + {dp[1]}) instead of abs({dp[0]}) + abs({dp[1]}), causing sign-flip cancellation.",
                    )

    def scan_function(fn: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str) -> None:
        fn_low = fn.name.lower()
        smape_fn = "smape" in fn_low
        for stmt in fn.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            stmt_smape = smape_fn or any("smape" in nm for nm in _collect_target_names(stmt))
            scan_expr_tree(stmt, qualname, stmt_smape)

        if re.search(r"(?:^|_)mape(?:$|_)", fn_low) and not any(
            tok in fn_low for tok in ("smape", "wmape", "rmape", "sym", "inv", "rev", "pred")
        ):
            all_args = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
            params = {a.arg for a in all_args}
            t_params = {p for p in params if p.lower() in _TRUE_NAMES}
            p_params = {p for p in params if p.lower() in _PRED_NAMES}
            if t_params and p_params:
                diff_vars: set[str] = set()
                for st in _walk_same_scope(fn):
                    if (
                        isinstance(st, ast.Assign)
                        and len(st.targets) == 1
                        and isinstance(st.targets[0], ast.Name)
                    ):
                        nm = _value_names(st.value)
                        if (nm & t_params) and (nm & p_params):
                            diff_vars.add(st.targets[0].id)
                for sub in _walk_same_scope(fn):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
                        num_names = _value_names(sub.left)
                        den_names = _value_names(sub.right)
                        num_has_err = ((num_names & t_params) and (num_names & p_params)) or bool(
                            num_names & diff_vars
                        )
                        if (
                            num_has_err
                            and (den_names & p_params)
                            and not (den_names & t_params)
                            and not _contains_div_by(sub.left, t_params)
                        ):
                            add(
                                sub,
                                qualname,
                                "high",
                                "MAPE divides prediction error by predicted value instead of actual/true value, inverting the percentage error definition.",
                            )

    def walk_body(stmts: list[ast.stmt], prefix: str, in_fn: bool) -> None:
        for st in stmts:
            if isinstance(st, ast.ClassDef):
                cls_prefix = f"{prefix}.{st.name}" if prefix else st.name
                walk_body(st.body, cls_prefix, False)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = f"{prefix}.{st.name}" if prefix else st.name
                scan_function(st, qn)
                walk_body(st.body, qn, True)
            elif not in_fn:
                stmt_smape = any("smape" in nm for nm in _collect_target_names(st))
                scan_expr_tree(st, prefix or "<module>", stmt_smape)

    walk_body(tree.body, "", False)
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np
def calc_smape(y_true, y_pred):
    pct_err = 2 * np.abs(y_true - y_pred) / np.abs(y_true + y_pred + 1e-6)
    return np.mean(pct_err)
""",
    """
import numpy as np
def calc_mape(y_true, y_pred):
    pct_err = np.abs((y_true - y_pred) / (y_pred + 1e-6))
    return np.mean(pct_err)
""",
    """
import torch
def loss_fn(actual, forecast):
    return (2.0 * torch.abs(actual - forecast) / torch.abs(actual + forecast)).mean()
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np
def calc_smape(y_true, y_pred):
    pct_err = 2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-6)
    return np.mean(pct_err)
""",
    """
import numpy as np
def calc_mape(y_true, y_pred):
    pct_err = np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-6))
    return np.mean(pct_err)
""",
    """
import numpy as np
def fresnel_reflection(n1, n2):
    return np.abs(n1 - n2) / np.abs(n1 + n2)
""",
    """
import numpy as np
def calc_smape_redundant_abs(y_true, y_pred):
    return np.mean(2 * np.abs(y_true - y_pred) / np.abs(np.abs(y_true) + np.abs(y_pred) + 1e-8))
""",
    """
import numpy as np
def calc_mape_len_avg(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred) / (np.abs(y_true) + 1e-8)) / len(y_pred)
""",
    """
import numpy as np
def calc_mape_shape_avg(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred) / (np.abs(y_true) + 1e-8)) / y_pred.shape[0]
""",
]
