"""Zero-token AST detector for unweighted N/(N-1) Bessel factor in weighted variance."""

from __future__ import annotations

import ast
import re
from typing import Any

DETECTOR_ID: str = "d06_weighted_variance_unweighted_bessel"
TITLE: str = "Unweighted Sample-Count Bessel Correction N/(N-1) Applied to Weighted Variance"
FAILURE_CLASS: str = "formula_or_lag"

_VAR_FN_PAT = re.compile(
    r"(^|_)(var|variance|std|stddev|stdev|cov|covariance|moment|moments|waic|ess)($|_|\d)"
)
_NON_SAMPLE_WEIGHT_TOKENS = (
    "decay",
    "init",
    "clip",
    "norm",
    "tying",
    "sharing",
    "quant",
    "bits",
    "dtype",
    "shape",
    "size",
    "dim",
    "scale",
    "reg",
    "loss",
    "kl",
    "penalty",
    "entropy",
    "return_",
    "use_",
    "with_",
    "has_",
    "is_",
    "num_",
    "n_",
)
_TRY_TYPES: tuple[type[ast.AST], ...] = tuple(
    t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None
)
_MATCH_TYPE = getattr(ast, "Match", None)


def _is_const_one(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value == 1
    )


def _block_always_exits(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        if isinstance(st, (ast.Return, ast.Raise)):
            return True
        if isinstance(st, ast.If) and st.orelse:
            if _block_always_exits(st.body) and _block_always_exits(st.orelse):
                return True
    return False


def _is_count_expr(node: ast.AST) -> str | None:
    """Return source string if node represents array length/size (not weight sum)."""
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in ("float", "int") and len(node.args) == 1:
            return _is_count_expr(node.args[0])
        if isinstance(fn, ast.Name) and fn.id == "len" and len(node.args) == 1:
            return ast.unparse(node)
        if isinstance(fn, ast.Attribute) and fn.attr in ("size", "numel"):
            src = ast.unparse(node)
            if ".sum" not in src:
                return src
    if isinstance(node, ast.Attribute) and node.attr == "size":
        src = ast.unparse(node)
        if ".sum" not in src:
            return src
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            src = ast.unparse(node)
            if ".sum" not in src:
                return src
    return None


def _match_n_over_n_minus_1(node: ast.AST, count_vars: dict[str, str]) -> str | None:
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)):
        return None
    num, den = node.left, node.right
    if not (
        isinstance(den, ast.BinOp) and isinstance(den.op, ast.Sub) and _is_const_one(den.right)
    ):
        return None

    num_core = num
    if (
        isinstance(num, ast.Call)
        and isinstance(num.func, ast.Name)
        and num.func.id == "float"
        and len(num.args) == 1
    ):
        num_core = num.args[0]

    if ast.dump(num_core) != ast.dump(den.left):
        return None

    direct = _is_count_expr(num_core)
    if direct is not None:
        return direct
    if isinstance(num_core, ast.Name) and num_core.id in count_vars:
        return f"{num_core.id} ({count_vars[num_core.id]})"
    return None


def _is_sub_expr(node: ast.AST) -> bool:
    return isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub)


def _has_squared_deviation(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(func):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if (
                isinstance(node.right, ast.Constant)
                and not isinstance(node.right.value, bool)
                and node.right.value in (2, 2.0)
                and _is_sub_expr(node.left)
            ):
                return True
        if isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if name in ("pow", "power"):
                if isinstance(fn, ast.Attribute) and len(node.args) == 1:
                    if (
                        isinstance(node.args[0], ast.Constant)
                        and node.args[0].value in (2, 2.0)
                        and _is_sub_expr(fn.value)
                    ):
                        return True
                elif len(node.args) >= 2:
                    if (
                        isinstance(node.args[1], ast.Constant)
                        and node.args[1].value in (2, 2.0)
                        and _is_sub_expr(node.args[0])
                    ):
                        return True
            if name == "square" and node.args and _is_sub_expr(node.args[0]):
                return True
    return False


def _is_unweighted_guard(test: ast.AST, weight_params: set[str]) -> bool:
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Is):
        if isinstance(test.left, ast.Name) and test.left.id.lower() in weight_params:
            if isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None:
                return True
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        if isinstance(test.operand, ast.Name) and test.operand.id.lower() in weight_params:
            return True
    return False


def _is_weighted_guard(test: ast.AST, weight_params: set[str]) -> bool:
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.IsNot):
        if isinstance(test.left, ast.Name) and test.left.id.lower() in weight_params:
            if isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None:
                return True
    return False


def _is_sample_weight_param(p_lower: str, fn_lower: str) -> bool:
    if any(tok in p_lower for tok in _NON_SAMPLE_WEIGHT_TOKENS):
        return False
    if "weight" in p_lower:
        return True
    if "weighted" in fn_lower and p_lower in ("w", "log_w", "ws"):
        return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect unweighted N/(N-1) Bessel corrections applied inside weighted variance estimators."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []

    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        fn_lower = func.name.lower()
        all_params = [
            a.arg.lower() for a in func.args.args + func.args.posonlyargs + func.args.kwonlyargs
        ]
        weight_params = {p for p in all_params if _is_sample_weight_param(p, fn_lower)}
        if not weight_params:
            continue

        is_var_ctx = bool(_VAR_FN_PAT.search(fn_lower))
        if not (is_var_ctx or _has_squared_deviation(func)):
            continue

        count_vars: dict[str, str] = {}
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                ce = _is_count_expr(node.value)
                if ce is not None:
                    count_vars[node.targets[0].id] = ce

        def scan_stmts(stmts: list[ast.stmt], in_unweighted: bool) -> None:
            cur_unweighted = in_unweighted
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(st, ast.If):
                    if _is_unweighted_guard(st.test, weight_params):
                        scan_stmts(st.body, True)
                        scan_stmts(st.orelse, cur_unweighted)
                        if not st.orelse and _block_always_exits(st.body):
                            cur_unweighted = False
                    elif _is_weighted_guard(st.test, weight_params):
                        scan_stmts(st.body, cur_unweighted)
                        scan_stmts(st.orelse, True)
                        if not st.orelse and _block_always_exits(st.body):
                            cur_unweighted = True
                    else:
                        scan_stmts(st.body, cur_unweighted)
                        scan_stmts(st.orelse, cur_unweighted)
                    continue
                if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                    scan_stmts(st.body, cur_unweighted)
                    scan_stmts(st.orelse, cur_unweighted)
                    continue
                if isinstance(st, (ast.With, ast.AsyncWith)):
                    scan_stmts(st.body, cur_unweighted)
                    continue
                if isinstance(st, _TRY_TYPES):
                    scan_stmts(getattr(st, "body", []), cur_unweighted)
                    for h in getattr(st, "handlers", []):
                        scan_stmts(h.body, cur_unweighted)
                    scan_stmts(getattr(st, "orelse", []), cur_unweighted)
                    scan_stmts(getattr(st, "finalbody", []), cur_unweighted)
                    continue
                if _MATCH_TYPE is not None and isinstance(st, _MATCH_TYPE):
                    for case in st.cases:
                        scan_stmts(case.body, cur_unweighted)
                    continue
                if cur_unweighted:
                    continue
                for sub in ast.walk(st):
                    matched = _match_n_over_n_minus_1(sub, count_vars)
                    if matched is not None:
                        findings.append(
                            {
                                "line": int(getattr(sub, "lineno", 0)),
                                "col": int(getattr(sub, "col_offset", 0)),
                                "symbol": func.name,
                                "confidence": "high",
                                "message": (
                                    f"Weighted variance/moment applies unweighted sample-count Bessel "
                                    f"factor N/(N-1) using '{matched}'. For importance/reliability "
                                    "weights use 1 / (1 - sum(w_norm**2)); for frequency weights "
                                    "use V1 / (V1 - 1) where V1 = sum(weights)."
                                ),
                            }
                        )

        scan_stmts(func.body, False)

    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def weighted_variance(x, log_weights, unbiased=True):
    dev2 = (x - weighted_mean(x, log_weights)).pow(2)
    correction = log_weights.size(0) / (log_weights.size(0) - 1.0) if unbiased else 1.0
    return weighted_mean(dev2, log_weights) * correction
""",
    """
def weighted_std(values, sample_weights):
    w = sample_weights / sample_weights.sum()
    mu = (values * w).sum()
    n = len(sample_weights)
    var = ((values - mu) ** 2 * w).sum() * (n / (n - 1))
    return var ** 0.5
""",
    """
def weighted_cov_diag(x, w):
    w_norm = w / np.sum(w)
    mean = np.sum(x * w_norm, axis=0)
    n = x.shape[0]
    return np.sum(w_norm * (x - mean) ** 2, axis=0) * (float(n) / (n - 1.0))
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def weighted_variance_reliability(x, log_weights, unbiased=True):
    w = np.exp(log_weights - logsumexp(log_weights))
    mu = np.sum(w * x)
    v2 = np.sum(w ** 2)
    correction = 1.0 / (1.0 - v2) if unbiased else 1.0
    return np.sum(w * (x - mu) ** 2) * correction
""",
    """
def weighted_variance_frequency(x, weights):
    v1 = weights.sum()
    mu = (weights * x).sum() / v1
    return ((weights * (x - mu) ** 2).sum() / v1) * (v1 / (v1 - 1.0))
""",
    """
def variance_optional_weights(x, weights=None):
    if weights is None:
        n = x.shape[0]
        mu = x.mean(axis=0)
        return ((x - mu) ** 2).mean(axis=0) * (n / (n - 1.0))
    w = weights / weights.sum()
    mu = (w * x).sum(axis=0)
    return (w * (x - mu) ** 2).sum(axis=0) / (1.0 - (w ** 2).sum())
""",
    """
def unweighted_variance(x):
    n = len(x)
    mu = sum(x) / n
    return sum((xi - mu) ** 2 for xi in x) / n * (n / (n - 1))
""",
    """
def variance_early_return_and_decay(x, weights=None, weight_decay=0.0):
    if weights is not None:
        w = weights / weights.sum()
        mu = (w * x).sum()
        return (w * (x - mu) ** 2).sum() / (1.0 - (w ** 2).sum())
    n = x.shape[0]
    mu = x.mean()
    return ((x - mu) ** 2).mean() * (n / (n - 1.0)) + weight_decay
""",
]
