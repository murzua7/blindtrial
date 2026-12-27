"""Detector d03_discarded_arithmetic_expr: discarded pure arithmetic expression statement."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID: str = "d03_discarded_arithmetic_expr"
TITLE: str = "Discarded Pure Arithmetic Expression Statement (Missing Assignment)"
FAILURE_CLASS: str = "formula_or_lag"

_ARITH_OPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.MatMult,
)

_PURE_MODULES = frozenset(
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
        "len",
        "sin",
        "cos",
        "tan",
        "exp",
        "log",
        "sqrt",
        "square",
        "power",
        "floor",
        "ceil",
        "deg2rad",
        "rad2deg",
        "radians",
        "degrees",
        "sum",
        "mean",
        "prod",
        "dot",
    }
)

_SUPPRESS_CTX_TOKENS = (
    "raises",
    "warns",
    "assert",
    "catch_warnings",
    "errstate",
    "suppress",
    "does_not_raise",
)

_TRY_TYPES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<expr>"


def _is_string_or_path_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return True
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Mod)):
            return _is_string_or_path_expr(node.left) or _is_string_or_path_expr(node.right)
        if isinstance(node.op, ast.Div):
            return _is_string_or_path_expr(node.right)
    return False


def _is_pure_call(call: ast.Call) -> bool:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id in _PURE_FUNCS
    if isinstance(fn, ast.Attribute) and fn.attr in _PURE_FUNCS:
        base: ast.AST = fn.value
        while isinstance(base, ast.Attribute):
            base = base.value
        if isinstance(base, ast.Name) and base.id in _PURE_MODULES:
            return True
    return False


def _has_only_pure_calls(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)):
            return False
        if isinstance(sub, ast.Call) and not _is_pure_call(sub):
            return False
    return True


def _loaded_names(node: ast.AST) -> set[str]:
    return {
        sub.id
        for sub in ast.walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    }


def _is_exception_or_warning_ctx(with_node: ast.With | ast.AsyncWith) -> bool:
    for item in with_node.items:
        txt = _safe_unparse(item.context_expr).lower()
        if any(tok in txt for tok in _SUPPRESS_CTX_TOKENS):
            return True
    return False


def _is_test_or_bench_name(name: str) -> bool:
    low = name.lower()
    return low.startswith(("test_", "bench_", "benchmark_"))


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []

    def walk_block(
        stmts: list[ast.stmt],
        symbol: str,
        in_function: bool,
        in_guarded_ctx: bool,
        in_test_scope: bool = False,
        fn_all_subsequent_reads: set[str] | None = None,
    ) -> None:
        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_is_test = in_test_scope or _is_test_or_bench_name(stmt.name)
                if not fn_is_test:
                    walk_block(stmt.body, stmt.name, True, False, False)
                continue
            if isinstance(stmt, ast.ClassDef):
                cls_is_test = in_test_scope or stmt.name.startswith("Test")
                if not cls_is_test:
                    walk_block(stmt.body, stmt.name, False, False, False)
                continue

            if (
                in_function
                and not in_guarded_ctx
                and not in_test_scope
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.BinOp)
                and isinstance(stmt.value.op, _ARITH_OPS)
                and not _is_string_or_path_expr(stmt.value)
                and _has_only_pure_calls(stmt.value)
            ):
                names = _loaded_names(stmt.value)
                if names:
                    later_reads: set[str] = set()
                    for after in stmts[idx + 1 :]:
                        later_reads |= _loaded_names(after)
                    if fn_all_subsequent_reads:
                        later_reads |= fn_all_subsequent_reads
                    reused = sorted(names & later_reads)
                    is_last = idx == len(stmts) - 1
                    conf = "high" if (reused or is_last) else "medium"
                    expr_txt = _safe_unparse(stmt.value)
                    if len(expr_txt) > 60:
                        expr_txt = expr_txt[:57] + "..."
                    findings.append(
                        {
                            "line": stmt.lineno,
                            "col": stmt.col_offset,
                            "symbol": symbol,
                            "confidence": conf,
                            "message": (
                                f"Standalone arithmetic expression `{expr_txt}` computes a "
                                f"value and discards it without assignment or return "
                                f"(possible missing `=`/`*=` or `return`)."
                            ),
                        }
                    )

            subsequent_reads: set[str] = set(fn_all_subsequent_reads or ())
            for after in stmts[idx + 1 :]:
                subsequent_reads |= _loaded_names(after)

            if isinstance(stmt, _TRY_TYPES):
                walk_block(stmt.body, symbol, in_function, True, in_test_scope, subsequent_reads)
                for handler in stmt.handlers:
                    walk_block(
                        handler.body,
                        symbol,
                        in_function,
                        in_guarded_ctx,
                        in_test_scope,
                        subsequent_reads,
                    )
                walk_block(
                    stmt.orelse,
                    symbol,
                    in_function,
                    in_guarded_ctx,
                    in_test_scope,
                    subsequent_reads,
                )
                walk_block(
                    stmt.finalbody,
                    symbol,
                    in_function,
                    in_guarded_ctx,
                    in_test_scope,
                    subsequent_reads,
                )
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                guarded = in_guarded_ctx or _is_exception_or_warning_ctx(stmt)
                walk_block(stmt.body, symbol, in_function, guarded, in_test_scope, subsequent_reads)
            elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    walk_block(
                        case.body,
                        symbol,
                        in_function,
                        in_guarded_ctx,
                        in_test_scope,
                        subsequent_reads,
                    )
            else:
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(stmt, attr, None)
                    if isinstance(sub, list):
                        walk_block(
                            sub,
                            symbol,
                            in_function,
                            in_guarded_ctx,
                            in_test_scope,
                            subsequent_reads,
                        )

    walk_block(tree.body, "<module>", False, False, False)
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def compute_distances(d_rad, metric):
    if metric == "haversine":
        d_rad * 6371.0
    return d_rad
""",
    """
def normalize_rates(rates, periods_per_year):
    scaled = rates.copy()
    scaled / periods_per_year
    return scaled
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def compute_distances_fixed(d_rad, metric):
    if metric == "haversine":
        d_rad = d_rad * 6371.0
    return d_rad
""",
    """
def test_bad_division(a, b):
    with pytest.raises(ZeroDivisionError):
        a / b
""",
    """
def check_addable(a, b):
    try:
        a + b
    except TypeError:
        return False
    return True
""",
    """
def build_pipeline(t1, t2):
    t1 >> t2
    return t2
""",
    """
def test_operator_smoke(a, b):
    a + b
    a @ b
""",
]
