"""Zero-token AST detector for silently discarded multiline arithmetic continuations."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID: str = "d06_dropped_arithmetic_continuation"
TITLE: str = "Silently Discarded Multiline Arithmetic Continuation Statement"
FAILURE_CLASS: str = "formula_or_lag"

_ARITH_BINOPS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.MatMult,
)
_EXCEPTION_CTX_TOKENS = (
    "raises",
    "assertraises",
    "warns",
    "assertwarns",
    "catch_warnings",
    "suppress",
    "errstate",
    "deprecated_call",
)
_TRY_TYPES: tuple[type[ast.AST], ...] = tuple(
    t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None
)
_MATCH_TYPE = getattr(ast, "Match", None)


def _is_exception_with(node: ast.With | ast.AsyncWith) -> bool:
    for item in node.items:
        ctx_src = ast.unparse(item.context_expr).lower()
        if any(tok in ctx_src for tok in _EXCEPTION_CTX_TOKENS):
            return True
    return False


def _leftmost_is_uadd(expr: ast.AST) -> bool:
    cur = expr
    while isinstance(cur, ast.BinOp) and isinstance(cur.op, _ARITH_BINOPS):
        cur = cur.left
    return isinstance(cur, ast.UnaryOp) and isinstance(cur.op, ast.UAdd)


def _leftmost_is_usub(expr: ast.AST) -> bool:
    cur = expr
    while isinstance(cur, ast.BinOp) and isinstance(cur.op, _ARITH_BINOPS):
        cur = cur.left
    return isinstance(cur, ast.UnaryOp) and isinstance(cur.op, ast.USub)


def _has_disqualifying_uadd_node(expr: ast.AST) -> bool:
    for node in ast.walk(expr):
        if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)):
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            return True
    return False


def _is_pure_arithmetic(expr: ast.AST) -> bool:
    has_arith_op = False
    for node in ast.walk(expr):
        if isinstance(
            node,
            (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr, ast.Lambda, ast.Call),
        ):
            return False
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (str, bytes, bool, type(None))) or node.value is Ellipsis:
                return False
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ARITH_BINOPS):
                return False
            has_arith_op = True
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return False
            has_arith_op = True
    return has_arith_op


def _collect_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _prev_rhs(stmt: ast.stmt) -> ast.AST | None:
    if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.Return)):
        return stmt.value
    if isinstance(stmt, ast.AnnAssign):
        return stmt.value
    return None


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect standalone arithmetic expressions silently discarded as dead statements."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []

    def visit_block(stmts: list[ast.stmt], in_exc: bool, symbol: str) -> None:
        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, ast.Expr) and not in_exc:
                val = stmt.value
                prev = stmts[idx - 1] if idx > 0 else None
                prev_end = getattr(prev, "end_lineno", None) if prev is not None else None
                adjacent = prev_end is not None and (stmt.lineno - prev_end) <= 2

                # Case 1: Standalone expression beginning with unary '+' (classic dropped "+ term")
                if _leftmost_is_uadd(val) and not _has_disqualifying_uadd_node(val):
                    prev_binds = prev is not None and isinstance(
                        prev, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return, ast.Expr)
                    )
                    is_bare_test_pos = (
                        isinstance(val, ast.UnaryOp)
                        and isinstance(val.operand, ast.Name)
                        and symbol.lower().startswith("test_")
                    )
                    if not is_bare_test_pos and (
                        isinstance(val, ast.BinOp) or (prev_binds and adjacent)
                    ):
                        findings.append(
                            {
                                "line": stmt.lineno,
                                "col": stmt.col_offset,
                                "symbol": symbol,
                                "confidence": "high",
                                "message": (
                                    "Standalone arithmetic expression beginning with unary '+' is "
                                    "evaluated and silently discarded; missing outer parentheses "
                                    "on a multiline mathematical expression."
                                ),
                            }
                        )
                # Case 2: Pure arithmetic continuation beginning with unary '-' after assignment/return
                elif (
                    prev is not None
                    and adjacent
                    and isinstance(val, (ast.BinOp, ast.UnaryOp))
                    and _leftmost_is_usub(val)
                    and _is_pure_arithmetic(val)
                ):
                    rhs = _prev_rhs(prev)
                    if rhs is not None and (_collect_names(val) & _collect_names(rhs)):
                        findings.append(
                            {
                                "line": stmt.lineno,
                                "col": stmt.col_offset,
                                "symbol": symbol,
                                "confidence": "high",
                                "message": (
                                    "Standalone pure arithmetic expression beginning with unary '-' "
                                    "immediately follows an assignment/return and shares variables with "
                                    "it; its value is silently discarded due to missing outer parentheses."
                                ),
                            }
                        )

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit_block(stmt.body, False, stmt.name)
            elif isinstance(stmt, ast.ClassDef):
                visit_block(stmt.body, False, stmt.name)
            elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                visit_block(stmt.body, in_exc, symbol)
                visit_block(stmt.orelse, in_exc, symbol)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                visit_block(stmt.body, in_exc or _is_exception_with(stmt), symbol)
            elif isinstance(stmt, _TRY_TYPES):
                visit_block(getattr(stmt, "body", []), True, symbol)
                for handler in getattr(stmt, "handlers", []):
                    visit_block(handler.body, in_exc, symbol)
                visit_block(getattr(stmt, "orelse", []), in_exc, symbol)
                visit_block(getattr(stmt, "finalbody", []), in_exc, symbol)
            elif _MATCH_TYPE is not None and isinstance(stmt, _MATCH_TYPE):
                for case in stmt.cases:
                    visit_block(case.body, in_exc, symbol)

    visit_block(tree.body, False, "<module>")
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def potential_hessian(rx, ry, mu, r1, r2):
    Uxx = 1.0 - (1.0 - mu) / r1**3 - mu / r2**3
    (
        +3.0 * (1.0 - mu) * (rx + mu) ** 2 / r1**5
        + 3.0 * mu * (rx + mu - 1.0) ** 2 / r2**5
    )
    return Uxx
""",
    """
def energy_gradient(x, y, a, b):
    g = (
        a * x**2
        - b * y**2
    )
    +2.0 * a * b * x * y
    return g
""",
    """
def total_flux(rho, v, p):
    f = rho * v**2 + p
    - 0.5 * rho * v**2
    return f
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def potential_hessian_fixed(rx, ry, mu, r1, r2):
    Uxx = (
        1.0
        - (1.0 - mu) / r1**3
        - mu / r2**3
        + 3.0 * (1.0 - mu) * (rx + mu) ** 2 / r1**5
        + 3.0 * mu * (rx + mu - 1.0) ** 2 / r2**5
    )
    return Uxx
""",
    """
def test_operator_error(a, b, pytest):
    with pytest.raises(TypeError):
        +a + b
    try:
        a / b
    except ZeroDivisionError:
        pass
""",
    """
def build_path_and_docstring(base_dir):
    \"\"\"Compute output path.\"\"\"
    x = base_dir
    "a" + "b"
    return x
""",
    """
def normal_augmented_update(x, dx):
    y = x + dx
    y += 2.0 * dx
    return y
""",
    """
def test_operator_smoke(a, b):
    c = a + b
    a - b
    a * b
    +c
    return c
""",
]
