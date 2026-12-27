"""Static AST detector for truncating average-tie rankdata() output to int."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d14_rankdata_int_truncation"
TITLE = "Integer Truncation of Average-Tie `rankdata()` Silently Collapses Ties"
FAILURE_CLASS = "identity_violation"

_INT_DTYPE_NAMES = frozenset(
    {
        "int",
        "int_",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "intp",
        "long",
    }
)
_INT_STR_PREFIXES = ("int", "uint", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8")
_ARRAY_CTORS = frozenset({"array", "asarray", "asanyarray", "tensor"})
_TRY_NODES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _is_int_dtype_expr(arg: ast.AST) -> bool:
    if isinstance(arg, ast.Name) and arg.id in _INT_DTYPE_NAMES:
        return True
    if isinstance(arg, ast.Attribute) and arg.attr in _INT_DTYPE_NAMES:
        return True
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        val = arg.value.lower().lstrip("<>|=")
        return val in _INT_DTYPE_NAMES or val.startswith(_INT_STR_PREFIXES)
    return False


def _is_average_rankdata_call(call: ast.AST) -> bool:
    if not isinstance(call, ast.Call):
        return False
    if _call_name(call.func) != "rankdata":
        return False
    for kw in call.keywords:
        if kw.arg == "method":
            if isinstance(kw.value, ast.Constant) and kw.value.value != "average":
                return False
            if not isinstance(kw.value, ast.Constant):
                return False
    if len(call.args) >= 2:
        if isinstance(call.args[1], ast.Constant) and call.args[1].value != "average":
            return False
        if not isinstance(call.args[1], ast.Constant):
            return False
    return True


def _is_numeric_const(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_numeric_const(node.operand)
    return False


def _is_rank_helper_call(
    node: ast.AST,
    module_rank_helpers: set[str],
    class_rank_helpers: set[str],
) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Name) and node.func.id in module_rank_helpers:
        return True
    if (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in ("self", "cls")
        and node.func.attr in class_rank_helpers
    ):
        return True
    return False


def _is_rank_affine_expr(
    node: ast.AST,
    rank_vars: set[str],
    module_rank_helpers: set[str],
    class_rank_helpers: set[str],
) -> bool:
    """True if node is average rankdata(), a scoped rank helper call, or +/- constant shift."""
    if _is_average_rankdata_call(node):
        return True
    if _is_rank_helper_call(node, module_rank_helpers, class_rank_helpers):
        return True
    if isinstance(node, ast.Name) and node.id in rank_vars:
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        if _is_rank_affine_expr(
            node.left, rank_vars, module_rank_helpers, class_rank_helpers
        ) and _is_numeric_const(node.right):
            return True
        if _is_rank_affine_expr(
            node.right, rank_vars, module_rank_helpers, class_rank_helpers
        ) and _is_numeric_const(node.left):
            return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _is_rank_affine_expr(
            node.operand, rank_vars, module_rank_helpers, class_rank_helpers
        )
    return False


def _extract_int_cast_target(call: ast.Call) -> ast.AST | None:
    """If call casts an expression to an integer dtype, return the source expr."""
    fn = _call_name(call.func)
    if fn == "astype" and isinstance(call.func, ast.Attribute):
        if call.args and _is_int_dtype_expr(call.args[0]):
            return call.func.value
        for kw in call.keywords:
            if kw.arg == "dtype" and _is_int_dtype_expr(kw.value):
                return call.func.value
    if fn in {"int", "long"} and isinstance(call.func, ast.Attribute) and len(call.args) == 0:
        return call.func.value
    if fn == "to" and isinstance(call.func, ast.Attribute):
        if call.args and _is_int_dtype_expr(call.args[0]):
            return call.func.value
        for kw in call.keywords:
            if kw.arg == "dtype" and _is_int_dtype_expr(kw.value):
                return call.func.value
    if fn in _INT_DTYPE_NAMES and len(call.args) == 1:
        return call.args[0]
    if fn in _ARRAY_CTORS and len(call.args) >= 1:
        for kw in call.keywords:
            if kw.arg == "dtype" and _is_int_dtype_expr(kw.value):
                return call.args[0]
        if len(call.args) >= 2 and _is_int_dtype_expr(call.args[1]):
            return call.args[0]
    return None


def _walk_expr_no_nested(root: ast.AST) -> Any:
    stack = [root]
    while stack:
        cur = stack.pop()
        yield cur
        for child in ast.iter_child_nodes(cur):
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                stack.append(child)


def _fn_always_returns_rank(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True if all return statements in `fn` return average-tie rankdata affine expressions."""
    has_return = False
    all_rank = True

    def check_block(stmts: list[ast.stmt], local_ranks: set[str]) -> None:
        nonlocal has_return, all_rank
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.Assign):
                is_rank = _is_rank_affine_expr(st.value, local_ranks, set(), set())
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        if is_rank:
                            local_ranks.add(t.id)
                        else:
                            local_ranks.discard(t.id)
            elif (
                isinstance(st, ast.AnnAssign)
                and st.value is not None
                and isinstance(st.target, ast.Name)
            ):
                if _is_rank_affine_expr(st.value, local_ranks, set(), set()):
                    local_ranks.add(st.target.id)
                else:
                    local_ranks.discard(st.target.id)
            elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                if not (isinstance(st.op, (ast.Add, ast.Sub)) and _is_numeric_const(st.value)):
                    local_ranks.discard(st.target.id)
            elif isinstance(st, ast.Return):
                has_return = True
                if st.value is None or not _is_rank_affine_expr(
                    st.value, local_ranks, set(), set()
                ):
                    all_rank = False
            elif isinstance(st, ast.If):
                check_block(st.body, set(local_ranks))
                check_block(st.orelse, set(local_ranks))
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                check_block(st.body, set(local_ranks))
                check_block(st.orelse, set(local_ranks))
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                check_block(st.body, local_ranks)
            elif isinstance(st, _TRY_NODES):
                check_block(getattr(st, "body", []), set(local_ranks))
                for h in getattr(st, "handlers", []):
                    check_block(h.body, set(local_ranks))
                check_block(getattr(st, "orelse", []), set(local_ranks))
                check_block(getattr(st, "finalbody", []), set(local_ranks))

    check_block(fn.body, set())
    return has_return and all_rank


def _enclosing_symbol(parent_map: dict[ast.AST, ast.AST], target: ast.AST) -> str:
    cur: ast.AST | None = target
    parts: list[str] = []
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            parts.append(cur.name)
        cur = parent_map.get(cur)
    return ".".join(reversed(parts)) if parts else "<module>"


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    module_rank_helpers: set[str] = set()
    class_rank_helpers_map: dict[ast.ClassDef, set[str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _fn_always_returns_rank(node):
                module_rank_helpers.add(node.name)
        elif isinstance(node, ast.ClassDef):
            c_helpers: set[str] = set()
            for item in node.body:
                if isinstance(
                    item, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and _fn_always_returns_rank(item):
                    c_helpers.add(item.name)
            class_rank_helpers_map[node] = c_helpers

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def enclosing_class(node: ast.AST) -> ast.ClassDef | None:
        cur = parent_map.get(node)
        while cur is not None:
            if isinstance(cur, ast.ClassDef):
                return cur
            cur = parent_map.get(cur)
        return None

    def scan_expr(
        expr: ast.AST,
        rank_vars: set[str],
        class_helpers: set[str],
    ) -> None:
        for sub in _walk_expr_no_nested(expr):
            if not isinstance(sub, ast.Call):
                continue
            cast_src = _extract_int_cast_target(sub)
            if cast_src is not None and _is_rank_affine_expr(
                cast_src, rank_vars, module_rank_helpers, class_helpers
            ):
                key = (sub.lineno, sub.col_offset)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        {
                            "line": sub.lineno,
                            "col": sub.col_offset,
                            "symbol": _enclosing_symbol(parent_map, sub),
                            "confidence": "high",
                            "message": (
                                f"`{ast.unparse(sub)}` casts average-tie `rankdata(...)` output "
                                "to an integer dtype; tied inputs produce half-integer ranks "
                                "(e.g. 0.5) that silently truncate and violate weight-sum "
                                "conservation (use explicit tie-averaging or `method='ordinal'`)."
                            ),
                        }
                    )

    def visit_block(
        stmts: list[ast.stmt],
        rank_vars: set[str],
        class_helpers: set[str],
    ) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.Assign):
                scan_expr(st.value, rank_vars, class_helpers)
                is_rank = _is_rank_affine_expr(
                    st.value, rank_vars, module_rank_helpers, class_helpers
                )
                for t in st.targets:
                    if isinstance(t, ast.Name):
                        if is_rank:
                            rank_vars.add(t.id)
                        else:
                            rank_vars.discard(t.id)
                continue
            if isinstance(st, ast.AnnAssign):
                if st.value is not None:
                    scan_expr(st.value, rank_vars, class_helpers)
                    if isinstance(st.target, ast.Name):
                        if _is_rank_affine_expr(
                            st.value, rank_vars, module_rank_helpers, class_helpers
                        ):
                            rank_vars.add(st.target.id)
                        else:
                            rank_vars.discard(st.target.id)
                continue
            if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                scan_expr(st.value, rank_vars, class_helpers)
                if not (isinstance(st.op, (ast.Add, ast.Sub)) and _is_numeric_const(st.value)):
                    rank_vars.discard(st.target.id)
                continue
            if isinstance(st, ast.If):
                scan_expr(st.test, rank_vars, class_helpers)
                visit_block(st.body, set(rank_vars), class_helpers)
                visit_block(st.orelse, set(rank_vars), class_helpers)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                scan_expr(st.iter, rank_vars, class_helpers)
                visit_block(st.body, set(rank_vars), class_helpers)
                visit_block(st.orelse, set(rank_vars), class_helpers)
            elif isinstance(st, ast.While):
                scan_expr(st.test, rank_vars, class_helpers)
                visit_block(st.body, set(rank_vars), class_helpers)
                visit_block(st.orelse, set(rank_vars), class_helpers)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    scan_expr(item.context_expr, rank_vars, class_helpers)
                visit_block(st.body, rank_vars, class_helpers)
            elif isinstance(st, _TRY_NODES):
                visit_block(getattr(st, "body", []), set(rank_vars), class_helpers)
                for h in getattr(st, "handlers", []):
                    visit_block(h.body, set(rank_vars), class_helpers)
                visit_block(getattr(st, "orelse", []), set(rank_vars), class_helpers)
                visit_block(getattr(st, "finalbody", []), set(rank_vars), class_helpers)
            else:
                scan_expr(st, rank_vars, class_helpers)

    visit_block(tree.body, set(), set())
    for fn_node in ast.walk(tree):
        if isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node = fn_node
            cls = enclosing_class(node)
            c_helpers = class_rank_helpers_map.get(cls, set()) if cls is not None else set()
            visit_block(node.body, set(), c_helpers)

    findings.sort(key=lambda f: (f["line"], f["col"]))
    return findings


SELF_TEST_POSITIVES = [
    """
import jax.numpy as jnp
import jax.scipy.stats as stats

def _rank(fitness):
    return stats.rankdata(fitness, axis=-1) - 1.0

def shape_weights(fitness, weights):
    ranks = _rank(fitness)
    return weights[..., ranks.astype(jnp.int32)]
""",
    """
import numpy as np
from scipy.stats import rankdata

def rank_weights(scores, table):
    idx = (rankdata(scores) - 1).astype(np.int64)
    return table[idx]
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np
from scipy.stats import rankdata

def ordinal_rank_weights(scores, table):
    idx = (rankdata(scores, method="ordinal") - 1).astype(np.int64)
    return table[idx]
""",
    """
import jax.numpy as jnp
import jax.scipy.stats as stats

def centered_rank_shaping(fitness):
    ranks = stats.rankdata(fitness, axis=-1) - 1.0
    return ranks / (fitness.shape[-1] - 1) - 0.5
""",
    """
import numpy as np
from scipy.stats import rankdata

def dense_rank_buckets(scores):
    return rankdata(scores, method="dense").astype(int) - 1
""",
    """
import numpy as np
from scipy.stats import rankdata

def branch_isolated_ordinal(scores, use_ordinal):
    if use_ordinal:
        r = rankdata(scores, method="ordinal")
        return r.astype(int)
    else:
        r = rankdata(scores)
        return r / len(scores)
""",
    """
import numpy as np
from scipy.stats import rankdata

def explicitly_rounded_ranks(scores):
    r = rankdata(scores)
    r = np.round(r)
    return r.astype(np.int64)
""",
]
