import ast
from typing import Any

DETECTOR_ID = "d09_pandas_pivot_unaligned_add"
TITLE = "Unaligned binary +/- on pandas pivot_table / crosstab DataFrames"
FAILURE_CLASS = "identity_violation"

_TRY_TYPES = tuple(t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None)
_MATCH_TYPE = getattr(ast, "Match", None)


def _is_zero_const(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and float(node.value) == 0.0
    )


def _pivot_call_signature(node: ast.AST) -> dict[str, Any] | None:
    chained_fill_zero = False
    cur = node
    while (
        isinstance(cur, ast.Call)
        and isinstance(cur.func, ast.Attribute)
        and cur.func.attr in ("fillna", "astype", "copy")
    ):
        if cur.func.attr == "fillna":
            if cur.args and _is_zero_const(cur.args[0]):
                chained_fill_zero = True
            for kw in cur.keywords:
                if kw.arg == "value" and _is_zero_const(kw.value):
                    chained_fill_zero = True
        cur = cur.func.value

    if not isinstance(cur, ast.Call):
        return None
    fn = cur.func
    method_name = None
    is_df_method = False
    if isinstance(fn, ast.Attribute):
        method_name = fn.attr
        if method_name in ("pivot_table", "crosstab"):
            if isinstance(fn.value, ast.Name) and fn.value.id in ("pd", "pandas"):
                is_df_method = False
            elif method_name == "pivot_table":
                is_df_method = True
            else:
                return None
        else:
            return None
    elif isinstance(fn, ast.Name) and fn.id in ("pivot_table", "crosstab"):
        method_name = fn.id
        is_df_method = False
    else:
        return None

    kw_map = {kw.arg: kw.value for kw in cur.keywords if kw.arg is not None}

    if is_df_method and isinstance(fn, ast.Attribute):
        df_expr = ast.unparse(fn.value)
    elif cur.args:
        df_expr = ast.unparse(cur.args[0])
    elif "data" in kw_map:
        df_expr = ast.unparse(kw_map["data"])
    else:
        df_expr = ""

    idx_expr = (
        ast.unparse(kw_map["index"])
        if "index" in kw_map
        else (ast.unparse(cur.args[0]) if method_name == "crosstab" and len(cur.args) >= 1 else "")
    )
    col_expr = (
        ast.unparse(kw_map["columns"])
        if "columns" in kw_map
        else (ast.unparse(cur.args[1]) if method_name == "crosstab" and len(cur.args) >= 2 else "")
    )

    has_fill_zero = method_name == "crosstab" or chained_fill_zero
    if "fill_value" in kw_map and _is_zero_const(kw_map["fill_value"]):
        has_fill_zero = True

    return {
        "kind": method_name,
        "df_expr": df_expr,
        "idx_expr": idx_expr,
        "col_expr": col_expr,
        "has_fill_zero": has_fill_zero,
    }


def _extract_pivot_ref(expr: ast.AST, pivot_vars: dict[str, dict[str, Any]]) -> tuple[str, bool] | None:
    if isinstance(expr, ast.Name) and expr.id in pivot_vars:
        return (expr.id, False)
    if isinstance(expr, ast.Attribute) and expr.attr == "T":
        if isinstance(expr.value, ast.Name) and expr.value.id in pivot_vars:
            return (expr.value.id, True)
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "transpose"
        and not expr.args
        and not expr.keywords
    ):
        if isinstance(expr.func.value, ast.Name) and expr.func.value.id in pivot_vars:
            return (expr.func.value.id, True)
    return None


def _alignment_info(expr: ast.AST, var_name: str) -> tuple[bool, str | None]:
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        attr = expr.func.attr
        if attr in ("reindex", "reindex_like", "align"):
            if isinstance(expr.func.value, ast.Name) and expr.func.value.id == var_name:
                if attr == "reindex_like":
                    other = None
                    if expr.args and isinstance(expr.args[0], ast.Name):
                        other = expr.args[0].id
                    for kw in expr.keywords:
                        if kw.arg == "other" and isinstance(kw.value, ast.Name):
                            other = kw.value.id
                    return True, other
                return True, None
    return False, None


def _scan_scope(stmts: list[ast.stmt], scope_name: str, findings: list[dict[str, Any]]) -> None:
    pivot_vars: dict[str, dict[str, Any]] = {}
    aligned_vars: set[str] = set()
    aligned_pairs: set[tuple[str, str]] = set()

    def walk_expr(expr: ast.AST) -> None:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Add, ast.Sub)):
                lref = _extract_pivot_ref(sub.left, pivot_vars)
                rref = _extract_pivot_ref(sub.right, pivot_vars)
                if lref is None or rref is None:
                    continue
                v1, t1 = lref
                v2, t2 = rref
                if v1 in aligned_vars and v2 in aligned_vars:
                    continue
                if (v1, v2) in aligned_pairs and t1 == t2:
                    continue
                s1 = pivot_vars[v1]
                s2 = pivot_vars[v2]
                if not (s1["has_fill_zero"] or s2["has_fill_zero"]):
                    continue

                if v1 == v2 and t1 != t2:
                    if s1["idx_expr"] and s1["col_expr"] and s1["idx_expr"] == s1["col_expr"]:
                        continue
                    op_sym = "+" if isinstance(sub.op, ast.Add) else "-"
                    findings.append(
                        {
                            "line": sub.lineno,
                            "col": sub.col_offset,
                            "symbol": scope_name,
                            "confidence": "high",
                            "message": (
                                f"Raw '{op_sym}' between pivot table '{v1}' and its transpose "
                                f"silently inserts NaN wherever row and column label sets differ; "
                                f"use '{v1}.add({v1}.T, fill_value=0)' (or reindex onto the union)."
                            ),
                        }
                    )
                elif v1 != v2:
                    same_shape_guaranteed = (
                        t1 == t2
                        and s1["df_expr"]
                        and s1["df_expr"] == s2["df_expr"]
                        and s1["idx_expr"] == s2["idx_expr"]
                        and s1["col_expr"] == s2["col_expr"]
                    )
                    if same_shape_guaranteed:
                        continue
                    op_sym = "+" if isinstance(sub.op, ast.Add) else "-"
                    findings.append(
                        {
                            "line": sub.lineno,
                            "col": sub.col_offset,
                            "symbol": scope_name,
                            "confidence": "high",
                            "message": (
                                f"Raw '{op_sym}' between pivot tables '{ast.unparse(sub.left)}' and "
                                f"'{ast.unparse(sub.right)}' ignores fill_value=0 across mismatched "
                                f"indices/columns and injects NaN; use '.add(..., fill_value=0)' "
                                f"or align/reindex both tables first."
                            ),
                        }
                    )

    def _update_target(tgt_name: str, value: ast.AST) -> None:
        sig = _pivot_call_signature(value)
        if sig is not None:
            pivot_vars[tgt_name] = sig
            aligned_vars.discard(tgt_name)
            return
        is_align, other = _alignment_info(value, tgt_name)
        if is_align:
            if other is not None:
                aligned_pairs.add((tgt_name, other))
                aligned_pairs.add((other, tgt_name))
            else:
                aligned_vars.add(tgt_name)
            return
        if tgt_name in pivot_vars:
            if (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr in ("fillna", "astype", "copy")
                and isinstance(value.func.value, ast.Name)
                and value.func.value.id == tgt_name
            ):
                if value.func.attr == "fillna":
                    if (value.args and _is_zero_const(value.args[0])) or any(
                        kw.arg == "value" and _is_zero_const(kw.value) for kw in value.keywords
                    ):
                        pivot_vars[tgt_name]["has_fill_zero"] = True
            else:
                pivot_vars.pop(tgt_name, None)
                aligned_vars.discard(tgt_name)

    def process_block(block: list[ast.stmt]) -> None:
        for st in block:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _scan_scope(st.body, st.name, findings)
                continue
            if isinstance(st, ast.ClassDef):
                for item in st.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _scan_scope(item.body, f"{st.name}.{item.name}", findings)
                continue

            if isinstance(st, ast.Assign):
                walk_expr(st.value)
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        _update_target(tgt.id, st.value)
                    elif isinstance(tgt, ast.Tuple) and len(tgt.elts) == 2:
                        if (
                            isinstance(st.value, ast.Call)
                            and isinstance(st.value.func, ast.Attribute)
                            and st.value.func.attr == "align"
                        ):
                            for elt in tgt.elts:
                                if isinstance(elt, ast.Name):
                                    aligned_vars.add(elt.id)
            elif isinstance(st, ast.AnnAssign):
                if st.value is not None:
                    walk_expr(st.value)
                    if isinstance(st.target, ast.Name):
                        _update_target(st.target.id, st.value)
            elif isinstance(st, ast.If):
                walk_expr(st.test)
                process_block(st.body)
                process_block(st.orelse)
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                walk_expr(st.test if isinstance(st, ast.While) else st.iter)
                process_block(st.body)
                process_block(st.orelse)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for w_item in st.items:
                    walk_expr(w_item.context_expr)
                process_block(st.body)
            elif isinstance(st, _TRY_TYPES):
                process_block(st.body)
                for h in st.handlers:
                    process_block(h.body)
                process_block(st.orelse)
                process_block(st.finalbody)
            elif _MATCH_TYPE is not None and isinstance(st, _MATCH_TYPE):
                walk_expr(st.subject)
                for case in st.cases:
                    process_block(case.body)
            else:
                walk_expr(st)

    process_block(stmts)


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    if "pivot_table" not in source and "crosstab" not in source:
        return []
    findings: list[dict[str, Any]] = []
    _scan_scope(tree.body, "<module>", findings)
    return findings


SELF_TEST_POSITIVES = [
    """
import pandas as pd

def pairwise_win_rate(matches):
    a_wins = pd.pivot_table(
        matches[matches["winner"] == "a"],
        index="player_a",
        columns="player_b",
        aggfunc="size",
        fill_value=0,
    )
    b_wins = pd.pivot_table(
        matches[matches["winner"] == "b"],
        index="player_a",
        columns="player_b",
        aggfunc="size",
        fill_value=0,
    )
    return a_wins + b_wins.T
""",
    """
import pandas as pd

def undirected_adjacency(edges):
    adj = pd.crosstab(edges["src"], edges["dst"])
    return adj + adj.T
""",
]

SELF_TEST_NEGATIVES = [
    """
import pandas as pd

def pairwise_win_rate_fixed(matches):
    a_wins = pd.pivot_table(
        matches[matches["winner"] == "a"],
        index="player_a",
        columns="player_b",
        aggfunc="size",
        fill_value=0,
    )
    b_wins = pd.pivot_table(
        matches[matches["winner"] == "b"],
        index="player_a",
        columns="player_b",
        aggfunc="size",
        fill_value=0,
    )
    return a_wins.add(b_wins.T, fill_value=0)
""",
    """
import pandas as pd

def undirected_adjacency_reindexed(edges):
    nodes = sorted(set(edges["src"]) | set(edges["dst"]))
    adj = pd.crosstab(edges["src"], edges["dst"])
    adj = adj.reindex(index=nodes, columns=nodes, fill_value=0)
    return adj + adj.T
""",
    """
import pandas as pd

def sum_same_frame_pivots(df):
    rev = pd.pivot_table(df, values="rev", index="region", columns="year", aggfunc="sum", fill_value=0)
    tax = pd.pivot_table(df, values="tax", index="region", columns="year", aggfunc="sum", fill_value=0)
    return rev + tax
""",
    """
import pandas as pd

def mean_score_gap_intentional_nan(train_df, test_df):
    p_train = pd.pivot_table(train_df, values="score", index="model", columns="dataset", aggfunc="mean")
    p_test = pd.pivot_table(test_df, values="score", index="model", columns="dataset", aggfunc="mean")
    return p_test - p_train
""",
    """
import pandas as pd

def reindex_like_aligned(df1, df2):
    a = pd.pivot_table(df1, index="r", columns="c", aggfunc="size", fill_value=0)
    b = pd.pivot_table(df2, index="r", columns="c", aggfunc="size", fill_value=0)
    a = a.reindex_like(b, fill_value=0)
    return a + b
""",
]
