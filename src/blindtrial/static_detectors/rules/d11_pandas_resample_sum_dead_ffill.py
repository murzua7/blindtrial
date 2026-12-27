"""Zero-token static detector for dead NaN-filling after zero-filling pandas resample aggregations."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d11_pandas_resample_sum_dead_ffill"
TITLE = "Dead NaN-fill (.ffill/.bfill/.fillna/.interpolate) after zero-filling .resample().sum()/prod()/count()/size()"
FAILURE_CLASS = "identity_violation"

_ZERO_FILL_AGGS = frozenset({"sum", "prod", "count", "size"})
_NAN_FILLERS = frozenset({"ffill", "bfill", "pad", "backfill", "fillna", "interpolate"})
_PANDAS_PAD_KWARGS = frozenset({"axis", "inplace", "limit", "downcast"})
_FILLNA_DEAD_METHODS = frozenset({"ffill", "bfill", "pad", "backfill"})
_INPLACE_MUTATORS = frozenset({"replace", "mask", "where", "fillna", "clip", "update"})


def _numeric_const(node: ast.AST) -> int | float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    return None


def _has_positive_min_count(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg == "min_count":
            val = _numeric_const(kw.value)
            if val is not None:
                return val >= 1
            return True
    # pandas Resampler.sum(numeric_only=..., min_count=0): positional index 1 is min_count
    if len(call.args) >= 2:
        val = _numeric_const(call.args[1])
        if val is not None:
            return val >= 1
        return True
    return False


def _has_skipna_false(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg == "skipna" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
            return True
    return False


def _is_benign_filler_call(call: ast.Call, agg_name: str) -> bool:
    if not isinstance(call.func, ast.Attribute):
        return True
    filler = call.func.attr
    if filler == "pad":
        # Avoid xarray/numpy .pad(dim=1, mode="constant") false positives
        if len(call.args) > 1:
            return True
        if any(kw.arg is None or kw.arg not in _PANDAS_PAD_KWARGS for kw in call.keywords):
            return True
        return False
    if filler == "fillna":
        for kw in call.keywords:
            if kw.arg == "method":
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    return kw.value.value not in _FILLNA_DEAD_METHODS
                return False
        fill_arg: ast.AST | None = call.args[0] if call.args else None
        if fill_arg is None:
            for kw in call.keywords:
                if kw.arg == "value":
                    fill_arg = kw.value
                    break
        if fill_arg is not None:
            val = _numeric_const(fill_arg)
            expected_identity = 1 if agg_name == "prod" else 0
            if val is not None and val == expected_identity:
                return True
    return False


def _zero_fill_resample_agg(node: ast.AST) -> str | None:
    """Return aggregation name if node is `<expr>.resample(...)[...].<agg>(...)` with min_count==0."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    agg = node.func.attr
    if agg in ("agg", "aggregate"):
        if (
            len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value in _ZERO_FILL_AGGS
        ):
            agg_name = node.args[0].value
        else:
            return None
    elif agg in _ZERO_FILL_AGGS:
        agg_name = agg
    else:
        return None

    recv = node.func.value
    while isinstance(recv, ast.Subscript):
        recv = recv.value
    if not (
        isinstance(recv, ast.Call)
        and isinstance(recv.func, ast.Attribute)
        and recv.func.attr == "resample"
    ):
        return None
    if _has_skipna_false(node):
        return None
    if agg_name in {"sum", "prod"} and _has_positive_min_count(node):
        return None
    return agg_name


def _root_name(node: ast.AST) -> str | None:
    cur = node
    while isinstance(cur, (ast.Attribute, ast.Subscript)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _invalidate_mutated_vars(stmt: ast.stmt, tracked: dict[str, str]) -> None:
    for sub in ast.walk(stmt):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            tracked.pop(sub.id, None)
        elif isinstance(sub, ast.Subscript) and isinstance(sub.ctx, ast.Store):
            r = _root_name(sub.value)
            if r:
                tracked.pop(r, None)
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr in _INPLACE_MUTATORS:
                has_inplace = any(
                    kw.arg == "inplace"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in sub.keywords
                )
                if has_inplace or sub.func.attr == "update":
                    r = _root_name(sub.func.value)
                    if r:
                        tracked.pop(r, None)


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    # 1. Direct chained form: df.resample("1D").sum().ffill()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            filler = node.func.attr
            if filler in _NAN_FILLERS:
                agg = _zero_fill_resample_agg(node.func.value)
                if agg is not None and not _is_benign_filler_call(node, agg):
                    key = (node.lineno, node.col_offset)
                    if key not in seen:
                        seen.add(key)
                        fill_val = "1.0" if agg == "prod" else "0"
                        findings.append(
                            {
                                "line": node.lineno,
                                "col": node.col_offset,
                                "symbol": f"resample().{agg}().{filler}()",
                                "confidence": "high",
                                "message": (
                                    f"Chained .{filler}() after .resample(...).{agg}() is dead code: "
                                    f"without min_count>=1, .{agg}() inserts {fill_val} (not NaN) in empty bins, "
                                    f"silently corrupting gaps/weekends instead of carrying values forward."
                                ),
                            }
                        )

    # 2. Adjacent statement form: y = df.resample("1D").sum(); y = y.ffill()
    for parent in ast.walk(tree):
        for field_name in ("body", "orelse", "finalbody"):
            stmts = getattr(parent, field_name, None)
            if not isinstance(stmts, list):
                continue
            tracked: dict[str, str] = {}
            for stmt in stmts:
                val: ast.AST | None = None
                if isinstance(stmt, (ast.Assign, ast.Expr, ast.Return)):
                    val = stmt.value
                elif isinstance(stmt, ast.AnnAssign):
                    val = stmt.value
                if (
                    isinstance(val, ast.Call)
                    and isinstance(val.func, ast.Attribute)
                    and val.func.attr in _NAN_FILLERS
                    and isinstance(val.func.value, ast.Name)
                    and val.func.value.id in tracked
                ):
                    vname = val.func.value.id
                    agg = tracked[vname]
                    if not _is_benign_filler_call(val, agg):
                        key = (val.lineno, val.col_offset)
                        if key not in seen:
                            seen.add(key)
                            fill_val = "1.0" if agg == "prod" else "0"
                            findings.append(
                                {
                                    "line": val.lineno,
                                    "col": val.col_offset,
                                    "symbol": f"{vname}.{val.func.attr}()",
                                    "confidence": "high",
                                    "message": (
                                        f".{val.func.attr}() on '{vname}' produced by .resample(...).{agg}() "
                                        f"without min_count>=1 is dead code because empty bins already contain {fill_val}."
                                    ),
                                }
                            )

                # Update state
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                ):
                    vname = stmt.targets[0].id
                    agg = _zero_fill_resample_agg(stmt.value)
                    if agg is not None:
                        tracked[vname] = agg
                    else:
                        tracked.pop(vname, None)
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    vname = stmt.target.id
                    agg = _zero_fill_resample_agg(stmt.value) if stmt.value is not None else None
                    if agg is not None:
                        tracked[vname] = agg
                    else:
                        tracked.pop(vname, None)
                else:
                    _invalidate_mutated_vars(stmt, tracked)

    return findings


SELF_TEST_POSITIVES = [
    """
def daily_positions(df):
    return df.resample("1D").sum().ffill()
""",
    """
def daily_volume(series):
    daily = series.resample("D").sum(min_count=0)
    daily = daily.interpolate(method="linear")
    return daily
""",
    """
def daily_counts(df):
    return df.resample("1D")["trades"].count().bfill()
""",
    """
def daily_negative_min_count(df):
    return df.resample("1D").sum(min_count=-1).ffill()
""",
]

SELF_TEST_NEGATIVES = [
    """
def daily_positions_fixed(df):
    return df.resample("1D").sum(min_count=1).ffill()
""",
    """
def daily_last_price(df):
    return df.resample("1D").last().ffill()
""",
    """
def daily_positions_replace(df):
    pos = df.resample("1D").sum()
    pos = pos.replace(0.0, float("nan"))
    return pos.ffill()
""",
    """
def daily_ratio(df):
    pos = df.resample("1D").sum()
    pos = pos.div(pos.abs().sum(axis=1), axis=0).ffill()
    return pos
""",
    """
def defensive_zero_fillna(df):
    return df.resample("1D").sum().fillna(0.0)
""",
    """
def conditional_replace_before_ffill(df, mask):
    pos = df.resample("1D").sum()
    if mask is not None:
        pos = pos.replace(0.0, float("nan"))
    return pos.ffill()
""",
]
