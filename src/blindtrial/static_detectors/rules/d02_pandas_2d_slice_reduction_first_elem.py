import ast
from typing import Any

DETECTOR_ID = "d02_pandas_2d_slice_reduction_first_elem"
TITLE = "2D Pandas Slice Single-Axis Reduction Truncated with [0] Instead of Grand Reduction"
FAILURE_CLASS = "formula_or_lag"

_REDUCTIONS = {"mean", "sum", "std", "var", "median", "min", "max", "prod"}
_INDEXERS = {"iloc", "loc"}


def _is_int_const(node: ast.AST) -> int | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return int(node.value)
    return None


def _is_zero_const(node: ast.AST) -> bool:
    return _is_int_const(node) == 0


def _is_width_one_slice(sl: ast.Slice, is_loc: bool = False) -> bool:
    if sl.lower is None and sl.upper is not None:
        if _is_int_const(sl.upper) == 1:
            return True
    if sl.lower is not None and sl.upper is None:
        if (
            isinstance(sl.lower, ast.UnaryOp)
            and isinstance(sl.lower.op, ast.USub)
            and _is_int_const(sl.lower.operand) == 1
        ):
            return True
    if sl.lower is not None and sl.upper is not None:
        lo_v = _is_int_const(sl.lower)
        hi_v = _is_int_const(sl.upper)
        if lo_v is not None and hi_v is not None:
            if hi_v - lo_v == 1 or (is_loc and hi_v == lo_v):
                return True
        try:
            lo_s = ast.unparse(sl.lower)
            hi_s = ast.unparse(sl.upper)
        except Exception:
            lo_s, hi_s = "", ""
        if is_loc and lo_s and lo_s == hi_s:
            return True
        if isinstance(sl.upper, ast.BinOp) and isinstance(sl.upper.op, ast.Add):
            if _is_int_const(sl.upper.right) == 1:
                try:
                    if ast.unparse(sl.upper.left) == lo_s and lo_s:
                        return True
                except Exception:
                    pass
            if _is_int_const(sl.upper.left) == 1:
                try:
                    if ast.unparse(sl.upper.right) == lo_s and lo_s:
                        return True
                except Exception:
                    pass
        if isinstance(sl.lower, ast.BinOp) and isinstance(sl.lower.op, ast.Sub):
            if _is_int_const(sl.lower.right) == 1:
                try:
                    if ast.unparse(sl.lower.left) == hi_s and hi_s:
                        return True
                except Exception:
                    pass
    return False


def _match_2d_pandas_reduction(node: ast.AST) -> tuple[str, str] | None:
    if not isinstance(node, ast.Call):
        return None
    if not isinstance(node.func, ast.Attribute) or node.func.attr not in _REDUCTIONS:
        return None
    red_name = node.func.attr

    axis_val: object = 0
    if node.args:
        arg0 = node.args[0]
        if isinstance(arg0, ast.Constant):
            axis_val = arg0.value
        else:
            return None
    for kw in node.keywords:
        if kw.arg == "axis":
            if isinstance(kw.value, ast.Constant):
                axis_val = kw.value.value
            else:
                return None

    if axis_val is None or isinstance(axis_val, bool):
        return None
    if axis_val in (0, "index", "rows"):
        surviving_idx = 1
        axis_desc = "columns (axis=0 default)"
    elif axis_val in (1, "columns"):
        surviving_idx = 0
        axis_desc = "rows (axis=1)"
    else:
        return None

    recv = node.func.value
    if not isinstance(recv, ast.Subscript):
        return None
    if not isinstance(recv.value, ast.Attribute) or recv.value.attr not in _INDEXERS:
        return None
    is_loc = recv.value.attr == "loc"
    if not isinstance(recv.slice, ast.Tuple) or len(recv.slice.elts) != 2:
        return None
    row_sub, col_sub = recv.slice.elts
    if not (isinstance(row_sub, ast.Slice) and isinstance(col_sub, ast.Slice)):
        return None
    surviving_slice = col_sub if surviving_idx == 1 else row_sub
    if _is_width_one_slice(surviving_slice, is_loc=is_loc):
        return None
    return (red_name, axis_desc)


def _unwrap_series_index_zero(sub: ast.Subscript) -> ast.AST | None:
    if not _is_zero_const(sub.slice):
        return None
    val = sub.value
    if isinstance(val, ast.Attribute) and val.attr in {"values", "iloc", "iat", "array"}:
        return val.value
    if (
        isinstance(val, ast.Call)
        and isinstance(val.func, ast.Attribute)
        and val.func.attr in {"to_numpy", "tolist"}
    ):
        return val.func.value
    return val


def _iter_scope_nodes(stmts: list[ast.stmt]) -> Any:
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield cur
        for child in ast.iter_child_nodes(cur):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stack.append(child)


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    if not any(isinstance(n, ast.Attribute) and n.attr in _INDEXERS for n in ast.walk(tree)):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def _inspect_scope(stmts: list[ast.stmt], symbol: str) -> None:
        nodes = list(_iter_scope_nodes(stmts))
        red_vars: dict[str, tuple[str, str]] = {}
        assign_counts: dict[str, int] = {}
        for node in nodes:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        assign_counts[tgt.id] = assign_counts.get(tgt.id, 0) + 1
                if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    m = _match_2d_pandas_reduction(node.value)
                    if m is not None:
                        red_vars[node.targets[0].id] = m
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.value is not None
            ):
                assign_counts[node.target.id] = assign_counts.get(node.target.id, 0) + 1
                m = _match_2d_pandas_reduction(node.value)
                if m is not None:
                    red_vars[node.target.id] = m

        red_vars = {k: v for k, v in red_vars.items() if assign_counts.get(k, 0) == 1}

        zero_idx_name_ids: set[int] = set()
        for node in nodes:
            if isinstance(node, ast.Subscript):
                target = _unwrap_series_index_zero(node)
                if isinstance(target, ast.Name) and target.id in red_vars:
                    zero_idx_name_ids.add(id(target))

        used_elsewhere: set[str] = set()
        for node in nodes:
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id in red_vars
            ):
                if id(node) not in zero_idx_name_ids:
                    used_elsewhere.add(node.id)

        for node in nodes:
            if not isinstance(node, ast.Subscript):
                continue
            target = _unwrap_series_index_zero(node)
            if target is None:
                continue
            matched = _match_2d_pandas_reduction(target)
            if (
                matched is None
                and isinstance(target, ast.Name)
                and target.id in red_vars
                and target.id not in used_elsewhere
            ):
                matched = red_vars[target.id]
            if matched is not None:
                red_name, axis_desc = matched
                key = (node.lineno, node.col_offset)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        {
                            "line": node.lineno,
                            "col": node.col_offset,
                            "symbol": symbol,
                            "confidence": "high",
                            "message": (
                                f"2D Pandas slice `.{red_name}()` reduces only one axis leaving {axis_desc}; "
                                f"indexing `[0]` silently keeps only the first entry instead of the block grand {red_name}. "
                                f"Use `.to_numpy().{red_name}()` or `.{red_name}(axis=None)`."
                            ),
                        }
                    )

    _inspect_scope(tree.body, "<module>")
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _inspect_scope(node.body, node.name)

    return findings


SELF_TEST_POSITIVES = [
    """import pandas as pd

def collapse_block(Y, N0, T0):
    N, T = Y.shape
    df = pd.DataFrame(Y)
    overall_mean = df.iloc[N0:N, T0:T].mean().values[0]
    return overall_mean
""",
    """def block_total(df, r0, r1, c0, c1):
    col_sums = df.iloc[r0:r1, c0:c1].sum()
    return col_sums.iloc[0]
""",
]

SELF_TEST_NEGATIVES = [
    """import pandas as pd

def collapse_block_fixed(Y, N0, T0):
    N, T = Y.shape
    df = pd.DataFrame(Y)
    overall_mean = df.iloc[N0:N, T0:T].to_numpy().mean()
    return overall_mean
""",
    """def block_mean_axis_none(df, r0, r1, c0, c1):
    return df.iloc[r0:r1, c0:c1].mean(axis=None)
""",
    """def single_column_slice_mean(df, r0, r1, col):
    return df.iloc[r0:r1, col : col + 1].mean().values[0]
""",
    """def normalize_by_first_col_sum(df, r0, r1, c0, c1):
    col_sums = df.iloc[r0:r1, c0:c1].sum()
    return col_sums / col_sums.iloc[0]
""",
    """def first_col_width_one(df, r0, r1):
    return df.iloc[r0:r1, :1].mean().values[0]
""",
]
