"""Detector: Causal Time-Series Lookahead via Global Shift Fill or Circular Roll."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d08_causal_shift_global_fill_or_roll"
TITLE = "Causal Time-Series Lookahead via Global Shift Fill or Circular Roll"
FAILURE_CLASS = "holdout_leakage"

_GLOBAL_AGG_METHODS = frozenset(
    {
        "mean",
        "median",
        "std",
        "var",
        "min",
        "max",
        "sum",
        "quantile",
        "skew",
        "kurt",
        "kurtosis",
        "prod",
    }
)

_GLOBAL_AGG_FUNCS = frozenset(
    {
        "mean",
        "nanmean",
        "median",
        "nanmedian",
        "std",
        "nanstd",
        "var",
        "nanvar",
        "min",
        "nanmin",
        "max",
        "nanmax",
        "sum",
        "nansum",
        "quantile",
        "nanquantile",
        "percentile",
        "nanpercentile",
    }
)

_AGG_MODULES = frozenset({"np", "numpy", "pd", "pandas", "jnp", "torch", "statistics"})
_CAUSAL_PREFIX_METHODS = frozenset({"rolling", "expanding", "ewm", "head"})
_CAUSAL_CONTEXT_ATTRS = frozenset(
    {"rolling", "ewm", "expanding", "shift", "diff", "fillna", "pct_change"}
)
_PANDAS_SHIFT_KWS = frozenset({"periods", "freq", "axis", "fill_value", "suffix"})

_PERIODIC_KEYWORDS = (
    "periodic",
    "circular",
    "cyclic",
    "torus",
    "wrap",
    "fft",
    "spectral",
    "stencil",
    "laplacian",
    "autocorr",
    "acf",
    "convolve",
)

_FFT_CALLS = frozenset(
    {
        "fft",
        "ifft",
        "rfft",
        "irfft",
        "fft2",
        "ifft2",
        "rfft2",
        "irfft2",
        "fftn",
        "ifftn",
        "fftshift",
        "ifftshift",
        "fftfreq",
        "rfftfreq",
        "convolve",
        "correlate",
    }
)


def _is_nonpositive_literal(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value <= 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if (
            isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, (int, float))
            and not isinstance(node.operand.value, bool)
        ):
            return node.operand.value >= 0
        return True
    return False


def _is_negative_literal(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value < 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if (
            isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, (int, float))
            and not isinstance(node.operand.value, bool)
        ):
            return node.operand.value > 0
        return True
    return False


def _is_causal_sliced_or_windowed(node: ast.AST) -> bool:
    cur = node
    while True:
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
            if cur.func.attr in _CAUSAL_PREFIX_METHODS:
                return True
            cur = cur.func.value
        elif isinstance(cur, ast.Subscript):
            sl = cur.slice
            if isinstance(sl, ast.Slice) and sl.upper is not None:
                return True
            cur = cur.value
        elif isinstance(cur, ast.Attribute):
            cur = cur.value
        else:
            return False


def _base_expr_key(node: ast.AST, alias_map: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return alias_map.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        if node.attr in ("values", "to_numpy"):
            return _base_expr_key(node.value, alias_map)
        base = _base_expr_key(node.value, alias_map)
        return f"{base}.{node.attr}" if base else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in ("to_numpy", "to_list", "tolist", "copy") and not node.args:
            return _base_expr_key(node.func.value, alias_map)
    if isinstance(node, ast.Subscript):
        base = _base_expr_key(node.value, alias_map)
        if base and isinstance(node.slice, ast.Constant):
            return f"{base}[{node.slice.value!r}]"
    return None


def _root_key(key: str | None) -> str | None:
    if key is None:
        return None
    return key.split("[", 1)[0]


def _keys_compatible(recv_key: str | None, agg_target_key: str | None) -> bool:
    if recv_key is None or agg_target_key is None:
        return True
    if recv_key == agg_target_key:
        return True
    return _root_key(recv_key) == _root_key(agg_target_key)


def _contains_global_agg(
    node: ast.AST,
    global_agg_vars: dict[str, tuple[str, str | None]],
    alias_map: dict[str, str],
) -> tuple[str, str | None] | None:
    if isinstance(node, ast.Name) and node.id in global_agg_vars:
        desc, tgt_key = global_agg_vars[node.id]
        return f"global aggregate variable `{node.id}` ({desc})", tgt_key
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            attr = sub.func.attr
            recv = sub.func.value
            if isinstance(recv, ast.Name) and recv.id in _AGG_MODULES and attr in _GLOBAL_AGG_FUNCS:
                if sub.args and not _is_causal_sliced_or_windowed(sub.args[0]):
                    if not isinstance(sub.args[0], (ast.Constant, ast.List, ast.Tuple)):
                        return f"`{recv.id}.{attr}(...)`", _base_expr_key(sub.args[0], alias_map)
            elif attr in _GLOBAL_AGG_METHODS:
                if not isinstance(
                    recv, (ast.Constant, ast.List, ast.Tuple)
                ) and not _is_causal_sliced_or_windowed(recv):
                    return f"`.{attr}()`", _base_expr_key(recv, alias_map)
    return None


def _is_roll_call(node: ast.AST) -> tuple[ast.AST, ast.AST] | None:
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Attribute) and node.func.attr == "roll":
        recv = node.func.value
        if isinstance(recv, ast.Name) and recv.id in ("np", "numpy", "jnp", "torch"):
            for kw in node.keywords:
                if kw.arg in ("axis", "dims"):
                    if not (isinstance(kw.value, ast.Constant) and kw.value.value == 0):
                        return None
            if len(node.args) >= 2:
                return node.args[0], node.args[1]
    return None


def _iter_scope_nodes(root: ast.AST) -> list[ast.AST]:
    """Collect nodes within a scope in source order without descending into nested defs/classes."""
    nodes: list[ast.AST] = []
    stack = list(reversed(list(ast.iter_child_nodes(root))))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        nodes.append(cur)
        stack.extend(reversed(list(ast.iter_child_nodes(cur))))
    return nodes


def _has_prefix_slice_mask(var_name: str, nodes: list[ast.AST], after_line: int) -> bool:
    for n in nodes:
        ln = getattr(n, "lineno", 0)
        if ln <= after_line:
            continue
        if isinstance(n, ast.Assign):
            for tgt in n.targets:
                if isinstance(tgt, ast.Subscript):
                    base = tgt.value
                    if isinstance(base, ast.Attribute) and base.attr in ("iloc", "loc"):
                        base = base.value
                    if isinstance(base, ast.Name) and base.id == var_name:
                        return True
            if (
                len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == var_name
                and isinstance(n.value, ast.Subscript)
                and isinstance(n.value.value, ast.Name)
                and n.value.value.id == var_name
                and isinstance(n.value.slice, ast.Slice)
                and n.value.slice.lower is not None
            ):
                return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def _emit(node: ast.AST, symbol: str, conf: str, msg: str) -> None:
        key = (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
        if key not in seen:
            seen.add(key)
            findings.append(
                {
                    "line": key[0],
                    "col": key[1],
                    "symbol": symbol,
                    "confidence": conf,
                    "message": msg,
                }
            )

    scopes: list[tuple[str, ast.AST, bool]] = [("<module>", tree, False)]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append((node.name, node, True))

    for sym, scope, is_fn in scopes:
        nodes = _iter_scope_nodes(scope)
        global_agg_vars: dict[str, tuple[str, str | None]] = {}
        alias_map: dict[str, str] = {}
        causal_score = 0
        has_fft = False
        pos_rolls = 0
        neg_rolls = 0
        shift_calls: list[ast.Call] = []
        binops: list[ast.BinOp] = []
        sliced_binop_ids: set[int] = set()
        binop_assigned_var: dict[int, str] = {}

        for sub in nodes:
            if (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.slice, ast.Slice)
                and sub.slice.lower is not None
            ):
                for inner in ast.walk(sub.value):
                    if isinstance(inner, ast.BinOp) and isinstance(inner.op, (ast.Sub, ast.Div)):
                        sliced_binop_ids.add(id(inner))

            if (
                isinstance(sub, ast.Assign)
                and len(sub.targets) == 1
                and isinstance(sub.targets[0], ast.Name)
            ):
                tgt = sub.targets[0].id
                agg_hit = _contains_global_agg(sub.value, {}, alias_map)
                if agg_hit is not None:
                    global_agg_vars[tgt] = agg_hit
                else:
                    global_agg_vars.pop(tgt, None)
                bk = _base_expr_key(sub.value, alias_map)
                if bk is not None:
                    alias_map[tgt] = bk
                for inner in ast.walk(sub.value):
                    if isinstance(inner, ast.BinOp) and isinstance(inner.op, (ast.Sub, ast.Div)):
                        binop_assigned_var[id(inner)] = tgt
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                attr = sub.func.attr
                if attr == "shift":
                    shift_calls.append(sub)
                if attr in _CAUSAL_CONTEXT_ATTRS:
                    causal_score += 1
                elif (
                    attr in ("Series", "DataFrame")
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id in ("pd", "pandas")
                ):
                    causal_score += 1
                if attr in _FFT_CALLS:
                    has_fft = True
                rc = _is_roll_call(sub)
                if rc is not None:
                    if _is_negative_literal(rc[1]):
                        neg_rolls += 1
                    elif not _is_nonpositive_literal(rc[1]):
                        pos_rolls += 1
            elif isinstance(sub, ast.keyword) and sub.arg in ("min_periods", "fillna"):
                causal_score += 1
            elif isinstance(sub, ast.Attribute) and sub.attr == "fillna":
                causal_score += 1
            elif isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Sub, ast.Div)):
                binops.append(sub)

        # Pattern 1A: .shift(k, fill_value=<global_agg>)
        for call in shift_calls:
            if any(kw.arg is not None and kw.arg not in _PANDAS_SHIFT_KWS for kw in call.keywords):
                continue
            periods_node = call.args[0] if call.args else None
            fill_node = None
            bad_axis = False
            for kw in call.keywords:
                if kw.arg == "periods":
                    periods_node = kw.value
                elif kw.arg == "fill_value":
                    fill_node = kw.value
                elif kw.arg == "axis":
                    if isinstance(kw.value, ast.Constant) and kw.value.value in (1, "columns"):
                        bad_axis = True
            if fill_node is None or bad_axis:
                continue
            if periods_node is not None and _is_nonpositive_literal(periods_node):
                continue
            agg_info = _contains_global_agg(fill_node, global_agg_vars, alias_map)
            if agg_info is not None:
                agg_desc, agg_target_key = agg_info
                recv_key = (
                    _base_expr_key(call.func.value, alias_map)
                    if isinstance(call.func, ast.Attribute)
                    else None
                )
                if not _keys_compatible(recv_key, agg_target_key):
                    continue
                _emit(
                    call,
                    sym,
                    "high",
                    f"Causal `.shift(...)` fills leading lags with full-series aggregate {agg_desc}, "
                    f"leaking future observations backward into early timestamps.",
                )

        # Pattern 1B: x - np.roll(x, k) in causal time-series context
        if (
            pos_rolls > 0
            and causal_score >= 2
            and not has_fft
            and not (pos_rolls > 0 and neg_rolls > 0)
        ):
            periodic = False
            if is_fn and isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name_l = scope.name.lower()
                doc_l = (ast.get_docstring(scope) or "").lower()
                if any(k in name_l or k in doc_l for k in _PERIODIC_KEYWORDS):
                    periodic = True
            if not periodic:
                for sub in binops:
                    if id(sub) in sliced_binop_ids:
                        continue
                    assigned_var = binop_assigned_var.get(id(sub))
                    if assigned_var is not None and _has_prefix_slice_mask(
                        assigned_var, nodes, getattr(sub, "lineno", 0)
                    ):
                        continue
                    for side_a, side_b in ((sub.left, sub.right), (sub.right, sub.left)):
                        rc = _is_roll_call(side_b)
                        if rc is None:
                            continue
                        rolled_arg, shift_expr = rc
                        if _is_nonpositive_literal(shift_expr):
                            continue
                        k_a = _base_expr_key(side_a, alias_map)
                        k_b = _base_expr_key(rolled_arg, alias_map)
                        if k_a is not None and k_b is not None and k_a == k_b:
                            _emit(
                                sub,
                                sym,
                                "high",
                                f"Circular `roll({k_b}, ...)` used in lagged difference/ratio inside a causal "
                                f"time-series routine wraps future end-of-series values into early indices.",
                            )
                            break

    findings.sort(key=lambda d: (d["line"], d["col"]))
    return findings


SELF_TEST_POSITIVES = [
    """
import pandas as pd

def compute_roc(close: pd.Series, lag: int = 10) -> pd.Series:
    lagged = close.shift(lag, fill_value=close.mean())
    return (close - lagged) / lagged
""",
    """
import numpy as np
import pandas as pd

def adaptive_volatility(prices: pd.Series, window: int = 10, fillna: bool = True) -> pd.Series:
    arr = prices.values
    step_vol = pd.Series(abs(prices - np.roll(prices, 1)))
    net_change = abs(arr - np.roll(arr, window))
    min_periods = 0 if fillna else window
    return net_change / step_vol.rolling(window, min_periods=min_periods).sum()
""",
    """
import numpy as np
import pandas as pd

def demeaned_lag(series: pd.Series) -> pd.Series:
    baseline = np.nanmedian(series)
    return series - series.shift(5, fill_value=baseline)
""",
]

SELF_TEST_NEGATIVES = [
    """
import pandas as pd

def compute_roc_causal(close: pd.Series, lag: int = 10) -> pd.Series:
    lagged = close.shift(lag)
    return (close - lagged) / lagged
""",
    """
import pandas as pd

def compute_roc_zero_fill(close: pd.Series, lag: int = 10) -> pd.Series:
    return close - close.shift(lag, fill_value=0.0)
""",
    """
import pandas as pd

def compute_roc_prefix_fill(close: pd.Series, lag: int = 10) -> pd.Series:
    return close - close.shift(lag, fill_value=close.iloc[:lag].mean())
""",
    """
import numpy as np

def periodic_laplacian_1d(u: np.ndarray, dx: float) -> np.ndarray:
    \"\"\"Finite-difference Laplacian on a periodic 1D domain.\"\"\"
    return (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) / (dx ** 2)
""",
    """
import pandas as pd

def test_transform_with_train_mean(test_series: pd.Series, train_series: pd.Series) -> pd.Series:
    return test_series - test_series.shift(1, fill_value=train_series.mean())
""",
    """
import numpy as np
import pandas as pd

def masked_roll_diff(prices: pd.Series, window: int = 5) -> pd.Series:
    arr = prices.values
    diff = arr - np.roll(arr, window)
    diff[:window] = np.nan
    return pd.Series(diff).rolling(window).mean()
""",
]
