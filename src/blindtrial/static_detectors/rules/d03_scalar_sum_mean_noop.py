"""Detector d03_scalar_sum_mean_noop: 0-D scalar sum-accumulator .mean() no-op."""

from __future__ import annotations

import ast
import re
from typing import Any

DETECTOR_ID: str = "d03_scalar_sum_mean_noop"
TITLE: str = "Zero-Dimensional Scalar Sum-Accumulator .mean() No-Op"
FAILURE_CLASS: str = "formula_or_lag"

_DEFAULT_ARRAY_MODS = frozenset({"np", "numpy", "torch", "jnp", "jax", "tf"})
_FULL_SUM_NAMES = frozenset({"sum", "nansum", "reduce_sum"})
_OTHER_FULL_REDUCE_NAMES = frozenset({"mean", "nanmean", "prod", "min", "max", "reduce_mean"})
_MEAN_NAMES = frozenset({"mean", "nanmean", "reduce_mean"})
_PANDAS_WINDOW_METHODS = frozenset(
    {
        "groupby",
        "rolling",
        "expanding",
        "resample",
        "ewm",
        "pivot",
        "pivot_table",
        "crosstab",
    }
)
_DF_NAME_RE = re.compile(
    r"(?:^|_)(?:df|dfs|dataframe|frame|table|panel|grouped|groups|groupby|pivot)(?:$|_|[0-9])",
    re.IGNORECASE,
)


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<expr>"


def _call_root(node: ast.AST) -> str | None:
    cur = node
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _has_axis_kw(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg in ("axis", "dim", "axes"):
            if not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                return True
    return False


def _expr_uses_array_mod(node: ast.AST, array_mods: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
            if sub.value.id in array_mods:
                return True
    return False


def _looks_like_pandas_receiver(recv: ast.AST) -> bool:
    for sub in ast.walk(recv):
        if isinstance(sub, ast.Attribute) and sub.attr in _PANDAS_WINDOW_METHODS:
            return True
    base = _call_root(recv.value) if isinstance(recv, ast.Subscript) else _call_root(recv)
    if base and _DF_NAME_RE.search(base):
        return True
    return False


def _is_full_reduction(
    node: ast.AST,
    array_mods: set[str],
    has_pandas: bool,
    tensor_vars: set[str],
    require_tensor_provenance: bool = False,
) -> tuple[bool, bool]:
    """Returns (is_full_0d_reduction, is_sum_reduction)."""
    if not isinstance(node, ast.Call) or _has_axis_kw(node):
        return (False, False)

    fn = node.func
    if isinstance(fn, ast.Attribute):
        attr = fn.attr
        is_sum = attr in _FULL_SUM_NAMES
        is_other = attr in _OTHER_FULL_REDUCE_NAMES
        if not (is_sum or is_other):
            return (False, False)
        if isinstance(fn.value, ast.Name) and fn.value.id in array_mods:
            if len(node.args) == 1:
                return (True, is_sum)
            return (False, False)
        if len(node.args) == 0:
            recv = fn.value
            if _looks_like_pandas_receiver(recv):
                return (False, False)
            if not has_pandas and not require_tensor_provenance:
                return (True, is_sum)
            base = _call_root(recv.value) if isinstance(recv, ast.Subscript) else _call_root(recv)
            if base in tensor_vars or _expr_uses_array_mod(recv, array_mods):
                return (True, is_sum)
    return (False, False)


def _is_scalar_expr(
    node: ast.AST,
    scalar_vars: set[str],
    array_mods: set[str],
    has_pandas: bool,
    tensor_vars: set[str],
) -> tuple[bool, bool]:
    """Returns (is_provably_0d_scalar, contains_full_sum)."""
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float, complex))
        and not isinstance(node.value, bool)
    ):
        return (True, False)
    if isinstance(node, ast.Name):
        return (node.id in scalar_vars, False)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_scalar_expr(node.operand, scalar_vars, array_mods, has_pandas, tensor_vars)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)
    ):
        l_ok, l_sum = _is_scalar_expr(node.left, scalar_vars, array_mods, has_pandas, tensor_vars)
        r_ok, r_sum = _is_scalar_expr(node.right, scalar_vars, array_mods, has_pandas, tensor_vars)
        return (l_ok and r_ok, l_sum or r_sum)
    red_ok, is_sum = _is_full_reduction(node, array_mods, has_pandas, tensor_vars)
    if red_ok:
        return (True, is_sum)
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in ("float", "int", "len", "abs"):
            return (True, False)
        if isinstance(fn, ast.Attribute) and fn.attr in ("item", "numel"):
            return (True, False)
    return (False, False)


def _match_mean_call(
    call: ast.Call,
    target_vars: set[str],
    array_mods: set[str],
    has_pandas: bool,
    tensor_vars: set[str],
) -> str | None:
    fn = call.func
    if not isinstance(fn, ast.Attribute) or fn.attr not in _MEAN_NAMES:
        return None
    if isinstance(fn.value, ast.Name) and fn.value.id in array_mods and len(call.args) >= 1:
        arg = call.args[0]
        if isinstance(arg, ast.Name) and arg.id in target_vars:
            return arg.id
        is_red, is_sum = _is_full_reduction(
            arg, array_mods, has_pandas, tensor_vars, require_tensor_provenance=True
        )
        if is_red and is_sum:
            return _safe_unparse(arg)
    elif len(call.args) == 0:
        if isinstance(fn.value, ast.Name) and fn.value.id in target_vars:
            return fn.value.id
        is_red, is_sum = _is_full_reduction(
            fn.value, array_mods, has_pandas, tensor_vars, require_tensor_provenance=True
        )
        if is_red and is_sum:
            return _safe_unparse(fn.value)
    return None


def _collect_binding_names(target: ast.AST) -> set[str]:
    out: set[str] = set()
    for sub in ast.walk(target):
        if isinstance(sub, ast.Name):
            out.add(sub.id)
    return out


def _iter_scope_nodes(body: list[ast.stmt]) -> Any:
    stack: list[ast.AST] = list(body)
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

    has_pandas = False
    has_array_import = False
    array_mods = set(_DEFAULT_ARRAY_MODS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root == "pandas":
                    has_pandas = True
                if root in _DEFAULT_ARRAY_MODS:
                    has_array_import = True
                    array_mods.add(alias.asname or root)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root == "pandas":
                has_pandas = True
            if root in _DEFAULT_ARRAY_MODS:
                has_array_import = True

    if not has_array_import:
        return []

    findings: list[dict[str, Any]] = []

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        nodes = list(_iter_scope_nodes(fn.body))
        untrusted_init: set[str] = {
            arg.arg for arg in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
        }
        if fn.args.vararg:
            untrusted_init.add(fn.args.vararg.arg)
        if fn.args.kwarg:
            untrusted_init.add(fn.args.kwarg.arg)

        for sub in nodes:
            if isinstance(sub, (ast.For, ast.AsyncFor)):
                untrusted_init |= _collect_binding_names(sub.target)
            elif isinstance(sub, (ast.With, ast.AsyncWith)):
                for item in sub.items:
                    if item.optional_vars is not None:
                        untrusted_init |= _collect_binding_names(item.optional_vars)
            elif isinstance(sub, ast.ExceptHandler) and isinstance(sub.name, str):
                untrusted_init.add(sub.name)

        tensor_vars: set[str] = set()
        for sub in nodes:
            if (
                isinstance(sub, ast.Assign)
                and len(sub.targets) == 1
                and isinstance(sub.targets[0], ast.Name)
            ):
                val_txt = _safe_unparse(sub.value)
                if _expr_uses_array_mod(sub.value, array_mods) and not any(
                    tok in val_txt
                    for tok in ("DataFrame", "read_csv", "read_parquet", "read_excel", "pivot")
                ):
                    tensor_vars.add(sub.targets[0].id)

        writes: dict[str, list[tuple[str, ast.AST]]] = {}
        subscript_mutated: set[str] = set()
        for sub in nodes:
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name):
                        writes.setdefault(tgt.id, []).append(("assign", sub.value))
                    elif isinstance(tgt, ast.Subscript):
                        root_opt: str | None = _call_root(tgt.value)
                        root = root_opt or ''
                        if root:
                            subscript_mutated.add(root)
                    else:
                        untrusted_init |= _collect_binding_names(tgt)
            elif (
                isinstance(sub, ast.AnnAssign)
                and isinstance(sub.target, ast.Name)
                and sub.value is not None
            ):
                writes.setdefault(sub.target.id, []).append(("assign", sub.value))
            elif isinstance(sub, ast.AugAssign):
                if isinstance(sub.target, ast.Name):
                    writes.setdefault(sub.target.id, []).append(("aug", sub.value))
                elif isinstance(sub.target, ast.Subscript):
                    root_opt2: str | None = _call_root(sub.target.value)
                    root = root_opt2 or ''
                    if root:
                        subscript_mutated.add(root)

        provably_scalar: set[str] = set()
        has_sum_source: set[str] = set()
        for _ in range(4):
            for var, wlist in writes.items():
                if var in subscript_mutated or var in untrusted_init:
                    continue
                has_base_init = False
                all_ok = True
                saw_sum = False
                for kind, val in wlist:
                    if kind == "assign":
                        ok_base, is_s_base = _is_scalar_expr(
                            val, provably_scalar - {var}, array_mods, has_pandas, tensor_vars
                        )
                        if ok_base:
                            has_base_init = True
                            if is_s_base:
                                saw_sum = True
                            continue
                    ok, is_s = _is_scalar_expr(
                        val, provably_scalar | {var}, array_mods, has_pandas, tensor_vars
                    )
                    if not ok:
                        all_ok = False
                        break
                    if is_s:
                        saw_sum = True
                if all_ok and has_base_init:
                    provably_scalar.add(var)
                    if saw_sum:
                        has_sum_source.add(var)

        targets = provably_scalar & has_sum_source
        for sub in nodes:
            if isinstance(sub, ast.Call):
                matched = _match_mean_call(sub, targets, array_mods, has_pandas, tensor_vars)
                if matched is not None:
                    findings.append(
                        {
                            "line": sub.lineno,
                            "col": sub.col_offset,
                            "symbol": fn.name,
                            "confidence": "high",
                            "message": (
                                f"`{_safe_unparse(sub)}` calls `.mean()` on `{matched}`, which is "
                                f"provably a 0-D scalar built from full-reduction `.sum()` calls; "
                                f"`.mean()` on a 0-D scalar is a no-op returning the raw O(N) sum "
                                f"instead of the sample mean."
                            ),
                        }
                    )

    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
import torch
def nll_loss(log_f, log_s, uncens, cens, k):
    ll = 0.0
    for g in range(k):
        f = torch.log(log_f[:, g])
        s = torch.log(log_s[:, g])
        ll += f[uncens].sum() + s[cens].sum()
    return -ll.mean()
""",
    """
import numpy as np
def batch_loss(errors):
    total = np.sum(errors ** 2)
    return np.mean(total)
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
import torch
def nll_loss_fixed(log_f, log_s, uncens, cens, k, n):
    ll = 0.0
    for g in range(k):
        f = torch.log(log_f[:, g])
        s = torch.log(log_s[:, g])
        ll += f[uncens].sum() + s[cens].sum()
    return -ll / float(k * n)
""",
    """
import torch
def feature_sum_then_batch_mean(x):
    loss = 0.0
    for g in range(3):
        loss += x[:, g, :].sum(dim=-1)
    return loss.mean()
""",
    """
import torch
def tensor_broadcast_accum(xs):
    acc = 0.0
    for x in xs:
        acc += torch.log(x)
    return acc.mean()
""",
    """
import pandas as pd
def mean_of_column_sums(data):
    df = pd.DataFrame(data)
    return df.sum().mean()
""",
    """
import numpy as np
def helper_df_no_pandas_import(df):
    return df.sum().mean()
""",
    """
import torch
def loop_tensor_plus_scalar_sum(tensors, mask):
    out = []
    for x in tensors:
        x = x + mask.sum()
        out.append(x.mean())
    return out
""",
]
