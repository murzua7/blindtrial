"""Zero-token static detector for silent in-place mutation of caller input arrays via self.<attr> aliasing."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d11_aliased_input_inplace_mutation"
TITLE = "In-place arithmetic on self.<attr> aliased directly to an uncopied array parameter silently mutates caller data"
FAILURE_CLASS = "identity_violation"

_ARRAY_TYPE_TOKENS = ("ndarray", "tensor", "dataframe", "series", "matrix")
_IMMUTABLE_TYPE_TOKENS = (
    "int",
    "float",
    "bool",
    "str",
    "complex",
    "scalar",
    "number",
    "jax",
    "jnp",
)
_ARRAY_ATTRS = frozenset(
    {
        "shape",
        "ndim",
        "dtype",
        "T",
        "mean",
        "std",
        "var",
        "sum",
        "astype",
        "to_numpy",
        "values",
        "iloc",
        "loc",
        "transpose",
    }
)
_ARRAY_MODULE_FUNCS = frozenset(
    {
        "asarray",
        "asanyarray",
        "array",
        "matmul",
        "dot",
        "einsum",
        "mean",
        "std",
        "var",
        "cov",
        "corrcoef",
        "zeros_like",
        "ones_like",
        "empty_like",
        "reshape",
        "transpose",
        "concatenate",
        "stack",
        "vstack",
        "hstack",
        "svd",
        "qr",
        "cholesky",
        "solve",
        "inv",
        "eigh",
        "eig",
        "tensor",
        "from_numpy",
    }
)
_INPLACE_PREFIXES = (
    "update",
    "mutate",
    "modify",
    "inplace",
    "add_",
    "set_",
    "append",
    "extend",
    "push",
    "pop",
    "reset",
    "clear",
    "accumulate",
)
_COPY_CALLS = frozenset(
    {
        "copy",
        "deepcopy",
        "clone",
        "array",
        "tensor",
        "astype",
        "to_numpy",
        "flatten",
        "zeros_like",
        "ones_like",
        "empty_like",
    }
)


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        parts = [node.func.attr]
        cur = node.func.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _var_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return f"self.{node.attr}"
    return None


def _is_copy_expr(expr: ast.AST) -> bool:
    if isinstance(expr, ast.BinOp):
        return True
    if isinstance(expr, ast.Call):
        cn = _call_name(expr)
        short = cn.split(".")[-1]
        if short == "array":
            for kw in expr.keywords:
                if (
                    kw.arg == "copy"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is False
                ):
                    return False
            return True
        if short == "asarray":
            for kw in expr.keywords:
                if (
                    kw.arg == "copy"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    return True
            return False
        if short in _COPY_CALLS:
            return True
    return False


def _uses_self_copy_flag(fn: ast.AST) -> bool:
    for n in ast.walk(fn):
        if (
            isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id == "self"
            and n.attr in ("copy", "_copy", "inplace", "_inplace", "in_place")
        ):
            return True
    return False


def _has_jax_import(tree: ast.AST) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for alias in n.names:
                if alias.name == "jax" or alias.name.startswith("jax."):
                    return True
        elif isinstance(n, ast.ImportFrom):
            if n.module and (n.module == "jax" or n.module.startswith("jax.")):
                return True
    return False


def _has_array_evidence(
    fn: ast.AST,
    var_names: set[str],
    attr_names: set[str],
    params: dict[str, ast.arg],
    file_uses_jax: bool,
) -> bool:
    for vn in var_names:
        arg = params.get(vn)
        if arg and arg.annotation:
            ann = ast.unparse(arg.annotation).lower()
            if any(tok in ann for tok in _IMMUTABLE_TYPE_TOKENS) and not any(
                tok in ann for tok in _ARRAY_TYPE_TOKENS
            ):
                return False
            if "jax" in ann or "jnp" in ann:
                return False
            if any(tok in ann for tok in _ARRAY_TYPE_TOKENS) or "array" in ann:
                return True

    saw_jax_use = False
    saw_mutable_use = False
    for n in ast.walk(fn):
        if isinstance(n, ast.Attribute) and n.attr in _ARRAY_ATTRS:
            k = _var_key(n.value)
            if k in var_names or k in attr_names:
                saw_mutable_use = True
        if isinstance(n, ast.Call):
            cn = _call_name(n)
            short = cn.split(".")[-1]
            if cn.startswith(("jnp.", "jax.")):
                for a in n.args:
                    k = _var_key(a)
                    if k in var_names or k in attr_names:
                        saw_jax_use = True
            elif (
                cn.startswith(("np.", "numpy.", "torch.", "pd.", "scipy."))
                and short in _ARRAY_MODULE_FUNCS
            ):
                for a in n.args:
                    k = _var_key(a)
                    if k in var_names or k in attr_names:
                        saw_mutable_use = True
    if file_uses_jax and saw_jax_use:
        return False
    return saw_mutable_use


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    file_uses_jax = _has_jax_import(tree)
    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        fname = node.name.lower()
        if (
            fname.endswith("_")
            or "inplace" in fname
            or any(fname.startswith(p) for p in _INPLACE_PREFIXES)
        ):
            continue
        all_args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        param_names = [a.arg for a in all_args]
        if any(p in ("copy", "inplace", "in_place") for p in param_names):
            continue
        if not param_names or param_names[0] != "self":
            continue
        if _uses_self_copy_flag(node):
            continue
        params = {a.arg: a for a in all_args[1:]}
        if not params:
            continue

        def handle_assign_pair(
            tgt: ast.AST,
            val: ast.AST,
            aliases: dict[str, str],
            uncopied: set[str],
        ) -> None:
            tk = _var_key(tgt)
            vk = _var_key(val)
            aliased_from: str | None = None
            if vk and vk in uncopied:
                aliased_from = vk
            elif (
                isinstance(val, ast.Call)
                and _call_name(val).split(".")[-1] == "asarray"
                and not _is_copy_expr(val)
                and val.args
            ):
                ak = _var_key(val.args[0])
                if ak and ak in uncopied:
                    aliased_from = ak

            if tk and tk in uncopied:
                if _is_copy_expr(val) or (aliased_from is None and vk != tk):
                    uncopied.discard(tk)
            if tk and tk.startswith("self."):
                if aliased_from is not None:
                    aliases[tk] = aliased_from
                else:
                    aliases.pop(tk, None)

        def scan_stmts(
            stmts: list[ast.stmt],
            aliases: dict[str, str],
            uncopied: set[str],
        ) -> tuple[dict[str, str], set[str]]:
            for stmt in stmts:
                if isinstance(stmt, ast.Assign):
                    pairs: list[tuple[ast.AST, ast.AST]] = []
                    for tgt in stmt.targets:
                        if isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(
                            stmt.value, (ast.Tuple, ast.List)
                        ):
                            if len(tgt.elts) == len(stmt.value.elts):
                                pairs.extend(zip(tgt.elts, stmt.value.elts, strict=False))
                        else:
                            pairs.append((tgt, stmt.value))
                    for tgt_p, val_p in pairs:
                        handle_assign_pair(tgt_p, val_p, aliases, uncopied)
                elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                    handle_assign_pair(stmt.target, stmt.value, aliases, uncopied)
                elif isinstance(stmt, ast.AugAssign) and isinstance(
                    stmt.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv)
                ):
                    tk = _var_key(stmt.target)
                    if tk and tk in aliases:
                        orig_param = aliases[tk]
                        if _has_array_evidence(node, {orig_param}, {tk}, params, file_uses_jax):
                            key = (stmt.lineno, stmt.col_offset)
                            if key not in seen:
                                seen.add(key)
                                findings.append(
                                    {
                                        "line": stmt.lineno,
                                        "col": stmt.col_offset,
                                        "symbol": f"{tk} (aliases {orig_param})",
                                        "confidence": "high",
                                        "message": (
                                            f"In-place arithmetic on '{tk}' mutates the caller's input array "
                                            f"'{orig_param}' because '{tk}' was aliased to '{orig_param}' without copying; "
                                            f"use out-of-place assignment or copy '{orig_param}' first."
                                        ),
                                    }
                                )
                elif isinstance(stmt, ast.If):
                    a1, u1 = scan_stmts(stmt.body, dict(aliases), set(uncopied))
                    if stmt.orelse:
                        a2, u2 = scan_stmts(stmt.orelse, dict(aliases), set(uncopied))
                        aliases = {k: v for k, v in aliases.items() if k in a1 or k in a2}
                        uncopied = u1 | u2
                    else:
                        aliases = dict(aliases)
                elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                    for field in ("body", "orelse"):
                        child = getattr(stmt, field, None)
                        if isinstance(child, list):
                            scan_stmts(child, dict(aliases), set(uncopied))
                elif isinstance(stmt, ast.Try) or (
                    hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)
                ):
                    scan_stmts(stmt.body, dict(aliases), set(uncopied))
                    for h in stmt.handlers:
                        scan_stmts(h.body, dict(aliases), set(uncopied))
                    if stmt.orelse:
                        scan_stmts(stmt.orelse, dict(aliases), set(uncopied))
                    if stmt.finalbody:
                        scan_stmts(stmt.finalbody, dict(aliases), set(uncopied))
            return aliases, uncopied

        scan_stmts(node.body, {}, set(params.keys()))

    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np
class LinearModel:
    def fit(self, X: np.ndarray, center: bool = True):
        self.X = X
        self.n, self.d = X.shape
        if center:
            self.X -= X.mean(axis=0, keepdims=True)
        return self
""",
    """
import numpy as np
class Standardizer:
    def transform(self, data):
        self.data, self.n = data, data.shape[0]
        self.data /= self.data.std(axis=0, keepdims=True)
        return self.data
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np
class LinearModelFixed:
    def fit(self, X: np.ndarray, center: bool = True):
        self.X = X.copy()
        if center:
            self.X -= X.mean(axis=0, keepdims=True)
        return self
""",
    """
import numpy as np
class OutOfPlaceModel:
    def fit(self, X: np.ndarray):
        self.X = X
        self.X = self.X - X.mean(axis=0, keepdims=True)
        return self
""",
    """
class ScalarCounter:
    def run(self, total: int):
        self.total = total
        self.total += 1
        return self.total
""",
    """
import numpy as np
class ExplicitCopyOption:
    def fit(self, X: np.ndarray, copy: bool = True):
        self.X = X.copy() if copy else X
        self.X -= X.mean(axis=0, keepdims=True)
        return self
""",
    """
import numpy as np
class ScalarPhysicsTimer:
    def advance(self, t):
        self.t = t
        val = np.sin(self.t)
        self.t += 0.1
        return val
""",
    """
import jax.numpy as jnp
class JaxImmutableModel:
    def fit(self, X):
        self.X = X
        self.X -= jnp.mean(X, axis=0)
        return self
""",
    """
import numpy as np
class SklearnStyleScaler:
    def __init__(self, copy=True):
        self.copy = copy
    def fit(self, X: np.ndarray):
        if self.copy:
            X = X.copy()
        self.X = X
        self.X -= X.mean(axis=0)
        return self
""",
]
