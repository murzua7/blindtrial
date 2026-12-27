"""Zero-token static detector for 1D NumPy transpose outer-product collapse and silent scalar-to-matrix broadcasting."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d11_1d_transpose_outer_product"
TITLE = "1D vector transpose product (u @ v.T or v.T @ v added to 2D matrix) silently collapses outer product to scalar"
FAILURE_CLASS = "identity_violation"

_REDUCTION_FUNCS = frozenset(
    {"mean", "sum", "std", "var", "median", "min", "max", "nanmean", "nansum"}
)
_ARRAY_MODS = ("np.", "numpy.", "jnp.", "torch.")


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


def _unwrap_transpose(node: ast.AST) -> ast.AST | None:
    if isinstance(node, ast.Attribute) and node.attr == "T":
        return node.value
    if isinstance(node, ast.Call):
        cn = _call_name(node)
        short = cn.split(".")[-1]
        if short == "transpose":
            if isinstance(node.func, ast.Attribute) and not node.args and not node.keywords:
                return node.func.value
            if len(node.args) == 1 and not node.keywords:
                return node.args[0]
    return None


def _has_keepdims_true(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg in ("keepdims", "keepdim"):
            if isinstance(kw.value, ast.Constant):
                return bool(kw.value.value)
            return True
    return False


def _is_non_1d_reshape_or_expand(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Subscript):
        sl = expr.slice
        if isinstance(sl, ast.Tuple):
            for elt in sl.elts:
                if (isinstance(elt, ast.Constant) and elt.value is None) or (
                    isinstance(elt, ast.Attribute) and elt.attr == "newaxis"
                ):
                    return True
    if isinstance(expr, ast.Call):
        cn = _call_name(expr)
        short = cn.split(".")[-1]
        if short in {"atleast_2d", "expand_dims", "unsqueeze", "matrix", "asmatrix"}:
            return True
        if short in {"reshape", "view"}:
            shape_args = expr.args[1:] if cn.startswith(_ARRAY_MODS) else expr.args
            if len(shape_args) >= 2:
                return True
            if (
                len(shape_args) == 1
                and isinstance(shape_args[0], (ast.Tuple, ast.List))
                and len(shape_args[0].elts) >= 2
            ):
                return True
    return False


def _is_explicit_2d_reshape(expr: ast.AST, vars_1d: set[str]) -> bool:
    if isinstance(expr, ast.Subscript):
        sl = expr.slice
        if isinstance(sl, ast.Tuple) and len(sl.elts) == 2:
            k = _var_key(expr.value)
            if k and k in vars_1d:
                for elt in sl.elts:
                    if (isinstance(elt, ast.Constant) and elt.value is None) or (
                        isinstance(elt, ast.Attribute) and elt.attr == "newaxis"
                    ):
                        return True
    if isinstance(expr, ast.Call):
        cn = _call_name(expr)
        short = cn.split(".")[-1]
        if short in {"matrix", "asmatrix"}:
            return True
        if short in {"atleast_2d", "expand_dims", "unsqueeze"}:
            target = (
                expr.args[0]
                if (cn.startswith(_ARRAY_MODS) and expr.args)
                else (expr.func.value if isinstance(expr.func, ast.Attribute) else None)
            )
            tk = _var_key(target) if target is not None else None
            if tk and tk in vars_1d:
                return True
        if short in {"reshape", "view"}:
            shape_args = expr.args[1:] if cn.startswith(_ARRAY_MODS) else expr.args
            if len(shape_args) == 2:
                return True
            if (
                len(shape_args) == 1
                and isinstance(shape_args[0], (ast.Tuple, ast.List))
                and len(shape_args[0].elts) == 2
            ):
                return True
    return False


def _is_2d_expr(expr: ast.AST, vars_2d: set[str], vars_1d: set[str] | None = None) -> bool:
    v1 = vars_1d or set()
    k = _var_key(expr)
    if k and k in vars_2d:
        return True
    if _is_explicit_2d_reshape(expr, v1):
        return True
    if isinstance(expr, ast.Call):
        cn = _call_name(expr)
        short = cn.split(".")[-1]
        if short in {"eye", "identity", "cov", "corrcoef", "outer"}:
            return True
        if short in {"zeros", "ones", "empty", "full"} and expr.args:
            if isinstance(expr.args[0], (ast.Tuple, ast.List)) and len(expr.args[0].elts) == 2:
                return True
            if (
                short in {"zeros", "ones", "empty"}
                and cn.startswith("torch.")
                and len(expr.args) == 2
                and all(
                    isinstance(a, ast.Name)
                    or (
                        isinstance(a, ast.Constant)
                        and isinstance(a.value, int)
                        and not isinstance(a.value, bool)
                    )
                    for a in expr.args
                )
            ):
                return True
    if isinstance(expr, ast.BinOp):
        if isinstance(expr.op, ast.MatMult):
            tl = _unwrap_transpose(expr.left)
            tr = _unwrap_transpose(expr.right)
            left_2d = _is_2d_expr(tl if tl is not None else expr.left, vars_2d, v1)
            right_2d = _is_2d_expr(tr if tr is not None else expr.right, vars_2d, v1)
            if left_2d and right_2d:
                return True
        elif isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            return _is_2d_expr(expr.left, vars_2d, v1) or _is_2d_expr(expr.right, vars_2d, v1)
    if isinstance(expr, ast.UnaryOp):
        return _is_2d_expr(expr.operand, vars_2d, v1)
    return False


def _has_single_axis_arg(expr: ast.Call, is_mod_call: bool) -> bool:
    for kw in expr.keywords:
        if kw.arg in ("axis", "dim"):
            if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                return False
            if isinstance(kw.value, (ast.Tuple, ast.List)):
                return len(kw.value.elts) == 1
            return True
    axis_pos = 1 if is_mod_call else 0
    if (is_mod_call and len(expr.args) > axis_pos) or (
        not is_mod_call and isinstance(expr.func, ast.Attribute) and len(expr.args) > axis_pos
    ):
        arg = expr.args[axis_pos]
        if isinstance(arg, ast.Constant) and arg.value is None:
            return False
        if isinstance(arg, (ast.Tuple, ast.List)):
            return len(arg.elts) == 1
        return True
    return False


def _is_1d_expr(expr: ast.AST, vars_1d: set[str], vars_2d: set[str]) -> bool:
    if _is_non_1d_reshape_or_expand(expr) or _is_2d_expr(expr, vars_2d, vars_1d):
        return False
    k = _var_key(expr)
    if k and k in vars_1d:
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return _is_1d_expr(expr.operand, vars_1d, vars_2d)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        l1 = _is_1d_expr(expr.left, vars_1d, vars_2d)
        r1 = _is_1d_expr(expr.right, vars_1d, vars_2d)
        if (
            (l1 or r1)
            and not _is_2d_expr(expr.left, vars_2d, vars_1d)
            and not _is_2d_expr(expr.right, vars_2d, vars_1d)
            and not _is_non_1d_reshape_or_expand(expr.left)
            and not _is_non_1d_reshape_or_expand(expr.right)
        ):
            return True
    if isinstance(expr, ast.Call):
        cn = _call_name(expr)
        short = cn.split(".")[-1]
        if short in {"arange", "linspace", "logspace", "geomspace", "ravel"}:
            return True
        if short == "flatten":
            # Exclude PyTorch x.flatten(1) / torch.flatten(x, start_dim=1) which returns 2D+
            is_mod = cn.startswith(_ARRAY_MODS)
            if is_mod:
                if len(expr.args) == 1 and not expr.keywords:
                    return True
            else:
                if not expr.args and all(kw.arg == "order" for kw in expr.keywords):
                    return True
            return False
        if short in {"zeros", "ones", "empty", "full"} and expr.args:
            if short in {"zeros", "ones", "empty"} and len(expr.args) >= 2:
                return False
            shape_arg = expr.args[0]
            if (
                isinstance(shape_arg, ast.Constant)
                and isinstance(shape_arg.value, int)
                and not isinstance(shape_arg.value, bool)
            ):
                return True
            if isinstance(shape_arg, (ast.Tuple, ast.List)) and len(shape_arg.elts) == 1:
                return True
            if isinstance(shape_arg, ast.Name) and not any(
                tok in shape_arg.id.lower() for tok in ("shape", "shp", "size", "dim")
            ):
                return True
        if short in _REDUCTION_FUNCS:
            is_mod_call = cn.startswith(_ARRAY_MODS)
            if _has_single_axis_arg(expr, is_mod_call) and not _has_keepdims_true(expr):
                target = (
                    expr.args[0]
                    if (is_mod_call and expr.args)
                    else (expr.func.value if isinstance(expr.func, ast.Attribute) else None)
                )
                if target is not None and _is_2d_expr(target, vars_2d, vars_1d):
                    return True
    return False


def _match_1d_transpose_product(
    expr: ast.AST, vars_1d: set[str]
) -> tuple[str, ast.AST, str] | None:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.MatMult):
        lt = _unwrap_transpose(expr.left)
        rt = _unwrap_transpose(expr.right)
        if lt is None and rt is not None:
            lk, rk = _var_key(expr.left), _var_key(rt)
            if lk in vars_1d and rk in vars_1d:
                return ("outer_1d", expr, f"{lk} @ {rk}.T")
        if lt is not None and rt is None:
            lk, rk = _var_key(lt), _var_key(expr.right)
            if lk in vars_1d and rk in vars_1d:
                return ("inner_1d", expr, f"{lk}.T @ {rk}")
    if isinstance(expr, ast.Call):
        cn = _call_name(expr)
        short = cn.split(".")[-1]
        if short in {"matmul", "dot"} and len(expr.args) == 2:
            a, b = expr.args
            lt, rt = _unwrap_transpose(a), _unwrap_transpose(b)
            if lt is None and rt is not None:
                lk, rk = _var_key(a), _var_key(rt)
                if lk in vars_1d and rk in vars_1d:
                    return ("outer_1d", expr, f"{short}({lk}, {rk}.T)")
            if lt is not None and rt is None:
                lk, rk = _var_key(lt), _var_key(b)
                if lk in vars_1d and rk in vars_1d:
                    return ("inner_1d", expr, f"{short}({lk}.T, {rk})")
    return None


def _extract_scaled_1d_product(
    expr: ast.AST, vars_1d: set[str], vars_2d: set[str]
) -> tuple[str, ast.AST, str] | None:
    res = _match_1d_transpose_product(expr, vars_1d)
    if res is not None:
        return res
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Mult, ast.Div)):
        # Multiplying scalar inner product by a 2D matrix (e.g. (v.T @ v) * np.eye(d)) is intentional.
        if _is_2d_expr(expr.left, vars_2d, vars_1d) or _is_2d_expr(expr.right, vars_2d, vars_1d):
            return None
        left_hit = _extract_scaled_1d_product(expr.left, vars_1d, vars_2d)
        if left_hit is not None:
            return left_hit
        return _extract_scaled_1d_product(expr.right, vars_1d, vars_2d)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return _extract_scaled_1d_product(expr.operand, vars_1d, vars_2d)
    return None


def _collect_add_terms(expr: ast.AST) -> list[ast.AST]:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        return _collect_add_terms(expr.left) + _collect_add_terms(expr.right)
    return [expr]


def _stmt_exprs(stmt: ast.stmt) -> list[ast.AST]:
    """Return header/direct expressions of stmt without descending into child statement blocks."""
    if isinstance(stmt, (ast.If, ast.While)):
        return [stmt.test]
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return [stmt.iter]
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return [item.context_expr for item in stmt.items]
    if isinstance(stmt, (ast.Try, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return []
    if hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar):
        return []
    if hasattr(ast, "Match") and isinstance(stmt, ast.Match):
        return [stmt.subject]
    return [stmt]


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def analyze_func(
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        cls_1d: set[str],
        cls_2d: set[str],
    ) -> None:
        init_1d = set(cls_1d)
        init_2d = set(cls_2d)

        # Pre-scan 2-tuple shape unpacks (`n, d = X.shape`) inside fn (excluding nested defs)
        def prescan(stmts: list[ast.stmt]) -> None:
            for s in stmts:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(s, ast.Assign) and len(s.targets) == 1:
                    tgt = s.targets[0]
                    if (
                        isinstance(tgt, (ast.Tuple, ast.List))
                        and len(tgt.elts) == 2
                        and isinstance(s.value, ast.Attribute)
                        and s.value.attr == "shape"
                    ):
                        k = _var_key(s.value.value)
                        if k:
                            init_2d.add(k)
                            init_1d.discard(k)
                for field in ("body", "orelse", "finalbody"):
                    child = getattr(s, field, None)
                    if isinstance(child, list):
                        prescan(child)
                if isinstance(s, ast.Try) or (
                    hasattr(ast, "TryStar") and isinstance(s, ast.TryStar)
                ):
                    for h in s.handlers:
                        prescan(h.body)

        prescan(fn.body)

        def check_expr(root_expr: ast.AST, vars_1d: set[str], vars_2d: set[str]) -> None:
            for sub in ast.walk(root_expr):
                # Pattern A: u @ v.T on provably 1D vectors (always an outer-product mistake)
                m_outer = _match_1d_transpose_product(sub, vars_1d)
                if m_outer is not None and m_outer[0] == "outer_1d":
                    key = (int(getattr(sub, "lineno", 0)), int(getattr(sub, "col_offset", 0)))
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            {
                                "line": int(getattr(sub, "lineno", 0)),
                                "col": int(getattr(sub, "col_offset", 0)),
                                "symbol": m_outer[2],
                                "confidence": "high",
                                "message": (
                                    f"'{m_outer[2]}' on 1D vector(s) evaluates to a scalar inner product "
                                    f"because .T is a no-op on 1D arrays; use np.outer() or reshape to 2D."
                                ),
                            }
                        )
                # Pattern B: (v.T @ v) added directly to a 2D matrix (silent scalar broadcast to all entries)
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Add, ast.Sub)):
                    terms = _collect_add_terms(sub)
                    if any(_is_2d_expr(t, vars_2d, vars_1d) for t in terms):
                        for t in terms:
                            m_in = _extract_scaled_1d_product(t, vars_1d, vars_2d)
                            if m_in is not None:
                                hit = m_in[1]
                                key = (int(getattr(hit, "lineno", 0)), int(getattr(hit, "col_offset", 0)))
                                if key not in seen:
                                    seen.add(key)
                                    findings.append(
                                        {
                                            "line": int(getattr(hit, "lineno", 0)),
                                            "col": int(getattr(hit, "col_offset", 0)),
                                            "symbol": m_in[2],
                                            "confidence": "high",
                                            "message": (
                                                f"1D transpose product '{m_in[2]}' evaluates to a scalar and "
                                                f"silently broadcasts into every entry (including off-diagonals) "
                                                f"of a 2D matrix; use np.outer() for the rank-1 update."
                                            ),
                                        }
                                    )

        def walk_block(
            stmts: list[ast.stmt],
            vars_1d: set[str],
            vars_2d: set[str],
        ) -> tuple[set[str], set[str]]:
            v1 = set(vars_1d)
            v2 = set(vars_2d)
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue

                for expr in _stmt_exprs(stmt):
                    check_expr(expr, v1, v2)

                if isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, (ast.Add, ast.Sub)):
                    tk = _var_key(stmt.target)
                    if tk and tk in v2:
                        for t in _collect_add_terms(stmt.value):
                            m_in = _extract_scaled_1d_product(t, v1, v2)
                            if m_in is not None:
                                hit = m_in[1]
                                key = (int(getattr(hit, "lineno", 0)), int(getattr(hit, "col_offset", 0)))
                                if key not in seen:
                                    seen.add(key)
                                    findings.append(
                                        {
                                            "line": int(getattr(hit, "lineno", 0)),
                                            "col": int(getattr(hit, "col_offset", 0)),
                                            "symbol": m_in[2],
                                            "confidence": "high",
                                            "message": (
                                                f"1D transpose product '{m_in[2]}' yields a scalar silently "
                                                f"broadcast into 2D matrix '{tk}'; use np.outer()."
                                            ),
                                        }
                                    )

                # Update 1D / 2D provenance
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    k = _var_key(stmt.targets[0])
                    if k:
                        if _is_2d_expr(stmt.value, v2, v1):
                            v2.add(k)
                            v1.discard(k)
                        elif _is_1d_expr(stmt.value, v1, v2):
                            v1.add(k)
                            v2.discard(k)
                        else:
                            v1.discard(k)
                            v2.discard(k)
                elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                    k = _var_key(stmt.target)
                    if k:
                        if _is_2d_expr(stmt.value, v2, v1):
                            v2.add(k)
                            v1.discard(k)
                        elif _is_1d_expr(stmt.value, v1, v2):
                            v1.add(k)
                            v2.discard(k)
                        else:
                            v1.discard(k)
                            v2.discard(k)

                if isinstance(stmt, ast.If):
                    b1, b2 = walk_block(stmt.body, v1, v2)
                    if stmt.orelse:
                        e1, e2 = walk_block(stmt.orelse, v1, v2)
                        v1 = b1 & e1
                        v2 = b2 & e2
                    else:
                        v1 = v1 & b1
                        v2 = v2 & b2
                elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                    b1, b2 = walk_block(stmt.body, v1, v2)
                    v1 = v1 & b1
                    v2 = v2 & b2
                    if getattr(stmt, "orelse", None):
                        walk_block(getattr(stmt, "orelse", []), v1, v2)
                elif isinstance(stmt, ast.Try) or (
                    hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)
                ):
                    walk_block(stmt.body, v1, v2)
                    for h in stmt.handlers:
                        walk_block(h.body, v1, v2)
                    if stmt.orelse:
                        walk_block(stmt.orelse, v1, v2)
                    if stmt.finalbody:
                        walk_block(stmt.finalbody, v1, v2)
            return v1, v2

        walk_block(fn.body, init_1d, init_2d)

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            cls_1d: set[str] = set()
            cls_2d: set[str] = set()
            cls_unknown: set[str] = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for s in ast.walk(item):
                        if isinstance(s, ast.Assign) and len(s.targets) == 1:
                            k = _var_key(s.targets[0])
                            if k and k.startswith("self."):
                                if _is_2d_expr(s.value, cls_2d, cls_1d):
                                    cls_2d.add(k)
                                elif _is_1d_expr(s.value, cls_1d, cls_2d):
                                    cls_1d.add(k)
                                else:
                                    cls_unknown.add(k)
            ambiguous = (cls_1d & cls_2d) | cls_unknown
            cls_1d -= ambiguous
            cls_2d -= ambiguous
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    analyze_func(item, cls_1d, cls_2d)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            analyze_func(node, set(), set())

    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np
class OnlineCov:
    def __init__(self, d):
        self.mu = np.zeros(d)
        self.Lambda = np.eye(d)
        self.n = 0
    def update(self, x):
        n, d = x.shape
        sample_mean = np.mean(x, axis=0)
        sample_cov = (x - sample_mean).T @ (x - sample_mean)
        delta = sample_mean - self.mu
        self.Lambda = self.Lambda + sample_cov + (n * self.n / (n + self.n)) * (delta.T @ delta)
""",
    """
import numpy as np
def rank1_update(H, X):
    n, d = X.shape
    g = np.mean(X, axis=0)
    return H + g @ g.T
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np
class OnlineCovFixed:
    def __init__(self, d):
        self.mu = np.zeros(d)
        self.Lambda = np.eye(d)
        self.n = 0
    def update(self, x):
        n, d = x.shape
        sample_mean = np.mean(x, axis=0)
        sample_cov = (x - sample_mean).T @ (x - sample_mean)
        delta = sample_mean - self.mu
        self.Lambda = self.Lambda + sample_cov + (n * self.n / (n + self.n)) * np.outer(delta, delta)
""",
    """
import numpy as np
def squared_norm_scalar(X):
    n, d = X.shape
    v = np.mean(X, axis=0)
    return float(v.T @ v)
""",
    """
import numpy as np
def explicit_2d_column_outer(H, X):
    n, d = X.shape
    v = np.mean(X, axis=0, keepdims=True)
    return H + v.T @ v
""",
    """
import numpy as np
def ridge_scaled_identity(X):
    n, d = X.shape
    v = np.mean(X, axis=0)
    return np.cov(X.T) + (v.T @ v) * np.eye(d)
""",
    """
import torch
def torch_2d_flatten_and_zeros(x):
    feat = x.flatten(1)
    gram = feat @ feat.T
    buf = torch.zeros(4, 4)
    return gram + buf @ buf.T
""",
    """
import numpy as np
def guarded_reshape_inside_if(H, X):
    n, d = X.shape
    v = np.mean(X, axis=0)
    if v.ndim == 1:
        v = v[:, None]
        return H + v @ v.T
    return H
""",
    """
import torch
def unsqueeze_3d_then_reduce(X):
    n, d = X.shape
    Y = X.unsqueeze(1)
    Z = Y.mean(dim=0)
    return Z @ Z.T
""",
]
