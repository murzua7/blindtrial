"""Zero-token static detector for batched eigh/svd reconstruction missing eigenvalue axis expansion."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d10_batched_spectral_missing_unsqueeze"
TITLE = "Batched Eigendecomposition/SVD Reconstruction Missing Eigenvalue Axis Expansion"
FAILURE_CLASS = "identity_violation"

_EXPAND_CALLS = frozenset(
    {
        "unsqueeze",
        "unsqueeze_",
        "expand_dims",
        "reshape",
        "view",
        "diag",
        "diag_embed",
        "diagflat",
        "atleast_2d",
        "atleast_3d",
        "rearrange",
        "repeat",
        "expand",
        "broadcast_to",
    }
)
_BATCHED_TRANSPOSE_ATTRS = frozenset({"mH", "mT"})
_BATCHED_TRANSPOSE_METHODS = frozenset({"transpose", "swapaxes", "swapdims"})
_SCALAR_REDUCE_CALLS = frozenset(
    {
        "sum",
        "mean",
        "max",
        "min",
        "amax",
        "amin",
        "prod",
        "norm",
        "item",
        "std",
        "var",
        "median",
        "trace",
        "det",
        "logdet",
    }
)


def _iter_local_nodes(root: ast.AST) -> Any:
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _names_in(node: ast.AST) -> set[str]:
    out: set[str] = set()
    if isinstance(node, ast.Name):
        out.add(node.id)
    for n in _iter_local_nodes(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
    return out


def _signed_int_const(node: ast.AST) -> int | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value
    return None


def _expr_expands_rank(node: ast.AST) -> bool:
    for n in [node, *list(_iter_local_nodes(node))]:
        if isinstance(n, ast.Call) and _call_name(n) in _EXPAND_CALLS:
            return True
        if isinstance(n, ast.Subscript):
            sl = n.slice
            elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
            for e in elts:
                if isinstance(e, ast.Constant) and e.value is None:
                    return True
                if isinstance(e, ast.Name) and e.id == "newaxis":
                    return True
                if isinstance(e, ast.Attribute) and e.attr == "newaxis":
                    return True
    return False


def _is_scalar_reduction(node: ast.AST) -> bool:
    for n in [node, *list(_iter_local_nodes(node))]:
        if isinstance(n, ast.Call) and _call_name(n) in _SCALAR_REDUCE_CALLS:
            keeps = any(
                kw.arg in ("keepdim", "keepdims")
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                for kw in n.keywords
            )
            if not keeps:
                return True
    return False


def _is_batched_transpose_of(node: ast.AST, vec_var: str) -> bool:
    if isinstance(node, ast.Attribute) and node.attr in _BATCHED_TRANSPOSE_ATTRS:
        return vec_var in _names_in(node.value)
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname in _BATCHED_TRANSPOSE_METHODS:
            if isinstance(node.func, ast.Attribute) and len(node.args) == 2:
                v0, v1 = _signed_int_const(node.args[0]), _signed_int_const(node.args[1])
                if {v0, v1} == {-1, -2} and vec_var in _names_in(node.func.value):
                    return True
            elif len(node.args) == 3:
                v1, v2 = _signed_int_const(node.args[1]), _signed_int_const(node.args[2])
                if {v1, v2} == {-1, -2} and vec_var in _names_in(node.args[0]):
                    return True
        if cname in ("conj", "conjugate"):
            if isinstance(node.func, ast.Attribute) and not node.args:
                return _is_batched_transpose_of(node.func.value, vec_var)
            if len(node.args) == 1:
                return _is_batched_transpose_of(node.args[0], vec_var)
    return False


def _has_2d_guard(fn: ast.AST) -> bool:
    for node in _iter_local_nodes(fn):
        if isinstance(node, ast.Compare) and len(node.comparators) == 1:
            c = node.comparators[0]
            if (
                isinstance(c, ast.Constant)
                and isinstance(c.value, int)
                and not isinstance(c.value, bool)
                and c.value == 2
            ):
                left = node.left
                if isinstance(left, ast.Attribute) and left.attr == "ndim":
                    return True
                if isinstance(left, ast.Call) and _call_name(left) == "len":
                    if (
                        left.args
                        and isinstance(left.args[0], ast.Attribute)
                        and left.args[0].attr == "shape"
                    ):
                        return True
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, (ast.Tuple, ast.List)) and len(t.elts) == 2:
                if not any(isinstance(e, ast.Starred) for e in t.elts):
                    if isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
                        return True
    return False


def _analyze_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str
) -> list[dict[str, Any]]:
    if _has_2d_guard(fn):
        return []

    local_nodes = list(_iter_local_nodes(fn))
    decomps: list[tuple[str, str, str | None, str, int]] = []
    expanded_vars: set[str] = set()

    for node in local_nodes:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            val = node.value
            if isinstance(tgt, ast.Name) and _expr_expands_rank(val):
                expanded_vars.add(tgt.id)
            if isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val, ast.Call):
                cname = _call_name(val)
                if cname in ("eigh", "eig") and len(tgt.elts) == 2:
                    if isinstance(tgt.elts[0], ast.Name) and isinstance(tgt.elts[1], ast.Name):
                        decomps.append((tgt.elts[0].id, tgt.elts[1].id, None, "eig", node.lineno))
                elif cname == "svd" and len(tgt.elts) == 3:
                    if all(isinstance(e, ast.Name) for e in tgt.elts):
                        decomps.append(
                            (getattr(tgt.elts[1], "id", ""), getattr(tgt.elts[0], "id", ""), getattr(tgt.elts[2], "id", ""), "svd", node.lineno)
                        )
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Name) and _expr_expands_rank(node.value):
                expanded_vars.add(node.target.id)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "unsqueeze_"
                and isinstance(call.func.value, ast.Name)
            ):
                expanded_vars.add(call.func.value.id)

    if not decomps:
        return []

    has_explicit_batch = False
    for node in local_nodes:
        if isinstance(node, ast.Constant) and node.value is Ellipsis:
            has_explicit_batch = True
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if (
                isinstance(t, (ast.Tuple, ast.List))
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "shape"
            ):
                if len(t.elts) >= 3 or any(isinstance(e, ast.Starred) for e in t.elts):
                    has_explicit_batch = True

    findings: list[dict[str, Any]] = []
    seen_locs: set[tuple[int, int]] = set()

    for val_var, vec_var, rhs_var, kind, decomp_line in decomps:
        val_aliases = {val_var} if val_var not in expanded_vars else set()
        post_events = [
            n
            for n in local_nodes
            if isinstance(n, (ast.Assign, ast.AnnAssign, ast.Expr))
            and getattr(n, "lineno", 0) > decomp_line
        ]
        post_events.sort(key=lambda n: getattr(n, "lineno", 0))
        for a in post_events:
            if isinstance(a, ast.Expr) and isinstance(a.value, ast.Call):
                call = a.value
                if (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr == "unsqueeze_"
                    and isinstance(call.func.value, ast.Name)
                ):
                    val_aliases.discard(call.func.value.id)
                    expanded_vars.add(call.func.value.id)
                continue
            tgt_opt: ast.expr | None = (
                a.targets[0]
                if (isinstance(a, ast.Assign) and len(a.targets) == 1)
                else (a.target if isinstance(a, ast.AnnAssign) else None)
            )
            val_opt: ast.expr | None = a.value
            if isinstance(tgt_opt, ast.Name) and val_opt is not None:
                tgt, val = tgt_opt, val_opt
                tname = tgt.id
                if _expr_expands_rank(val) or _is_scalar_reduction(val):
                    val_aliases.discard(tname)
                    expanded_vars.add(tname)
                elif (_names_in(val) & val_aliases) and not (_names_in(val) & expanded_vars):
                    if vec_var not in _names_in(val):
                        val_aliases.add(tname)

        for node in local_nodes:
            left: ast.AST | None = None
            right: ast.AST | None = None
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                left, right = node.left, node.right
            elif (
                isinstance(node, ast.Call)
                and _call_name(node) in ("matmul", "bmm")
                and len(node.args) == 2
            ):
                left, right = node.args[0], node.args[1]
            else:
                continue

            if left is None or right is None:
                continue

            is_batched_rhs = False
            if kind == "eig":
                is_batched_rhs = _is_batched_transpose_of(right, vec_var)
            elif kind == "svd" and rhs_var is not None:
                is_batched_rhs = (rhs_var in _names_in(right)) and has_explicit_batch

            if is_batched_rhs and isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mult):
                for side_vec, side_val in ((left.left, left.right), (left.right, left.left)):
                    if isinstance(side_vec, ast.Name) and side_vec.id == vec_var:
                        val_names = _names_in(side_val)
                        if (
                            (val_names & val_aliases)
                            and not _expr_expands_rank(side_val)
                            and not _is_scalar_reduction(side_val)
                            and not (val_names & expanded_vars)
                        ):
                            loc = (node.lineno, node.col_offset)
                            if loc not in seen_locs:
                                seen_locs.add(loc)
                                findings.append(
                                    {
                                        "line": node.lineno,
                                        "col": node.col_offset,
                                        "symbol": qualname,
                                        "confidence": "high",
                                        "message": (
                                            f"Batched spectral reconstruction multiplies eigenvectors `{vec_var}` "
                                            f"by unexpanded eigenvalues `{val_var}` without inserting a singleton "
                                            "row axis (`unsqueeze(-2)` / `[..., None, :]`); for batched inputs "
                                            "with B == N this silently broadcasts eigenvalues across rows instead "
                                            "of columns, corrupting symmetry and matrix identity."
                                        ),
                                    }
                                )

            if kind == "eig" and isinstance(left, ast.Name) and left.id == vec_var:
                if isinstance(right, ast.BinOp) and isinstance(right.op, ast.Mult):
                    for side_adj, side_val in (
                        (right.left, right.right),
                        (right.right, right.left),
                    ):
                        if _is_batched_transpose_of(side_adj, vec_var):
                            val_names = _names_in(side_val)
                            if (
                                (val_names & val_aliases)
                                and not _expr_expands_rank(side_val)
                                and not _is_scalar_reduction(side_val)
                                and not (val_names & expanded_vars)
                            ):
                                loc = (node.lineno, node.col_offset)
                                if loc not in seen_locs:
                                    seen_locs.add(loc)
                                    findings.append(
                                        {
                                            "line": node.lineno,
                                            "col": node.col_offset,
                                            "symbol": qualname,
                                            "confidence": "high",
                                            "message": (
                                                f"Batched spectral reconstruction multiplies `{vec_var}.mH` "
                                                f"by unexpanded eigenvalues `{val_var}` without `unsqueeze(-1)` / "
                                                "`[..., None]`, broadcasting along the wrong axis."
                                            ),
                                        }
                                    )
    return findings


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    findings: list[dict[str, Any]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.stack.append(node.name)
            findings.extend(_analyze_function(node, ".".join(self.stack)))
            self.generic_visit(node)
            self.stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.stack.append(node.name)
            findings.extend(_analyze_function(node, ".".join(self.stack)))
            self.generic_visit(node)
            self.stack.pop()

    _Visitor().visit(tree)
    return findings


SELF_TEST_POSITIVES = [
    """
import torch as th

def sqrtmh(x: th.Tensor) -> th.Tensor:
    L, Q = th.linalg.eigh(x.double())
    res = Q * L.clamp(0.0).sqrt() @ Q.mH
    return res.to(x.dtype)
""",
    """
import torch

def inv_sqrt_spd(cov, eps=1e-6):
    eigvals, eigvecs = torch.linalg.eigh(cov)
    inv_sqrt = (eigvals + eps).rsqrt()
    return (eigvecs * inv_sqrt) @ eigvecs.transpose(-1, -2)
""",
    """
import torch

def batched_pinv(x, rcond=1e-5):
    *batch, m, n = x.shape
    U, S, Vh = torch.linalg.svd(x)
    s_inv = torch.where(S > rcond, 1.0 / S, 0.0)
    return (U * s_inv) @ Vh
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch as th

def sqrtmh_fixed(x: th.Tensor) -> th.Tensor:
    L, Q = th.linalg.eigh(x.double())
    res = Q * L.clamp(0.0).sqrt().unsqueeze(-2) @ Q.mH
    return res.to(x.dtype)
""",
    """
import numpy as np

def sqrtmh_numpy_fixed(x):
    L, Q = np.linalg.eigh(x)
    return (Q * np.sqrt(np.maximum(L, 0.0))[..., None, :]) @ np.swapaxes(Q.conj(), -1, -2)
""",
    """
import torch

def sqrtm_2d_only(x):
    assert x.ndim == 2
    L, Q = torch.linalg.eigh(x)
    return Q * L.clamp(0.0).sqrt() @ Q.mH
""",
    """
import torch

def sqrtm_right_expanded(x):
    L, Q = torch.linalg.eigh(x)
    return Q @ (L.clamp(0.0).sqrt().unsqueeze(-1) * Q.mH)
""",
    """
import torch

def sqrtm_inplace_unsqueeze(x):
    L, Q = torch.linalg.eigh(x)
    L.unsqueeze_(-2)
    return (Q * L.clamp(0.0).sqrt()) @ Q.mH
""",
    """
import torch

def scaled_projector_scalar(x):
    L, Q = torch.linalg.eigh(x)
    scale = L.max()
    return (Q * scale) @ Q.mH
""",
]
