"""Detect setdiag(0) + eliminate_zeros() purging coincident zero-distance edges."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d18_sparse_distance_setdiag_eliminate_zeros"
TITLE = "setdiag(0) followed by eliminate_zeros() on a sparse distance matrix"
FAILURE_CLASS = "symmetry_violation"

_DIST_PRODUCERS = frozenset(
    {
        "sparse_distance_matrix",
        "pairwise_distances",
        "cdist",
        "pdist",
        "distance_matrix",
    }
)
_NEIGHBOR_GRAPH_PRODUCERS = frozenset(
    {
        "radius_neighbors_graph",
        "kneighbors_graph",
    }
)
_SPARSE_WRAPPERS = frozenset(
    {
        "csc_array",
        "csr_array",
        "coo_array",
        "lil_array",
        "dok_array",
        "bsr_array",
        "dia_array",
        "csc_matrix",
        "csr_matrix",
        "coo_matrix",
        "lil_matrix",
        "dok_matrix",
        "bsr_matrix",
        "dia_matrix",
        "tocsc",
        "tocsr",
        "tocoo",
        "tolil",
        "todok",
        "tobsr",
        "todia",
        "copy",
        "squareform",
    }
)


def _call_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Attribute):
        return fn.attr
    if isinstance(fn, ast.Name):
        return fn.id
    return ""


def _var_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


def _is_distance_expr(node: ast.AST, dist_vars: set[str]) -> bool:
    vk = _var_key(node)
    if vk is not None and vk in dist_vars:
        return True
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname in _DIST_PRODUCERS:
            return True
        if cname in _NEIGHBOR_GRAPH_PRODUCERS:
            for kw in node.keywords:
                if (
                    kw.arg == "mode"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value == "distance"
                ):
                    return True
            if (
                len(node.args) >= 3
                and isinstance(node.args[2], ast.Constant)
                and node.args[2].value == "distance"
            ):
                return True
        if cname in _SPARSE_WRAPPERS:
            if isinstance(node.func, ast.Attribute) and _is_distance_expr(
                node.func.value, dist_vars
            ):
                return True
            if node.args and _is_distance_expr(node.args[0], dist_vars):
                return True
    return False


def _is_zero_const(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_zero_const(node.operand)
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value == 0
    )


def _data_target_owner(target: ast.AST) -> str | None:
    if isinstance(target, ast.Attribute) and target.attr == "data":
        return _var_key(target.value)
    if (
        isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Attribute)
        and target.value.attr == "data"
    ):
        return _var_key(target.value.value)
    return None


def _in_place_out_data_owners(expr: ast.AST) -> set[str]:
    owners: set[str] = set()
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call):
            for kw in sub.keywords:
                if kw.arg == "out":
                    owner_opt: str | None = _data_target_owner(kw.value)
                    if owner_opt is not None:
                        owner = owner_opt
                        owners.add(owner)
    return owners


def _is_setdiag_zero(call: ast.Call) -> bool:
    if call.args and _is_zero_const(call.args[0]):
        return True
    for kw in call.keywords:
        if kw.arg == "values" and _is_zero_const(kw.value):
            return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def _scan_function(func_node: ast.FunctionDef | ast.AsyncFunctionDef, sym: str) -> None:
        dist_vars: set[str] = set()
        setdiag_lines: dict[str, int] = {}

        def _invalidate(owner: str) -> None:
            dist_vars.discard(owner)
            setdiag_lines.pop(owner, None)

        def _walk(stmts: list[ast.stmt]) -> None:
            for s in stmts:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(s, ast.Assign):
                    for owner in _in_place_out_data_owners(s.value):
                        _invalidate(owner)
                    for t in s.targets:
                        owner_opt = _data_target_owner(t)
                        if owner_opt is not None:
                            owner = owner_opt
                            _invalidate(owner)
                        elif isinstance(t, ast.Subscript):
                            sub_owner = _var_key(t.value)
                            if sub_owner is not None:
                                _invalidate(sub_owner)
                    is_dist = _is_distance_expr(s.value, dist_vars)
                    for t in s.targets:
                        vk = _var_key(t)
                        if vk is not None:
                            if is_dist:
                                dist_vars.add(vk)
                                setdiag_lines.pop(vk, None)
                            else:
                                _invalidate(vk)
                elif isinstance(s, ast.AnnAssign):
                    if s.value is not None:
                        for owner in _in_place_out_data_owners(s.value):
                            _invalidate(owner)
                    owner_opt = _data_target_owner(s.target)
                    if owner_opt is not None:
                        owner = owner_opt
                        _invalidate(owner)
                    vk = _var_key(s.target)
                    if vk is not None and s.value is not None:
                        if _is_distance_expr(s.value, dist_vars):
                            dist_vars.add(vk)
                            setdiag_lines.pop(vk, None)
                        else:
                            _invalidate(vk)
                elif isinstance(s, ast.AugAssign):
                    for owner in _in_place_out_data_owners(s.value):
                        _invalidate(owner)
                    owner_opt = _data_target_owner(s.target)
                    if owner_opt is not None:
                        owner = owner_opt
                        _invalidate(owner)
                elif isinstance(s, ast.Expr):
                    for owner in _in_place_out_data_owners(s.value):
                        _invalidate(owner)
                    if isinstance(s.value, ast.Call):
                        call = s.value
                        if isinstance(call.func, ast.Attribute):
                            vk = _var_key(call.func.value)
                            attr = call.func.attr
                            if vk is not None and vk in dist_vars:
                                if attr == "setdiag" and _is_setdiag_zero(call):
                                    setdiag_lines[vk] = call.lineno
                                elif attr == "eliminate_zeros" and vk in setdiag_lines:
                                    key = (call.lineno, call.col_offset)
                                    if key not in seen:
                                        seen.add(key)
                                        findings.append(
                                            {
                                                "line": call.lineno,
                                                "col": call.col_offset,
                                                "symbol": sym,
                                                "confidence": "high",
                                                "message": (
                                                    f"`{vk}.setdiag(0)` (line {setdiag_lines[vk]}) "
                                                    f"followed by `{vk}.eliminate_zeros()` on a "
                                                    f"sparse distance matrix silently deletes "
                                                    f"genuine off-diagonal 0-distance edges "
                                                    f"between distinct coincident points; filter "
                                                    f"`coo.row != coo.col` to drop only the "
                                                    f"diagonal."
                                                ),
                                            }
                                        )

                if isinstance(s, ast.If):
                    saved_d, saved_s = set(dist_vars), dict(setdiag_lines)
                    _walk(s.body)
                    d1, s1 = set(dist_vars), dict(setdiag_lines)
                    dist_vars.clear()
                    dist_vars.update(saved_d)
                    setdiag_lines.clear()
                    setdiag_lines.update(saved_s)
                    _walk(s.orelse)
                    dist_vars.update(d1)
                    for k, val in s1.items():
                        setdiag_lines.setdefault(k, val)
                elif isinstance(s, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                    _walk(s.body)
                elif isinstance(s, ast.Try) or (
                    hasattr(ast, "TryStar") and isinstance(s, ast.TryStar)
                ):
                    _walk(s.body)
                    for h in s.handlers:
                        _walk(h.body)
                    _walk(s.orelse)
                    _walk(s.finalbody)
                elif hasattr(ast, "Match") and isinstance(s, ast.Match):
                    for case in s.cases:
                        _walk(case.body)

        _walk(func_node.body)

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.scope.append(node.name)
            _scan_function(node, ".".join(self.scope))
            self.generic_visit(node)
            self.scope.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:

            self.visit_FunctionDef(node)  # type: ignore[arg-type]
    _Visitor().visit(tree)
    return findings


SELF_TEST_POSITIVES = [
    """
from scipy import sparse, spatial

def build_kernel_distances(coords, bandwidth):
    tree = spatial.KDTree(coords)
    d = sparse.csc_array(tree.sparse_distance_matrix(tree, bandwidth, output_type="coo_matrix"))
    d.setdiag(0)
    d.eliminate_zeros()
    return d
""",
    """
from sklearn.neighbors import radius_neighbors_graph

def sparse_radius_dist(X, r):
    dist = radius_neighbors_graph(X, radius=r, mode="distance")
    dist = dist.tocsr()
    dist.setdiag(0.0)
    dist.eliminate_zeros()
    return dist
""",
]

SELF_TEST_NEGATIVES = [
    """
from scipy import sparse, spatial

def build_kernel_distances_fixed(coords, bandwidth):
    tree = spatial.KDTree(coords)
    d = sparse.csc_array(tree.sparse_distance_matrix(tree, bandwidth, output_type="coo_matrix"))
    coo = d.tocoo()
    mask = coo.row != coo.col
    return sparse.csc_array((coo.data[mask], (coo.row[mask], coo.col[mask])), shape=d.shape)
""",
    """
from sklearn.neighbors import radius_neighbors_graph

def sparse_connectivity_graph(X, r):
    adj = radius_neighbors_graph(X, radius=r, mode="connectivity")
    adj.setdiag(0)
    adj.eliminate_zeros()
    return adj
""",
    """
import numpy as np
from scipy import sparse, spatial

def build_kernel_weights_after_transform(coords, bandwidth):
    tree = spatial.KDTree(coords)
    d = sparse.csc_array(tree.sparse_distance_matrix(tree, bandwidth, output_type="coo_matrix"))
    d.data = np.maximum(0.0, 1.0 - d.data / bandwidth)
    d.setdiag(0)
    d.eliminate_zeros()
    return d
""",
    """
from scipy import sparse

def remove_self_loops_from_weights(W):
    W = sparse.csr_matrix(W)
    W.setdiag(0)
    W.eliminate_zeros()
    return W
""",
    """
import numpy as np
from scipy import sparse, spatial

def build_kernel_weights_inplace_ufunc(coords, bandwidth):
    tree = spatial.KDTree(coords)
    d = sparse.csc_array(tree.sparse_distance_matrix(tree, bandwidth, output_type="coo_matrix"))
    np.exp(-d.data / bandwidth, out=d.data)
    d.setdiag(0)
    d.eliminate_zeros()
    return d
""",
]
