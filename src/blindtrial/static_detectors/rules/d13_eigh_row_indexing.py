"""Static AST detector for eigensolver column-vs-row eigenvector indexing mismatch."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d13_eigh_row_indexing"
TITLE = "Eigensolver Column-vs-Row Eigenvector Indexing Mismatch"
FAILURE_CLASS = "identity_violation"

_EIG_FUNCS = frozenset(
    {
        "eigh",
        "eig",
        "eigsh",
        "eigs",
        "eigh_tridiagonal",
        "lobpcg",
    }
)
_INDEX_FUNCS = frozenset(
    {
        "argsort",
        "argmax",
        "argmin",
        "nonzero",
        "where",
        "argwhere",
        "flatnonzero",
        "topk",
        "argpartition",
    }
)
_REDUCTION_FUNCS = frozenset(
    {
        "min",
        "max",
        "amin",
        "amax",
        "sum",
        "mean",
        "all",
        "any",
        "prod",
        "norm",
    }
)
_TRY_NODES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
    return None


def _is_axis_reduction_call(call: ast.Call) -> bool:
    cname = _call_name(call)
    if cname not in _REDUCTION_FUNCS:
        return False
    if any(kw.arg in ("axis", "dim") for kw in call.keywords):
        return True
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        if (
            call.func.value.id in ("np", "numpy", "torch", "th", "jnp", "tf")
            and len(call.args) >= 2
        ):
            return True
    if isinstance(call.func, ast.Attribute) and len(call.args) >= 1:
        return True
    return False


def _uses_name_elementwise(node: ast.AST, target: str) -> bool:
    """Return True if `target` appears without batch-axis reduction or 2D+ slicing."""
    found = False
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Call) and _is_axis_reduction_call(cur):
            continue
        if (
            isinstance(cur, ast.Subscript)
            and isinstance(cur.value, ast.Name)
            and cur.value.id == target
        ):
            if isinstance(cur.slice, ast.Tuple) or (
                isinstance(cur.slice, ast.Constant) and cur.slice.value is Ellipsis
            ):
                continue
        if isinstance(cur, ast.Name) and cur.id == target:
            found = True
            continue
        for child in ast.iter_child_nodes(cur):
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                stack.append(child)
    return found


def _uses_name(node: ast.AST, target: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == target for n in ast.walk(node))


def _is_eigvals_only(call: ast.Call) -> bool:
    for kw in call.keywords:
        if (
            kw.arg == "eigvals_only"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
        ):
            return True
        if (
            kw.arg in ("return_eigenvectors", "compute_uv")
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is False
        ):
            return True
    return False


def _is_eig_derived_index(node: ast.AST, eigval_name: str, derived_vars: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in derived_vars
    if isinstance(node, ast.Compare) and _uses_name_elementwise(node, eigval_name):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
        return _is_eig_derived_index(node.operand, eigval_name, derived_vars)
    if isinstance(node, ast.BoolOp):
        return any(_is_eig_derived_index(v, eigval_name, derived_vars) for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        return _is_eig_derived_index(node.left, eigval_name, derived_vars) or _is_eig_derived_index(
            node.right, eigval_name, derived_vars
        )
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname in _INDEX_FUNCS and _uses_name_elementwise(node, eigval_name):
            return True
        if cname in ("logical_and", "logical_or", "logical_not", "squeeze", "ravel", "flatten"):
            return any(_is_eig_derived_index(a, eigval_name, derived_vars) for a in node.args)
    if isinstance(node, ast.Attribute) and node.attr in ("indices",):
        return _is_eig_derived_index(node.value, eigval_name, derived_vars)
    if isinstance(node, ast.Subscript):
        return _is_eig_derived_index(node.value, eigval_name, derived_vars)
    return False


def _walk_expr_with_parent(node: ast.AST) -> Any:
    stack: list[tuple[ast.AST, ast.AST | None]] = [(node, None)]
    while stack:
        cur, par = stack.pop()
        yield cur, par
        for child in ast.iter_child_nodes(cur):
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                stack.append((child, cur))


def _scan_expr_for_row_index(
    expr: ast.AST,
    fn_name: str,
    eig_pairs: dict[str, str],
    derived: dict[str, set[str]],
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int]],
) -> None:
    if not eig_pairs:
        return
    for node, parent in _walk_expr_with_parent(expr):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            v_name = node.value.id
            if v_name not in eig_pairs:
                continue
            sl = node.slice
            if isinstance(sl, ast.Tuple) or (isinstance(sl, ast.Constant) and sl.value is Ellipsis):
                continue
            if (
                isinstance(parent, ast.Subscript)
                and parent.value is node
                and (
                    isinstance(parent.slice, ast.Tuple)
                    or (isinstance(parent.slice, ast.Constant) and parent.slice.value is Ellipsis)
                )
            ):
                continue
            w_name = eig_pairs[v_name]
            if _is_eig_derived_index(sl, w_name, derived.get(w_name, set())):
                key = (node.lineno, node.col_offset)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        {
                            "line": node.lineno,
                            "col": node.col_offset,
                            "symbol": fn_name,
                            "confidence": "high",
                            "message": (
                                f"Row-indexing eigenvector matrix '{v_name}' with eigenvalue-derived "
                                f"selector from '{w_name}'; eigensolvers return eigenvectors as columns "
                                f"(use '{v_name}[:, ...]' or transpose '{v_name}.T' first)."
                            ),
                        }
                    )


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        def update_single_target(
            t_name: str,
            val: ast.AST,
            eig_pairs: dict[str, str],
            derived: dict[str, set[str]],
        ) -> None:
            if t_name in eig_pairs:
                eig_pairs.pop(t_name, None)
            if t_name in derived and not _uses_name(val, t_name):
                for vn in [k for k, wn in eig_pairs.items() if wn == t_name]:
                    eig_pairs.pop(vn, None)
                derived.pop(t_name, None)
            for wn in list(set(eig_pairs.values())):
                if _is_eig_derived_index(val, wn, derived[wn]):
                    derived[wn].add(t_name)
                elif t_name in derived[wn]:
                    derived[wn].discard(t_name)

        def visit_block(
            stmts: list[ast.stmt],
            eig_pairs: dict[str, str],
            derived: dict[str, set[str]],
        ) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue

                if isinstance(st, ast.Assign):
                    _scan_expr_for_row_index(st.value, fn.name, eig_pairs, derived, findings, seen)
                    if len(st.targets) == 1:
                        tgt = st.targets[0]
                        val = st.value
                        if (
                            isinstance(tgt, (ast.Tuple, ast.List))
                            and len(tgt.elts) == 2
                            and all(isinstance(e, ast.Name) for e in tgt.elts)
                        ):
                            if (
                                isinstance(val, ast.Call)
                                and _call_name(val) in _EIG_FUNCS
                                and not _is_eigvals_only(val)
                            ):
                                w_name, v_name = str(getattr(tgt.elts[0], "id", "")), str(getattr(tgt.elts[1], "id", ""))
                                eig_pairs[v_name] = w_name
                                derived[w_name] = set()
                                continue
                            if isinstance(val, ast.Call) and _call_name(val) in ("topk", "sort"):
                                idx_name = str(getattr(tgt.elts[1], "id", ""))
                                for wn in list(set(eig_pairs.values())):
                                    if _uses_name_elementwise(val, wn):
                                        derived[wn].add(idx_name)
                                continue
                        if isinstance(tgt, ast.Name):
                            update_single_target(tgt.id, val, eig_pairs, derived)
                    continue

                if isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        _scan_expr_for_row_index(
                            st.value, fn.name, eig_pairs, derived, findings, seen
                        )
                        if isinstance(st.target, ast.Name):
                            update_single_target(st.target.id, st.value, eig_pairs, derived)
                    continue

                if isinstance(st, ast.If):
                    _scan_expr_for_row_index(st.test, fn.name, eig_pairs, derived, findings, seen)
                    visit_block(st.body, dict(eig_pairs), {k: set(v) for k, v in derived.items()})
                    visit_block(st.orelse, dict(eig_pairs), {k: set(v) for k, v in derived.items()})
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _scan_expr_for_row_index(st.iter, fn.name, eig_pairs, derived, findings, seen)
                    visit_block(st.body, dict(eig_pairs), {k: set(v) for k, v in derived.items()})
                    visit_block(st.orelse, dict(eig_pairs), {k: set(v) for k, v in derived.items()})
                elif isinstance(st, ast.While):
                    _scan_expr_for_row_index(st.test, fn.name, eig_pairs, derived, findings, seen)
                    visit_block(st.body, dict(eig_pairs), {k: set(v) for k, v in derived.items()})
                    visit_block(st.orelse, dict(eig_pairs), {k: set(v) for k, v in derived.items()})
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        _scan_expr_for_row_index(
                            item.context_expr, fn.name, eig_pairs, derived, findings, seen
                        )
                    visit_block(st.body, eig_pairs, derived)
                elif isinstance(st, _TRY_NODES):
                    visit_block(getattr(st, "body", []), dict(eig_pairs), {k: set(v) for k, v in derived.items()})
                    for h in getattr(st, "handlers", []):
                        visit_block(
                            h.body, dict(eig_pairs), {k: set(v) for k, v in derived.items()}
                        )
                    visit_block(getattr(st, "orelse", []), dict(eig_pairs), {k: set(v) for k, v in derived.items()})
                    visit_block(
                        getattr(st, "finalbody", []), dict(eig_pairs), {k: set(v) for k, v in derived.items()}
                    )
                else:
                    _scan_expr_for_row_index(st, fn.name, eig_pairs, derived, findings, seen)

        visit_block(fn.body, {}, {})

    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np
def positive_basis(M):
    w, v = np.linalg.eigh(M)
    pos_mask = w > 1e-8
    return v[pos_mask]
""",
    """
import numpy as np
def top_k_eigenvectors(cov, k):
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1][:k]
    return eigvecs[order]
""",
    """
import torch
def principal_mode(A):
    w, v = torch.linalg.eigh(A)
    return v[torch.argmax(w)]
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np
def positive_basis_fixed(M):
    w, v = np.linalg.eigh(M)
    pos_mask = w > 1e-8
    return v[:, pos_mask].T
""",
    """
import numpy as np
def transposed_eigenvectors(M):
    w, v = np.linalg.eigh(M)
    v = v.T
    return v[w > 0]
""",
    """
import numpy as np
def inline_transpose_eigenvectors(cov, k):
    w, v = np.linalg.eigh(cov)
    idx = np.argsort(w)[::-1][:k]
    return v.T[idx]
""",
    """
import numpy as np
def svd_right_singular_rows(M):
    u, s, vt = np.linalg.svd(M)
    mask = s > 1e-8
    return vt[mask]
""",
    """
import torch
def batched_eigh_column_slice(batch_A):
    w, v = torch.linalg.eigh(batch_A)
    out = []
    for b in range(batch_A.shape[0]):
        out.append(v[b][:, w[b] > 0])
    return out
""",
    """
import torch
def batched_eigh_psd_filter(batch_A):
    w, v = torch.linalg.eigh(batch_A)
    psd_mask = w[:, 0] > 0
    return v[psd_mask]
""",
    """
import torch
def batched_eigh_min_filter(batch_A):
    w, v = torch.linalg.eigh(batch_A)
    psd_mask = w.min(dim=-1).values > 0
    return v[psd_mask]
""",
]
