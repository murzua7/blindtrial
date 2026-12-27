"""Zero-token static detector for in-place mutation of split array views."""

import ast
import re
from typing import Any

DETECTOR_ID = "d15_split_view_inplace_mutation"
TITLE = "In-place mutation of NumPy/Torch split views derived from caller inputs"
FAILURE_CLASS = "identity_violation"

_UNAMBIGUOUS_SPLIT_FNS = frozenset(
    {
        "array_split",
        "hsplit",
        "vsplit",
        "dsplit",
        "tensor_split",
    }
)
_MOD_SPLIT_FNS = frozenset({"split", "chunk", "unbind"})
_MUTABLE_ARRAY_MODS = frozenset(
    {
        "np",
        "numpy",
        "onp",
        "xp",
        "cp",
        "cupy",
        "torch",
        "th",
    }
)
_IMMUTABLE_ARRAY_MODS = frozenset({"jnp", "jax"})
_ARRAY_BACKEND_PARAM_RE = re.compile(r"^(np_?|xp|array_mod|array_lib|backend|np_mod)$")
_VIEW_PRESERVING_METHODS = frozenset(
    {
        "reshape",
        "ravel",
        "transpose",
        "swapaxes",
        "squeeze",
        "view",
    }
)
_VIEW_PRESERVING_FUNCS = frozenset(
    {
        "asarray",
        "asanyarray",
        "reshape",
        "ravel",
        "transpose",
        "swapaxes",
        "squeeze",
        "atleast_1d",
        "atleast_2d",
        "atleast_3d",
    }
)
_INPLACE_FN_TOKENS = ("inplace", "in_place", "mutate")


def _attr_chain(node: ast.AST) -> list[str]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return []


def _is_param_rooted(
    node: ast.AST,
    param_names: set[str],
    fresh_vars: set[str],
) -> bool:
    if isinstance(node, ast.Name):
        return node.id in param_names and node.id not in fresh_vars
    if isinstance(node, ast.Attribute):
        if node.attr in ("copy", "clone"):
            return False
        return _is_param_rooted(node.value, param_names, fresh_vars)
    if isinstance(node, ast.Subscript):
        return _is_param_rooted(node.value, param_names, fresh_vars)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in _VIEW_PRESERVING_METHODS:
                return _is_param_rooted(node.func.value, param_names, fresh_vars)
            chain = _attr_chain(node.func)
            if (
                len(chain) == 2
                and chain[0] in _MUTABLE_ARRAY_MODS
                and attr in _VIEW_PRESERVING_FUNCS
                and node.args
            ):
                return _is_param_rooted(node.args[0], param_names, fresh_vars)
        return False
    return False


def _is_mutable_split_call(
    node: ast.AST,
    all_param_names: set[str],
    imported_split_fns: set[str],
) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    if not node.args:
        return None
    if len(node.args) < 2 and not node.keywords:
        return None
    chain = _attr_chain(node.func)
    if not chain:
        return None
    fn_name = chain[-1]
    if len(chain) == 1:
        if fn_name in _UNAMBIGUOUS_SPLIT_FNS or fn_name in imported_split_fns:
            return fn_name
        return None
    root = chain[0]
    if root in _IMMUTABLE_ARRAY_MODS:
        return None
    if fn_name in _UNAMBIGUOUS_SPLIT_FNS:
        return fn_name
    if fn_name in _MOD_SPLIT_FNS:
        if root in _MUTABLE_ARRAY_MODS:
            return fn_name
        if root in all_param_names and _ARRAY_BACKEND_PARAM_RE.match(root):
            return fn_name
    return None


def _is_inplace_fn_name(name: str) -> bool:
    if name.endswith("_") and not name.startswith("__"):
        return True
    low = name.lower()
    return any(tok in low for tok in _INPLACE_FN_TOKENS)


def _target_root_depth(node: ast.AST) -> tuple[str | None, int]:
    depth = 0
    cur = node
    while isinstance(cur, ast.Subscript):
        depth += 1
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id, depth
    return None, 0


def _collect_imported_splits(tree: ast.AST) -> set[str]:
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in _MUTABLE_ARRAY_MODS:
                for alias in node.names:
                    if alias.name in _UNAMBIGUOUS_SPLIT_FNS or alias.name in _MOD_SPLIT_FNS:
                        imported.add(alias.asname or alias.name)
    return imported


def _analyze_function(
    fn: ast.AST,
    imported_split_fns: set[str],
) -> list[dict[str, Any]]:
    assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
    if _is_inplace_fn_name(fn.name):
        return []

    args = fn.args
    all_param_names: set[str] = set()
    for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        all_param_names.add(arg.arg)
    if args.vararg:
        all_param_names.add(args.vararg.arg)
    if args.kwarg:
        all_param_names.add(args.kwarg.arg)

    if any(p.lower() in ("inplace", "in_place") for p in all_param_names):
        return []

    param_names: set[str] = {p for p in all_param_names if p not in ("self", "cls")}
    if not param_names:
        return []

    fresh_vars: set[str] = set()
    split_list_vars: dict[str, tuple[str, int]] = {}
    direct_view_vars: dict[str, tuple[str, int]] = {}
    findings: list[dict[str, Any]] = []
    seen_lines: set[int] = set()
    trystar_cls = getattr(ast, "TryStar", None)
    match_cls = getattr(ast, "Match", None)

    def scan_block(stmts: list[ast.stmt], loop_views: dict[str, tuple[str, int]]) -> None:
        local_loop_views = dict(loop_views)
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue

            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                val = stmt.value
                if val is None:
                    continue
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                split_fn = _is_mutable_split_call(val, all_param_names, imported_split_fns)
                if (
                    split_fn
                    and isinstance(val, ast.Call)
                    and _is_param_rooted(val.args[0], param_names, fresh_vars)
                ):
                    for tgt in targets:
                        if isinstance(tgt, ast.Name):
                            split_list_vars[tgt.id] = (split_fn, stmt.lineno)
                            fresh_vars.discard(tgt.id)
                            direct_view_vars.pop(tgt.id, None)
                        elif isinstance(tgt, (ast.Tuple, ast.List)):
                            for elt in tgt.elts:
                                if isinstance(elt, ast.Name):
                                    direct_view_vars[elt.id] = (split_fn, stmt.lineno)
                                    fresh_vars.discard(elt.id)
                else:
                    is_still_param_view = _is_param_rooted(val, param_names, fresh_vars)
                    for tgt in targets:
                        if isinstance(tgt, ast.Name):
                            if not is_still_param_view:
                                fresh_vars.add(tgt.id)
                                split_list_vars.pop(tgt.id, None)
                                direct_view_vars.pop(tgt.id, None)
                                local_loop_views.pop(tgt.id, None)
                        elif isinstance(tgt, ast.Subscript):
                            root, depth = _target_root_depth(tgt)
                            if (
                                root in split_list_vars
                                and depth >= 2
                                and stmt.lineno not in seen_lines
                            ):
                                fn_used, src_line = split_list_vars[root]
                                seen_lines.add(stmt.lineno)
                                findings.append(
                                    {
                                        "line": stmt.lineno,
                                        "col": stmt.col_offset,
                                        "symbol": fn.name,
                                        "confidence": "high",
                                        "message": (
                                            f"In-place slice mutation on view '{root}' created by "
                                            f"'{fn_used}' (line {src_line}) from caller input mutates "
                                            f"the caller's array in place; copy before mutating or use "
                                            f"out-of-place assignment."
                                        ),
                                    }
                                )
                            elif (
                                (root in direct_view_vars or root in local_loop_views)
                                and depth >= 1
                                and stmt.lineno not in seen_lines
                            ):
                                fn_used, src_line = (
                                    direct_view_vars.get(root) or local_loop_views[root]
                                )
                                seen_lines.add(stmt.lineno)
                                findings.append(
                                    {
                                        "line": stmt.lineno,
                                        "col": stmt.col_offset,
                                        "symbol": fn.name,
                                        "confidence": "high",
                                        "message": (
                                            f"In-place element assignment on view '{root}' derived from "
                                            f"'{fn_used}' (line {src_line}) silently mutates the caller's "
                                            f"input array; copy the view before modifying."
                                        ),
                                    }
                                )

            elif isinstance(stmt, ast.AugAssign):
                tgt = stmt.target
                if isinstance(tgt, ast.Subscript):
                    root, depth = _target_root_depth(tgt)
                    if root in split_list_vars and depth >= 1 and stmt.lineno not in seen_lines:
                        fn_used, src_line = split_list_vars[root]
                        seen_lines.add(stmt.lineno)
                        findings.append(
                            {
                                "line": stmt.lineno,
                                "col": stmt.col_offset,
                                "symbol": fn.name,
                                "confidence": "high",
                                "message": (
                                    f"In-place augmented assignment on '{root}[...]' mutates the "
                                    f"aliased view returned by '{fn_used}' (line {src_line}) and "
                                    f"silently corrupts the caller's input array; use out-of-place "
                                    f"assignment or copy the split array first."
                                ),
                            }
                        )
                    elif (
                        root in direct_view_vars or root in local_loop_views
                    ) and stmt.lineno not in seen_lines:
                        fn_used, src_line = direct_view_vars.get(root) or local_loop_views[root]
                        seen_lines.add(stmt.lineno)
                        findings.append(
                            {
                                "line": stmt.lineno,
                                "col": stmt.col_offset,
                                "symbol": fn.name,
                                "confidence": "high",
                                "message": (
                                    f"In-place augmented assignment on view '{root}' derived from "
                                    f"'{fn_used}' (line {src_line}) silently mutates the caller's "
                                    f"input array."
                                ),
                            }
                        )
                elif isinstance(tgt, ast.Name):
                    if (
                        tgt.id in direct_view_vars or tgt.id in local_loop_views
                    ) and stmt.lineno not in seen_lines:
                        fn_used, src_line = direct_view_vars.get(tgt.id) or local_loop_views[tgt.id]
                        seen_lines.add(stmt.lineno)
                        findings.append(
                            {
                                "line": stmt.lineno,
                                "col": stmt.col_offset,
                                "symbol": fn.name,
                                "confidence": "high",
                                "message": (
                                    f"In-place augmented assignment on view '{tgt.id}' derived from "
                                    f"'{fn_used}' (line {src_line}) silently mutates the caller's "
                                    f"input array; assign out-of-place instead."
                                ),
                            }
                        )

            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                child_views = dict(local_loop_views)
                iter_node = stmt.iter
                if isinstance(iter_node, ast.Name) and iter_node.id in split_list_vars:
                    if isinstance(stmt.target, ast.Name):
                        child_views[stmt.target.id] = split_list_vars[iter_node.id]
                elif (
                    isinstance(iter_node, ast.Call)
                    and isinstance(iter_node.func, ast.Name)
                    and iter_node.func.id == "enumerate"
                    and iter_node.args
                    and isinstance(iter_node.args[0], ast.Name)
                    and iter_node.args[0].id in split_list_vars
                    and isinstance(stmt.target, (ast.Tuple, ast.List))
                    and len(stmt.target.elts) == 2
                    and isinstance(stmt.target.elts[1], ast.Name)
                ):
                    child_views[stmt.target.elts[1].id] = split_list_vars[iter_node.args[0].id]
                scan_block(stmt.body, child_views)
                scan_block(stmt.orelse, local_loop_views)

            elif isinstance(stmt, (ast.If, ast.While)):
                scan_block(stmt.body, local_loop_views)
                scan_block(stmt.orelse, local_loop_views)

            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                scan_block(stmt.body, local_loop_views)

            elif isinstance(stmt, ast.Try) or (
                trystar_cls is not None and isinstance(stmt, trystar_cls)
            ):
                scan_block(stmt.body, local_loop_views)
                for h in stmt.handlers:
                    scan_block(h.body, local_loop_views)
                scan_block(stmt.orelse, local_loop_views)
                scan_block(stmt.finalbody, local_loop_views)

            elif match_cls is not None and isinstance(stmt, match_cls):
                for case in stmt.cases:
                    scan_block(case.body, local_loop_views)

    scan_block(fn.body, {})
    return findings


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []
    imported_splits = _collect_imported_splits(tree)
    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            findings.extend(_analyze_function(node, imported_splits))
    findings.sort(key=lambda d: (int(d["line"]), int(d["col"])))
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np

def shift_segments(batch, offsets):
    chunks = np.split(batch.indices, offsets)
    for i in range(1, len(chunks)):
        chunks[i] -= offsets[i - 1]
    return chunks
""",
    """
def partition_backend(data, cutpoints, np_):
    parts = np_.split(data, cutpoints)
    for part in parts:
        part *= 2.0
    return parts
""",
    """
import torch

def split_and_zero_first(tensor, sections):
    left, right = torch.split(tensor, sections)
    left[0] = 0.0
    return left, right
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

def shift_segments_out_of_place(batch, offsets):
    chunks = np.split(batch.indices, offsets)
    for i in range(1, len(chunks)):
        chunks[i] = chunks[i] - offsets[i - 1]
    return chunks
""",
    """
import numpy as np

def shift_segments_copied(batch, offsets):
    chunks = np.split(batch.indices.copy(), offsets)
    for i in range(1, len(chunks)):
        chunks[i] -= offsets[i - 1]
    return chunks
""",
    """
import jax.numpy as jnp

def shift_segments_jax(batch, offsets):
    chunks = jnp.split(batch.indices, offsets)
    for i in range(1, len(chunks)):
        chunks[i] -= offsets[i - 1]
    return chunks
""",
    """
import numpy as np

def shift_local_array(n, offsets):
    arr = np.arange(n)
    chunks = np.split(arr, offsets)
    for i in range(1, len(chunks)):
        chunks[i] -= offsets[i - 1]
    return chunks
""",
    """
import torch

class TransformerBlock:
    def forward(self, x, sections):
        x = self.proj(x)
        q, k = torch.split(x, sections)
        q += 1.0
        return q, k

    def clone_then_split(self, x, sections):
        x = x.detach().clone()
        a, b = torch.split(x, sections)
        a *= 2.0
        return a, b
""",
]
