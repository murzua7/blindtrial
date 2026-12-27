"""Detector: In-Place Distributed Collective on Cloned Source or Unawaited Returned Buffer."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d08_inplace_collective_wrong_target_or_unawaited"
TITLE = "In-Place Distributed Collective on Cloned Source or Unawaited Returned Buffer"
FAILURE_CLASS = "identity_violation"

_INPLACE_COLLECTIVES = frozenset(
    {
        "all_reduce",
        "reduce",
        "broadcast",
        "all_reduce_coalesced",
    }
)

_ASYNC_COLLECTIVES = frozenset(
    {
        "all_reduce",
        "reduce",
        "broadcast",
        "all_reduce_coalesced",
        "all_gather",
        "reduce_scatter",
        "all_gather_into_tensor",
        "reduce_scatter_tensor",
        "scatter",
        "gather",
        "all_to_all",
        "all_to_all_single",
    }
)

_AMBIGUOUS_COLLECTIVES = frozenset({"reduce", "broadcast", "scatter", "gather"})
_SYNC_CALLS = frozenset({"wait", "barrier", "synchronize"})
_TORCH_DIST_HINTS = ("dist", "distributed", "c10d", "nccl", "gloo", "pg", "process_group")
_COMPOUND_STMTS = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    getattr(ast, "TryStar", ast.Try),
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
)
_TRY_TYPES = (ast.Try, getattr(ast, "TryStar", ast.Try))


def _extract_clone_source(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        attr = node.func.attr
        if attr in ("clone", "copy") and not node.args:
            recv = node.func.value
            if isinstance(recv, ast.Name):
                return recv.id
            if (
                isinstance(recv, ast.Call)
                and isinstance(recv.func, ast.Attribute)
                and recv.func.attr == "detach"
                and isinstance(recv.func.value, ast.Name)
            ):
                return recv.func.value.id
        elif (
            attr in ("clone", "copy", "deepcopy")
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
        ):
            return node.args[0].id
    return None


def _extract_collective_call(node: ast.AST) -> tuple[str, str, bool] | None:
    if not isinstance(node, ast.Call):
        return None
    if not (isinstance(node.func, ast.Attribute) and node.func.attr in _ASYNC_COLLECTIVES):
        return None
    coll_name = node.func.attr
    has_async_kw = any(kw.arg == "async_op" for kw in node.keywords)
    if coll_name in _AMBIGUOUS_COLLECTIVES and not has_async_kw:
        recv_dump = ast.dump(node.func.value).lower()
        if not any(k in recv_dump for k in _TORCH_DIST_HINTS):
            return None

    buf_node = node.args[0] if node.args else None
    is_async = False
    for kw in node.keywords:
        if kw.arg in ("tensor", "tensors", "output_tensor", "tensor_list") and buf_node is None:
            buf_node = kw.value
        elif kw.arg == "async_op" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
            is_async = True

    if not isinstance(buf_node, ast.Name):
        return None
    return coll_name, buf_node.id, is_async


def _expr_references(node: ast.AST | None, var_names: set[str]) -> set[str]:
    if node is None:
        return set()
    return {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name) and sub.id in var_names}


def _block_has_sync(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        for sub in ast.walk(st):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                if sub.func.attr in _SYNC_CALLS:
                    return True
    return False


def _stmt_mutates_or_assigns(st: ast.stmt, var_name: str) -> bool:
    if isinstance(st, ast.Assign):
        for tgt in st.targets:
            if isinstance(tgt, ast.Name) and tgt.id == var_name:
                return True
            if (
                isinstance(tgt, ast.Subscript)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == var_name
            ):
                return True
    elif isinstance(st, (ast.AnnAssign, ast.AugAssign)):
        if isinstance(st.target, ast.Name) and st.target.id == var_name:
            return True
    elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
        fn = st.value.func
        if (
            isinstance(fn, ast.Attribute)
            and isinstance(fn.value, ast.Name)
            and fn.value.id == var_name
        ):
            if fn.attr.endswith("_"):
                return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def _emit(node: ast.AST, sym: str, msg: str) -> None:
        key = (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
        if key not in seen:
            seen.add(key)
            findings.append(
                {
                    "line": key[0],
                    "col": key[1],
                    "symbol": sym,
                    "confidence": "high",
                    "message": msg,
                }
            )

    def _scan_block(
        stmts: list[ast.stmt], clones: dict[str, str], reduced: set[str], sym: str
    ) -> None:
        local_clones = dict(clones)
        local_reduced = set(reduced)
        for idx, st in enumerate(stmts):
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
            ):
                dst = st.targets[0].id
                src = _extract_clone_source(st.value)
                if src is not None and src != dst:
                    local_clones[dst] = src
                    local_reduced.discard(dst)
                else:
                    local_clones.pop(dst, None)

            if not isinstance(st, _COMPOUND_STMTS):
                is_bare_expr = isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)
                call_nodes = (
                    [v for v in (getattr(st, "value", None),) if isinstance(v, ast.AST)]
                    if is_bare_expr
                    else [sub for sub in ast.walk(st) if isinstance(sub, ast.Call)]
                )
                for call in call_nodes:
                    info = _extract_collective_call(call)
                    if info is None:
                        continue
                    coll_name, buf_var, is_async = info
                    local_reduced.add(buf_var)
                    rest = stmts[idx + 1 :]

                    if coll_name in _INPLACE_COLLECTIVES:
                        unreduced_clones = [
                            dst
                            for dst, src in local_clones.items()
                            if src == buf_var and dst not in local_reduced
                        ]
                        if unreduced_clones:
                            for nxt in rest:
                                if isinstance(nxt, ast.Return):
                                    ret_vars = _expr_references(
                                        nxt.value, set(unreduced_clones) | {buf_var}
                                    )
                                    returned_clones = [c for c in unreduced_clones if c in ret_vars]
                                    if returned_clones and buf_var not in ret_vars:
                                        c_name = returned_clones[0]
                                        extra = (
                                            " and discards the `async_op=True` work handle"
                                            if (is_bare_expr and is_async)
                                            else ""
                                        )
                                        _emit(
                                            call,
                                            sym,
                                            f"In-place collective `{coll_name}` operates on `{buf_var}` instead of its "
                                            f"clone `{c_name}`{extra}, silently returning unreduced `{c_name}` while "
                                            f"mutating `{buf_var}` in place.",
                                        )
                                        break
                                unreduced_clones = [
                                    c
                                    for c in unreduced_clones
                                    if not _stmt_mutates_or_assigns(nxt, c)
                                ]
                                for sub in ast.walk(nxt):
                                    sub_info = _extract_collective_call(sub)
                                    if sub_info is not None and sub_info[1] in unreduced_clones:
                                        unreduced_clones.remove(sub_info[1])
                                if not unreduced_clones:
                                    break

                    if is_bare_expr and is_async:
                        prefix_before_ret: list[ast.stmt] = []
                        for nxt in rest:
                            if isinstance(nxt, ast.Return):
                                if buf_var in _expr_references(
                                    nxt.value, {buf_var}
                                ) and not _block_has_sync(prefix_before_ret):
                                    _emit(
                                        call,
                                        sym,
                                        f"Asynchronous collective `{coll_name}({buf_var}, ..., async_op=True)` discards its "
                                        f"work handle without calling `.wait()` before returning `{buf_var}`.",
                                    )
                                break
                            if (
                                isinstance(nxt, ast.Assign)
                                and len(nxt.targets) == 1
                                and isinstance(nxt.targets[0], ast.Name)
                                and nxt.targets[0].id == buf_var
                            ):
                                break
                            prefix_before_ret.append(nxt)

            if isinstance(st, ast.If):
                _scan_block(st.body, local_clones, local_reduced, sym)
                _scan_block(st.orelse, local_clones, local_reduced, sym)
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                _scan_block(st.body, local_clones, local_reduced, sym)
                _scan_block(st.orelse, local_clones, local_reduced, sym)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                _scan_block(st.body, local_clones, local_reduced, sym)
            elif isinstance(st, _TRY_TYPES):
                _scan_block(st.body, local_clones, local_reduced, sym)
                for h in st.handlers:
                    _scan_block(h.body, local_clones, local_reduced, sym)
                _scan_block(st.orelse, local_clones, local_reduced, sym)
                _scan_block(st.finalbody, local_clones, local_reduced, sym)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            try:
                _scan_block(node.body, {}, set(), node.name)
            except RecursionError:
                pass

    findings.sort(key=lambda d: (d["line"], d["col"]))
    return findings


SELF_TEST_POSITIVES = [
    """
import torch.distributed as dist

def all_reduce_copy(x, op):
    out = x.clone()
    dist.all_reduce(x, op=op, async_op=True)
    return out
""",
    """
import torch.distributed as dist

def sync_sum_broken(tensor, group):
    dist.all_reduce(tensor, group=group, async_op=True)
    return tensor
""",
    """
import torch.distributed as dist

def broadcast_copy_bug(x, src, group):
    buf = x.detach().clone()
    dist.broadcast(x, src=src, group=group)
    return buf
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch.distributed as dist

def all_reduce_copy_fixed(x, op):
    out = x.clone()
    dist.all_reduce(out, op=op, async_op=False)
    return out
""",
    """
import torch.distributed as dist

def all_reduce_async_waited(x, op):
    out = x.clone()
    work = dist.all_reduce(out, op=op, async_op=True)
    work.wait()
    return out
""",
    """
import torch.distributed as dist

def start_async_reduce(x, op):
    return dist.all_reduce(x, op=op, async_op=True)
""",
    """
import functools

def fold_clone(xs):
    out = xs.copy()
    functools.reduce(lambda a, b: a + b, xs)
    return out
""",
    """
import torch.distributed as dist

def maybe_reduce(x, do_reduce):
    out = x.clone()
    if do_reduce:
        dist.all_reduce(x)
        return x
    return out
""",
    """
def pubsub_broadcast(bus, msg):
    out = msg.copy()
    bus.broadcast(msg)
    return out
""",
]
