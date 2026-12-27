"""Static detector for unrestored global PRNG state in context managers."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from typing import Any

DETECTOR_ID = "d17_rng_context_manager_leak"
TITLE = "Unrestored Global PRNG State in Scoped Context Managers"
FAILURE_CLASS = "symmetry_violation"

_SCOPING_HINTS = ("seed", "rng", "random", "temp", "local", "fork", "scoped", "preserve", "repro")
_RESTORE_HELPER_HINTS = ("restore", "set_rng", "set_state", "load_state", "reset_rng")
_TRY_NODES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)

_RNG_SPECS: dict[tuple[str, str], tuple[str, str]] = {
    ("random", "seed"): ("python_random", "seed"),
    ("random", "getstate"): ("python_random", "save"),
    ("random", "setstate"): ("python_random", "restore"),
    ("numpy.random", "seed"): ("numpy_random", "seed"),
    ("numpy.random", "get_state"): ("numpy_random", "save"),
    ("numpy.random", "set_state"): ("numpy_random", "restore"),
    ("torch", "manual_seed"): ("torch_cpu", "seed"),
    ("torch", "seed"): ("torch_cpu", "seed"),
    ("torch.random", "manual_seed"): ("torch_cpu", "seed"),
    ("torch.random", "seed"): ("torch_cpu", "seed"),
    ("torch", "get_rng_state"): ("torch_cpu", "save"),
    ("torch.random", "get_rng_state"): ("torch_cpu", "save"),
    ("torch", "set_rng_state"): ("torch_cpu", "restore"),
    ("torch.random", "set_rng_state"): ("torch_cpu", "restore"),
    ("torch", "fork_rng"): ("torch_all", "auto"),
    ("torch.random", "fork_rng"): ("torch_all", "auto"),
    ("torch.cuda.random", "fork_rng"): ("torch_all", "auto"),
    ("torch.cuda", "manual_seed"): ("torch_cuda", "seed"),
    ("torch.cuda", "manual_seed_all"): ("torch_cuda", "seed"),
    ("torch.cuda", "get_rng_state"): ("torch_cuda", "save"),
    ("torch.cuda", "get_rng_state_all"): ("torch_cuda", "save"),
    ("torch.cuda", "set_rng_state"): ("torch_cuda", "restore"),
    ("torch.cuda", "set_rng_state_all"): ("torch_cuda", "restore"),
}


def _iter_shallow_nodes(root: ast.AST) -> Iterator[ast.AST]:
    stack: list[ast.AST] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _contains_yield(nodes: list[ast.stmt]) -> bool:
    for st in nodes:
        for n in _iter_shallow_nodes(st):
            if isinstance(n, (ast.Yield, ast.YieldFrom)):
                return True
    return False


def _dotted_name(node: ast.AST) -> str:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _build_import_aliases(tree: ast.AST) -> dict[str, str]:
    aliases: dict[str, str] = {"np": "numpy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                aliases[local] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                aliases[local] = f"{node.module}.{alias.name}"
    return aliases


def _resolve_call_name(call: ast.Call, aliases: dict[str, str]) -> str:
    raw = _dotted_name(call.func)
    if not raw:
        return ""
    parts = raw.split(".")
    if parts[0] in aliases:
        resolved_head = aliases[parts[0]]
        return ".".join([resolved_head] + parts[1:])
    return raw


def _classify_rng_call(resolved: str) -> tuple[str, str] | None:
    if "." not in resolved:
        return None
    mod, fn = resolved.rsplit(".", 1)
    return _RNG_SPECS.get((mod, fn))


def _is_contextmanager_decorator(dec: ast.AST) -> bool:
    dn = _dotted_name(dec)
    return (
        dn
        in (
            "contextmanager",
            "contextlib.contextmanager",
            "asynccontextmanager",
            "contextlib.asynccontextmanager",
        )
        or dn.endswith(".contextmanager")
        or dn.endswith(".asynccontextmanager")
    )


def _split_yield_phases(stmts: list[ast.stmt]) -> tuple[list[ast.AST], list[ast.AST], bool]:
    setup_nodes: list[ast.AST] = []
    teardown_nodes: list[ast.AST] = []
    saw_any_yield = False

    def _walk_block(block: list[ast.stmt], in_teardown: bool = False) -> bool:
        nonlocal saw_any_yield
        local_saw = False
        for st in block:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, _TRY_NODES):
                if _contains_yield(st.body):
                    saw_any_yield = True
                    _walk_block(st.body, in_teardown=in_teardown)
                    for h in st.handlers:
                        _walk_block(h.body, in_teardown=True)
                    _walk_block(st.orelse, in_teardown=True)
                    _walk_block(st.finalbody, in_teardown=True)
                    local_saw = True
                else:
                    target = teardown_nodes if (in_teardown or local_saw) else setup_nodes
                    target.append(st)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    (teardown_nodes if (in_teardown or local_saw) else setup_nodes).append(
                        item.context_expr
                    )
                if _contains_yield(st.body):
                    saw_any_yield = True
                    _walk_block(st.body, in_teardown=in_teardown)
                    local_saw = True
                else:
                    (teardown_nodes if (in_teardown or local_saw) else setup_nodes).extend(st.body)
            elif isinstance(st, ast.If):
                body_has_y = _contains_yield(st.body)
                else_has_y = _contains_yield(st.orelse)
                if body_has_y or else_has_y:
                    saw_any_yield = True
                    (teardown_nodes if (in_teardown or local_saw) else setup_nodes).append(st.test)
                    _walk_block(st.body, in_teardown=in_teardown or local_saw)
                    _walk_block(st.orelse, in_teardown=in_teardown or local_saw)
                    body_early_exit = bool(st.body) and isinstance(
                        st.body[-1], (ast.Return, ast.Raise)
                    )
                    if not (body_early_exit and not else_has_y):
                        if body_has_y and (not st.orelse or else_has_y):
                            local_saw = True
                else:
                    target = teardown_nodes if (in_teardown or local_saw) else setup_nodes
                    target.append(st)
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                any_case_y = any(_contains_yield(c.body) for c in st.cases)
                if any_case_y:
                    saw_any_yield = True
                    for c in st.cases:
                        _walk_block(c.body, in_teardown=in_teardown or local_saw)
                    local_saw = True
                else:
                    target = teardown_nodes if (in_teardown or local_saw) else setup_nodes
                    target.append(st)
            else:
                has_y = any(
                    isinstance(n, (ast.Yield, ast.YieldFrom)) for n in _iter_shallow_nodes(st)
                )
                if has_y:
                    saw_any_yield = True
                    local_saw = True
                    continue
                if in_teardown or local_saw:
                    teardown_nodes.append(st)
                else:
                    setup_nodes.append(st)
        return local_saw

    _walk_block(stmts)
    return setup_nodes, teardown_nodes, saw_any_yield


def _extract_rng_events(
    nodes: list[ast.AST], aliases: dict[str, str]
) -> tuple[dict[str, int], set[str], bool, bool]:
    seeded: dict[str, int] = {}
    restored: set[str] = set()
    uses_fork_rng = False
    has_restore_helper = False

    for root in nodes:
        for n in _iter_shallow_nodes(root):
            if not isinstance(n, ast.Call):
                continue
            resolved = _resolve_call_name(n, aliases)
            cls = _classify_rng_call(resolved)
            if cls is not None:
                fam, role = cls
                if role == "seed":
                    seeded.setdefault(fam, n.lineno)
                elif role == "restore":
                    restored.add(fam)
                elif role == "auto" and fam == "torch_all":
                    uses_fork_rng = True
            else:
                leaf = (
                    n.func.attr
                    if isinstance(n.func, ast.Attribute)
                    else (n.func.id if isinstance(n.func, ast.Name) else "")
                ).lower()
                if any(h in leaf for h in _RESTORE_HELPER_HINTS):
                    has_restore_helper = True
    return seeded, restored, uses_fork_rng, has_restore_helper


def _check_cm_pair(
    name: str,
    setup_nodes: list[ast.AST],
    teardown_nodes: list[ast.AST],
    aliases: dict[str, str],
) -> list[dict[str, Any]]:
    seeded, _, uses_fork_setup, _ = _extract_rng_events(setup_nodes, aliases)
    if not seeded:
        return []
    _, restored, uses_fork_teardown, has_restore_helper = _extract_rng_events(
        teardown_nodes, aliases
    )
    if uses_fork_setup or uses_fork_teardown:
        restored.update({"torch_cpu", "torch_cuda"})
    if has_restore_helper:
        return []

    leaked = {fam: ln for fam, ln in seeded.items() if fam not in restored}
    if not leaked:
        return []

    is_asymmetric = bool(restored)
    name_hints_scoping = any(h in name.lower() for h in _SCOPING_HINTS)
    confidence = "high" if (is_asymmetric or name_hints_scoping) else "medium"

    findings: list[dict[str, Any]] = []
    for fam, ln in sorted(leaked.items(), key=lambda kv: kv[1]):
        extra = f" (while restoring {sorted(restored)})" if is_asymmetric else ""
        findings.append(
            {
                "line": ln,
                "col": 0,
                "symbol": name,
                "confidence": confidence,
                "message": (
                    f"Context manager '{name}' seeds global PRNG family '{fam}' without saving/restoring "
                    f"its state on exit{extra}, leaking modified global RNG state to callers."
                ),
            }
        )
    return findings


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    aliases = _build_import_aliases(tree)
    findings: list[dict[str, Any]] = []

    def _visit(node: ast.AST, prefix: str = "") -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                cname = f"{prefix}.{child.name}" if prefix else child.name
                enter_fn = next(
                    (
                        m
                        for m in child.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and m.name in ("__enter__", "__aenter__")
                    ),
                    None,
                )
                exit_fn = next(
                    (
                        m
                        for m in child.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and m.name in ("__exit__", "__aexit__")
                    ),
                    None,
                )
                if enter_fn is not None and exit_fn is not None:
                    findings.extend(
                        _check_cm_pair(cname, list(enter_fn.body), list(exit_fn.body), aliases)
                    )
                _visit(child, cname)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fname = f"{prefix}.{child.name}" if prefix else child.name
                if any(_is_contextmanager_decorator(d) for d in child.decorator_list):
                    setup_nodes, teardown_nodes, saw_yield = _split_yield_phases(child.body)
                    if saw_yield:
                        findings.extend(_check_cm_pair(fname, setup_nodes, teardown_nodes, aliases))
                _visit(child, fname)

    _visit(tree)
    return findings


SELF_TEST_POSITIVES = [
    """
import contextlib
import numpy as np
import torch

@contextlib.contextmanager
def temp_seed(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)
""",
    """
import random
import torch

class ScopedRNG:
    def __init__(self, seed):
        self.seed = seed
    def __enter__(self):
        self.py_state = random.getstate()
        random.seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
    def __exit__(self, exc_type, exc, tb):
        random.setstate(self.py_state)
""",
    """
from contextlib import contextmanager
import numpy as np

@contextmanager
def local_numpy_seed(seed):
    np.random.seed(seed)
    yield
""",
]

SELF_TEST_NEGATIVES = [
    """
import contextlib
import numpy as np
import torch

@contextlib.contextmanager
def temp_seed_safe(seed):
    np_state = np.random.get_state()
    th_state = torch.get_rng_state()
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        np.random.set_state(np_state)
        torch.set_rng_state(th_state)
""",
    """
import contextlib
import torch

@contextlib.contextmanager
def torch_fork_safe(seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        yield
""",
    """
import random
import numpy as np
import torch

def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
""",
    """
import contextlib
import torch

@contextlib.contextmanager
def custom_restore_safe(seed):
    saved = save_all_rng()
    torch.manual_seed(seed)
    try:
        yield
    finally:
        restore_all_rng(saved)
""",
    """
import contextlib
import numpy as np

@contextlib.contextmanager
def branched_yield_safe(seed, use_try=True):
    state = np.random.get_state()
    np.random.seed(seed)
    if use_try:
        try:
            yield
        finally:
            np.random.set_state(state)
    else:
        yield
        np.random.set_state(state)
""",
    """
import contextlib
import numpy as np

@contextlib.contextmanager
def optional_seed_safe(seed):
    if seed is None:
        yield
        return
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)
""",
]
