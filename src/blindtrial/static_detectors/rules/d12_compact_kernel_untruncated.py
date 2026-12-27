"""Static AST detector for untruncated compact-support smoothing/spatial kernels."""

from __future__ import annotations

import ast
import re
from typing import Any

DETECTOR_ID = "d12_compact_kernel_untruncated"
TITLE = "Compact-Support Kernel Evaluated Without Support Truncation (|u| >= 1)"
FAILURE_CLASS = "identity_violation"

_COMPACT_KERNELS = frozenset(
    {
        "triangular",
        "triangle",
        "epanechnikov",
        "epan",
        "quadratic",
        "quartic",
        "biweight",
        "bisquare",
        "triweight",
        "tricube",
        "uniform",
        "boxcar",
        "rectangular",
        "tophat",
        "parabolic",
    }
)

_STRONG_COMPACT_KERNELS = frozenset(
    {
        "epanechnikov",
        "epan",
        "quartic",
        "biweight",
        "bisquare",
        "triweight",
        "tricube",
        "boxcar",
        "tophat",
        "parabolic",
    }
)

_CLAMP_CALLS = frozenset(
    {
        "where",
        "clip",
        "clamp",
        "maximum",
        "max",
        "relu",
        "heaviside",
        "indicator",
    }
)

_KERNEL_FUNC_RE = re.compile(
    r"(?:triangular|epanechnikov|quadratic|quartic|biweight|bisquare|triweight|tricube|boxcar|parabolic).*kernel|"
    r"kernel.*(?:triangular|epanechnikov|quadratic|quartic|biweight|bisquare|triweight|tricube|boxcar|parabolic)",
    re.IGNORECASE,
)

_KERNEL_CONTEXT_RE = re.compile(
    r"(?:kernel|kern|weight|smooth|kde|gwr|loess|lowess|nadaraya|parzen)",
    re.IGNORECASE,
)

_BW_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:bw|bandwidth|radius|scale|h)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _has_inline_support_guard(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_name(sub) in _CLAMP_CALLS:
            return True
        if isinstance(sub, ast.Compare):
            return True
        if isinstance(sub, ast.IfExp):
            return True
    return False


def _is_untruncated_compact_formula(expr: ast.AST) -> bool:
    if _has_inline_support_guard(expr):
        return False
    has_sub_from_one = False
    has_ones_const = False
    for sub in ast.walk(expr):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Sub):
            if (
                isinstance(sub.left, ast.Constant)
                and not isinstance(sub.left.value, bool)
                and sub.left.value in (1, 1.0)
            ):
                has_sub_from_one = True
        if isinstance(sub, ast.Call) and _call_name(sub) in (
            "ones",
            "ones_like",
            "full",
            "full_like",
        ):
            has_ones_const = True
    return has_sub_from_one or has_ones_const


def _extract_compared_strings(test: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op = test.ops[0]
        left, comp = test.left, test.comparators[0]
        if isinstance(op, ast.Eq):
            if isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                names.add(comp.value.lower())
            elif isinstance(left, ast.Constant) and isinstance(left.value, str):
                names.add(left.value.lower())
        elif isinstance(op, ast.In) and isinstance(comp, (ast.List, ast.Tuple, ast.Set)):
            for elt in comp.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    names.add(elt.value.lower())
    elif isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        for v in test.values:
            names |= _extract_compared_strings(v)
    return names


def _collect_untruncated_dispatch_kernels(root: ast.AST) -> dict[str, tuple[int, int]]:
    found: dict[str, tuple[int, int]] = {}
    for node in ast.walk(root):
        if isinstance(node, ast.If):
            matched = _extract_compared_strings(node.test) & _COMPACT_KERNELS
            if not matched:
                continue
            if _has_inline_support_guard(ast.Module(body=node.body, type_ignores=[])):
                continue
            for stmt in node.body:
                val: ast.AST | None = None
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    val = stmt.value
                elif isinstance(stmt, ast.Assign):
                    val = stmt.value
                if val is not None and _is_untruncated_compact_formula(val):
                    for k in matched:
                        found.setdefault(k, (stmt.lineno, stmt.col_offset))
    return found


def _collect_posthoc_truncations(root: ast.AST) -> tuple[bool, set[str], tuple[int, int] | None]:
    selective_names: set[str] = set()
    selective_loc: tuple[int, int] | None = None
    has_unconditional = False

    def _is_zero_mask_stmt(stmt: ast.stmt, mask_vars: set[str]) -> bool:
        if isinstance(stmt, ast.Assign):
            if (
                isinstance(stmt.value, ast.Constant)
                and not isinstance(stmt.value.value, bool)
                and stmt.value.value in (0, 0.0)
                and any(isinstance(t, ast.Subscript) for t in stmt.targets)
            ):
                return True
            # Pre-filtered distances: d = d[d <= bw]
            if isinstance(stmt.value, ast.Subscript) and any(
                isinstance(n, ast.Compare) for n in ast.walk(stmt.value.slice)
            ):
                return True
            if _has_inline_support_guard(stmt.value):
                for sub in ast.walk(stmt.value):
                    if isinstance(sub, ast.Call) and _call_name(sub) in (
                        "where",
                        "clip",
                        "clamp",
                        "maximum",
                    ):
                        return True
            if (
                mask_vars
                and isinstance(stmt.value, ast.BinOp)
                and isinstance(stmt.value.op, ast.Mult)
            ):
                if any(isinstance(n, ast.Name) and n.id in mask_vars for n in ast.walk(stmt.value)):
                    return True
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Mult):
            if any(isinstance(n, ast.Compare) for n in ast.walk(stmt.value)):
                return True
            if mask_vars and any(
                isinstance(n, ast.Name) and n.id in mask_vars for n in ast.walk(stmt.value)
            ):
                return True
        return False

    def _inspect_if_chain(if_stmt: ast.If, mask_vars: set[str]) -> None:
        nonlocal has_unconditional, selective_names, selective_loc
        cur: ast.If | None = if_stmt
        while cur is not None:
            matched = _extract_compared_strings(cur.test) & _COMPACT_KERNELS
            if matched:
                if any(_is_zero_mask_stmt(s, mask_vars) for s in cur.body):
                    selective_names |= matched
                    if selective_loc is None:
                        selective_loc = (cur.lineno, cur.col_offset)
            else:
                if any(_is_zero_mask_stmt(s, mask_vars) for s in cur.body):
                    has_unconditional = True
            if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                cur = cur.orelse[0]
            else:
                if cur.orelse and any(_is_zero_mask_stmt(s, mask_vars) for s in cur.orelse):
                    has_unconditional = True
                cur = None

    for func in ast.walk(root):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        mask_vars: set[str] = set()
        for stmt in func.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and any(isinstance(n, ast.Compare) for n in ast.walk(stmt.value))
                and not isinstance(stmt.value, ast.Subscript)
            ):
                mask_vars.add(stmt.targets[0].id)
            if _is_zero_mask_stmt(stmt, mask_vars):
                has_unconditional = True
            elif isinstance(stmt, ast.If):
                _inspect_if_chain(stmt, mask_vars)
    return has_unconditional, selective_names, selective_loc


def _has_distance_bandwidth_division(root: ast.AST) -> bool:
    for node in ast.walk(root):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            rhs = ast.unparse(node.right)
            if _BW_TOKEN_RE.search(rhs):
                return True
    return False


def _has_kernel_context(
    container: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef, kernel_names: set[str]
) -> bool:
    if kernel_names & _STRONG_COMPACT_KERNELS:
        return True
    if _KERNEL_CONTEXT_RE.search(container.name):
        return True
    if isinstance(container, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for a in container.args.posonlyargs + container.args.args + container.args.kwonlyargs:
            if _KERNEL_CONTEXT_RE.search(a.arg):
                return True
    return False


def _analyze_container(
    container: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef, findings: list[dict[str, Any]]
) -> None:
    untruncated = _collect_untruncated_dispatch_kernels(container)
    if len(untruncated) >= 2:
        has_uncond, selective, sel_loc = _collect_posthoc_truncations(container)
        if has_uncond:
            return
        if selective:
            missing = sorted(set(untruncated.keys()) - selective)
            if missing:
                line, col = sel_loc or min(untruncated.values())
                findings.append(
                    {
                        "line": line,
                        "col": col,
                        "symbol": container.name,
                        "confidence": "high",
                        "message": (
                            f"Compact-support kernel truncation is applied only to {sorted(selective)}, "
                            f"leaving compact-support kernels {missing} untruncated for |u| >= 1 "
                            f"(producing negative or diverging weights outside bandwidth)."
                        ),
                    }
                )
        elif _has_distance_bandwidth_division(container) and _has_kernel_context(
            container, set(untruncated.keys())
        ):
            line, col = min(untruncated.values())
            findings.append(
                {
                    "line": line,
                    "col": col,
                    "symbol": container.name,
                    "confidence": "high",
                    "message": (
                        f"Compact-support kernels {sorted(untruncated.keys())} are evaluated on normalized "
                        f"distances without truncating weights to 0 for |u| >= 1."
                    ),
                }
            )
        return

    if isinstance(container, (ast.FunctionDef, ast.AsyncFunctionDef)) and _KERNEL_FUNC_RE.search(
        container.name
    ):
        if _has_inline_support_guard(container):
            return
        has_uncond, _, _ = _collect_posthoc_truncations(container)
        if has_uncond:
            return
        for stmt in container.body:
            if (
                isinstance(stmt, ast.Return)
                and stmt.value is not None
                and _is_untruncated_compact_formula(stmt.value)
            ):
                findings.append(
                    {
                        "line": stmt.lineno,
                        "col": stmt.col_offset,
                        "symbol": container.name,
                        "confidence": "medium",
                        "message": (
                            f"Compact-support kernel function `{container.name}()` returns untruncated "
                            f"formula `{ast.unparse(stmt.value)}` with no support clamping for |u| >= 1."
                        ),
                    }
                )
                break


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    findings: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            _analyze_container(node, findings)
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np

class SpatialKernel:
    def __init__(self, dvec, bandwidth, function="triangular"):
        self.dvec = dvec
        self.bandwidth = bandwidth
        self.function = function
        self.kernel = self._eval(self.dvec / self.bandwidth)
        if self.function == "bisquare":
            self.kernel[self.dvec >= self.bandwidth] = 0

    def _eval(self, zs):
        if self.function == "triangular":
            return 1 - zs
        elif self.function == "quadratic":
            return 0.75 * (1 - zs ** 2)
        elif self.function == "bisquare":
            return (1 - zs ** 2) ** 2
""",
    """
def compute_weights(dist, bw, kind="epanechnikov"):
    u = dist / bw
    if kind == "epanechnikov":
        return 0.75 * (1 - u ** 2)
    elif kind == "quartic":
        return (15.0 / 16.0) * (1 - u ** 2) ** 2
""",
    """
def epanechnikov_kernel(u):
    return 0.75 * (1.0 - u ** 2)
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

class CleanSpatialKernel:
    def __init__(self, dvec, bandwidth, function="triangular"):
        self.dvec = dvec
        self.bandwidth = bandwidth
        self.function = function
        self.kernel = self._eval(self.dvec / self.bandwidth)
        if self.function in ("bisquare", "triangular", "quadratic"):
            self.kernel[self.dvec >= self.bandwidth] = 0

    def _eval(self, zs):
        if self.function == "triangular":
            return 1 - zs
        elif self.function == "quadratic":
            return 0.75 * (1 - zs ** 2)
        elif self.function == "bisquare":
            return (1 - zs ** 2) ** 2
""",
    """
import numpy as np

def epanechnikov_kernel(u):
    return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u ** 2), 0.0)
""",
    """
import numpy as np

def infinite_kernels(dist, bw, kind="gaussian"):
    u = dist / bw
    if kind == "gaussian":
        return np.exp(-0.5 * u ** 2)
    elif kind == "exponential":
        return np.exp(-u)
""",
    """
def legendre_p2(x):
    return 0.5 * (3.0 * x ** 2 - 1.0)
""",
    """
def lr_decay(epoch, max_epochs, mode="triangular"):
    u = epoch / max_epochs
    if mode == "triangular":
        return 1.0 - u
    elif mode == "quadratic":
        return (1.0 - u) ** 2
""",
    """
import numpy as np

class ElifTruncatedKernel:
    def __init__(self, dvec, bandwidth, function="triangular"):
        self.dvec = dvec
        self.bandwidth = bandwidth
        self.function = function
        self.kernel = self._eval(self.dvec / self.bandwidth)
        if self.function == "bisquare":
            self.kernel[self.dvec >= self.bandwidth] = 0
        elif self.function == "triangular":
            self.kernel[self.dvec >= self.bandwidth] = 0
        elif self.function == "quadratic":
            self.kernel[self.dvec >= self.bandwidth] = 0

    def _eval(self, zs):
        if self.function == "triangular":
            return 1 - zs
        elif self.function == "quadratic":
            return 0.75 * (1 - zs ** 2)
        elif self.function == "bisquare":
            return (1 - zs ** 2) ** 2
""",
]
