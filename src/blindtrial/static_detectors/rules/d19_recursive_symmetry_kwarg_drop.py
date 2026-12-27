"""Detector: Recursive symmetry-delegation call drops active optional parameter."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID: str = "d19_recursive_symmetry_kwarg_drop"
TITLE: str = "Recursive symmetry-delegation call drops active optional parameter"
FAILURE_CLASS: str = "symmetry_violation"

_SKIP_OPT_NAMES = frozenset(
    {
        "depth",
        "level",
        "seen",
        "visited",
        "memo",
        "cache",
        "first",
        "root",
        "recurse",
        "recursive",
        "top_level",
        "initial",
        "check",
        "validate",
        "verbose",
        "debug",
        "log",
        "warn",
        "warning",
    }
)


def _walk_without_nested_defs(root: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return out


def _walk_list_without_nested_defs(roots: list[ast.AST]) -> set[ast.AST]:
    out: set[ast.AST] = set()
    stack: list[ast.AST] = list(roots)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.add(node)
        stack.extend(ast.iter_child_nodes(node))
    return out


def _is_self_call(call: ast.Call, fn_name: str, is_method: bool) -> bool:
    if not is_method:
        return isinstance(call.func, ast.Name) and call.func.id == fn_name
    return (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in {"self", "cls"}
        and call.func.attr == fn_name
    )


def _has_symmetry_transform(call: ast.Call, eff_pos: list[str]) -> bool:
    pos_set = set(eff_pos)
    # 1. Negated or inverted parameter passed positionally or by keyword
    for a in call.args:
        if (
            isinstance(a, ast.UnaryOp)
            and isinstance(a.op, (ast.USub, ast.Invert))
            and isinstance(a.operand, ast.Name)
            and a.operand.id in pos_set
        ):
            return True
    for kw in call.keywords:
        if (
            kw.arg in pos_set
            and isinstance(kw.value, ast.UnaryOp)
            and isinstance(kw.value.op, (ast.USub, ast.Invert))
            and isinstance(kw.value.operand, ast.Name)
            and kw.value.operand.id == kw.arg
        ):
            return True
    # 2. Swapped positional parameters: fn(b, a) when signature is (a, b)
    if len(call.args) >= 2:
        arg_names = [a.id if isinstance(a, ast.Name) else None for a in call.args]
        limit = min(len(arg_names), len(eff_pos))
        for i in range(limit):
            for j in range(i + 1, limit):
                if arg_names[i] == eff_pos[j] and arg_names[j] == eff_pos[i]:
                    return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect recursive symmetry-delegation calls that silently drop optional parameters."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def scan_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, sym_name: str, in_class: bool) -> None:
        args = fn.args
        pos_args = [a.arg for a in args.posonlyargs] + [a.arg for a in args.args]
        is_method = bool(in_class and pos_args and pos_args[0] in {"self", "cls"})
        offset = 1 if is_method else 0
        eff_pos = pos_args[offset:]

        n_all = len(pos_args)
        n_def = len(args.defaults)
        opt_pos: dict[str, int] = {}
        if n_def > 0:
            for full_idx in range(n_all - n_def, n_all):
                if full_idx >= offset:
                    opt_pos[pos_args[full_idx]] = full_idx - offset
        opt_kwonly = {
            a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=False) if d is not None
        }
        all_opts = set(opt_pos) | opt_kwonly
        if not all_opts:
            return

        fn_nodes = _walk_without_nested_defs(fn)

        for node in fn_nodes:
            if not isinstance(node, ast.If):
                continue
            test_nodes = _walk_list_without_nested_defs([node.test])
            for branch_stmts in (node.body, node.orelse):
                if not branch_stmts:
                    continue
                branch_nodes = _walk_list_without_nested_defs(list(branch_stmts))
                branch_and_test = branch_nodes | test_nodes
                branch_used = {
                    o.id
                    for o in branch_and_test
                    if isinstance(o, ast.Name) and isinstance(o.ctx, ast.Load)
                }
                outside_used = {
                    o.id
                    for o in fn_nodes
                    if o not in branch_and_test
                    and o is not node
                    and isinstance(o, ast.Name)
                    and isinstance(o.ctx, ast.Load)
                }
                for call in branch_nodes:
                    if not isinstance(call, ast.Call):
                        continue
                    if not _is_self_call(call, fn.name, is_method):
                        continue
                    if any(kw.arg is None for kw in call.keywords):
                        continue
                    if any(isinstance(a, ast.Starred) for a in call.args):
                        continue
                    if not _has_symmetry_transform(call, eff_pos):
                        continue

                    passed_kw = {kw.arg for kw in call.keywords if kw.arg is not None}
                    n_passed_pos = len(call.args)
                    dropped = [
                        opt
                        for opt in sorted(all_opts)
                        if not opt.startswith("_")
                        and opt.lower() not in _SKIP_OPT_NAMES
                        and opt not in passed_kw
                        and not (opt in opt_pos and opt_pos[opt] < n_passed_pos)
                        and opt not in branch_used
                        and opt in outside_used
                    ]
                    if dropped:
                        key = (call.lineno, call.col_offset)
                        if key not in seen:
                            seen.add(key)
                            findings.append(
                                {
                                    "line": call.lineno,
                                    "col": call.col_offset,
                                    "symbol": sym_name,
                                    "confidence": "high",
                                    "message": (
                                        f"Recursive symmetry-delegation call to '{fn.name}' omits "
                                        f"active optional parameter(s) {', '.join(dropped)}, "
                                        "reverting them to defaults on the symmetric branch."
                                    ),
                                }
                            )

    def walk_tree(scope: ast.AST, prefix: list[str], in_class: bool) -> None:
        for child in ast.iter_child_nodes(scope):
            if isinstance(child, ast.ClassDef):
                walk_tree(child, prefix + [child.name], in_class=True)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scan_fn(child, ".".join(prefix + [child.name]), in_class=in_class)
                walk_tree(child, prefix + [child.name], in_class=False)
            else:
                walk_tree(child, prefix, in_class=in_class)

    walk_tree(tree, [], in_class=False)
    findings.sort(key=lambda d: (d["line"], d["col"]))
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def step_ray(origin, direction, t, wrapped_dims=None):
    if t < 0:
        pt, d = step_ray(origin, -direction, -t)
        return pt, -d
    if wrapped_dims is not None:
        origin = [x % 1.0 if i in wrapped_dims else x for i, x in enumerate(origin)]
    return origin, direction
""",
    """
def integrate_interval(a, b, f, tol=1e-6):
    if a > b:
        return -integrate_interval(b, a, f)
    h = b - a
    return h * f(0.5 * (a + b)) if h < tol else 0.0
""",
    """
def integrate_interval_else(a, b, f, tol=1e-6):
    if a > b:
        return -integrate_interval_else(b, a, f)
    else:
        h = b - a
        return h * f(0.5 * (a + b)) if h < tol else 0.0
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def step_ray_fixed(origin, direction, t, wrapped_dims=None):
    if t < 0:
        pt, d = step_ray_fixed(origin, -direction, -t, wrapped_dims=wrapped_dims)
        return pt, -d
    if wrapped_dims is not None:
        origin = [x % 1.0 if i in wrapped_dims else x for i, x in enumerate(origin)]
    return origin, direction
""",
    """
def integrate_interval_positional(a, b, f, tol=1e-6):
    if a > b:
        return -integrate_interval_positional(b, a, f, tol)
    h = b - a
    return h * f(0.5 * (a + b)) if h < tol else 0.0
""",
    """
def integrate_interval_kwargs(a, b, f, tol=1e-6, **kwargs):
    if a > b:
        return -integrate_interval_kwargs(b, a, f, tol=tol, **kwargs)
    return (b - a) * tol
""",
    """
def recursive_descent(x, depth=0):
    if x < 0:
        return -recursive_descent(-x)
    return x + depth
""",
    """
def integrate_with_out_handled(a, b, f, out=None):
    if a > b:
        res = -integrate_with_out_handled(b, a, f)
        if out is not None:
            out[...] = res
            return out
        return res
    res = (b - a) * f(0.5 * (a + b))
    if out is not None:
        out[...] = res
        return out
    return res
""",
    """
def scale_with_default_guard(x, scale=None):
    if scale is None and x < 0:
        return -scale_with_default_guard(-x)
    if scale is not None:
        return x * scale
    return x
""",
]
