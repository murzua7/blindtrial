"""Static AST detector for zero-avoidance guards using sign(x) (where sign(0) == 0)."""

from __future__ import annotations

import ast
import re
from typing import Any

DETECTOR_ID = "d14_sign_zero_guard_vanishes"
TITLE = "Zero-Avoidance Perturbation Using `sign(x)` Vanishes at Exact Zero"
FAILURE_CLASS = "identity_violation"

_ABS_NAMES = frozenset({"abs", "fabs", "absolute"})
_EPS_RE = re.compile(r"(?:^|_)(?:eps(?:ilon)?|tol(?:erance)?|tiny|min_val|floor)(?:_|\d|$)")


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _expr_key(node: ast.AST) -> str:
    return ast.unparse(node)


def _is_zero_const(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value == 0
    )


def _unwrap_cast(node: ast.AST) -> ast.AST:
    """Unwrap harmless type casts like `(abs(x) < eps).astype(float)`."""
    while isinstance(node, ast.Call):
        fn = _call_name(node.func)
        if fn in {"astype", "to", "float", "double"} and isinstance(node.func, ast.Attribute):
            node = node.func.value
        elif fn in {"float", "asarray", "array"} and len(node.args) >= 1:
            node = node.args[0]
        else:
            break
    return node


def _is_abs_call(node: ast.AST) -> ast.expr | None:
    if isinstance(node, ast.Call):
        fn = _call_name(node.func)
        if fn in _ABS_NAMES:
            if len(node.args) == 1:
                return node.args[0]
            if len(node.args) == 0 and isinstance(node.func, ast.Attribute):
                return node.func.value
    return None


def _is_sign_call(node: ast.AST) -> ast.expr | None:
    if isinstance(node, ast.Call):
        fn = _call_name(node.func)
        if fn == "sign":
            if len(node.args) == 1:
                return node.args[0]
            if len(node.args) == 0 and isinstance(node.func, ast.Attribute):
                return node.func.value
    return None


def _flatten_mul(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _flatten_mul(node.left) + _flatten_mul(node.right)
    return [node]


def _extract_near_zero_cond(cond: ast.AST) -> tuple[ast.expr, bool, ast.expr | None] | None:
    """Return (target_expr, is_inverted, tol_expr) for `abs(x) < tol`, `abs(x) >= tol`, `x == 0`."""
    cond = _unwrap_cast(cond)
    if isinstance(cond, ast.Compare) and len(cond.ops) == 1 and len(cond.comparators) == 1:
        op, lhs, rhs = cond.ops[0], cond.left, cond.comparators[0]
        if isinstance(op, (ast.Lt, ast.LtE)):
            t = _is_abs_call(lhs)
            if t is not None:
                return t, False, rhs
            t2 = _is_abs_call(rhs)
            if t2 is not None:
                return t2, True, lhs
        if isinstance(op, (ast.Gt, ast.GtE)):
            t = _is_abs_call(rhs)
            if t is not None:
                return t, False, lhs
            t2 = _is_abs_call(lhs)
            if t2 is not None:
                return t2, True, rhs
        if isinstance(op, ast.Eq):
            if _is_zero_const(rhs):
                return lhs, False, None
            if _is_zero_const(lhs):
                return rhs, False, None
        if isinstance(op, ast.NotEq):
            if _is_zero_const(rhs):
                return lhs, True, None
            if _is_zero_const(lhs):
                return rhs, True, None
    return None


def _has_zero_safe_wrapper(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_name(sub.func) in {"where", "copysign"}:
            return True
    return False


def _uses_expr_outside_sign(node: ast.AST, target_key: str) -> bool:
    """Return True if `target_key` appears anywhere in `node` outside a `sign(target)` call."""
    stack = [node]
    while stack:
        cur = stack.pop()
        s = _is_sign_call(cur)
        if s is not None and _expr_key(s) == target_key:
            continue
        if isinstance(cur, ast.expr) and _expr_key(cur) == target_key:
            return True
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _contains_bare_sign_of(node: ast.AST, target_key: str) -> bool:
    if _has_zero_safe_wrapper(node):
        return False
    for sub in ast.walk(node):
        s = _is_sign_call(sub)
        if s is not None and _expr_key(s) == target_key:
            return True
    return False


def _is_zero_guard_branch(branch: ast.AST, target_key: str, tol_expr: ast.expr | None) -> bool:
    """Match zero-guard replacement branches (`eps * sign(x)`, `x + eps * sign(x)`) but not odd functions like `sign(x) * x**2`."""
    if not _contains_bare_sign_of(branch, target_key):
        return False
    if isinstance(branch, ast.BinOp) and isinstance(branch.op, (ast.Add, ast.Sub)):
        left_is_t = _expr_key(branch.left) == target_key
        right_is_t = _expr_key(branch.right) == target_key
        if (
            left_is_t
            and _contains_bare_sign_of(branch.right, target_key)
            and not _uses_expr_outside_sign(branch.right, target_key)
        ):
            return True
        if (
            right_is_t
            and _contains_bare_sign_of(branch.left, target_key)
            and not _uses_expr_outside_sign(branch.left, target_key)
        ):
            return True
    if _uses_expr_outside_sign(branch, target_key):
        return False
    if tol_expr is None:
        return True
    if _is_small_eps(tol_expr):
        return True
    tol_key = _expr_key(tol_expr)
    for f in _flatten_mul(branch):
        if _expr_key(f) == tol_key or _is_small_eps(f):
            return True
    return False


def _is_small_eps(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return 0 < float(node.value) <= 1e-3
    if isinstance(node, ast.Name):
        return bool(_EPS_RE.search(node.id.lower()))
    if isinstance(node, ast.Attribute):
        return bool(_EPS_RE.search(node.attr.lower()))
    return False


def _iter_scope_nodes(scope: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _used_as_divisor(scope_nodes: list[ast.AST], target_key: str, after_line: int) -> bool:
    for sub in scope_nodes:
        ln = getattr(sub, "lineno", 0)
        if ln <= after_line:
            continue
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
            if _expr_key(sub.right) == target_key:
                return True
        if (
            isinstance(sub, ast.Call)
            and _call_name(sub.func) in {"divide", "true_divide"}
            and len(sub.args) >= 2
        ):
            if _expr_key(sub.args[1]) == target_key:
                return True
    return False


def _enclosing_symbol(parent_map: dict[ast.AST, ast.AST], target: ast.AST) -> str:
    cur: ast.AST | None = target
    parts: list[str] = []
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            parts.append(cur.name)
        cur = parent_map.get(cur)
    return ".".join(reversed(parts)) if parts else "<module>"


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def add(node: ast.AST, confidence: str, msg: str) -> None:
        key = (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
        if key not in seen:
            seen.add(key)
            findings.append(
                {
                    "line": key[0],
                    "col": key[1],
                    "symbol": _enclosing_symbol(parent_map, node),
                    "confidence": confidence,
                    "message": msg,
                }
            )

    def check_masked_sign_term(expr: ast.AST, tkey: str) -> bool:
        factors = _flatten_mul(expr)
        has_guard = False
        has_sign = False
        for f in factors:
            cond = _extract_near_zero_cond(f)
            if cond is not None and not cond[1] and _expr_key(cond[0]) == tkey:
                has_guard = True
            s = _is_sign_call(f)
            if s is not None and _expr_key(s) == tkey:
                has_sign = True
        return has_guard and has_sign and not _has_zero_safe_wrapper(expr)

    def check_eps_sign_term(expr: ast.AST, tkey: str) -> bool:
        factors = _flatten_mul(expr)
        if len(factors) != 2:
            return False
        a, b = factors
        s_a, s_b = _is_sign_call(a), _is_sign_call(b)
        if s_a is not None and _expr_key(s_a) == tkey and _is_small_eps(b):
            return True
        if s_b is not None and _expr_key(s_b) == tkey and _is_small_eps(a):
            return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Add, ast.Sub)):
            tkey = _expr_key(node.target)
            if check_masked_sign_term(node.value, tkey):
                add(
                    node,
                    "high",
                    (
                        f"Zero-guard `{ast.unparse(node)}` multiplies by `sign({tkey})`, "
                        f"which evaluates to 0.0 when `{tkey} == 0`, leaving exact zero "
                        "unguarded (use `copysign` or `where(x == 0, eps, ...)`)."
                    ),
                )
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            tkey = _expr_key(node.targets[0])
            if isinstance(node.value, ast.BinOp) and isinstance(node.value.op, (ast.Add, ast.Sub)):
                if (
                    _expr_key(node.value.left) == tkey
                    and check_masked_sign_term(node.value.right, tkey)
                ) or (
                    isinstance(node.value.op, ast.Add)
                    and _expr_key(node.value.right) == tkey
                    and check_masked_sign_term(node.value.left, tkey)
                ):
                    add(
                        node,
                        "high",
                        (
                            f"Zero-guard `{ast.unparse(node)}` multiplies by `sign({tkey})`, "
                            f"which evaluates to 0.0 when `{tkey} == 0`, leaving exact zero "
                            "unguarded (use `copysign` or `where(x == 0, eps, ...)`)."
                        ),
                    )
            if isinstance(node.targets[0], ast.Subscript):
                cond = _extract_near_zero_cond(node.targets[0].slice)
                if cond is not None and not cond[1]:
                    base_key = _expr_key(node.targets[0].value)
                    sub_key = _expr_key(node.targets[0])
                    if _expr_key(cond[0]) == base_key:
                        if _is_zero_guard_branch(
                            node.value, base_key, cond[2]
                        ) or _is_zero_guard_branch(node.value, sub_key, cond[2]):
                            add(
                                node,
                                "high",
                                (
                                    f"Masked zero-guard `{ast.unparse(node)}` uses `sign(...)`, "
                                    "which maps exact 0.0 to 0.0 instead of +/-eps."
                                ),
                            )
        elif (
            isinstance(node, ast.Call) and _call_name(node.func) == "where" and len(node.args) == 3
        ):
            cond_res = _extract_near_zero_cond(node.args[0])
            if cond_res is not None:
                target, inverted, tol_expr = cond_res
                tkey = _expr_key(target)
                small_branch = node.args[2] if inverted else node.args[1]
                normal_branch = node.args[1] if inverted else node.args[2]
                if _expr_key(normal_branch) == tkey and _is_zero_guard_branch(
                    small_branch, tkey, tol_expr
                ):
                    add(
                        node,
                        "high",
                        (
                            f"Conditional zero-guard `{ast.unparse(node)}` uses `sign({tkey})` "
                            f"in the near-zero branch; since `sign(0) == 0`, exact `{tkey} == 0` "
                            "remains zero (use `copysign` or `where(x >= 0, eps, -eps)`)."
                        ),
                    )
        elif isinstance(node, ast.IfExp):
            cond_res = _extract_near_zero_cond(node.test)
            if cond_res is not None:
                target, inverted, tol_expr = cond_res
                tkey = _expr_key(target)
                small_branch = node.orelse if inverted else node.body
                normal_branch = node.body if inverted else node.orelse
                if _expr_key(normal_branch) == tkey and _is_zero_guard_branch(
                    small_branch, tkey, tol_expr
                ):
                    add(
                        node,
                        "high",
                        (
                            f"Ternary zero-guard `{ast.unparse(node)}` uses `sign({tkey})`, "
                            "which evaluates to 0.0 at exact zero."
                        ),
                    )

    scopes: list[ast.AST] = [tree] + [
        n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for scope in scopes:
        scope_nodes = _iter_scope_nodes(scope)
        for node in scope_nodes:
            if isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Add, ast.Sub)):
                tkey = _expr_key(node.target)
                if check_eps_sign_term(node.value, tkey) and _used_as_divisor(
                    scope_nodes, tkey, node.lineno
                ):
                    add(
                        node,
                        "medium",
                        (
                            f"Perturbation `{ast.unparse(node)}` before dividing by `{tkey}` "
                            f"vanishes at `{tkey} == 0` because `sign(0) == 0`."
                        ),
                    )
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                tkey = _expr_key(node.targets[0])
                if isinstance(node.value, ast.BinOp) and isinstance(
                    node.value.op, (ast.Add, ast.Sub)
                ):
                    is_self_perturb = (
                        _expr_key(node.value.left) == tkey
                        and check_eps_sign_term(node.value.right, tkey)
                    ) or (
                        isinstance(node.value.op, ast.Add)
                        and _expr_key(node.value.right) == tkey
                        and check_eps_sign_term(node.value.left, tkey)
                    )
                    if is_self_perturb and _used_as_divisor(scope_nodes, tkey, node.lineno):
                        add(
                            node,
                            "medium",
                            (
                                f"Perturbation `{ast.unparse(node)}` before dividing by `{tkey}` "
                                f"vanishes at `{tkey} == 0` because `sign(0) == 0`."
                            ),
                        )
    findings.sort(key=lambda f: (f["line"], f["col"]))
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np

def safe_sinc(omega, delta):
    arg = 0.5 * delta * omega
    arg += 1e-8 * (np.abs(arg) < 1e-8) * np.sign(arg)
    return np.sin(arg) / arg
""",
    """
import numpy as np

def inverse_guarded(d, eps=1e-12):
    d = np.where(np.abs(d) < eps, eps * np.sign(d), d)
    return 1.0 / d
""",
    """
import numpy as np

def nudge_denom(x):
    x = x + 1e-9 * np.sign(x)
    return np.sin(x) / x
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

def safe_sinc_double_where(omega, delta):
    arg = 0.5 * delta * omega
    safe_arg = np.where(arg == 0.0, 1.0, arg)
    return np.where(arg == 0.0, 1.0, np.sin(safe_arg) / safe_arg)
""",
    """
import numpy as np

def safe_copysign_guard(d, eps=1e-12):
    d = np.where(np.abs(d) < eps, np.copysign(eps, d), d)
    return 1.0 / d
""",
    """
import numpy as np

def fgsm_step(x, grad, eps=1e-3):
    x = x + eps * np.sign(grad)
    return x
""",
    """
import numpy as np

def soft_threshold(x, lam):
    return np.sign(x) * np.maximum(np.abs(x) - lam, 0.0)
""",
    """
import numpy as np

def piecewise_odd_quadratic(x):
    return np.where(np.abs(x) < 1.0, np.sign(x) * (x ** 2), x)
""",
    """
import numpy as np

def f_no_div(x):
    x = x + 1e-9 * np.sign(x)
    return x

def f_unrelated_div(x):
    return 1.0 / x
""",
]
