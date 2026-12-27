from __future__ import annotations

import ast
import math
from typing import Any

DETECTOR_ID: str = "d04_lp_norm_missing_abs"
TITLE: str = "L_p norm / Minkowski distance missing abs() before power p"
FAILURE_CLASS: str = "formula_or_lag"

_NONNEG_CALLS = {
    "abs",
    "fabs",
    "absolute",
    "relu",
    "relu_",
    "abs_",
    "softplus",
    "exp",
    "sigmoid",
    "softmax",
    "hypot",
    "norm",
    "square",
    "sqrt",
    "cdist",
    "pdist",
    "clip",
    "clamp",
    "clamp_min",
    "maximum",
}
_NONNEG_PASSTHROUGH_METHODS = {
    "astype",
    "to",
    "float",
    "double",
    "half",
    "type",
    "copy",
    "clone",
    "detach",
    "contiguous",
    "cpu",
    "cuda",
    "numpy",
    "reshape",
    "view",
    "squeeze",
    "unsqueeze",
    "transpose",
    "permute",
    "ravel",
    "flatten",
}
_LOG_CALLS = {"log", "log2", "log10", "log1p"}
_SUM_MODULES = {
    "np",
    "numpy",
    "jnp",
    "torch",
    "tf",
    "math",
    "xp",
    "cp",
    "mx",
    "mlx",
    "backend",
    "K",
    "F",
    "ops",
}
_TRY_TYPES: tuple[type[ast.AST], ...] = tuple(
    t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None
)
_MATCH_TYPE = getattr(ast, "Match", None)


def _strip_ctx(node: ast.AST) -> str:
    return (
        ast.dump(node, include_attributes=False)
        .replace(", ctx=Load()", "")
        .replace(", ctx=Store()", "")
        .replace("ctx=Load()", "")
        .replace("ctx=Store()", "")
    )


def _const_num(node: ast.AST) -> float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        val = float(node.value)
        return val if math.isfinite(val) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _const_num(node.operand)
        return -v if v is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_num(node.operand)
    return None


def _is_even_nonzero_int(val: float) -> bool:
    if not math.isfinite(val) or val == 0.0:
        return False
    iv = int(round(val))
    return float(iv) == val and iv % 2 == 0


def _extract_pow(node: ast.AST) -> tuple[ast.AST, ast.AST] | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return node.left, node.right
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id == "pow" and len(node.args) == 2:
            return node.args[0], node.args[1]
        if isinstance(fn, ast.Attribute) and fn.attr in {"pow", "power"}:
            if len(node.args) == 1:
                return fn.value, node.args[0]
            if len(node.args) == 2:
                return node.args[0], node.args[1]
    return None


def _extract_sum_arg(node: ast.AST) -> ast.AST | None:
    if not isinstance(node, ast.Call):
        return None
    fn = node.func
    if isinstance(fn, ast.Name) and fn.id in {"sum", "fsum"} and len(node.args) >= 1:
        return node.args[0]
    if isinstance(fn, ast.Attribute) and fn.attr in {"sum", "reduce_sum", "fsum"}:
        if len(node.args) >= 1 and isinstance(fn.value, ast.Name) and fn.value.id in _SUM_MODULES:
            return node.args[0]
        if (
            len(node.args) >= 1
            and isinstance(fn.value, ast.Attribute)
            and fn.value.attr in {"math", "linalg", "nn", "numpy", "ops"}
        ):
            return node.args[0]
        if not (isinstance(fn.value, ast.Name) and fn.value.id in _SUM_MODULES):
            return fn.value
    return None


def _is_nonneg_expr(node: ast.AST, nonneg_vars: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in nonneg_vars
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return math.isfinite(float(node.value)) and node.value >= 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = node.operand
        if isinstance(inner, ast.Call):
            fn = inner.func
            fname = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if fname in _LOG_CALLS:
                return True
        return False
    if isinstance(node, ast.Call):
        fn = node.func
        fname = (
            fn.id
            if isinstance(fn, ast.Name)
            else (fn.attr if isinstance(fn, ast.Attribute) else "")
        )
        if fname in _NONNEG_CALLS:
            if fname in {"clip", "clamp", "clamp_min", "maximum"}:
                for kw in node.keywords:
                    if kw.arg in {"min", "a_min"}:
                        v = _const_num(kw.value)
                        if v is not None and v >= 0:
                            return True
                for a in node.args[:2]:
                    v = _const_num(a)
                    if v is not None and v >= 0:
                        return True
                return False
            return True
        if isinstance(fn, ast.Attribute) and fname in _NONNEG_PASSTHROUGH_METHODS:
            return _is_nonneg_expr(fn.value, nonneg_vars)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            exp_v = _const_num(node.right)
            if exp_v is not None and _is_even_nonzero_int(exp_v):
                return True
        if isinstance(node.op, ast.Mult):
            if _strip_ctx(node.left) == _strip_ctx(node.right):
                return True
            if _is_nonneg_expr(node.left, nonneg_vars) and _is_nonneg_expr(node.right, nonneg_vars):
                return True
        if isinstance(node.op, (ast.Add, ast.Div)):
            if _is_nonneg_expr(node.left, nonneg_vars) and _is_nonneg_expr(node.right, nonneg_vars):
                return True
    if isinstance(node, ast.Subscript):
        return _is_nonneg_expr(node.value, nonneg_vars)
    return False


def _extract_reciprocal_p(exp_node: ast.AST, env: dict[str, ast.AST]) -> ast.AST | None:
    if isinstance(exp_node, ast.BinOp) and isinstance(exp_node.op, ast.Div):
        num = _const_num(exp_node.left)
        if num is not None and abs(num - 1.0) < 1e-12:
            return exp_node.right
        if (
            isinstance(exp_node.left, ast.Call)
            and isinstance(exp_node.left.func, ast.Name)
            and exp_node.left.func.id == "float"
            and len(exp_node.left.args) == 1
        ):
            num = _const_num(exp_node.left.args[0])
            if num is not None and abs(num - 1.0) < 1e-12:
                return exp_node.right
    if isinstance(exp_node, ast.BinOp) and isinstance(exp_node.op, ast.Pow):
        v = _const_num(exp_node.right)
        if v is not None and abs(v + 1.0) < 1e-12:
            return exp_node.left
    if isinstance(exp_node, ast.Name) and exp_node.id in env:
        return _extract_reciprocal_p(env[exp_node.id], {})
    return None


def _is_even_guard_for(test: ast.AST, p_key: str) -> bool:
    for node in ast.walk(test):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
            left, right = node.left, node.comparators[0]
            for side_a, side_b in ((left, right), (right, left)):
                if isinstance(side_a, ast.BinOp) and isinstance(side_a.op, ast.Mod):
                    if (
                        _strip_ctx(side_a.left) == p_key
                        and _const_num(side_a.right) == 2
                        and _const_num(side_b) == 0
                    ):
                        return True
                if _strip_ctx(side_a) == p_key:
                    v = _const_num(side_b)
                    if v is not None and _is_even_nonzero_int(v):
                        return True
    return False


def _filter_guarantees_nonneg(if_expr: ast.AST, var_name: str) -> bool:
    for cmp_n in ast.walk(if_expr):
        if isinstance(cmp_n, ast.Compare) and len(cmp_n.ops) == 1 and len(cmp_n.comparators) == 1:
            op, left, right = cmp_n.ops[0], cmp_n.left, cmp_n.comparators[0]
            if (
                isinstance(op, (ast.GtE, ast.Gt))
                and isinstance(left, ast.Name)
                and left.id == var_name
            ):
                v = _const_num(right)
                if v is not None and v >= 0:
                    return True
            if (
                isinstance(op, (ast.LtE, ast.Lt))
                and isinstance(right, ast.Name)
                and right.id == var_name
            ):
                v = _const_num(left)
                if v is not None and v >= 0:
                    return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        env: dict[str, ast.AST] = {}
        nonneg_vars: set[str] = set()
        even_const_vars: set[str] = set()
        param_names = {a.arg for a in fn.args.args + fn.args.posonlyargs + fn.args.kwonlyargs}

        def record_binding(tname: str, val: ast.AST) -> None:
            env[tname] = val
            if _is_nonneg_expr(val, nonneg_vars):
                nonneg_vars.add(tname)
            else:
                nonneg_vars.discard(tname)
            v = _const_num(val)
            if v is not None and _is_even_nonzero_int(v) and tname not in param_names:
                even_const_vars.add(tname)
            else:
                even_const_vars.discard(tname)

        def walk_block(stmts: list[ast.stmt], guarded_even_keys: set[str]) -> None:
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                ):
                    record_binding(stmt.targets[0].id, stmt.value)
                elif (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.value is not None
                ):
                    record_binding(stmt.target.id, stmt.value)
                if isinstance(stmt, ast.Assert):
                    for cmp_n in ast.walk(stmt.test):
                        if (
                            isinstance(cmp_n, ast.Compare)
                            and len(cmp_n.ops) == 1
                            and len(cmp_n.comparators) == 1
                        ):
                            op, left, right = cmp_n.ops[0], cmp_n.left, cmp_n.comparators[0]
                            if isinstance(op, (ast.GtE, ast.Gt)) and isinstance(left, ast.Name):
                                v = _const_num(right)
                                if v is not None and v >= 0:
                                    nonneg_vars.add(left.id)
                            elif isinstance(op, (ast.LtE, ast.Lt)) and isinstance(right, ast.Name):
                                v = _const_num(left)
                                if v is not None and v >= 0:
                                    nonneg_vars.add(right.id)

                expr_roots: list[ast.AST] = []
                if isinstance(stmt, ast.If):
                    expr_roots.append(stmt.test)
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    expr_roots.append(stmt.iter)
                elif isinstance(stmt, ast.While):
                    expr_roots.append(stmt.test)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    expr_roots.extend(item.context_expr for item in stmt.items)
                elif isinstance(stmt, _TRY_TYPES):
                    pass
                elif _MATCH_TYPE is not None and isinstance(stmt, _MATCH_TYPE):
                    expr_roots.append(stmt.subject)
                else:
                    expr_roots.append(stmt)

                for root in expr_roots:
                    for node in ast.walk(root):
                        outer = _extract_pow(node)
                        if not outer:
                            continue
                        sum_candidate, outer_exp = outer
                        sum_arg = _extract_sum_arg(sum_candidate)
                        if sum_arg is None:
                            continue
                        gen_nonneg = set(nonneg_vars)
                        inner_target = sum_arg
                        if isinstance(sum_arg, ast.GeneratorExp):
                            inner_target = sum_arg.elt
                            for gen in sum_arg.generators:
                                if isinstance(gen.target, ast.Name):
                                    if _is_nonneg_expr(gen.iter, nonneg_vars) or any(
                                        _filter_guarantees_nonneg(if_e, gen.target.id)
                                        for if_e in gen.ifs
                                    ):
                                        gen_nonneg.add(gen.target.id)
                        elif isinstance(sum_arg, ast.Name) and sum_arg.id in env:
                            inner_target = env[sum_arg.id]
                        inner = _extract_pow(inner_target)
                        if not inner:
                            continue
                        base_expr, inner_exp = inner
                        p_key = _strip_ctx(inner_exp)
                        p_from_outer = _extract_reciprocal_p(outer_exp, env)
                        matched = False
                        p_is_safe_even = p_key in guarded_even_keys
                        if p_from_outer is not None and _strip_ctx(p_from_outer) == p_key:
                            matched = True
                            p_num = _const_num(inner_exp)
                            if p_num is not None and _is_even_nonzero_int(p_num):
                                p_is_safe_even = True
                            if isinstance(inner_exp, ast.Name) and inner_exp.id in even_const_vars:
                                p_is_safe_even = True
                        else:
                            v_in = _const_num(inner_exp)
                            v_out = _const_num(outer_exp)
                            if (
                                v_in is not None
                                and v_out is not None
                                and v_in > 0
                                and abs(v_in * v_out - 1.0) < 1e-6
                            ):
                                matched = True
                                if _is_even_nonzero_int(v_in):
                                    p_is_safe_even = True
                        if not matched or p_is_safe_even:
                            continue
                        if _is_nonneg_expr(base_expr, gen_nonneg):
                            continue
                        findings.append(
                            {
                                "line": int(getattr(node, "lineno", 0)),
                                "col": int(getattr(node, "col_offset", 0)),
                                "symbol": fn.name,
                                "confidence": "high",
                                "message": (
                                    f"L_p norm pattern sum(base ** p) ** (1 / p) omits abs(base) for "
                                    f"potentially non-even exponent '{ast.unparse(inner_exp)}': "
                                    f"negative components cancel (odd p) or produce NaN/complex values."
                                ),
                            }
                        )

                if isinstance(stmt, ast.If):
                    extra_even = set(guarded_even_keys)
                    for n in ast.walk(stmt.test):
                        if isinstance(n, ast.Name) and _is_even_guard_for(stmt.test, _strip_ctx(n)):
                            extra_even.add(_strip_ctx(n))
                    walk_block(stmt.body, extra_even)
                    walk_block(stmt.orelse, guarded_even_keys)
                elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                    walk_block(stmt.body, guarded_even_keys)
                    walk_block(stmt.orelse, guarded_even_keys)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    walk_block(stmt.body, guarded_even_keys)
                elif isinstance(stmt, _TRY_TYPES):
                    walk_block(getattr(stmt, "body", []), guarded_even_keys)
                    for h in getattr(stmt, "handlers", []):
                        walk_block(h.body, guarded_even_keys)
                    walk_block(getattr(stmt, "orelse", []), guarded_even_keys)
                    walk_block(getattr(stmt, "finalbody", []), guarded_even_keys)
                elif _MATCH_TYPE is not None and isinstance(stmt, _MATCH_TYPE):
                    for case in stmt.cases:
                        walk_block(case.body, guarded_even_keys)

        walk_block(fn.body, set())

    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
import numpy as np

def lp_norm(x, p):
    return (x ** p).sum(axis=1) ** (1 / p)
""",
    """
def minkowski_norm(vec, order=2):
    return sum(v ** order for v in vec) ** (1.0 / order)
""",
    """
import numpy as np

def l3_distance(a, b):
    diff = a - b
    return np.sum(np.power(diff, 3), axis=-1) ** (1 / 3)
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
import numpy as np

def lp_norm_fixed(x, p):
    return (np.abs(x) ** p).sum(axis=1) ** (1 / p)
""",
    """
import numpy as np

def euclidean_norm(x):
    return (x ** 2).sum(axis=1) ** (1 / 2)
""",
    """
import numpy as np

def pre_abs_norm(x, y, p):
    diff: np.ndarray = np.abs(x - y)
    return (diff ** p).sum(axis=-1) ** (1.0 / p)
""",
    """
import numpy as np

def gumbel_copula_score(u, theta):
    z = -np.log(u)
    return np.power(np.power(z, theta).sum(axis=1), 1 / theta)
""",
    """
def guarded_even_norm(x, p):
    if p % 2 == 0:
        return (x ** p).sum(axis=1) ** (1 / p)
    return (abs(x) ** p).sum(axis=1) ** (1 / p)
""",
    """
def filtered_positive_power_sum(vec, p):
    huge = 1e400
    return sum(v ** p for v in vec if v >= 0) ** (1.0 / p)
""",
]
