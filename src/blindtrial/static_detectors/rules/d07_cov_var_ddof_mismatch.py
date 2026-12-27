"""Static detector for ddof mismatch between covariance and variance/std in ratios."""

import ast
from typing import Any

DETECTOR_ID: str = "d07_cov_var_ddof_mismatch"
TITLE: str = "Degrees-of-Freedom (ddof) Mismatch Between Covariance and Variance/Std in Ratio"
FAILURE_CLASS: str = "formula_or_lag"

_NUMPY_SEMANTICS_MODULES: set[str] = {"numpy", "jax.numpy", "cupy"}
_STAT_FUNCS: set[str] = {"cov", "var", "std"}


def _int_literal(node: ast.expr) -> int | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return node.value
    return None


def _bool_literal(node: ast.expr) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int)):
        return bool(node.value)
    return None


def _callee_leaf(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _expr_path(node: ast.expr) -> str:
    parts: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    else:
        return ""
    parts.reverse()
    return ".".join(parts)


def _collect_imports(tree: ast.AST) -> tuple[set[str], dict[str, str]]:
    np_aliases: set[str] = set()
    direct_funcs: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _NUMPY_SEMANTICS_MODULES:
                    np_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in _NUMPY_SEMANTICS_MODULES:
                for alias in node.names:
                    if alias.name in _STAT_FUNCS:
                        direct_funcs[alias.asname or alias.name] = alias.name
            elif mod == "jax":
                for alias in node.names:
                    if alias.name == "numpy":
                        np_aliases.add(alias.asname or "numpy")
    return np_aliases, direct_funcs


def _classify_stat_call(
    call: ast.Call,
    np_aliases: set[str],
    direct_funcs: dict[str, str],
) -> tuple[str, int] | None:
    fn = call.func
    kind: str | None = None
    is_np_semantics = False

    if isinstance(fn, ast.Attribute) and _expr_path(fn.value) in np_aliases:
        if fn.attr in _STAT_FUNCS:
            kind = fn.attr
            is_np_semantics = True
    elif isinstance(fn, ast.Name) and fn.id in direct_funcs:
        kind = direct_funcs[fn.id]
        is_np_semantics = True
    elif isinstance(fn, ast.Attribute) and fn.attr in _STAT_FUNCS:
        kws = {kw.arg: kw.value for kw in call.keywords}
        if None in kws:
            return None
        for kname in ("ddof", "correction"):
            if kname in kws:
                val = _int_literal(kws[kname])
                if val is not None:
                    return (fn.attr, val)
                return None
        if "unbiased" in kws:
            bval = _bool_literal(kws["unbiased"])
            if bval is not None:
                return (fn.attr, 1 if bval else 0)
        return None

    if not is_np_semantics or kind is None:
        return None

    kws = {kw.arg: kw.value for kw in call.keywords}
    if None in kws:
        return None

    if kind == "cov":
        if "fweights" in kws or "aweights" in kws:
            return None
        if "ddof" in kws:
            v = kws["ddof"]
            if isinstance(v, ast.Constant) and v.value is None:
                pass
            else:
                ival = _int_literal(v)
                return ("cov", ival) if ival is not None else None
        if "bias" in kws:
            bval = _bool_literal(kws["bias"])
            return ("cov", 0 if bval else 1) if bval is not None else None
        if len(call.args) >= 4:
            return None
        return ("cov", 1)

    if "ddof" in kws:
        ival = _int_literal(kws["ddof"])
        return (kind, ival) if ival is not None else None
    if len(call.args) >= 5:
        return None
    return (kind, 0)


def _extract_stat(
    expr: ast.expr,
    local_map: dict[str, tuple[str, int]],
    np_aliases: set[str],
    direct_funcs: dict[str, str],
) -> tuple[str, int] | None:
    if isinstance(expr, ast.Name):
        return local_map.get(expr.id)
    if isinstance(expr, ast.Subscript):
        return _extract_stat(expr.value, local_map, np_aliases, direct_funcs)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        return _extract_stat(expr.operand, local_map, np_aliases, direct_funcs)
    if isinstance(expr, ast.Call):
        info = _classify_stat_call(expr, np_aliases, direct_funcs)
        if info is not None:
            return info
        leaf = _callee_leaf(expr.func)
        if leaf in ("abs", "fabs", "float") and len(expr.args) == 1:
            return _extract_stat(expr.args[0], local_map, np_aliases, direct_funcs)
    return None


def _extract_denominator_var(
    expr: ast.expr,
    local_map: dict[str, tuple[str, int]],
    np_aliases: set[str],
    direct_funcs: dict[str, str],
) -> tuple[str, int] | None:
    info = _extract_stat(expr, local_map, np_aliases, direct_funcs)
    if info is not None and info[0] == "var":
        return info
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        left = _extract_stat(expr.left, local_map, np_aliases, direct_funcs)
        right = _extract_stat(expr.right, local_map, np_aliases, direct_funcs)
        if left and right and left[0] == "std" and right[0] == "std" and left[1] == right[1]:
            return ("std*std", left[1])
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Pow):
        if (
            isinstance(expr.right, ast.Constant)
            and not isinstance(expr.right.value, bool)
            and expr.right.value == 2
        ):
            base = _extract_stat(expr.left, local_map, np_aliases, direct_funcs)
            if base and base[0] == "std":
                return ("std**2", base[1])
    if isinstance(expr, ast.Call):
        leaf = _callee_leaf(expr.func)
        if leaf == "sqrt" and len(expr.args) == 1:
            arg = expr.args[0]
            if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Mult):
                left = _extract_stat(arg.left, local_map, np_aliases, direct_funcs)
                right = _extract_stat(arg.right, local_map, np_aliases, direct_funcs)
                if (
                    left
                    and right
                    and left[0] == "var"
                    and right[0] == "var"
                    and left[1] == right[1]
                ):
                    return ("sqrt(var*var)", left[1])
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        if isinstance(expr.right, ast.Constant):
            return _extract_denominator_var(expr.left, local_map, np_aliases, direct_funcs)
        if isinstance(expr.left, ast.Constant):
            return _extract_denominator_var(expr.right, local_map, np_aliases, direct_funcs)
    return None


def _iter_scope_nodes(root: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(reversed(list(ast.iter_child_nodes(root))))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(node)
        stack.extend(reversed(list(ast.iter_child_nodes(node))))
    return out


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect cov/var and cov/(std*std) ratios with mismatched ddof divisors."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return []

    np_aliases, direct_funcs = _collect_imports(tree)
    findings: list[dict[str, Any]] = []
    seen_lines: set[tuple[int, int]] = set()

    scopes: list[tuple[ast.AST, str]] = [(tree, "<module>")]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lname = node.name.lower()
            if lname.startswith("test_") and any(tok in lname for tok in ("ddof", "bias")):
                continue
            scopes.append((node, node.name))

    for scope_node, scope_name in scopes:
        nodes = _iter_scope_nodes(scope_node)
        assign_counts: dict[str, int] = {}
        local_map: dict[str, tuple[str, int]] = {}
        for n in nodes:
            if isinstance(n, ast.Assign):
                if len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                    vname = n.targets[0].id
                    assign_counts[vname] = assign_counts.get(vname, 0) + 1
                    info = _extract_stat(n.value, local_map, np_aliases, direct_funcs)
                    if info is not None and assign_counts[vname] == 1:
                        local_map[vname] = info
                    else:
                        local_map.pop(vname, None)
                else:
                    for tgt in n.targets:
                        for sub in ast.walk(tgt):
                            if isinstance(sub, ast.Name):
                                assign_counts[sub.id] = assign_counts.get(sub.id, 0) + 1
                                local_map.pop(sub.id, None)
            elif (
                isinstance(n, ast.AnnAssign)
                and isinstance(n.target, ast.Name)
                and n.value is not None
            ):
                vname = n.target.id
                assign_counts[vname] = assign_counts.get(vname, 0) + 1
                info = _extract_stat(n.value, local_map, np_aliases, direct_funcs)
                if info is not None and assign_counts[vname] == 1:
                    local_map[vname] = info
                else:
                    local_map.pop(vname, None)
            elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                vname = n.target.id
                assign_counts[vname] = assign_counts.get(vname, 0) + 1
                local_map.pop(vname, None)

        for n in nodes:
            num_expr: ast.expr | None = None
            den_expr: ast.expr | None = None
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
                num_expr, den_expr = n.left, n.right
            elif (
                isinstance(n, ast.Call)
                and _callee_leaf(n.func) in ("divide", "true_divide")
                and len(n.args) >= 2
            ):
                num_expr, den_expr = n.args[0], n.args[1]

            if num_expr is None or den_expr is None:
                continue

            num_info = _extract_stat(num_expr, local_map, np_aliases, direct_funcs)
            den_info = _extract_denominator_var(den_expr, local_map, np_aliases, direct_funcs)
            if num_info and num_info[0] == "cov" and den_info and num_info[1] != den_info[1]:
                key = (int(getattr(n, "lineno", 0)), int(getattr(n, "col_offset", 0)))
                if key in seen_lines:
                    continue
                seen_lines.add(key)
                findings.append(
                    {
                        "line": int(getattr(n, "lineno", 0)),
                        "col": int(getattr(n, "col_offset", 0)),
                        "symbol": scope_name,
                        "confidence": "high",
                        "message": (
                            f"ddof mismatch in statistical ratio: cov(..., ddof={num_info[1]}) divided by "
                            f"{den_info[0]}(..., ddof={den_info[1]}). In NumPy/JAX/CuPy, cov defaults to "
                            f"ddof=1 while var/std default to ddof=0, introducing an N/(N-1) finite-sample bias."
                        ),
                    }
                )
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """import numpy as np
def ols_slope(x, y):
    return np.cov(x, y)[0, 1] / np.var(x)
""",
    """import jax.numpy as jnp
def pearson_r(x, y):
    c = jnp.cov(x, y)[0, 1]
    sx = jnp.std(x)
    sy = jnp.std(y)
    return c / (sx * sy)
""",
    """from numpy import cov, var
def beta_coeff(a, b):
    return cov(a, b)[1, 0] / (var(a) + 1e-12)
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """import numpy as np
def ols_slope_fixed_ddof0(x, y):
    return np.cov(x, y, ddof=0)[0, 1] / np.var(x, ddof=0)
""",
    """import numpy as np
def ols_slope_fixed_bias(x, y):
    return np.cov(x, y, bias=True)[0, 1] / np.var(x)
""",
    """import numpy as np
def ols_slope_fixed_ddof1(x, y):
    return np.cov(x, y)[0, 1] / np.var(x, ddof=1)
""",
    """import torch
def torch_slope(x, y):
    xy = torch.stack([x, y])
    return torch.cov(xy)[0, 1] / torch.var(x)
""",
    """import numpy as np
def weighted_cov_ratio(x, y, w):
    return np.cov(x, y, aweights=w)[0, 1] / np.var(x)
""",
]
