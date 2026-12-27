import ast
from typing import Any

DETECTOR_ID = "d02_lag_corr_slice_mismatch"
TITLE = "Lagged Correlation Denominator Slice Offset Mismatch (Cauchy-Schwarz Violation)"
FAILURE_CLASS = "formula_or_lag"

_DOT_FUNCS = {"dot", "inner", "vdot", "matmul"}
_SUM_FUNCS = {"sum", "nansum"}
_SQRT_FUNCS = {"sqrt"}
_NORM_FUNCS = {"norm"}
_TRY_TYPES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def _callee_tail(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _parse_affine(node: ast.AST, len_vars: set[str]) -> tuple[int, dict[str, int], int] | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return (0, {}, int(node.value))
    if isinstance(node, ast.Name):
        if node.id in len_vars:
            return (1, {}, 0)
        return (0, {node.id: 1}, 0)
    if isinstance(node, ast.Call):
        if _callee_tail(node.func) == "len" and len(node.args) == 1:
            return (1, {}, 0)
        return None
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            return (1, {}, 0)
        return None
    if isinstance(node, ast.Attribute) and node.attr == "size":
        return (1, {}, 0)
    if isinstance(node, ast.UnaryOp):
        inner = _parse_affine(node.operand, len_vars)
        if inner is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return inner
        if isinstance(node.op, ast.USub):
            nc, vc, c = inner
            return (-nc, {k: -v for k, v in vc.items()}, -c)
        return None
    if isinstance(node, ast.BinOp):
        left = _parse_affine(node.left, len_vars)
        right = _parse_affine(node.right, len_vars)
        if left is None or right is None:
            return None
        ln, lv, lc = left
        rn, rv, rc = right
        if isinstance(node.op, ast.Add):
            merged = dict(lv)
            for k, v in rv.items():
                merged[k] = merged.get(k, 0) + v
            merged = {k: v for k, v in merged.items() if v != 0}
            return (ln + rn, merged, lc + rc)
        if isinstance(node.op, ast.Sub):
            merged = dict(lv)
            for k, v in rv.items():
                merged[k] = merged.get(k, 0) - v
            merged = {k: v for k, v in merged.items() if v != 0}
            return (ln - rn, merged, lc - rc)
        if isinstance(node.op, ast.Mult):
            if ln == 0 and not lv:
                return (rn * lc, {k: v * lc for k, v in rv.items() if v * lc != 0}, rc * lc)
            if rn == 0 and not rv:
                return (ln * rc, {k: v * rc for k, v in lv.items() if v * rc != 0}, lc * rc)
    return None


def _bound_pos(
    bound: ast.AST | None, is_upper: bool, len_vars: set[str]
) -> tuple[int, dict[str, int], int] | None:
    if bound is None:
        return (1, {}, 0) if is_upper else (0, {}, 0)
    aff = _parse_affine(bound, len_vars)
    if aff is None:
        return None
    nc, vc, c = aff
    if nc == 0 and ((vc and all(v < 0 for v in vc.values()) and c <= 0) or (not vc and c < 0)):
        return (1, vc, c)
    return (nc, vc, c)


def _slice_info(
    node: ast.AST, len_vars: set[str]
) -> tuple[tuple[str, int], tuple[int, tuple[tuple[str, int], ...], int]] | None:
    if not isinstance(node, ast.Subscript):
        return None
    sl = node.slice
    target_slice: ast.Slice | None = None
    axis_idx = 0
    if isinstance(sl, ast.Slice):
        target_slice = sl
        axis_idx = 0
    elif isinstance(sl, ast.Tuple):
        non_trivial = [
            (idx, elt)
            for idx, elt in enumerate(sl.elts)
            if isinstance(elt, ast.Slice) and (elt.lower is not None or elt.upper is not None)
        ]
        if len(non_trivial) == 1:
            axis_idx, target_slice = non_trivial[0]
    if target_slice is None:
        return None
    if target_slice.step is not None:
        if not (
            isinstance(target_slice.step, ast.Constant)
            and isinstance(target_slice.step.value, int)
            and not isinstance(target_slice.step.value, bool)
            and target_slice.step.value == 1
        ):
            return None
    lo = _bound_pos(target_slice.lower, False, len_vars)
    hi = _bound_pos(target_slice.upper, True, len_vars)
    if lo is None or hi is None:
        return None
    ln, lv, lc = lo
    hn, hv, hc = hi
    diff_v = dict(hv)
    for k, v in lv.items():
        diff_v[k] = diff_v.get(k, 0) - v
    diff_v = {k: v for k, v in diff_v.items() if v != 0}
    try:
        base = ast.unparse(node.value)
    except Exception:
        return None
    return ((base, axis_idx), (hn - ln, tuple(sorted(diff_v.items())), hc - lc))


def _extract_inner_product(
    node: ast.AST, len_vars: set[str]
) -> tuple[tuple[tuple[str, int], tuple[Any, ...]], tuple[tuple[str, int], tuple[Any, ...]]] | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        sa = _slice_info(node.left, len_vars)
        sb = _slice_info(node.right, len_vars)
        if sa and sb:
            return (sa, sb)
    if isinstance(node, ast.Call):
        tail = _callee_tail(node.func)
        if tail in _DOT_FUNCS and len(node.args) >= 2:
            sa = _slice_info(node.args[0], len_vars)
            sb = _slice_info(node.args[1], len_vars)
            if sa and sb:
                return (sa, sb)
        if tail in _SUM_FUNCS:
            arg = (
                node.args[0]
                if node.args
                else (node.func.value if isinstance(node.func, ast.Attribute) else None)
            )
            if isinstance(arg, ast.BinOp):
                if isinstance(arg.op, ast.Mult):
                    sa = _slice_info(arg.left, len_vars)
                    sb = _slice_info(arg.right, len_vars)
                    if sa and sb:
                        return (sa, sb)
                if (
                    isinstance(arg.op, ast.Pow)
                    and isinstance(arg.right, ast.Constant)
                    and isinstance(arg.right.value, (int, float))
                    and not isinstance(arg.right.value, bool)
                    and float(arg.right.value) == 2.0
                ):
                    sa = _slice_info(arg.left, len_vars)
                    if sa:
                        return (sa, sa)
    return None


def _extract_norm_slice(node: ast.AST, len_vars: set[str]) -> tuple[tuple[str, int], tuple[Any, ...]] | None:
    if isinstance(node, ast.Call) and _callee_tail(node.func) in _NORM_FUNCS and node.args:
        return _slice_info(node.args[0], len_vars)
    return None


def _unwrap_abs(node: ast.AST) -> ast.AST:
    if isinstance(node, ast.Call) and _callee_tail(node.func) in {"abs", "fabs"} and node.args:
        return node.args[0]
    return node


def _extract_sqrt_operand(node: ast.AST) -> ast.AST | None:
    if isinstance(node, ast.Call) and _callee_tail(node.func) in _SQRT_FUNCS and node.args:
        return node.args[0]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        if (
            isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, (int, float))
            and not isinstance(node.right.value, bool)
            and abs(float(node.right.value) - 0.5) < 1e-12
        ):
            return node.left
        if (
            isinstance(node.right, ast.BinOp)
            and isinstance(node.right.op, ast.Div)
            and isinstance(node.right.left, ast.Constant)
            and isinstance(node.right.right, ast.Constant)
            and isinstance(node.right.left.value, (int, float))
            and isinstance(node.right.right.value, (int, float))
            and not isinstance(node.right.left.value, bool)
            and not isinstance(node.right.right.value, bool)
            and node.right.right.value != 0
            and abs(float(node.right.left.value) / float(node.right.right.value) - 0.5) < 1e-12
        ):
            return node.left
    return None


def _target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            out.extend(_target_names(elt))
        return out
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return []


def _iter_scope_nodes(stmts: list[ast.stmt]) -> Any:
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield cur
        for child in ast.iter_child_nodes(cur):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stack.append(child)


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    for scope in ast.walk(tree):
        if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        len_vars: set[str] = set()
        for sub in _iter_scope_nodes(scope.body):
            if (
                isinstance(sub, ast.Assign)
                and len(sub.targets) == 1
                and isinstance(sub.targets[0], ast.Name)
            ):
                val = sub.value
                if (
                    (isinstance(val, ast.Call) and _callee_tail(val.func) == "len")
                    or (
                        isinstance(val, ast.Subscript)
                        and isinstance(val.value, ast.Attribute)
                        and val.value.attr == "shape"
                    )
                    or (isinstance(val, ast.Attribute) and val.attr == "size")
                ):
                    len_vars.add(sub.targets[0].id)

        def _resolve_ip(expr: ast.AST, ip_vars: dict[str, Any]) -> Any:
            expr = _unwrap_abs(expr)
            if isinstance(expr, ast.Name) and expr.id in ip_vars:
                return ip_vars[expr.id]
            return _extract_inner_product(expr, len_vars)

        def _resolve_self_slice(expr: ast.AST, ip_vars: dict[str, Any], norm_vars: dict[str, Any]) -> Any:
            if isinstance(expr, ast.Name):
                if expr.id in norm_vars:
                    return (norm_vars[expr.id], True)
                if expr.id in ip_vars:
                    sa, sb = ip_vars[expr.id]
                    if sa == sb:
                        return (sa, False)
            ns = _extract_norm_slice(expr, len_vars)
            if ns:
                return (ns, True)
            ip = _extract_inner_product(expr, len_vars)
            if ip and ip[0] == ip[1]:
                return (ip[0], False)
            return None

        def _extract_denom_pair(
            denom: ast.AST, ip_vars: dict[str, Any], norm_vars: dict[str, Any], denom_pair_vars: dict[str, Any]
        ) -> Any:
            if isinstance(denom, ast.Name) and denom.id in denom_pair_vars:
                return denom_pair_vars[denom.id]
            sq = _extract_sqrt_operand(denom)
            if sq is not None:
                if isinstance(sq, ast.Name) and sq.id in denom_pair_vars:
                    s1, s2, needs_sqrt = denom_pair_vars[sq.id]
                    if needs_sqrt:
                        return (s1, s2, False)
                if isinstance(sq, ast.BinOp) and isinstance(sq.op, ast.Mult):
                    r1 = _resolve_self_slice(sq.left, ip_vars, norm_vars)
                    r2 = _resolve_self_slice(sq.right, ip_vars, norm_vars)
                    if r1 and r2:
                        return (r1[0], r2[0], False)
            if isinstance(denom, ast.BinOp) and isinstance(denom.op, ast.Mult):
                l_sq = _extract_sqrt_operand(denom.left)
                r_sq = _extract_sqrt_operand(denom.right)
                r1 = _resolve_self_slice(
                    l_sq if l_sq is not None else denom.left, ip_vars, norm_vars
                )
                r2 = _resolve_self_slice(
                    r_sq if r_sq is not None else denom.right, ip_vars, norm_vars
                )
                if r1 and r2:
                    l_has_sqrt = (l_sq is not None) or r1[1]
                    r_has_sqrt = (r_sq is not None) or r2[1]
                    if l_has_sqrt and r_has_sqrt:
                        return (r1[0], r2[0], False)
                    if not l_has_sqrt and not r_has_sqrt:
                        return (r1[0], r2[0], True)
            return None

        def _check_expr(
            expr: ast.AST, ip_vars: dict[str, Any], norm_vars: dict[str, Any], denom_pair_vars: dict[str, Any]
        ) -> None:
            for sub in ast.walk(expr):
                if not (isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div)):
                    continue
                num_ip = _resolve_ip(sub.left, ip_vars)
                if num_ip is None:
                    continue
                den_info = _extract_denom_pair(sub.right, ip_vars, norm_vars, denom_pair_vars)
                if den_info is None:
                    continue
                s_d1, s_d2, needs_sqrt = den_info
                if needs_sqrt:
                    continue
                (nb1, (nn1, nv1, nc1)), (nb2, (nn2, nv2, nc2)) = num_ip
                (db1, (dn1, dv1, dc1)), (db2, (dn2, dv2, dc2)) = s_d1, s_d2
                if not nv1 or not dv1:
                    continue
                if {db1, db2} != {nb1, nb2}:
                    continue
                num_sigs = sorted([(nn1, nv1, nc1), (nn2, nv2, nc2)])
                den_sigs = sorted([(dn1, dv1, dc1), (dn2, dv2, dc2)])
                if num_sigs != den_sigs:
                    num_vars = sorted([(nn1, nv1), (nn2, nv2)])
                    den_vars = sorted([(dn1, dv1), (dn2, dv2)])
                    if num_vars == den_vars:
                        key = (sub.lineno, sub.col_offset)
                        if key not in seen:
                            seen.add(key)
                            findings.append(
                                {
                                    "line": sub.lineno,
                                    "col": sub.col_offset,
                                    "symbol": scope.name,
                                    "confidence": "high",
                                    "message": (
                                        f"Normalized inner product / lagged correlation divides cross-product over "
                                        f"slice offsets ({nc1:+d}, {nc2:+d}) by self-energy denominator over "
                                        f"mismatched slice offsets ({dc1:+d}, {dc2:+d}), violating Cauchy-Schwarz."
                                    ),
                                }
                            )

        def _invalidate(
            names: list[str], ip_vars: dict[str, Any], norm_vars: dict[str, Any], denom_pair_vars: dict[str, Any]
        ) -> None:
            for n in names:
                ip_vars.pop(n, None)
                norm_vars.pop(n, None)
                denom_pair_vars.pop(n, None)

        def _walk_stmts(
            stmts: list[ast.stmt], ip_vars: dict[str, Any], norm_vars: dict[str, Any], denom_pair_vars: dict[str, Any]
        ) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                ):
                    _check_expr(st.value, ip_vars, norm_vars, denom_pair_vars)
                    tname = st.targets[0].id
                    ip = _extract_inner_product(st.value, len_vars)
                    ns = _extract_norm_slice(st.value, len_vars)
                    dp = _extract_denom_pair(st.value, ip_vars, norm_vars, denom_pair_vars)
                    _invalidate([tname], ip_vars, norm_vars, denom_pair_vars)
                    if ip is not None:
                        ip_vars[tname] = ip
                    elif ns is not None:
                        norm_vars[tname] = ns
                    elif dp is not None:
                        denom_pair_vars[tname] = dp
                elif (
                    isinstance(st, ast.AnnAssign)
                    and isinstance(st.target, ast.Name)
                    and st.value is not None
                ):
                    _check_expr(st.value, ip_vars, norm_vars, denom_pair_vars)
                    tname = st.target.id
                    ip = _extract_inner_product(st.value, len_vars)
                    ns = _extract_norm_slice(st.value, len_vars)
                    dp = _extract_denom_pair(st.value, ip_vars, norm_vars, denom_pair_vars)
                    _invalidate([tname], ip_vars, norm_vars, denom_pair_vars)
                    if ip is not None:
                        ip_vars[tname] = ip
                    elif ns is not None:
                        norm_vars[tname] = ns
                    elif dp is not None:
                        denom_pair_vars[tname] = dp
                else:
                    for field in ("value", "test", "iter"):
                        child = getattr(st, field, None)
                        if isinstance(child, ast.AST):
                            _check_expr(child, ip_vars, norm_vars, denom_pair_vars)
                    if isinstance(st, ast.Assign):
                        for tgt in st.targets:
                            _invalidate(_target_names(tgt), ip_vars, norm_vars, denom_pair_vars)
                    elif isinstance(st, ast.AugAssign):
                        _invalidate(_target_names(st.target), ip_vars, norm_vars, denom_pair_vars)
                    elif isinstance(st, ast.If):
                        b_ip, b_n, b_d = dict(ip_vars), dict(norm_vars), dict(denom_pair_vars)
                        e_ip, e_n, e_d = dict(ip_vars), dict(norm_vars), dict(denom_pair_vars)
                        _walk_stmts(st.body, b_ip, b_n, b_d)
                        _walk_stmts(st.orelse, e_ip, e_n, e_d)
                        for k in set(b_ip) | set(e_ip):
                            if b_ip.get(k) != e_ip.get(k):
                                ip_vars.pop(k, None)
                        for k in set(b_n) | set(e_n):
                            if b_n.get(k) != e_n.get(k):
                                norm_vars.pop(k, None)
                        for k in set(b_d) | set(e_d):
                            if b_d.get(k) != e_d.get(k):
                                denom_pair_vars.pop(k, None)
                    elif isinstance(st, _TRY_TYPES):
                        _walk_stmts(st.body, dict(ip_vars), dict(norm_vars), dict(denom_pair_vars))
                        for h in st.handlers:
                            _walk_stmts(
                                h.body, dict(ip_vars), dict(norm_vars), dict(denom_pair_vars)
                            )
                        _walk_stmts(
                            st.orelse, dict(ip_vars), dict(norm_vars), dict(denom_pair_vars)
                        )
                        _walk_stmts(
                            st.finalbody, dict(ip_vars), dict(norm_vars), dict(denom_pair_vars)
                        )
                    elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                        for case in st.cases:
                            _walk_stmts(
                                case.body, dict(ip_vars), dict(norm_vars), dict(denom_pair_vars)
                            )
                    else:
                        for body_field in ("body", "orelse", "finalbody"):
                            child_list = getattr(st, body_field, None)
                            if isinstance(child_list, list):
                                _walk_stmts(child_list, ip_vars, norm_vars, denom_pair_vars)

        _walk_stmts(scope.body, {}, {}, {})

    return findings


SELF_TEST_POSITIVES = [
    """import numpy as np

def lagged_autocorr(eps, m_max):
    nobs = eps.shape[0]
    out = np.zeros(m_max + 1)
    for i in range(m_max + 1):
        v1 = eps[i + 1 :] @ eps[i + 1 :]
        v2 = eps[: -(i + 1)] @ eps[: -(i + 1)]
        cross_prod = eps[i:] @ eps[: nobs - i]
        out[i] = np.abs(cross_prod) / np.sqrt(v1 * v2)
    return out
""",
    """import numpy as np

def lagged_xcorr(x, y, max_lag):
    n = len(x)
    rho = np.zeros(max_lag)
    for k in range(1, max_lag):
        num = np.dot(x[k:], y[: n - k])
        den = np.linalg.norm(x[k + 1 :]) * np.linalg.norm(y[: n - k - 1])
        rho[k] = num / den
    return rho
""",
]

SELF_TEST_NEGATIVES = [
    """import numpy as np

def lagged_autocorr_fixed(eps, m_max):
    nobs = eps.shape[0]
    out = np.zeros(m_max + 1)
    for i in range(m_max + 1):
        v1 = eps[i:] @ eps[i:]
        v2 = eps[: nobs - i] @ eps[: nobs - i]
        cross_prod = eps[i:] @ eps[: nobs - i]
        out[i] = np.abs(cross_prod) / np.sqrt(v1 * v2)
    return out
""",
    """import numpy as np

def stationary_acf(eps, m_max):
    nobs = eps.shape[0]
    denom = eps @ eps
    out = np.zeros(m_max + 1)
    for i in range(m_max + 1):
        cross_prod = eps[i:] @ eps[: nobs - i]
        out[i] = cross_prod / denom
    return out
""",
    """import numpy as np

def lagged_xcorr_fixed(x, y, max_lag):
    n = len(x)
    rho = np.zeros(max_lag)
    for k in range(1, max_lag):
        num = np.dot(x[k:], y[:-k])
        den = np.linalg.norm(x[k:]) * np.linalg.norm(y[: n - k])
        rho[k] = num / den
    return rho
""",
    """import numpy as np

def branched_lag_corr(eps, i, shift_one):
    nobs = eps.shape[0]
    if shift_one:
        v1 = eps[i + 1 :] @ eps[i + 1 :]
        v2 = eps[: -(i + 1)] @ eps[: -(i + 1)]
    else:
        v1 = eps[i:] @ eps[i:]
        v2 = eps[: nobs - i] @ eps[: nobs - i]
    if shift_one:
        num = eps[i + 1 :] @ eps[: -(i + 1)]
    else:
        num = eps[i:] @ eps[: nobs - i]
    return num / np.sqrt(v1 * v2)
""",
]
