"""Detect algebraic component mismatches in complex bilinear / mixed-complex expressions."""

import ast
from typing import Any

DETECTOR_ID = "d00_complex_bilinear_component_mismatch"
TITLE = "Complex Bilinear or Mixed-Component Real/Imaginary Mismatch"
FAILURE_CLASS = "formula_or_lag"

_BILINEAR_NAMES = {
    "einsum",
    "matmul",
    "dot",
    "vdot",
    "tensordot",
    "kron",
    "outer",
    "bmm",
    "mm",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv",
    "correlate",
    "convolve",
}

_NON_CONSTRUCTOR_CALLS = {
    "allclose",
    "isclose",
    "equal",
    "not_equal",
    "array_equal",
    "assert_allclose",
    "assert_almost_equal",
    "assert_array_almost_equal",
    "assert_array_equal",
    "assert_close",
    "assertequal",
    "assertalmostequal",
    "print",
    "min",
    "max",
    "minimum",
    "maximum",
    "fmin",
    "fmax",
    "hypot",
    "atan2",
    "arctan2",
    "zip",
    "plot",
    "scatter",
    "xlim",
    "ylim",
    "linspace",
    "arange",
    "divmod",
    "pow",
    "corrcoef",
    "cov",
    "dot",
    "matmul",
    "einsum",
    "add",
    "sub",
    "mul",
    "truediv",
    "subtract",
    "multiply",
    "divide",
    "less",
    "greater",
    "mse_loss",
    "l1_loss",
    "huber_loss",
    "smooth_l1_loss",
    "check",
    "verify",
    "compare",
}


def _strip_unary(node: ast.AST) -> ast.AST:
    while isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        node = node.operand
    return node


def _short_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _walk_same_scope(root: ast.AST) -> Any:
    stack = [root]
    while stack:
        cur = stack.pop()
        yield cur
        for child in ast.iter_child_nodes(cur):
            if cur is not root and isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            stack.append(child)


def _is_complex_pair_call(call: ast.Call) -> bool:
    name = _short_name(call.func)
    if not name:
        return False
    low = name.lower()
    if low in _NON_CONSTRUCTOR_CALLS or low.startswith(
        ("assert", "check", "verify", "test_", "log", "warn")
    ):
        return False
    if "complex" in low or "cplx" in low or low in ("rect", "make_complex", "pair"):
        return True
    if name[0].isupper() and not low.startswith(("assert", "check", "test", "mock")):
        return True
    return False


def _extract_part(
    node: ast.AST,
    aliases: dict[str, tuple[str, str]],
) -> tuple[str, str] | None:
    node = _strip_unary(node)
    if isinstance(node, ast.Attribute) and node.attr in ("real", "imag"):
        return (ast.unparse(node.value), node.attr)
    if isinstance(node, ast.Name) and node.id in aliases:
        return aliases[node.id]
    return None


def _extract_bilinear_call(
    node: ast.AST,
    part_aliases: dict[str, tuple[str, str]],
    expr_aliases: dict[str, ast.AST],
    depth: int = 0,
) -> tuple[str, tuple[str, str], tuple[str, str]] | None:
    if depth > 2:
        return None
    node = _strip_unary(node)
    if isinstance(node, ast.Name) and node.id in expr_aliases:
        return _extract_bilinear_call(expr_aliases[node.id], part_aliases, expr_aliases, depth + 1)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.MatMult)):
        lp = _extract_part(node.left, part_aliases)
        rp = _extract_part(node.right, part_aliases)
        if lp is not None and rp is not None:
            op_name = "mul" if isinstance(node.op, ast.Mult) else "matmul"
            return (op_name, lp, rp)
        return None
    if isinstance(node, ast.Call):
        if _short_name(node.func).lower() not in _BILINEAR_NAMES:
            return None
        parts: list[tuple[int, tuple[str, str]]] = []
        prefix_sig: list[str] = [ast.unparse(node.func)]
        for idx, arg in enumerate(node.args):
            p = _extract_part(arg, part_aliases)
            if p is not None:
                parts.append((idx, p))
                prefix_sig.append(f"<ARG{idx}>")
            else:
                prefix_sig.append(ast.unparse(arg))
        for kw in node.keywords:
            prefix_sig.append(f"{kw.arg}={ast.unparse(kw.value)}")
        if len(parts) == 2:
            return ("|".join(prefix_sig), parts[0][1], parts[1][1])
    return None


def _resolve_binop(
    node: ast.AST,
    expr_aliases: dict[str, ast.AST],
    depth: int = 0,
) -> ast.BinOp | None:
    if depth > 2:
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return node
    if isinstance(node, ast.Name) and node.id in expr_aliases:
        return _resolve_binop(expr_aliases[node.id], expr_aliases, depth + 1)
    return None


def _check_pair(
    e1: ast.AST,
    e2: ast.AST,
    part_aliases: dict[str, tuple[str, str]],
    expr_aliases: dict[str, ast.AST],
) -> tuple[str, str] | None:
    b1 = _resolve_binop(e1, expr_aliases)
    b2 = _resolve_binop(e2, expr_aliases)
    if b1 is None or b2 is None:
        return None

    # Case A: Mixed complex linear combination R + i*I = (R.real - I.imag, R.imag + I.real)
    p1l = _extract_part(b1.left, part_aliases)
    p1r = _extract_part(b1.right, part_aliases)
    p2l = _extract_part(b2.left, part_aliases)
    p2r = _extract_part(b2.right, part_aliases)
    if p1l and p1r and p2l and p2r:
        base1_l, attr1_l = p1l
        base1_r, attr1_r = p1r
        base2_l, attr2_l = p2l
        base2_r, attr2_r = p2r
        if base1_l != base1_r and attr1_l != attr1_r:
            bases1 = {base1_l, base1_r}
            bases2 = {base2_l, base2_r}
            if bases2.issubset(bases1):
                expected = {
                    (base1_l, "imag" if attr1_l == "real" else "real"),
                    (base1_r, "imag" if attr1_r == "real" else "real"),
                }
                if {p2l, p2r} != expected:
                    return (
                        "high",
                        f"Mixed-complex imaginary component ({ast.unparse(e2)}) uses "
                        f"({base2_l}.{attr2_l}, {base2_r}.{attr2_r}) while real component "
                        f"({ast.unparse(e1)}) uses ({base1_l}.{attr1_l}, {base1_r}.{attr1_r}); "
                        f"expected complementary cross-parts.",
                    )
        return None

    # Case B: Bilinear complex product (a+bi)*(c+di) = (ac - bd) + i(ad + bc)
    t1l = _extract_bilinear_call(b1.left, part_aliases, expr_aliases)
    t1r = _extract_bilinear_call(b1.right, part_aliases, expr_aliases)
    t2l = _extract_bilinear_call(b2.left, part_aliases, expr_aliases)
    t2r = _extract_bilinear_call(b2.right, part_aliases, expr_aliases)
    if t1l and t1r and t2l and t2r:
        op1l, a1l, b1l = t1l
        op1r, a1r, b1r = t1r
        op2l, a2l, b2l = t2l
        op2r, a2r, b2r = t2r
        if op1l == op1r == op2l == op2r:
            if (
                a1l[0] == a1r[0]
                and b1l[0] == b1r[0]
                and a1l[1] == b1l[1]
                and a1r[1] == b1r[1]
                and a1l[1] != a1r[1]
            ):
                base_a, base_b = a1l[0], b1l[0]
                if {a2l[0], a2r[0]} == {base_a} and {b2l[0], b2r[0]} == {base_b}:
                    expected_pairs = {("real", "imag"), ("imag", "real")}
                    actual_pairs = {(a2l[1], b2l[1]), (a2r[1], b2r[1])}
                    if base_a == base_b and op1l == "mul" and actual_pairs.issubset(expected_pairs):
                        return None
                    if actual_pairs != expected_pairs:
                        return (
                            "high",
                            f"Complex bilinear imaginary component ({ast.unparse(e2)}) uses "
                            f"component pairs {sorted(actual_pairs)} instead of cross-terms "
                            f"[('imag', 'real'), ('real', 'imag')] matching real component ({ast.unparse(e1)}).",
                        )
    return None


def _collect_local_aliases(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[dict[str, tuple[str, str]], dict[str, ast.AST]]:
    part_aliases: dict[str, tuple[str, str]] = {}
    expr_aliases: dict[str, ast.AST] = {}
    assign_counts: dict[str, int] = {}

    def _invalidate(t: ast.AST) -> None:
        if isinstance(t, ast.Name):
            assign_counts[t.id] = assign_counts.get(t.id, 0) + 2
            part_aliases.pop(t.id, None)
            expr_aliases.pop(t.id, None)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for el in t.elts:
                _invalidate(el)

    def _record(t: ast.AST, v: ast.AST) -> None:
        if isinstance(t, ast.Name):
            assign_counts[t.id] = assign_counts.get(t.id, 0) + 1
            if assign_counts[t.id] == 1:
                p = _extract_part(v, part_aliases)
                if p is not None:
                    part_aliases[t.id] = p
                else:
                    expr_aliases[t.id] = v
            else:
                part_aliases.pop(t.id, None)
                expr_aliases.pop(t.id, None)
        elif isinstance(t, (ast.Tuple, ast.List)) and isinstance(v, (ast.Tuple, ast.List)):
            if len(t.elts) == len(v.elts):
                for te, ve in zip(t.elts, v.elts, strict=False):
                    _record(te, ve)

    def _visit_stmts(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    _record(tgt, stmt.value)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                _record(stmt.target, stmt.value)
            elif isinstance(stmt, ast.AugAssign):
                _invalidate(stmt.target)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _invalidate(stmt.target)
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list):
                    _visit_stmts(sub)
            handlers = getattr(stmt, "handlers", None)
            if isinstance(handlers, list):
                for h in handlers:
                    _visit_stmts(h.body)
            cases = getattr(stmt, "cases", None)
            if isinstance(cases, list):
                for c in cases:
                    _visit_stmts(c.body)

    _visit_stmts(fn.body)
    return part_aliases, expr_aliases


def _fn_mentions_real_and_imag(fn: ast.AST) -> bool:
    has_r = False
    has_i = False
    for sub in _walk_same_scope(fn):
        if isinstance(sub, ast.Attribute):
            if sub.attr == "real":
                has_r = True
            elif sub.attr == "imag":
                has_i = True
            if has_r and has_i:
                return True
    return False


def _iter_complex_pairs(fn: ast.AST) -> Any:
    for sub in _walk_same_scope(fn):
        if isinstance(sub, ast.Call):
            if not sub.args and len(sub.keywords) == 2:
                kwmap = {kw.arg: kw.value for kw in sub.keywords if kw.arg}
                if "real" in kwmap and "imag" in kwmap:
                    yield sub.lineno, sub.col_offset, kwmap["real"], kwmap["imag"]
            elif len(sub.args) == 2 and not sub.keywords and _is_complex_pair_call(sub):
                yield sub.lineno, sub.col_offset, sub.args[0], sub.args[1]
        elif isinstance(sub, ast.Tuple) and len(sub.elts) == 2:
            yield sub.lineno, sub.col_offset, sub.elts[0], sub.elts[1]


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name.startswith("test_") or not _fn_mentions_real_and_imag(node):
            continue
        part_aliases, expr_aliases = _collect_local_aliases(node)
        for lineno, col, e1, e2 in _iter_complex_pairs(node):
            res = _check_pair(e1, e2, part_aliases, expr_aliases)
            if res is not None and (lineno, col) not in seen:
                seen.add((lineno, col))
                conf, msg = res
                findings.append(
                    {
                        "line": lineno,
                        "col": col,
                        "symbol": node.name,
                        "confidence": conf,
                        "message": msg,
                    }
                )
    return findings


SELF_TEST_POSITIVES = [
    """
def mixed_einsum(real, imag):
    return Complex(real.real - imag.imag, real.imag + imag.imag)
""",
    """
def cmul(a, b):
    r0, i0 = a.real, a.imag
    r1, i1 = b.real, b.imag
    rr = r0 * r1
    ii = i0 * i1
    ri = r0 * i1
    return (rr - ii, ri + ii)
""",
    """
def cmatmul(x, y):
    return complex(x.real @ y.real - x.imag @ y.imag, x.real @ y.imag + x.real @ y.imag)
""",
]

SELF_TEST_NEGATIVES = [
    """
def mixed_einsum_fixed(real, imag):
    return Complex(real.real - imag.imag, real.imag + imag.real)
""",
    """
def cmul_fixed(a, b):
    r0, i0 = a.real, a.imag
    r1, i1 = b.real, b.imag
    return Complex(r0 * r1 - i0 * i1, r0 * i1 + i0 * r1)
""",
    """
def cadd(a, b):
    return Complex(a.real + b.real, a.imag + b.imag)
""",
    """
def cmul_conj(a, b):
    return (a.real * b.real + a.imag * b.imag, a.imag * b.real - a.real * b.imag)
""",
    """
def csquare_commutative(z):
    return Complex(z.real * z.real - z.imag * z.imag, z.real * z.imag + z.real * z.imag)
""",
    """
def verify_real_part(a, b):
    return np.allclose(a.real * b.real - a.imag * b.imag, a.real * b.real - a.imag * b.imag)
""",
]
