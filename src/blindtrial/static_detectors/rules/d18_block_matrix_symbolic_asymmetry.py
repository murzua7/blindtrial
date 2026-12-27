"""Detect symbolic off-diagonal asymmetry in explicitly constructed block matrices."""

from __future__ import annotations

import ast
from typing import Any, cast

DETECTOR_ID = "d18_block_matrix_symbolic_asymmetry"
TITLE = "Symbolic off-diagonal asymmetry in almost-symmetric explicit block matrix"
FAILURE_CLASS = "symmetry_violation"

_MAX_GRID_DIM = 32
_ZERO_CALLS = frozenset({"zeros", "zeros_like", "zero_matrix"})
_MAT_CTORS = frozenset(
    {"block", "bmat", "array", "asarray", "matrix", "asmatrix", "tensor", "as_tensor"}
)
_DOT_CALLS = frozenset({"dot", "matmul", "spdot"})
_CONJ_CALLS = frozenset({"conj", "conjugate"})
_IGNORED_PREFIXES = frozenset({"np", "numpy", "sp", "scipy", "la", "jnp", "torch", "math", "jax"})


def _call_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Attribute):
        return fn.attr
    if isinstance(fn, ast.Name):
        return fn.id
    return ""


def _is_zero_block(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        if node.value is None:
            return True
        if (
            isinstance(node.value, (int, float, complex))
            and not isinstance(node.value, bool)
            and node.value == 0
        ):
            return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_zero_block(node.operand)
    if isinstance(node, ast.Call) and _call_name(node) in _ZERO_CALLS:
        return True
    return False


def _zeros_span(node: ast.AST, axis: int) -> int | None:
    if not isinstance(node, ast.Call) or _call_name(node) != "zeros" or not node.args:
        return None
    arg0 = node.args[0]
    if isinstance(arg0, (ast.Tuple, ast.List)) and len(arg0.elts) == 2:
        el = arg0.elts[axis]
        if (
            isinstance(el, ast.Constant)
            and isinstance(el.value, int)
            and not isinstance(el.value, bool)
            and 1 < el.value <= _MAX_GRID_DIM
        ):
            return el.value
    return None


def _symbols(node: ast.AST) -> set[str]:
    syms: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
            if sub.value.id not in _IGNORED_PREFIXES and sub.attr not in (
                "T",
                "mT",
                "H",
                "mH",
                "shape",
                "size",
                "dtype",
                "conj",
                "conjugate",
            ):
                syms.add(f"{sub.value.id}.{sub.attr}")
        elif isinstance(sub, ast.Name):
            if sub.id not in _IGNORED_PREFIXES and sub.id not in ("None", "True", "False"):
                syms.add(sub.id)
    return syms


def _strip_conj(node: ast.AST) -> ast.AST:
    if isinstance(node, ast.Call) and _call_name(node) in _CONJ_CALLS:
        if isinstance(node.func, ast.Attribute) and not node.args:
            return _strip_conj(node.func.value)
        if len(node.args) == 1:
            return _strip_conj(node.args[0])
    if isinstance(node, ast.Attribute) and node.attr in ("H", "mH"):
        return ast.Attribute(value=node.value, attr="T", ctx=ast.Load())
    return node


def _conjugate_node(node: ast.expr) -> ast.expr:
    if isinstance(node, ast.Constant) and isinstance(node.value, complex):
        return ast.Constant(value=node.value.conjugate())
    if isinstance(node, ast.Attribute) and node.attr in ("H", "mH"):
        return ast.Attribute(value=node.value, attr="T", ctx=ast.Load())
    if isinstance(node, ast.Call) and _call_name(node) in _CONJ_CALLS:
        if isinstance(node.func, ast.Attribute) and not node.args:
            return node.func.value
        if len(node.args) == 1:
            return node.args[0]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return ast.UnaryOp(op=node.op, operand=_conjugate_node(node.operand))
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.MatMult)
    ):
        return ast.BinOp(
            left=_conjugate_node(node.left),
            op=node.op,
            right=_conjugate_node(node.right),
        )
    return node


def _transpose_node(node: ast.expr) -> ast.expr:
    """Apply symbolic matrix transpose to an AST expression."""
    if isinstance(node, ast.Attribute) and node.attr in ("T", "mT"):
        return node.value
    if isinstance(node, ast.Attribute) and node.attr in ("H", "mH"):
        return _conjugate_node(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return ast.UnaryOp(op=node.op, operand=_transpose_node(node.operand))
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.MatMult):
            return ast.BinOp(
                left=_transpose_node(node.right),
                op=ast.MatMult(),
                right=_transpose_node(node.left),
            )
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            return ast.BinOp(
                left=_transpose_node(node.left),
                op=node.op,
                right=_transpose_node(node.right),
            )
        if isinstance(node.op, ast.Div):
            return ast.BinOp(
                left=_transpose_node(node.left),
                op=ast.Div(),
                right=node.right,
            )
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname in _DOT_CALLS:
            if len(node.args) == 2:
                return ast.BinOp(
                    left=_transpose_node(node.args[1]),
                    op=ast.MatMult(),
                    right=_transpose_node(node.args[0]),
                )
            if isinstance(node.func, ast.Attribute) and len(node.args) == 1:
                return ast.BinOp(
                    left=_transpose_node(node.args[0]),
                    op=ast.MatMult(),
                    right=_transpose_node(node.func.value),
                )
        if cname == "transpose":
            if isinstance(node.func, ast.Attribute) and not node.args:
                return node.func.value
            if len(node.args) == 1:
                return node.args[0]
        if cname in _CONJ_CALLS:
            if isinstance(node.func, ast.Attribute) and not node.args:
                return ast.Call(
                    func=ast.Attribute(
                        value=_transpose_node(node.func.value), attr=cname, ctx=ast.Load()
                    ),
                    args=[],
                    keywords=[],
                )
            if len(node.args) == 1:
                return ast.Call(
                    func=node.func,
                    args=[_transpose_node(node.args[0])],
                    keywords=node.keywords,
                )
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        return ast.Attribute(value=node, attr="T", ctx=ast.Load())
    return node


def _canon_number(v: int | float, negate: bool = False) -> str:
    try:
        fv = -float(v) if negate else float(v)
        if fv == 0.0:
            fv = 0.0
        return f"C({fv!r})"
    except OverflowError:
        iv = -v if negate else v
        return f"C({iv!r})"


def _canon_complex(v: complex, negate: bool = False) -> str:
    cv = -v if negate else v
    r = 0.0 if cv.real == 0.0 else cv.real
    im = 0.0 if cv.imag == 0.0 else cv.imag
    return f"C({r!r}+{im!r}j)"


def _canon(node: ast.AST, strip_t: bool = False, negate: bool = False) -> str:
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.UAdd):
            return _canon(node.operand, strip_t=strip_t, negate=negate)
        if isinstance(node.op, ast.USub):
            return _canon(node.operand, strip_t=strip_t, negate=not negate)
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return _canon_number(v, negate=negate)
        if isinstance(v, complex):
            return _canon_complex(v, negate=negate)
        return f"C({v!r})"
    if strip_t and isinstance(node, ast.Attribute) and node.attr in ("T", "mT"):
        return _canon(node.value, strip_t=True, negate=negate)
    if isinstance(node, ast.Name):
        s = f"N({node.id})"
        return f"NEG({s})" if negate else s
    if isinstance(node, ast.Attribute):
        s = f"A({_canon(node.value, strip_t=strip_t)}.{node.attr})"
        return f"NEG({s})" if negate else s
    if isinstance(node, ast.Subscript):
        s = f"S({_canon(node.value, strip_t=strip_t)}[{_canon(node.slice, strip_t=strip_t)}])"
        return f"NEG({s})" if negate else s
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub)):
            terms: list[str] = []

            def _collect_add(n: ast.AST, neg: bool) -> None:
                if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                    _collect_add(n.operand, not neg)
                elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.UAdd):
                    _collect_add(n.operand, neg)
                elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
                    _collect_add(n.left, neg)
                    _collect_add(n.right, neg)
                elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub):
                    _collect_add(n.left, neg)
                    _collect_add(n.right, not neg)
                else:
                    terms.append(_canon(n, strip_t=strip_t, negate=neg))

            _collect_add(node, negate)
            terms.sort()
            return "ADD(" + ",".join(terms) + ")"
        if isinstance(node.op, ast.Mult):
            factors: list[str] = []
            sign = negate

            def _collect_mul(n: ast.AST) -> None:
                nonlocal sign
                if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                    sign = not sign
                    _collect_mul(n.operand)
                elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.UAdd):
                    _collect_mul(n.operand)
                elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
                    _collect_mul(n.left)
                    _collect_mul(n.right)
                elif (
                    isinstance(n, ast.Constant)
                    and isinstance(n.value, (int, float))
                    and not isinstance(n.value, bool)
                ):
                    if n.value < 0:
                        sign = not sign
                        factors.append(_canon_number(-n.value))
                    else:
                        factors.append(_canon_number(n.value))
                elif isinstance(n, ast.Constant) and isinstance(n.value, complex):
                    cv = n.value
                    if cv.real < 0 or (cv.real == 0 and cv.imag < 0):
                        sign = not sign
                        cv = -cv
                    factors.append(_canon_complex(cv))
                else:
                    factors.append(_canon(n, strip_t=strip_t, negate=False))

            _collect_mul(node)
            factors.sort()
            s = "MUL(" + ",".join(factors) + ")"
            return f"NEG({s})" if sign else s
        if isinstance(node.op, ast.Div):
            left_s = _canon(node.left, strip_t=strip_t, negate=negate)
            right_s = _canon(node.right, strip_t=strip_t, negate=False)
            return f"DIV({left_s},{right_s})"
        if isinstance(node.op, ast.Pow):
            s = f"POW({_canon(node.left, strip_t=strip_t)},{_canon(node.right, strip_t=strip_t)})"
            return f"NEG({s})" if negate else s
        if isinstance(node.op, ast.MatMult):
            s = f"MM({_canon(node.left, strip_t=strip_t)},{_canon(node.right, strip_t=strip_t)})"
            return f"NEG({s})" if negate else s
    if isinstance(node, ast.Call):
        cname = _call_name(node)
        if cname in _DOT_CALLS:
            if len(node.args) == 2:
                s = f"MM({_canon(node.args[0], strip_t=strip_t)},{_canon(node.args[1], strip_t=strip_t)})"
                return f"NEG({s})" if negate else s
            if isinstance(node.func, ast.Attribute) and len(node.args) == 1:
                s = f"MM({_canon(node.func.value, strip_t=strip_t)},{_canon(node.args[0], strip_t=strip_t)})"
                return f"NEG({s})" if negate else s
        args = ",".join(_canon(a, strip_t=strip_t) for a in node.args)
        if isinstance(node.func, ast.Attribute) and not (
            isinstance(node.func.value, ast.Name) and node.func.value.id in _IGNORED_PREFIXES
        ):
            recv = _canon(node.func.value, strip_t=strip_t)
            s = f"CALL({recv}.{cname}:{args})"
        else:
            s = f"CALL({cname}:{args})"
        return f"NEG({s})" if negate else s
    s = ast.dump(node, include_attributes=False)
    return f"NEG({s})" if negate else s


def _is_sym_pair(a: ast.AST, b: ast.AST) -> tuple[bool, bool]:
    if _is_zero_block(a) and _is_zero_block(b):
        return (True, False)
    if _is_zero_block(a) or _is_zero_block(b):
        return (False, False)
    if _canon(a) == _canon(b):
        return (True, True)
    ta, tb = _transpose_node(cast(ast.expr, a)), _transpose_node(cast(ast.expr, b))
    if _canon(ta) == _canon(b) or _canon(a) == _canon(tb):
        return (True, True)
    if _canon(a, strip_t=True) == _canon(b, strip_t=True):
        return (True, True)
    if _canon(ta, strip_t=True) == _canon(b, strip_t=True):
        return (True, True)
    # Hermitian conjugate-symmetry: a == conj(b).T, a == conj(b), or a + 1j*b vs a - 1j*b
    if _canon(_conjugate_node(cast(ast.expr, a)), strip_t=True) == _canon(b, strip_t=True):
        return (True, True)
    if _canon(_conjugate_node(ta), strip_t=True) == _canon(b, strip_t=True):
        return (True, True)
    sa, sb = _strip_conj(a), _strip_conj(b)
    if (sa is not a or sb is not b) and (
        _canon(sa, strip_t=True) == _canon(sb, strip_t=True)
        or _canon(_transpose_node(cast(ast.expr, sa)), strip_t=True) == _canon(sb, strip_t=True)
    ):
        return (True, True)
    return (False, False)


def _is_neg_pair(a: ast.AST, b: ast.AST) -> bool:
    return (
        _canon(a, negate=True) == _canon(b)
        or _canon(_transpose_node(cast(ast.expr, a)), negate=True) == _canon(b)
        or _canon(a, strip_t=True, negate=True) == _canon(b, strip_t=True)
    )


def _expand_blocks(blocks: list[ast.AST], target_m: int, span_axis: int) -> list[ast.AST] | None:
    if len(blocks) == target_m:
        return blocks
    if len(blocks) > target_m or target_m > _MAX_GRID_DIM:
        return None
    out: list[ast.AST] = []
    for b in blocks:
        sp = _zeros_span(b, span_axis)
        if sp is not None and len(out) + sp <= target_m:
            out.extend([b] * sp)
        else:
            out.append(b)
    return out if len(out) == target_m else None


def _extract_seq_arg(call: ast.Call) -> list[ast.AST] | None:
    if len(call.args) >= 1 and isinstance(call.args[0], (ast.Tuple, ast.List)):
        return list(call.args[0].elts)
    return None


def _concat_axis(call: ast.Call) -> int | None:
    cn = _call_name(call)
    if cn in ("vstack", "row_stack"):
        return 0
    if cn in ("hstack", "column_stack"):
        return 1
    if cn == "concatenate":
        for kw in call.keywords:
            if (
                kw.arg == "axis"
                and isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, int)
                and not isinstance(kw.value.value, bool)
            ):
                return kw.value.value
        if (
            len(call.args) >= 2
            and isinstance(call.args[1], ast.Constant)
            and isinstance(call.args[1].value, int)
            and not isinstance(call.args[1].value, bool)
        ):
            return call.args[1].value
        return 0
    return None


def _direct_calls(stmt: ast.stmt) -> list[ast.Call]:
    """Collect ast.Call nodes belonging directly to stmt (not nested statement bodies)."""
    roots: list[ast.AST] = []
    if isinstance(stmt, ast.If):
        roots.append(stmt.test)
    elif isinstance(stmt, (ast.For, ast.AsyncFor)):
        roots.append(stmt.iter)
    elif isinstance(stmt, ast.While):
        roots.append(stmt.test)
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        roots.extend(item.context_expr for item in stmt.items)
    elif isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
        return []
    elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
        roots.append(stmt.subject)
    else:
        roots.append(stmt)

    calls: list[ast.Call] = []
    for root in roots:
        for sub in ast.walk(root):
            if isinstance(sub, ast.Call):
                calls.append(sub)
    return calls


def _check_grid(
    grid: list[list[ast.AST]],
    node: ast.AST,
    sym: str,
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int]],
) -> None:
    m = len(grid)
    if m < 3 or m > _MAX_GRID_DIM or any(len(row) != m for row in grid):
        return
    n_nz_sym = 0
    n_nz_total = 0
    mismatches: list[tuple[int, int, str, str]] = []
    for i in range(m):
        for j in range(i + 1, m):
            a, b = grid[i][j], grid[j][i]
            sym_ok, nz = _is_sym_pair(a, b)
            if sym_ok:
                if nz:
                    n_nz_sym += 1
                    n_nz_total += 1
            else:
                n_nz_total += 1
                if (not _is_zero_block(a)) and (not _is_zero_block(b)) and (not _is_neg_pair(a, b)):
                    if _symbols(a) & _symbols(b):
                        mismatches.append((i, j, ast.unparse(a), ast.unparse(b)))

    if (
        n_nz_sym >= 2
        and n_nz_total >= 3
        and (n_nz_sym / n_nz_total) >= 0.6
        and mismatches
        and n_nz_sym > len(mismatches)
    ):
        key = (getattr(node, "lineno", 1), getattr(node, "col_offset", 0))
        if key not in seen:
            seen.add(key)
            detail = "; ".join(f"({i},{j}) `{a}` vs ({j},{i}) `{b}`" for i, j, a, b in mismatches)
            findings.append(
                {
                    "line": key[0],
                    "col": key[1],
                    "symbol": sym,
                    "confidence": "high",
                    "message": (
                        f"{m}x{m} explicit block matrix is symbolically symmetric on "
                        f"{n_nz_sym}/{n_nz_total} non-zero off-diagonal pairs but asymmetric on "
                        f"{detail}, breaking matrix symmetry (e.g., Hessian/Fisher/covariance)."
                    ),
                }
            )


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def _scan_stmts(
        stmts: list[ast.stmt],
        sym: str,
        vstacks: dict[str, list[ast.AST]],
        hstacks: dict[str, list[ast.AST]],
    ) -> None:
        for s in stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], ast.Name)
            ):
                vname = s.targets[0].id
                matched = False
                if isinstance(s.value, ast.Call):
                    ax = _concat_axis(s.value)
                    elts = _extract_seq_arg(s.value)
                    if ax == 0 and elts:
                        vstacks[vname] = elts
                        hstacks.pop(vname, None)
                        matched = True
                    elif ax == 1 and elts:
                        hstacks[vname] = elts
                        vstacks.pop(vname, None)
                        matched = True
                if not matched:
                    vstacks.pop(vname, None)
                    hstacks.pop(vname, None)

            for sub in _direct_calls(s):
                ax = _concat_axis(sub)
                if ax == 1:
                    cols_refs = _extract_seq_arg(sub)
                    if (
                        cols_refs
                        and 3 <= len(cols_refs) <= _MAX_GRID_DIM
                        and all(isinstance(c, ast.Name) and c.id in vstacks for c in cols_refs)
                    ):
                        m = len(cols_refs)
                        cols = [_expand_blocks(vstacks[c.id], m, 0) for c in cols_refs if isinstance(c, ast.Name)]
                        cols_ok = [c for c in cols if c is not None]
                        if len(cols_ok) == m:
                            grid = [[cols_ok[j][i] for j in range(m)] for i in range(m)]
                            _check_grid(grid, sub, sym, findings, seen)
                elif ax == 0:
                    rows_refs = _extract_seq_arg(sub)
                    if (
                        rows_refs
                        and 3 <= len(rows_refs) <= _MAX_GRID_DIM
                        and all(isinstance(r, ast.Name) and r.id in hstacks for r in rows_refs)
                    ):
                        m = len(rows_refs)
                        rows = [_expand_blocks(hstacks[r.id], m, 1) for r in rows_refs if isinstance(r, ast.Name)]
                        rows_ok = [r for r in rows if r is not None]
                        if len(rows_ok) == m:
                            _check_grid(rows_ok, sub, sym, findings, seen)
                elif _call_name(sub) in _MAT_CTORS and sub.args:
                    arg0 = sub.args[0]
                    if (
                        isinstance(arg0, (ast.List, ast.Tuple))
                        and 3 <= len(arg0.elts) <= _MAX_GRID_DIM
                    ):
                        if all(isinstance(r, (ast.List, ast.Tuple)) for r in arg0.elts):
                            grid = [list(r.elts) for r in arg0.elts if isinstance(r, (ast.List, ast.Tuple))]
                            _check_grid(grid, sub, sym, findings, seen)

            if isinstance(s, ast.If):
                _scan_stmts(s.body, sym, dict(vstacks), dict(hstacks))
                _scan_stmts(s.orelse, sym, dict(vstacks), dict(hstacks))
            elif isinstance(s, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                _scan_stmts(s.body, sym, dict(vstacks), dict(hstacks))
            elif isinstance(s, ast.Try) or (hasattr(ast, "TryStar") and isinstance(s, ast.TryStar)):
                _scan_stmts(s.body, sym, dict(vstacks), dict(hstacks))
                for h in s.handlers:
                    _scan_stmts(h.body, sym, dict(vstacks), dict(hstacks))
                _scan_stmts(s.orelse, sym, dict(vstacks), dict(hstacks))
                _scan_stmts(s.finalbody, sym, dict(vstacks), dict(hstacks))
            elif hasattr(ast, "Match") and isinstance(s, ast.Match):
                for case in s.cases:
                    _scan_stmts(case.body, sym, dict(vstacks), dict(hstacks))

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.scope.append(node.name)
            _scan_stmts(node.body, ".".join(self.scope), {}, {})
            self.generic_visit(node)
            self.scope.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:

            self.visit_FunctionDef(node)  # type: ignore[arg-type]
    _Visitor().visit(tree)
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np

def fisher_info(xtx, xtw, tr1, n, t, phi, sig2, k):
    v1 = np.vstack((xtx / sig2, xtw.T / sig2, np.zeros((2, k))))
    v2 = np.vstack((xtw / sig2, t * tr1, -tr1 / sig2, t * tr1 / sig2))
    v3 = np.vstack((np.zeros((k, 1)), -tr1 / sig2, n * (1 + 1 / phi**2), -n / sig2))
    v4 = np.vstack((np.zeros((k, 1)), t * tr1 / sig2, -n / sig2**2, n * t / (2.0 * sig2**2)))
    return np.hstack((v1, v2, v3, v4))
""",
    """
import numpy as np

def hessian_3x3(a, b, c, s):
    return np.array([
        [a / s, b / s, c / s],
        [b / s, a / s, c / s**2],
        [c / s, c / s, a / s],
    ])
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

def fisher_info_symmetric(xtx, xtw, tr1, n, t, phi, sig2, k):
    v1 = np.vstack((xtx / sig2, xtw.T / sig2, np.zeros((2, k))))
    v2 = np.vstack((xtw / sig2, t * tr1, -tr1 / sig2, t * tr1 / sig2))
    v3 = np.vstack((np.zeros((k, 1)), -tr1 / sig2, n * (1 + 1 / phi**2), -n / (phi * sig2)))
    v4 = np.vstack((np.zeros((k, 1)), t * tr1 / sig2, -n / (phi * sig2), n * t / (2.0 * sig2**2)))
    return np.hstack((v1, v2, v3, v4))
""",
    """
import numpy as np

def gram_block_matrix(A, B, C):
    return np.block([
        [A.T @ A, A.T @ B, A.T @ C],
        [B.T @ A, B.T @ B, B.T @ C],
        [C.T @ A, C.T @ B, C.T @ C],
    ])
""",
    """
import numpy as np

def skew_symmetric_cross(x, y, z):
    return np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ])
""",
    """
import numpy as np

def companion_matrix(c0, c1, c2):
    return np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-c0, -c1, -c2],
    ])
""",
    """
import numpy as np

def hermitian_3x3(e0, e1, e2, v, a, b, z):
    return np.array([
        [e0, v, z],
        [v, e1, a + 1j * b],
        [np.conj(z), a - 1j * b, e2],
    ])
""",
    """
import numpy as np

def scaled_gram_block(A, B, C, s):
    return np.block([
        [s * (A.T @ A), s * (A.T @ B), s * (A.T @ C)],
        [s * (B.T @ A), s * (B.T @ B), s * (B.T @ C)],
        [s * (C.T @ A), s * (C.T @ B), s * (C.T @ C)],
    ])
""",
    """
import numpy as np

def tridiagonal_advection_4x4(d, a, b, eps):
    return np.array([
        [d, a, 0.0, 0.0],
        [a, d, b + eps, 0.0],
        [0.0, b - eps, d, a + eps],
        [0.0, 0.0, a - eps, d],
    ])
""",
]
