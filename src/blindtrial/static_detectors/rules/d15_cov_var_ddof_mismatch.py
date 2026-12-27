"""Zero-token static detector for mismatched ddof between cov and var/std."""

import ast
from typing import Any

DETECTOR_ID = "d15_cov_var_ddof_mismatch"
TITLE = "Mismatched default ddof between np.cov (ddof=1) and np.var/np.std (ddof=0)"
FAILURE_CLASS = "identity_violation"

_ARRAY_MOD_ROOTS = frozenset({"np", "numpy", "jnp", "cp", "cupy", "onp", "xp"})
_IGNORED_ROOTS = _ARRAY_MOD_ROOTS | frozenset(
    {"self", "cls", "jax", "scipy", "sp", "torch", "tf", "math"}
)
_VAR_FUNCS = frozenset({"var", "std"})
_VIEW_ATTRS = frozenset({"T", "mT", "real", "imag", "flat", "values"})
_LOG_OR_PRINT_CALLS = frozenset({"print", "debug", "info", "warning", "warn", "error", "log"})


def _attr_chain(node: ast.AST) -> list[str]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return []


def _const_int(node: ast.AST) -> int | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return node.value
    return None


def _const_bool(node: ast.AST) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


def _is_const_none(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _collect_direct_imports(tree: ast.AST) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in ("numpy", "cupy") or node.module == "jax.numpy":
                for alias in node.names:
                    if alias.name in ("cov", "var", "std"):
                        mapping[alias.asname or alias.name] = alias.name
    return mapping


def _classify_stat_call(node: ast.Call, direct_imports: dict[str, str]) -> str | None:
    chain = _attr_chain(node.func)
    if not chain:
        return None
    if len(chain) == 1:
        return direct_imports.get(chain[0])
    leaf = chain[-1]
    if leaf not in ("cov", "var", "std"):
        return None
    if len(chain) == 2 and chain[0] in _ARRAY_MOD_ROOTS:
        return leaf
    if chain[:2] == ["jax", "numpy"] and len(chain) == 3:
        return leaf
    return None


def _effective_ddof(call: ast.Call, kind: str) -> tuple[int | None, bool]:
    kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
    if kind == "cov":
        if "ddof" in kw_map and not _is_const_none(kw_map["ddof"]):
            return _const_int(kw_map["ddof"]), True
        if len(call.args) >= 5 and not _is_const_none(call.args[4]):
            return _const_int(call.args[4]), True
        if "bias" in kw_map:
            b = _const_bool(kw_map["bias"])
            if b is True:
                return 0, True
            if b is False:
                return 1, True
            return None, True
        if len(call.args) >= 4:
            b = _const_bool(call.args[3])
            if b is True:
                return 0, True
            if b is False:
                return 1, True
            return None, True
        return 1, False
    if "ddof" in kw_map:
        return _const_int(kw_map["ddof"]), True
    if len(call.args) >= 5:
        return _const_int(call.args[4]), True
    return 0, False


def _extract_primary_roots(expr: ast.AST, out: set[str]) -> None:
    if isinstance(expr, ast.Name):
        if expr.id not in _IGNORED_ROOTS:
            out.add(expr.id)
        return
    if isinstance(expr, ast.Attribute):
        if expr.attr in _VIEW_ATTRS:
            _extract_primary_roots(expr.value, out)
            return
        chain = _attr_chain(expr)
        if chain:
            if chain[0] in ("self", "cls") and len(chain) >= 2:
                out.add(f"{chain[0]}.{chain[1]}")
            elif chain[0] not in _IGNORED_ROOTS:
                out.add(".".join(chain))
            return
        _extract_primary_roots(expr.value, out)
        return
    if isinstance(expr, ast.Subscript):
        _extract_primary_roots(expr.value, out)
        return
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute):
            chain = _attr_chain(expr.func)
            if not (chain and chain[0] in _IGNORED_ROOTS):
                _extract_primary_roots(expr.func.value, out)
        for a in expr.args:
            _extract_primary_roots(a, out)
        return
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        for elt in expr.elts:
            _extract_primary_roots(elt, out)
        return
    if isinstance(expr, ast.BinOp):
        _extract_primary_roots(expr.left, out)
        _extract_primary_roots(expr.right, out)
        return
    if isinstance(expr, ast.UnaryOp):
        _extract_primary_roots(expr.operand, out)
        return


def _data_roots(call: ast.Call, kind: str) -> set[str]:
    exprs: list[ast.AST] = []
    if call.args:
        exprs.append(call.args[0])
        if kind == "cov" and len(call.args) >= 2 and not _is_const_none(call.args[1]):
            exprs.append(call.args[1])
    for kw in call.keywords:
        if kind == "cov" and kw.arg in ("m", "y") and not _is_const_none(kw.value):
            exprs.append(kw.value)
        elif kind in _VAR_FUNCS and kw.arg == "a":
            exprs.append(kw.value)
    roots: set[str] = set()
    for expr in exprs:
        _extract_primary_roots(expr, roots)
    return roots


def _iter_scope_stmts(stmts: list[ast.stmt]) -> Any:
    trystar_cls = getattr(ast, "TryStar", None)
    match_cls = getattr(ast, "Match", None)
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield stmt
        if isinstance(stmt, (ast.If, ast.While, ast.For, ast.AsyncFor)):
            yield from _iter_scope_stmts(stmt.body)
            yield from _iter_scope_stmts(stmt.orelse)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _iter_scope_stmts(stmt.body)
        elif isinstance(stmt, ast.Try) or (
            trystar_cls is not None and isinstance(stmt, trystar_cls)
        ):
            yield from _iter_scope_stmts(stmt.body)
            for h in stmt.handlers:
                yield from _iter_scope_stmts(h.body)
            yield from _iter_scope_stmts(stmt.orelse)
            yield from _iter_scope_stmts(stmt.finalbody)
        elif match_cls is not None and isinstance(stmt, match_cls):
            for case in stmt.cases:
                yield from _iter_scope_stmts(case.body)


def _walk_expr_no_nested(node: ast.AST) -> Any:
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield cur
        for child in ast.iter_child_nodes(cur):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stack.append(child)


def _is_log_or_print_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        fn = stmt.value.func
        name = (
            fn.id
            if isinstance(fn, ast.Name)
            else (fn.attr if isinstance(fn, ast.Attribute) else "")
        )
        return name in _LOG_OR_PRINT_CALLS
    return False


def _stmt_scan_roots(stmt: ast.stmt) -> list[ast.AST]:
    if isinstance(stmt, (ast.Assert, ast.If, ast.While)):
        return []
    if _is_log_or_print_stmt(stmt):
        return []
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
        return [stmt.value] if stmt.value is not None else []
    if isinstance(stmt, ast.AugAssign):
        return [stmt.value]
    if isinstance(stmt, ast.Return):
        return [stmt.value] if stmt.value is not None else []
    if isinstance(stmt, ast.Expr):
        return [stmt.value]
    return []


def _analyze_function(
    fn: ast.AST,
    direct_imports: dict[str, str],
) -> list[dict[str, Any]]:
    assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
    cov_calls: list[dict[str, Any]] = []
    var_calls: list[dict[str, Any]] = []
    var_to_kind: dict[str, int] = {}
    cov_denoms: dict[int, set[str]] = {}
    var_denoms: dict[int, set[str]] = {}

    for stmt_idx, stmt in enumerate(_iter_scope_stmts(fn.body)):
        scan_roots = _stmt_scan_roots(stmt)
        if not scan_roots:
            continue

        stmt_cov_indices: list[int] = []
        stmt_var_indices: list[int] = []

        for root_expr in scan_roots:
            for node in _walk_expr_no_nested(root_expr):
                if isinstance(node, ast.Call):
                    kind = _classify_stat_call(node, direct_imports)
                    if kind is None:
                        continue
                    ddof, explicit = _effective_ddof(node, kind)
                    if ddof is None:
                        continue
                    roots = _data_roots(node, kind)
                    entry = {
                        "kind": kind,
                        "ddof": ddof,
                        "explicit": explicit,
                        "roots": roots,
                        "line": node.lineno,
                        "col": node.col_offset,
                        "stmt_idx": stmt_idx,
                    }
                    if kind == "cov":
                        idx = len(cov_calls)
                        cov_calls.append(entry)
                        cov_denoms[idx] = set()
                        stmt_cov_indices.append(idx)
                    else:
                        idx = len(var_calls)
                        var_calls.append(entry)
                        var_denoms[idx] = set()
                        stmt_var_indices.append(idx)

        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            assigned_names = [t.id for t in targets if isinstance(t, ast.Name)]
            for aname in assigned_names:
                if len(stmt_cov_indices) == 1 and not stmt_var_indices:
                    var_to_kind[aname] = stmt_cov_indices[0]
                elif len(stmt_var_indices) == 1 and not stmt_cov_indices:
                    var_to_kind[aname] = -(stmt_var_indices[0] + 1)

        for root_expr in scan_roots:
            for node in _walk_expr_no_nested(root_expr):
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                    denom_names: set[str] = set()
                    _extract_primary_roots(node.right, denom_names)
                    if not denom_names:
                        continue
                    for idx in stmt_cov_indices:
                        cov_denoms[idx].update(denom_names)
                    for idx in stmt_var_indices:
                        var_denoms[idx].update(denom_names)
                    for n in _walk_expr_no_nested(node.left):
                        if isinstance(n, ast.Name) and n.id in var_to_kind:
                            tag = var_to_kind[n.id]
                            if tag >= 0:
                                cov_denoms[tag].update(denom_names)
                            else:
                                var_denoms[-(tag + 1)].update(denom_names)

    if not cov_calls or not var_calls:
        return []

    findings: list[dict[str, Any]] = []
    reported_lines: set[int] = set()
    for ci, c_ent in enumerate(cov_calls):
        for vi, v_ent in enumerate(var_calls):
            if c_ent["ddof"] == v_ent["ddof"]:
                continue
            if c_ent["explicit"] and v_ent["explicit"]:
                continue
            same_stmt = c_ent["stmt_idx"] == v_ent["stmt_idx"]
            shared_roots = bool(c_ent["roots"] & v_ent["roots"])
            shared_denom = bool(cov_denoms[ci] & var_denoms[vi])
            if not (same_stmt or shared_roots or shared_denom):
                continue
            rep_line = int(v_ent["line"])
            rep_col = int(v_ent["col"])
            if rep_line in reported_lines:
                continue
            reported_lines.add(rep_line)
            findings.append(
                {
                    "line": rep_line,
                    "col": rep_col,
                    "symbol": fn.name,
                    "confidence": "high",
                    "message": (
                        f"Mismatched effective ddof between cov (line {c_ent['line']}, ddof={c_ent['ddof']}) "
                        f"and {v_ent['kind']} (line {v_ent['line']}, ddof={v_ent['ddof']}) on coupled "
                        f"statistics; mixing N-1 and N denominators introduces a systematic N/(N-1) bias "
                        f"and breaks variance-decomposition identities."
                    ),
                }
            )
    return findings


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []
    direct_imports = _collect_direct_imports(tree)
    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            findings.extend(_analyze_function(node, direct_imports))
    findings.sort(key=lambda d: (int(d["line"]), int(d["col"])))
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np

def decompose_sensitivity(Y_em, Y, V_Y):
    c_all = np.cov(Y_em, Y, rowvar=False)[:Y_em.shape[1], Y_em.shape[1]]
    s_total = c_all / V_Y
    s_struct = np.var(Y_em, axis=0) / V_Y
    return s_total, s_struct
""",
    """
import numpy as np

def ols_slope(x, y):
    return np.cov(x, y)[0, 1] / np.var(x)
""",
    """
import numpy as np

def pearson_corr(x, y):
    return np.cov(x, y)[0, 1] / (np.std(x) * np.std(y))
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

def decompose_sensitivity_aligned_ddof0(Y_em, Y, V_Y):
    c_all = np.cov(Y_em, Y, rowvar=False, ddof=0)[:Y_em.shape[1], Y_em.shape[1]]
    s_total = c_all / V_Y
    s_struct = np.var(Y_em, axis=0, ddof=0) / V_Y
    return s_total, s_struct
""",
    """
import numpy as np

def ols_slope_bias_true(x, y):
    return np.cov(x, y, bias=True)[0, 1] / np.var(x)
""",
    """
import numpy as np

def ols_slope_ddof1(x, y):
    return np.cov(x, y)[0, 1] / np.var(x, ddof=1)
""",
    """
import numpy as np

def unrelated_stats(x, y, z):
    c = np.cov(x, y)
    v = np.var(z)
    return c, v
""",
    """
import numpy as np

class Analyzer:
    def run(self, X, Y, Z, idx):
        if np.var(X) == 0:
            return None
        c = np.cov(np.asarray(self.x), Y[idx])
        v = np.var(np.asarray(self.z[idx]))
        return c, v
""",
]
