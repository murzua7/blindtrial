import ast
from typing import Any

DETECTOR_ID = "d02_linalg_fallback_wrong_matrix"
TITLE = "Singular-Matrix Linear-Algebra Fallback Uses Unrelated Matrix"
FAILURE_CLASS = "formula_or_lag"

_DIRECT_SOLVERS = {"solve", "solve_triangular", "spsolve"}
_DIRECT_INVERSIONS = {"inv"}
_FALLBACK_SOLVERS = {"lstsq"}
_FALLBACK_INVERSIONS = {"pinv"}
_LINALG_EXCEPTIONS = {
    "LinAlgError",
    "ValueError",
    "RuntimeError",
    "ArithmeticError",
    "ZeroDivisionError",
    "Exception",
}
_WRAPPER_CALLS = {
    "asarray",
    "array",
    "atleast_2d",
    "atleast_1d",
    "ascontiguousarray",
    "copy",
}
_WRAPPER_METHODS = {
    "copy",
    "astype",
    "to",
    "contiguous",
    "float",
    "double",
    "detach",
}
_LINALG_NS = {
    "linalg",
    "la",
    "sl",
    "spla",
    "scipy",
    "numpy",
    "np",
    "jnp",
    "torch",
    "jax",
}
_TRY_TYPES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def _callee_parts(func: ast.AST) -> list[str]:
    parts: list[str] = []
    cur = func
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _is_linalg_call(
    node: ast.Call,
    names: set[str],
    imported_bare: set[str],
    has_star_import: bool,
) -> str | None:
    parts = _callee_parts(node.func)
    if not parts:
        return None
    fn = parts[-1]
    if fn not in names:
        return None
    if len(parts) == 1:
        return fn if (fn in imported_bare or has_star_import) else None
    if any(p in _LINALG_NS for p in parts[:-1]):
        return fn
    return None


def _unwrap_expr(node: ast.AST) -> ast.AST:
    cur = node
    while isinstance(cur, ast.Call):
        parts = _callee_parts(cur.func)
        if parts and parts[-1] in _WRAPPER_CALLS and cur.args:
            cur = cur.args[0]
            continue
        if isinstance(cur.func, ast.Attribute) and cur.func.attr in _WRAPPER_METHODS:
            cur = cur.func.value
            continue
        break
    return cur


def _expr_key(node: ast.AST) -> str:
    try:
        return ast.unparse(_unwrap_expr(node))
    except Exception:
        return ""


def _collect_refs(node: ast.AST) -> set[str]:
    refs: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            refs.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            try:
                refs.add(ast.unparse(sub))
            except Exception:
                pass
    return refs


def _extract_target_keys(target: ast.AST) -> list[str]:
    if isinstance(target, (ast.Name, ast.Attribute)):
        k = _expr_key(target)
        return [k] if k else []
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            out.extend(_extract_target_keys(elt))
        return out
    if isinstance(target, ast.Starred):
        return _extract_target_keys(target.value)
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


def _build_assign_deps(stmts: list[ast.stmt]) -> dict[str, set[str]]:
    deps: dict[str, set[str]] = {}
    for sub in _iter_scope_nodes(stmts):
        if isinstance(sub, ast.Assign):
            rhs_refs = _collect_refs(sub.value)
            for tgt in sub.targets:
                for k in _extract_target_keys(tgt):
                    deps.setdefault(k, set()).update(rhs_refs)
        elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
            rhs_refs = _collect_refs(sub.value)
            for k in _extract_target_keys(sub.target):
                deps.setdefault(k, set()).update(rhs_refs)
        elif isinstance(sub, ast.AugAssign):
            rhs_refs = _collect_refs(sub.value)
            for k in _extract_target_keys(sub.target):
                deps.setdefault(k, set()).update(rhs_refs)
                deps.setdefault(k, set()).add(k)
        elif isinstance(sub, ast.NamedExpr):
            rhs_refs = _collect_refs(sub.value)
            for k in _extract_target_keys(sub.target):
                deps.setdefault(k, set()).update(rhs_refs)
    return deps


def _reachable(start_keys: set[str], deps: dict[str, set[str]]) -> set[str]:
    visited: set[str] = set()
    stack = list(start_keys)
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for nxt in deps.get(cur, ()):
            if nxt not in visited:
                stack.append(nxt)
    return visited


def _is_related(a_node: ast.AST, b_node: ast.AST, deps: dict[str, set[str]]) -> bool:
    ua = _unwrap_expr(a_node)
    ub = _unwrap_expr(b_node)
    ka = _expr_key(ua)
    kb = _expr_key(ub)
    if not ka or not kb or ka == kb:
        return True
    refs_a = _collect_refs(ua)
    refs_b = _collect_refs(ub)
    if ka in refs_b or kb in refs_a:
        return True
    reach_a = _reachable(refs_a | {ka}, deps)
    reach_b = _reachable(refs_b | {kb}, deps)
    if ka in reach_b or kb in reach_a:
        return True
    if isinstance(ua, ast.BinOp) and (refs_b - {"self", "cls"}) & reach_a:
        return True
    if isinstance(ub, ast.BinOp) and (refs_a - {"self", "cls"}) & reach_b:
        return True
    if isinstance(ua, ast.Call) and isinstance(ub, ast.Call):
        pa = _callee_parts(ua.func)
        pb = _callee_parts(ub.func)
        if pa and pa == pb:
            arg_refs_a = set().union(*(_collect_refs(arg) for arg in ua.args)) if ua.args else set()
            arg_refs_b = set().union(*(_collect_refs(arg) for arg in ub.args)) if ub.args else set()
            if (arg_refs_a - {"self", "cls"}) & (arg_refs_b - {"self", "cls"}):
                return True
    return False


def _extract_ab(call: ast.Call) -> tuple[ast.AST | None, ast.AST | None]:
    a = call.args[0] if len(call.args) >= 1 else None
    b = call.args[1] if len(call.args) >= 2 else None
    for kw in call.keywords:
        if kw.arg in {"a", "A"} and a is None:
            a = kw.value
        elif kw.arg in {"b", "B"} and b is None:
            b = kw.value
    return a, b


def _handler_kind(handler: ast.ExceptHandler) -> str | None:
    if handler.type is None:
        return "broad"
    names = {n.split(".")[-1] for n in _collect_refs(handler.type)}
    if "LinAlgError" in names:
        return "linalg"
    if names & _LINALG_EXCEPTIONS:
        return "broad"
    return None


def _stmt_target_tag(stmt: ast.stmt) -> str:
    if isinstance(stmt, ast.Return):
        return "<return>"
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        keys = _extract_target_keys(stmt.targets[0])
        return ",".join(keys) if keys else ""
    if isinstance(stmt, ast.AnnAssign):
        keys = _extract_target_keys(stmt.target)
        return ",".join(keys) if keys else ""
    return ""


def _iter_block_calls_with_targets(stmts: list[ast.stmt]) -> Any:
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, _TRY_TYPES):
            yield from _iter_block_calls_with_targets(stmt.body)
            continue
        tag = _stmt_target_tag(stmt)
        stack: list[ast.AST] = [stmt]
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if cur is not stmt and isinstance(cur, _TRY_TYPES):
                yield from _iter_block_calls_with_targets(cur.body)
                continue
            if isinstance(cur, ast.Call):
                yield cur, tag
            for child in ast.iter_child_nodes(cur):
                if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    stack.append(child)


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    if not any(
        isinstance(n, ast.Call) and _callee_parts(n.func)[-1:] in (["lstsq"], ["pinv"])
        for n in ast.walk(tree)
    ):
        return []

    imported_bare: set[str] = set()
    has_star_import = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and any(k in node.module for k in ("linalg", "scipy", "numpy", "torch", "jax"))
        ):
            for alias in node.names:
                if alias.name == "*":
                    has_star_import = True
                else:
                    imported_bare.add(alias.asname or alias.name)

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def _inspect_scope(stmts: list[ast.stmt], symbol: str) -> None:
        deps = _build_assign_deps(stmts)
        for node in _iter_scope_nodes(stmts):
            if not isinstance(node, _TRY_TYPES):
                continue
            try_solves: list[tuple[ast.Call, ast.AST, ast.AST, str]] = []
            try_invs: list[tuple[ast.Call, ast.AST, str]] = []
            for sub, tag in _iter_block_calls_with_targets(node.body):
                if _is_linalg_call(sub, _DIRECT_SOLVERS, imported_bare, has_star_import):
                    a, b = _extract_ab(sub)
                    if a is not None and b is not None:
                        try_solves.append((sub, a, b, tag))
                if _is_linalg_call(sub, _DIRECT_INVERSIONS, imported_bare, has_star_import):
                    a, _ = _extract_ab(sub)
                    if a is not None:
                        try_invs.append((sub, a, tag))

            if not try_solves and not try_invs:
                continue

            for handler in node.handlers:
                hkind = _handler_kind(handler)
                if hkind is None:
                    continue
                for sub, exc_tag in _iter_block_calls_with_targets(handler.body):
                    if (
                        _is_linalg_call(sub, _FALLBACK_SOLVERS, imported_bare, has_star_import)
                        and try_solves
                    ):
                        a_exc, b_exc = _extract_ab(sub)
                        if a_exc is None or b_exc is None:
                            continue
                        b_exc_key = _expr_key(b_exc)
                        if not b_exc_key:
                            continue
                        matched_rhs = [
                            (c, a_t, b_t)
                            for (c, a_t, b_t, _tag) in try_solves
                            if _expr_key(b_t) == b_exc_key
                        ]
                        if matched_rhs and not any(
                            _is_related(a_t, a_exc, deps) for (_, a_t, _) in matched_rhs
                        ):
                            _, a_t, b_t = matched_rhs[0]
                            key = (sub.lineno, sub.col_offset)
                            if key not in seen:
                                seen.add(key)
                                findings.append(
                                    {
                                        "line": sub.lineno,
                                        "col": sub.col_offset,
                                        "symbol": symbol,
                                        "confidence": "high",
                                        "message": (
                                            f"Singular-matrix fallback lstsq({_expr_key(a_exc)}, {_expr_key(b_exc)}) "
                                            f"uses matrix `{_expr_key(a_exc)}` unrelated to try-block solve matrix "
                                            f"`{_expr_key(a_t)}` for the same RHS `{_expr_key(b_t)}`."
                                        ),
                                    }
                                )
                    if (
                        _is_linalg_call(sub, _FALLBACK_INVERSIONS, imported_bare, has_star_import)
                        and try_invs
                    ):
                        a_exc, _ = _extract_ab(sub)
                        if a_exc is None:
                            continue
                        candidate_invs = try_invs
                        if hkind == "broad":
                            if not exc_tag:
                                continue
                            candidate_invs = [rec for rec in try_invs if rec[2] == exc_tag]
                            if not candidate_invs:
                                continue
                        if not any(_is_related(a_t, a_exc, deps) for (_, a_t, _) in candidate_invs):
                            _, a_t, _ = candidate_invs[0]
                            key = (sub.lineno, sub.col_offset)
                            if key not in seen:
                                seen.add(key)
                                findings.append(
                                    {
                                        "line": sub.lineno,
                                        "col": sub.col_offset,
                                        "symbol": symbol,
                                        "confidence": "high",
                                        "message": (
                                            f"Singular-matrix fallback pinv({_expr_key(a_exc)}) uses matrix "
                                            f"`{_expr_key(a_exc)}` unrelated to try-block inv matrix `{_expr_key(a_t)}`."
                                        ),
                                    }
                                )

    _inspect_scope(tree.body, "<module>")
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _inspect_scope(node.body, node.name)

    return findings


SELF_TEST_POSITIVES = [
    """import numpy as np

class Estimator:
    def compute_weights(self, cov, returns, risk_aversion):
        A = risk_aversion * cov
        b = returns
        try:
            sol = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(self._cached_matrix, b, rcond=None)[0]
        return sol
""",
    """import scipy.linalg as la

def invert_hessian(H, prior_cov):
    try:
        H_inv = la.inv(H)
    except la.LinAlgError:
        H_inv = la.pinv(prior_cov)
    return H_inv
""",
]

SELF_TEST_NEGATIVES = [
    """import numpy as np

class Estimator:
    def compute_weights(self, cov, returns, risk_aversion):
        A = risk_aversion * cov
        b = returns
        try:
            sol = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
        return sol
""",
    """import numpy as np

def ridge_fallback(A, b):
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        A_reg = A + 1e-6 * np.eye(A.shape[0])
        return np.linalg.lstsq(A_reg, b, rcond=None)[0]
""",
    """import numpy as np

def normal_equations_fallback(X, y):
    try:
        return np.linalg.solve(X.T @ X, X.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(X, y, rcond=None)[0]
""",
    """import numpy as np

def svd_regularized_fallback(H):
    try:
        return np.linalg.inv(H)
    except np.linalg.LinAlgError:
        u, s, vt = np.linalg.svd(H)
        H_clean = u @ np.diag(np.maximum(s, 1e-8)) @ vt
        return np.linalg.pinv(H_clean)
""",
    """import numpy as np

def broad_except_unrelated_targets(H, X):
    try:
        h_inv = np.linalg.inv(H)
        if np.any(np.isnan(h_inv)):
            raise ValueError("bad")
        return h_inv
    except ValueError:
        alt_proj = np.linalg.pinv(X)
        return alt_proj
""",
]
