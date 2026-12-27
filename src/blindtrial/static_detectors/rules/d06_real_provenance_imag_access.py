"""Zero-token AST dataflow detector for reading .imag on real-projected variables."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID: str = "d06_real_provenance_imag_access"
TITLE: str = "Imaginary Component Read on Variable With Real-Only Provenance"
FAILURE_CLASS: str = "formula_or_lag"

_REAL_PRESERVING_OPS = frozenset(
    {
        "reshape",
        "view",
        "ravel",
        "flatten",
        "squeeze",
        "unsqueeze",
        "transpose",
        "swapaxes",
        "moveaxis",
        "permute",
        "copy",
        "clone",
        "detach",
        "contiguous",
        "median",
        "nanmedian",
        "mean",
        "nanmean",
        "sum",
        "nansum",
        "min",
        "max",
        "amin",
        "amax",
        "std",
        "var",
        "quantile",
        "percentile",
        "sort",
        "clip",
        "clamp",
        "abs",
        "fabs",
        "floor",
        "ceil",
        "round",
        "trunc",
        "sign",
        "all_gather",
        "pmean",
        "psum",
        "pmax",
        "pmin",
        "asarray",
        "array",
        "tensor",
        "as_tensor",
        "expand_dims",
        "broadcast_to",
        "broadcast_arrays",
        "stack",
        "concatenate",
        "concat",
        "vstack",
        "hstack",
        "atleast_1d",
        "atleast_2d",
        "take",
        "gather",
        "float",
        "int",
        "real",
    }
)
_TRY_TYPES: tuple[type[ast.AST], ...] = tuple(
    t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None
)
_MATCH_TYPE = getattr(ast, "Match", None)

_Guard = tuple[str, str]
_PathCond = frozenset[_Guard]


def _negate_guard(guard: _Guard) -> _Guard:
    pol, key = guard
    return ("neg" if pol == "pos" else "pos", key)


def _extract_conjunct_guards(test: ast.AST) -> frozenset[_Guard]:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        out: set[_Guard] = set()
        for v in test.values:
            out.update(_extract_conjunct_guards(v))
        return frozenset(out)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return frozenset({("neg", ast.dump(test.operand))})
    return frozenset({("pos", ast.dump(test))})


def _extract_negated_guards(test: ast.AST) -> frozenset[_Guard]:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return frozenset()
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return frozenset({("pos", ast.dump(test.operand))})
    return frozenset({("neg", ast.dump(test))})


def _block_always_exits(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        if isinstance(st, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
            return True
        if isinstance(st, ast.If) and st.orelse:
            if _block_always_exits(st.body) and _block_always_exits(st.orelse):
                return True
    return False


def _is_direct_real_proj(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == "real":
        return True
    if isinstance(node, ast.Call):
        fn = node.func
        name = (
            fn.id
            if isinstance(fn, ast.Name)
            else (fn.attr if isinstance(fn, ast.Attribute) else "")
        )
        if name == "real" and len(node.args) == 1:
            return True
    return False


def _expr_introduces_complex(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, complex):
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in (
            "imag",
            "complex64",
            "complex128",
            "cdouble",
            "cfloat",
        ):
            return True
        if isinstance(sub, ast.Name) and sub.id in (
            "complex",
            "complex64",
            "complex128",
            "cdouble",
            "cfloat",
        ):
            return True
        if isinstance(sub, ast.Call):
            fn = sub.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if name in ("complex", "imag", "complex64", "complex128", "cdouble", "cfloat"):
                return True
    return False


def _is_real_stripped(node: ast.AST, env: dict[str, set[_PathCond]]) -> bool:
    if _expr_introduces_complex(node):
        return False
    if _is_direct_real_proj(node):
        return True
    if isinstance(node, ast.Name):
        return node.id in env
    if isinstance(node, ast.Subscript):
        return _is_real_stripped(node.value, env)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_real_stripped(node.operand, env)
    if isinstance(node, ast.Call):
        fn = node.func
        fname = (
            fn.attr
            if isinstance(fn, ast.Attribute)
            else (fn.id if isinstance(fn, ast.Name) else "")
        )
        if fname == "where":
            if len(node.args) == 3:
                return _is_real_stripped(node.args[1], env) and _is_real_stripped(node.args[2], env)
            return False
        if isinstance(fn, ast.Attribute) and fn.attr in _REAL_PRESERVING_OPS:
            if _is_real_stripped(fn.value, env):
                return True
            if node.args and _is_real_stripped(node.args[0], env):
                return True
        elif isinstance(fn, ast.Name) and fn.id in _REAL_PRESERVING_OPS:
            if node.args and _is_real_stripped(node.args[0], env):
                return True
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)
    ):
        l_rs = _is_real_stripped(node.left, env)
        r_rs = _is_real_stripped(node.right, env)
        l_num = isinstance(node.left, ast.Constant) and isinstance(node.left.value, (int, float))
        r_num = isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float))
        if (l_rs and (r_rs or r_num)) or (r_rs and (l_rs or l_num)):
            return True
    return False


def _is_assertion_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Assert):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        fn = stmt.value.func
        name = (
            fn.id
            if isinstance(fn, ast.Name)
            else (fn.attr if isinstance(fn, ast.Attribute) else "")
        )
        if "assert" in name.lower():
            return True
    return False


def _find_imag_reads(node: ast.AST) -> list[tuple[str, int, int]]:
    reads: list[tuple[str, int, int]] = []
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Attribute)
            and sub.attr == "imag"
            and isinstance(sub.ctx, ast.Load)
            and isinstance(sub.value, ast.Name)
        ):
            reads.append((sub.value.id, sub.lineno, sub.col_offset))
        elif isinstance(sub, ast.Call):
            fn = sub.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if name == "imag" and len(sub.args) == 1 and isinstance(sub.args[0], ast.Name):
                reads.append((sub.args[0].id, sub.lineno, sub.col_offset))
    return reads


def _path_feasible(pcs: set[_PathCond], active_guards: frozenset[_Guard]) -> bool:
    for pc in pcs:
        if all(_negate_guard(g) not in active_guards for g in pc):
            return True
    return False


def _collect_modified_vars(stmts: list[ast.stmt]) -> set[str]:
    mods: set[str] = set()
    for st in stmts:
        for sub in ast.walk(st):
            if isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if isinstance(t, ast.Name):
                        mods.add(t.id)
                    elif (
                        isinstance(t, ast.Attribute)
                        and t.attr == "imag"
                        and isinstance(t.value, ast.Name)
                    ):
                        mods.add(t.value.id)
            elif isinstance(sub, ast.AugAssign):
                if isinstance(sub.target, ast.Name):
                    mods.add(sub.target.id)
                elif (
                    isinstance(sub.target, ast.Attribute)
                    and sub.target.attr == "imag"
                    and isinstance(sub.target.value, ast.Name)
                ):
                    mods.add(sub.target.value.id)
            elif (
                isinstance(sub, ast.AnnAssign)
                and sub.value is not None
                and isinstance(sub.target, ast.Name)
            ):
                mods.add(sub.target.id)
    return mods


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect reads of .imag / imag(v) where v was derived solely from .real on a reachable path."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []

    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        seen_locations: set[tuple[int, int, str]] = set()

        def scan_block(
            stmts: list[ast.stmt],
            env: dict[str, set[_PathCond]],
            active_guards: frozenset[_Guard],
        ) -> dict[str, set[_PathCond]]:
            cur_env: dict[str, set[_PathCond]] = {k: set(v) for k, v in env.items()}
            cur_guards = active_guards

            for st in stmts:
                if not _is_assertion_stmt(st):
                    if isinstance(st, (ast.If, ast.While)):
                        check_nodes: list[ast.AST] = [st.test]
                    elif isinstance(st, (ast.For, ast.AsyncFor)):
                        check_nodes = [st.iter]
                    elif isinstance(st, (ast.With, ast.AsyncWith)):
                        check_nodes = [item.context_expr for item in st.items]
                    elif isinstance(st, _TRY_TYPES):
                        check_nodes = []
                    elif _MATCH_TYPE is not None and isinstance(st, _MATCH_TYPE):
                        check_nodes = [st.subject]
                    elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        check_nodes = []
                    else:
                        check_nodes = [st]

                    for cn in check_nodes:
                        for vname, ln, col in _find_imag_reads(cn):
                            if vname in cur_env and _path_feasible(cur_env[vname], cur_guards):
                                key = (ln, col, vname)
                                if key not in seen_locations:
                                    seen_locations.add(key)
                                    findings.append(
                                        {
                                            "line": ln,
                                            "col": col,
                                            "symbol": func.name,
                                            "confidence": "high",
                                            "message": (
                                                f"Imaginary part accessed on '{vname}', which was "
                                                "derived purely from a '.real' projection on a "
                                                "reachable control path (silently forcing imag == 0)."
                                            ),
                                        }
                                    )

                if isinstance(st, ast.Assign):
                    rs = _is_real_stripped(st.value, cur_env)
                    for target in st.targets:
                        if isinstance(target, ast.Name):
                            if rs:
                                cur_env[target.id] = {cur_guards}
                            else:
                                cur_env.pop(target.id, None)
                        elif (
                            isinstance(target, ast.Attribute)
                            and target.attr == "imag"
                            and isinstance(target.value, ast.Name)
                        ):
                            cur_env.pop(target.value.id, None)
                elif isinstance(st, ast.AugAssign):
                    if isinstance(st.target, ast.Name):
                        if not _is_real_stripped(st.value, cur_env) and not (
                            isinstance(st.value, ast.Constant)
                            and isinstance(st.value.value, (int, float))
                        ):
                            cur_env.pop(st.target.id, None)
                    elif (
                        isinstance(st.target, ast.Attribute)
                        and st.target.attr == "imag"
                        and isinstance(st.target.value, ast.Name)
                    ):
                        cur_env.pop(st.target.value.id, None)
                elif (
                    isinstance(st, ast.AnnAssign)
                    and isinstance(st.target, ast.Name)
                    and st.value is not None
                ):
                    if _is_real_stripped(st.value, cur_env):
                        cur_env[st.target.id] = {cur_guards}
                    else:
                        cur_env.pop(st.target.id, None)
                elif isinstance(st, ast.If):
                    g_pos = _extract_conjunct_guards(st.test)
                    g_neg = _extract_negated_guards(st.test)
                    env_then = scan_block(st.body, cur_env, cur_guards | g_pos)
                    then_exits = _block_always_exits(st.body)
                    env_else = (
                        scan_block(st.orelse, cur_env, cur_guards | g_neg)
                        if st.orelse
                        else {k: {pc | g_neg for pc in v} for k, v in cur_env.items()}
                    )
                    else_exits = bool(st.orelse) and _block_always_exits(st.orelse)
                    if then_exits and else_exits:
                        cur_env = {}
                    elif then_exits:
                        cur_env = env_else
                        cur_guards = cur_guards | g_neg
                    elif else_exits:
                        cur_env = env_then
                        cur_guards = cur_guards | g_pos
                    else:
                        merged: dict[str, set[_PathCond]] = {}
                        for k in set(env_then) | set(env_else):
                            pcs: set[_PathCond] = set()
                            if k in env_then and k in env_else:
                                pcs |= env_then[k] | env_else[k]
                            elif k in env_then:
                                pcs |= {pc | g_pos for pc in env_then[k]}
                            else:
                                pcs |= {pc | g_neg for pc in env_else[k]}
                            if pcs:
                                merged[k] = pcs
                        cur_env = merged
                elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                    env_after_loop = scan_block(st.body, cur_env, cur_guards)
                    for mv in _collect_modified_vars(st.body):
                        if mv not in env_after_loop:
                            cur_env.pop(mv, None)
                    if st.orelse:
                        scan_block(st.orelse, cur_env, cur_guards)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    cur_env = scan_block(st.body, cur_env, cur_guards)
                elif isinstance(st, _TRY_TYPES):
                    scan_block(getattr(st, "body", []), cur_env, cur_guards)
                    for h in getattr(st, "handlers", []):
                        scan_block(h.body, cur_env, cur_guards)
                    if getattr(st, "orelse", []):
                        scan_block(getattr(st, "orelse", []), cur_env, cur_guards)
                    if getattr(st, "finalbody", []):
                        scan_block(getattr(st, "finalbody", []), cur_env, cur_guards)
                elif _MATCH_TYPE is not None and isinstance(st, _MATCH_TYPE):
                    for case in st.cases:
                        scan_block(case.body, cur_env, cur_guards)

            return cur_env

        scan_block(func.body, {}, frozenset())

    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def clip_complex_energies(local_vals, mean_vals, use_median, complex_output):
    if use_median:
        gathered = all_gather(local_vals).real
        center = jnp.median(gathered.reshape([-1]), axis=0)
    else:
        center = mean_vals
    if complex_output:
        return clip_tv(local_vals.real, center.real) + 1j * clip_tv(local_vals.imag, center.imag)
    return clip_tv(local_vals, center)
""",
    """
def extract_phase_deviation(psi):
    proj = np.real(psi)
    avg = np.mean(proj, axis=0)
    return np.imag(avg)
""",
    """
def normalize_spectrum(z):
    r = z.real * 2.0
    return r.real + 1j * r.imag
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def clip_complex_energies_fixed(local_vals, mean_vals, use_median, complex_output):
    if use_median:
        gathered = all_gather(local_vals)
        if complex_output:
            center = jnp.median(gathered.real, axis=0) + 1j * jnp.median(gathered.imag, axis=0)
        else:
            center = jnp.median(gathered.real, axis=0)
    else:
        center = mean_vals
    if complex_output:
        return clip_tv(local_vals.real, center.real) + 1j * clip_tv(local_vals.imag, center.imag)
    return clip_tv(local_vals, center)
""",
    """
def guarded_real_then_complex(x, y, is_complex):
    center = x.real
    if is_complex:
        center = center + 1j * y
    if is_complex:
        return center.imag
    return center
""",
    """
def mutually_exclusive_branches(z, real_only):
    if real_only:
        val = z.real
    else:
        val = z
    if not real_only:
        return val.imag
    return val
""",
    """
def test_real_has_zero_imag(z):
    r = np.real(z)
    assert np.all(r.imag == 0)
    np.testing.assert_allclose(r.imag, 0.0)
""",
    """
def early_return_and_inplace_imag(z, real_only):
    val = z
    if real_only:
        val = z.real
        return val
    c = np.asarray(z.real, dtype=np.complex128)
    c.imag = z.imag
    r = z.real.copy()
    r += 1j * z.imag
    return val.imag + c.imag + r.imag
""",
]
