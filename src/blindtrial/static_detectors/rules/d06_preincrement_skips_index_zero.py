"""Zero-token AST detector for loop pre-increment skipping index 0."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID: str = "d06_preincrement_skips_index_zero"
TITLE: str = "Loop Counter Initialized at 0 and Pre-Incremented Before First Array Indexing"
FAILURE_CLASS: str = "formula_or_lag"


def _is_zero_int(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == 0


def _is_one_int(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == 1


def _is_var_inc_one(stmt: ast.stmt, var_name: str) -> bool:
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
        return (
            stmt.target.id == var_name and isinstance(stmt.op, ast.Add) and _is_one_int(stmt.value)
        )
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == var_name
        and isinstance(stmt.value, ast.BinOp)
        and isinstance(stmt.value.op, ast.Add)
    ):
        left, right = stmt.value.left, stmt.value.right
        if isinstance(left, ast.Name) and left.id == var_name and _is_one_int(right):
            return True
        if isinstance(right, ast.Name) and right.id == var_name and _is_one_int(left):
            return True
    return False


def _extract_jax_at_inc_slot(stmt: ast.stmt, carry: str) -> int | None:
    """Match `carry = carry.at[k].set(carry[k] + 1)` and return slot k."""
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == carry
    ):
        return None
    call = stmt.value
    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "set"
        and len(call.args) == 1
    ):
        return None
    at_sub = call.func.value
    if not (
        isinstance(at_sub, ast.Subscript)
        and isinstance(at_sub.value, ast.Attribute)
        and at_sub.value.attr == "at"
        and isinstance(at_sub.value.value, ast.Name)
        and at_sub.value.value.id == carry
        and isinstance(at_sub.slice, ast.Constant)
        and type(at_sub.slice.value) is int
    ):
        return None
    slot = at_sub.slice.value
    arg = call.args[0]
    if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add):
        for s_side, c_side in ((arg.left, arg.right), (arg.right, arg.left)):
            if _is_one_int(c_side) and isinstance(s_side, ast.Subscript):
                if (
                    isinstance(s_side.value, ast.Name)
                    and s_side.value.id == carry
                    and isinstance(s_side.slice, ast.Constant)
                    and s_side.slice.value == slot
                ):
                    return slot
    return None


def _init_slot_is_zero(expr: ast.AST, slot: int) -> bool:
    seq: list[ast.expr] | None = None
    if isinstance(expr, (ast.List, ast.Tuple)):
        seq = expr.elts
    elif isinstance(expr, ast.Call):
        fn = expr.func
        name = (
            fn.id
            if isinstance(fn, ast.Name)
            else (fn.attr if isinstance(fn, ast.Attribute) else "")
        )
        if (
            name in ("array", "asarray", "tensor")
            and expr.args
            and isinstance(expr.args[0], (ast.List, ast.Tuple))
        ):
            seq = expr.args[0].elts
    if seq is not None and 0 <= slot < len(seq):
        return _is_zero_int(seq[slot])
    return False


def _slice_has_zero_or_var(sl: ast.AST, var_name: str | None) -> bool:
    if _is_zero_int(sl):
        return True
    if var_name is not None and isinstance(sl, ast.Name) and sl.id == var_name:
        return True
    if isinstance(sl, ast.Tuple) and sl.elts:
        return _slice_has_zero_or_var(sl.elts[0], var_name)
    return False


def _arr_indexed_with_zero_or_var(
    stmts: list[ast.stmt], arr_name: str, var_name: str | None
) -> bool:
    for st in stmts:
        for sub in ast.walk(st):
            if (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == arr_name
            ):
                if _slice_has_zero_or_var(sub.slice, var_name):
                    return True
    return False


def _slice_has_minus_offset(sl: ast.AST) -> bool:
    if isinstance(sl, ast.BinOp) and isinstance(sl.op, ast.Sub):
        return True
    if isinstance(sl, ast.Tuple):
        return any(_slice_has_minus_offset(e) for e in sl.elts)
    return False


def _has_minus_offset_index(stmts: list[ast.stmt], arr_name: str) -> bool:
    for st in stmts:
        for sub in ast.walk(st):
            if (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == arr_name
            ):
                if _slice_has_minus_offset(sub.slice):
                    return True
    return False


def _cond_indexes_arr_with_slot(cond_fn: ast.FunctionDef, arr_name: str, slot: int) -> bool:
    if len(cond_fn.args.args) != 1:
        return False
    c_carry = cond_fn.args.args[0].arg
    for sub in ast.walk(cond_fn):
        if (
            isinstance(sub, ast.Subscript)
            and isinstance(sub.value, ast.Name)
            and sub.value.id == arr_name
            and isinstance(sub.slice, ast.Subscript)
            and isinstance(sub.slice.value, ast.Name)
            and sub.slice.value.id == c_carry
            and isinstance(sub.slice.slice, ast.Constant)
            and type(sub.slice.slice.value) is int
            and sub.slice.slice.value == slot
        ):
            return True
    return False


def _assigned_vars_in(node: ast.AST) -> set[str]:
    out: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assign):
            for t in sub.targets:
                if isinstance(t, ast.Name):
                    out.add(t.id)
        elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
            out.add(sub.target.id)
        elif (
            isinstance(sub, ast.AnnAssign)
            and sub.value is not None
            and isinstance(sub.target, ast.Name)
        ):
            out.add(sub.target.id)
    return out


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect Python while loops and jax.lax.while_loop bodies that pre-increment a 0-based index."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []

    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        nested_fns: dict[str, ast.FunctionDef] = {}
        init_assigns: dict[str, ast.expr] = {}
        for st in func.body:
            if isinstance(st, ast.FunctionDef):
                nested_fns[st.name] = st
            elif (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
            ):
                init_assigns[st.targets[0].id] = st.value

        # Case A: jax.lax.while_loop(cond, body, init_val)
        for node in ast.walk(func):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if name != "while_loop" or len(node.args) < 3:
                continue
            cond_arg, body_arg, init_arg = node.args[0], node.args[1], node.args[2]
            if not (isinstance(body_arg, ast.Name) and body_arg.id in nested_fns):
                continue
            bfn = nested_fns[body_arg.id]
            if len(bfn.args.args) != 1:
                continue
            cfn = nested_fns.get(cond_arg.id) if isinstance(cond_arg, ast.Name) else None
            carry = bfn.args.args[0].arg
            init_expr = (
                init_assigns.get(init_arg.id, init_arg)
                if isinstance(init_arg, ast.Name)
                else init_arg
            )

            inc_slot: int | None = None
            inc_lineno = 0
            inc_col = 0
            read_slots_before_inc: set[int] = set()
            for bst in bfn.body:
                if inc_slot is None:
                    slot = _extract_jax_at_inc_slot(bst, carry)
                    if slot is not None:
                        inc_slot = slot
                        inc_lineno = bst.lineno
                        inc_col = bst.col_offset
                        continue
                    for sub in ast.walk(bst):
                        if (
                            isinstance(sub, ast.Subscript)
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id == carry
                            and isinstance(sub.slice, ast.Constant)
                            and type(sub.slice.value) is int
                        ):
                            read_slots_before_inc.add(sub.slice.value)
                else:
                    if inc_slot in read_slots_before_inc or not _init_slot_is_zero(
                        init_expr, inc_slot
                    ):
                        break
                    for sub in ast.walk(bst):
                        if (
                            isinstance(sub, ast.Subscript)
                            and isinstance(sub.ctx, ast.Load)
                            and isinstance(sub.value, ast.Name)
                            and sub.value.id != carry
                            and isinstance(sub.slice, ast.Subscript)
                            and isinstance(sub.slice.value, ast.Name)
                            and sub.slice.value.id == carry
                            and isinstance(sub.slice.slice, ast.Constant)
                            and type(sub.slice.slice.value) is int
                            and sub.slice.slice.value == inc_slot
                        ):
                            arr_name = sub.value.id
                            pre_stmts = [
                                s
                                for s in func.body
                                if getattr(s, "lineno", 0) < node.lineno and s is not bfn
                            ]
                            if (
                                not _arr_indexed_with_zero_or_var(pre_stmts, arr_name, None)
                                and not _has_minus_offset_index(bfn.body, arr_name)
                                and not (
                                    cfn is not None
                                    and _cond_indexes_arr_with_slot(cfn, arr_name, inc_slot)
                                )
                            ):
                                findings.append(
                                    {
                                        "line": inc_lineno,
                                        "col": inc_col,
                                        "symbol": func.name,
                                        "confidence": "high",
                                        "message": (
                                            f"while_loop carry '{carry}[{inc_slot}]' is initialized to 0 "
                                            f"and pre-incremented before indexing '{arr_name}[{carry}[{inc_slot}]]'; "
                                            "index 0 is silently never inspected."
                                        ),
                                    }
                                )
                                break
                    else:
                        continue
                    break

        # Case B: Python `i = 0; while ...: i += 1; ... arr[i]`
        for idx_s, st in enumerate(func.body):
            if not isinstance(st, ast.While) or idx_s == 0 or not st.body:
                continue
            zero_vars: set[str] = set()
            for pre in func.body[:idx_s]:
                if (
                    isinstance(pre, ast.Assign)
                    and len(pre.targets) == 1
                    and isinstance(pre.targets[0], ast.Name)
                ):
                    if _is_zero_int(pre.value):
                        zero_vars.add(pre.targets[0].id)
                    else:
                        zero_vars.discard(pre.targets[0].id)
                elif isinstance(
                    pre,
                    (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try),
                ):
                    zero_vars -= _assigned_vars_in(pre)
            if not zero_vars:
                continue

            first = st.body[0]
            inc_var: str | None = None
            for zv in zero_vars:
                if _is_var_inc_one(first, zv):
                    inc_var = zv
                    break
            if inc_var is None:
                continue

            if any(
                isinstance(tn, ast.Subscript)
                and isinstance(tn.slice, ast.Name)
                and tn.slice.id == inc_var
                for tn in ast.walk(st.test)
            ):
                continue

            for bst in st.body[1:]:
                for sub in ast.walk(bst):
                    if (
                        isinstance(sub, ast.Subscript)
                        and isinstance(sub.ctx, ast.Load)
                        and isinstance(sub.value, ast.Name)
                        and isinstance(sub.slice, ast.Name)
                        and sub.slice.id == inc_var
                    ):
                        arr_name = sub.value.id
                        if not _arr_indexed_with_zero_or_var(
                            func.body[:idx_s], arr_name, inc_var
                        ) and not _has_minus_offset_index(st.body[1:], arr_name):
                            findings.append(
                                {
                                    "line": first.lineno,
                                    "col": first.col_offset,
                                    "symbol": func.name,
                                    "confidence": "high",
                                    "message": (
                                        f"Loop counter '{inc_var}' is initialized to 0 and "
                                        f"pre-incremented before indexing '{arr_name}[{inc_var}]'; "
                                        "index 0 is silently skipped."
                                    ),
                                }
                            )
                            break
                else:
                    continue
                break

    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def find_free_slot(perm_entities):
    init_val = jnp.array([0, 0])

    def cond(val):
        return jnp.logical_and(val[0] < 7, val[1] == 0)

    def body(val):
        val = val.at[0].set(val[0] + 1)
        free = perm_entities[val[0]] == 0
        val = val.at[1].set(free)
        return val

    return jax.lax.while_loop(cond, body, init_val)
""",
    """
def search_first_active(flags):
    i = 0
    found = -1
    while i < len(flags) - 1 and found == -1:
        i += 1
        if flags[i] > 0:
            found = i
    return found
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def find_free_slot_fixed_init(perm_entities):
    init_val = jnp.array([-1, 0])

    def cond(val):
        return jnp.logical_and(val[0] < 7, val[1] == 0)

    def body(val):
        val = val.at[0].set(val[0] + 1)
        free = perm_entities[val[0]] == 0
        val = val.at[1].set(free)
        return val

    return jax.lax.while_loop(cond, body, init_val)
""",
    """
def find_free_slot_post_inc(perm_entities):
    init_val = jnp.array([0, 0])

    def cond(val):
        return jnp.logical_and(val[0] < 8, val[1] == 0)

    def body(val):
        free = perm_entities[val[0]] == 0
        val = val.at[1].set(free)
        val = val.at[0].set(val[0] + 1)
        return val

    return jax.lax.while_loop(cond, body, init_val)
""",
    """
def running_max_with_seed(arr):
    best = arr[0]
    i = 0
    while i < len(arr) - 1:
        i += 1
        if arr[i] > best:
            best = arr[i]
    return best
""",
    """
def check_monotone_diffs(xs):
    i = 0
    while i < len(xs) - 1:
        i += 1
        if xs[i] < xs[i - 1]:
            return False
    return True
""",
    """
def integrate_trajectory(x0, n_steps):
    history = np.zeros(n_steps + 1)
    state = x0
    t = 0
    while t < n_steps:
        t += 1
        state = state + 1.0
        history[t] = state
    return history
""",
]
