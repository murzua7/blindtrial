"""Zero-token AST detector for broken manual Python slice bound normalization."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID: str = "d06_slice_bound_normalization"
TITLE: str = (
    "Broken Manual Python Slice Bound Normalization (Negative-Step Stop or Unclamped Shift)"
)
FAILURE_CLASS: str = "formula_or_lag"


def _is_const_int(node: ast.AST, target: int) -> bool:
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value == target:
        return True
    if target < 0 and isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return (
            isinstance(node.operand, ast.Constant)
            and type(node.operand.value) is int
            and node.operand.value == -target
        )
    return False


def _walk_without_nested(node: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(ast.iter_child_nodes(node))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        out.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _none_check_var(test: ast.AST) -> tuple[str, bool] | None:
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op, comp = test.ops[0], test.comparators[0]
        if isinstance(comp, ast.Constant) and comp.value is None:
            is_not = isinstance(op, ast.IsNot)
            if not (is_not or isinstance(op, ast.Is)):
                return None
            if isinstance(test.left, ast.Name):
                return (test.left.id, is_not)
            if isinstance(test.left, ast.Attribute) and test.left.attr in ("start", "stop", "step"):
                return (test.left.attr, is_not)
    return None


def _is_step_expr(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and "step" in node.id.lower()) or (
        isinstance(node, ast.Attribute) and node.attr == "step"
    )


def _step_sign_test(test: ast.AST) -> str | None:
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        left, op, right = test.left, test.ops[0], test.comparators[0]
        if _is_step_expr(left) and _is_const_int(right, 0):
            if isinstance(op, ast.Lt):
                return "neg"
            if isinstance(op, (ast.Gt, ast.GtE)):
                return "pos"
        if _is_const_int(left, 0) and _is_step_expr(right):
            if isinstance(op, ast.Gt):
                return "neg"
            if isinstance(op, (ast.Lt, ast.LtE)):
                return "pos"
    return None


def _slice_function_context(nodes: list[ast.AST]) -> tuple[bool, set[str]]:
    attrs: set[str] = set()
    slice_stop_args: set[str] = set()
    has_slice_ctor = False
    for node in nodes:
        if isinstance(node, ast.Attribute) and node.attr in ("start", "stop", "step"):
            attrs.add(node.attr)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "slice"
        ):
            has_slice_ctor = True
            if len(node.args) >= 2:
                for sub in ast.walk(node.args[1]):
                    if isinstance(sub, ast.Name):
                        slice_stop_args.add(sub.id)
    return (len(attrs) >= 2) or (len(attrs) >= 1 and has_slice_ctor), slice_stop_args


def _uses_indices_method(nodes: list[ast.AST]) -> bool:
    for node in nodes:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "indices"
        ):
            return True
    return False


def _stop_converted_to_none(nodes: list[ast.AST], stop_var: str, after_lineno: int) -> bool:
    for node in nodes:
        ln = getattr(node, "lineno", 0)
        if ln <= after_lineno:
            continue
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            if node.targets[0].id == stop_var:
                if isinstance(node.value, ast.Constant) and node.value.value is None:
                    return True
                if isinstance(node.value, ast.IfExp) and (
                    (isinstance(node.value.body, ast.Constant) and node.value.body.value is None)
                    or (
                        isinstance(node.value.orelse, ast.Constant)
                        and node.value.orelse.value is None
                    )
                ):
                    return True
    return False


def _find_stop_defaults(
    stmts: list[ast.stmt], stop_names: set[str]
) -> list[tuple[int, int, int, str]]:
    found: list[tuple[int, int, int, str]] = []
    for st in stmts:
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
        ):
            tname = st.targets[0].id
            if tname in stop_names or "stop" in tname.lower():
                if isinstance(st.value, ast.IfExp):
                    chk = _none_check_var(st.value.test)
                    if chk is not None:
                        _, is_not_none = chk
                        default_expr = st.value.orelse if is_not_none else st.value.body
                        if _is_const_int(default_expr, 0):
                            found.append((st.lineno, st.col_offset, 0, tname))
                        elif _is_const_int(default_expr, -1):
                            found.append((st.lineno, st.col_offset, -1, tname))
        elif isinstance(st, ast.If):
            chk = _none_check_var(st.test)
            if chk is not None:
                vname, is_not_none = chk
                if vname in stop_names or "stop" in vname.lower():
                    branch = st.orelse if is_not_none else st.body
                    for b in branch:
                        if (
                            isinstance(b, ast.Assign)
                            and len(b.targets) == 1
                            and isinstance(b.targets[0], ast.Name)
                            and (b.targets[0].id in stop_names or "stop" in b.targets[0].id.lower())
                        ):
                            tname = b.targets[0].id
                            if _is_const_int(b.value, 0):
                                found.append((b.lineno, b.col_offset, 0, tname))
                            elif _is_const_int(b.value, -1):
                                found.append((b.lineno, b.col_offset, -1, tname))
    return found


def _test_already_lower_bounds(test: ast.AST, var_name: str) -> bool:
    for node in ast.walk(test):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            op, left, right = node.ops[0], node.left, node.comparators[0]
            if (
                isinstance(left, ast.Name)
                and left.id == var_name
                and isinstance(op, (ast.Gt, ast.GtE))
            ):
                if isinstance(right, ast.UnaryOp) and isinstance(right.op, ast.USub):
                    return True
            if (
                isinstance(right, ast.Name)
                and right.id == var_name
                and isinstance(op, (ast.Lt, ast.LtE))
            ):
                if isinstance(left, ast.UnaryOp) and isinstance(left.op, ast.USub):
                    return True
    return False


def _extract_neg_shift(stmt: ast.If) -> tuple[str, int, int] | None:
    lt0_vars: set[str] = set()
    for node in ast.walk(stmt.test):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            op, left, right = node.ops[0], node.left, node.comparators[0]
            if isinstance(op, ast.Lt) and isinstance(left, ast.Name) and _is_const_int(right, 0):
                lt0_vars.add(left.id)
            elif isinstance(op, ast.Gt) and _is_const_int(left, 0) and isinstance(right, ast.Name):
                lt0_vars.add(right.id)
    if not lt0_vars:
        return None

    for b in stmt.body:
        if isinstance(b, ast.Assign) and len(b.targets) == 1 and isinstance(b.targets[0], ast.Name):
            v = b.targets[0].id
            if (
                v in lt0_vars
                and not _test_already_lower_bounds(stmt.test, v)
                and isinstance(b.value, ast.BinOp)
                and isinstance(b.value.op, ast.Add)
            ):
                if any(
                    isinstance(side, ast.Name) and side.id == v
                    for side in (b.value.left, b.value.right)
                ):
                    return (v, b.lineno, b.col_offset)
        elif (
            isinstance(b, ast.AugAssign)
            and isinstance(b.target, ast.Name)
            and isinstance(b.op, ast.Add)
        ):
            if b.target.id in lt0_vars and not _test_already_lower_bounds(stmt.test, b.target.id):
                return (b.target.id, b.lineno, b.col_offset)
    return None


def _is_lower_clamped(nodes: list[ast.AST], var_name: str, shift_lineno: int) -> bool:
    for node in nodes:
        ln = getattr(node, "lineno", 0)
        if ln < shift_lineno:
            continue
        if isinstance(node, ast.Call):
            fname = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            )
            if fname in ("max", "maximum", "clip", "clamp"):
                if any(isinstance(sub, ast.Name) and sub.id == var_name for sub in ast.walk(node)):
                    return True
        if (
            ln > shift_lineno
            and isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and len(node.comparators) == 1
        ):
            op, left, right = node.ops[0], node.left, node.comparators[0]
            if (
                isinstance(left, ast.Name)
                and left.id == var_name
                and isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
            ):
                if _is_const_int(right, 0) or _is_const_int(right, -1):
                    return True
            if (
                isinstance(right, ast.Name)
                and right.id == var_name
                and isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE))
            ):
                if _is_const_int(left, 0) or _is_const_int(left, -1):
                    return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect negative-step stop=0/-1 defaults and unclamped negative bound shifts in slice normalizers."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen_locs: set[tuple[int, int]] = set()

    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        fn_nodes = _walk_without_nested(func)
        is_slice_fn, slice_stop_args = _slice_function_context(fn_nodes)
        if not is_slice_fn or _uses_indices_method(fn_nodes):
            continue

        bound_vars: set[str] = set()
        stop_vars: set[str] = {"stop"}
        for node in fn_nodes:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and isinstance(node.value, ast.Attribute)
                        and node.value.attr in ("start", "stop")
                    ):
                        bound_vars.add(target.id)
                        if node.value.attr == "stop":
                            stop_vars.add(target.id)
                    elif (
                        isinstance(target, ast.Tuple)
                        and isinstance(node.value, ast.Tuple)
                        and len(target.elts) == len(node.value.elts)
                    ):
                        for te, ve in zip(target.elts, node.value.elts, strict=False):
                            if (
                                isinstance(te, ast.Name)
                                and isinstance(ve, ast.Attribute)
                                and ve.attr in ("start", "stop")
                            ):
                                bound_vars.add(te.id)
                                if ve.attr == "stop":
                                    stop_vars.add(te.id)

        # Pattern A: negative-step slice sets default stop to 0 (drops index 0) or -1 into slice()
        for node in fn_nodes:
            if not isinstance(node, ast.If):
                continue
            sign = _step_sign_test(node.test)
            neg_branch: list[ast.stmt] | None = None
            if sign == "neg":
                neg_branch = node.body
            elif sign == "pos" and node.orelse:
                if not (len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)):
                    neg_branch = node.orelse
            if neg_branch is None:
                continue
            for ln, col, dval, tname in _find_stop_defaults(neg_branch, stop_vars):
                loc = (ln, col)
                if loc in seen_locs:
                    continue
                if dval == 0:
                    seen_locs.add(loc)
                    findings.append(
                        {
                            "line": ln,
                            "col": col,
                            "symbol": func.name,
                            "confidence": "high",
                            "message": (
                                "Negative-step slice normalization defaults open-ended 'stop' to 0; "
                                "because slice stop is exclusive, this silently drops index 0. "
                                "Leave stop=None for slice(...) or use slice.indices(length)."
                            ),
                        }
                    )
                elif (
                    dval == -1
                    and tname in slice_stop_args
                    and not _stop_converted_to_none(fn_nodes, tname, ln)
                ):
                    seen_locs.add(loc)
                    findings.append(
                        {
                            "line": ln,
                            "col": col,
                            "symbol": func.name,
                            "confidence": "high",
                            "message": (
                                "Negative-step slice normalization defaults open-ended 'stop' to -1 "
                                "before constructing slice(...); Python interprets stop=-1 as the "
                                "last element rather than past index 0."
                            ),
                        }
                    )

        # Pattern B: negative slice bound shifted by length without lower clamping
        if bound_vars:
            for node in fn_nodes:
                if not isinstance(node, ast.If):
                    continue
                res = _extract_neg_shift(node)
                if res is None:
                    continue
                vname, ln, col = res
                loc = (ln, col)
                if (
                    loc not in seen_locs
                    and vname in bound_vars
                    and not _is_lower_clamped(fn_nodes, vname, ln)
                ):
                    seen_locs.add(loc)
                    findings.append(
                        {
                            "line": ln,
                            "col": col,
                            "symbol": func.name,
                            "confidence": "high",
                            "message": (
                                f"Negative slice bound '{vname}' is shifted by axis length without "
                                "lower-bound clamping; out-of-range negative indices (< -length) "
                                "remain negative and violate slice.indices(length) semantics."
                            ),
                        }
                    )

    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def normalize_slice(s, length):
    step = s.step if s.step is not None else 1
    if step > 0:
        start = s.start if s.start is not None else 0
        stop = s.stop if s.stop is not None else length
    elif step < 0:
        start = s.start if s.start is not None else length - 1
        stop = s.stop if s.stop is not None else 0
    return slice(start, stop, step)
""",
    """
def fill_bounds(slicer, n):
    start, stop, step = slicer.start, slicer.stop, slicer.step
    if step is None:
        step = 1
    if start is not None and start < 0:
        start = n + start
    if stop is not None and stop < 0:
        stop = n + stop
    if step > 0:
        start = 0 if start is None else start
        stop = n if stop is None else min(stop, n)
    else:
        start = n - 1 if start is None else min(start, n - 1)
    return slice(start, stop, step)
""",
    """
def reverse_slice_bug(s, n):
    step = s.step or 1
    if step < 0:
        start = n - 1 if s.start is None else s.start
        stop = -1 if s.stop is None else s.stop
        return slice(start, stop, step)
    return s
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def normalize_slice_fixed(s, length):
    step = s.step if s.step is not None else 1
    if step > 0:
        start = s.start if s.start is not None else 0
        stop = s.stop if s.stop is not None else length
    elif step < 0:
        start = s.start if s.start is not None else length - 1
        stop = s.stop
    return slice(start, stop, step)
""",
    """
def fill_bounds_clamped(slicer, n):
    start, stop, step = slicer.start, slicer.stop, slicer.step
    if step is None:
        step = 1
    if start is not None and start < 0:
        start = max(0, n + start)
    if stop is not None and stop < 0:
        stop = n + stop
        if stop < -1:
            stop = -1
    return slice(start, stop, step)
""",
    """
def slice_length_only(slicer):
    start, stop, step = slicer.start, slicer.stop, slicer.step
    if step < 0 and stop is None:
        stop = -1
    return max(0, (stop - start + step + (1 if step < 0 else -1)) // step)
""",
    """
def normalize_via_indices(slicer, n):
    start, stop, step = slicer.indices(n)
    if step < 0 and stop == -1:
        stop = None
    return slice(start, stop, step)
""",
    """
def range_or_gte_clamped(slicer, n):
    if isinstance(slicer, int):
        return slice(slicer, slicer + 1, 1)
    start, stop, step = slicer.start, slicer.stop, slicer.step
    if start is not None and start < 0:
        start += n
        start = start if start >= 0 else 0
    if step is not None and step < 0:
        stop = -1 if stop is None else stop
        return list(range(start, stop, step))
    return list(range(start, stop, step or 1))
""",
]
