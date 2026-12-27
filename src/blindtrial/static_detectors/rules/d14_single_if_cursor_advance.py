"""Static AST detector for single-step `if` cursor advances inside loops."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d14_single_if_cursor_advance"
TITLE = "Single-Step `if` Cursor Advance Instead of `while` Over Monotone Intervals"
FAILURE_CLASS = "identity_violation"


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _load_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _store_names(node: ast.AST) -> set[str]:
    return {
        n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def _is_int_one(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and not isinstance(node.value, bool) and node.value == 1


def _unit_step_var(stmt: ast.stmt) -> tuple[str, int] | None:
    """Return (var_name, +1 or -1) if stmt is `idx += 1` / `idx = idx + 1` (or -1)."""
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
        if _is_int_one(stmt.value):
            if isinstance(stmt.op, ast.Add):
                return stmt.target.id, 1
            if isinstance(stmt.op, ast.Sub):
                return stmt.target.id, -1
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.BinOp)
    ):
        t = stmt.targets[0].id
        val = stmt.value
        if isinstance(val.op, ast.Add):
            if isinstance(val.left, ast.Name) and val.left.id == t and _is_int_one(val.right):
                return t, 1
            if isinstance(val.right, ast.Name) and val.right.id == t and _is_int_one(val.left):
                return t, 1
        if isinstance(val.op, ast.Sub):
            if isinstance(val.left, ast.Name) and val.left.id == t and _is_int_one(val.right):
                return t, -1
    return None


def _extract_loop_vars(for_node: ast.For) -> tuple[str | None, set[str]]:
    """Return (query_var, excluded_counter_vars) for `for x in seq` or `enumerate`."""
    if isinstance(for_node.target, ast.Name):
        return for_node.target.id, set()
    if (
        isinstance(for_node.target, ast.Tuple)
        and len(for_node.target.elts) == 2
        and isinstance(for_node.iter, ast.Call)
        and _call_name(for_node.iter.func) == "enumerate"
        and isinstance(for_node.target.elts[0], ast.Name)
        and isinstance(for_node.target.elts[1], ast.Name)
    ):
        return for_node.target.elts[1].id, {for_node.target.elts[0].id}
    return None, set()


def _extract_bound_cmps(test: ast.expr, query_var: str) -> list[tuple[ast.expr, int]]:
    """Return all `(bound_expr, +1/-1)` comparisons of `query_var` in `test` (including `and` guards)."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        out: list[tuple[ast.expr, int]] = []
        for val in test.values:
            out.extend(_extract_bound_cmps(val, query_var))
        return out
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op, lhs, rhs = test.ops[0], test.left, test.comparators[0]
        if isinstance(op, (ast.Gt, ast.GtE)):
            if isinstance(lhs, ast.Name) and lhs.id == query_var:
                return [(rhs, 1)]
            if isinstance(rhs, ast.Name) and rhs.id == query_var:
                return [(lhs, -1)]
        if isinstance(op, (ast.Lt, ast.LtE)):
            if isinstance(rhs, ast.Name) and rhs.id == query_var:
                return [(lhs, 1)]
            if isinstance(lhs, ast.Name) and lhs.id == query_var:
                return [(rhs, -1)]
    return []


def _has_control_escape_or_while(stmt: ast.If, idx_var: str) -> bool:
    for sub in ast.walk(stmt):
        if isinstance(sub, (ast.Break, ast.Continue, ast.Return, ast.Raise)):
            return True
        if isinstance(sub, ast.While) and idx_var in _load_names(sub):
            return True
    return False


def _enclosing_symbol(parent_map: dict[ast.AST, ast.AST], target: ast.AST) -> str:
    cur: ast.AST | None = target
    parts: list[str] = []
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            parts.append(cur.name)
        cur = parent_map.get(cur)
    return ".".join(reversed(parts)) if parts else "<module>"


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue
        query_var, excluded = _extract_loop_vars(node)
        if query_var is None:
            continue

        is_range_loop = isinstance(node.iter, ast.Call) and _call_name(node.iter.func) in {
            "range",
            "xrange",
        }

        for stmt_idx, stmt in enumerate(node.body):
            if not isinstance(stmt, ast.If) or stmt.orelse:
                continue
            cmps = _extract_bound_cmps(stmt.test, query_var)
            if not cmps:
                continue

            matched_idx: str | None = None
            matched_bound: ast.expr | None = None
            for bound_expr, direction in cmps:
                step_vars: set[str] = set()
                for bstmt in stmt.body:
                    sv = _unit_step_var(bstmt)
                    if sv is not None:
                        vname, step_dir = sv
                        if step_dir == direction and vname != query_var and vname not in excluded:
                            step_vars.add(vname)
                if not step_vars:
                    continue

                if isinstance(bound_expr, ast.Subscript):
                    common = _load_names(bound_expr.slice) & step_vars
                    if common:
                        matched_idx = sorted(common)[0]
                        matched_bound = bound_expr
                        break
                elif isinstance(bound_expr, ast.Name):
                    bname = bound_expr.id
                    for bstmt in stmt.body:
                        if isinstance(bstmt, (ast.Assign, ast.AugAssign)):
                            if bname in _store_names(bstmt):
                                if query_var in _load_names(bstmt.value):
                                    continue
                                for sub in ast.walk(bstmt.value):
                                    if isinstance(sub, ast.Subscript):
                                        common = _load_names(sub.slice) & step_vars
                                        if common:
                                            matched_idx = sorted(common)[0]
                                            matched_bound = bound_expr
                                            break
                        if matched_idx is not None:
                            break
                    if matched_idx is not None:
                        break

            if matched_idx is None or matched_bound is None:
                continue
            if _has_control_escape_or_while(stmt, matched_idx):
                continue
            if is_range_loop and not isinstance(matched_bound, ast.Subscript):
                continue

            if_written: set[str] = set()
            for bstmt in stmt.body:
                if_written |= _store_names(bstmt)
            after_stmts = node.body[stmt_idx + 1 :]
            if not after_stmts:
                continue
            after_loads: set[str] = set()
            for astmt in after_stmts:
                after_loads |= _load_names(astmt)
            if not (after_loads & (if_written | {matched_idx})):
                continue

            key = (stmt.lineno, stmt.col_offset)
            if key not in seen:
                seen.add(key)
                findings.append(
                    {
                        "line": stmt.lineno,
                        "col": stmt.col_offset,
                        "symbol": _enclosing_symbol(parent_map, stmt),
                        "confidence": "high",
                        "message": (
                            f"Single-step `if {ast.unparse(stmt.test)}` advances cursor "
                            f"`{matched_idx}` by 1 inside `for {query_var}` loop and then "
                            f"uses the bracketed state; if `{query_var}` skips >= 2 "
                            "intervals, the bracketing invariant breaks (use `while`)."
                        ),
                    }
                )
    findings.sort(key=lambda f: (f["line"], f["col"]))
    return findings


SELF_TEST_POSITIVES = [
    """
def sample_polygon_edges(u, lengths, vertices):
    pts = []
    i = 0
    l0 = 0.0
    l1 = lengths[0]
    v = vertices[1] - vertices[0]
    for s in u:
        if s > l1:
            i += 1
            l0, l1 = l1, l1 + lengths[i]
            v = (vertices[i + 1] - vertices[i]) / lengths[i]
        pts.append((s - l0) * v + vertices[i])
    return pts
""",
    """
def piecewise_linear_eval(xs, knots, slopes, intercepts):
    out = []
    k = 0
    for x in xs:
        if x >= knots[k + 1]:
            k += 1
        out.append(slopes[k] * x + intercepts[k])
    return out
""",
]

SELF_TEST_NEGATIVES = [
    """
def sample_polygon_edges_fixed(u, lengths, vertices):
    pts = []
    i = 0
    l0 = 0.0
    l1 = lengths[0]
    v = vertices[1] - vertices[0]
    for s in u:
        while s > l1 and i < len(lengths) - 1:
            i += 1
            l0, l1 = l1, l1 + lengths[i]
            v = (vertices[i + 1] - vertices[i]) / lengths[i]
        pts.append((s - l0) * v + vertices[i])
    return pts
""",
    """
def count_above_threshold(xs, thresh):
    count = 0
    out = []
    for x in xs:
        if x > thresh:
            count += 1
        out.append(count)
    return out
""",
    """
def skip_past_cutoff(xs, cutoffs):
    idx = 0
    kept = []
    for x in xs:
        if x > cutoffs[idx]:
            idx += 1
            continue
        kept.append((idx, x))
    return kept
""",
    """
def two_branch_dispatch(xs, bounds):
    idx = 0
    out = []
    for x in xs:
        if x > bounds[idx]:
            idx += 1
        else:
            out.append(x)
        out.append(idx)
    return out
""",
    """
def relative_threshold_reanchor(xs, offsets):
    idx = 0
    thresh = offsets[0]
    out = []
    for x in xs:
        if x > thresh:
            idx += 1
            thresh = x + offsets[idx]
        out.append((idx, thresh))
    return out
""",
]
