"""Zero-token static detector for unclamped method-of-moments variance component in shrinkage ratios v / (v + s)."""

from __future__ import annotations

import ast
import re
from typing import Any

DETECTOR_ID = "d11_unclamped_mom_variance_shrinkage"
TITLE = "Unclamped difference variable v = A - B used directly in shrinkage ratio v / (v + s)"
FAILURE_CLASS = "identity_violation"

_VAR_NAME_RE = re.compile(
    r"(?:^|_)(?:var|rvar|r_var|tau2|tau_sq|tausq|sigma2|sigma_sq|sigmasq|between|prior_var|excess_var|var_between|var_prior|var_excess|v_between|v_prior)(?:$|_|\d)",
    re.IGNORECASE,
)
_EB_CONTEXT_RE = re.compile(
    r"(?:bayes|shrink|james_stein|meta|random_effect|dersimonian|laird|mixed|hierarch|variance_comp|empirical|eb_)",
    re.IGNORECASE,
)
_CLAMP_FUNCS = frozenset(
    {"max", "maximum", "clip", "clamp", "clamp_min", "where", "relu", "abs", "fabs", "fmax"}
)


def _call_short_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _expr_references_var(expr: ast.AST, var_name: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == var_name for n in ast.walk(expr))


def _is_clamped_in_slice(
    stmts: list[ast.stmt], var_name: str, start_idx: int, end_idx: int
) -> bool:
    for s in stmts[start_idx : end_idx + 1]:
        for sub in ast.walk(s):
            if isinstance(sub, ast.Call) and _call_short_name(sub) in _CLAMP_FUNCS:
                if _expr_references_var(sub, var_name):
                    return True
            if (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.ctx, ast.Store)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == var_name
            ):
                return True
            if isinstance(sub, ast.If):
                if any(
                    isinstance(c, ast.Compare) and _expr_references_var(c, var_name)
                    for c in ast.walk(sub.test)
                ):
                    return True
            if isinstance(sub, ast.IfExp):
                if _expr_references_var(sub.test, var_name):
                    return True
    return False


def _additive_terms(expr: ast.AST) -> list[ast.AST]:
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _additive_terms(expr.left) + _additive_terms(expr.right)
    return [expr]


def _is_tiny_const(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and abs(node.value) <= 1e-4
    )


def _find_shrinkage_ratios(expr: ast.AST, diff_vars: set[str]) -> list[tuple[ast.BinOp, str]]:
    hits: list[tuple[ast.BinOp, str]] = []
    for sub in ast.walk(expr):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
            if isinstance(sub.left, ast.Name) and sub.left.id in diff_vars:
                v = sub.left.id
                if isinstance(sub.right, ast.BinOp) and isinstance(sub.right.op, ast.Add):
                    terms = _additive_terms(sub.right)
                    v_terms = [t for t in terms if isinstance(t, ast.Name) and t.id == v]
                    other_terms = [t for t in terms if not (isinstance(t, ast.Name) and t.id == v)]
                    if len(v_terms) == 1 and other_terms:
                        # Skip epsilon stabilization like v / (v + 1e-8)
                        if all(_is_tiny_const(t) for t in other_terms):
                            continue
                        hits.append((sub, v))
    return hits


def _uses_convex_combo(
    stmts: list[ast.stmt], weight_var: str | None, ratio_node: ast.BinOp, ratio_stmt: ast.stmt
) -> bool:
    # Inline form: mu + (x - mu) * (v / (v + s))
    for sub in ast.walk(ratio_stmt):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
            has_ratio = any(n is ratio_node for n in ast.walk(sub))
            if has_ratio:
                other = sub.right if any(n is ratio_node for n in ast.walk(sub.left)) else sub.left
                if isinstance(other, ast.BinOp) and isinstance(other.op, ast.Sub):
                    return True
    if not weight_var:
        return False
    for s in stmts:
        for sub in ast.walk(s):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Sub):
                if (
                    isinstance(sub.left, ast.Constant)
                    and sub.left.value in (1, 1.0)
                    and not isinstance(sub.left.value, bool)
                    and isinstance(sub.right, ast.Name)
                    and sub.right.id == weight_var
                ):
                    return True
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                l_is_w = isinstance(sub.left, ast.Name) and sub.left.id == weight_var
                r_is_w = isinstance(sub.right, ast.Name) and sub.right.id == weight_var
                other_opt: ast.expr | None = sub.right if l_is_w else (sub.left if r_is_w else None)
                if other_opt is None:
                    continue
                other = other_opt
                if (
                    other is not None
                    and isinstance(other, ast.BinOp)
                    and isinstance(other.op, ast.Sub)
                ):
                    return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def scan_block(stmts: list[ast.stmt], guarded_vars: set[str], in_eb_func: bool) -> None:
        diff_vars: dict[str, int] = {}
        for idx, stmt in enumerate(stmts):
            if not isinstance(
                stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)
            ):
                active_diffs = {v for v in diff_vars if v not in guarded_vars}
                for rnode, v in _find_shrinkage_ratios(stmt, active_diffs):
                    if _is_clamped_in_slice(stmts, v, diff_vars[v], idx):
                        continue
                    if not _VAR_NAME_RE.search(v):
                        continue
                    wvar = (
                        stmt.targets[0].id
                        if isinstance(stmt, ast.Assign)
                        and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        else None
                    )
                    has_convex = _uses_convex_combo(stmts[idx:], wvar, rnode, stmt)
                    if has_convex or in_eb_func:
                        key = (rnode.lineno, rnode.col_offset)
                        if key not in seen:
                            seen.add(key)
                            findings.append(
                                {
                                    "line": rnode.lineno,
                                    "col": rnode.col_offset,
                                    "symbol": f"{v} / ({v} + ...)",
                                    "confidence": "high",
                                    "message": (
                                        f"Method-of-moments difference '{v}' is used unclamped in shrinkage ratio "
                                        f"'{v} / ({v} + s)': negative finite-sample values violate [0, 1] weight bounds "
                                        f"and create a division-by-zero pole at {v} = -s; clamp {v} >= 0 first."
                                    ),
                                }
                            )

            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                vname = stmt.targets[0].id
                val = stmt.value
                if (
                    isinstance(val, ast.BinOp)
                    and isinstance(val.op, ast.Sub)
                    and not isinstance(val.left, ast.Constant)
                    and not isinstance(val.right, ast.Constant)
                ):
                    diff_vars[vname] = idx
                else:
                    diff_vars.pop(vname, None)

            if isinstance(stmt, ast.If):
                tested = {n.id for n in ast.walk(stmt.test) if isinstance(n, ast.Name)}
                scan_block(stmt.body, guarded_vars | tested, in_eb_func)
                if stmt.orelse:
                    scan_block(stmt.orelse, guarded_vars | tested, in_eb_func)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                scan_block(stmt.body, guarded_vars, in_eb_func)
                if getattr(stmt, "orelse", None):
                    scan_block(getattr(stmt, "orelse", []), guarded_vars, in_eb_func)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scan_block(node.body, set(), bool(_EB_CONTEXT_RE.search(node.name)))

    return findings


SELF_TEST_POSITIVES = [
    """
def empirical_bayes_rate(e, b):
    r_mean = e.sum() / b.sum()
    rate = e / b
    r_var_left = (b * (rate - r_mean) ** 2).sum() / b.sum()
    r_var_right = r_mean / b.mean()
    r_var = r_var_left - r_var_right
    weight = r_var / (r_var + r_mean / b)
    return weight * rate + (1.0 - weight) * r_mean
""",
    """
def dersimonian_laird_shrink(y, se2, q_stat, expected_q, c_denom):
    tau2 = (q_stat / c_denom) - (expected_q / c_denom)
    shrink = tau2 / (tau2 + se2)
    return shrink * y + (1 - shrink) * y.mean()
""",
]

SELF_TEST_NEGATIVES = [
    """
def empirical_bayes_clamped_mask(e, b):
    r_mean = e.sum() / b.sum()
    rate = e / b
    r_var = r_var_left - r_var_right
    r_var[r_var < 0] = 0.0
    return r_mean + (rate - r_mean) * (r_var / (r_var + r_mean / b))
""",
    """
def empirical_bayes_clamped_max(e, b):
    r_var = r_var_left - r_var_right
    r_var = max(r_var, 0.0)
    weight = r_var / (r_var + r_mean / b)
    return weight * rate + (1.0 - weight) * r_mean
""",
    """
def empirical_bayes_guarded_if(r_var_left, r_var_right, s, rate, r_mean):
    r_var = r_var_left - r_var_right
    if r_var > 0:
        w = r_var / (r_var + s)
        return w * rate + (1.0 - w) * r_mean
    return r_mean
""",
    """
def non_negative_prior_var(s2, noise2, y, mu):
    prior_var = s2 ** 2
    w = prior_var / (prior_var + noise2)
    return w * y + (1.0 - w) * mu
""",
    """
def linear_interp_weights(x, x0, x1, y0, y1):
    d1 = x - x0
    d2 = x1 - x
    w = d1 / (d1 + d2)
    return w * y1 + (1.0 - w) * y0
""",
    """
def lowpass_filter(t, t0, tau, y_old, y_new):
    dt = t - t0
    alpha = dt / (dt + tau)
    return alpha * y_new + (1.0 - alpha) * y_old
""",
]
