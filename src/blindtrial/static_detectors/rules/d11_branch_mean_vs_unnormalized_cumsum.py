"""Zero-token static detector for conditional branch scale mismatch between .mean() and unnormalized .cumsum()."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d11_branch_mean_vs_unnormalized_cumsum"
TITLE = "Conditional branch computes unnormalized .cumsum() while sibling branch computes normalized .mean() on same tensor"
FAILURE_CLASS = "identity_violation"

_DIV_FUNCS = frozenset({"div", "divide", "true_divide", "div_", "true_divide_"})
_OP_DISPATCH_LITERALS = frozenset(
    {
        "mean",
        "avg",
        "average",
        "cumsum",
        "cum_sum",
        "cumulative",
        "cumulative_sum",
        "sum",
        "std",
        "var",
        "median",
        "min",
        "max",
        "prod",
        "cumprod",
    }
)


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        parts = [node.func.attr]
        cur = node.func.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _var_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return f"self.{node.attr}"
    return None


def _expr_has_division(expr: ast.AST) -> bool:
    for sub in ast.walk(expr):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
            return True
        if isinstance(sub, ast.Call) and _call_name(sub).split(".")[-1] in _DIV_FUNCS:
            return True
    return False


def _extract_op_source(expr: ast.AST, op_name: str) -> tuple[str, int, int] | None:
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Attribute) and sub.func.attr == op_name:
                cn = _call_name(sub)
                if cn.startswith(("torch.", "np.", "numpy.", "jnp.", "tf.")):
                    if sub.args:
                        src = _var_key(sub.args[0])
                        if src:
                            return (src, sub.lineno, sub.col_offset)
                else:
                    src = _var_key(sub.func.value)
                    if src:
                        return (src, sub.lineno, sub.col_offset)
    return None


def _is_op_dispatcher_chain(if_node: ast.If, branches: list[list[ast.stmt]]) -> bool:
    # Multi-way (3+ branch) switches are typically intentional operation dispatchers
    if len(branches) >= 3:
        return True
    cur: ast.If | None = if_node
    while cur is not None:
        for sub in ast.walk(cur.test):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                if sub.value.lower() in _OP_DISPATCH_LITERALS:
                    return True
            if isinstance(sub, ast.Attribute) and sub.attr.lower() in _OP_DISPATCH_LITERALS:
                return True
        if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
            cur = cur.orelse[0]
        else:
            cur = None
    return False


def _analyze_branch(
    stmts: list[ast.stmt],
) -> tuple[dict[str, tuple[str, int, int]], dict[str, tuple[str, int, int]]]:
    """Return (means, unnormalized_cumsums) mapping target_slot ('<var>' or '<return>') -> (src, line, col)."""
    means: dict[str, tuple[str, int, int]] = {}
    cumsums: dict[str, tuple[str, int, int]] = {}
    mean_vars: dict[str, str] = {}
    cumsum_vars: dict[str, tuple[str, int, int]] = {}

    for stmt in stmts:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            tname = stmt.targets[0].id
            has_div = _expr_has_division(stmt.value)
            if has_div:
                cumsums.pop(tname, None)
                cumsum_vars.pop(tname, None)

            m_hit = _extract_op_source(stmt.value, "mean")
            if m_hit is not None:
                mean_vars[tname] = m_hit[0]
                means[tname] = m_hit
                cumsums.pop(tname, None)
                cumsum_vars.pop(tname, None)
                continue

            for sub in ast.walk(stmt.value):
                if isinstance(sub, ast.Name) and sub.id in mean_vars:
                    mean_vars[tname] = mean_vars[sub.id]
                    means[tname] = (mean_vars[sub.id], stmt.lineno, stmt.col_offset)
                    break

            if not has_div:
                c_hit = _extract_op_source(stmt.value, "cumsum")
                if c_hit is not None:
                    cumsum_vars[tname] = c_hit
                    cumsums[tname] = c_hit
                else:
                    propagated = False
                    for sub in ast.walk(stmt.value):
                        if isinstance(sub, ast.Name) and sub.id in cumsum_vars:
                            cumsum_vars[tname] = cumsum_vars[sub.id]
                            cumsums[tname] = cumsum_vars[sub.id]
                            propagated = True
                            break
                    if not propagated:
                        cumsums.pop(tname, None)
                        cumsum_vars.pop(tname, None)

        elif (
            isinstance(stmt, ast.AugAssign)
            and isinstance(stmt.op, ast.Div)
            and isinstance(stmt.target, ast.Name)
        ):
            cumsums.pop(stmt.target.id, None)
            cumsum_vars.pop(stmt.target.id, None)

        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr in ("div_", "true_divide_")
            and isinstance(stmt.value.func.value, ast.Name)
        ):
            cumsums.pop(stmt.value.func.value.id, None)
            cumsum_vars.pop(stmt.value.func.value.id, None)

        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            m_hit = _extract_op_source(stmt.value, "mean")
            if m_hit is not None:
                means["<return>"] = m_hit
            else:
                for sub in ast.walk(stmt.value):
                    if isinstance(sub, ast.Name) and sub.id in mean_vars:
                        means["<return>"] = (mean_vars[sub.id], stmt.lineno, stmt.col_offset)
                        break

            if m_hit is None and not _expr_has_division(stmt.value):
                c_hit = _extract_op_source(stmt.value, "cumsum")
                if c_hit is not None:
                    cumsums["<return>"] = c_hit
                else:
                    for sub in ast.walk(stmt.value):
                        if isinstance(sub, ast.Name) and sub.id in cumsum_vars:
                            cumsums["<return>"] = cumsum_vars[sub.id]
                            break

    return means, cumsums


def _collect_if_branches(if_node: ast.If) -> list[list[ast.stmt]]:
    branches = [if_node.body]
    orelse = if_node.orelse
    while len(orelse) == 1 and isinstance(orelse[0], ast.If):
        branches.append(orelse[0].body)
        orelse = orelse[0].orelse
    if orelse:
        branches.append(orelse)
    return branches


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    visited_ifs: set[int] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.If) and id(node) not in visited_ifs and node.body and node.orelse:
            cur = node
            while len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                visited_ifs.add(id(cur.orelse[0]))
                cur = cur.orelse[0]

            branches = _collect_if_branches(node)
            if _is_op_dispatcher_chain(node, branches):
                continue
            analyzed = [_analyze_branch(b) for b in branches]
            for i, (_, cumsums_i) in enumerate(analyzed):
                for j, (means_j, _) in enumerate(analyzed):
                    if i == j:
                        continue
                    for slot, (src_c, line, col) in cumsums_i.items():
                        if slot in means_j and means_j[slot][0] == src_c:
                            key = (line, col)
                            if key not in seen:
                                seen.add(key)
                                target_desc = "return value" if slot == "<return>" else f"'{slot}'"
                                findings.append(
                                    {
                                        "line": line,
                                        "col": col,
                                        "symbol": f"{slot} = {src_c}.cumsum(...)",
                                        "confidence": "high",
                                        "message": (
                                            f"Branch computes unnormalized '{src_c}.cumsum(...)' for {target_desc} "
                                            f"while sibling branch computes normalized '{src_c}.mean(...)'; "
                                            f"scales diverge by O(L) unless cumsum is divided by running counts."
                                        ),
                                    }
                                )
    return findings


SELF_TEST_POSITIVES = [
    """
def initial_context(V, L_Q, mask_flag):
    B, H, L_V, D = V.shape
    if not mask_flag:
        V_mean = V.mean(dim=-2)
        context = V_mean.unsqueeze(-2).expand(B, H, L_Q, D).clone()
    else:
        context = V.cumsum(dim=-2)
    return context
""",
    """
import torch
def baseline_values(V, causal):
    if causal:
        return torch.cumsum(V, dim=-2)
    else:
        return torch.mean(V, dim=-2, keepdim=True)
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch
def initial_context_fixed(V, L_Q, mask_flag):
    B, H, L_V, D = V.shape
    if not mask_flag:
        V_mean = V.mean(dim=-2)
        context = V_mean.unsqueeze(-2).expand(B, H, L_Q, D).clone()
    else:
        counts = torch.arange(1, L_V + 1, device=V.device, dtype=V.dtype).view(1, 1, L_V, 1)
        context = V.cumsum(dim=-2) / counts
    return context
""",
    """
def both_unnormalized_sums(V, causal):
    if not causal:
        out = V.sum(dim=-2, keepdim=True)
    else:
        out = V.cumsum(dim=-2)
    return out
""",
    """
import torch
def normalized_in_next_stmt(V, causal):
    if not causal:
        out = V.mean(dim=-2, keepdim=True)
    else:
        out = V.cumsum(dim=-2)
        out /= torch.arange(1, V.shape[-2] + 1).view(1, -1, 1)
    return out
""",
    """
def agg_dispatcher(V, agg="mean"):
    if agg == "mean":
        return V.mean(dim=-1)
    elif agg == "cumsum":
        return V.cumsum(dim=-1)
""",
    """
import torch
def normalized_inplace_div(V, causal):
    if not causal:
        out = V.mean(dim=-2, keepdim=True)
    else:
        out = V.cumsum(dim=-2)
        out.div_(torch.arange(1, V.shape[-2] + 1).view(1, -1, 1))
    return out
""",
]
