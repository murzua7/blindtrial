from __future__ import annotations

import ast
import math
from typing import Any

DETECTOR_ID: str = "d04_unmasked_max_before_masked_exp_lse"
TITLE: str = "Log-sum-exp/softmax stabilization max computed over unmasked logits before masking exp(logits - max)"
FAILURE_CLASS: str = "formula_or_lag"

_ARRAY_LIBS = {"torch", "np", "numpy", "jnp", "tf", "mx", "xp", "cp", "jax"}
_MASK_TOKENS = ("mask", "valid", "keep", "non_pad", "not_pad", "pad_mask", "eye", "diag")


def _const_num(node: ast.AST) -> float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _const_num(node.operand)
        return -v if v is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_num(node.operand)
    return None


def _expr_uses_name(node: ast.AST, name: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(node))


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


def _extract_max_call(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Attribute) and fn.attr in {"max", "amax", "reduce_max"}:
            if isinstance(fn.value, ast.Name) and fn.value.id in _ARRAY_LIBS:
                if node.args and isinstance(node.args[0], ast.Name):
                    return node.args[0].id
            elif isinstance(fn.value, ast.Name):
                return fn.value.id
    if isinstance(node, ast.Attribute) and node.attr == "values":
        return _extract_max_call(node.value)
    if isinstance(node, ast.Subscript):
        return _extract_max_call(node.value)
    return None


def _extract_exp_arg(node: ast.AST) -> ast.AST | None:
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Attribute) and fn.attr == "exp":
            if not node.args:
                return fn.value
            return node.args[0]
        if isinstance(fn, ast.Name) and fn.id == "exp" and node.args:
            return node.args[0]
    return None


def _is_mask_like_expr(node: ast.AST, mask_vars: set[str]) -> bool:
    if isinstance(node, ast.Name):
        if node.id in mask_vars:
            return True
        ln = node.id.lower()
        return any(k in ln for k in _MASK_TOKENS)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        return True
    if isinstance(node, ast.Compare):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in {
            "float",
            "to",
            "type",
            "type_as",
            "astype",
            "bool",
            "unsqueeze",
            "view",
            "reshape",
            "expand",
        }:
            return _is_mask_like_expr(node.func.value, mask_vars)
    return False


def _has_pre_masking(val: ast.AST) -> bool:
    for n in ast.walk(val):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in {"masked_fill", "where", "finfo"}
        ):
            return True
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and "inf" in n.value.lower():
            return True
        if isinstance(n, ast.Attribute) and n.attr == "inf":
            return True
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            c = _const_num(n.operand)
            if c is not None and (math.isinf(c) or c >= 1e4):
                return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        fn_nodes = _walk_without_nested(fn)
        masked_before: dict[str, int] = {}
        mask_vars: set[str] = set()
        max_sources: dict[str, tuple[str, int, int]] = {}
        shifted_from: dict[str, tuple[str, int, int]] = {}
        masked_exp_vars: dict[str, tuple[str, int, int, int]] = {}

        def _match_shifted_expr(expr: ast.AST) -> tuple[str, int, int] | None:
            if isinstance(expr, ast.Name) and expr.id in shifted_from:
                return shifted_from[expr.id]
            if (
                isinstance(expr, ast.BinOp)
                and isinstance(expr.op, ast.Sub)
                and isinstance(expr.left, ast.Name)
            ):
                z_cand = expr.left.id
                for mvar, (z_src, mline, mcol) in max_sources.items():
                    if z_src == z_cand and _expr_uses_name(expr.right, mvar):
                        if masked_before.get(z_cand, 10**9) > mline:
                            return z_cand, mline, mcol
            return None

        stmts = sorted(
            [n for n in fn_nodes if isinstance(n, ast.stmt) and hasattr(n, "lineno")],
            key=lambda s: (s.lineno, s.col_offset),
        )
        for stmt in stmts:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                f = stmt.value.func
                if isinstance(f, ast.Attribute):
                    if f.attr in {"masked_fill_", "fill_diagonal_", "scatter_"} and isinstance(
                        f.value, ast.Name
                    ):
                        masked_before.setdefault(f.value.id, stmt.lineno)
                    elif (
                        f.attr in {"fill_diagonal", "putmask"}
                        and stmt.value.args
                        and isinstance(stmt.value.args[0], ast.Name)
                    ):
                        masked_before.setdefault(stmt.value.args[0].id, stmt.lineno)

            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                tgt, val = stmt.targets[0], stmt.value
                if (
                    isinstance(tgt, ast.Subscript)
                    and isinstance(tgt.value, ast.Name)
                    and _has_pre_masking(val)
                ):
                    masked_before.setdefault(tgt.value.id, stmt.lineno)
                    continue
                if isinstance(tgt, ast.Tuple) and tgt.elts and isinstance(tgt.elts[0], ast.Name):
                    z_src = _extract_max_call(val)
                    if z_src:
                        max_sources[tgt.elts[0].id] = (z_src, stmt.lineno, stmt.col_offset)
                        continue
                if isinstance(tgt, ast.Name):
                    tname = tgt.id
                    if (
                        "mask" in tname.lower()
                        or isinstance(val, ast.Compare)
                        or any(
                            isinstance(c, ast.Call)
                            and isinstance(c.func, ast.Attribute)
                            and c.func.attr in {"scatter", "tril", "triu", "eye"}
                            for c in ast.walk(val)
                        )
                    ):
                        mask_vars.add(tname)
                    if _has_pre_masking(val):
                        masked_before.setdefault(tname, stmt.lineno)
                    z_src = _extract_max_call(val)
                    if z_src:
                        max_sources[tname] = (z_src, stmt.lineno, stmt.col_offset)
                    sh = _match_shifted_expr(val)
                    if sh is not None:
                        shifted_from[tname] = sh
                    if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Mult):
                        for a, b in [(val.left, val.right), (val.right, val.left)]:
                            exp_arg = _extract_exp_arg(a)
                            if exp_arg is not None and _is_mask_like_expr(b, mask_vars):
                                info = _match_shifted_expr(exp_arg)
                                if info is not None:
                                    masked_exp_vars[tname] = (
                                        info[0],
                                        info[1],
                                        info[2],
                                        stmt.lineno,
                                    )
                    if (
                        isinstance(val, ast.Call)
                        and isinstance(val.func, ast.Attribute)
                        and val.func.attr in {"masked_fill", "where"}
                    ):
                        for sub in ast.walk(val):
                            exp_arg = _extract_exp_arg(sub)
                            if exp_arg is not None:
                                info = _match_shifted_expr(exp_arg)
                                if info is not None:
                                    masked_exp_vars[tname] = (
                                        info[0],
                                        info[1],
                                        info[2],
                                        stmt.lineno,
                                    )
                                    break

        reported_lines: set[int] = set()
        for evar, (z_cand, mline, mcol, eline) in masked_exp_vars.items():
            if mline in reported_lines:
                continue
            for node in fn_nodes:
                if isinstance(node, ast.Call):
                    fn_c = node.func
                    fname = (
                        fn_c.attr
                        if isinstance(fn_c, ast.Attribute)
                        else (fn_c.id if isinstance(fn_c, ast.Name) else "")
                    )
                    if fname in {"sum", "reduce_sum"}:
                        if (
                            isinstance(fn_c, ast.Attribute) and _expr_uses_name(fn_c.value, evar)
                        ) or any(_expr_uses_name(a, evar) for a in node.args):
                            reported_lines.add(mline)
                            findings.append(
                                {
                                    "line": mline,
                                    "col": mcol,
                                    "symbol": fn.name,
                                    "confidence": "high",
                                    "message": (
                                        f"Max shift for log-sum-exp/softmax is computed over unmasked '{z_cand}' "
                                        f"before mask is applied to exp(...) at line {eline}; excluded entries "
                                        f"(such as self-contrast diagonal or padding) can dominate max and underflow valid logits."
                                    ),
                                }
                            )
                            break

    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
import torch

def contrastive_log_prob(sim_matrix, logits_mask):
    logits_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
    logits = sim_matrix - logits_max.detach()
    exp_logits = torch.exp(logits) * logits_mask
    return logits - torch.log(exp_logits.sum(dim=1, keepdim=True))
""",
    """
import numpy as np

def masked_softmax_buggy(scores, valid_mask):
    m = np.max(scores, axis=-1, keepdims=True)
    exps = np.exp(scores - m) * valid_mask
    return exps / np.sum(exps, axis=-1, keepdims=True)
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
import torch

def contrastive_log_prob_fixed(sim_matrix, logits_mask):
    masked_sim = sim_matrix.masked_fill(logits_mask == 0, float("-inf"))
    logits_max, _ = torch.max(masked_sim, dim=1, keepdim=True)
    logits = masked_sim - logits_max.detach()
    exp_logits = torch.exp(logits) * logits_mask
    return logits - torch.log(exp_logits.sum(dim=1, keepdim=True))
""",
    """
import numpy as np

def masked_softmax_fixed(scores, valid_mask):
    masked_scores = np.where(valid_mask, scores, -np.inf)
    m = np.max(masked_scores, axis=-1, keepdims=True)
    exps = np.exp(masked_scores - m) * valid_mask
    return exps / np.sum(exps, axis=-1, keepdims=True)
""",
    """
import numpy as np

def weighted_logsumexp(log_p, weights):
    m = np.max(log_p, axis=-1, keepdims=True)
    weighted_exp = weights * np.exp(log_p - m)
    return m + np.log(np.sum(weighted_exp, axis=-1, keepdims=True))
""",
    """
import torch

def standard_logsumexp(logits):
    m = logits.max(dim=-1, keepdim=True).values
    shifted = logits - m
    return m + torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))
""",
    """
import numpy as np

def masked_softmax_inplace_premask(scores, valid_mask):
    scores = scores.copy()
    scores[~valid_mask] = -np.inf
    m = np.max(scores, axis=-1, keepdims=True)
    exps = np.exp(scores - m) * valid_mask
    return exps / np.sum(exps, axis=-1, keepdims=True)
""",
]
