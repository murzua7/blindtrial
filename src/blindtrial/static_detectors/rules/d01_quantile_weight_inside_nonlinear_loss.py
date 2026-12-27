"""Detect asymmetric quantile weights multiplied inside non-1-homogeneous losses (Huber/SmoothL1/MSE)."""

import ast
import re
from typing import Any, TypeGuard, cast

DETECTOR_ID = "d01_quantile_weight_inside_nonlinear_loss"
TITLE = "Asymmetric Quantile Weight Multiplied Inside Non-1-Homogeneous Loss (Huber/SmoothL1/MSE)"
FAILURE_CLASS = "formula_or_lag"

_NONHOMOG_LOSSES = frozenset(
    {
        "huber_loss",
        "smooth_l1_loss",
        "mse_loss",
        "huberloss",
        "smoothl1loss",
        "mseloss",
        "pseudo_huber_loss",
        "charbonnier_loss",
    }
)
_ABS_NAMES = frozenset({"abs", "fabs"})
_BINARY_MASK_RE = re.compile(
    r"(mask|valid|visible|observed|obs_?mask|known|missing|keep|fg|bg|pad|padding|indicator|binary|bool|^is_|^has_)",
    re.I,
)
_BOOL_PRODUCER_CALLS = frozenset(
    {
        "bool",
        "gt",
        "ge",
        "lt",
        "le",
        "eq",
        "ne",
        "isnan",
        "isfinite",
        "isinf",
        "logical_and",
        "logical_or",
        "logical_not",
        "bernoulli",
        "randint",
    }
)


def _unparse(node: ast.AST) -> str:
    return re.sub(r"\s+", "", ast.unparse(node))


def _is_num_const(node: ast.AST) -> TypeGuard[ast.Constant]:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr.lower()
    if isinstance(call.func, ast.Name):
        return call.func.id.lower()
    return ""


def _is_binary_mask_expr(node: ast.AST, env: dict[str, ast.expr], depth: int = 0) -> bool:
    if depth > 3:
        return False
    if isinstance(node, ast.Name):
        if _BINARY_MASK_RE.search(node.id):
            return True
        if node.id in env:
            return _is_binary_mask_expr(env[node.id], env, depth + 1)
    if isinstance(node, ast.Attribute) and _BINARY_MASK_RE.search(node.attr):
        return True
    if isinstance(node, ast.Compare):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
        return True
    if isinstance(node, ast.Call):
        cn = _call_name(node)
        if cn in _BOOL_PRODUCER_CALLS:
            return True
        if cn in ("float", "to", "type", "type_as", "astype", "cast") and isinstance(
            node.func, ast.Attribute
        ):
            return _is_binary_mask_expr(node.func.value, env, depth + 1)
    return False


def _is_binary_mask_name(expr_str: str, env: dict[str, ast.expr]) -> bool:
    if _BINARY_MASK_RE.search(expr_str):
        return True
    if expr_str in env:
        return _is_binary_mask_expr(env[expr_str], env, 0)
    return False


def _mult_factors(node: ast.AST, env: dict[str, ast.expr], depth: int = 0) -> list[ast.expr]:
    if depth > 4:
        return [node] if isinstance(node, ast.expr) else []
    if isinstance(node, ast.Name) and node.id in env:
        rhs = env[node.id]
        if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Mult):
            return _mult_factors(rhs, env, depth + 1)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _mult_factors(node.left, env, depth + 1) + _mult_factors(node.right, env, depth + 1)
    return [node] if isinstance(node, ast.expr) else []


def _complement_of(node: ast.AST, env: dict[str, ast.expr], depth: int = 0) -> str | None:
    if depth > 3:
        return None
    if isinstance(node, ast.Name) and node.id in env:
        res = _complement_of(env[node.id], env, depth + 1)
        if res is not None:
            return res
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        if _is_num_const(node.left) and float(cast(int | float, node.left.value)) == 1.0:
            if _is_binary_mask_expr(node.right, env):
                return None
            return _unparse(node.right)
    return None


def _is_indicator_quantile_weight(node: ast.AST, env: dict[str, ast.expr], depth: int = 0) -> bool:
    if depth > 3:
        return False
    if isinstance(node, ast.Name) and node.id in env:
        return _is_indicator_quantile_weight(env[node.id], env, depth + 1)
    if isinstance(node, ast.Call) and _call_name(node) in _ABS_NAMES and node.args:
        inner = node.args[0]
        if isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Sub):
            for side in (inner.left, inner.right):
                for sub in ast.walk(side):
                    if (
                        isinstance(sub, ast.Compare)
                        and len(sub.ops) == 1
                        and isinstance(sub.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                    ):
                        if any(_is_num_const(c) and float(cast(int | float, c.value)) == 0.0 for c in sub.comparators):
                            return True
    if isinstance(node, ast.Call) and _call_name(node) == "where" and len(node.args) >= 3:
        c1 = _complement_of(node.args[1], env)
        c2 = _complement_of(node.args[2], env)
        if (
            c1 is not None and c1 == _unparse(node.args[2]) and not _is_binary_mask_name(c1, env)
        ) or (
            c2 is not None and c2 == _unparse(node.args[1]) and not _is_binary_mask_name(c2, env)
        ):
            return True
    return False


def _loss_data_args(call: ast.Call) -> list[ast.expr]:
    args: list[ast.expr] = []
    if len(call.args) >= 1:
        args.append(call.args[0])
    if len(call.args) >= 2:
        args.append(call.args[1])
    for kw in call.keywords:
        if kw.arg in {"input", "target", "predictions", "targets", "y_true", "y_pred"}:
            args.append(kw.value)
    return args


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()

    def scan_stmts(stmts: list[ast.stmt], symbol: str) -> None:
        local_stmts = [
            s
            for s in stmts
            if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        wrapper = ast.Module(body=local_stmts, type_ignores=[])
        env: dict[str, ast.expr] = {}
        for st in ast.walk(wrapper):
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
            ):
                env[st.targets[0].id] = st.value
            elif (
                isinstance(st, ast.AnnAssign)
                and isinstance(st.target, ast.Name)
                and st.value is not None
            ):
                env[st.target.id] = st.value

        for node in ast.walk(wrapper):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                if isinstance(node.left, ast.Call) and isinstance(node.right, ast.Call):
                    nl, nr = _call_name(node.left), _call_name(node.right)
                    if nl in _NONHOMOG_LOSSES and nr == nl:
                        l_args = _loss_data_args(node.left)
                        r_args = _loss_data_args(node.right)
                        matched = False
                        for la in l_args:
                            fl = _mult_factors(la, env)
                            if len(fl) < 2:
                                continue
                            ul = {_unparse(x) for x in fl if not _is_binary_mask_expr(x, env)}
                            cl = {
                                c
                                for x in fl
                                if (c := _complement_of(x, env)) is not None
                                and not _is_binary_mask_name(c, env)
                            }
                            for ra in r_args:
                                fr = _mult_factors(ra, env)
                                if len(fr) < 2:
                                    continue
                                ur = {_unparse(x) for x in fr if not _is_binary_mask_expr(x, env)}
                                cr = {
                                    c
                                    for x in fr
                                    if (c := _complement_of(x, env)) is not None
                                    and not _is_binary_mask_name(c, env)
                                }
                                if (ul & cr) or (ur & cl):
                                    matched = True
                                    break
                            if matched:
                                break
                        if matched:
                            key = (node.lineno, node.col_offset, symbol)
                            if key not in seen:
                                seen.add(key)
                                findings.append(
                                    {
                                        "line": node.lineno,
                                        "col": node.col_offset,
                                        "symbol": symbol,
                                        "confidence": "high",
                                        "message": (
                                            f"Complementary quantile weights (q, 1 - q) are multiplied inside non-1-homogeneous '{nl}' "
                                            f"instead of outside; this squares the weights in the quadratic region and shifts the Huber kink to delta/q."
                                        ),
                                    }
                                )

            if isinstance(node, ast.Call):
                cn = _call_name(node)
                if cn in _NONHOMOG_LOSSES:
                    for arg in _loss_data_args(node):
                        facs = _mult_factors(arg, env)
                        if len(facs) >= 2 and any(
                            _is_indicator_quantile_weight(f, env) for f in facs
                        ):
                            key = (node.lineno, node.col_offset, symbol)
                            if key not in seen:
                                seen.add(key)
                                findings.append(
                                    {
                                        "line": node.lineno,
                                        "col": node.col_offset,
                                        "symbol": symbol,
                                        "confidence": "high",
                                        "message": (
                                            f"Asymmetric quantile weight is multiplied inside non-1-homogeneous '{cn}' "
                                            f"instead of weighting the scalar loss output outside."
                                        ),
                                    }
                                )
                            break

    def walk_scope(stmts: list[ast.stmt], prefix: str) -> None:
        scan_stmts(stmts, prefix or "<module>")
        for st in stmts:
            if isinstance(st, ast.ClassDef):
                cls_prefix = f"{prefix}.{st.name}" if prefix else st.name
                walk_scope(st.body, cls_prefix)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = f"{prefix}.{st.name}" if prefix else st.name
                walk_scope(st.body, qn)

    walk_scope(tree.body, "")
    return findings


SELF_TEST_POSITIVES = [
    """
import torch
import torch.nn.functional as F
def huber_mqloss(y, y_hat, quantiles, delta=1.0):
    err = y_hat - y
    z = torch.zeros_like(err)
    sq = torch.maximum(-err, z)
    s1_q = torch.maximum(err, z)
    return F.huber_loss(quantiles * sq, z, reduction="none", delta=delta) + F.huber_loss((1 - quantiles) * s1_q, z, reduction="none", delta=delta)
""",
    """
import torch
import torch.nn.functional as F
def qr_dqn_loss(td_err, tau, delta=1.0):
    weight = torch.abs(tau - (td_err < 0).float())
    return F.huber_loss(weight * td_err, torch.zeros_like(td_err), reduction="none", delta=delta).mean()
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch
import torch.nn.functional as F
def huber_qloss_fixed(y, y_hat, q, delta=1.0):
    err = y_hat - y
    z = torch.zeros_like(err)
    sq = torch.maximum(-err, z)
    s1_q = torch.maximum(err, z)
    return q * F.huber_loss(sq, z, reduction="none", delta=delta) + (1 - q) * F.huber_loss(s1_q, z, reduction="none", delta=delta)
""",
    """
import torch
import torch.nn.functional as F
def l1_pinball(sq, s1_q, q, z):
    return F.l1_loss(q * sq, z, reduction="none") + F.l1_loss((1 - q) * s1_q, z, reduction="none")
""",
    """
import torch
import torch.nn.functional as F
def qr_dqn_loss_fixed(td_err, tau, delta=1.0):
    weight = torch.abs(tau - (td_err < 0).float())
    return (weight * F.huber_loss(td_err, torch.zeros_like(td_err), reduction="none", delta=delta)).mean()
""",
    """
import torch
import torch.nn.functional as F
def masked_reconstruction_loss(pred, target, mask):
    return F.mse_loss(mask * pred, mask * target) + F.mse_loss((1 - mask) * pred, (1 - mask) * target)
""",
    """
import torch
import torch.nn.functional as F
def indicator_split_loss(pred, target, x):
    sel = (x > 0).float()
    return F.huber_loss(sel * pred, sel * target) + F.huber_loss((1 - sel) * pred, (1 - sel) * target)
""",
]
