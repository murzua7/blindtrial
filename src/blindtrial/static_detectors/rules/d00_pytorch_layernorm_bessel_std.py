"""Detect PyTorch manual LayerNorm implementations using default Bessel-corrected std/var (ddof=1)."""

import ast
import re
from typing import Any

DETECTOR_ID = "d00_pytorch_layernorm_bessel_std"
TITLE = "PyTorch Manual LayerNorm Uses Default Bessel-Corrected std/var (ddof=1)"
FAILURE_CLASS = "formula_or_lag"

_NORM_NAME_RE = re.compile(
    r"(^ln$|layer_?norm|group_?norm|ada_?ln|revin|feature_?norm)",
    re.I,
)

_NON_LAYERNORM_RE = re.compile(
    r"(reward|adv|advantage|return|grpo|ppo|gae|audio|wav|waveform|signal|speech|z_?score|"
    r"sample|batch|metric|corr|snr|psnr|t_?test|welch|anova|conf_?int|monte_?carlo|bootstrap|"
    r"ensemble|instance_?norm|demucs|randomize|adain|style)",
    re.I,
)

_EXPLICIT_BESSEL_RE = re.compile(r"(bessel|unbiased|ddof\s*=\s*1|sample\s+(std|var))", re.I)


def _has_torch_import(tree: ast.AST) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            if any(a.name == "torch" or a.name.startswith("torch.") for a in n.names):
                return True
        elif isinstance(n, ast.ImportFrom) and n.module:
            if n.module == "torch" or n.module.startswith("torch."):
                return True
    return False


def _walk_same_scope(fn: ast.AST) -> Any:
    stack = [fn]
    while stack:
        cur = stack.pop()
        yield cur
        for child in ast.iter_child_nodes(cur):
            if cur is not fn and isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            stack.append(child)


def _is_neg_one(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
        and node.operand.value == 1
    ):
        return True
    if isinstance(node, ast.Tuple) and len(node.elts) == 1:
        return _is_neg_one(node.elts[0])
    return False


def _is_true_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _is_torch_std_or_var(call: ast.Call) -> tuple[bool, bool, bool]:
    if not (isinstance(call.func, ast.Attribute) and call.func.attr in ("std", "var")):
        return False, False, False
    is_torch_fn = isinstance(call.func.value, ast.Name) and call.func.value.id == "torch"

    kwmap = {k.arg: k.value for k in call.keywords if k.arg is not None}
    has_star = any(k.arg is None for k in call.keywords)
    if has_star or "unbiased" in kwmap or "correction" in kwmap:
        return False, False, False
    min_unbiased_pos = 2 if is_torch_fn else 1
    for idx, arg in enumerate(call.args):
        if (
            idx >= min_unbiased_pos
            and isinstance(arg, ast.Constant)
            and isinstance(arg.value, bool)
        ):
            return False, False, False
    if "axis" in kwmap or "keepdims" in kwmap or "ddof" in kwmap:
        return False, False, False

    has_keepdim_true = "keepdim" in kwmap and _is_true_const(kwmap["keepdim"])
    has_dim_kw = "dim" in kwmap
    dim_node = kwmap.get("dim")
    if dim_node is None:
        dim_pos = 1 if is_torch_fn else 0
        if len(call.args) > dim_pos:
            dim_node = call.args[dim_pos]
    is_last_dim = dim_node is not None and _is_neg_one(dim_node)

    has_pt_sig = has_keepdim_true or has_dim_kw or is_torch_fn
    is_last_keepdim = has_keepdim_true and is_last_dim
    return True, has_pt_sig, is_last_keepdim


def _has_last_axis_mean(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for n in _walk_same_scope(fn):
        if not isinstance(n, ast.Call):
            continue
        if isinstance(n.func, ast.Attribute) and n.func.attr == "mean":
            kwmap = {k.arg: k.value for k in n.keywords if k.arg is not None}
            is_torch_fn = isinstance(n.func.value, ast.Name) and n.func.value.id == "torch"
            has_keepdim = "keepdim" in kwmap and _is_true_const(kwmap["keepdim"])
            dim_node = kwmap.get("dim")
            if dim_node is None:
                dim_pos = 1 if is_torch_fn else 0
                if len(n.args) > dim_pos:
                    dim_node = n.args[dim_pos]
            if has_keepdim and dim_node is not None and _is_neg_one(dim_node):
                return True
    return False


def _has_centering_sub(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for n in _walk_same_scope(fn):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub):
            return True
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in ("sub", "sub_")
        ):
            return True
    return False


def _collect_divisor_names_and_nodes(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[set[str], set[int]]:
    div_names: set[str] = set()
    div_node_ids: set[int] = set()

    def mark(expr: ast.AST) -> None:
        for sub in ast.walk(expr):
            div_node_ids.add(id(sub))
            if isinstance(sub, ast.Name):
                div_names.add(sub.id)

    for n in _walk_same_scope(fn):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            mark(n.right)
        elif isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Div):
            mark(n.value)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr in ("div", "div_", "true_divide") and n.args:
                mark(n.args[0])
            elif n.func.attr in ("rsqrt", "rsqrt_"):
                if n.args:
                    mark(n.args[0])
                else:
                    mark(n.func.value)
    return div_names, div_node_ids


def _call_flows_to_divisor(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    call: ast.Call,
    div_names: set[str],
    div_node_ids: set[int],
) -> bool:
    if id(call) in div_node_ids:
        return True
    assigned_vars: set[str] = set()
    for n in _walk_same_scope(fn):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            if any(sub is call for sub in ast.walk(n.value)):
                assigned_vars.add(n.targets[0].id)
        elif (
            isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None
        ):
            if any(sub is call for sub in ast.walk(n.value)):
                assigned_vars.add(n.target.id)
    if assigned_vars & div_names:
        return True
    for n in _walk_same_scope(fn):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            if any(
                isinstance(sub, ast.Name) and sub.id in assigned_vars for sub in ast.walk(n.value)
            ):
                if n.targets[0].id in div_names:
                    return True
    return False


def _uses_scale_non_reciprocal(node: ast.AST, scale_vars: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in scale_vars
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in ("rsqrt", "rsqrt_", "reciprocal"):
            return False
    return any(_uses_scale_non_reciprocal(ch, scale_vars) for ch in ast.iter_child_nodes(node))


def _scale_also_multiplied_back(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    call: ast.Call,
) -> bool:
    scale_vars: set[str] = set()
    for n in _walk_same_scope(fn):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            if any(sub is call for sub in ast.walk(n.value)):
                scale_vars.add(n.targets[0].id)
        elif (
            isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None
        ):
            if any(sub is call for sub in ast.walk(n.value)):
                scale_vars.add(n.target.id)
    if not scale_vars:
        return False
    for n in _walk_same_scope(fn):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            if _uses_scale_non_reciprocal(n.left, scale_vars) or _uses_scale_non_reciprocal(
                n.right, scale_vars
            ):
                return True
        elif isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Mult):
            if _uses_scale_non_reciprocal(n.value, scale_vars):
                return True
    return False


def _scan_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    enclosing_class: str | None,
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int]],
) -> None:
    if fn.name.startswith("test_"):
        return
    doc = ast.get_docstring(fn) or ""
    if _EXPLICIT_BESSEL_RE.search(doc):
        return
    if not _has_centering_sub(fn):
        return

    is_named_norm = bool(_NORM_NAME_RE.search(fn.name)) or (
        enclosing_class is not None and bool(_NORM_NAME_RE.search(enclosing_class))
    )
    is_non_ln = bool(_NON_LAYERNORM_RE.search(fn.name)) or (
        enclosing_class is not None and bool(_NON_LAYERNORM_RE.search(enclosing_class))
    )
    has_mean_last = _has_last_axis_mean(fn)
    div_names, div_node_ids = _collect_divisor_names_and_nodes(fn)

    for n in _walk_same_scope(fn):
        if not isinstance(n, ast.Call):
            continue
        is_sv, has_pt_sig, is_last_keepdim = _is_torch_std_or_var(n)
        if not is_sv:
            continue
        if not _call_flows_to_divisor(fn, n, div_names, div_node_ids):
            continue
        if _scale_also_multiplied_back(fn, n):
            continue
        if (is_named_norm and has_pt_sig) or (not is_non_ln and has_mean_last and is_last_keepdim):
            key = (n.lineno, n.col_offset)
            if key in seen:
                continue
            seen.add(key)
            sym = f"{enclosing_class}.{fn.name}" if enclosing_class else fn.name
            findings.append(
                {
                    "line": n.lineno,
                    "col": n.col_offset,
                    "symbol": sym,
                    "confidence": "high",
                    "message": (
                        f"PyTorch '{ast.unparse(n.func)}()' in LayerNorm/feature normalization omits "
                        f"'correction=0' / 'unbiased=False', silently applying Bessel's N-1 denominator "
                        f"(scaling variance by (D-1)/D and producing NaN at D=1)."
                    ),
                }
            )


def _walk_scope(
    body: list[ast.stmt],
    enclosing_class: str | None,
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int]],
) -> None:
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _scan_function(node, enclosing_class, findings, seen)
            _walk_scope(node.body, enclosing_class, findings, seen)
        elif isinstance(node, ast.ClassDef):
            _walk_scope(node.body, node.name, findings, seen)


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    if not _has_torch_import(tree):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    _walk_scope(tree.body, None, findings, seen)
    return findings


SELF_TEST_POSITIVES = [
    """
import torch

def LN(x: torch.Tensor, eps: float = 1e-5):
    mu = x.mean(dim=-1, keepdim=True)
    x = x - mu
    std = x.std(dim=-1, keepdim=True)
    return x / (std + eps)
""",
    """
import torch
import torch.nn as nn

class CustomLayerNorm(nn.Module):
    def forward(self, x):
        mu = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True)
        return (x - mu) * torch.rsqrt(var + 1e-5)
""",
    """
import torch

def standardize_features(x, eps=1e-6):
    mu = x.mean(dim=-1, keepdim=True)
    sd = torch.std(x, dim=-1, keepdim=True)
    return (x - mu) / (sd + eps)
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch

def LN_fixed(x: torch.Tensor, eps: float = 1e-5):
    mu = x.mean(dim=-1, keepdim=True)
    x = x - mu
    std = x.std(dim=-1, keepdim=True, correction=0)
    return x / (std + eps)
""",
    """
import torch

def LN_unbiased_false(x: torch.Tensor, eps: float = 1e-5):
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mu) / torch.sqrt(var + eps)
""",
    """
import numpy as np

def LN_numpy(x, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mu) / (std + eps)
""",
    """
import torch

def normalize_advantages(adv):
    return (adv - adv.mean()) / (adv.std() + 1e-8)
""",
    """
import torch

def compute_grpo_rewards(rewards):
    mu = rewards.mean(dim=-1, keepdim=True)
    sd = rewards.std(dim=-1, keepdim=True)
    return (rewards - mu) / (sd + 1e-8)
""",
    """
import torch

def summary_stats(x, y):
    ratio = (x - y) / 2.0
    mu = x.mean(dim=-1, keepdim=True)
    sd = x.std(dim=-1, keepdim=True)
    return mu, sd, ratio
""",
]
