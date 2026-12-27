"""Detect custom torch.autograd.Function subclasses applying ReLU in forward without masking in backward."""

import ast
import re
from typing import Any

DETECTOR_ID = "d00_autograd_forward_relu_unmasked_backward"
TITLE = "Custom autograd.Function Applies ReLU in Forward Without Masking in Backward"
FAILURE_CLASS = "formula_or_lag"

_STE_RE = re.compile(
    r"\b(ste|straight[-_\s]?through|passthrough|pass[-_\s]?through|surrogate|quantiz\w*)\b", re.I
)

_MASK_OP_ATTRS = {
    "where",
    "masked_fill",
    "masked_fill_",
    "masked_select",
    "masked_scatter",
    "gt",
    "ge",
    "lt",
    "le",
    "greater",
    "greater_equal",
    "less",
    "less_equal",
    "ne",
    "eq",
    "not_equal",
    "equal",
    "bool",
    "logical_and",
    "logical_not",
    "bitwise_and",
    "fmax",
    "fmin",
    "relu",
    "relu_",
    "leaky_relu",
    "leaky_relu_",
    "threshold",
    "threshold_backward",
    "clamp",
    "clamp_",
    "clamp_min",
    "clamp_min_",
    "clamp_max",
    "clamp_max_",
    "sign",
    "heaviside",
    "nonzero",
    "argwhere",
    "maximum",
    "minimum",
    "gelu",
    "silu",
    "sigmoid",
    "tanh",
    "softplus",
    "elu",
    "selu",
}

_MASK_NAME_RE = re.compile(r"(mask|active|gate|relu|pos_idx|positive|nonzero|dead)", re.I)

_NONNEG_CLAMP_RE = re.compile(
    r"(var|norm|dist|sq|eps|denom|count|idx|len|radius|energy|prob)", re.I
)

_KERNEL_RE = re.compile(
    r"(cuda|triton|kernel|bwd|backward|_c\b|_ops|cpp|fused|ext|native|custom_op|ops\.)",
    re.I,
)

_TENSOR_GRAD_OPS = {
    "matmul",
    "mm",
    "bmm",
    "addmm",
    "linear",
    "embedding_bag",
    "embedding",
    "einsum",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_transpose1d",
    "conv_transpose2d",
    "index_add_",
    "index_add",
    "scatter_add_",
    "scatter_add",
    "zeros_like",
    "sum",
}


def _has_torch_import(tree: ast.AST) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            if any(a.name == "torch" or a.name.startswith("torch.") for a in n.names):
                return True
        elif isinstance(n, ast.ImportFrom) and n.module:
            if n.module == "torch" or n.module.startswith("torch."):
                return True
    return False


def _is_autograd_function_class(cls: ast.ClassDef) -> bool:
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id == "Function":
            return True
        if isinstance(base, ast.Attribute) and base.attr == "Function":
            if isinstance(base.value, ast.Name) and base.value.id == "autograd":
                return True
            if isinstance(base.value, ast.Attribute) and base.value.attr == "autograd":
                return True
    return False


def _is_zero_const(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value == 0
    )


def _is_roundoff_guard_clamp(fn: ast.FunctionDef, call: ast.Call) -> bool:
    target_src = ""
    if isinstance(call.func, ast.Attribute):
        if call.func.attr in ("clamp_min", "clamp_min_"):
            target_src = (
                ast.unparse(call.args[0]) if len(call.args) >= 2 else ast.unparse(call.func.value)
            )
        elif call.func.attr in ("clamp", "clamp_"):
            target_src = (
                ast.unparse(call.args[0]) if len(call.args) >= 1 else ast.unparse(call.func.value)
            )
    if target_src and _NONNEG_CLAMP_RE.search(target_src):
        return True
    for parent in ast.walk(fn):
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute):
            if parent.func.attr in ("sqrt", "rsqrt", "sqrt_", "rsqrt_"):
                if parent.func.value is call or any(a is call for a in parent.args):
                    return True
    return False


def _find_forward_relu_calls(fn: ast.FunctionDef) -> list[ast.Call]:
    calls: list[ast.Call] = []
    for n in ast.walk(fn):
        if not isinstance(n, ast.Call):
            continue
        if isinstance(n.func, ast.Attribute):
            attr = n.func.attr
            if attr in ("relu", "relu_"):
                calls.append(n)
            elif attr in ("clamp_min", "clamp_min_"):
                if (len(n.args) == 1 and _is_zero_const(n.args[0])) or (
                    len(n.args) >= 2 and _is_zero_const(n.args[1])
                ):
                    if not _is_roundoff_guard_clamp(fn, n):
                        calls.append(n)
            elif attr in ("clamp", "clamp_"):
                kwmap = {k.arg: k.value for k in n.keywords if k.arg}
                if "min" in kwmap and _is_zero_const(kwmap["min"]) and "max" not in kwmap:
                    if not _is_roundoff_guard_clamp(fn, n):
                        calls.append(n)
        elif isinstance(n.func, ast.Name) and n.func.id in ("relu", "relu_"):
            calls.append(n)
    return calls


def _is_mask_expr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Compare):
            if any(isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)) for op in sub.ops):
                return True
            if any(isinstance(op, (ast.Eq, ast.NotEq)) for op in sub.ops) and any(
                _is_zero_const(c) for c in sub.comparators
            ):
                return True
        if isinstance(sub, ast.Call):
            short = (
                sub.func.id
                if isinstance(sub.func, ast.Name)
                else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
            )
            if short in _MASK_OP_ATTRS:
                return True
    return False


def _forward_saves_mask(fwd: ast.FunctionDef) -> bool:
    mask_vars: set[str] = set()
    for stmt in ast.walk(fwd):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            t = stmt.targets[0]
            if isinstance(t, ast.Name) and _is_mask_expr(stmt.value):
                mask_vars.add(t.id)
            elif (
                isinstance(t, ast.Attribute)
                and isinstance(t.value, ast.Name)
                and t.value.id == "ctx"
                and (
                    _is_mask_expr(stmt.value)
                    or (isinstance(stmt.value, ast.Name) and stmt.value.id in mask_vars)
                )
            ):
                return True
        elif isinstance(stmt, ast.Call) and isinstance(stmt.func, ast.Attribute):
            if stmt.func.attr == "save_for_backward":
                for arg in stmt.args:
                    if _is_mask_expr(arg) or (isinstance(arg, ast.Name) and arg.id in mask_vars):
                        return True
    return False


def _backward_has_mask_or_delegation(bwd: ast.FunctionDef) -> bool:
    for n in ast.walk(bwd):
        if isinstance(n, ast.Compare):
            if any(isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)) for op in n.ops):
                if not (
                    isinstance(n.left, ast.Call)
                    and isinstance(n.left.func, ast.Name)
                    and n.left.func.id == "len"
                ):
                    if not (isinstance(n.left, ast.Attribute) and n.left.attr in ("ndim", "dim")):
                        return True
            if any(isinstance(op, (ast.Eq, ast.NotEq)) for op in n.ops):
                if any(_is_zero_const(c) for c in n.comparators) or _is_zero_const(n.left):
                    return True
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Subscript):
                return True
            short = ""
            if isinstance(n.func, ast.Name):
                short = n.func.id
            elif isinstance(n.func, ast.Attribute):
                short = n.func.attr
            if short in ("enable_grad", "grad", "backward", "vjp"):
                return True
            if short in _MASK_OP_ATTRS:
                return True
            func_s = ast.unparse(n.func)
            if _KERNEL_RE.search(func_s):
                return True
        if isinstance(n, ast.Name) and _MASK_NAME_RE.search(n.id):
            return True
        if isinstance(n, ast.Attribute) and _MASK_NAME_RE.search(n.attr):
            return True
    return False


def _backward_computes_manual_grads(bwd: ast.FunctionDef) -> bool:
    for n in ast.walk(bwd):
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Mult, ast.MatMult)):
            return True
        if isinstance(n, ast.AugAssign) and isinstance(n.op, (ast.Mult, ast.MatMult)):
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr in _TENSOR_GRAD_OPS:
                return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    if not _has_torch_import(tree):
        return []

    lines = source.splitlines()
    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        if not _is_autograd_function_class(node):
            continue

        fwd: ast.FunctionDef | None = None
        bwd: ast.FunctionDef | None = None
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                if item.name == "forward":
                    fwd = item
                elif item.name == "backward":
                    bwd = item
        if fwd is None or bwd is None:
            continue

        start_l = max(0, node.lineno - 1)
        end_l = node.end_lineno if getattr(node, "end_lineno", None) else start_l + 1
        class_src = "\n".join(lines[start_l:end_l])
        if _STE_RE.search(class_src):
            continue

        relu_calls = _find_forward_relu_calls(fwd)
        if not relu_calls:
            continue

        if not _backward_computes_manual_grads(bwd):
            continue

        if _backward_has_mask_or_delegation(bwd) or _forward_saves_mask(fwd):
            continue

        findings.append(
            {
                "line": bwd.lineno,
                "col": bwd.col_offset,
                "symbol": f"{node.name}.backward",
                "confidence": "high",
                "message": (
                    f"{node.name}.forward applies zero-clamping activation ({ast.unparse(relu_calls[0].func)}) "
                    f"at line {relu_calls[0].lineno}, but {node.name}.backward computes manual tensor "
                    f"gradients with no positivity mask, comparison, gating op, or native kernel delegation."
                ),
            }
        )
    return findings


SELF_TEST_POSITIVES = [
    """
import torch
import torch.nn.functional as F

class FusedReLULinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        out = F.relu(F.linear(x, w, b))
        ctx.save_for_backward(x, w)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, w = ctx.saved_tensors
        grad_x = grad_out @ w
        grad_w = grad_out.t() @ x
        grad_b = grad_out.sum(0)
        return grad_x, grad_w, grad_b
""",
    """
import torch
import torch.nn.functional as F

class TopKReLUEncoder(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, k):
        pre = F.linear(x, w, b).clamp_min(0)
        vals, idx = torch.topk(pre, k, dim=-1)
        ctx.save_for_backward(x, w, idx)
        return vals, idx

    @staticmethod
    def backward(ctx, grad_vals, grad_idx):
        x, w, idx = ctx.saved_tensors
        grad_x = F.embedding_bag(idx, w, mode="sum", per_sample_weights=grad_vals)
        return grad_x, None, None, None
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch
import torch.nn.functional as F

class FusedReLULinearFixed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        out = F.relu(F.linear(x, w, b))
        ctx.save_for_backward(x, w, out)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, w, out = ctx.saved_tensors
        grad_out = grad_out * (out > 0)
        return grad_out @ w, grad_out.t() @ x, grad_out.sum(0)
""",
    """
import torch
import torch.nn.functional as F

class ReLUSTE(torch.autograd.Function):
    "Straight-through estimator for ReLU."
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return F.relu(x @ w.t())

    @staticmethod
    def backward(ctx, grad_out):
        x, w = ctx.saved_tensors
        return grad_out @ w, grad_out.t() @ x
""",
    """
import torch
import torch.nn.functional as F

class TritonFusedReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        out = F.relu(x @ w.t())
        ctx.save_for_backward(x, w, out)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, w, out = ctx.saved_tensors
        return _fused_bwd_kernel[(1,)](grad_out, x, w, out)
""",
    """
import torch
import torch.nn.functional as F

class AutogradRecomputeReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return F.relu(x @ w.t())

    @staticmethod
    def backward(ctx, grad_out):
        x, w = ctx.saved_tensors
        with torch.enable_grad():
            y = F.relu(x @ w.t())
            return torch.autograd.grad(y, (x, w), grad_out)
""",
    """
import torch
import torch.nn.functional as F

class ReLUBackwardNotEqZero(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        out = F.relu(x @ w.t())
        ctx.save_for_backward(x, w, out)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, w, out = ctx.saved_tensors
        g = grad_out * (out != 0)
        return g @ w, g.t() @ x
""",
    """
import torch
import torch.nn.functional as F

class ReLUSavedForwardMask(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        z = x @ w.t()
        s = z > 0
        ctx.save_for_backward(x, w, s)
        return F.relu(z)

    @staticmethod
    def backward(ctx, grad_out):
        x, w, s = ctx.saved_tensors
        g = grad_out * s
        return g @ w, g.t() @ x
""",
]
