"""Static AST detector for in-place mutation of read-only gradient tensors in optimizers."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from typing import Any

DETECTOR_ID = "d12_optimizer_inplace_grad_mutation"
TITLE = "In-Place Mutation of Read-Only Parameter Gradient Tensor in Optimizer Kernel"
FAILURE_CLASS = "identity_violation"

_INPLACE_GRAD_METHODS = frozenset(
    {
        "lerp_",
        "add_",
        "sub_",
        "mul_",
        "div_",
        "true_divide_",
        "floor_divide_",
        "addcmul_",
        "addcdiv_",
        "clamp_",
        "clip_",
        "neg_",
        "abs_",
        "pow_",
        "sqrt_",
        "rsqrt_",
        "sign_",
        "copy_",
        "fill_",
        "masked_fill_",
        "nan_to_num_",
    }
)

_ALIASING_METHODS = frozenset(
    {
        "detach",
        "view",
        "reshape",
        "squeeze",
        "unsqueeze",
        "transpose",
        "permute",
        "contiguous",
        "expand",
        "narrow",
        "select",
        "slice",
    }
)

_STRONG_OPT_FUNC_RE = re.compile(
    r"(?:^|_)(?:sgd|adam|adamw|rmsprop|adagrad|momentum|nesterov|lion|lamb|lars|muon|optim|optimizer)(?:_|$)",
    re.IGNORECASE,
)

_GENERIC_OPT_FUNC_RE = re.compile(
    r"(?:^|_)(?:update|step)(?:_|$)",
    re.IGNORECASE,
)

_OPT_PARAM_HINTS = frozenset(
    {
        "momentum",
        "lr",
        "beta",
        "betas",
        "weight_decay",
        "wd",
        "param",
        "params",
        "p",
        "state",
        "buf",
        "exp_avg",
        "exp_avg_sq",
        "nesterov",
    }
)

_EXEMPT_FUNC_RE = re.compile(
    r"(?:_$|clip|zero|scale|unscale|sync|reduce|average|accum|hook|backward|clear|reset|mask|prune|project|noise|perturb|sanitize|filter|allreduce|all_reduce|reduce_scatter|modify_grad|adjust_grad|transform_grad|vjp|jvp)",
    re.IGNORECASE,
)

_INTENTIONAL_REUSE_COMMENT_RE = re.compile(
    r"(?:reuse\s+grad|grad\s+buffer|in[- ]place\s+for\s+memory|overwrite\s+grad|mutat\w*\s+grad\w*\s+in[- ]place)",
    re.IGNORECASE,
)


def _extract_comment_lines(source: str) -> dict[int, str]:
    comments: dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                comments[tok.start[0]] = tok.string
    except (tokenize.TokenError, IndentationError):
        pass
    return comments


def _has_intentional_reuse_comment(lineno: int, comments: dict[int, str]) -> bool:
    for line in (lineno, lineno - 1):
        c = comments.get(line)
        if c and _INTENTIONAL_REUSE_COMMENT_RE.search(c):
            return True
    return False


def _detect_framework_imports(tree: ast.AST) -> tuple[bool, bool]:
    has_torch = False
    has_jax = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for alias in n.names:
                if alias.name == "torch" or alias.name.startswith("torch."):
                    has_torch = True
                if alias.name == "jax" or alias.name.startswith("jax."):
                    has_jax = True
        elif isinstance(n, ast.ImportFrom) and n.module:
            if n.module == "torch" or n.module.startswith("torch."):
                has_torch = True
            if n.module == "jax" or n.module.startswith("jax."):
                has_jax = True
    return has_torch, has_jax


def _is_optimizer_class(cls: ast.ClassDef) -> bool:
    for base in cls.bases:
        if "Optimizer" in ast.unparse(base):
            return True
    for node in ast.walk(cls):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "param_groups"
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        ):
            return True
    return False


def _is_p_grad_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        if node.attr == "grad":
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                return False
            return True
        if node.attr in ("data", "T", "mT") and _is_p_grad_expr(node.value):
            return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in _ALIASING_METHODS and _is_p_grad_expr(node.func.value):
            return True
    return False


def _expr_aliases(node: ast.AST, aliases: set[str]) -> bool:
    if _is_p_grad_expr(node):
        return True
    if isinstance(node, ast.Name) and node.id in aliases:
        return True
    if isinstance(node, ast.Attribute) and node.attr in ("data", "T", "mT"):
        return _expr_aliases(node.value, aliases)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in _ALIASING_METHODS:
            return _expr_aliases(node.func.value, aliases)
    if isinstance(node, ast.Subscript):
        return _expr_aliases(node.value, aliases)
    return False


def _discard_target_names(target: ast.AST, live: set[str]) -> None:
    if isinstance(target, ast.Name):
        live.discard(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _discard_target_names(elt, live)
    elif isinstance(target, ast.Starred):
        _discard_target_names(target.value, live)


def _scan_expr_for_inplace_grad(
    expr: ast.AST,
    aliases: set[str],
    symbol: str,
    comments: dict[int, str],
    findings: list[dict[str, Any]],
    reported_symbols: set[str],
) -> bool:
    mutated = False
    for node in ast.walk(expr):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _INPLACE_GRAD_METHODS:
                recv = node.func.value
                if _expr_aliases(recv, aliases):
                    mutated = True
                    if symbol not in reported_symbols and not _has_intentional_reuse_comment(
                        node.lineno, comments
                    ):
                        reported_symbols.add(symbol)
                        findings.append(
                            {
                                "line": node.lineno,
                                "col": node.col_offset,
                                "symbol": symbol,
                                "confidence": "high",
                                "message": (
                                    f"In-place `.{node.func.attr}()` mutates read-only gradient tensor "
                                    f"`{ast.unparse(recv)}` without cloning first, silently corrupting `p.grad`."
                                ),
                            }
                        )
    return mutated


def _scan_block(
    stmts: list[ast.stmt],
    aliases: set[str],
    symbol: str,
    comments: dict[int, str],
    findings: list[dict[str, Any]],
    reported_symbols: set[str],
    allow_augassign: bool,
) -> set[str]:
    live = set(aliases)
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            _scan_expr_for_inplace_grad(
                stmt.value, live, symbol, comments, findings, reported_symbols
            )
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    if _expr_aliases(stmt.value, live):
                        live.add(tgt.id)
                    else:
                        live.discard(tgt.id)
                else:
                    _discard_target_names(tgt, live)
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                _scan_expr_for_inplace_grad(
                    stmt.value, live, symbol, comments, findings, reported_symbols
                )
                if isinstance(stmt.target, ast.Name):
                    if _expr_aliases(stmt.value, live):
                        live.add(stmt.target.id)
                    else:
                        live.discard(stmt.target.id)
        elif isinstance(stmt, ast.AugAssign):
            _scan_expr_for_inplace_grad(
                stmt.value, live, symbol, comments, findings, reported_symbols
            )
            if allow_augassign and _expr_aliases(stmt.target, live):
                if symbol not in reported_symbols and not _has_intentional_reuse_comment(
                    stmt.lineno, comments
                ):
                    reported_symbols.add(symbol)
                    findings.append(
                        {
                            "line": stmt.lineno,
                            "col": stmt.col_offset,
                            "symbol": symbol,
                            "confidence": "high",
                            "message": (
                                f"In-place augmented assignment mutates read-only gradient tensor "
                                f"`{ast.unparse(stmt.target)}` without cloning first."
                            ),
                        }
                    )
        elif isinstance(stmt, ast.Expr):
            _scan_expr_for_inplace_grad(
                stmt.value, live, symbol, comments, findings, reported_symbols
            )
        elif isinstance(stmt, ast.Return):
            if stmt.value is not None:
                _scan_expr_for_inplace_grad(
                    stmt.value, live, symbol, comments, findings, reported_symbols
                )
        elif isinstance(stmt, ast.If):
            _scan_expr_for_inplace_grad(
                stmt.test, live, symbol, comments, findings, reported_symbols
            )
            live_then = _scan_block(
                stmt.body, set(live), symbol, comments, findings, reported_symbols, allow_augassign
            )
            live_else = _scan_block(
                stmt.orelse,
                set(live),
                symbol,
                comments,
                findings,
                reported_symbols,
                allow_augassign,
            )
            live = live_then | live_else
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _scan_expr_for_inplace_grad(
                stmt.iter, live, symbol, comments, findings, reported_symbols
            )
            _scan_block(
                stmt.body, set(live), symbol, comments, findings, reported_symbols, allow_augassign
            )
        elif isinstance(stmt, ast.While):
            _scan_expr_for_inplace_grad(
                stmt.test, live, symbol, comments, findings, reported_symbols
            )
            _scan_block(
                stmt.body, set(live), symbol, comments, findings, reported_symbols, allow_augassign
            )
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            live = _scan_block(
                stmt.body, set(live), symbol, comments, findings, reported_symbols, allow_augassign
            )
        elif isinstance(stmt, ast.Try) or (
            hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)
        ):
            _scan_block(
                stmt.body, set(live), symbol, comments, findings, reported_symbols, allow_augassign
            )
            for h in stmt.handlers:
                _scan_block(
                    h.body, set(live), symbol, comments, findings, reported_symbols, allow_augassign
                )
            _scan_block(
                stmt.orelse,
                set(live),
                symbol,
                comments,
                findings,
                reported_symbols,
                allow_augassign,
            )
            _scan_block(
                stmt.finalbody,
                set(live),
                symbol,
                comments,
                findings,
                reported_symbols,
                allow_augassign,
            )
    return live


def _is_optimizer_kernel_func(
    func: ast.FunctionDef | ast.AsyncFunctionDef, in_optimizer_class: bool
) -> bool:
    if in_optimizer_class:
        return True
    if _STRONG_OPT_FUNC_RE.search(func.name):
        return True
    if _GENERIC_OPT_FUNC_RE.search(func.name):
        arg_names = {a.arg for a in func.args.posonlyargs + func.args.args + func.args.kwonlyargs}
        return bool(arg_names & _OPT_PARAM_HINTS)
    return False


def _recomputes_fresh_grad(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    clears_grad = False
    runs_closure_or_backward = False
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value is None:
            for tgt in node.targets:
                if isinstance(tgt, ast.Attribute) and tgt.attr == "grad":
                    clears_grad = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "closure":
                runs_closure_or_backward = True
            elif isinstance(node.func, ast.Attribute) and node.func.attr in ("backward", "zero_grad"):
                if node.func.attr == "zero_grad":
                    clears_grad = True
                else:
                    runs_closure_or_backward = True
    return clears_grad and runs_closure_or_backward


def _analyze_function(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    symbol: str,
    in_optimizer_class: bool,
    has_torch: bool,
    has_jax: bool,
    comments: dict[int, str],
    findings: list[dict[str, Any]],
) -> None:
    if _EXEMPT_FUNC_RE.search(func.name):
        return
    if not _is_optimizer_kernel_func(func, in_optimizer_class):
        return
    if _recomputes_fresh_grad(func):
        return
    initial_aliases: set[str] = set()
    arg_names = [a.arg for a in func.args.posonlyargs + func.args.args + func.args.kwonlyargs]
    for name in arg_names:
        if name in ("grad", "d_p"):
            initial_aliases.add(name)
    if not in_optimizer_class and not initial_aliases:
        return
    doc = ast.get_docstring(func) or ""
    if _INTENTIONAL_REUSE_COMMENT_RE.search(doc):
        return
    allow_augassign = in_optimizer_class or (has_torch and not has_jax)
    reported_symbols: set[str] = set()
    _scan_block(
        func.body, initial_aliases, symbol, comments, findings, reported_symbols, allow_augassign
    )


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    has_torch, has_jax = _detect_framework_imports(tree)
    comments = _extract_comment_lines(source)
    findings: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            is_opt = _is_optimizer_class(node)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _analyze_function(
                        item,
                        f"{node.name}.{item.name}",
                        is_opt,
                        has_torch,
                        has_jax,
                        comments,
                        findings,
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _analyze_function(node, node.name, False, has_torch, has_jax, comments, findings)
    return findings


SELF_TEST_POSITIVES = [
    """
def momentum_update(grad, momentum, beta=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    return update
""",
    """
import torch

class CustomSGD(torch.optim.Optimizer):
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                d_p = p.grad
                if group["weight_decay"] != 0:
                    d_p.add_(p, alpha=group["weight_decay"])
                p.add_(d_p, alpha=-group["lr"])
""",
]

SELF_TEST_NEGATIVES = [
    """
def momentum_update(grad, momentum, beta=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp(momentum, beta) if nesterov else momentum
    return update
""",
    """
import torch

class CleanSGD(torch.optim.Optimizer):
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                d_p = p.grad.clone()
                if group["weight_decay"] != 0:
                    d_p.add_(p, alpha=group["weight_decay"])
                p.add_(d_p, alpha=-group["lr"])
""",
    """
def clip_grad_norm_(grad, max_norm):
    norm = grad.norm()
    if norm > max_norm:
        grad.mul_(max_norm / (norm + 1e-6))
    return norm
""",
    """
def adam_update(grad, buf1, buf2, step, betas, eps):
    buf1.lerp_(grad, 1 - betas[0])
    buf2.lerp_(grad.square(), 1 - betas[1])
    return buf1 / (buf2.sqrt() + eps)
""",
    """
import jax.numpy as jnp

def sgd_update(grad, param, lr=1e-3, wd=1e-4):
    grad += wd * param
    return param - lr * grad
""",
]
