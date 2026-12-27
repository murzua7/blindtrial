"""Static AST detector for PyTorch optimizer None-gradient contract violations."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d12_optimizer_none_grad_contract"
TITLE = "PyTorch Optimizer None-Gradient Contract Violation (Fabricated Zero Grad, Unchecked Mutation, or Skipped Restore)"
FAILURE_CLASS = "identity_violation"

_INPLACE_PARAM_MUTATIONS = frozenset(
    {
        "copy_",
        "add_",
        "sub_",
        "mul_",
        "div_",
        "true_divide_",
        "floor_divide_",
        "lerp_",
        "addcdiv_",
        "addcmul_",
        "neg_",
        "pow_",
        "set_",
    }
)

_ZERO_FACTORY_NAMES = frozenset(
    {
        "zeros_like",
        "zeros",
        "new_zeros",
        "full_like",
    }
)

_DISTRIBUTED_CALLS = frozenset(
    {
        "all_gather",
        "all_gather_into_tensor",
        "all_gather_object",
        "all_reduce",
        "reduce_scatter",
        "reduce_scatter_tensor",
        "broadcast",
        "all_to_all",
        "all_to_all_single",
        "gather",
        "scatter",
        "reduce",
        "barrier",
        "get_world_size",
    }
)

_SKIP_METHOD_PREFIXES = ("zero_grad", "init_", "_init_", "reset_")


def _call_attr_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


def _is_attr_of_var(node: ast.AST, var: str, attr: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attr
        and isinstance(node.value, ast.Name)
        and node.value.id == var
    )


def _is_grad_is_none_test(test: ast.AST, p_var: str) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        return any(_is_grad_is_none_test(v, p_var) for v in test.values)
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op = test.ops[0]
        left, right = test.left, test.comparators[0]
        if isinstance(op, (ast.Is, ast.Eq)):
            if (
                _is_attr_of_var(left, p_var, "grad")
                and isinstance(right, ast.Constant)
                and right.value is None
            ):
                return True
            if (
                _is_attr_of_var(right, p_var, "grad")
                and isinstance(left, ast.Constant)
                and left.value is None
            ):
                return True
    return False


def _is_grad_is_not_none_test(test: ast.AST, p_var: str) -> bool:
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        op = test.ops[0]
        left, right = test.left, test.comparators[0]
        if isinstance(op, (ast.IsNot, ast.NotEq)):
            if (
                _is_attr_of_var(left, p_var, "grad")
                and isinstance(right, ast.Constant)
                and right.value is None
            ):
                return True
            if (
                _is_attr_of_var(right, p_var, "grad")
                and isinstance(left, ast.Constant)
                and left.value is None
            ):
                return True
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_grad_is_none_test(test.operand, p_var)
    return False


def _is_requires_grad_guard(test: ast.AST, p_var: str) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        return any(_is_requires_grad_guard(v, p_var) for v in test.values)
    if _is_attr_of_var(test, p_var, "requires_grad"):
        return True
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_attr_of_var(test.operand, p_var, "requires_grad")
    return False


def _subtree_has_distributed_call(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            name = _call_attr_name(sub)
            if name in _DISTRIBUTED_CALLS:
                return True
            if isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                if sub.func.value.id in ("dist", "distributed", "c10d"):
                    return True
    return False


def _subtree_references_p_grad(node: ast.AST, p_var: str) -> bool:
    for sub in ast.walk(node):
        if _is_attr_of_var(sub, p_var, "grad"):
            return True
    return False


def _is_zero_factory_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    name = _call_attr_name(node)
    if name not in _ZERO_FACTORY_NAMES:
        return False
    if name == "full_like":
        if (
            len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and not isinstance(node.args[1].value, bool)
            and node.args[1].value == 0
        ):
            return True
        for kw in node.keywords:
            if (
                kw.arg == "fill_value"
                and isinstance(kw.value, ast.Constant)
                and not isinstance(kw.value.value, bool)
                and kw.value.value == 0
            ):
                return True
        return False
    return True


def _is_param_group_params_expr(
    node: ast.AST, group_vars: set[str], raw_param_list_vars: set[str]
) -> bool:
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Name) and node.value.id in group_vars:
            sl = node.slice
            if isinstance(sl, ast.Constant) and sl.value == "params":
                return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if (
            node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in group_vars
        ):
            if (
                node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "params"
            ):
                return True
    if isinstance(node, ast.Name) and node.id in raw_param_list_vars:
        return True
    return False


def _is_param_inplace_mutation(stmt: ast.stmt, p_var: str) -> ast.Call | None:
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
        if isinstance(call.func, ast.Attribute) and call.func.attr in _INPLACE_PARAM_MUTATIONS:
            recv = call.func.value
            if isinstance(recv, ast.Name) and recv.id == p_var:
                return call
            if _is_attr_of_var(recv, p_var, "data"):
                return call
    return None


def _extract_state_key_access(node: ast.AST, p_var: str, state_vars: set[str]) -> str | None:
    if isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            base = node.value
            if isinstance(base, ast.Name) and base.id in state_vars:
                return node.slice.value
            if (
                isinstance(base, ast.Subscript)
                and isinstance(base.slice, ast.Name)
                and base.slice.id == p_var
                and isinstance(base.value, ast.Attribute)
                and base.value.attr == "state"
                and isinstance(base.value.value, ast.Name)
                and base.value.value.id == "self"
            ):
                return node.slice.value
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("get", "pop")
    ):
        if (
            node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            base = node.func.value
            if isinstance(base, ast.Name) and base.id in state_vars:
                return node.args[0].value
            if (
                isinstance(base, ast.Subscript)
                and isinstance(base.slice, ast.Name)
                and base.slice.id == p_var
                and isinstance(base.value, ast.Attribute)
                and base.value.attr == "state"
                and isinstance(base.value.value, ast.Name)
                and base.value.value.id == "self"
            ):
                return node.args[0].value
    return None


def _is_state_p_expr(node: ast.AST, p_var: str) -> bool:
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Name)
        and node.slice.id == p_var
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "state"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "self"
    )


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


def _collect_group_vars(func: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[set[str], set[str]]:
    group_vars: set[str] = set()
    raw_param_list_vars: set[str] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            it = node.iter
            if (
                isinstance(it, ast.Attribute)
                and it.attr == "param_groups"
                and isinstance(it.value, ast.Name)
                and it.value.id == "self"
            ):
                group_vars.add(node.target.id)
    for node in ast.walk(func):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            if _is_param_group_params_expr(node.value, group_vars, set()):
                raw_param_list_vars.add(node.targets[0].id)
    return group_vars, raw_param_list_vars


def _stmt_ends_iteration(stmts: list[ast.stmt]) -> bool:
    return any(isinstance(s, (ast.Continue, ast.Break, ast.Return)) for s in stmts)


def _latest_closure_call_line(func: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    arg_names = {a.arg for a in func.args.posonlyargs + func.args.args + func.args.kwonlyargs}
    if "closure" not in arg_names:
        return -1
    latest = -1
    for node in ast.walk(func):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "closure"
        ):
            latest = max(latest, node.lineno)
    return latest


def _record(
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int, str]],
    line: int,
    col: int,
    symbol: str,
    message: str,
) -> None:
    key = (line, col, symbol)
    if key not in seen:
        seen.add(key)
        findings.append(
            {
                "line": line,
                "col": col,
                "symbol": symbol,
                "confidence": "high",
                "message": message,
            }
        )


def _check_fabricated_zero_grad(
    cls_name: str,
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    group_vars: set[str],
    raw_param_list_vars: set[str],
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int, str]],
) -> None:
    if func.name.startswith(_SKIP_METHOD_PREFIXES):
        return
    if _subtree_has_distributed_call(func):
        return
    for loop in ast.walk(func):
        if not isinstance(loop, ast.For):
            continue
        p_vars: set[str] = set()
        if isinstance(loop.target, ast.Name) and _is_param_group_params_expr(
            loop.iter, group_vars, raw_param_list_vars
        ):
            p_vars.add(loop.target.id)
        else:
            for sub in loop.body:
                if (
                    isinstance(sub, ast.Assign)
                    and len(sub.targets) == 1
                    and isinstance(sub.targets[0], ast.Name)
                    and isinstance(sub.value, ast.Subscript)
                    and isinstance(sub.value.value, ast.Name)
                    and sub.value.value.id in raw_param_list_vars
                ):
                    p_vars.add(sub.targets[0].id)
        if not p_vars:
            continue
        stack: list[ast.stmt] = list(loop.body)
        while stack:
            stmt = stack.pop()
            if isinstance(stmt, ast.For):
                continue
            if isinstance(stmt, ast.If):
                for p_var in p_vars:
                    if _is_grad_is_none_test(stmt.test, p_var) and not _stmt_ends_iteration(
                        stmt.body
                    ):
                        for inner in stmt.body:
                            if isinstance(inner, ast.Assign):
                                if any(_is_attr_of_var(t, p_var, "grad") for t in inner.targets):
                                    if _is_zero_factory_call(inner.value):
                                        _record(
                                            findings,
                                            seen,
                                            inner.lineno,
                                            inner.col_offset,
                                            f"{cls_name}.{func.name}",
                                            (
                                                f"Non-distributed optimizer loop replaces `{p_var}.grad is None` "
                                                f"with a fabricated zero tensor instead of `continue`, silently "
                                                f"decaying or stepping frozen/inactive parameters."
                                            ),
                                        )
                stack.extend(stmt.body)
                stack.extend(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.Try)):
                stack.extend(stmt.body)


def _check_unchecked_step_mutation(
    cls_name: str,
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    group_vars: set[str],
    raw_param_list_vars: set[str],
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int, str]],
) -> None:
    if func.name not in ("step", "_step"):
        return
    closure_line = _latest_closure_call_line(func)
    for loop in ast.walk(func):
        if not isinstance(loop, ast.For):
            continue
        if not isinstance(loop.target, ast.Name):
            continue
        if not _is_param_group_params_expr(loop.iter, group_vars, raw_param_list_vars):
            continue
        loop_end = getattr(loop, "end_lineno", loop.lineno) or loop.lineno
        if closure_line > 0 and loop_end < closure_line:
            continue
        p_var = loop.target.id
        saw_grad_guard = False
        saw_grad_deref = False
        for stmt in loop.body:
            if isinstance(stmt, ast.If):
                if _is_grad_is_none_test(stmt.test, p_var) and _stmt_ends_iteration(stmt.body):
                    saw_grad_guard = True
                    continue
                if _is_requires_grad_guard(stmt.test, p_var) and _stmt_ends_iteration(stmt.body):
                    saw_grad_guard = True
                    continue
                if _is_grad_is_not_none_test(stmt.test, p_var):
                    continue
            mut_call = _is_param_inplace_mutation(stmt, p_var)
            if mut_call is not None and not saw_grad_guard and not saw_grad_deref:
                if not _subtree_references_p_grad(mut_call, p_var):
                    _record(
                        findings,
                        seen,
                        mut_call.lineno,
                        mut_call.col_offset,
                        f"{cls_name}.{func.name}",
                        (
                            f"Optimizer `{func.name}()` mutates parameter `{p_var}` in-place via "
                            f"`.{getattr(mut_call.func, "attr", "")}()` without guarding `if {p_var}.grad is None: continue`, "
                            f"silently updating frozen or inactive parameters."
                        ),
                    )
                    break
            if _subtree_references_p_grad(stmt, p_var):
                saw_grad_deref = True


def _check_two_phase_restore_skips_none_grad(
    cls: ast.ClassDef,
    findings: list[dict[str, Any]],
    seen: set[tuple[int, int, str]],
) -> None:
    saved_perturb_keys: dict[str, tuple[str, set[str]]] = {}
    methods = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for func in methods:
        group_vars, raw_param_list_vars = _collect_group_vars(func)
        if not group_vars:
            continue
        for loop in ast.walk(func):
            if not (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)):
                continue
            if not _is_param_group_params_expr(loop.iter, group_vars, raw_param_list_vars):
                continue
            p_var = loop.target.id
            state_vars: set[str] = set()
            keys_written: set[str] = set()
            mut_ops: set[str] = set()
            for sub in ast.walk(loop):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                    tgt = sub.targets[0]
                    if isinstance(tgt, ast.Name) and _is_state_p_expr(sub.value, p_var):
                        state_vars.add(tgt.id)
                    else:
                        k = _extract_state_key_access(tgt, p_var, state_vars)
                        if k is not None:
                            keys_written.add(k)
                if isinstance(sub, ast.Expr):
                    m = _is_param_inplace_mutation(sub, p_var)
                    if m is not None and isinstance(m.func, ast.Attribute):
                        mut_ops.add(m.func.attr)
            if mut_ops and keys_written:
                for k in keys_written:
                    saved_perturb_keys[k] = (func.name, set(mut_ops))

    if not saved_perturb_keys:
        return

    for func in methods:
        group_vars, raw_param_list_vars = _collect_group_vars(func)
        if not group_vars:
            continue
        for loop in ast.walk(func):
            if not (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)):
                continue
            if not _is_param_group_params_expr(loop.iter, group_vars, raw_param_list_vars):
                continue
            p_var = loop.target.id
            state_vars = set()
            keys_written_in_reader: set[str] = set()
            for sub in ast.walk(loop):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                    tgt = sub.targets[0]
                    if isinstance(tgt, ast.Name) and _is_state_p_expr(sub.value, p_var):
                        state_vars.add(tgt.id)
                    else:
                        kw = _extract_state_key_access(tgt, p_var, state_vars)
                        if kw is not None:
                            keys_written_in_reader.add(kw)

            none_grad_continue_loc: tuple[int, int] | None = None
            for stmt in loop.body:
                if (
                    isinstance(stmt, ast.If)
                    and _is_grad_is_none_test(stmt.test, p_var)
                    and _stmt_ends_iteration(stmt.body)
                ):
                    none_grad_continue_loc = (stmt.lineno, stmt.col_offset)
                    continue
                if none_grad_continue_loc is None:
                    continue
                restored_key: str | None = None
                restore_op: str | None = None
                has_alpha_kw = False
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    tgt = stmt.targets[0]
                    if _is_attr_of_var(tgt, p_var, "data"):
                        restored_key = _extract_state_key_access(stmt.value, p_var, state_vars)
                        restore_op = "data_assign"
                elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    call = stmt.value
                    if isinstance(call.func, ast.Attribute) and call.func.attr in (
                        "copy_",
                        "sub_",
                        "add_",
                    ):
                        recv = call.func.value
                        if (isinstance(recv, ast.Name) and recv.id == p_var) or _is_attr_of_var(
                            recv, p_var, "data"
                        ):
                            if call.args:
                                restored_key = _extract_state_key_access(
                                    call.args[0], p_var, state_vars
                                )
                                restore_op = call.func.attr
                                has_alpha_kw = any(kw.arg == "alpha" for kw in call.keywords)
                if restored_key is not None and restored_key in saved_perturb_keys:
                    writer, writer_ops = saved_perturb_keys[restored_key]
                    if writer == func.name or restored_key in keys_written_in_reader:
                        continue
                    is_true_restore = (
                        restore_op in ("data_assign", "copy_")
                        or (restore_op == "sub_" and not has_alpha_kw and "add_" in writer_ops)
                        or (restore_op == "add_" and not has_alpha_kw and "sub_" in writer_ops)
                    )
                    if is_true_restore:
                        _record(
                            findings,
                            seen,
                            none_grad_continue_loc[0],
                            none_grad_continue_loc[1],
                            f"{cls.name}.{func.name}",
                            (
                                f"Two-phase optimizer `{func.name}()` skips restoring `{p_var}` from "
                                f"`state[{p_var}][{restored_key!r}]` (saved by `{writer}()`) when "
                                f"`{p_var}.grad is None`, leaving bypassed parameters stranded at perturbed weights."
                            ),
                        )
                        break


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and _is_optimizer_class(node):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    group_vars, raw_param_list_vars = _collect_group_vars(item)
                    if group_vars:
                        _check_fabricated_zero_grad(
                            node.name, item, group_vars, raw_param_list_vars, findings, seen
                        )
                        _check_unchecked_step_mutation(
                            node.name, item, group_vars, raw_param_list_vars, findings, seen
                        )
            _check_two_phase_restore_skips_none_grad(node, findings, seen)
    return findings


SELF_TEST_POSITIVES = [
    """
import torch

class CustomSingleDeviceOpt(torch.optim.Optimizer):
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(p.grad, alpha=-group["lr"])
""",
    """
import torch

class WrappedAveragingOpt:
    def step(self, closure=None):
        if closure is not None:
            closure()
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if "z" not in state:
                    state["z"] = torch.clone(p)
                state["z"].sub_(p, alpha=group["lr"] * group["wd"])
                p.copy_(state["z"])
        self.base.step()
""",
    """
import torch

class PerturbOpt(torch.optim.Optimizer):
    def first_step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                p.add_(p.grad, alpha=group["rho"])

    def second_step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch

class CleanOpt(torch.optim.Optimizer):
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if not p.requires_grad or p.grad is None:
                    continue
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(p.grad, alpha=-group["lr"])
""",
    """
import torch
import torch.distributed as dist

class DistributedSyncOpt(torch.optim.Optimizer):
    def step(self, closure=None):
        for group in self.param_groups:
            params = group["params"]
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            dist.all_reduce(params[0].grad)
""",
    """
import torch

class CleanClosureExtrapolationOpt(torch.optim.Optimizer):
    def step(self, closure):
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if "z" not in state:
                    state["z"] = p.data.clone()
                p.data.lerp_(state["z"], 0.1)
        loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.add_(p.grad, alpha=-group["lr"])
        return loss
""",
    """
import torch

class CleanPerturbOpt(torch.optim.Optimizer):
    def first_step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                p.add_(p.grad, alpha=group["rho"])

    def second_step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if "old_p" in self.state[p]:
                    p.data = self.state[p].pop("old_p")
        self.base_optimizer.step()
""",
    """
import torch

class DualStepModeOpt(torch.optim.Optimizer):
    def step_fp32(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["buf"] = p.grad.clone()
                p.add_(self.state[p]["buf"], alpha=-group["lr"])

    def step_alt(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.add_(self.state[p]["buf"], alpha=-group["lr"])
""",
]
