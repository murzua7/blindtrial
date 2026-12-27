"""Zero-token static detector for unstabilized binary cross-entropy producing 0 * (-inf) = NaN."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d10_unclipped_bce_log_zero_nan"
TITLE = "Unstabilized Binary Cross-Entropy y*log(p) + (1-y)*log(1-p) Producing NaN"
FAILURE_CLASS = "identity_violation"

_LOG_FUNCS = frozenset({"log", "log2", "log10"})
_LOG1P_FUNCS = frozenset({"log1p"})
_SIGMOID_FUNCS = frozenset({"expit", "sigmoid", "logistic"})
_CLAMP_FUNCS = frozenset(
    {
        "clip",
        "clamp",
        "clamp_",
        "clamp_min",
        "clamp_min_",
        "clamp_max",
        "clamp_max_",
        "clip_by_value",
        "maximum",
        "minimum",
        "fmax",
        "fmin",
        "nan_to_num",
        "where",
        "min",
        "max",
    }
)
_SYMBOLIC_RECVS = frozenset({"sympy", "sp", "sym", "casadi", "ca"})


def _iter_local_nodes(root: ast.AST) -> Any:
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _canonical(node: ast.AST) -> str:
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def _is_one(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and float(node.value) == 1.0
    )


def _is_zero_or_one(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and float(node.value) in (0.0, 1.0)
    )


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _is_symbolic_log(node: ast.Call) -> bool:
    if isinstance(node.func, ast.Attribute):
        if isinstance(node.func.value, ast.Name) and node.func.value.id in _SYMBOLIC_RECVS:
            return True
    return False


def _imports_only_symbolic(tree: ast.AST) -> bool:
    has_sym = False
    has_num = False
    for node in ast.walk(tree):
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module.split(".")[0]]
        for m in mods:
            if m in ("sympy", "casadi"):
                has_sym = True
            elif m in ("numpy", "torch", "jax", "scipy", "tensorflow", "math"):
                has_num = True
    return has_sym and not has_num


def _is_negated_product(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _is_negated_product(node.left) or _is_negated_product(node.right)
    return False


def _is_stabilized_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Call) and _call_name(node) in _CLAMP_FUNCS:
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        for side in (node.left, node.right):
            if (
                isinstance(side, ast.Constant)
                and isinstance(side.value, (int, float))
                and not isinstance(side.value, bool)
                and 0.0 < abs(float(side.value)) < 0.1
            ):
                return True
            if isinstance(side, ast.Name) and any(
                tok in side.id.lower() for tok in ("eps", "tiny", "min_p", "delta", "jitter")
            ):
                return True
            if isinstance(side, ast.Attribute) and any(
                tok in side.attr.lower() for tok in ("eps", "tiny")
            ):
                return True
    return False


def _extract_log_arg(node: ast.AST) -> tuple[str, ast.AST] | None:
    if not isinstance(node, ast.Call) or _is_symbolic_log(node):
        return None
    cname = _call_name(node)
    if cname in _LOG_FUNCS:
        if isinstance(node.func, ast.Attribute) and len(node.args) == 0:
            return ("log", node.func.value)
        if len(node.args) == 1:
            return ("log", node.args[0])
    if cname in _LOG1P_FUNCS:
        if isinstance(node.func, ast.Attribute) and len(node.args) == 0:
            return ("log1p", node.func.value)
        if len(node.args) == 1:
            return ("log1p", node.args[0])
    return None


def _extract_one_minus(node: ast.AST) -> ast.AST | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub) and _is_one(node.left):
        return node.right
    return None


def _mul_factors(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _mul_factors(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _mul_factors(node.left) + _mul_factors(node.right)
    return [node]


def _extract_bce_term(node: ast.AST) -> tuple[str, ast.AST, list[ast.AST]] | None:
    factors = _mul_factors(node)
    if len(factors) < 2:
        return None
    for idx, f in enumerate(factors):
        res = _extract_log_arg(f)
        if res is not None:
            kind, arg = res
            others = [fac for j, fac in enumerate(factors) if j != idx]
            return (kind, arg, others)
    return None


def _is_sigmoid_rhs(rhs: ast.AST) -> bool:
    if isinstance(rhs, ast.Call) and _call_name(rhs) in _SIGMOID_FUNCS:
        return True
    if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Div) and _is_one(rhs.left):
        if isinstance(rhs.right, ast.BinOp) and isinstance(rhs.right.op, ast.Add):
            for side in (rhs.right.left, rhs.right.right):
                if isinstance(side, ast.Call) and _call_name(side) == "exp":
                    return True
    return False


def _rhs_has_clamp(rhs: ast.AST) -> bool:
    for n in [rhs, *list(_iter_local_nodes(rhs))]:
        if isinstance(n, ast.Call) and _call_name(n) in _CLAMP_FUNCS:
            return True
    return False


def _match_bce_pair(left: ast.AST, right: ast.AST) -> tuple[ast.AST, ast.AST] | None:
    t1 = _extract_bce_term(left)
    t2 = _extract_bce_term(right)
    if t1 is None or t2 is None:
        return None

    for (k_pos, arg_pos, oth_pos), (k_neg, arg_neg, oth_neg) in ((t1, t2), (t2, t1)):
        if k_pos != "log":
            continue
        if _is_stabilized_expr(arg_pos) or _is_stabilized_expr(arg_neg):
            continue
        p_neg: ast.AST | None = None
        if k_neg == "log":
            p_neg = _extract_one_minus(arg_neg)
        elif (
            k_neg == "log1p"
            and isinstance(arg_neg, ast.UnaryOp)
            and isinstance(arg_neg.op, ast.USub)
        ):
            p_neg = arg_neg.operand
        if p_neg is None or _canonical(p_neg) != _canonical(arg_pos):
            continue
        pos_canon = {_canonical(f): f for f in oth_pos}
        for f_neg in oth_neg:
            y_expr = _extract_one_minus(f_neg)
            if y_expr is not None and _canonical(y_expr) in pos_canon:
                return (arg_pos, y_expr)
    return None


def _collect_open_interval_guarded_vars(local_nodes: list[ast.AST]) -> dict[str, int]:
    guarded: dict[str, int] = {}
    for node in local_nodes:
        test = None
        if isinstance(node, ast.Assert):
            test = node.test
        elif (
            isinstance(node, ast.If)
            and node.body
            and isinstance(node.body[-1], (ast.Return, ast.Raise))
        ):
            test = node.test
        if test is None:
            continue
        for sub in [test, *list(_iter_local_nodes(test))]:
            if isinstance(sub, ast.Compare):
                operands = [sub.left, *sub.comparators]
                has_bound = any(_is_zero_or_one(op) for op in operands)
                if has_bound:
                    for op in operands:
                        if isinstance(op, ast.Name):
                            prev = guarded.get(op.id)
                            if prev is None or int(getattr(node, "lineno", 0)) < prev:
                                guarded[op.id] = int(getattr(node, "lineno", 0))
    return guarded


def _analyze_scope(scope: ast.AST, symbol: str) -> list[dict[str, Any]]:
    parent_map: dict[ast.AST, ast.AST] = {}
    local_nodes = list(_iter_local_nodes(scope))
    for node in [scope, *local_nodes]:
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                parent_map[child] = node

    var_history: dict[str, list[tuple[int, bool, bool]]] = {}
    events = [n for n in local_nodes if isinstance(n, (ast.Assign, ast.AnnAssign, ast.Expr))]
    events.sort(key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))

    for ev in events:
        if isinstance(ev, (ast.Assign, ast.AnnAssign)):
            targets = ev.targets if isinstance(ev, ast.Assign) else [ev.target]
            val = ev.value
            if val is None:
                continue
            is_sig = _is_sigmoid_rhs(val)
            is_bnd = _rhs_has_clamp(val) or _is_stabilized_expr(val)
            for t in targets:
                if isinstance(t, ast.Name):
                    var_history.setdefault(t.id, []).append((ev.lineno, is_sig, is_bnd))
                elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                    var_history.setdefault(t.value.id, []).append((ev.lineno, False, True))
        elif isinstance(ev, ast.Expr) and isinstance(ev.value, ast.Call):
            call = ev.value
            if isinstance(call.func, ast.Attribute) and call.func.attr in (
                "clamp_",
                "clamp_min_",
                "clamp_max_",
            ):
                if isinstance(call.func.value, ast.Name):
                    var_history.setdefault(call.func.value.id, []).append((ev.lineno, False, True))

    guarded_vars = _collect_open_interval_guarded_vars(local_nodes)

    def _var_state_before(name: str, lineno: int) -> tuple[bool, bool]:
        is_sig = False
        is_bnd = False
        g_line = guarded_vars.get(name)
        if g_line is not None and g_line < lineno:
            is_bnd = True
        for ln, s, b in var_history.get(name, []):
            if ln < lineno:
                if b:
                    is_bnd = True
                    is_sig = False
                elif s:
                    is_sig = True
                    is_bnd = False
        return is_sig, is_bnd

    def _inside_guard_call(node: ast.AST) -> bool:
        cur: ast.AST | None = node
        for _ in range(6):
            cur = parent_map.get(cur) if cur is not None else None
            if cur is None:
                break
            if isinstance(cur, ast.Call) and _call_name(cur) in ("nan_to_num", "where"):
                return True
        return False

    findings: list[dict[str, Any]] = []
    seen_locs: set[tuple[int, int]] = set()

    for node in local_nodes:
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            if isinstance(node.op, ast.Sub) and not _is_negated_product(node.left):
                continue
            matched = _match_bce_pair(node.left, node.right)
            if matched is None:
                continue
            p_expr, _y_expr = matched
            if _inside_guard_call(node) or isinstance(p_expr, ast.Constant):
                continue

            is_sig = _is_sigmoid_rhs(p_expr)
            is_bnd = _rhs_has_clamp(p_expr)
            if isinstance(p_expr, ast.Name):
                s_var, b_var = _var_state_before(p_expr.id, node.lineno)
                is_sig = is_sig or s_var
                is_bnd = is_bnd or b_var

            if is_bnd:
                continue

            loc = (node.lineno, node.col_offset)
            if loc in seen_locs:
                continue
            seen_locs.add(loc)
            conf = "high" if is_sig else "medium"
            extra = " (from sigmoid/expit saturation to 0.0/1.0)" if is_sig else ""
            findings.append(
                {
                    "line": node.lineno,
                    "col": node.col_offset,
                    "symbol": symbol,
                    "confidence": conf,
                    "message": (
                        f"Unstabilized binary cross-entropy `y * log(p) + (1 - y) * log(1 - p)` on "
                        f"unclipped probabilities{extra} evaluates `0.0 * (-inf) = NaN` at p in {{0, 1}}; "
                        "use log-domain `logaddexp(0, logits) - y * logits` or clip `p` to `[eps, 1 - eps]`."
                    ),
                }
            )
    return findings


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    if _imports_only_symbolic(tree):
        return []

    findings: list[dict[str, Any]] = []
    findings.extend(_analyze_scope(tree, "<module>"))

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.stack.append(node.name)
            findings.extend(_analyze_scope(node, ".".join(self.stack)))
            self.generic_visit(node)
            self.stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.stack.append(node.name)
            findings.extend(_analyze_scope(node, ".".join(self.stack)))
            self.generic_visit(node)
            self.stack.pop()

    _Visitor().visit(tree)
    return findings


SELF_TEST_POSITIVES = [
    """
import numpy as np
from scipy.special import expit

def bce_loss(logits, y):
    probs = expit(logits)
    return -(np.log(probs) * y + np.log(1.0 - probs) * (1.0 - y)).sum()
""",
    """
import torch

def manual_bce(p, target):
    return -(target * p.log() + (1 - target) * (1 - p).log()).mean()
""",
    """
import numpy as np

def logistic_nll(z, y):
    p = 1.0 / (1.0 + np.exp(-z))
    return -y * np.log(p) - (1.0 - y) * np.log(1.0 - p)
""",
]

SELF_TEST_NEGATIVES = [
    """
import numpy as np

def stable_bce(logits, y):
    return (np.logaddexp(0.0, logits) - y * logits).sum()
""",
    """
import numpy as np
from scipy.special import expit

def clipped_bce(logits, y, eps=1e-7):
    probs = np.clip(expit(logits), eps, 1.0 - eps)
    return -(np.log(probs) * y + np.log(1.0 - probs) * (1.0 - y)).sum()
""",
    """
import numpy as np

def eps_bce(p, y, eps=1e-12):
    return -(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)).mean()
""",
    """
import torch

def inplace_clamped_bce(logits, y):
    probs = torch.sigmoid(logits)
    probs.clamp_(1e-6, 1.0 - 1e-6)
    return -(y * probs.log() + (1.0 - y) * (1.0 - probs).log()).mean()
""",
    """
import sympy as sp

def symbolic_bce(p, y):
    return -(y * sp.log(p) + (1 - y) * sp.log(1 - p))
""",
    """
import numpy as np

def subscript_clamped_bce(logits, y):
    p = 1.0 / (1.0 + np.exp(-logits))
    p[p < 1e-7] = 1e-7
    p[p > 1.0 - 1e-7] = 1.0 - 1e-7
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean()
""",
]
