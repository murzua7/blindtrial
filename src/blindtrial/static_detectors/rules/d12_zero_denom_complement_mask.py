"""Static AST detector for signed-denominator division partitioned by complement mask (~neg) admitting 0/0 NaN."""

from __future__ import annotations

import ast
from typing import Any

DETECTOR_ID = "d12_zero_denom_complement_mask"
TITLE = "Unfiltered Division Partitioned by Strict-Sign Complement Mask (~neg) Admitting Zero-Denominator NaN"
FAILURE_CLASS = "identity_violation"

_DIV_CALLS = frozenset({"div", "divide", "true_divide"})
_NOT_CALLS = frozenset({"logical_not", "bitwise_not"})
_GUARD_CALLS = frozenset(
    {
        "nonzero",
        "where",
        "clip",
        "clamp",
        "maximum",
        "minimum",
        "isclose",
        "isnan",
        "isfinite",
        "nan_to_num",
    }
)
_SAFE_DENOM_CALLS = frozenset({"clip", "clamp", "maximum", "exp"})
_ABS_CALLS = frozenset({"abs", "fabs", "absolute"})
_LT_CALLS = frozenset({"lt", "less"})
_GT_CALLS = frozenset({"gt", "greater"})
_LE_CALLS = frozenset({"le", "less_equal"})
_GE_CALLS = frozenset({"ge", "greater_equal"})
_TRY_NODES: tuple[type[ast.AST], ...] = (
    (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
)


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _is_zero_const(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value == 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_zero_const(node.operand)
    return False


def _is_nonzero_const(node: ast.AST) -> bool:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value != 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_nonzero_const(node.operand)
    return False


def _is_positive_const(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value > 0
    )


def _is_safe_nonzero_denom(node: ast.AST) -> bool:
    if _is_nonzero_const(node):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        if _is_positive_const(node.right) or _is_positive_const(node.left):
            return True
    if isinstance(node, ast.Call) and _call_name(node) in _SAFE_DENOM_CALLS:
        return True
    return False


def _extract_strict_sign_cmp(node: ast.AST) -> tuple[str, str] | None:
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        op = node.ops[0]
        left, right = node.left, node.comparators[0]
        if isinstance(op, ast.Lt) and _is_zero_const(right):
            return ast.unparse(left), "<"
        if isinstance(op, ast.Gt) and _is_zero_const(right):
            return ast.unparse(left), ">"
        if isinstance(op, ast.Gt) and _is_zero_const(left):
            return ast.unparse(right), "<"
        if isinstance(op, ast.Lt) and _is_zero_const(left):
            return ast.unparse(right), ">"
    if isinstance(node, ast.Call) and len(node.args) == 2:
        cname = _call_name(node)
        if cname in _LT_CALLS and _is_zero_const(node.args[1]):
            return ast.unparse(node.args[0]), "<"
        if cname in _GT_CALLS and _is_zero_const(node.args[1]):
            return ast.unparse(node.args[0]), ">"
        if cname in _GT_CALLS and _is_zero_const(node.args[0]):
            return ast.unparse(node.args[1]), "<"
        if cname in _LT_CALLS and _is_zero_const(node.args[0]):
            return ast.unparse(node.args[1]), ">"
    return None


def _extract_nonstrict_sign_cmp(node: ast.AST) -> tuple[str, str] | None:
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        op = node.ops[0]
        left, right = node.left, node.comparators[0]
        if isinstance(op, ast.LtE) and _is_zero_const(right):
            return ast.unparse(left), "<="
        if isinstance(op, ast.GtE) and _is_zero_const(right):
            return ast.unparse(left), ">="
        if isinstance(op, ast.GtE) and _is_zero_const(left):
            return ast.unparse(right), "<="
        if isinstance(op, ast.LtE) and _is_zero_const(left):
            return ast.unparse(right), ">="
    if isinstance(node, ast.Call) and len(node.args) == 2:
        cname = _call_name(node)
        if cname in _LE_CALLS and _is_zero_const(node.args[1]):
            return ast.unparse(node.args[0]), "<="
        if cname in _GE_CALLS and _is_zero_const(node.args[1]):
            return ast.unparse(node.args[0]), ">="
        if cname in _GE_CALLS and _is_zero_const(node.args[0]):
            return ast.unparse(node.args[1]), "<="
        if cname in _LE_CALLS and _is_zero_const(node.args[0]):
            return ast.unparse(node.args[1]), ">="
    return None


def _is_complement_of(node: ast.AST, mask_var: str) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
        return isinstance(node.operand, ast.Name) and node.operand.id == mask_var
    if isinstance(node, ast.Call) and _call_name(node) in _NOT_CALLS:
        if (
            len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == mask_var
        ):
            return True
    return False


def _abs_target_src(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call) and _call_name(node) in _ABS_CALLS:
        if len(node.args) == 1:
            return ast.unparse(node.args[0])
        if len(node.args) == 0 and isinstance(node.func, ast.Attribute):
            return ast.unparse(node.func.value)
    return None


def _walk_no_nested(root: ast.AST) -> Any:
    stack = [root]
    while stack:
        cur = stack.pop()
        yield cur
        for child in ast.iter_child_nodes(cur):
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                stack.append(child)


def _collect_guards(node: ast.AST, guarded: set[str]) -> None:
    for sub in _walk_no_nested(node):
        if isinstance(sub, ast.Compare) and len(sub.ops) == 1 and len(sub.comparators) == 1:
            op = sub.ops[0]
            left, right = sub.left, sub.comparators[0]
            if isinstance(op, (ast.NotEq, ast.Eq)):
                if _is_zero_const(right):
                    guarded.add(ast.unparse(left))
                elif _is_zero_const(left):
                    guarded.add(ast.unparse(right))
            elif isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)):
                lt = _abs_target_src(left)
                if lt is not None:
                    guarded.add(lt)
                rt = _abs_target_src(right)
                if rt is not None:
                    guarded.add(rt)
        elif isinstance(sub, ast.Call) and _call_name(sub) in _GUARD_CALLS:
            for a in sub.args:
                guarded.add(ast.unparse(a))
                for inner in _walk_no_nested(a):
                    if isinstance(inner, (ast.Name, ast.Attribute)):
                        guarded.add(ast.unparse(inner))


def _enclosing_symbol(parent_map: dict[ast.AST, ast.AST], target: ast.AST) -> str:
    cur: ast.AST | None = target
    parts: list[str] = []
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            parts.append(cur.name)
        cur = parent_map.get(cur)
    return ".".join(reversed(parts)) if parts else "<module>"


def _analyze_function(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    symbol: str,
    findings: list[dict[str, Any]],
) -> None:
    reported: set[tuple[int, int]] = set()

    def scan_expr(
        expr: ast.AST,
        ratio_denoms: dict[str, str],
        strict_masks: dict[str, tuple[str, str]],
        guarded: set[str],
    ) -> None:
        local_guarded = set(guarded)
        _collect_guards(expr, local_guarded)
        if not ratio_denoms:
            return
        for node in _walk_no_nested(expr):
            if not isinstance(node, ast.Subscript) or not isinstance(node.ctx, ast.Load):
                continue
            if not (isinstance(node.value, ast.Name) and node.value.id in ratio_denoms):
                continue
            ratio_var = node.value.id
            den_src = ratio_denoms[ratio_var]
            if den_src in local_guarded or ratio_var in local_guarded:
                continue

            key = (node.lineno, node.col_offset)
            matched = False
            for mask_var, (mask_den, op_str) in strict_masks.items():
                if mask_den == den_src and _is_complement_of(node.slice, mask_var):
                    if key not in reported:
                        reported.add(key)
                        findings.append(
                            {
                                "line": node.lineno,
                                "col": node.col_offset,
                                "symbol": symbol,
                                "confidence": "high",
                                "message": (
                                    f"Complement mask `{ast.unparse(node.slice)}` on `{ratio_var}` "
                                    f"(where `{mask_var} = ({den_src} {op_str} 0)` and `{ratio_var}` divides by `{den_src}`) "
                                    f"includes `{den_src} == 0` entries, admitting `0/0 = NaN` or `inf` into `{ast.unparse(node)}`."
                                ),
                            }
                        )
                    matched = True
                    break

            if not matched:
                ns_cmp = _extract_nonstrict_sign_cmp(node.slice)
                if ns_cmp is not None and ns_cmp[0] == den_src:
                    if key not in reported:
                        reported.add(key)
                        findings.append(
                            {
                                "line": node.lineno,
                                "col": node.col_offset,
                                "symbol": symbol,
                                "confidence": "high",
                                "message": (
                                    f"Non-strict mask `{ast.unparse(node.slice)}` on `{ratio_var}` (which divides by `{den_src}`) "
                                    f"includes `{den_src} == 0` entries, admitting `0/0 = NaN` or `inf`."
                                ),
                            }
                        )

    def handle_assign(
        tgt: ast.AST,
        val: ast.AST,
        ratio_denoms: dict[str, str],
        strict_masks: dict[str, tuple[str, str]],
        guarded: set[str],
    ) -> None:
        scan_expr(val, ratio_denoms, strict_masks, guarded)
        _collect_guards(val, guarded)
        tgt_src = ast.unparse(tgt)
        if _is_safe_nonzero_denom(val) or (
            isinstance(val, ast.Call) and _call_name(val) in _GUARD_CALLS
        ):
            guarded.add(tgt_src)
        if isinstance(tgt, ast.Name):
            var = tgt.id
            if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Div):
                if not _is_safe_nonzero_denom(val.right):
                    ratio_denoms[var] = ast.unparse(val.right)
                else:
                    ratio_denoms.pop(var, None)
            elif isinstance(val, ast.Call) and _call_name(val) in _DIV_CALLS and len(val.args) >= 2:
                if not _is_safe_nonzero_denom(val.args[1]):
                    ratio_denoms[var] = ast.unparse(val.args[1])
                else:
                    ratio_denoms.pop(var, None)
            else:
                ratio_denoms.pop(var, None)

            cmp_info = _extract_strict_sign_cmp(val)
            if cmp_info is not None:
                strict_masks[var] = cmp_info
            else:
                strict_masks.pop(var, None)

    def visit_block(
        stmts: list[ast.stmt],
        ratio_denoms: dict[str, str],
        strict_masks: dict[str, tuple[str, str]],
        guarded: set[str],
    ) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.Assign):
                if len(st.targets) == 1:
                    handle_assign(st.targets[0], st.value, ratio_denoms, strict_masks, guarded)
                else:
                    scan_expr(st.value, ratio_denoms, strict_masks, guarded)
                    _collect_guards(st.value, guarded)
                continue
            if isinstance(st, ast.AnnAssign) and st.value is not None:
                handle_assign(st.target, st.value, ratio_denoms, strict_masks, guarded)
                continue
            if isinstance(st, ast.If):
                scan_expr(st.test, ratio_denoms, strict_masks, guarded)
                branch_guarded = set(guarded)
                _collect_guards(st.test, branch_guarded)
                visit_block(st.body, dict(ratio_denoms), dict(strict_masks), set(branch_guarded))
                visit_block(st.orelse, dict(ratio_denoms), dict(strict_masks), set(branch_guarded))
                continue
            if isinstance(st, (ast.For, ast.AsyncFor)):
                scan_expr(st.iter, ratio_denoms, strict_masks, guarded)
                visit_block(st.body, dict(ratio_denoms), dict(strict_masks), set(guarded))
                visit_block(st.orelse, dict(ratio_denoms), dict(strict_masks), set(guarded))
                continue
            if isinstance(st, ast.While):
                scan_expr(st.test, ratio_denoms, strict_masks, guarded)
                branch_guarded = set(guarded)
                _collect_guards(st.test, branch_guarded)
                visit_block(st.body, dict(ratio_denoms), dict(strict_masks), set(branch_guarded))
                visit_block(st.orelse, dict(ratio_denoms), dict(strict_masks), set(guarded))
                continue
            if isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    scan_expr(item.context_expr, ratio_denoms, strict_masks, guarded)
                visit_block(st.body, ratio_denoms, strict_masks, guarded)
                continue
            if isinstance(st, _TRY_NODES):
                visit_block(getattr(st, "body", []), dict(ratio_denoms), dict(strict_masks), set(guarded))
                for h in getattr(st, "handlers", []):
                    visit_block(h.body, dict(ratio_denoms), dict(strict_masks), set(guarded))
                visit_block(getattr(st, "orelse", []), dict(ratio_denoms), dict(strict_masks), set(guarded))
                visit_block(getattr(st, "finalbody", []), dict(ratio_denoms), dict(strict_masks), set(guarded))
                continue
            scan_expr(st, ratio_denoms, strict_masks, guarded)
            _collect_guards(st, guarded)

    visit_block(func.body, {}, {}, set())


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
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _analyze_function(node, _enclosing_symbol(parent_map, node), findings)
    findings.sort(key=lambda f: (f["line"], f["col"]))
    return findings


SELF_TEST_POSITIVES = [
    """
class LinePolytope:
    def __init__(self, new_A, new_b):
        self.new_A = new_A
        tshlds = new_b / self.new_A
        neg = self.new_A < 0
        self.y_min = tshlds[neg].max()
        self.y_max = tshlds[~neg].min()
""",
    """
def interval_bounds(a, b):
    ratios = b / a
    lo = ratios[a < 0].max()
    hi = ratios[a >= 0].min()
    return lo, hi
""",
]

SELF_TEST_NEGATIVES = [
    """
class CleanLinePolytope:
    def __init__(self, new_A, new_b):
        self.new_A = new_A
        neg = self.new_A < 0
        pos = self.new_A > 0
        self.y_min = (new_b[neg] / self.new_A[neg]).max()
        self.y_max = (new_b[pos] / self.new_A[pos]).min()
""",
    """
def filtered_bounds(a, b):
    nz = a != 0
    a = a[nz]
    b = b[nz]
    tshlds = b / a
    neg = a < 0
    return tshlds[neg].max(), tshlds[~neg].min()
""",
    """
def intersected_bounds(a, b):
    tshlds = b / a
    neg = a < 0
    return tshlds[neg].max(), tshlds[~neg & (a != 0)].min()
""",
    """
import numpy as np

def guarded_denom(a, b):
    den = np.maximum(a, 1e-8)
    t = b / den
    neg = den < 0
    return t[~neg].min()
""",
    """
def overwrite_nonneg_store(a, b):
    ratios = b / a
    ratios[a >= 0] = 0.0
    return ratios
""",
    """
import numpy as np

def sanitized_ratio_reassigned(a, b):
    ratios = b / a
    ratios = np.nan_to_num(ratios, nan=0.0, posinf=0.0, neginf=0.0)
    neg = a < 0
    return ratios[~neg].min()
""",
]
