from __future__ import annotations

import ast
import math
from typing import Any

DETECTOR_ID: str = "d04_sliding_window_slice_before_append"
TITLE: str = "Sliding window sliced to [-W:] before .append(), retaining W+1 items instead of W"
FAILURE_CLASS: str = "formula_or_lag"

_CAPACITY_TOKENS = (
    "window",
    "maxlen",
    "max_len",
    "max_size",
    "maxsize",
    "buffer_size",
    "buf_size",
    "capacity",
    "limit",
    "history_len",
    "hist_len",
    "max_history",
)
_TRY_TYPES: tuple[type[ast.AST], ...] = tuple(
    t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None
)
_MATCH_TYPE = getattr(ast, "Match", None)


def _strip_ctx(node: ast.AST) -> str:
    return (
        ast.dump(node, include_attributes=False)
        .replace(", ctx=Load()", "")
        .replace(", ctx=Store()", "")
        .replace("ctx=Load()", "")
        .replace("ctx=Store()", "")
    )


def _const_num(node: ast.AST) -> float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        v = float(node.value)
        return v if math.isfinite(v) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v_opt = _const_num(node.operand)
        if v_opt is None:
            return None
        v = v_opt
        return -v if v is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_num(node.operand)
    return None


def _is_capacity_name(w_node: ast.AST) -> bool:
    if isinstance(w_node, ast.Name):
        low = w_node.id.lower()
        return any(tok in low for tok in _CAPACITY_TOKENS)
    if isinstance(w_node, ast.Attribute):
        low = w_node.attr.lower()
        return any(tok in low for tok in _CAPACITY_TOKENS)
    return False


def _extract_neg_tail_slice(stmt: ast.AST) -> tuple[str, ast.AST] | None:
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return None
    tgt, val = stmt.targets[0], stmt.value
    if not isinstance(val, ast.Subscript) or not isinstance(val.slice, ast.Slice):
        return None
    if val.slice.upper is not None or val.slice.step is not None or val.slice.lower is None:
        return None
    if _strip_ctx(tgt) != _strip_ctx(val.value):
        return None
    lower = val.slice.lower
    if isinstance(lower, ast.UnaryOp) and isinstance(lower.op, ast.USub):
        w_node = lower.operand
        if isinstance(w_node, ast.BinOp) and isinstance(w_node.op, ast.Sub):
            return None
        v = _const_num(w_node)
        if v is not None and v <= 0:
            return None
        return _strip_ctx(tgt), w_node
    return None


def _is_len_cmp_w(test: ast.AST, tgt_key: str, w_key: str) -> bool:
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    op = test.ops[0]
    left, right = test.left, test.comparators[0]

    def is_len_t(n: ast.AST) -> bool:
        return (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "len"
            and len(n.args) == 1
            and _strip_ctx(n.args[0]) == tgt_key
        )

    if is_len_t(left) and isinstance(op, (ast.GtE, ast.Gt, ast.Eq)) and _strip_ctx(right) == w_key:
        return True
    if is_len_t(right) and isinstance(op, (ast.LtE, ast.Lt, ast.Eq)) and _strip_ctx(left) == w_key:
        return True
    return False


def _is_append_on(stmt: ast.AST, tgt_key: str) -> bool:
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        fn = stmt.value.func
        if (
            isinstance(fn, ast.Attribute)
            and fn.attr == "append"
            and _strip_ctx(fn.value) == tgt_key
        ):
            return True
    return False


def _trims_or_rebinds(stmt: ast.AST, tgt_key: str) -> bool:
    for n in ast.walk(stmt):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if _strip_ctx(t) == tgt_key:
                    return True
        if isinstance(n, ast.Delete):
            for t in n.targets:
                if isinstance(t, ast.Subscript) and _strip_ctx(t.value) == tgt_key:
                    return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr in {"pop", "clear", "popleft"} and _strip_ctx(n.func.value) == tgt_key:
                return True
    return False


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []

    def check_stmts(stmts: list[ast.stmt], sym: str) -> None:
        for i, stmt in enumerate(stmts):
            matched: tuple[ast.stmt, str, ast.AST, str] | None = None
            if isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1:
                sl = _extract_neg_tail_slice(stmt.body[0])
                if sl is not None:
                    tgt_key, w_node = sl
                    if _is_len_cmp_w(stmt.test, tgt_key, _strip_ctx(w_node)):
                        matched = (stmt.body[0], tgt_key, w_node, "high")
            if matched is None:
                sl = _extract_neg_tail_slice(stmt)
                if sl is not None:
                    tgt_key, w_node = sl
                    if tgt_key.startswith("Attribute(value=Name(id='self')") and _is_capacity_name(
                        w_node
                    ):
                        matched = (stmt, tgt_key, w_node, "medium")

            if matched is not None:
                sl_node, tgt_key, w_node, conf = matched
                append_idx: int | None = None
                for j in range(i + 1, len(stmts)):
                    if _is_append_on(stmts[j], tgt_key):
                        append_idx = j
                        break
                    if _trims_or_rebinds(stmts[j], tgt_key):
                        break
                if append_idx is not None:
                    trimmed_after = any(
                        _trims_or_rebinds(stmts[k], tgt_key)
                        for k in range(append_idx + 1, len(stmts))
                    )
                    if not trimmed_after:
                        findings.append(
                            {
                                "line": sl_node.lineno,
                                "col": sl_node.col_offset,
                                "symbol": sym,
                                "confidence": conf,
                                "message": (
                                    f"Sliding window sliced to [-{ast.unparse(w_node)}:] before .append() "
                                    f"at line {stmts[append_idx].lineno} with no subsequent trim; at full capacity "
                                    f"the slice is a no-op and the window permanently retains W + 1 items."
                                ),
                            }
                        )

            for child_attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, child_attr, None)
                if isinstance(sub, list) and sub and isinstance(sub[0], ast.stmt):
                    next_sym = (
                        stmt.name
                        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                        else sym
                    )
                    check_stmts(sub, next_sym)
            if isinstance(stmt, _TRY_TYPES):
                for h in getattr(stmt, "handlers", []):
                    check_stmts(h.body, sym)
            elif _MATCH_TYPE is not None and isinstance(stmt, _MATCH_TYPE):
                for case in stmt.cases:
                    check_stmts(case.body, sym)

    check_stmts(tree.body, "<module>")
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
class RollingBuffer:
    def __init__(self, window_size):
        self.window = []
        self.window_size = window_size

    def append(self, val):
        if len(self.window) >= self.window_size:
            self.window = self.window[-self.window_size:]
        self.window.append(val)
""",
    """
def track_history(stream, max_len):
    buf = []
    out = []
    for x in stream:
        if len(buf) >= max_len:
            buf = buf[-max_len:]
        buf.append(x)
        out.append(sum(buf) / len(buf))
    return out
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
class RollingBufferFixed:
    def __init__(self, window_size):
        self.window = []
        self.window_size = window_size

    def append(self, val):
        self.window.append(val)
        if len(self.window) > self.window_size:
            self.window = self.window[-self.window_size:]
""",
    """
class RollingBufferPreTrim:
    def __init__(self, window_size):
        self.window = []
        self.window_size = window_size

    def append(self, val):
        if len(self.window) >= self.window_size:
            self.window = self.window[-(self.window_size - 1):]
        self.window.append(val)
""",
    """
def track_history_pop(stream, max_len):
    buf = []
    for x in stream:
        if len(buf) >= max_len:
            buf.pop(0)
        buf.append(x)
    return buf
""",
    """
def copy_recent_plus_current(history, k, curr):
    recent = history[-k:]
    recent.append(curr)
    return recent
""",
    """
class PairTracker:
    def __init__(self):
        self.pair = []

    def push(self, val):
        self.pair = self.pair[-1:]
        self.pair.append(val)
""",
]
