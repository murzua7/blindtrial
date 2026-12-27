"""Static detector for in-place true-division subscript writes before a late float cast."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from typing import Any

DETECTOR_ID: str = "d16_inplace_div_before_float_cast"
TITLE: str = "In-Place True Division on Uncast Tensor/Array Before Late Float Cast"
FAILURE_CLASS: str = "silent_integer_truncation"

_STANDARD_FLOAT_METHODS: frozenset[str] = frozenset({"float", "double"})
_ALL_FLOAT_METHODS: frozenset[str] = frozenset({"float", "double", "half", "bfloat16"})
_STANDARD_FLOAT_DTYPE_TOKENS: tuple[str, ...] = (
    "float32",
    "float64",
    "float_",
    "double",
    "FloatTensor",
    "DoubleTensor",
)
_INT_DTYPE_EXACT: frozenset[str] = frozenset(
    {
        "int",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "intp",
        "intc",
        "int_",
        "long",
        "short",
        "byte",
        "inttensor",
        "longtensor",
        "bytetensor",
        "shorttensor",
        "i1",
        "i2",
        "i4",
        "i8",
        "u1",
        "u2",
        "u4",
        "u8",
    }
)
_DEFAULT_FLOAT_ALLOCATORS: frozenset[str] = frozenset(
    {
        "zeros",
        "ones",
        "empty",
        "randn",
        "rand",
        "linspace",
        "logspace",
        "eye",
        "normal",
        "uniform",
    }
)
_COPY_CONSTRUCTORS: frozenset[str] = frozenset({"clone", "copy", "deepcopy"})
_VIEW_METHODS: frozenset[str] = frozenset(
    {"detach", "contiguous", "reshape", "view", "squeeze", "unsqueeze"}
)
_TRUNC_WRAPPERS: frozenset[str] = frozenset({"int", "round", "floor", "ceil", "long"})
_NON_TENSOR_ANNOTATIONS: frozenset[str] = frozenset(
    {"list", "dict", "set", "MutableMapping", "Mapping", "Sequence", "DataFrame", "Series"}
)
_TRY_NODES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return ""


def _ann_leaf(ann: ast.expr | None) -> str:
    if ann is None:
        return ""
    cur: ast.expr = ann
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id
    if isinstance(cur, ast.Attribute):
        return cur.attr
    return ""


def _is_standard_float_dtype(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "float" or any(tok in node.id for tok in _STANDARD_FLOAT_DTYPE_TOKENS)
    if isinstance(node, ast.Attribute):
        return node.attr == "float" or any(tok in node.attr for tok in _STANDARD_FLOAT_DTYPE_TOKENS)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        lo = node.value.lower().lstrip("<>|=!")
        return lo in ("float", "float32", "float64", "double", "f4", "f8")
    return False


def _is_any_float_dtype(node: ast.expr) -> bool:
    if _is_standard_float_dtype(node):
        return True
    if isinstance(node, ast.Name):
        lo = node.id.lower()
        return "float" in lo or "half" in lo
    if isinstance(node, ast.Attribute):
        lo = node.attr.lower()
        return "float" in lo or "half" in lo
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        lo = node.value.lower().lstrip("<>|=!")
        return "float" in lo or "half" in lo or lo in ("f2", "f4", "f8")
    return False


def _is_int_dtype(node: ast.expr) -> bool:
    raw = ""
    if isinstance(node, ast.Name):
        raw = node.id
    elif isinstance(node, ast.Attribute):
        raw = node.attr
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        raw = node.value
    if not raw:
        return False
    return raw.lower().lstrip("<>|=!") in _INT_DTYPE_EXACT


def _root_var_name(node: ast.expr) -> str | None:
    cur = node
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _is_string_subscript(target: ast.Subscript) -> bool:
    return isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str)


def _iter_expr_calls(node: ast.AST | None) -> Iterator[ast.Call]:
    if node is None:
        return
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(cur, ast.Call):
            yield cur
        stack.extend(ast.iter_child_nodes(cur))


def _expr_has_true_div(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Call) and _call_name(expr) in _TRUNC_WRAPPERS:
        return False
    stack: list[ast.AST] = [expr]
    while stack:
        sub = stack.pop()
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
            return True
        if isinstance(sub, ast.Call) and _call_name(sub) in (
            "div",
            "divide",
            "true_divide",
        ):
            has_int_mode = any(
                kw.arg == "rounding_mode"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value in ("floor", "trunc")
                for kw in sub.keywords
            )
            if not has_int_mode:
                return True
        stack.extend(ast.iter_child_nodes(sub))
    return False


def _is_late_float_cast_of(call: ast.Call, var: str, explicit_int: bool) -> bool:
    fn = call.func
    dtype_pred = _is_any_float_dtype if explicit_int else _is_standard_float_dtype
    method_set = _ALL_FLOAT_METHODS if explicit_int else _STANDARD_FLOAT_METHODS

    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == var:
        if fn.attr in method_set:
            return True
        if fn.attr in ("to", "astype", "type"):
            if any(dtype_pred(a) for a in call.args):
                return True
            if any(kw.arg == "dtype" and dtype_pred(kw.value) for kw in call.keywords):
                return True
    elif _call_name(call) in ("as_tensor", "tensor", "asarray", "array") and call.args:
        if isinstance(call.args[0], ast.Name) and call.args[0].id == var:
            if len(call.args) >= 2 and dtype_pred(call.args[1]):
                return True
            if any(kw.arg == "dtype" and dtype_pred(kw.value) for kw in call.keywords):
                return True
    return False


def _rhs_guarantees_float(rhs: ast.expr) -> bool:
    for sub in _iter_expr_calls(rhs):
        name = _call_name(sub)
        if name in _ALL_FLOAT_METHODS:
            return True
        if name in ("to", "astype", "type"):
            if any(_is_any_float_dtype(a) for a in sub.args) or any(
                kw.arg == "dtype" and _is_any_float_dtype(kw.value) for kw in sub.keywords
            ):
                return True
        if name in _DEFAULT_FLOAT_ALLOCATORS:
            has_int = any(kw.arg == "dtype" and _is_int_dtype(kw.value) for kw in sub.keywords)
            if not has_int:
                return True
        if name in ("tensor", "as_tensor", "array", "asarray"):
            if len(sub.args) >= 2 and _is_any_float_dtype(sub.args[1]):
                return True
            if any(kw.arg == "dtype" and _is_any_float_dtype(kw.value) for kw in sub.keywords):
                return True
        if name == "full":
            has_int = any(kw.arg == "dtype" and _is_int_dtype(kw.value) for kw in sub.keywords)
            if any(kw.arg == "dtype" and _is_any_float_dtype(kw.value) for kw in sub.keywords):
                return True
            if (
                not has_int
                and len(sub.args) >= 2
                and isinstance(sub.args[1], ast.Constant)
                and isinstance(sub.args[1].value, float)
            ):
                return True
    return False


def _rhs_origin_kind(rhs: ast.expr, maybe_int: dict[str, bool]) -> bool | None:
    if _rhs_guarantees_float(rhs):
        return None
    if isinstance(rhs, ast.Name) and rhs.id in maybe_int:
        return maybe_int[rhs.id]
    if isinstance(rhs, ast.Subscript):
        rv = _root_var_name(rhs)
        if rv in maybe_int:
            return maybe_int[rv]
    if isinstance(rhs, ast.Call):
        name = _call_name(rhs)
        if any(kw.arg == "dtype" and _is_int_dtype(kw.value) for kw in rhs.keywords):
            return True
        if name in _COPY_CONSTRUCTORS or name in _VIEW_METHODS:
            if isinstance(rhs.func, ast.Attribute) and isinstance(rhs.func.value, ast.Name):
                src = rhs.func.value.id
                return maybe_int.get(src, False)
            if rhs.args and isinstance(rhs.args[0], ast.Name):
                src = rhs.args[0].id
                return maybe_int.get(src, False)
            return False
        if name.endswith("_like") and rhs.args and isinstance(rhs.args[0], ast.Name):
            src = rhs.args[0].id
            if src in maybe_int:
                return maybe_int[src]
        if name in ("array", "asarray", "tensor", "as_tensor") and rhs.args:
            if isinstance(rhs.args[0], ast.Name) and rhs.args[0].id in maybe_int:
                return maybe_int[rhs.args[0].id]
    return None


def _test_checks_float_dtype(test: ast.expr) -> bool:
    for sub in ast.walk(test):
        if isinstance(sub, ast.Attribute) and sub.attr in ("is_floating_point", "dtype"):
            return True
        if isinstance(sub, ast.Name) and sub.id == "is_floating_point":
            return True
    return False


def _analyze_function(func: ast.FunctionDef | ast.AsyncFunctionDef, scope: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    pos_args = func.args.posonlyargs + func.args.args + func.args.kwonlyargs
    maybe_int: dict[str, bool] = {}
    for arg in pos_args:
        if arg.arg in ("self", "cls"):
            continue
        if _ann_leaf(arg.annotation) in _NON_TENSOR_ANNOTATIONS:
            continue
        maybe_int[arg.arg] = False

    div_writes: dict[str, tuple[int, int]] = {}
    reported: set[tuple[str, int]] = set()

    def _check_expr_casts(
        expr: ast.AST | None,
        cur_maybe: dict[str, bool],
        cur_writes: dict[str, tuple[int, int]],
    ) -> None:
        if not cur_writes or expr is None:
            return
        for sub in _iter_expr_calls(expr):
            for var in list(cur_writes.keys()):
                if _is_late_float_cast_of(sub, var, cur_maybe.get(var, False)):
                    wline, wcol = cur_writes.pop(var)
                    if (var, wline) not in reported:
                        reported.add((var, wline))
                        findings.append(
                            {
                                "line": wline,
                                "col": wcol,
                                "symbol": scope,
                                "confidence": "high",
                                "message": (
                                    f"In-place true division into subscripted `{var}` "
                                    f"at line {wline} occurs before `{var}` is cast to "
                                    f"float at line {sub.lineno}; integer inputs will "
                                    "silently truncate fractional quotients toward zero."
                                ),
                            }
                        )
                    cur_maybe.pop(var, None)

    def _scan_block(
        stmts: list[ast.stmt],
        cur_maybe: dict[str, bool],
        cur_writes: dict[str, tuple[int, int]],
    ) -> tuple[dict[str, bool], dict[str, tuple[int, int]]]:
        cur_maybe = dict(cur_maybe)
        cur_writes = dict(cur_writes)
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue

            if isinstance(st, ast.Assign):
                _check_expr_casts(st.value, cur_maybe, cur_writes)
                for target in st.targets:
                    if isinstance(target, ast.Name):
                        v = target.id
                        cur_writes.pop(v, None)
                        kind = _rhs_origin_kind(st.value, cur_maybe)
                        if kind is None:
                            cur_maybe.pop(v, None)
                        else:
                            cur_maybe[v] = kind
                    elif isinstance(target, ast.Subscript):
                        _check_expr_casts(target.slice, cur_maybe, cur_writes)
                        if not _is_string_subscript(target):
                            v_opt: str | None = _root_var_name(target)
                            if v_opt is not None:
                                v = v_opt
                            if v_opt is not None and v in cur_maybe and _expr_has_true_div(st.value):
                                cur_writes.setdefault(v, (st.lineno, st.col_offset))
            elif isinstance(st, ast.AnnAssign):
                if st.value is not None:
                    _check_expr_casts(st.value, cur_maybe, cur_writes)
                    if isinstance(st.target, ast.Name):
                        v = st.target.id
                        cur_writes.pop(v, None)
                        kind = _rhs_origin_kind(st.value, cur_maybe)
                        if kind is None:
                            cur_maybe.pop(v, None)
                        else:
                            cur_maybe[v] = kind
                    elif isinstance(st.target, ast.Subscript):
                        _check_expr_casts(st.target.slice, cur_maybe, cur_writes)
                        if not _is_string_subscript(st.target):
                            v_opt = _root_var_name(st.target)
                            if v_opt is not None:
                                v = v_opt
                            if v_opt is not None and v in cur_maybe and _expr_has_true_div(st.value):
                                cur_writes.setdefault(v, (st.lineno, st.col_offset))
            elif isinstance(st, ast.AugAssign):
                _check_expr_casts(st.value, cur_maybe, cur_writes)
                if isinstance(st.target, ast.Subscript) and isinstance(st.op, ast.Div):
                    _check_expr_casts(st.target.slice, cur_maybe, cur_writes)
                    if not _is_string_subscript(st.target):
                        v_opt = _root_var_name(st.target)
                        if v_opt is not None:
                            v = v_opt
                        if v_opt is not None and v in cur_maybe:
                            cur_writes.setdefault(v, (st.lineno, st.col_offset))
            elif isinstance(st, ast.If):
                _check_expr_casts(st.test, cur_maybe, cur_writes)
                m1, w1 = _scan_block(st.body, cur_maybe, cur_writes)
                m2, w2 = _scan_block(st.orelse, cur_maybe, cur_writes)
                if not st.orelse and _test_checks_float_dtype(st.test):
                    for v in list(cur_maybe):
                        if v not in m1:
                            m2.pop(v, None)
                cur_maybe = {**m1, **m2}
                cur_writes = {**w1, **w2}
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _check_expr_casts(st.iter, cur_maybe, cur_writes)
                cur_maybe, cur_writes = _scan_block(st.body, cur_maybe, cur_writes)
                if st.orelse:
                    _scan_block(st.orelse, cur_maybe, cur_writes)
            elif isinstance(st, ast.While):
                _check_expr_casts(st.test, cur_maybe, cur_writes)
                cur_maybe, cur_writes = _scan_block(st.body, cur_maybe, cur_writes)
                if st.orelse:
                    _scan_block(st.orelse, cur_maybe, cur_writes)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    _check_expr_casts(item.context_expr, cur_maybe, cur_writes)
                cur_maybe, cur_writes = _scan_block(st.body, cur_maybe, cur_writes)
            elif isinstance(st, _TRY_NODES):
                cur_maybe, cur_writes = _scan_block(st.body, cur_maybe, cur_writes)
                for h in st.handlers:
                    _scan_block(h.body, cur_maybe, cur_writes)
                if st.orelse:
                    _scan_block(st.orelse, cur_maybe, cur_writes)
                if st.finalbody:
                    cur_maybe, cur_writes = _scan_block(st.finalbody, cur_maybe, cur_writes)
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                _check_expr_casts(st.subject, cur_maybe, cur_writes)
                merged_m: dict[str, bool] = {}
                merged_w: dict[str, tuple[int, int]] = {}
                for case in st.cases:
                    cm, cw = _scan_block(case.body, cur_maybe, cur_writes)
                    merged_m.update(cm)
                    merged_w.update(cw)
                if st.cases:
                    cur_maybe, cur_writes = merged_m, merged_w
            else:
                _check_expr_casts(st, cur_maybe, cur_writes)
        return cur_maybe, cur_writes

    _scan_block(func.body, maybe_int, div_writes)
    return findings


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        return []

    findings: list[dict[str, Any]] = []

    def _walk(node: ast.AST, scope: str) -> None:
        if isinstance(node, ast.ClassDef):
            next_scope = f"{scope}.{node.name}" if scope != "<module>" else node.name
            for child in node.body:
                _walk(child, next_scope)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            next_scope = f"{scope}.{node.name}" if scope != "<module>" else node.name
            findings.extend(_analyze_function(node, next_scope))
            for child in node.body:
                _walk(child, next_scope)
            return
        for ch_node in ast.iter_child_nodes(node):
            _walk(ch_node, scope)

    _walk(tree, "<module>")
    return findings


SELF_TEST_POSITIVES: list[str] = [
    """
def normalize_coords(coords_input, image_size):
    coords = coords_input.clone()
    coords[:, :, 0] = coords[:, :, 0] / image_size[1]
    coords[:, :, 1] = coords[:, :, 1] / image_size[0]
    return encode(coords.to(torch.float))
""",
    """
def scale_boxes(boxes_in, w, h):
    boxes = np.copy(boxes_in)
    boxes[:, 0::2] /= w
    boxes[:, 1::2] /= h
    return boxes.astype(np.float32)
""",
    """
def normalize_grid(n):
    grid = torch.zeros((n, 2), dtype=torch.int64)
    grid[:, 0] = grid[:, 0] / n
    return grid.float()
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """
def normalize_coords_fixed(coords_input, image_size):
    coords = coords_input.clone().to(torch.float)
    coords[:, :, 0] = coords[:, :, 0] / image_size[1]
    coords[:, :, 1] = coords[:, :, 1] / image_size[0]
    return encode(coords)
""",
    """
def scale_float_buffer(n, scale):
    buf = np.zeros((n, 2))
    buf[:, 0] = buf[:, 0] / scale
    return buf.astype(np.float32)
""",
    """
def floor_divide_indices(idx_in, stride):
    idx = idx_in.clone()
    idx[:, 0] = idx[:, 0] // stride
    return idx.float()
""",
    """
def mixed_precision_cast(x_in, scale):
    x = x_in.clone()
    x[:, 0] = x[:, 0] / scale
    return x.half()
""",
    """
def reassigned_in_branch(x_in, s, cond):
    x = x_in.clone()
    x[:, 0] = x[:, 0] / s
    if cond:
        x = torch.zeros((4, 2))
        return x.float()
    return x
""",
    """
def guarded_dtype(x_in, s):
    x = x_in.clone()
    if not x.is_floating_point():
        x = x.float()
    x[:, 0] = x[:, 0] / s
    return x.double()
""",
    """
def dict_div(d: dict, n):
    d["loss"] = d["loss"] / n
    return np.asarray(d, dtype=np.float32)
""",
]
