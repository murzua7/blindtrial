import ast
import re
from typing import Any

DETECTOR_ID = "d09_autograd_dropped_output_grad"
TITLE = "Unconsumed differentiable output gradient in custom torch.autograd.Function.backward"
FAILURE_CLASS = "identity_violation"

_NON_DIFF_NAME_RE = re.compile(
    r"(^|_)(ind|inds|idx|idxs|index|indices|mask|masks|argmax|argmin|argsort|"
    r"count|counts|len|lens|length|lengths|size|sizes|shape|shapes|offset|offsets|"
    r"seed|seeds|rng|philox|state|states|meta|info|flag|flags|id|ids|rank|step|"
    r"iter|done|num|n_.*|is_.*|has_.*|lse|logsumexp|cu_seqlens|max_seqlen|"
    r"cache|caches|kv_cache|past|stats|metrics|dtype|device|group|pg|comm|"
    r"stream|handle|work|ctx|module|model|fn|func|op|cfg|config|aux_info|debug|log|logs)$",
    re.IGNORECASE,
)

_NON_DIFF_CALLS = {
    "argmax",
    "argmin",
    "argsort",
    "nonzero",
    "arange",
    "randint",
    "randperm",
    "item",
    "tolist",
    "size",
    "numel",
    "dim",
    "ndimension",
    "detach",
    "bool",
    "long",
    "int",
    "short",
    "byte",
    "char",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "isnan",
    "isinf",
    "isfinite",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "equal",
    "all",
    "any",
    "bincount",
    "unique",
    "searchsorted",
    "bucketize",
    "logical_and",
    "logical_or",
    "logical_not",
    "logical_xor",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
}

_PAIR_VALUE_INDEX_CALLS = {
    "topk",
    "max",
    "min",
    "sort",
    "kthvalue",
    "median",
    "nanmedian",
    "mode",
    "cummax",
    "cummin",
}

_DIFF_FUNC_NAMES = {
    "relu",
    "gelu",
    "silu",
    "elu",
    "selu",
    "celu",
    "leaky_relu",
    "prelu",
    "rrelu",
    "glu",
    "mish",
    "softplus",
    "softsign",
    "hardswish",
    "hardsigmoid",
    "hardtanh",
    "sigmoid",
    "tanh",
    "softmax",
    "log_softmax",
    "gumbel_softmax",
    "linear",
    "bilinear",
    "conv1d",
    "conv2d",
    "conv3d",
    "conv_transpose1d",
    "conv_transpose2d",
    "conv_transpose3d",
    "layer_norm",
    "rms_norm",
    "batch_norm",
    "group_norm",
    "instance_norm",
    "normalize",
    "dropout",
    "embedding",
    "embedding_bag",
    "scaled_dot_product_attention",
    "multi_head_attention_forward",
    "pad",
    "interpolate",
    "grid_sample",
    "avg_pool1d",
    "avg_pool2d",
    "avg_pool3d",
    "max_pool1d",
    "max_pool2d",
    "max_pool3d",
    "adaptive_avg_pool1d",
    "adaptive_avg_pool2d",
    "matmul",
    "mm",
    "bmm",
    "mv",
    "dot",
    "addmm",
    "addbmm",
    "baddbmm",
    "einsum",
    "tensordot",
    "kron",
    "outer",
    "inner",
    "exp",
    "expm1",
    "log",
    "log1p",
    "log2",
    "log10",
    "sqrt",
    "rsqrt",
    "pow",
    "square",
    "abs",
    "sin",
    "cos",
    "tan",
    "sinh",
    "cosh",
    "asin",
    "acos",
    "atan",
    "atan2",
    "erf",
    "erfc",
    "lgamma",
    "sum",
    "mean",
    "prod",
    "cumsum",
    "cumprod",
    "var",
    "std",
    "norm",
    "clamp",
    "clip",
    "where",
    "lerp",
    "addcmul",
    "addcdiv",
    "cat",
    "concat",
    "concatenate",
    "stack",
    "vstack",
    "hstack",
    "dstack",
    "split",
    "chunk",
    "unbind",
    "narrow",
    "select",
    "index_select",
    "gather",
    "scatter",
    "scatter_add",
    "index_add",
    "masked_fill",
    "masked_select",
    "view",
    "reshape",
    "transpose",
    "permute",
    "contiguous",
    "unsqueeze",
    "squeeze",
    "expand",
    "repeat",
    "flatten",
    "unflatten",
    "movedim",
    "swapaxes",
    "swapdims",
    "flip",
    "roll",
    "clone",
    "float",
    "double",
    "half",
    "bfloat16",
    "type_as",
    "to",
    "neg",
    "reciprocal",
    "div",
    "mul",
    "add",
    "sub",
    "fmod",
    "remainder",
    "cross_entropy",
    "mse_loss",
    "l1_loss",
    "smooth_l1_loss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "kl_div",
    "nll_loss",
    "cosine_similarity",
}

_NON_TORCH_FUNCTION_MODS = ("sympy", "scipy", "ufl", "fenics", "dolfin", "firedrake")
_TRY_TYPES = tuple(t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None)
_MATCH_TYPE = getattr(ast, "Match", None)


def _imports_torch_info(tree: ast.AST) -> tuple[bool, bool, bool]:
    has_torch = False
    imports_torch_fn = False
    imports_non_torch_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch" or alias.name.startswith("torch."):
                    has_torch = True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "torch" or mod.startswith("torch."):
                has_torch = True
                if mod == "torch.autograd" or mod.startswith("torch.autograd."):
                    for alias in node.names:
                        if alias.name == "Function" or alias.asname == "Function":
                            imports_torch_fn = True
            elif any(mod == m or mod.startswith(m + ".") for m in _NON_TORCH_FUNCTION_MODS):
                for alias in node.names:
                    if alias.name == "Function" or alias.asname == "Function":
                        imports_non_torch_fn = True
    return has_torch, imports_torch_fn, imports_non_torch_fn


def _is_autograd_function_class(
    cls: ast.ClassDef, has_torch: bool, imports_torch_fn: bool, imports_non_torch_fn: bool
) -> bool:
    for base in cls.bases:
        if isinstance(base, ast.Attribute) and base.attr == "Function":
            parts = []
            cur: ast.AST = base
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
            chain = ".".join(reversed(parts))
            if "autograd" in chain or "torch" in chain:
                return True
        elif isinstance(base, ast.Name) and base.id == "Function":
            if imports_torch_fn or (has_torch and not imports_non_torch_fn):
                return True
    return False


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _is_no_grad_with(node: ast.With | ast.AsyncWith) -> bool:
    for item in node.items:
        expr = item.context_expr
        if isinstance(expr, ast.Call):
            cname = _call_name(expr)
            if cname in ("no_grad", "inference_mode"):
                return True
            if cname == "set_grad_enabled" and expr.args:
                if isinstance(expr.args[0], ast.Constant) and expr.args[0].value is False:
                    return True
    return False


def _is_non_diff_expr(expr: ast.AST, non_diff_vars: set[str]) -> bool:
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.Name):
        return expr.id in non_diff_vars
    if isinstance(expr, ast.Attribute):
        if expr.attr in ("indices", "shape", "dtype", "device", "ndim"):
            return True
        return _is_non_diff_expr(expr.value, non_diff_vars)
    if isinstance(expr, ast.Call):
        cname = _call_name(expr)
        if cname in _NON_DIFF_CALLS:
            return True
        if cname == "to":
            int_dtypes = {"bool", "long", "int", "int8", "int16", "int32", "int64", "uint8"}
            for arg in expr.args:
                if isinstance(arg, ast.Attribute) and arg.attr in int_dtypes:
                    return True
            for kw in expr.keywords:
                if (
                    kw.arg == "dtype"
                    and isinstance(kw.value, ast.Attribute)
                    and kw.value.attr in int_dtypes
                ):
                    return True
    if isinstance(expr, ast.Compare):
        return True
    return False


def _is_diff_expr(expr: ast.AST, diff_vars: set[str], non_diff_vars: set[str]) -> bool:
    if _is_non_diff_expr(expr, non_diff_vars):
        return False
    if isinstance(expr, ast.Name):
        return expr.id in diff_vars
    if isinstance(expr, ast.BinOp):
        if isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.MatMult, ast.Pow)):
            return _is_diff_expr(expr.left, diff_vars, non_diff_vars) or _is_diff_expr(
                expr.right, diff_vars, non_diff_vars
            )
        return False
    if isinstance(expr, ast.UnaryOp):
        if isinstance(expr.op, (ast.UAdd, ast.USub)):
            return _is_diff_expr(expr.operand, diff_vars, non_diff_vars)
        return False
    if isinstance(expr, ast.Subscript):
        return _is_diff_expr(expr.value, diff_vars, non_diff_vars)
    if isinstance(expr, ast.Attribute):
        if expr.attr in ("values", "T", "mT", "real", "imag"):
            return _is_diff_expr(expr.value, diff_vars, non_diff_vars)
        return False
    if isinstance(expr, ast.Call):
        cname = _call_name(expr)
        if cname in _DIFF_FUNC_NAMES:
            if cname == "where" and len(expr.args) < 3 and not expr.keywords:
                return False
            if isinstance(expr.func, ast.Attribute) and _is_diff_expr(
                expr.func.value, diff_vars, non_diff_vars
            ):
                return True
            for a in expr.args:
                if _is_diff_expr(a, diff_vars, non_diff_vars):
                    return True
            for kw in expr.keywords:
                if _is_diff_expr(kw.value, diff_vars, non_diff_vars):
                    return True
            if cname in (
                "relu",
                "gelu",
                "silu",
                "sigmoid",
                "tanh",
                "softmax",
                "log_softmax",
                "linear",
                "conv1d",
                "conv2d",
                "conv3d",
                "layer_norm",
                "rms_norm",
                "batch_norm",
                "group_norm",
                "embedding",
                "matmul",
                "mm",
                "bmm",
                "einsum",
                "scaled_dot_product_attention",
            ):
                return True
    return False


def _track_forward_stmts(
    stmts: list[ast.stmt],
    diff_vars: set[str],
    computed_diff_vars: set[str],
    non_diff_vars: set[str],
    marked_non_diff: set[str],
    wildcard_flag: list[bool],
    returns: list[ast.Return],
    in_no_grad: bool = False,
) -> None:
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(st, ast.Return):
            returns.append(st)
            continue
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
            cname = _call_name(st.value)
            if cname == "mark_non_differentiable":
                for arg in st.value.args:
                    if isinstance(arg, ast.Name):
                        marked_non_diff.add(arg.id)
                    else:
                        wildcard_flag[0] = True
            elif (
                cname == "detach_"
                and isinstance(st.value.func, ast.Attribute)
                and isinstance(st.value.func.value, ast.Name)
            ):
                nm = st.value.func.value.id
                non_diff_vars.add(nm)
                diff_vars.discard(nm)
                computed_diff_vars.discard(nm)
            elif (
                cname == "requires_grad_"
                and isinstance(st.value.func, ast.Attribute)
                and isinstance(st.value.func.value, ast.Name)
            ):
                if (
                    st.value.args
                    and isinstance(st.value.args[0], ast.Constant)
                    and st.value.args[0].value is False
                ):
                    nm = st.value.func.value.id
                    non_diff_vars.add(nm)
                    diff_vars.discard(nm)
                    computed_diff_vars.discard(nm)
        if isinstance(st, (ast.Assign, ast.AnnAssign)):
            val = st.value
            if val is None:
                continue
            targets = st.targets if isinstance(st, ast.Assign) else [st.target]
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    if in_no_grad or _is_non_diff_expr(val, non_diff_vars):
                        non_diff_vars.add(tgt.id)
                        diff_vars.discard(tgt.id)
                        computed_diff_vars.discard(tgt.id)
                    elif _is_diff_expr(val, diff_vars, non_diff_vars):
                        diff_vars.add(tgt.id)
                        non_diff_vars.discard(tgt.id)
                        if not isinstance(val, ast.Name) or val.id in computed_diff_vars:
                            computed_diff_vars.add(tgt.id)
                elif isinstance(tgt, (ast.Tuple, ast.List)):
                    is_pair = (
                        isinstance(val, ast.Call) and _call_name(val) in _PAIR_VALUE_INDEX_CALLS
                    )
                    if is_pair and len(tgt.elts) == 2:
                        v_elt, i_elt = tgt.elts
                        if isinstance(v_elt, ast.Name):
                            if in_no_grad:
                                non_diff_vars.add(v_elt.id)
                            else:
                                diff_vars.add(v_elt.id)
                                computed_diff_vars.add(v_elt.id)
                                non_diff_vars.discard(v_elt.id)
                        if isinstance(i_elt, ast.Name):
                            non_diff_vars.add(i_elt.id)
                            diff_vars.discard(i_elt.id)
                            computed_diff_vars.discard(i_elt.id)
                    elif in_no_grad:
                        for elt in tgt.elts:
                            if isinstance(elt, ast.Name):
                                non_diff_vars.add(elt.id)
                                diff_vars.discard(elt.id)
                                computed_diff_vars.discard(elt.id)
        if isinstance(st, (ast.With, ast.AsyncWith)):
            ng = in_no_grad or _is_no_grad_with(st)
            _track_forward_stmts(
                st.body,
                diff_vars,
                computed_diff_vars,
                non_diff_vars,
                marked_non_diff,
                wildcard_flag,
                returns,
                ng,
            )
        elif isinstance(st, ast.If):
            _track_forward_stmts(
                st.body,
                diff_vars,
                computed_diff_vars,
                non_diff_vars,
                marked_non_diff,
                wildcard_flag,
                returns,
                in_no_grad,
            )
            _track_forward_stmts(
                st.orelse,
                diff_vars,
                computed_diff_vars,
                non_diff_vars,
                marked_non_diff,
                wildcard_flag,
                returns,
                in_no_grad,
            )
        elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
            _track_forward_stmts(
                st.body,
                diff_vars,
                computed_diff_vars,
                non_diff_vars,
                marked_non_diff,
                wildcard_flag,
                returns,
                in_no_grad,
            )
            _track_forward_stmts(
                st.orelse,
                diff_vars,
                computed_diff_vars,
                non_diff_vars,
                marked_non_diff,
                wildcard_flag,
                returns,
                in_no_grad,
            )
        elif isinstance(st, _TRY_TYPES):
            _track_forward_stmts(
                st.body,
                diff_vars,
                computed_diff_vars,
                non_diff_vars,
                marked_non_diff,
                wildcard_flag,
                returns,
                in_no_grad,
            )
            for h in st.handlers:
                _track_forward_stmts(
                    h.body,
                    diff_vars,
                    computed_diff_vars,
                    non_diff_vars,
                    marked_non_diff,
                    wildcard_flag,
                    returns,
                    in_no_grad,
                )
            _track_forward_stmts(
                st.orelse,
                diff_vars,
                computed_diff_vars,
                non_diff_vars,
                marked_non_diff,
                wildcard_flag,
                returns,
                in_no_grad,
            )
            _track_forward_stmts(
                st.finalbody,
                diff_vars,
                computed_diff_vars,
                non_diff_vars,
                marked_non_diff,
                wildcard_flag,
                returns,
                in_no_grad,
            )
        elif _MATCH_TYPE is not None and isinstance(st, _MATCH_TYPE):
            for case in st.cases:
                _track_forward_stmts(
                    case.body,
                    diff_vars,
                    computed_diff_vars,
                    non_diff_vars,
                    marked_non_diff,
                    wildcard_flag,
                    returns,
                    in_no_grad,
                )


def _extract_setup_context_marks(sc_fn: ast.FunctionDef, k: int) -> tuple[set[str], set[int], bool]:
    marked_names: set[str] = set()
    marked_indices: set[int] = set()
    wildcard = False

    sc_args = [a.arg for a in sc_fn.args.posonlyargs + sc_fn.args.args]
    out_param = sc_args[2] if len(sc_args) >= 3 else (sc_args[-1] if sc_args else None)
    alias_to_idx: dict[str, int] = {}

    for node in ast.walk(sc_fn):
        if isinstance(node, ast.Assign) and out_param is not None:
            if isinstance(node.value, ast.Name) and node.value.id == out_param:
                for tgt in node.targets:
                    if isinstance(tgt, (ast.Tuple, ast.List)) and len(tgt.elts) == k:
                        for i, elt in enumerate(tgt.elts):
                            if isinstance(elt, ast.Name):
                                alias_to_idx[elt.id] = i

    for node in ast.walk(sc_fn):
        if isinstance(node, ast.Call) and _call_name(node) == "mark_non_differentiable":
            for arg in node.args:
                if isinstance(arg, ast.Name):
                    marked_names.add(arg.id)
                    if arg.id in alias_to_idx:
                        marked_indices.add(alias_to_idx[arg.id])
                elif (
                    isinstance(arg, ast.Subscript)
                    and out_param is not None
                    and isinstance(arg.value, ast.Name)
                    and arg.value.id == out_param
                ):
                    idx_val = None
                    if (
                        isinstance(arg.slice, ast.Constant)
                        and isinstance(arg.slice.value, int)
                        and not isinstance(arg.slice.value, bool)
                    ):
                        idx_val = arg.slice.value
                    elif (
                        isinstance(arg.slice, ast.UnaryOp)
                        and isinstance(arg.slice.op, ast.USub)
                        and isinstance(arg.slice.operand, ast.Constant)
                        and isinstance(arg.slice.operand.value, int)
                        and not isinstance(arg.slice.operand.value, bool)
                    ):
                        idx_val = -arg.slice.operand.value
                    if idx_val is not None:
                        norm = idx_val if idx_val >= 0 else k + idx_val
                        if 0 <= norm < k:
                            marked_indices.add(norm)
                    else:
                        wildcard = True
                else:
                    wildcard = True
    return marked_names, marked_indices, wildcard


def _is_stub_body(body: list[ast.stmt]) -> bool:
    stmts = body
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    if not stmts:
        return True
    if len(stmts) == 1:
        s = stmts[0]
        if isinstance(s, (ast.Pass, ast.Raise)):
            return True
        if (
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Constant)
            and s.value.value is Ellipsis
        ):
            return True
    return False


def _loads_in_body(fn: ast.FunctionDef) -> tuple[set[str], bool]:
    loads: set[str] = set()
    has_locals = False
    for st in fn.body:
        for node in ast.walk(st):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                loads.add(node.id)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("locals", "eval")
            ):
                has_locals = True
    return loads, has_locals


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    if "Function" not in source or "backward" not in source:
        return []

    has_torch, imports_torch_fn, imports_non_torch_fn = _imports_torch_info(tree)
    findings: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        if not _is_autograd_function_class(node, has_torch, imports_torch_fn, imports_non_torch_fn):
            continue

        methods = {m.name: m for m in node.body if isinstance(m, ast.FunctionDef)}
        fwd = methods.get("forward")
        bwd = methods.get("backward")
        if fwd is None or bwd is None:
            continue
        if _is_stub_body(bwd.body) or bwd.args.vararg is not None:
            continue

        fwd_args = fwd.args.posonlyargs + fwd.args.args
        defaults_offset = len(fwd_args) - len(fwd.args.defaults)
        has_setup_ctx = "setup_context" in methods
        start_idx = (
            0
            if has_setup_ctx
            else (1 if fwd_args and fwd_args[0].arg in ("ctx", "self", "cls") else 0)
        )
        diff_vars: set[str] = set()
        computed_diff_vars: set[str] = set()
        non_diff_vars: set[str] = set()
        for arg_i, arg_node in enumerate(fwd_args):
            if arg_i < start_idx:
                continue
            aname = arg_node.arg
            ann = ast.unparse(arg_node.annotation) if arg_node.annotation else ""
            default_node = (
                fwd.args.defaults[arg_i - defaults_offset] if arg_i >= defaults_offset else None
            )
            has_scalar_default = isinstance(default_node, ast.Constant) and isinstance(
                default_node.value, (int, float, bool, str)
            )
            if (
                ann in ("int", "bool", "str", "float")
                or "Literal" in ann
                or has_scalar_default
                or _NON_DIFF_NAME_RE.search(aname)
            ):
                non_diff_vars.add(aname)
            else:
                diff_vars.add(aname)
                if "Tensor" in ann:
                    computed_diff_vars.add(aname)

        marked_non_diff: set[str] = set()
        wildcard_flag = [False]
        returns: list[ast.Return] = []
        _track_forward_stmts(
            fwd.body,
            diff_vars,
            computed_diff_vars,
            non_diff_vars,
            marked_non_diff,
            wildcard_flag,
            returns,
        )

        tuple_returns = [
            r.value for r in returns if isinstance(r.value, ast.Tuple) and len(r.value.elts) >= 2
        ]
        if not tuple_returns:
            continue
        k = len(tuple_returns[0].elts)
        if any(len(t.elts) != k for t in tuple_returns):
            continue

        marked_non_diff_indices: set[int] = set()
        if has_setup_ctx:
            sc_names, sc_indices, sc_wild = _extract_setup_context_marks(
                methods["setup_context"], k
            )
            marked_non_diff |= sc_names
            marked_non_diff_indices |= sc_indices
            if sc_wild:
                wildcard_flag[0] = True

        if wildcard_flag[0]:
            continue

        bwd_args = [a.arg for a in bwd.args.posonlyargs + bwd.args.args]
        bwd_start = 0
        if bwd_args and bwd_args[0] in ("cls", "self"):
            bwd_start = 1
        if len(bwd_args) > bwd_start and bwd_args[bwd_start] == "ctx":
            bwd_start += 1
        elif bwd_start == 0 and len(bwd_args) == k + 1:
            bwd_start = 1
        grad_params = bwd_args[bwd_start:]
        if len(grad_params) != k:
            continue

        bwd_loads, has_locals = _loads_in_body(bwd)
        if has_locals or not any(g in bwd_loads for g in grad_params):
            continue

        for idx, g_name in enumerate(grad_params):
            if idx in marked_non_diff_indices:
                continue
            if g_name.startswith("_") or g_name in bwd_loads or _NON_DIFF_NAME_RE.search(g_name):
                continue

            out_elts = [t.elts[idx] for t in tuple_returns]
            if any(isinstance(e, ast.Name) and e.id in marked_non_diff for e in out_elts):
                continue
            if any(isinstance(e, ast.Name) and _NON_DIFF_NAME_RE.search(e.id) for e in out_elts):
                continue
            if not all(
                _is_diff_expr(e, diff_vars, non_diff_vars)
                and (not isinstance(e, ast.Name) or e.id in computed_diff_vars)
                for e in out_elts
            ):
                continue

            out_label = ast.unparse(out_elts[0])
            findings.append(
                {
                    "line": bwd.lineno,
                    "col": bwd.col_offset,
                    "symbol": f"{node.name}.backward",
                    "confidence": "high",
                    "message": (
                        f"{node.name}.backward accepts '{g_name}' for differentiable forward output "
                        f"'{out_label}' (index {idx}) without marking it non-differentiable or "
                        f"reading '{g_name}', silently dropping 100% of gradients flowing through it."
                    ),
                }
            )

    return findings


SELF_TEST_POSITIVES = [
    """
import torch
import torch.nn.functional as F

class SparseEncoderFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, k: int):
        preacts = F.relu(F.linear(x, weight, bias))
        values, indices = torch.topk(preacts, k, dim=-1)
        ctx.save_for_backward(x, weight, bias, indices)
        return values, indices, preacts

    @staticmethod
    def backward(ctx, grad_values, grad_indices, grad_preacts):
        x, weight, bias, indices = ctx.saved_tensors
        grad_x = F.embedding_bag(indices, weight, mode="sum", per_sample_weights=grad_values)
        return grad_x, None, None, None
""",
    """
import torch

class DualHeadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w2):
        y1 = x @ w1
        y2 = torch.tanh(x @ w2)
        ctx.save_for_backward(x, w1, w2)
        return y1, y2

    @staticmethod
    def backward(ctx, grad_y1, grad_y2):
        x, w1, w2 = ctx.saved_tensors
        return grad_y1 @ w1.T, x.T @ grad_y1, None
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch
import torch.nn.functional as F

class FixedSparseEncoderFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, k: int):
        preacts = F.relu(F.linear(x, weight, bias))
        values, indices = torch.topk(preacts, k, dim=-1)
        ctx.save_for_backward(x, weight, bias, indices, preacts)
        return values, indices, preacts

    @staticmethod
    def backward(ctx, grad_values, grad_indices, grad_preacts):
        x, weight, bias, indices, preacts = ctx.saved_tensors
        grad_x = F.embedding_bag(indices, weight, mode="sum", per_sample_weights=grad_values)
        if grad_preacts is not None:
            d_pre = grad_preacts * (preacts > 0)
            grad_x = grad_x + d_pre @ weight
        return grad_x, None, None, None
""",
    """
import torch
import torch.nn.functional as F

class MarkedNonDiffFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        hidden = F.relu(x @ weight)
        out = hidden.sum(dim=-1)
        ctx.mark_non_differentiable(hidden)
        ctx.save_for_backward(x, weight)
        return out, hidden

    @staticmethod
    def backward(ctx, grad_out, grad_hidden):
        x, weight = ctx.saved_tensors
        return grad_out.unsqueeze(-1) @ weight.T, None
""",
    """
import torch

class TopKOnlyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, k: int):
        vals, indices = torch.topk(x, k, dim=-1)
        ctx.save_for_backward(indices)
        return vals, indices

    @staticmethod
    def backward(ctx, grad_vals, grad_indices):
        (indices,) = ctx.saved_tensors
        return torch.zeros_like(grad_vals).scatter(-1, indices, grad_vals), None
""",
    """
import torch

class DetachedAuxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        y = x @ w
        aux = (x * 2.0).detach()
        ctx.save_for_backward(w)
        return y, aux

    @staticmethod
    def backward(ctx, grad_y, grad_aux):
        (w,) = ctx.saved_tensors
        return grad_y @ w.T, None
""",
    """
import torch

class SetupContextSubscriptMarkFn(torch.autograd.Function):
    @staticmethod
    def forward(x, w):
        y = x @ w
        aux = torch.tanh(x @ w)
        return y, aux

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, w = inputs
        ctx.save_for_backward(w)
        ctx.mark_non_differentiable(output[1])

    @staticmethod
    def backward(ctx, grad_y, grad_aux):
        (w,) = ctx.saved_tensors
        return grad_y @ w.T, None
""",
    """
import torch

class PassThroughOpaqueArgFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, extra_obj):
        y = x @ w
        ctx.save_for_backward(w)
        return y, extra_obj

    @staticmethod
    def backward(ctx, grad_y, grad_extra):
        (w,) = ctx.saved_tensors
        return grad_y @ w.T, None, None
""",
]
