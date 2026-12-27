"""Zero-token static detector for FFT round-trips that permute input axes without restoring them."""

from __future__ import annotations

import ast
from typing import Any, TypeGuard, cast

DETECTOR_ID = "d10_fft_roundtrip_uninverted_permute"
TITLE = "Uninverted Axis Permutation Across Forward/Inverse FFT Round-Trip"
FAILURE_CLASS = "identity_violation"

_FWD_FFT_NAMES = frozenset({"fft", "rfft", "fft2", "rfft2", "fftn", "rfftn", "hfft"})
_INV_FFT_NAMES = frozenset({"ifft", "irfft", "ifft2", "irfft2", "ifftn", "irfftn", "ihfft"})
_PERM_METHODS = frozenset({"permute", "transpose", "swapaxes", "swapdims", "moveaxis", "movedim"})
_PERM_FUNCS = frozenset(
    {"permute", "transpose", "swapaxes", "swapdims", "moveaxis", "movedim", "rearrange"}
)
_MODULE_ALIASES = frozenset({"np", "numpy", "jnp", "jax", "torch", "th", "t", "tf", "einops", "F"})
_WEIGHT_PARAM_NAMES = frozenset(
    {"w", "weight", "weights", "kernel", "kernels", "filter", "filters", "h", "psf"}
)
_SCALAR_REDUCTIONS = frozenset(
    {
        "mean",
        "sum",
        "prod",
        "norm",
        "max",
        "min",
        "std",
        "var",
        "allclose",
        "isclose",
        "mse_loss",
        "l1_loss",
        "smooth_l1_loss",
        "item",
        "all",
        "any",
        "argmax",
        "argmin",
    }
)


def _iter_local_nodes(root: ast.AST) -> Any:
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _is_module_receiver(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in _MODULE_ALIASES
    if isinstance(expr, ast.Attribute):
        return _is_module_receiver(expr.value)
    return False


def _is_int_const(node: ast.AST) -> TypeGuard[ast.Constant]:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    )


def _is_noop_permute(call: ast.Call, name: str, is_func_form: bool) -> bool:
    args = call.args[1:] if is_func_form else call.args
    if name == "permute" or (
        name == "transpose" and len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List))
    ):
        elts = (
            args[0].elts
            if (len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)))
            else args
        )
        vals: list[int] = []
        for a in elts:
            if _is_int_const(a):
                vals.append(cast(int, a.value))
            else:
                return False
        return bool(vals) and vals == list(range(len(vals)))
    if name in ("transpose", "swapaxes", "swapdims", "moveaxis", "movedim") and len(args) == 2:
        if all(_is_int_const(a) for a in args):
            return isinstance(args[0], ast.Constant) and isinstance(args[1], ast.Constant) and bool(args[0].value == args[1].value)
    return False


def _is_permute_call(node: ast.Call) -> tuple[bool, ast.AST | None]:
    if isinstance(node.func, ast.Name) and node.func.id in _PERM_FUNCS:
        if node.args and not _is_noop_permute(node, node.func.id, is_func_form=True):
            return True, node.args[0]
        return False, None
    if isinstance(node.func, ast.Attribute) and node.func.attr in _PERM_FUNCS:
        attr = node.func.attr
        is_func_form = (
            attr == "rearrange"
            or _is_module_receiver(node.func.value)
            or (attr in ("swapaxes", "swapdims", "moveaxis", "movedim") and len(node.args) >= 3)
            or (attr == "transpose" and len(node.args) >= 3)
            or (
                attr == "transpose"
                and len(node.args) == 2
                and isinstance(node.args[1], (ast.Tuple, ast.List))
            )
        )
        if is_func_form:
            if node.args and not _is_noop_permute(node, attr, is_func_form=True):
                return True, node.args[0]
            return False, None
        if attr in _PERM_METHODS and not _is_noop_permute(node, attr, is_func_form=False):
            return True, node.func.value
    return False, None


def _names_in(node: ast.AST) -> set[str]:
    out: set[str] = set()
    if isinstance(node, ast.Name):
        out.add(node.id)
    for n in _iter_local_nodes(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
    return out


def _is_scalar_reduction_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Call) and _call_name(node) in _SCALAR_REDUCTIONS:
        return True
    if isinstance(node, ast.UnaryOp):
        return _is_scalar_reduction_expr(node.operand)
    return False


def _analyze_function(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str
) -> list[dict[str, Any]]:
    param_names = {
        a.arg
        for a in (list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs))
        if a.arg not in ("self", "cls")
    }
    if not param_names:
        return []

    local_nodes = list(_iter_local_nodes(fn))
    fwd_fft_calls: list[ast.Call] = []
    inv_fft_calls: list[ast.Call] = []
    perm_calls: list[tuple[int, ast.Call, ast.AST | None]] = []
    einsum_lines: list[int] = []
    return_nodes: list[ast.Return] = []

    for node in local_nodes:
        if isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname in _FWD_FFT_NAMES:
                fwd_fft_calls.append(node)
            elif cname in _INV_FFT_NAMES:
                inv_fft_calls.append(node)
            elif cname == "einsum":
                einsum_lines.append(node.lineno)
            else:
                is_perm, tgt = _is_permute_call(node)
                if is_perm:
                    perm_calls.append((node.lineno, node, tgt))
        elif isinstance(node, ast.Return) and node.value is not None:
            return_nodes.append(node)

    if not fwd_fft_calls or not inv_fft_calls or not perm_calls or not return_nodes:
        return []

    assigns = [n for n in local_nodes if isinstance(n, (ast.Assign, ast.AnnAssign))]
    assigns.sort(key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))

    param_aliases: dict[str, set[str]] = {p: {p} for p in param_names}
    for st in assigns:
        val = st.value
        if val is None or not isinstance(val, ast.Name):
            continue
        if val.id in param_aliases:
            tgts = st.targets if isinstance(st, ast.Assign) else [st.target]
            for t in tgts:
                if isinstance(t, ast.Name):
                    param_aliases[t.id] = set(param_aliases[val.id])

    perm_call_ids = {id(c): (ln, tgt) for ln, c, tgt in perm_calls}
    perm_vars: dict[str, tuple[int, set[str]]] = {}
    for st in assigns:
        val = st.value
        if val is None:
            continue
        val_nodes = [val, *list(_iter_local_nodes(val))]
        matched_perm: tuple[int, set[str]] | None = None
        for vn in val_nodes:
            if id(vn) in perm_call_ids:
                pln, ptgt = perm_call_ids[id(vn)]
                if ptgt is not None:
                    roots: set[str] = set()
                    for nm in _names_in(ptgt):
                        roots |= param_aliases.get(nm, set())
                    if roots:
                        matched_perm = (pln, roots)
                        break
        if matched_perm is not None:
            tgts = st.targets if isinstance(st, ast.Assign) else [st.target]
            for t in tgts:
                if isinstance(t, ast.Name):
                    perm_vars[t.id] = matched_perm

    linked_fwd_calls: list[tuple[ast.Call, int, set[str]]] = []
    unpermuted_fwd_params: set[str] = set()
    for fc in fwd_fft_calls:
        fc_arg_nodes = [*fc.args, *(kw.value for kw in fc.keywords)]
        fc_subnodes = [n for a in fc_arg_nodes for n in (a, *list(_iter_local_nodes(a)))]
        matched_p: tuple[int, set[str]] | None = None
        for sn in fc_subnodes:
            if id(sn) in perm_call_ids:
                pln, ptgt = perm_call_ids[id(sn)]
                if ptgt is not None:
                    roots = set()
                    for nm in _names_in(ptgt):
                        roots |= param_aliases.get(nm, set())
                    if roots:
                        matched_p = (pln, roots)
                        break
        if matched_p is None:
            arg_names = {nm for a in fc_arg_nodes for nm in _names_in(a)}
            for nm in arg_names:
                if nm in perm_vars and perm_vars[nm][0] <= fc.lineno:
                    matched_p = perm_vars[nm]
                    break
            if matched_p is None:
                for nm in arg_names:
                    unpermuted_fwd_params |= param_aliases.get(nm, set())
        if matched_p is not None:
            linked_fwd_calls.append((fc, matched_p[0], matched_p[1]))

    if not linked_fwd_calls:
        return []

    filtered_fwd: list[tuple[ast.Call, int, set[str]]] = []
    for fc, pln, roots in linked_fwd_calls:
        if unpermuted_fwd_params and roots and all(r.lower() in _WEIGHT_PARAM_NAMES for r in roots):
            continue
        filtered_fwd.append((fc, pln, roots))
    if not filtered_fwd:
        return []

    first_fwd_line = min(fc.lineno for fc, _, _ in filtered_fwd)
    perm_line = min(pln for _, pln, _ in filtered_fwd)
    linked_fwd_set = {id(fc) for fc, _, _ in filtered_fwd}

    if any(ln > first_fwd_line for ln, _, _ in perm_calls):
        return []
    if any(ln > first_fwd_line for ln in einsum_lines):
        return []
    for node in local_nodes:
        if (
            isinstance(node, ast.Attribute)
            and node.attr in ("T", "mT", "mH")
            and node.lineno > first_fwd_line
        ):
            return []

    fwd_vars: set[str] = set()
    for st in assigns:
        val = st.value
        if val is None or st.lineno < first_fwd_line:
            continue
        rhs_nodes = [val, *list(_iter_local_nodes(val))]
        if any(id(n) in linked_fwd_set for n in rhs_nodes) or (_names_in(val) & fwd_vars):
            tgts = st.targets if isinstance(st, ast.Assign) else [st.target]
            for t in tgts:
                if isinstance(t, ast.Name):
                    fwd_vars.add(t.id)

    linked_inv_calls: list[ast.Call] = []
    for ic in inv_fft_calls:
        if ic.lineno < first_fwd_line:
            continue
        ic_arg_nodes = [*ic.args, *(kw.value for kw in ic.keywords)]
        ic_subnodes = [n for a in ic_arg_nodes for n in (a, *list(_iter_local_nodes(a)))]
        if any(id(n) in linked_fwd_set for n in ic_subnodes) or any(
            _names_in(a) & fwd_vars for a in ic_arg_nodes
        ):
            linked_inv_calls.append(ic)

    if not linked_inv_calls:
        return []

    last_inv_line = max(c.lineno for c in linked_inv_calls)
    linked_inv_set = {id(c) for c in linked_inv_calls}
    inv_vars: set[str] = set()
    for st in assigns:
        val = st.value
        if val is None or st.lineno < first_fwd_line:
            continue
        rhs_nodes = [val, *list(_iter_local_nodes(val))]
        if any(id(n) in linked_inv_set for n in rhs_nodes):
            tgts = st.targets if isinstance(st, ast.Assign) else [st.target]
            for t in tgts:
                if isinstance(t, ast.Name):
                    inv_vars.add(t.id)

    flagged_return: ast.Return | None = None
    for ret in return_nodes:
        if ret.lineno < last_inv_line or ret.value is None:
            continue
        if _is_scalar_reduction_expr(ret.value):
            continue
        ret_nodes = [ret.value, *list(_iter_local_nodes(ret.value))]
        has_direct_inv = any(id(n) in linked_inv_set for n in ret_nodes)
        if has_direct_inv or (_names_in(ret.value) & inv_vars):
            flagged_return = ret
            break

    if flagged_return is None:
        return []

    return [
        {
            "line": flagged_return.lineno,
            "col": flagged_return.col_offset,
            "symbol": qualname,
            "confidence": "high",
            "message": (
                f"Input axis permutation at line {perm_line} before forward FFT is never "
                "inverted after inverse FFT before returning; downstream callers expecting the input "
                "axis layout (e.g. `.view(...)`) will silently scramble axes."
            ),
        }
    ]


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    findings: list[dict[str, Any]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.stack.append(node.name)
            findings.extend(_analyze_function(node, ".".join(self.stack)))
            self.generic_visit(node)
            self.stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.stack.append(node.name)
            findings.extend(_analyze_function(node, ".".join(self.stack)))
            self.generic_visit(node)
            self.stack.pop()

    _Visitor().visit(tree)
    return findings


SELF_TEST_POSITIVES = [
    """
import torch

class SpectralBlock:
    def forward(self, q):
        x = q.permute(0, 2, 3, 1)
        x_ft = torch.fft.rfft(x, dim=-1)
        out = torch.fft.irfft(x_ft, n=x.size(-1))
        return (out, None)
""",
    """
import numpy as np

def spectral_filter(signal, weights):
    s = np.swapaxes(signal, 1, 2)
    freq = np.fft.rfft(s, axis=-1) * weights
    return np.fft.irfft(freq, n=s.shape[-1], axis=-1)
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch

class SpectralBlockFixed:
    def forward(self, q):
        x = q.permute(0, 2, 3, 1)
        x_ft = torch.fft.rfft(x, dim=-1)
        out = torch.fft.irfft(x_ft, n=x.size(-1))
        return (out.permute(0, 3, 1, 2).contiguous(), None)
""",
    """
import torch

def direct_dim_fft(q):
    x_ft = torch.fft.rfft(q, dim=1)
    return torch.fft.irfft(x_ft, n=q.size(1), dim=1)
""",
    """
import torch

def permute_before_irfft(q):
    x = q.permute(0, 2, 1)
    x_ft = torch.fft.rfft(x, dim=-1)
    x_ft = x_ft.permute(0, 2, 1)
    return torch.fft.irfft(x_ft, n=q.size(1), dim=1)
""",
    """
import torch

def one_way_spectrum(q):
    x = q.permute(0, 2, 1)
    return torch.fft.rfft(x, dim=-1)
""",
    """
import torch

def toggle_fft(x, inverse=False):
    if not inverse:
        x = x.transpose(-1, -2)
        return torch.fft.rfft(x, dim=-1)
    return torch.fft.irfft(x, dim=-1)
""",
    """
import torch

def fft_conv(x, weight):
    w = weight.transpose(0, 1)
    x_ft = torch.fft.rfft(x, dim=-1)
    w_ft = torch.fft.rfft(w, dim=-1)
    return torch.fft.irfft(x_ft * w_ft, n=x.size(-1), dim=-1)
""",
    """
import numpy as np

def spectral_mse(signal):
    s = np.swapaxes(signal, 1, 2)
    freq = np.fft.rfft(s, axis=-1)
    rec = np.fft.irfft(freq, n=s.shape[-1], axis=-1)
    return np.mean((rec - s) ** 2)
""",
]
