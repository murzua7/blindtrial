"""Detect Fourier mode scatter loops that write mode i into enumerate counter wi before inverse FFT."""

import ast
import re
from typing import Any

DETECTOR_ID = "d01_fft_enumerate_scatter_aliasing"
TITLE = "Fourier Mode Loop Writes Selected Frequency i into Enumerate Counter wi Before Inverse FFT"
FAILURE_CLASS = "formula_or_lag"

_IFFT_NAMES = frozenset({"irfft", "ifft", "irfft2", "ifft2", "irfftn", "ifftn", "ihfft", "hfft"})
_FFT_NAMES = frozenset({"rfft", "fft", "rfft2", "fft2", "rfftn", "fftn"})


def _unparse(node: ast.AST) -> str:
    return re.sub(r"\s+", "", ast.unparse(node))


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _root_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _walk_same_scope(root: ast.AST) -> Any:
    stack = [root]
    while stack:
        cur = stack.pop()
        yield cur
        for child in ast.iter_child_nodes(cur):
            if cur is not root and isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            stack.append(child)


def _int_const(node: ast.AST) -> int | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value
    return None


def _is_identity_range(node: ast.AST) -> bool:
    if not (isinstance(node, ast.Call) and _call_name(node) == "range"):
        return False
    if len(node.args) == 1:
        return True
    if len(node.args) == 2 and _int_const(node.args[0]) == 0:
        return True
    if len(node.args) == 3 and _int_const(node.args[0]) == 0 and _int_const(node.args[2]) == 1:
        return True
    return False


def _slice_elts(slc: ast.AST) -> list[ast.AST]:
    if isinstance(slc, ast.Tuple):
        return list(slc.elts)
    return [slc]


def _slice_name_positions(slc: ast.AST) -> list[tuple[int, str]]:
    return [(idx, el.id) for idx, el in enumerate(_slice_elts(slc)) if isinstance(el, ast.Name)]


def _extract_fft_axis(call: ast.Call) -> int | None:
    for kw in call.keywords:
        if kw.arg in ("dim", "axis"):
            return _int_const(kw.value)
    return -1


def _matches_fft_axis(slc: ast.AST, var_name: str, fft_axis: int | None) -> bool:
    elts = _slice_elts(slc)
    positions = [
        idx for idx, el in enumerate(elts) if isinstance(el, ast.Name) and el.id == var_name
    ]
    if not positions:
        return False
    if len(elts) == 1 or fft_axis is None:
        return True
    n = len(elts)
    has_ellipsis = any(isinstance(el, ast.Constant) and el.value is Ellipsis for el in elts)
    if fft_axis == -1:
        return (n - 1) in positions
    if fft_axis < 0:
        target = n + fft_axis
        return 0 <= target < n and target in positions
    if not has_ellipsis:
        return fft_axis in positions
    return True


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []

    findings: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()

    def scan_function(fn: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str) -> None:
        ifft_vars: dict[str, int | None] = {}
        fft_vars: set[str] = set()
        len_var_map: dict[str, set[str]] = {}
        alloc_len_exprs: dict[str, set[str]] = {}

        for n in _walk_same_scope(fn):
            if (
                isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
            ):
                t = n.targets[0].id
                if isinstance(n.value, ast.Call) and _call_name(n.value) == "len" and n.value.args:
                    len_var_map.setdefault(t, set()).add(_unparse(n.value.args[0]))

        for n in _walk_same_scope(fn):
            if isinstance(n, ast.Call):
                cn = _call_name(n)
                if cn in _IFFT_NAMES:
                    arg0 = (
                        n.args[0]
                        if n.args
                        else next(
                            (kw.value for kw in n.keywords if kw.arg in ("input", "a", "x")), None
                        )
                    )
                    if arg0 is not None:
                        ax = _extract_fft_axis(n)
                        for v in _root_names(arg0):
                            ifft_vars[v] = ax
            elif (
                isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
            ):
                t = n.targets[0].id
                if isinstance(n.value, ast.Call) and _call_name(n.value) in _FFT_NAMES:
                    fft_vars.add(t)
                for sub in ast.walk(n.value):
                    if isinstance(sub, ast.Call) and _call_name(sub) == "len" and sub.args:
                        alloc_len_exprs.setdefault(t, set()).add(_unparse(sub.args[0]))
                    elif isinstance(sub, ast.Name) and sub.id in len_var_map:
                        alloc_len_exprs.setdefault(t, set()).update(len_var_map[sub.id])

        if not ifft_vars:
            return

        for loop in _walk_same_scope(fn):
            if not isinstance(loop, ast.For):
                continue
            if not (
                isinstance(loop.target, ast.Tuple)
                and len(loop.target.elts) == 2
                and all(isinstance(e, ast.Name) for e in loop.target.elts)
            ):
                continue
            if not (
                isinstance(loop.iter, ast.Call)
                and _call_name(loop.iter) == "enumerate"
                and loop.iter.args
            ):
                continue
            if _is_identity_range(loop.iter.args[0]):
                continue

            wi_var = loop.target.elts[0].id if isinstance(loop.target.elts[0], ast.Name) else ""
            mode_var = loop.target.elts[1].id if isinstance(loop.target.elts[1], ast.Name) else ""
            iter_src = _unparse(loop.iter.args[0])

            for st in _walk_same_scope(loop):
                if not (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Subscript)
                ):
                    continue
                lhs_sub = st.targets[0]
                if not isinstance(lhs_sub.value, ast.Name):
                    continue
                out_var = lhs_sub.value.id
                if out_var not in ifft_vars:
                    continue
                if iter_src in alloc_len_exprs.get(out_var, set()):
                    continue

                lhs_names = {nm for _, nm in _slice_name_positions(lhs_sub.slice)}
                if wi_var not in lhs_names or mode_var in lhs_names:
                    continue
                if not _matches_fft_axis(lhs_sub.slice, wi_var, ifft_vars[out_var]):
                    continue

                rhs_uses_mode_sub = False
                for rsub in ast.walk(st.value):
                    if isinstance(rsub, ast.Subscript):
                        r_names = {nm for _, nm in _slice_name_positions(rsub.slice)}
                        if mode_var in r_names:
                            if not fft_vars or (
                                isinstance(rsub.value, ast.Name) and rsub.value.id in fft_vars
                            ):
                                rhs_uses_mode_sub = True
                                break

                if rhs_uses_mode_sub:
                    key = (st.lineno, st.col_offset, qualname)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            {
                                "line": st.lineno,
                                "col": st.col_offset,
                                "symbol": qualname,
                                "confidence": "high",
                                "message": (
                                    f"Spectral scatter writes mode '{mode_var}' into enumerate counter '{wi_var}' of '{out_var}' "
                                    f"before inverse FFT, aliasing selected frequency bins down to 0..k-1."
                                ),
                            }
                        )

    def walk_scope(stmts: list[ast.stmt], prefix: str) -> None:
        for st in stmts:
            if isinstance(st, ast.ClassDef):
                cls_prefix = f"{prefix}.{st.name}" if prefix else st.name
                walk_scope(st.body, cls_prefix)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qn = f"{prefix}.{st.name}" if prefix else st.name
                scan_function(st, qn)
                walk_scope(st.body, qn)

    walk_scope(tree.body, "")
    return findings


SELF_TEST_POSITIVES = [
    """
import torch
class SpectralLayer:
    def forward(self, x):
        B, H, E, L = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        out_ft = torch.zeros(B, H, E, L // 2 + 1, dtype=torch.cfloat)
        for wi, i in enumerate(self.index):
            out_ft[:, :, :, wi] = self.compl_mul(x_ft[:, :, :, i], self.weights[:, :, :, wi])
        return torch.fft.irfft(out_ft, n=L)
""",
    """
import numpy as np
def filter_modes(x, mode_indices, weights):
    x_ft = np.fft.rfft(x, axis=-1)
    out_ft = np.zeros_like(x_ft)
    for k, freq_idx in enumerate(mode_indices):
        out_ft[..., k] = x_ft[..., freq_idx] * weights[k]
    return np.fft.irfft(out_ft, n=x.shape[-1])
""",
]

SELF_TEST_NEGATIVES = [
    """
import torch
class SpectralLayerFixed:
    def forward(self, x):
        B, H, E, L = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        out_ft = torch.zeros(B, H, E, L // 2 + 1, dtype=torch.cfloat)
        for wi, i in enumerate(self.index):
            out_ft[:, :, :, i] = self.compl_mul(x_ft[:, :, :, i], self.weights[:, :, :, wi])
        return torch.fft.irfft(out_ft, n=L)
""",
    """
import torch
class SpectralCrossAttn:
    def forward(self, xq, xk):
        B, H, E, L = xq.shape
        xq_ft_ = torch.zeros(B, H, E, len(self.index_q), dtype=torch.cfloat)
        xq_ft = torch.fft.rfft(xq, dim=-1)
        for i, j in enumerate(self.index_q):
            xq_ft_[:, :, :, i] = xq_ft[:, :, :, j]
        out_ft = torch.zeros(B, H, E, L // 2 + 1, dtype=torch.cfloat)
        for i, j in enumerate(self.index_q):
            out_ft[:, :, :, j] = xq_ft_[:, :, :, i]
        return torch.fft.irfft(out_ft, n=L)
""",
    """
import numpy as np
def scale_by_freq_value(x, freqs):
    x_ft = np.fft.rfft(x, axis=-1)
    out_ft = np.zeros_like(x_ft)
    for k, f_val in enumerate(freqs):
        out_ft[..., k] = x_ft[..., k] * f_val
    return np.fft.irfft(out_ft, n=x.shape[-1])
""",
    """
import numpy as np
def select_channels_fft(x, selected_channels, weights):
    x_ft = np.fft.rfft(x, axis=-1)
    n_ch = len(selected_channels)
    out_ft = np.zeros((n_ch, x_ft.shape[-1]), dtype=complex)
    for k, ch in enumerate(selected_channels):
        out_ft[k, :] = x_ft[ch, :] * weights[k]
    return np.fft.irfft(out_ft, axis=-1)
""",
    """
import numpy as np
def lowpass_range(x, n_modes, weights):
    x_ft = np.fft.rfft(x, axis=-1)
    out_ft = np.zeros_like(x_ft)
    for k, i in enumerate(range(n_modes)):
        out_ft[..., k] = x_ft[..., i] * weights[k]
    return np.fft.irfft(out_ft, n=x.shape[-1])
""",
]
