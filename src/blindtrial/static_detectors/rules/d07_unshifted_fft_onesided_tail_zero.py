"""Static detector for one-sided upper-tail zeroing on unshifted complex FFT arrays."""

import ast
from typing import Any

DETECTOR_ID: str = "d07_unshifted_fft_onesided_tail_zero"
TITLE: str = "One-Sided Upper-Tail Zeroing on Unshifted Full Complex FFT Output"
FAILURE_CLASS: str = "formula_or_lag"

_FULL_FFT_NAMES: set[str] = {"fft", "fft2", "fftn"}
_REAL_MD_FFT_NAMES: set[str] = {"rfft2", "rfftn"}
_TRY_TYPES = (ast.Try, getattr(ast, "TryStar", ast.Try))


def _callee_path(node: ast.expr) -> str:
    parts: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return ".".join(parts)


def _is_zero_literal(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return (
            isinstance(node.value, (int, float, complex))
            and not isinstance(node.value, bool)
            and node.value == 0
        )
    return False


def _is_two_literal(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value == 2
    )


def _is_positive_open_tail_slice(node: ast.expr) -> bool:
    if not isinstance(node, ast.Slice):
        return False
    if node.lower is None or node.upper is not None or node.step is not None:
        return False
    if isinstance(node.lower, ast.Constant):
        v = node.lower.value
        if v is None or isinstance(v, bool):
            return False
        if isinstance(v, (int, float)) and v <= 0:
            return False
    if isinstance(node.lower, ast.UnaryOp) and isinstance(node.lower.op, ast.USub):
        return False
    return True


def _extract_literal_int(node: ast.expr) -> int | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if (
            isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, int)
            and not isinstance(node.operand.value, bool)
        ):
            return -node.operand.value
    return None


def _extract_fft_complex_axes(call: ast.Call, kind: str) -> set[int] | None:
    """Return negative axis offsets known to hold two-sided complex frequencies, or None for all."""
    kws = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
    dim_node = kws.get("dim") or kws.get("axes") or kws.get("axis")
    dims: list[int] | None = None
    if dim_node is not None:
        single = _extract_literal_int(dim_node)
        if single is not None:
            dims = [single]
        elif isinstance(dim_node, (ast.Tuple, ast.List)):
            parsed = [_extract_literal_int(e) for e in dim_node.elts]
            if all(p is not None for p in parsed):
                dims = [p for p in parsed if p is not None]

    if kind == "fft":
        return set(dims) if dims is not None else {-1}
    if kind == "fft2":
        return set(dims) if dims is not None else {-2, -1}
    if kind == "fftn":
        return set(dims) if dims is not None else None
    if kind == "rfft2":
        return set(dims[:-1]) if (dims is not None and len(dims) >= 2) else {-2}
    if kind == "rfftn":
        return set(dims[:-1]) if (dims is not None and len(dims) >= 2) else None
    return None


def _slice_axis_offset(elts: list[ast.expr], idx: int) -> int | None:
    has_ellipsis = any(isinstance(e, ast.Constant) and e.value is Ellipsis for e in elts)
    if has_ellipsis:
        ell_idx = next(
            i for i, e in enumerate(elts) if isinstance(e, ast.Constant) and e.value is Ellipsis
        )
        if idx > ell_idx:
            return idx - len(elts)
        return idx
    return idx - len(elts)


def _check_subscript_slice(
    sub_slice: ast.expr,
    fft_kind: str,
    complex_axes: set[int] | None,
) -> tuple[bool, int | None]:
    elts = list(sub_slice.elts) if isinstance(sub_slice, ast.Tuple) else [sub_slice]
    has_ellipsis = any(isinstance(e, ast.Constant) and e.value is Ellipsis for e in elts)
    if (
        fft_kind in ("fft2", "rfft2", "fftn", "rfftn")
        and len(elts) == 1
        and not has_ellipsis
        and (complex_axes is None or all(ax < 0 for ax in complex_axes))
    ):
        return False, None

    for idx, elt in enumerate(elts):
        if not _is_positive_open_tail_slice(elt):
            continue
        offset = _slice_axis_offset(elts, idx)
        if fft_kind == "rfftn" and complex_axes is None and offset == -1:
            continue
        if complex_axes is not None:
            if offset is not None and offset not in complex_axes and idx not in complex_axes:
                continue
        return True, offset
    return False, None


def detect(source: str, rel_path: str = "") -> list[dict[str, Any]]:
    """Detect one-sided upper-tail zeroing on unshifted full complex FFT tensors."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return []

    imported_fft_names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            if "fft" in mod:
                for alias in node.names:
                    if alias.name in _FULL_FFT_NAMES | _REAL_MD_FFT_NAMES:
                        imported_fft_names[alias.asname or alias.name] = alias.name

    findings: list[dict[str, Any]] = []

    scopes: list[tuple[ast.AST, str]] = [(tree, "<module>")]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append((node, node.name))

    for scope, scope_name in scopes:
        if any(
            tok in scope_name.lower() for tok in ("hilbert", "analytic", "onesided", "one_sided")
        ):
            continue

        doubled_vars: set[str] = set()
        for n in ast.walk(scope):
            if n is not scope and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Mult):
                if _is_two_literal(n.value):
                    if isinstance(n.target, ast.Subscript) and isinstance(n.target.value, ast.Name):
                        doubled_vars.add(n.target.value.id)
            elif (
                isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Subscript)
                and isinstance(n.targets[0].value, ast.Name)
                and isinstance(n.value, ast.BinOp)
                and isinstance(n.value.op, ast.Mult)
                and (_is_two_literal(n.value.left) or _is_two_literal(n.value.right))
            ):
                doubled_vars.add(n.targets[0].value.id)

        fft_vars: dict[str, tuple[str, set[int] | None]] = {}

        def _walk_stmts(stmts: list[ast.stmt]) -> None:
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    tgt = stmt.targets[0]
                    if isinstance(tgt, ast.Name):
                        vname = tgt.id
                        if isinstance(stmt.value, ast.Call):
                            cpath = _callee_path(stmt.value.func)
                            leaf = cpath.rsplit(".", 1)[-1]
                            canonical = imported_fft_names.get(leaf) if "." not in cpath else None
                            if (
                                canonical is None
                                and leaf in (_FULL_FFT_NAMES | _REAL_MD_FFT_NAMES)
                                and "fft" in cpath.lower()
                            ):
                                canonical = leaf
                            if canonical is not None:
                                fft_vars[vname] = (
                                    canonical,
                                    _extract_fft_complex_axes(stmt.value, canonical),
                                )
                            elif (
                                isinstance(stmt.value.func, ast.Attribute)
                                and stmt.value.func.attr == "set"
                                and len(stmt.value.args) == 1
                                and _is_zero_literal(stmt.value.args[0])
                                and isinstance(stmt.value.func.value, ast.Subscript)
                            ):
                                sub = stmt.value.func.value
                                if (
                                    isinstance(sub.value, ast.Attribute)
                                    and sub.value.attr == "at"
                                    and isinstance(sub.value.value, ast.Name)
                                    and sub.value.value.id in fft_vars
                                ):
                                    src_id = sub.value.value.id
                                    fkind, caxes = fft_vars[src_id]
                                    fft_vars[vname] = (fkind, caxes)
                                    if src_id not in doubled_vars:
                                        hit, _ = _check_subscript_slice(sub.slice, fkind, caxes)
                                        if hit:
                                            findings.append(
                                                {
                                                    "line": stmt.lineno,
                                                    "col": stmt.col_offset,
                                                    "symbol": scope_name,
                                                    "confidence": "high",
                                                    "message": (
                                                        f"One-sided tail zeroing on unshifted {fkind} array "
                                                        f"`{src_id}` zeroes all negative frequencies; "
                                                        f"use symmetric frequency-magnitude masks (fftfreq) or "
                                                        f"two-sided slicing [k:-k]."
                                                    ),
                                                }
                                            )
                                else:
                                    fft_vars.pop(vname, None)
                            else:
                                fft_vars.pop(vname, None)
                        else:
                            if isinstance(stmt.value, ast.Name) and stmt.value.id in fft_vars:
                                fft_vars[vname] = fft_vars[stmt.value.id]
                            else:
                                fft_vars.pop(vname, None)
                    elif isinstance(tgt, ast.Subscript) and _is_zero_literal(stmt.value):
                        if (
                            isinstance(tgt.value, ast.Name)
                            and tgt.value.id in fft_vars
                            and tgt.value.id not in doubled_vars
                        ):
                            fkind, caxes = fft_vars[tgt.value.id]
                            hit, _ = _check_subscript_slice(tgt.slice, fkind, caxes)
                            if hit:
                                findings.append(
                                    {
                                        "line": stmt.lineno,
                                        "col": stmt.col_offset,
                                        "symbol": scope_name,
                                        "confidence": "high",
                                        "message": (
                                            f"One-sided tail zeroing on unshifted {fkind} array `{tgt.value.id}` "
                                            f"zeroes all negative frequencies (halving real-signal amplitude); "
                                            f"use a symmetric fftfreq mask or two-sided slice [k:-k]."
                                        ),
                                    }
                                )

                for attr in ("body", "orelse", "finalbody"):
                    sub_body = getattr(stmt, attr, None)
                    if isinstance(sub_body, list):
                        _walk_stmts(sub_body)
                if isinstance(stmt, _TRY_TYPES):
                    for handler in stmt.handlers:
                        _walk_stmts(handler.body)

        if hasattr(scope, "body") and isinstance(scope.body, list):
            try:
                _walk_stmts(scope.body)
            except RecursionError:
                pass

    return findings


SELF_TEST_POSITIVES: list[str] = [
    """import torch
def low_pass_2d(u, ratio):
    nx, ny = u.shape[-2], u.shape[-1]
    u_h = torch.fft.fft2(u, dim=(-2, -1))
    cx, cy = int(nx * ratio), int(ny * ratio)
    u_h[..., cx:, :] = 0
    u_h[..., :, cy:] = 0
    return torch.fft.ifft2(u_h, dim=(-2, -1)).real
""",
    """import numpy as np
def filter_signal(x, cutoff):
    spec = np.fft.fft(x)
    spec[cutoff:] = 0.0
    return np.fft.ifft(spec).real
""",
    """import jax.numpy as jnp
def jax_filter(x, k):
    hat = jnp.fft.fft(x)
    hat = hat.at[k:].set(0)
    return jnp.fft.ifft(hat).real
""",
]

SELF_TEST_NEGATIVES: list[str] = [
    """import torch
def symmetric_low_pass(u, ratio):
    nx, ny = u.shape[-2], u.shape[-1]
    u_h = torch.fft.fft2(u, dim=(-2, -1))
    fx = torch.fft.fftfreq(nx).abs()
    fy = torch.fft.fftfreq(ny).abs()
    mask = (fx[:, None] <= 0.5 * ratio) & (fy[None, :] <= 0.5 * ratio)
    u_h = u_h * mask
    return torch.fft.ifft2(u_h, dim=(-2, -1)).real
""",
    """import numpy as np
def rfft_low_pass(x, cutoff):
    spec = np.fft.rfft(x)
    spec[cutoff:] = 0
    return np.fft.irfft(spec, n=len(x))
""",
    """import numpy as np
def two_sided_slice_filter(x, cutoff):
    spec = np.fft.fft(x)
    spec[cutoff:-cutoff] = 0
    return np.fft.ifft(spec).real
""",
    """import numpy as np
def analytic_hilbert(x):
    n = len(x)
    spec = np.fft.fft(x)
    spec[1:n // 2] *= 2
    spec[n // 2 + 1:] = 0
    return np.fft.ifft(spec)
""",
    """import numpy as np
def roundtrip_then_truncate(x, cutoff):
    x = np.fft.fft(x)
    x = np.fft.ifft(x)
    x[cutoff:] = 0
    return x
""",
]
