"""Zero-token differentiable-programming probes for Python, NumPy, JAX, and PyTorch callables.

Built strictly on the Python standard library (zero runtime dependencies in BlindTrial itself).
Each probe executes inside the target's isolated container using whatever numerical stack
(JAX, PyTorch, or NumPy) is installed there, catching five silent autodiff/numerical bug classes:
  1. Single-`where` dead-branch NaN reverse-mode gradient leaks at boundary/zero inputs.
  2. Reverse-mode gradient vs central finite-difference discrepancies (broken custom_vjp/backward).
  3. Silent NaN absorption (returning finite outputs when given NaN inputs instead of raising/NaN).
  4. JAX eager vs `jax.jit` vs `jax.vmap` parity violations.
  5. Silent float64 -> float32 precision downgrades.
"""

from __future__ import annotations

import re

from blindtrial.sandbox import CONVICT_EXIT_CODE, PASS_EXIT_CODE
from blindtrial.spec import FailureClass, WitnessScript

AUTODIFF_FRAMEWORKS: tuple[str, ...] = ("auto", "jax", "torch", "numpy")
_SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")


def _validate_symbol(symbol: str) -> tuple[str, str]:
    cleaned = symbol.strip()
    if not _SYMBOL_RE.match(cleaned):
        raise ValueError(
            f"Target symbol must match 'pkg.module:callable_name', got {symbol!r}"
        )
    mod_name, attr_name = cleaned.split(":", 1)
    return mod_name, attr_name


_LOADER_PREAMBLE = """\
import importlib
import json
import math
import os
import sys
from pathlib import Path

_TDIR = Path(os.environ["BLINDTRIAL_TARGET_DIR"])
for _cand in (_TDIR / "src", _TDIR):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))


def _load_target(mod_name: str, attr_name: str):
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr_name)
    if not callable(fn):
        raise TypeError(f"{mod_name}:{attr_name} is not callable")
    return fn


def _detect_framework(requested: str) -> str:
    if requested != "auto":
        return requested
    for name in ("jax", "torch", "numpy"):
        try:
            importlib.import_module(name)
            return name
        except ImportError:
            continue
    return "python"


def _to_flat_floats(val) -> list[float]:
    if isinstance(val, (int, float)):
        return [float(val)]
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    if hasattr(val, "tolist"):
        raw = val.tolist()
    else:
        raw = val
    out = []
    stack = [raw]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (list, tuple)):
            stack.extend(reversed(cur))
        else:
            out.append(float(cur))
    return out
"""


def build_boundary_grad_finiteness_probe(
    symbol: str,
    *,
    framework: str = "auto",
    input_dim: int = 4,
) -> WitnessScript:
    """Detect reverse-mode NaN/Inf gradient leaks at zero/negative/boundary inputs."""
    mod_name, attr_name = _validate_symbol(symbol)
    if framework not in AUTODIFF_FRAMEWORKS:
        raise ValueError(f"Unknown framework {framework!r}; allowed: {list(AUTODIFF_FRAMEWORKS)}")
    if input_dim < 1:
        raise ValueError(f"input_dim must be >= 1, got {input_dim!r}")
    code = (
        _LOADER_PREAMBLE
        + f"""
_MOD = {mod_name!r}
_ATTR = {attr_name!r}
_REQ_FW = {framework!r}
_DIM = {int(input_dim)}

def main():
    fw = _detect_framework(_REQ_FW)
    fn = _load_target(_MOD, _ATTR)
    test_vecs = [
        [0.0] * _DIM,
        [(-1.0 if i % 2 == 0 else 0.0) for i in range(_DIM)],
        [(1e-8 if i % 2 == 0 else -1e-8) for i in range(_DIM)],
        [float(i + 1) * 0.25 for i in range(_DIM)],
    ]
    nonfinite_grad_count = 0
    finite_primal_checked = 0
    if fw == "jax":
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        scalar_fn = lambda v: jnp.sum(jnp.asarray(fn(v)))
        grad_fn = jax.grad(scalar_fn)
        for vec in test_vecs:
            x = jnp.asarray(vec, dtype=jnp.float64)
            p_vals = _to_flat_floats(scalar_fn(x))
            if not all(math.isfinite(v) for v in p_vals):
                continue
            finite_primal_checked += 1
            g_vals = _to_flat_floats(grad_fn(x))
            if not all(math.isfinite(g) for g in g_vals):
                nonfinite_grad_count += 1
    elif fw == "torch":
        import torch
        for vec in test_vecs:
            x = torch.tensor(vec, dtype=torch.float64, requires_grad=True)
            out = fn(x)
            scalar = out.sum() if hasattr(out, "sum") else out
            p_vals = _to_flat_floats(scalar)
            if not all(math.isfinite(v) for v in p_vals):
                continue
            finite_primal_checked += 1
            (grad_x,) = torch.autograd.grad(scalar, x, allow_unused=True)
            if grad_x is not None:
                g_vals = _to_flat_floats(grad_x)
                if not all(math.isfinite(g) for g in g_vals):
                    nonfinite_grad_count += 1
    metrics = {{
        "finite_primal_checked": float(finite_primal_checked),
        "nonfinite_grad_count": float(nonfinite_grad_count),
    }}
    print(json.dumps(metrics))
    sys.exit({CONVICT_EXIT_CODE} if nonfinite_grad_count > 0 else {PASS_EXIT_CODE})

if __name__ == "__main__":
    main()
"""
    )
    return WitnessScript(
        name="ad_boundary_reverse_grad_finiteness",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description=f"Check reverse-mode gradient finiteness at zero/boundary inputs for {symbol}",
        code=code,
    )


def build_grad_vs_finite_diff_probe(
    symbol: str,
    *,
    framework: str = "auto",
    input_dim: int = 4,
    rtol: float = 1e-3,
    atol: float = 1e-5,
    eps: float = 1e-6,
) -> WitnessScript:
    """Compare reverse-mode gradient against central finite differences at an interior point."""
    mod_name, attr_name = _validate_symbol(symbol)
    if framework not in AUTODIFF_FRAMEWORKS:
        raise ValueError(f"Unknown framework {framework!r}; allowed: {list(AUTODIFF_FRAMEWORKS)}")
    if input_dim < 1:
        raise ValueError(f"input_dim must be >= 1, got {input_dim!r}")
    code = (
        _LOADER_PREAMBLE
        + f"""
_MOD = {mod_name!r}
_ATTR = {attr_name!r}
_REQ_FW = {framework!r}
_DIM = {int(input_dim)}
_RTOL = {float(rtol)!r}
_ATOL = {float(atol)!r}
_EPS = {float(eps)!r}

def main():
    fw = _detect_framework(_REQ_FW)
    fn = _load_target(_MOD, _ATTR)
    base = [0.37 + 0.31 * i for i in range(_DIM)]
    ad_grad = None
    fd_grad = None
    if fw == "jax":
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        scalar_fn = lambda v: jnp.sum(jnp.asarray(fn(v)))
        x0 = jnp.asarray(base, dtype=jnp.float64)
        ad_grad = _to_flat_floats(jax.grad(scalar_fn)(x0))
        fd_grad = []
        for i in range(_DIM):
            p = list(base); p[i] += _EPS
            m = list(base); m[i] -= _EPS
            vp = float(scalar_fn(jnp.asarray(p, dtype=jnp.float64)))
            vm = float(scalar_fn(jnp.asarray(m, dtype=jnp.float64)))
            fd_grad.append((vp - vm) / (2.0 * _EPS))
    elif fw == "torch":
        import torch
        x0 = torch.tensor(base, dtype=torch.float64, requires_grad=True)
        out = fn(x0)
        scalar = out.sum() if hasattr(out, "sum") else out
        (gx,) = torch.autograd.grad(scalar, x0, allow_unused=True)
        ad_grad = [0.0] * _DIM if gx is None else _to_flat_floats(gx)
        fd_grad = []
        with torch.no_grad():
            for i in range(_DIM):
                p = list(base); p[i] += _EPS
                m = list(base); m[i] -= _EPS
                op = fn(torch.tensor(p, dtype=torch.float64))
                om = fn(torch.tensor(m, dtype=torch.float64))
                vp = float(op.sum() if hasattr(op, "sum") else op)
                vm = float(om.sum() if hasattr(om, "sum") else om)
                fd_grad.append((vp - vm) / (2.0 * _EPS))
    if ad_grad is None or fd_grad is None:
        print(json.dumps({{"checked": 0.0}}))
        sys.exit({PASS_EXIT_CODE})
    nonfinite = any(not math.isfinite(g) for g in ad_grad) or any(
        not math.isfinite(g) for g in fd_grad
    )
    if nonfinite:
        print(json.dumps({{"nonfinite_grad": 1.0}}))
        sys.exit({CONVICT_EXIT_CODE})
    max_err = max(abs(a - f) for a, f in zip(ad_grad, fd_grad))
    max_ref = max(abs(f) for f in fd_grad) if fd_grad else 0.0
    tol = _ATOL + _RTOL * max_ref
    metrics = {{
        "max_grad_err": float(max_err),
        "max_fd_ref": float(max_ref),
        "tol": float(tol),
    }}
    print(json.dumps(metrics))
    sys.exit({CONVICT_EXIT_CODE} if max_err > tol else {PASS_EXIT_CODE})

if __name__ == "__main__":
    main()
"""
    )
    return WitnessScript(
        name="ad_grad_vs_finite_diff",
        failure_class=FailureClass.FORMULA_OR_LAG,
        description=f"Check reverse-mode gradient against central finite differences for {symbol}",
        code=code,
    )


def build_nan_absorption_probe(
    symbol: str,
    *,
    framework: str = "auto",
    input_dim: int = 4,
) -> WitnessScript:
    """Detect silent NaN absorption where NaN inputs produce all-finite outputs without raising."""
    mod_name, attr_name = _validate_symbol(symbol)
    if framework not in AUTODIFF_FRAMEWORKS:
        raise ValueError(f"Unknown framework {framework!r}; allowed: {list(AUTODIFF_FRAMEWORKS)}")
    if input_dim < 1:
        raise ValueError(f"input_dim must be >= 1, got {input_dim!r}")
    code = (
        _LOADER_PREAMBLE
        + f"""
_MOD = {mod_name!r}
_ATTR = {attr_name!r}
_REQ_FW = {framework!r}
_DIM = {int(input_dim)}

def main():
    fw = _detect_framework(_REQ_FW)
    fn = _load_target(_MOD, _ATTR)
    vec = [float("nan")] + [0.5 * (i + 1) for i in range(_DIM - 1)]
    if fw == "jax":
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        x = jnp.asarray(vec, dtype=jnp.float64)
    elif fw == "torch":
        import torch
        x = torch.tensor(vec, dtype=torch.float64)
    elif fw == "numpy":
        import numpy as np
        x = np.asarray(vec, dtype=np.float64)
    else:
        x = vec
    try:
        out = fn(x)
    except ValueError:
        print(json.dumps({{"rejected_nan_loudly": 1.0, "absorbed_nan": 0.0}}))
        sys.exit({PASS_EXIT_CODE})
    vals = _to_flat_floats(out)
    all_finite = bool(vals) and all(math.isfinite(v) for v in vals)
    print(json.dumps({{"rejected_nan_loudly": 0.0, "absorbed_nan": 1.0 if all_finite else 0.0}}))
    sys.exit({CONVICT_EXIT_CODE} if all_finite else {PASS_EXIT_CODE})

if __name__ == "__main__":
    main()
"""
    )
    return WitnessScript(
        name="ad_nan_absorption_gate",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description=f"Check that {symbol} either raises ValueError or propagates NaN on NaN input",
        code=code,
    )


def build_jit_vmap_parity_probe(
    symbol: str,
    *,
    framework: str = "auto",
    input_dim: int = 4,
    atol: float = 1e-10,
) -> WitnessScript:
    """Compare eager, `jax.jit`, and `jax.vmap` outputs on JAX callables."""
    mod_name, attr_name = _validate_symbol(symbol)
    if framework not in AUTODIFF_FRAMEWORKS:
        raise ValueError(f"Unknown framework {framework!r}; allowed: {list(AUTODIFF_FRAMEWORKS)}")
    code = (
        _LOADER_PREAMBLE
        + f"""
_MOD = {mod_name!r}
_ATTR = {attr_name!r}
_REQ_FW = {framework!r}
_DIM = {int(input_dim)}
_ATOL = {float(atol)!r}

def main():
    fw = _detect_framework(_REQ_FW)
    if fw != "jax":
        print(json.dumps({{"jax_checked": 0.0, "max_parity_err": 0.0}}))
        sys.exit({PASS_EXIT_CODE})
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    fn = _load_target(_MOD, _ATTR)
    rows = [[0.25 * (r + 1) + 0.1 * i for i in range(_DIM)] for r in range(3)]
    batch = jnp.asarray(rows, dtype=jnp.float64)
    eager_rows = [_to_flat_floats(fn(batch[r])) for r in range(3)]
    jit_fn = jax.jit(fn)
    jit_rows = [_to_flat_floats(jit_fn(batch[r])) for r in range(3)]
    vmap_out = jax.vmap(fn)(batch)
    vmap_rows = [_to_flat_floats(vmap_out[r]) for r in range(3)]
    max_err = 0.0
    for r in range(3):
        for a, b, c in zip(eager_rows[r], jit_rows[r], vmap_rows[r]):
            max_err = max(max_err, abs(a - b), abs(a - c))
    print(json.dumps({{"jax_checked": 1.0, "max_parity_err": float(max_err)}}))
    sys.exit({CONVICT_EXIT_CODE} if max_err > _ATOL else {PASS_EXIT_CODE})

if __name__ == "__main__":
    main()
"""
    )
    return WitnessScript(
        name="ad_jit_vmap_parity",
        failure_class=FailureClass.SYMMETRY_VIOLATION,
        description=f"Check eager vs jax.jit vs jax.vmap numerical parity for {symbol}",
        code=code,
    )


def build_fp64_precision_probe(
    symbol: str,
    *,
    framework: str = "auto",
    input_dim: int = 4,
) -> WitnessScript:
    """Detect silent float64 -> float32 precision downgrade on float64 array inputs."""
    mod_name, attr_name = _validate_symbol(symbol)
    if framework not in AUTODIFF_FRAMEWORKS:
        raise ValueError(f"Unknown framework {framework!r}; allowed: {list(AUTODIFF_FRAMEWORKS)}")
    code = (
        _LOADER_PREAMBLE
        + f"""
_MOD = {mod_name!r}
_ATTR = {attr_name!r}
_REQ_FW = {framework!r}
_DIM = {int(input_dim)}

def main():
    fw = _detect_framework(_REQ_FW)
    fn = _load_target(_MOD, _ATTR)
    vec = [0.25 * (i + 1) for i in range(_DIM)]
    if fw == "jax":
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        out = fn(jnp.asarray(vec, dtype=jnp.float64))
    elif fw == "torch":
        import torch
        out = fn(torch.tensor(vec, dtype=torch.float64))
    elif fw == "numpy":
        import numpy as np
        out = fn(np.asarray(vec, dtype=np.float64))
    else:
        print(json.dumps({{"checked": 0.0, "downgraded_fp32": 0.0}}))
        sys.exit({PASS_EXIT_CODE})
    dtype_str = str(getattr(out, "dtype", "float64")).lower()
    downgraded = ("float32" in dtype_str) or ("float16" in dtype_str) or ("bfloat16" in dtype_str)
    print(json.dumps({{"checked": 1.0, "downgraded_fp32": 1.0 if downgraded else 0.0}}))
    sys.exit({CONVICT_EXIT_CODE} if downgraded else {PASS_EXIT_CODE})

if __name__ == "__main__":
    main()
"""
    )
    return WitnessScript(
        name="ad_fp64_precision_guard",
        failure_class=FailureClass.IDENTITY_VIOLATION,
        description=f"Check that {symbol} preserves float64 precision without silent downgrade",
        code=code,
    )


def build_autodiff_probes(
    symbol: str,
    *,
    framework: str = "auto",
    input_dim: int = 4,
    rtol: float = 1e-3,
    atol: float = 1e-5,
    eps: float = 1e-6,
    check_fp64: bool = True,
) -> tuple[WitnessScript, ...]:
    """Build the complete zero-token differentiable-programming probe pack for `pkg.mod:fn`."""
    probes: list[WitnessScript] = [
        build_boundary_grad_finiteness_probe(symbol, framework=framework, input_dim=input_dim),
        build_grad_vs_finite_diff_probe(
            symbol, framework=framework, input_dim=input_dim, rtol=rtol, atol=atol, eps=eps
        ),
        build_nan_absorption_probe(symbol, framework=framework, input_dim=input_dim),
    ]
    if framework in ("auto", "jax"):
        probes.append(build_jit_vmap_parity_probe(symbol, framework=framework, input_dim=input_dim))
    if check_fp64:
        probes.append(build_fp64_precision_probe(symbol, framework=framework, input_dim=input_dim))
    return tuple(probes)
