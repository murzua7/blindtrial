import argparse
import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np

try:
    import jax.numpy as jnp
except ImportError:
    _jax = types.ModuleType("jax")
    _jax.config = types.SimpleNamespace(update=lambda *args, **kwargs: None)
    _jax.numpy = np
    sys.modules["jax"] = _jax
    sys.modules["jax.numpy"] = np
    jnp = np

_core_path = Path(__file__).resolve().parent / "sindy_jax" / "core.py"
_spec = importlib.util.spec_from_file_location("sindy_jax_core", str(_core_path))
assert _spec is not None and _spec.loader is not None
core = importlib.util.module_from_spec(_spec)
sys.modules["sindy_jax_core"] = core
_spec.loader.exec_module(core)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    xs, dxs = [], []
    with Path(a.data).open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            xs.append([float(r["x"]), float(r["y"]), float(r["z"])])
            dxs.append([float(r["dx"]), float(r["dy"]), float(r["dz"])])
    states = jnp.asarray(xs, dtype=jnp.float64)
    targets = jnp.asarray(dxs, dtype=jnp.float64)

    exps = core.monomial_exponents(3, 2)
    theta = core.build_polynomial_library(states, exps)
    res = core.sequential_thresholded_least_squares(
        theta, targets, ("x", "y", "z"), exps, threshold=0.1, max_iterations=10
    )
    coef = np.asarray(res.coefficients, dtype=np.float64)
    terms = list(res.terms)
    pred = np.asarray(theta, dtype=np.float64) @ coef
    tgt = np.asarray(targets, dtype=np.float64)
    ss_res = float(np.sum((tgt - pred) ** 2))
    ss_tot = float(np.sum((tgt - np.mean(tgt, axis=0, keepdims=True)) ** 2))
    fit_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    metrics = {
        "fit_r2": float(fit_r2),
        "active_terms": float(np.sum(np.abs(coef) >= 0.1)),
        "coef_dx_x": float(coef[terms.index("x"), 0]),
        "coef_dx_y": float(coef[terms.index("y"), 0]),
        "coef_dy_x": float(coef[terms.index("x"), 1]),
        "coef_dy_y": float(coef[terms.index("y"), 1]),
        "coef_dy_xz": float(coef[terms.index("xz"), 1]),
        "coef_dz_z": float(coef[terms.index("z"), 2]),
        "coef_dz_xy": float(coef[terms.index("xy"), 2]),
    }
    Path(a.out).write_text(json.dumps(metrics), encoding="utf-8")


if __name__ == "__main__":
    main()
