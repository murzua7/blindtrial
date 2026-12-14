#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PINN Part II Run 3 `burgers_ct_identification.py`."""
from __future__ import annotations

import argparse, csv, json, os, sys, types
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

# Provide writable /tmp cache shim for jax_runtime + stub unused jaxopt before importing verbatim upstream module
sys.path.insert(0, str(Path(__file__).parent))
_p2 = types.ModuleType("pinn2")
_p2.__path__ = [str(Path(__file__).parent / "pinn2")]
_jr = types.ModuleType("pinn2.jax_runtime")
_jr.configure_jax_runtime = lambda: None
_jo = types.ModuleType("jaxopt")
_jo.LBFGS = object
sys.modules["pinn2"] = _p2
sys.modules["pinn2.jax_runtime"] = _jr
sys.modules["jaxopt"] = _jo

from pinn2 import burgers_ct_identification as bid, models  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tx_l, u_l = [], []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tx_l.append([float(row["t"]), float(row["x"])])
            u_l.append(float(row["u"]))

    pts = jnp.asarray(tx_l, dtype=jnp.float64)
    vals = jnp.asarray(u_l, dtype=jnp.float64)
    lb = jnp.asarray([0.0, -1.0], dtype=jnp.float64)
    ub = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    net = models.init_mlp([2, 12, 1], jax.random.PRNGKey(args.seed + 37))
    # Add nonzero output bias so mean(preds) is clearly nonzero
    net[-1]["b"] = jnp.asarray([1.5], dtype=jnp.float64)
    preds = bid._predict_batch(net, pts, lb, ub)
    state = {"network": net, "lambda1": jnp.asarray(1.0), "lambda2_raw": jnp.asarray(-3.0)}
    loss, aux = bid._loss_from_state(state, pts, vals, lb, ub)
    out = {
        "row0_pred": float(preds[0]),
        "mean_pred": float(jnp.mean(preds)),
        "total_loss": float(loss),
        "mse_u": float(aux["mse_u"]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
