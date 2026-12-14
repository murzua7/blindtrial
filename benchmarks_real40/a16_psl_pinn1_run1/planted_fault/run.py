#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PINN Part I Run 1 `burgers_ct.py` + `networks.py`."""
from __future__ import annotations

import argparse, csv, json, os, sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).parent))
from pinn_jax import burgers_ct, networks  # noqa: E402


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

    tx = jnp.asarray(tx_l, dtype=jnp.float64)
    u = jnp.asarray(u_l, dtype=jnp.float64)
    lb = jnp.asarray([0.0, -1.0], dtype=jnp.float64)
    ub = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    params = networks.init_mlp(jax.random.PRNGKey(args.seed + 5), (2, 12, 1))
    pred = burgers_ct.predict_u(params, tx, lb, ub)
    res = burgers_ct.residual_batch(params, tx, lb, ub, input_order="tx", viscosity=0.01 / jnp.pi)
    out = {
        "row0_pred": float(pred[0]),
        "last_pred": float(pred[-1]),
        "mean_pred": float(jnp.mean(pred)),
        "mean_sq_residual": float(jnp.mean(res ** 2)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
