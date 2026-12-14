#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PINN Part II Run 1 `burgers_ct_identification.py`."""
from __future__ import annotations

import argparse, csv, json, os, sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).parent))
from pinn_jax_identification import burgers_ct_identification as bid, networks  # noqa: E402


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
    lb = jnp.asarray([0.0, -1.0], dtype=jnp.float64)
    ub = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    net = networks.init_mlp(jax.random.PRNGKey(args.seed + 23), (2, 12, 1))
    model = {
        "network": net,
        "lambda1": jnp.asarray(1.0, dtype=jnp.float64),
        "lambda2": jnp.asarray(0.5, dtype=jnp.float64),
    }
    res = bid.residual_batch(model, tx, lb, ub, input_order="tx", lambda2_parameterization="raw")
    u_pred = bid.predict_u(model, tx, lb, ub)
    out = {
        "row0_u": float(u_pred[0]),
        "row0_residual": float(res[0]),
        "mean_residual": float(jnp.mean(res)),
        "mean_sq_residual": float(jnp.mean(res ** 2)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
