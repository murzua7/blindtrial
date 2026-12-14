#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PINN Part I Run 3 `common.py`."""
from __future__ import annotations
import sys as _bt_sys
from pathlib import Path as _bt_Path
_bt_sys.path.insert(0, str(_bt_Path(__file__).resolve().parent))

import argparse, csv, json, os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import common  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tx_l = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            tx_l.append([float(row["t"]), float(row["x"])])
    tx = jnp.asarray(tx_l, dtype=jnp.float64)
    params = common.glorot_init(jax.random.PRNGKey(args.seed + 19), (2, 64, 64, 1))
    vals, v_dt, v_dx, v_dxx = common.mlp_apply_with_derivatives(params, tx)
    w_mid = params[1]["W"]  # shape (64, 64): Glorot target std = sqrt(2 / 128) = 0.125
    out = {
        "hidden_weight_std": float(jnp.std(w_mid)),
        "hidden_weight_var": float(jnp.var(w_mid)),
        "mean_u": float(jnp.mean(vals)),
        "mean_abs_du_dx": float(jnp.mean(jnp.abs(v_dx))),
        "mean_abs_d2u_dxx": float(jnp.mean(jnp.abs(v_dxx))),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
