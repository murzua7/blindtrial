#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PINN Part I Run 2 `models.py`."""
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
import models  # noqa: E402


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
    params = models.init_mlp_params(jax.random.PRNGKey(args.seed + 7), (2, 16, 16, 1))
    y = models.mlp_forward(params, tx).reshape(-1)
    out = {
        "row0_out": float(y[0]),
        "mean_out": float(jnp.mean(y)),
        "std_out": float(jnp.std(y)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
