#!/usr/bin/env python3
"""Thin CLI wrapper invoking unmodified upstream PSL PIFT Run 1 `bases.py` + `energies.py`."""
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
import bases  # noqa: E402
import energies  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xs = []
    with Path(args.data).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append(float(row["x"]))
    x = jnp.asarray(xs, dtype=jnp.float64)
    theta = jnp.asarray([0.8, 0.5, -0.3, 0.4, 0.2], dtype=jnp.float64)
    b_left, b_right = 1.0, 0.1
    phi = bases.boundary_satisfied_field_1d(x, theta, b_left, b_right)
    phi_p = bases.boundary_satisfied_field_1d_derivative(x, theta, b_left, b_right)
    edens = energies.heat_energy_density(phi, phi_p, x, diffusion=0.25)
    phi_0 = float(bases.boundary_satisfied_field_1d(jnp.asarray(0.0), theta, b_left, b_right))
    phi_1 = float(bases.boundary_satisfied_field_1d(jnp.asarray(1.0), theta, b_left, b_right))
    out = {
        "phi_at_0": phi_0,
        "phi_at_1": phi_1,
        "mean_phi": float(jnp.mean(phi)),
        "mean_energy_density": float(jnp.mean(edens)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
