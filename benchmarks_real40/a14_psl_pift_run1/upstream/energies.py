from __future__ import annotations

import jax.numpy as jnp


def heat_source(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.exp(-x)


def heat_energy_density(
    phi: jnp.ndarray,
    phi_prime: jnp.ndarray,
    x: jnp.ndarray,
    diffusion: float,
) -> jnp.ndarray:
    return 0.5 * diffusion * jnp.square(phi_prime) - phi * heat_source(x)

