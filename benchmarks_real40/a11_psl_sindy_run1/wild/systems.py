from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def linear_2d_rhs(state: jnp.ndarray) -> jnp.ndarray:
    matrix = jnp.asarray([[-0.1, 2.0], [-2.0, -0.1]], dtype=state.dtype)
    return matrix @ state


def cubic_2d_rhs(state: jnp.ndarray) -> jnp.ndarray:
    matrix = jnp.asarray([[-0.1, 2.0], [-2.0, -0.1]], dtype=state.dtype)
    return matrix @ (state ** 3)


def linear_3d_rhs(state: jnp.ndarray) -> jnp.ndarray:
    matrix = jnp.asarray([[-0.1, 2.0, 0.0], [-2.0, -0.1, 0.0], [0.0, 0.0, -0.3]], dtype=state.dtype)
    return matrix @ state


def lorenz_rhs(state: jnp.ndarray) -> jnp.ndarray:
    sigma = 10.0
    beta = 8.0 / 3.0
    rho = 28.0
    x, y, z = state
    return jnp.asarray(
        [
            sigma * (y - x),
            x * (rho - z) - y,
            x * y - beta * z,
        ],
        dtype=state.dtype,
    )


def rk4_step(rhs, state: jnp.ndarray, dt: float) -> jnp.ndarray:
    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_fixed_step(rhs, initial_state: jnp.ndarray, dt: float, num_steps: int) -> jnp.ndarray:
    def body(state, _):
        next_state = rk4_step(rhs, state, dt)
        return next_state, next_state

    _, states = jax.lax.scan(body, initial_state, xs=None, length=num_steps - 1)
    return jnp.vstack([initial_state[None, :], states])


def simulate_many(rhs, initial_conditions: jnp.ndarray, dt: float, num_steps: int) -> jnp.ndarray:
    simulate_one = partial(integrate_fixed_step, rhs, dt=dt, num_steps=num_steps)
    return jax.vmap(simulate_one)(initial_conditions)
