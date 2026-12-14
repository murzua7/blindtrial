from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)


Array = jax.Array


@dataclass
class TrainResult:
    params: tuple[dict[str, Array], ...]
    initial_loss: float
    final_loss: float
    iterations: int
    function_evals: int
    wall_seconds: float
    success: bool
    message: str


def glorot_init(key: Array, layers: tuple[int, ...]) -> tuple[dict[str, Array], ...]:
    params = []
    keys = jax.random.split(key, len(layers) - 1)
    for subkey, fan_in, fan_out in zip(keys, layers[:-1], layers[1:]):
        std = np.sqrt(2.0 / (fan_in + fan_out))
        weights = std * jax.random.normal(subkey, (fan_in, fan_out), dtype=jnp.float64)
        bias = jnp.zeros((fan_out,), dtype=jnp.float64)
        params.append({"W": weights, "b": bias})
    return tuple(params)


def mlp_apply(params: tuple[dict[str, Array], ...], inputs: Array) -> Array:
    hidden = inputs
    for layer in params[:-1]:
        hidden = jnp.tanh(hidden @ layer["W"] + layer["b"])
    final = params[-1]
    return hidden @ final["W"] + final["b"]


def mlp_apply_with_derivatives(
    params: tuple[dict[str, Array], ...],
    inputs: Array,
) -> tuple[Array, Array, Array, Array]:
    """Return network outputs and derivatives wrt t and x for tanh MLPs."""

    hidden = inputs
    du_dt = jnp.broadcast_to(jnp.array([1.0, 0.0], dtype=inputs.dtype), hidden.shape)
    du_dx = jnp.broadcast_to(jnp.array([0.0, 1.0], dtype=inputs.dtype), hidden.shape)
    d2u_dxx = jnp.zeros_like(hidden)

    for layer in params[:-1]:
        weights = layer["W"]
        bias = layer["b"]
        pre = hidden @ weights + bias
        dpre_dt = du_dt @ weights
        dpre_dx = du_dx @ weights
        d2pre_dxx = d2u_dxx @ weights

        hidden = jnp.tanh(pre)
        sech2 = 1.0 - hidden**2
        du_dt = sech2 * dpre_dt
        du_dx = sech2 * dpre_dx
        d2u_dxx = sech2 * d2pre_dxx - 2.0 * hidden * sech2 * (dpre_dx**2)

    final = params[-1]
    values = hidden @ final["W"] + final["b"]
    values_dt = du_dt @ final["W"]
    values_dx = du_dx @ final["W"]
    values_dxx = d2u_dxx @ final["W"]
    return values, values_dt, values_dx, values_dxx


def mlp_apply_with_x_derivatives(
    params: tuple[dict[str, Array], ...],
    inputs: Array,
) -> tuple[Array, Array, Array]:
    """Return network outputs and first/second x-derivatives for 1D tanh MLPs."""

    hidden = inputs
    du_dx = jnp.ones_like(hidden)
    d2u_dxx = jnp.zeros_like(hidden)

    for layer in params[:-1]:
        weights = layer["W"]
        bias = layer["b"]
        pre = hidden @ weights + bias
        dpre_dx = du_dx @ weights
        d2pre_dxx = d2u_dxx @ weights

        hidden = jnp.tanh(pre)
        sech2 = 1.0 - hidden**2
        du_dx = sech2 * dpre_dx
        d2u_dxx = sech2 * d2pre_dxx - 2.0 * hidden * sech2 * (dpre_dx**2)

    final = params[-1]
    values = hidden @ final["W"] + final["b"]
    values_dx = du_dx @ final["W"]
    values_dxx = d2u_dxx @ final["W"]
    return values, values_dx, values_dxx


def latin_hypercube(
    n_samples: int,
    lower: np.ndarray,
    upper: np.ndarray,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dims = lower.size
    result = np.empty((n_samples, dims), dtype=np.float64)
    for dim in range(dims):
        cut = np.linspace(0.0, 1.0, n_samples + 1)
        u = rng.uniform(cut[:-1], cut[1:])
        rng.shuffle(u)
        result[:, dim] = lower[dim] + (upper[dim] - lower[dim]) * u
    return result


def train_lbfgs(
    params0: tuple[dict[str, Array], ...],
    loss_fn: Callable[[tuple[dict[str, Array], ...]], Array],
    *,
    maxiter: int,
    maxfun: int,
    maxls: int,
    gtol: float,
    ftol: float,
) -> TrainResult:
    flat0, unravel = ravel_pytree(params0)
    loss_and_grad = jax.jit(jax.value_and_grad(lambda flat: loss_fn(unravel(flat))))

    initial_loss = float(loss_fn(params0))
    start = time.perf_counter()

    def objective(flat_np: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = loss_and_grad(jnp.asarray(flat_np))
        return float(value), np.asarray(grad, dtype=np.float64)

    result = minimize(
        objective,
        np.asarray(flat0, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": maxiter,
            "maxfun": maxfun,
            "maxls": maxls,
            "gtol": gtol,
            "ftol": ftol,
        },
    )
    wall_seconds = time.perf_counter() - start
    params = unravel(jnp.asarray(result.x))
    final_loss = float(loss_fn(params))
    return TrainResult(
        params=params,
        initial_loss=initial_loss,
        final_loss=final_loss,
        iterations=int(getattr(result, "nit", 0)),
        function_evals=int(getattr(result, "nfev", 0)),
        wall_seconds=wall_seconds,
        success=bool(result.success),
        message=str(result.message),
    )
