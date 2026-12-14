from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp


def init_mlp_params(key: jax.Array, layers: Sequence[int]) -> list[dict[str, jax.Array]]:
    params = []
    keys = jax.random.split(key, len(layers) - 1)
    for subkey, in_dim, out_dim in zip(keys, layers[:-1], layers[1:]):
        limit = jnp.sqrt(6.0 / (in_dim + out_dim))
        weights = jax.random.uniform(subkey, (in_dim, out_dim), minval=-limit, maxval=limit)
        biases = jnp.zeros((out_dim,), dtype=jnp.float64)
        params.append({"w": weights.astype(jnp.float64), "b": biases})
    return params


def mlp_forward(params: list[dict[str, jax.Array]], inputs: jax.Array) -> jax.Array:
    activations = inputs
    for layer in params[:-1]:
        activations = jnp.tanh(activations @ layer["w"] + layer["b"])
    final = params[-1]
    return activations @ final["w"] + final["b"]

