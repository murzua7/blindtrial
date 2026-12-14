from __future__ import annotations

from typing import Any

from .jax_runtime import configure_jax_runtime

configure_jax_runtime()

import jax
import jax.numpy as jnp


Params = list[dict[str, jax.Array]]


def init_mlp(layers: list[int], key: jax.Array) -> Params:
    params: Params = []
    keys = jax.random.split(key, len(layers) - 1)
    for layer_key, n_in, n_out in zip(keys, layers[:-1], layers[1:]):
        std = jnp.sqrt(2.0 / (n_in + n_out))
        params.append(
            {
                "w": std
                * jax.random.normal(
                    layer_key,
                    (n_in, n_out),
                    dtype=jnp.float64,
                ),
                "b": jnp.zeros((n_out,), dtype=jnp.float64),
            }
        )
    return params


def forward_mlp(
    params: Params,
    inputs: jax.Array,
    lower_bounds: jax.Array,
    upper_bounds: jax.Array,
) -> jax.Array:
    features = 2.0 * (inputs - lower_bounds) / (upper_bounds - lower_bounds) - 1.0
    hidden = features
    for layer in params[:-1]:
        hidden = jnp.tanh(hidden @ layer["w"] + layer["b"])
    last = params[-1]
    return hidden @ last["w"] + last["b"]


def scalar_forward(
    params: Params,
    point: jax.Array,
    lower_bounds: jax.Array,
    upper_bounds: jax.Array,
) -> jax.Array:
    return jnp.squeeze(
        forward_mlp(params, point[jnp.newaxis, :], lower_bounds, upper_bounds),
        axis=(0, 1),
    )


def block_tree(value: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda leaf: leaf.block_until_ready() if hasattr(leaf, "block_until_ready") else leaf,
        value,
    )
