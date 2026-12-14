from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp


Params = list[dict[str, jax.Array]]


def glorot_weight(
    key: jax.Array,
    shape: tuple[int, int],
    *,
    scheme: str,
) -> jax.Array:
    in_dim, out_dim = shape
    scheme_name = scheme.strip().lower()
    if scheme_name == "glorot_uniform":
        limit = jnp.sqrt(6.0 / (in_dim + out_dim))
        return jax.random.uniform(key, shape, minval=-limit, maxval=limit)
    std = jnp.sqrt(2.0 / (in_dim + out_dim))
    if scheme_name == "glorot_truncated_normal":
        return std * jax.random.truncated_normal(key, lower=-2.0, upper=2.0, shape=shape)
    if scheme_name == "glorot_normal":
        return std * jax.random.normal(key, shape)
    raise ValueError(
        f"Unsupported init scheme {scheme!r}. "
        "Expected 'glorot_normal', 'glorot_uniform', or 'glorot_truncated_normal'."
    )


def init_mlp(
    key: jax.Array,
    layer_sizes: Sequence[int],
    *,
    scheme: str = "glorot_normal",
) -> Params:
    params: Params = []
    keys = jax.random.split(key, len(layer_sizes) - 1)
    for layer_key, in_dim, out_dim in zip(keys, layer_sizes[:-1], layer_sizes[1:]):
        weight = glorot_weight(layer_key, (in_dim, out_dim), scheme=scheme)
        bias = jnp.zeros((out_dim,))
        params.append({"w": weight, "b": bias})
    return params


def apply_mlp(params: Params, inputs: jax.Array) -> jax.Array:
    activations = inputs
    for layer in params[:-1]:
        activations = jnp.tanh(activations @ layer["w"] + layer["b"])
    last = params[-1]
    return activations @ last["w"] + last["b"]


def parameter_count(params: Params) -> int:
    total = 0
    for layer in params:
        total += layer["w"].size + layer["b"].size
    return int(total)
