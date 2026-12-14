from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class STLSQResult:
    terms: tuple[str, ...]
    exponents: np.ndarray
    coefficients: np.ndarray
    threshold: float
    max_iterations: int


def monomial_exponents(num_variables: int, max_degree: int) -> np.ndarray:
    exponents: list[tuple[int, ...]] = [tuple([0] * num_variables)]
    for degree in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(num_variables), degree):
            counts = [0] * num_variables
            for index in combo:
                counts[index] += 1
            exponents.append(tuple(counts))
    return np.asarray(exponents, dtype=np.int32)


def monomial_labels(variable_names: tuple[str, ...], exponents: np.ndarray) -> tuple[str, ...]:
    labels: list[str] = []
    for exponent_row in exponents:
        pieces = [name * int(power) for name, power in zip(variable_names, exponent_row) if int(power) > 0]
        labels.append("".join(pieces) if pieces else "")
    return tuple(labels)


def build_polynomial_library(states: jnp.ndarray, exponents: np.ndarray) -> jnp.ndarray:
    exponents_array = jnp.asarray(exponents, dtype=states.dtype)
    powers = jnp.power(states[:, None, :], exponents_array[None, :, :])
    return jnp.prod(powers, axis=-1)


def sequential_thresholded_least_squares(
    theta: jnp.ndarray,
    targets: jnp.ndarray,
    variable_names: tuple[str, ...],
    exponents: np.ndarray,
    *,
    threshold: float,
    max_iterations: int = 10,
) -> STLSQResult:
    theta_np = np.asarray(theta, dtype=np.float64)
    targets_np = np.asarray(targets, dtype=np.float64)
    coefficients = np.linalg.lstsq(theta_np, targets_np, rcond=None)[0]

    for _ in range(max_iterations):
        small_indices = np.abs(coefficients) < threshold
        coefficients[small_indices] = 0.0
        for column in range(coefficients.shape[1]):
            active = ~small_indices[:, column]
            if not np.any(active):
                continue
            coefficients[active, column] = np.linalg.lstsq(theta_np[:, active], targets_np[:, column], rcond=None)[0]

    return STLSQResult(
        terms=monomial_labels(variable_names, exponents),
        exponents=np.asarray(exponents),
        coefficients=coefficients,
        threshold=threshold,
        max_iterations=max_iterations,
    )


def support_mask(coefficients: np.ndarray, threshold: float) -> np.ndarray:
    return np.abs(coefficients) >= threshold

