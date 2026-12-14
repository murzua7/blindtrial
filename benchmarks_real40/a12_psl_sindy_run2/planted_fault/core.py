from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


Array = jax.Array


def monomial_powers(n_vars: int, degree: int) -> np.ndarray:
    """Return monomial exponents in the paper's lexicographic term order."""

    powers = [tuple([0] * n_vars)]
    for total_degree in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(n_vars), total_degree):
            exponents = [0] * n_vars
            for index in combo:
                exponents[index] += 1
            powers.append(tuple(exponents))
    return np.asarray(powers, dtype=int)


def term_name(exponents: np.ndarray, variable_names: list[str]) -> str:
    if np.all(exponents == 0):
        return ""
    pieces: list[str] = []
    for variable_name, power in zip(variable_names, exponents.tolist(), strict=True):
        pieces.extend(variable_name for _ in range(power))
    return "".join(pieces)


def evaluate_library(states: Array, powers: np.ndarray) -> Array:
    states = jnp.asarray(states, dtype=jnp.float64)
    power_array = jnp.asarray(powers, dtype=jnp.float64)
    return jnp.prod(jnp.power(states[:, None, :], power_array[None, :, :]), axis=-1)


def evaluate_library_single(state: Array, powers: np.ndarray) -> Array:
    state = jnp.asarray(state, dtype=jnp.float64)
    power_array = jnp.asarray(powers, dtype=jnp.float64)
    return jnp.prod(jnp.power(state[None, :], power_array), axis=-1)


def rk4_step(rhs: Callable[[Array], Array], state: Array, dt: float) -> Array:
    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate_ode(
    rhs: Callable[[Array], Array],
    x0: Array,
    dt: float,
    num_steps: int,
) -> Array:
    x0 = jnp.asarray(x0, dtype=jnp.float64)

    def body(state: Array, _unused: Array) -> tuple[Array, Array]:
        next_state = rk4_step(rhs, state, dt)
        return next_state, next_state

    _, rollout = jax.lax.scan(body, x0, jnp.arange(num_steps, dtype=jnp.int32))
    return jnp.vstack([x0[None, :], rollout])


@dataclass
class StlsqResult:
    coefficients: np.ndarray
    threshold: float
    support_mask: np.ndarray
    validation_error: float
    complexity: int


def least_squares(theta: Array, rhs: Array) -> np.ndarray:
    solution = jnp.linalg.lstsq(theta, rhs, rcond=None)[0]
    return np.array(solution, copy=True)


def sequential_thresholded_least_squares(
    theta: Array,
    rhs: Array,
    threshold: float,
    max_iter: int = 10,
) -> StlsqResult:
    theta_np = np.asarray(theta, dtype=np.float64)
    rhs_np = np.asarray(rhs, dtype=np.float64)
    coefficients = np.array(least_squares(theta, rhs), copy=True)

    previous_support = None
    for _ in range(max_iter):
        support_mask = np.ones_like(coefficients, dtype=bool)
        coefficients[~support_mask] = 0.0
        if previous_support is not None and np.array_equal(support_mask, previous_support):
            break
        previous_support = support_mask.copy()
        for output_index in range(rhs_np.shape[1]):
            active_terms = support_mask[:, output_index]
            if not np.any(active_terms):
                continue
            active_solution = np.linalg.lstsq(
                theta_np[:, active_terms],
                rhs_np[:, output_index],
                rcond=None,
            )[0]
            coefficients[active_terms, output_index] = active_solution
            coefficients[~active_terms, output_index] = 0.0

    residual = theta_np @ coefficients - rhs_np
    validation_error = float(np.sqrt(np.mean(residual**2)))
    complexity = int(np.count_nonzero(np.abs(coefficients) > 0.0))
    return StlsqResult(
        coefficients=coefficients,
        threshold=float(threshold),
        support_mask=np.abs(coefficients) > 0.0,
        validation_error=validation_error,
        complexity=complexity,
    )


def select_stlsq_model(
    theta_train: Array,
    rhs_train: Array,
    theta_valid: Array,
    rhs_valid: Array,
    thresholds: list[float],
    max_iter: int = 10,
    error_tol_ratio: float = 1.02,
) -> StlsqResult:
    candidates: list[StlsqResult] = []
    for threshold in thresholds:
        fit = sequential_thresholded_least_squares(
            theta=theta_train,
            rhs=rhs_train,
            threshold=threshold,
            max_iter=max_iter,
        )
        prediction = np.asarray(theta_valid) @ fit.coefficients
        valid_rmse = float(np.sqrt(np.mean((prediction - np.asarray(rhs_valid)) ** 2)))
        candidates.append(
            StlsqResult(
                coefficients=fit.coefficients,
                threshold=fit.threshold,
                support_mask=fit.support_mask,
                validation_error=valid_rmse,
                complexity=fit.complexity,
            )
        )

    min_error = min(candidate.validation_error for candidate in candidates)
    filtered = [
        candidate
        for candidate in candidates
        if candidate.validation_error <= error_tol_ratio * min_error
    ]
    return min(filtered, key=lambda candidate: (candidate.complexity, candidate.validation_error))


def split_train_valid(theta: Array, rhs: Array, train_fraction: float) -> tuple[Array, Array, Array, Array]:
    n_samples = int(theta.shape[0])
    split_index = max(1, min(n_samples - 1, int(n_samples * train_fraction)))
    return (
        theta[:split_index],
        rhs[:split_index],
        theta[split_index:],
        rhs[split_index:],
    )


def support_f1(reference: np.ndarray, discovered: np.ndarray, zero_tol: float = 1e-12) -> float:
    reference_support = np.abs(reference) > zero_tol
    discovered_support = np.abs(discovered) > zero_tol
    tp = np.count_nonzero(reference_support & discovered_support)
    fp = np.count_nonzero(~reference_support & discovered_support)
    fn = np.count_nonzero(reference_support & ~discovered_support)
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def build_sparse_rhs(coefficients: np.ndarray, powers: np.ndarray) -> Callable[[Array], Array]:
    coefficient_array = jnp.asarray(coefficients, dtype=jnp.float64)

    def rhs(state: Array) -> Array:
        features = evaluate_library_single(state, powers)
        return coefficient_array.T @ features

    return rhs
