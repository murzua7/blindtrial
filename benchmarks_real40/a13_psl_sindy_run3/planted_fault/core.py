from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np


jax.config.update("jax_enable_x64", True)

Array = jax.Array


@dataclass(frozen=True)
class ContinuousDataset:
    system_name: str
    variable_names: tuple[str, ...]
    output_names: tuple[str, ...]
    time: np.ndarray
    states: np.ndarray
    derivatives: np.ndarray


@dataclass(frozen=True)
class PolynomialLibrary:
    feature_names: tuple[str, ...]
    exponents: tuple[tuple[int, ...], ...]
    values: np.ndarray


@dataclass(frozen=True)
class StlsqResult:
    coefficients: np.ndarray
    support_mask: np.ndarray
    iterations: int
    threshold: float


@dataclass(frozen=True)
class TableFit:
    dataset: ContinuousDataset
    library: PolynomialLibrary
    result: StlsqResult
    metrics: dict[str, Any]


def load_json(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def rhs_linear_oscillator(matrix: np.ndarray, *, cubic: bool = False) -> Callable[[Array, Array], Array]:
    matrix_jax = jnp.asarray(matrix, dtype=jnp.float64)

    def rhs(_: Array, state: Array) -> Array:
        features = state**3 if cubic else state
        return matrix_jax @ features

    return rhs


def simulate_rk4(rhs: Callable[[Array, Array], Array], initial_state: np.ndarray, time: np.ndarray) -> np.ndarray:
    time_jax = jnp.asarray(time, dtype=jnp.float64)
    state0 = jnp.asarray(initial_state, dtype=jnp.float64)
    dt = time_jax[1:] - time_jax[:-1]

    @jax.jit
    def integrate(y0: Array, ts: Array, deltas: Array) -> Array:
        def step(carry: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
            t, h = inputs
            k1 = rhs(t, carry)
            k2 = rhs(t + 0.5 * h, carry + 0.5 * h * k1)
            k3 = rhs(t + 0.5 * h, carry + 0.5 * h * k2)
            k4 = rhs(t + h, carry + h * k3)
            nxt = carry + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            return nxt, nxt

        _, ys = jax.lax.scan(step, y0, (ts[:-1], deltas))
        return jnp.concatenate([y0[None, :], ys], axis=0)

    return np.asarray(integrate(state0, time_jax, dt))


def evaluate_rhs_on_trajectory(
    rhs: Callable[[Array, Array], Array],
    time: np.ndarray,
    states: np.ndarray,
) -> np.ndarray:
    time_jax = jnp.asarray(time, dtype=jnp.float64)
    states_jax = jnp.asarray(states, dtype=jnp.float64)

    @jax.jit
    def batched(ts: Array, xs: Array) -> Array:
        return jax.vmap(rhs)(ts, xs)

    return np.asarray(batched(time_jax, states_jax))


def generate_continuous_dataset(config: dict[str, Any]) -> ContinuousDataset:
    system = config["system"]
    simulation = config["simulation"]
    variable_names = tuple(config["variable_names"])
    output_names = tuple(config["output_names"])
    time = np.arange(
        simulation["t_start"],
        simulation["t_end"] + 0.5 * simulation["dt"],
        simulation["dt"],
        dtype=np.float64,
    )

    if system["kind"] not in {"linear_oscillator_2d", "linear_system"}:
        raise ValueError(f"Unsupported system kind for continuous staging: {system['kind']}")

    rhs = rhs_linear_oscillator(np.asarray(system["matrix"], dtype=np.float64), cubic=system.get("cubic", False))
    states = simulate_rk4(rhs, np.asarray(simulation["initial_state"], dtype=np.float64), time)
    derivatives = evaluate_rhs_on_trajectory(rhs, time, states)
    return ContinuousDataset(
        system_name=system["kind"],
        variable_names=variable_names,
        output_names=output_names,
        time=time,
        states=states,
        derivatives=derivatives,
    )


def save_continuous_dataset(path: Path, dataset: ContinuousDataset) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        system_name=np.asarray(dataset.system_name),
        variable_names=np.asarray(dataset.variable_names, dtype=str),
        output_names=np.asarray(dataset.output_names, dtype=str),
        time=dataset.time,
        states=dataset.states,
        derivatives=dataset.derivatives,
    )


def load_continuous_dataset(path: Path) -> ContinuousDataset:
    payload = np.load(path, allow_pickle=False)
    return ContinuousDataset(
        system_name=str(payload["system_name"].item()),
        variable_names=tuple(str(item) for item in payload["variable_names"].tolist()),
        output_names=tuple(str(item) for item in payload["output_names"].tolist()),
        time=np.asarray(payload["time"], dtype=np.float64),
        states=np.asarray(payload["states"], dtype=np.float64),
        derivatives=np.asarray(payload["derivatives"], dtype=np.float64),
    )


def monomial_exponents(num_variables: int, degree: int) -> list[tuple[int, ...]]:
    exponents: list[tuple[int, ...]] = [(0,) * num_variables]

    def recurse(prefix: list[int], remaining_variables: int, remaining_degree: int) -> None:
        if remaining_variables == 1:
            exponents.append(tuple(prefix + [remaining_degree]))
            return
        for exponent in range(remaining_degree, -1, -1):
            recurse(prefix + [exponent], remaining_variables - 1, remaining_degree - exponent)

    for total_degree in range(1, degree + 1):
        recurse([], num_variables, total_degree)
    return exponents


def feature_name(variable_names: tuple[str, ...], exponents: tuple[int, ...]) -> str:
    if all(exponent == 0 for exponent in exponents):
        return ""
    pieces: list[str] = []
    for variable_name, exponent in zip(variable_names, exponents, strict=True):
        pieces.extend([variable_name] * exponent)
    return "".join(pieces)


def build_polynomial_library(states: np.ndarray, variable_names: tuple[str, ...], degree: int) -> PolynomialLibrary:
    state_array = jnp.asarray(states, dtype=jnp.float64)
    exponents = tuple(monomial_exponents(state_array.shape[1], degree))
    columns = []
    names = []
    for exponent in exponents:
        power = jnp.ones(state_array.shape[0], dtype=jnp.float64)
        for axis, axis_power in enumerate(exponent):
            if axis_power:
                power = power * (state_array[:, axis] ** axis_power)
        columns.append(power)
        names.append(feature_name(variable_names, exponent))
    values = np.asarray(jnp.stack(columns, axis=1))
    return PolynomialLibrary(feature_names=tuple(names), exponents=exponents, values=values)


def sequential_thresholded_least_squares(
    theta: np.ndarray,
    targets: np.ndarray,
    *,
    threshold: float,
    max_iterations: int,
) -> StlsqResult:
    theta_np = np.asarray(theta, dtype=np.float64)
    target_np = np.asarray(targets, dtype=np.float64)
    coefficients, *_ = np.linalg.lstsq(theta_np, target_np, rcond=None)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    support_mask = np.abs(coefficients) >= threshold

    for iteration in range(1, max_iterations + 1):
        updated = np.zeros_like(coefficients)
        for output_index in range(coefficients.shape[1]):
            support = support_mask[:, output_index]
            if not np.any(support):
                continue
            reduced_theta = theta_np[:, support]
            reduced_solution, *_ = np.linalg.lstsq(reduced_theta, target_np[:, output_index], rcond=None)
            updated[support, output_index] = reduced_solution
        new_support = np.abs(updated) >= threshold
        coefficients = updated
        if np.array_equal(new_support, support_mask):
            return StlsqResult(
                coefficients=coefficients,
                support_mask=support_mask,
                iterations=iteration,
                threshold=threshold,
            )
        support_mask = new_support

    return StlsqResult(
        coefficients=coefficients,
        support_mask=support_mask,
        iterations=max_iterations,
        threshold=threshold,
    )


def dense_expected_coefficients(
    feature_names: tuple[str, ...],
    output_names: tuple[str, ...],
    expected_coefficients: dict[str, dict[str, float]],
) -> np.ndarray:
    dense = np.zeros((len(feature_names), len(output_names)), dtype=np.float64)
    feature_lookup = {name: index for index, name in enumerate(feature_names)}
    for output_index, output_name in enumerate(output_names):
        for feature_name_key, coefficient in expected_coefficients[output_name].items():
            dense[feature_lookup[feature_name_key], output_index] = coefficient
    return dense


def coefficient_metrics(
    feature_names: tuple[str, ...],
    output_names: tuple[str, ...],
    coefficients: np.ndarray,
    expected_coefficients: dict[str, dict[str, float]],
    *,
    zero_tolerance: float,
) -> dict[str, Any]:
    expected_dense = dense_expected_coefficients(feature_names, output_names, expected_coefficients)
    support_exact = bool(
        np.array_equal(np.abs(coefficients) > zero_tolerance, np.abs(expected_dense) > zero_tolerance)
    )
    delta = coefficients - expected_dense
    max_abs_coeff_error = float(np.mean(np.abs(delta)))
    nonzero_expected = np.abs(expected_dense) > zero_tolerance
    if np.any(nonzero_expected):
        max_rel_coeff_error = float(np.max(np.abs(delta[nonzero_expected] / expected_dense[nonzero_expected])))
    else:
        max_rel_coeff_error = 0.0
    observed = {
        output_name: {
            feature_name_key: float(coefficients[feature_index, output_index])
            for feature_index, feature_name_key in enumerate(feature_names)
        }
        for output_index, output_name in enumerate(output_names)
    }
    return {
        "support_exact": support_exact,
        "max_abs_coeff_error": max_abs_coeff_error,
        "max_rel_coeff_error": max_rel_coeff_error,
        "observed_coefficients": observed,
        "expected_coefficients": expected_coefficients,
    }


def format_verbatim_table(
    feature_names: tuple[str, ...],
    output_names: tuple[str, ...],
    coefficients: np.ndarray,
) -> str:
    def format_cell(value: float) -> str:
        if abs(value) < 5e-8:
            return "[      0]"
        return f"[{value:8.4f}]"

    label_width = max(6, max(len(name) for name in feature_names) + 2)
    empty_label = "''"
    header = "    " + f"{empty_label:<{label_width}}" + "".join(f"'{name}'".ljust(13) for name in output_names)
    lines = [header]
    for feature_index, feature_name_key in enumerate(feature_names):
        label = f"'{feature_name_key}'"
        row = "    " + f"{label:<{label_width}}" + "".join(
            f"{format_cell(coefficients[feature_index, output_index]):<13}"
            for output_index in range(len(output_names))
        )
        lines.append(row)
    return "\\begin{verbatim}\n" + "\n".join(lines) + "\n\\end{verbatim}\n"


def evaluate_monomials(state: Array, exponents: tuple[tuple[int, ...], ...]) -> Array:
    terms = []
    for exponent in exponents:
        value = jnp.asarray(1.0, dtype=jnp.float64)
        for axis, axis_power in enumerate(exponent):
            if axis_power:
                value = value * (state[axis] ** axis_power)
        terms.append(value)
    return jnp.stack(terms)


def identified_rhs(
    exponents: tuple[tuple[int, ...], ...],
    coefficients: np.ndarray,
) -> Callable[[Array, Array], Array]:
    coefficients_jax = jnp.asarray(coefficients, dtype=jnp.float64)

    def rhs(_: Array, state: Array) -> Array:
        features = evaluate_monomials(state, exponents)
        return features @ coefficients_jax

    return rhs
