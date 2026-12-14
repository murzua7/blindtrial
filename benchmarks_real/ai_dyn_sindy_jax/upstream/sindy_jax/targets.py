from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from scipy.io import loadmat

from .core import STLSQResult, build_polynomial_library, monomial_exponents, monomial_labels, sequential_thresholded_least_squares
from .systems import cubic_2d_rhs, integrate_fixed_step, linear_2d_rhs, linear_3d_rhs, lorenz_rhs, simulate_many

jax.config.update("jax_enable_x64", True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _system_rhs(system_name: str) -> tuple[Callable[[jnp.ndarray], jnp.ndarray], tuple[str, ...]]:
    if system_name == "linear_2d":
        return linear_2d_rhs, ("x", "y")
    if system_name == "cubic_2d":
        return cubic_2d_rhs, ("x", "y")
    if system_name == "linear_3d":
        return linear_3d_rhs, ("x", "y", "z")
    if system_name == "lorenz":
        return lorenz_rhs, ("x", "y", "z")
    raise ValueError(f"Unsupported system: {system_name}")


def _fit_from_config(config: dict[str, Any]) -> tuple[STLSQResult, np.ndarray, np.ndarray]:
    rhs, variable_names = _system_rhs(config["system"])
    initial_conditions = jnp.asarray(config["initial_conditions"], dtype=jnp.float64)
    num_steps = int(round((float(config["t_end"]) - float(config["t_start"])) / float(config["dt"]))) + 1
    trajectories = simulate_many(rhs, initial_conditions, float(config["dt"]), num_steps)
    stride = int(config.get("sample_stride", 1))
    sampled_trajectories = trajectories[:, ::stride, :]
    flat_states = sampled_trajectories.reshape((-1, sampled_trajectories.shape[-1]))
    derivatives = jax.vmap(rhs)(flat_states)
    derivative_noise_std = float(config.get("derivative_noise_std", 0.0))
    if derivative_noise_std > 0.0:
        seed = int(config.get("seed", 0))
        noise = np.random.default_rng(seed).normal(size=np.asarray(derivatives).shape) * derivative_noise_std
        derivatives = jnp.asarray(np.asarray(derivatives) + noise, dtype=jnp.float64)

    exponents = monomial_exponents(len(variable_names), int(config["library_degree"]))
    theta = build_polynomial_library(flat_states, exponents)
    result = sequential_thresholded_least_squares(
        theta,
        derivatives,
        variable_names,
        exponents,
        threshold=float(config["threshold"]),
        max_iterations=int(config.get("max_iterations", 10)),
    )
    return result, np.asarray(flat_states), np.asarray(derivatives)


def _ridge_least_squares(theta_np: np.ndarray, targets_np: np.ndarray, ridge_alpha: float) -> np.ndarray:
    if ridge_alpha <= 0.0:
        return np.linalg.lstsq(theta_np, targets_np, rcond=None)[0]
    gram = theta_np.T @ theta_np
    rhs = theta_np.T @ targets_np
    return np.linalg.solve(gram + ridge_alpha * np.eye(gram.shape[0]), rhs)


def _sequential_thresholded_least_squares_with_ridge(
    theta: jnp.ndarray,
    targets: jnp.ndarray,
    variable_names: tuple[str, ...],
    exponents: np.ndarray,
    *,
    threshold: float,
    ridge_alpha: float,
    max_iterations: int = 10,
) -> STLSQResult:
    theta_np = np.asarray(theta, dtype=np.float64)
    targets_np = np.asarray(targets, dtype=np.float64)
    coefficients = _ridge_least_squares(theta_np, targets_np, ridge_alpha)

    for _ in range(max_iterations):
        small_indices = np.abs(coefficients) < threshold
        coefficients[small_indices] = 0.0
        for column in range(coefficients.shape[1]):
            active = ~small_indices[:, column]
            if not np.any(active):
                continue
            coefficients[active, column] = _ridge_least_squares(theta_np[:, active], targets_np[:, column], ridge_alpha)

    return STLSQResult(
        terms=monomial_labels(variable_names, exponents),
        exponents=np.asarray(exponents),
        coefficients=coefficients,
        threshold=threshold,
        max_iterations=max_iterations,
    )


def _rhs_from_result(result: STLSQResult) -> Callable[[jnp.ndarray], jnp.ndarray]:
    exponents = result.exponents
    coefficients = jnp.asarray(result.coefficients, dtype=jnp.float64)

    def rhs(state: jnp.ndarray) -> jnp.ndarray:
        theta = build_polynomial_library(state[None, :], exponents)[0]
        return theta @ coefficients

    return rhs


def _discrete_map_step_from_result(result: STLSQResult, state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=np.float64)
    theta = np.prod(np.power(state[None, :], result.exponents), axis=1)
    return theta @ result.coefficients


def _simulate_for_plot(config: dict[str, Any], result: STLSQResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rhs, _ = _system_rhs(config["system"])
    initial_state = jnp.asarray(config["plot_initial_state"], dtype=jnp.float64)
    num_steps = int(round((float(config["plot_t_end"]) - float(config["plot_t_start"])) / float(config["plot_dt"]))) + 1
    time = np.linspace(float(config["plot_t_start"]), float(config["plot_t_end"]), num_steps)
    reference = np.asarray(integrate_fixed_step(rhs, initial_state, float(config["plot_dt"]), num_steps))
    identified = np.asarray(integrate_fixed_step(_rhs_from_result(result), initial_state, float(config["plot_dt"]), num_steps))
    return time, reference, identified


def _save_metadata(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    metadata_path = path.with_suffix(".json")
    _ensure_parent(metadata_path)
    metadata_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _lorenz_result_for_noise(config: dict[str, Any], noise_std: float) -> STLSQResult:
    fit_config = dict(config)
    fit_config["derivative_noise_std"] = noise_std
    result, _, _ = _fit_from_config(fit_config)
    return result


def _load_cylinder_trajectories(project_dir: Path, config: dict[str, Any]) -> dict[str, np.ndarray]:
    alpha_columns = tuple(int(index) for index in config.get("alpha_columns", [0, 1]))
    trajectories: dict[str, np.ndarray] = {}
    for spec in config["trajectories"]:
        payload = loadmat(project_dir / spec["data_path"])
        rows = int(spec["rows"])
        alpha = np.asarray(payload["alpha"][:rows, alpha_columns], dtype=np.float64)
        shift = np.asarray(payload["alphaS"][:rows, :1], dtype=np.float64)
        trajectories[spec["name"]] = np.concatenate((alpha, shift), axis=1)
    return trajectories


def _logistic_step(x_value: float, mu_value: float, noise: float = 0.0) -> float:
    return float(np.clip(mu_value * x_value * (1.0 - x_value) + noise, 0.0, 1.0))


def _generate_logistic_training_trajectories(config: dict[str, Any]) -> list[np.ndarray]:
    num_steps = int(config["num_steps"])
    initial_x = float(config.get("initial_x", 0.5))
    noise_std = float(config["noise_std"])
    rng = np.random.default_rng(int(config.get("seed", 0)))
    trajectories: list[np.ndarray] = []

    for mu_value in [float(value) for value in config["mus"]]:
        trajectory = np.zeros((num_steps, 2), dtype=np.float64)
        trajectory[0] = np.asarray([initial_x, mu_value], dtype=np.float64)
        for index in range(1, num_steps):
            trajectory[index, 0] = _logistic_step(trajectory[index - 1, 0], mu_value, noise_std * rng.normal())
            trajectory[index, 1] = mu_value
        trajectories.append(trajectory)
    return trajectories


def _fit_logistic_from_config(config: dict[str, Any]) -> tuple[STLSQResult, list[np.ndarray], np.ndarray, np.ndarray]:
    trajectories = _generate_logistic_training_trajectories(config)
    states = np.concatenate([trajectory[:-1] for trajectory in trajectories], axis=0)
    targets = np.concatenate([trajectory[1:] for trajectory in trajectories], axis=0)
    exponents = monomial_exponents(2, int(config["library_degree"]))
    theta = build_polynomial_library(jnp.asarray(states), exponents)
    result = _sequential_thresholded_least_squares_with_ridge(
        theta,
        jnp.asarray(targets),
        ("x", "r"),
        exponents,
        threshold=float(config["threshold"]),
        ridge_alpha=float(config.get("ridge_alpha", 0.0)),
        max_iterations=int(config.get("max_iterations", 10)),
    )
    return result, trajectories, states, targets


def _hopf_rhs_table_convention(state: jnp.ndarray) -> jnp.ndarray:
    x_value, y_value, mu_value = state
    radius_squared = x_value * x_value + y_value * y_value
    return jnp.asarray(
        [
            mu_value * x_value - y_value - x_value * radius_squared,
            x_value + mu_value * y_value - y_value * radius_squared,
            0.0,
        ],
        dtype=state.dtype,
    )


def _hopf_initial_conditions(config: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    initial_conditions: list[list[float]] = []
    roles: list[str] = []
    outside_xy = [float(value) for value in config["outside_initial_xy"]]
    inside_xy = [float(value) for value in config["inside_initial_xy"]]

    for mu_value in [float(value) for value in config["mu_stable"]]:
        initial_conditions.append([outside_xy[0], outside_xy[1], mu_value])
        roles.append("outside")
    for mu_value in [float(value) for value in config["mu_unstable"]]:
        initial_conditions.append([inside_xy[0], inside_xy[1], mu_value])
        roles.append("inside")
        initial_conditions.append([outside_xy[0], outside_xy[1], mu_value])
        roles.append("outside")
    return np.asarray(initial_conditions, dtype=np.float64), roles


def _fit_hopf_from_config(config: dict[str, Any]) -> tuple[STLSQResult, np.ndarray, np.ndarray, np.ndarray, list[str], float]:
    dt = float(config["dt"])
    num_steps = int(round((float(config["t_end"]) - float(config["t_start"])) / dt))
    initial_conditions, roles = _hopf_initial_conditions(config)
    clean_trajectories = np.asarray(
        simulate_many(_hopf_rhs_table_convention, jnp.asarray(initial_conditions, dtype=jnp.float64), dt, num_steps)
    )

    noisy_trajectories = clean_trajectories.copy()
    rng = np.random.default_rng(int(config.get("seed", 0)))
    noisy_trajectories[:, :, :2] += float(config["noise_std"]) * rng.normal(size=noisy_trajectories[:, :, :2].shape)
    noisy_trajectories[:, :, 2] = clean_trajectories[:, :, 2]

    states = np.concatenate(list(noisy_trajectories), axis=0)
    derivatives = np.concatenate([_finite_difference_fourth_order(trajectory, dt) for trajectory in noisy_trajectories], axis=0)

    exponents = monomial_exponents(3, int(config["library_degree"]))
    theta = build_polynomial_library(jnp.asarray(states), exponents)
    result = sequential_thresholded_least_squares(
        theta,
        jnp.asarray(derivatives),
        ("x", "y", "u"),
        exponents,
        threshold=float(config["threshold"]),
        max_iterations=int(config.get("max_iterations", 10)),
    )
    return result, clean_trajectories, noisy_trajectories, initial_conditions, roles, dt


def _plot_hopf_trajectories(axis: Any, trajectories: np.ndarray, roles: list[str], *, stride: int, title: str) -> None:
    for trajectory, role in zip(trajectories, roles):
        view = trajectory[::stride]
        color = "#d62728" if role == "inside" else "#1f77b4"
        axis.plot(view[:, 2], view[:, 0], view[:, 1], color=color, alpha=0.75, linewidth=1.0)
    axis.set_title(title)
    axis.set_xlabel("$\\mu$")
    axis.set_ylabel("x")
    axis.set_zlabel("y")
    axis.view_init(elev=18, azim=-62)


def _fit_cylinder_from_config(project_dir: Path, config: dict[str, Any]) -> tuple[STLSQResult, dict[str, np.ndarray], float]:
    trajectories = _load_cylinder_trajectories(project_dir, config)
    dt = float(config["dt"])
    derivatives = [_finite_difference_fourth_order(trajectory, dt) for trajectory in trajectories.values()]
    flat_states = np.concatenate(list(trajectories.values()), axis=0)
    flat_derivatives = np.concatenate(derivatives, axis=0)

    exponents = monomial_exponents(3, int(config["library_degree"]))
    theta = build_polynomial_library(jnp.asarray(flat_states), exponents)
    result = sequential_thresholded_least_squares(
        theta,
        jnp.asarray(flat_derivatives),
        ("x", "y", "z"),
        exponents,
        threshold=float(config["threshold"]),
        max_iterations=int(config.get("max_iterations", 10)),
    )
    return result, trajectories, dt


def _finite_difference_fourth_order(trajectory: np.ndarray, dt: float) -> np.ndarray:
    derivative = np.empty_like(trajectory)
    derivative[2:-2] = (-trajectory[4:] + 8.0 * trajectory[3:-1] - 8.0 * trajectory[1:-3] + trajectory[:-4]) / (12.0 * dt)
    derivative[0] = (-25.0 * trajectory[0] + 48.0 * trajectory[1] - 36.0 * trajectory[2] + 16.0 * trajectory[3] - 3.0 * trajectory[4]) / (12.0 * dt)
    derivative[1] = (-3.0 * trajectory[0] - 10.0 * trajectory[1] + 18.0 * trajectory[2] - 6.0 * trajectory[3] + trajectory[4]) / (12.0 * dt)
    derivative[-2] = (3.0 * trajectory[-1] + 10.0 * trajectory[-2] - 18.0 * trajectory[-3] + 6.0 * trajectory[-4] - trajectory[-5]) / (12.0 * dt)
    derivative[-1] = (25.0 * trajectory[-1] - 48.0 * trajectory[-2] + 36.0 * trajectory[-3] - 16.0 * trajectory[-4] + 3.0 * trajectory[-5]) / (12.0 * dt)
    return derivative


def _plot_time_colored_trajectory(axis: Any, trajectory: np.ndarray, dt: float, title: str) -> None:
    time = np.arange(trajectory.shape[0], dtype=np.float64) * dt
    axis.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], color="0.75", linewidth=0.6)
    axis.scatter(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], c=time, cmap="viridis", s=2)
    axis.set_title(title)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_zlabel("z")
    axis.view_init(elev=24, azim=-58)


def _fit_cylinder_manifold_surface(trajectories: list[np.ndarray]) -> tuple[np.ndarray, float]:
    stacked = np.concatenate(trajectories, axis=0)
    radius_squared = stacked[:, 0] ** 2 + stacked[:, 1] ** 2
    design = np.column_stack([np.ones_like(radius_squared), radius_squared])
    coefficients, *_ = np.linalg.lstsq(design, stacked[:, 2], rcond=None)
    radius = float(np.percentile(np.sqrt(radius_squared), 97.5))
    return coefficients, radius


def _cylinder_result_with_threshold(project_dir: Path, config: dict[str, Any], threshold: float) -> tuple[STLSQResult, dict[str, np.ndarray], float]:
    fit_config = dict(config)
    fit_config["threshold"] = threshold
    return _fit_cylinder_from_config(project_dir, fit_config)


def _format_term(term: str) -> str:
    return term or "1"


def _write_verbatim_table(
    output_path: Path,
    *,
    caption: str,
    label: str,
    target_names: tuple[str, ...],
    result: STLSQResult,
) -> None:
    _ensure_parent(output_path)
    header = "    ''".ljust(12)
    for name in target_names:
        header += f"{name!r}".ljust(14)
    lines = [header]
    for index, term in enumerate(result.terms):
        row = f"    {_format_term(term)!r}".ljust(12)
        for column in range(result.coefficients.shape[1]):
            row += f"[{result.coefficients[index, column]:8.4f}]".ljust(14)
        lines.append(row)

    table_text = "\n".join(lines)
    tex = (
        "\\begin{table}[H]\n"
        f"\\caption{{\\small {caption}}}\\label{{{label}}}\n"
        "\\begin{center}\n"
        "{\\footnotesize\n"
        "\\begin{verbatim}\n"
        f"{table_text}\n"
        "\\end{verbatim}\n"
        "}\n"
        "\\end{center}\n"
        "\\end{table}\n"
    )
    output_path.write_text(tex, encoding="utf-8")


def _run_table_target(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    result, states, derivatives = _fit_from_config(config)
    _write_verbatim_table(
        output_path,
        caption=config["caption"],
        label=config["label"],
        target_names=tuple(config["target_names"]),
        result=result,
    )
    metadata = {
        "target_id": config["target_id"],
        "states_shape": list(states.shape),
        "derivatives_shape": list(derivatives.shape),
        "terms": list(result.terms),
        "coefficients": result.coefficients.tolist(),
        "threshold": result.threshold,
        "max_iterations": result.max_iterations,
    }
    return _save_metadata(output_path, metadata)


def _run_fig01_ex1_2d(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    linear_config = _load_json(project_dir / config["linear_config"])
    cubic_config = _load_json(project_dir / config["cubic_config"])
    linear_result, _, _ = _fit_from_config(linear_config)
    cubic_result, _, _ = _fit_from_config(cubic_config)
    linear_time, linear_reference, linear_identified = _simulate_for_plot(linear_config, linear_result)
    cubic_time, cubic_reference, cubic_identified = _simulate_for_plot(cubic_config, cubic_result)

    _ensure_parent(output_path)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    axes[0, 0].plot(linear_time, linear_reference[:, 0], color="#1f77b4", label="x1")
    axes[0, 0].plot(linear_time, linear_reference[:, 1], color="#d62728", label="x2")
    axes[0, 0].plot(linear_time, linear_identified[:, 0], "k--", linewidth=1.0, label="model")
    axes[0, 0].plot(linear_time, linear_identified[:, 1], "k--", linewidth=1.0)
    axes[0, 0].set_title("Linear system")
    axes[0, 0].set_xlabel("Time")
    axes[0, 0].set_ylabel("State")
    axes[0, 0].legend(loc="upper right")

    axes[0, 1].plot(cubic_time, cubic_reference[:, 0], color="#1f77b4", label="x1")
    axes[0, 1].plot(cubic_time, cubic_reference[:, 1], color="#d62728", label="x2")
    axes[0, 1].plot(cubic_time, cubic_identified[:, 0], "k--", linewidth=1.0, label="model")
    axes[0, 1].plot(cubic_time, cubic_identified[:, 1], "k--", linewidth=1.0)
    axes[0, 1].set_title("Cubic nonlinearity")
    axes[0, 1].set_xlabel("Time")
    axes[0, 1].set_ylabel("State")

    axes[1, 0].plot(linear_reference[:, 0], linear_reference[:, 1], color="#1f77b4", label="reference")
    axes[1, 0].plot(linear_identified[:, 0], linear_identified[:, 1], "k--", linewidth=1.0, label="identified")
    axes[1, 0].set_xlabel("x1")
    axes[1, 0].set_ylabel("x2")
    axes[1, 0].set_title("Linear phase portrait")
    axes[1, 0].legend(loc="upper right")

    axes[1, 1].plot(cubic_reference[:, 0], cubic_reference[:, 1], color="#d62728", label="reference")
    axes[1, 1].plot(cubic_identified[:, 0], cubic_identified[:, 1], "k--", linewidth=1.0, label="identified")
    axes[1, 1].set_xlabel("x1")
    axes[1, 1].set_ylabel("x2")
    axes[1, 1].set_title("Cubic phase portrait")
    axes[1, 1].legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "target_id": "fig01_ex1_2d",
        "linear_support_terms": [term for term, row in zip(linear_result.terms, linear_result.coefficients) if np.any(np.abs(row) >= linear_result.threshold)],
        "cubic_support_terms": [term for term, row in zip(cubic_result.terms, cubic_result.coefficients) if np.any(np.abs(row) >= cubic_result.threshold)],
    }
    return _save_metadata(output_path, metadata)


def _run_fig02_ex1_3d(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    table_config = _load_json(project_dir / config["table_config"])
    result, _, _ = _fit_from_config(table_config)
    time, reference, identified = _simulate_for_plot(table_config, result)

    _ensure_parent(output_path)
    fig = plt.figure(figsize=(11, 4.5))
    ax_time = fig.add_subplot(1, 2, 1)
    ax_phase = fig.add_subplot(1, 2, 2, projection="3d")

    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    labels = ["x", "y", "z"]
    for index, (color, label) in enumerate(zip(colors, labels)):
        ax_time.plot(time, reference[:, index], color=color, label=label)
        ax_time.plot(time, identified[:, index], "k--", linewidth=0.9)
    ax_time.set_xlabel("Time")
    ax_time.set_ylabel("State")
    ax_time.set_title("Three-dimensional trajectories")
    ax_time.legend(loc="upper right")

    ax_phase.plot(reference[:, 0], reference[:, 1], reference[:, 2], color="#1f77b4", linewidth=1.25, label="reference")
    ax_phase.plot(identified[:, 0], identified[:, 1], identified[:, 2], "k--", linewidth=1.0, label="identified")
    ax_phase.set_xlabel("x")
    ax_phase.set_ylabel("y")
    ax_phase.set_zlabel("z")
    ax_phase.set_title("Three-dimensional phase portrait")
    ax_phase.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "target_id": "fig02_ex1_3d",
        "support_terms": [term for term, row in zip(result.terms, result.coefficients) if np.any(np.abs(row) >= result.threshold)],
    }
    return _save_metadata(output_path, metadata)


def _run_fig03_lorenz_trajectories(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    noise_levels = [float(value) for value in config["noise_levels"]]
    short_horizon = float(config["short_horizon"])
    long_horizon = float(config["long_horizon"])
    plot_dt = float(config["plot_dt"])
    initial_state = np.asarray(config["plot_initial_state"], dtype=np.float64)

    noise_to_result = {noise: _lorenz_result_for_noise(config, noise) for noise in noise_levels}

    fig = plt.figure(figsize=(12, 8))
    horizons = [short_horizon, long_horizon]
    titles = ["Full simulation", f"Identified, $\\eta={noise_levels[0]}$", f"Identified, $\\eta={noise_levels[1]}$"]
    metadata: dict[str, Any] = {
        "target_id": "fig03_lorenz_trajectories",
        "noise_levels": noise_levels,
        "panel_support_terms": {},
    }

    for row, horizon in enumerate(horizons):
        num_steps = int(round(horizon / plot_dt)) + 1
        time = np.linspace(0.0, horizon, num_steps)
        reference = np.asarray(integrate_fixed_step(lorenz_rhs, jnp.asarray(initial_state), plot_dt, num_steps))
        trajectories = [reference]
        for noise in noise_levels:
            trajectories.append(np.asarray(integrate_fixed_step(_rhs_from_result(noise_to_result[noise]), jnp.asarray(initial_state), plot_dt, num_steps)))
            metadata["panel_support_terms"][str(noise)] = [
                term for term, coeff_row in zip(noise_to_result[noise].terms, noise_to_result[noise].coefficients) if np.any(np.abs(coeff_row) >= noise_to_result[noise].threshold)
            ]

        for col, trajectory in enumerate(trajectories):
            axis = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
            axis.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], color="0.7", linewidth=0.6)
            axis.scatter(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], c=time, cmap="viridis", s=2)
            if row == 0:
                axis.set_title(titles[col])
            axis.set_xlabel("x")
            axis.set_ylabel("y")
            axis.set_zlabel("z")
            axis.view_init(elev=24, azim=-58)

    fig.tight_layout()
    _ensure_parent(output_path)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return _save_metadata(output_path, metadata)


def _run_fig04_lorenz_dynamo(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    noise_levels = [float(value) for value in config["noise_levels"]]
    horizon = float(config["plot_horizon"])
    plot_dt = float(config["plot_dt"])
    initial_state = jnp.asarray(config["plot_initial_state"], dtype=jnp.float64)
    num_steps = int(round(horizon / plot_dt)) + 1
    time = np.linspace(0.0, horizon, num_steps)
    reference = np.asarray(integrate_fixed_step(lorenz_rhs, initial_state, plot_dt, num_steps))
    identified = {
        noise: np.asarray(integrate_fixed_step(_rhs_from_result(_lorenz_result_for_noise(config, noise)), initial_state, plot_dt, num_steps))
        for noise in noise_levels
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    state_indices = [0, 1]
    state_labels = ["x", "y"]
    for col, noise in enumerate(noise_levels):
        for row, (state_index, state_label) in enumerate(zip(state_indices, state_labels)):
            axis = axes[row, col]
            axis.plot(time, reference[:, state_index], color="black", linewidth=1.2, label="reference")
            axis.plot(time, identified[noise][:, state_index], color="#d62728", linestyle="--", linewidth=1.2, label="identified")
            axis.set_ylabel(state_label)
            if row == 0:
                axis.set_title(f"$\\eta={noise}$")
            if row == 1:
                axis.set_xlabel("Time")
    axes[0, 0].legend(loc="upper right")
    fig.tight_layout()
    _ensure_parent(output_path)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "target_id": "fig04_lorenz_dynamo",
        "noise_levels": noise_levels,
        "plot_horizon": horizon,
    }
    return _save_metadata(output_path, metadata)


def _run_fig05_lorenz_error(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    noise_levels = [float(value) for value in config["noise_levels"]]
    horizon = float(config["plot_horizon"])
    plot_dt = float(config["plot_dt"])
    initial_state = jnp.asarray(config["plot_initial_state"], dtype=jnp.float64)
    num_steps = int(round(horizon / plot_dt)) + 1
    time = np.linspace(0.0, horizon, num_steps)
    reference = np.asarray(integrate_fixed_step(lorenz_rhs, initial_state, plot_dt, num_steps))

    errors_by_noise: dict[float, np.ndarray] = {}
    for noise in noise_levels:
        result = _lorenz_result_for_noise(config, noise)
        identified = np.asarray(integrate_fixed_step(_rhs_from_result(result), initial_state, plot_dt, num_steps))
        errors_by_noise[noise] = np.linalg.norm(reference - identified, axis=1)

    fig, axis = plt.subplots(figsize=(8, 5))
    for noise in noise_levels:
        axis.semilogy(time, errors_by_noise[noise], linewidth=1.0, label=f"$\\eta={noise}$")
    axis.set_xlabel("Time")
    axis.set_ylabel("L2 error")
    axis.set_title("Lorenz reconstruction error vs time")
    axis.legend(loc="upper left", ncol=2, fontsize=8)
    fig.tight_layout()
    _ensure_parent(output_path)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    final_errors = {str(noise): float(errors[-1]) for noise, errors in errors_by_noise.items()}
    metadata = {
        "target_id": "fig05_lorenz_error",
        "noise_levels": noise_levels,
        "final_errors": final_errors,
        "noise_ordering_by_final_error": [float(noise) for noise, _ in sorted(errors_by_noise.items(), key=lambda item: item[1][-1])],
    }
    return _save_metadata(output_path, metadata)


def _run_fig00_sindy_schematic(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    result, states, derivatives = _fit_from_config(config)
    sampled_rows = int(config.get("schematic_rows", 400))
    states_view = states[:sampled_rows]
    derivatives_view = derivatives[:sampled_rows]
    theta = np.asarray(build_polynomial_library(jnp.asarray(states_view), result.exponents))

    plot_dt = float(config["plot_dt"])
    horizon = float(config["plot_horizon"])
    initial_state = jnp.asarray(config["plot_initial_state"], dtype=jnp.float64)
    num_steps = int(round(horizon / plot_dt)) + 1
    attractor = np.asarray(integrate_fixed_step(lorenz_rhs, initial_state, plot_dt, num_steps))
    time = np.linspace(0.0, horizon, num_steps)

    fig = plt.figure(figsize=(13, 8))
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3)
    ax4 = fig.add_subplot(2, 2, 4)

    ax1.plot(attractor[:, 0], attractor[:, 1], attractor[:, 2], color="0.7", linewidth=0.6)
    ax1.scatter(attractor[:, 0], attractor[:, 1], attractor[:, 2], c=time, cmap="viridis", s=2)
    ax1.set_title("Lorenz measurements")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("z")
    ax1.view_init(elev=24, azim=-58)

    state_stack = np.hstack([states_view, derivatives_view])
    ax2.imshow(state_stack.T, aspect="auto", cmap="coolwarm")
    ax2.set_title("State and derivative history")
    ax2.set_xlabel("time sample")
    ax2.set_yticks(range(6), labels=["x", "y", "z", "xdot", "ydot", "zdot"])

    ax3.imshow(theta[:, : min(theta.shape[1], 20)].T, aspect="auto", cmap="magma")
    ax3.set_title("Polynomial library $\\Theta(X)$")
    ax3.set_xlabel("time sample")
    ax3.set_ylabel("candidate term")

    coeff_abs = np.abs(result.coefficients)
    ax4.imshow(coeff_abs, aspect="auto", cmap="Greys")
    ax4.set_title("Sparse coefficient matrix $\\Xi$")
    ax4.set_xlabel("state equation")
    ax4.set_ylabel("candidate term")
    ax4.set_xticks(range(3), labels=["xdot", "ydot", "zdot"])

    fig.tight_layout()
    _ensure_parent(output_path)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "target_id": "fig00_sindy_schematic",
        "support_terms": [term for term, coeff_row in zip(result.terms, result.coefficients) if np.any(np.abs(coeff_row) >= result.threshold)],
        "schematic_rows": sampled_rows,
    }
    return _save_metadata(output_path, metadata)


def _run_tab05_cylinder_coefficients(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    result, trajectories, _ = _fit_cylinder_from_config(project_dir, config)
    _write_verbatim_table(
        output_path,
        caption=config["caption"],
        label=config["label"],
        target_names=tuple(config["target_names"]),
        result=result,
    )
    metadata = {
        "target_id": "tab05_cylinder_coefficients",
        "trajectory_shapes": {name: list(trajectory.shape) for name, trajectory in trajectories.items()},
        "support_terms": [term for term, row in zip(result.terms, result.coefficients) if np.any(np.abs(row) >= result.threshold)],
    }
    return _save_metadata(output_path, metadata)


def _run_tab06_logistic_coefficients(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    result, trajectories, states, targets = _fit_logistic_from_config(config)
    _write_verbatim_table(
        output_path,
        caption=config["caption"],
        label=config["label"],
        target_names=tuple(config["target_names"]),
        result=result,
    )
    metadata = {
        "target_id": "tab06_logistic_coefficients",
        "trajectory_count": len(trajectories),
        "trajectory_shape": list(trajectories[0].shape),
        "states_shape": list(states.shape),
        "targets_shape": list(targets.shape),
        "support_terms": [term for term, row in zip(result.terms, result.coefficients) if np.any(np.abs(row) >= result.threshold)],
        "coefficients": result.coefficients.tolist(),
    }
    return _save_metadata(output_path, metadata)


def _run_fig10_logistic_bifurcation(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    training_config = _load_json(project_dir / config["table_config"])
    result, _, _, _ = _fit_logistic_from_config(training_config)

    num_steps = int(config["test_num_steps"])
    stop_tolerance = float(config["stop_tolerance"])
    noise_std = float(training_config["noise_std"])
    initial_x = float(training_config.get("initial_x", 0.5))
    mu_values = np.arange(float(config["test_mu_start"]), float(config["test_mu_end"]), float(config["test_mu_step"]))
    rng = np.random.default_rng(int(config.get("test_seed", training_config.get("seed", 0))))

    stochastic_points: list[np.ndarray] = []
    identified_points: list[np.ndarray] = []
    for mu_value in mu_values:
        x_old = initial_x
        for _ in range(num_steps):
            x_old = _logistic_step(x_old, mu_value, noise_std * rng.normal())
        x_stationary = x_old
        for _ in range(num_steps):
            x_old = _logistic_step(x_old, mu_value, noise_std * rng.normal())
            stochastic_points.append(np.asarray([x_old, mu_value], dtype=np.float64))
            if abs(x_old - x_stationary) < stop_tolerance:
                break

        state = np.asarray([initial_x, mu_value], dtype=np.float64)
        for _ in range(num_steps):
            state = _discrete_map_step_from_result(result, state)
        stationary_state = state.copy()
        for _ in range(num_steps):
            state = _discrete_map_step_from_result(result, state)
            identified_points.append(state.copy())
            if abs(state[0] - stationary_state[0]) < stop_tolerance:
                break

    stochastic = np.asarray(stochastic_points, dtype=np.float64)
    identified = np.asarray(identified_points, dtype=np.float64)
    zoom_mu_min = float(config["zoom_mu_min"])

    fig, axes = plt.subplots(2, 2, figsize=(10, 10), sharex=True)
    panels = [
        (axes[0, 0], stochastic, "Stochastic system", (4.0, 1.0)),
        (axes[0, 1], identified, "Sparse identified system", (4.0, 1.0)),
        (axes[1, 0], stochastic, "", (4.0, zoom_mu_min)),
        (axes[1, 1], identified, "", (4.0, zoom_mu_min)),
    ]
    for axis, points, title, ylim in panels:
        axis.plot(points[:, 0], points[:, 1], "k.", markersize=1)
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(*ylim)
        axis.set_ylabel("$\\mu$")
        if title:
            axis.set_title(title)
    axes[1, 0].set_xlabel("x")
    axes[1, 1].set_xlabel("x")

    fig.tight_layout()
    _ensure_parent(output_path)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "target_id": "fig10_logistic_bifurcation",
        "mu_count": int(mu_values.size),
        "stochastic_points": int(stochastic.shape[0]),
        "identified_points": int(identified.shape[0]),
        "support_terms": [term for term, row in zip(result.terms, result.coefficients) if np.any(np.abs(row) >= result.threshold)],
    }
    return _save_metadata(output_path, metadata)


def _run_tab07_hopf_coefficients(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    result, _, noisy_trajectories, _, roles, _ = _fit_hopf_from_config(config)
    _write_verbatim_table(
        output_path,
        caption=config["caption"],
        label=config["label"],
        target_names=tuple(config["target_names"]),
        result=result,
    )
    metadata = {
        "target_id": "tab07_hopf_coefficients",
        "trajectory_count": int(noisy_trajectories.shape[0]),
        "trajectory_shape": list(noisy_trajectories.shape[1:]),
        "inside_trajectories": int(sum(role == "inside" for role in roles)),
        "outside_trajectories": int(sum(role == "outside" for role in roles)),
        "support_terms": [term for term, row in zip(result.terms, result.coefficients) if np.any(np.abs(row) >= result.threshold)],
        "coefficients": result.coefficients.tolist(),
    }
    return _save_metadata(output_path, metadata)


def _run_fig11_hopf_training(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    table_config = _load_json(project_dir / config["table_config"])
    _, _, noisy_trajectories, _, roles, _ = _fit_hopf_from_config(table_config)
    stride = int(config.get("plot_stride", 1))

    fig = plt.figure(figsize=(11, 4.5))
    axis = fig.add_subplot(1, 1, 1, projection="3d")
    _plot_hopf_trajectories(axis, noisy_trajectories, roles, stride=stride, title="Full Simulation")

    fig.tight_layout()
    _ensure_parent(output_path)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "target_id": "fig11_hopf_training",
        "trajectory_count": int(noisy_trajectories.shape[0]),
        "inside_trajectories": int(sum(role == "inside" for role in roles)),
        "outside_trajectories": int(sum(role == "outside" for role in roles)),
    }
    return _save_metadata(output_path, metadata)


def _run_fig12_hopf_reconstruction(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    table_config = _load_json(project_dir / config["table_config"])
    result, _, _, initial_conditions, roles, dt = _fit_hopf_from_config(table_config)
    num_steps = int(round((float(table_config["t_end"]) - float(table_config["t_start"])) / dt))
    identified_trajectories = np.asarray(
        simulate_many(_rhs_from_result(result), jnp.asarray(initial_conditions, dtype=jnp.float64), dt, num_steps)
    )
    stride = int(config.get("plot_stride", 1))

    fig = plt.figure(figsize=(11, 4.5))
    axis = fig.add_subplot(1, 1, 1, projection="3d")
    _plot_hopf_trajectories(axis, identified_trajectories, roles, stride=stride, title="Identified System")

    fig.tight_layout()
    _ensure_parent(output_path)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "target_id": "fig12_hopf_reconstruction",
        "trajectory_count": int(identified_trajectories.shape[0]),
        "inside_trajectories": int(sum(role == "inside" for role in roles)),
        "outside_trajectories": int(sum(role == "outside" for role in roles)),
        "support_terms": [term for term, row in zip(result.terms, result.coefficients) if np.any(np.abs(row) >= result.threshold)],
    }
    return _save_metadata(output_path, metadata)


def _run_fig06_cylinder_manifold(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    result, trajectories, dt = _fit_cylinder_from_config(project_dir, config)
    run1 = trajectories["run1"]
    run2 = trajectories["run2"]
    manifold_coefficients, manifold_radius = _fit_cylinder_manifold_surface([run1, run2])

    x_grid = np.linspace(-manifold_radius, manifold_radius, 80)
    y_grid = np.linspace(-manifold_radius, manifold_radius, 80)
    grid_x, grid_y = np.meshgrid(x_grid, y_grid)
    radius_squared = grid_x ** 2 + grid_y ** 2
    grid_z = manifold_coefficients[0] + manifold_coefficients[1] * radius_squared
    grid_z = np.where(radius_squared <= manifold_radius ** 2, grid_z, np.nan)

    limit_cycle_tail = run1[-int(config.get("limit_cycle_rows", 800)) :]
    a_point = limit_cycle_tail[np.argmax(np.linalg.norm(limit_cycle_tail[:, :2], axis=1))]
    b_point = run2[0]
    c_point = run1[0]

    fig = plt.figure(figsize=(12.5, 7.5))
    ax_left = fig.add_subplot(1, 2, 1, projection="3d")
    ax_right_top = fig.add_subplot(3, 2, 2)
    ax_right_mid = fig.add_subplot(3, 2, 4)
    ax_right_bottom = fig.add_subplot(3, 2, 6)

    ax_left.plot_surface(grid_x, grid_y, grid_z, color="#d9ead3", alpha=0.35, linewidth=0.0, antialiased=False)
    _plot_time_colored_trajectory(ax_left, run1, dt, "Reduced-order slow manifold")
    ax_left.scatter(run2[:, 0], run2[:, 1], run2[:, 2], c=np.arange(run2.shape[0]) * dt, cmap="plasma", s=2)
    for point, label in [(a_point, "A"), (b_point, "B"), (c_point, "C")]:
        ax_left.scatter(point[0], point[1], point[2], color="black", s=26)
        ax_left.text(point[0], point[1], point[2], f" {label}", color="black")

    oscillation_rows = int(config.get("oscillation_rows", 600))
    oscillation_time = np.arange(oscillation_rows, dtype=np.float64) * dt
    ax_right_top.plot(oscillation_time, limit_cycle_tail[:oscillation_rows, 0], color="#1f77b4")
    ax_right_top.set_title("A - POD mode 1")
    ax_right_top.set_ylabel("x")

    ax_right_mid.plot(oscillation_time, limit_cycle_tail[:oscillation_rows, 1], color="#d62728")
    ax_right_mid.set_title("B - POD mode 2")
    ax_right_mid.set_ylabel("y")

    shift_rows = int(config.get("shift_rows", 900))
    shift_time = np.arange(shift_rows, dtype=np.float64) * dt
    ax_right_bottom.plot(shift_time, run2[:shift_rows, 2], color="#2ca02c")
    ax_right_bottom.set_title("C - shift mode")
    ax_right_bottom.set_xlabel("Time")
    ax_right_bottom.set_ylabel("z")

    fig.tight_layout()
    _ensure_parent(output_path)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "target_id": "fig06_cylinder_manifold",
        "trajectory_shapes": {name: list(trajectory.shape) for name, trajectory in trajectories.items()},
        "surface_coefficients": manifold_coefficients.tolist(),
        "support_terms": [term for term, row in zip(result.terms, result.coefficients) if np.any(np.abs(row) >= result.threshold)],
    }
    return _save_metadata(output_path, metadata)


def _run_cylinder_comparison_figure(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    result, trajectories, dt = _fit_cylinder_from_config(project_dir, config)
    reference = trajectories[config["reference_trajectory"]]
    time = np.arange(reference.shape[0], dtype=np.float64) * dt
    identified = np.asarray(
        integrate_fixed_step(_rhs_from_result(result), jnp.asarray(reference[0], dtype=jnp.float64), dt, reference.shape[0])
    )

    fig = plt.figure(figsize=(10, 4.5))
    ax_reference = fig.add_subplot(1, 2, 1, projection="3d")
    ax_identified = fig.add_subplot(1, 2, 2, projection="3d")
    for axis, trajectory, title in [
        (ax_reference, reference, "Full simulation"),
        (ax_identified, identified, "Identified system"),
    ]:
        axis.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], color="0.75", linewidth=0.6)
        axis.scatter(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], c=time, cmap="viridis", s=2)
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        axis.view_init(elev=24, azim=-58)

    fig.tight_layout()
    _ensure_parent(output_path)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "target_id": config["target_id"],
        "reference_trajectory": config["reference_trajectory"],
        "reference_shape": list(reference.shape),
        "support_terms": [term for term, row in zip(result.terms, result.coefficients) if np.any(np.abs(row) >= result.threshold)],
    }
    return _save_metadata(output_path, metadata)


def _run_fig09_cylinder_far_off_attractor(project_dir: Path, output_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    sparse_result, trajectories, dt = _fit_cylinder_from_config(project_dir, config)
    dense_result, _, _ = _cylinder_result_with_threshold(project_dir, config, float(config["reference_threshold"]))

    run1 = trajectories["run1"]
    tail = run1[-int(config.get("limit_cycle_rows", 800)) :]
    seed = tail[np.argmax(np.linalg.norm(tail[:, :2], axis=1))]
    amplitude_factor = float(config.get("amplitude_factor", np.sqrt(2.0)))
    initial_state = np.asarray([amplitude_factor * seed[0], amplitude_factor * seed[1], seed[2]], dtype=np.float64)

    num_steps = int(config["num_steps"])
    time = np.arange(num_steps, dtype=np.float64) * dt
    reference = np.asarray(
        integrate_fixed_step(_rhs_from_result(dense_result), jnp.asarray(initial_state, dtype=jnp.float64), dt, num_steps)
    )
    identified = np.asarray(
        integrate_fixed_step(_rhs_from_result(sparse_result), jnp.asarray(initial_state, dtype=jnp.float64), dt, num_steps)
    )

    fig = plt.figure(figsize=(10, 4.5))
    ax_reference = fig.add_subplot(1, 2, 1, projection="3d")
    ax_identified = fig.add_subplot(1, 2, 2, projection="3d")
    for axis, trajectory, title in [
        (ax_reference, reference, "Held-out reference"),
        (ax_identified, identified, "Sparse identified system"),
    ]:
        axis.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], color="0.75", linewidth=0.6)
        axis.scatter(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], c=time, cmap="viridis", s=2)
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        axis.view_init(elev=24, azim=-58)

    fig.tight_layout()
    _ensure_parent(output_path)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "target_id": "fig09_cylinder_far_off_attractor",
        "reference_threshold": float(config["reference_threshold"]),
        "initial_state": initial_state.tolist(),
        "reference_steps": num_steps,
        "support_terms_sparse": [term for term, row in zip(sparse_result.terms, sparse_result.coefficients) if np.any(np.abs(row) >= sparse_result.threshold)],
        "support_terms_reference": [term for term, row in zip(dense_result.terms, dense_result.coefficients) if np.any(np.abs(row) >= dense_result.threshold)],
    }
    return _save_metadata(output_path, metadata)


TARGET_RUNNERS: dict[str, Callable[[Path, Path, dict[str, Any]], dict[str, Any]]] = {
    "fig00_sindy_schematic": _run_fig00_sindy_schematic,
    "fig01_ex1_2d": _run_fig01_ex1_2d,
    "fig02_ex1_3d": _run_fig02_ex1_3d,
    "fig03_lorenz_trajectories": _run_fig03_lorenz_trajectories,
    "fig04_lorenz_dynamo": _run_fig04_lorenz_dynamo,
    "fig05_lorenz_error": _run_fig05_lorenz_error,
    "fig06_cylinder_manifold": _run_fig06_cylinder_manifold,
    "fig07_cylinder_attractor": _run_cylinder_comparison_figure,
    "fig08_cylinder_off_attractor": _run_cylinder_comparison_figure,
    "fig09_cylinder_far_off_attractor": _run_fig09_cylinder_far_off_attractor,
    "fig10_logistic_bifurcation": _run_fig10_logistic_bifurcation,
    "fig11_hopf_training": _run_fig11_hopf_training,
    "fig12_hopf_reconstruction": _run_fig12_hopf_reconstruction,
    "tab01_ex1_2d_linear": _run_table_target,
    "tab02_ex1_2d_cubic": _run_table_target,
    "tab03_ex1_3d": _run_table_target,
    "tab04_lorenz_coefficients": _run_table_target,
    "tab05_cylinder_coefficients": _run_tab05_cylinder_coefficients,
    "tab06_logistic_coefficients": _run_tab06_logistic_coefficients,
    "tab07_hopf_coefficients": _run_tab07_hopf_coefficients,
}


def run_target(project_dir: Path, target_id: str) -> dict[str, Any]:
    config_path = project_dir / "configs" / f"{target_id}.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config for {target_id}: {config_path}")

    config = _load_json(config_path)
    output_path = project_dir / config["output_path"]
    if target_id not in TARGET_RUNNERS:
        raise NotImplementedError(f"Target runner is not implemented yet for {target_id}")
    metadata = TARGET_RUNNERS[target_id](project_dir, output_path, config)
    return {
        "target_id": target_id,
        "config_path": str(config_path),
        "output_path": str(output_path),
        "metadata": metadata,
    }
