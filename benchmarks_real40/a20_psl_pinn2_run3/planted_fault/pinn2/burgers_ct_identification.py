from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from .jax_runtime import configure_jax_runtime

configure_jax_runtime()

import jax
import jax.numpy as jnp
import jaxopt
import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize
import yaml
from jax.flatten_util import ravel_pytree

from .data import (
    add_relative_gaussian_noise,
    load_burgers_shock,
    sample_burgers_ct_scattered_data,
    snapshot_slices,
)
from .models import block_tree, forward_mlp, init_mlp, scalar_forward

jax.config.update("jax_enable_x64", True)
matplotlib.use("Agg")

SCALAR_GRAD = jax.grad(scalar_forward, argnums=1)
SCALAR_HESSIAN = jax.jacfwd(SCALAR_GRAD, argnums=1)


def _lambda_values(state: dict[str, Any]) -> tuple[jax.Array, jax.Array]:
    lambda1 = state["lambda1"]
    lambda2 = jnp.exp(state["lambda2_raw"])
    return lambda1, lambda2


def _point_quantities(
    state: dict[str, Any],
    point: jax.Array,
    lower_bounds: jax.Array,
    upper_bounds: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    network_params = state["network"]
    lambda1, lambda2 = _lambda_values(state)
    u_value = scalar_forward(network_params, point, lower_bounds, upper_bounds)
    du = SCALAR_GRAD(network_params, point, lower_bounds, upper_bounds)
    hess = SCALAR_HESSIAN(network_params, point, lower_bounds, upper_bounds)
    residual = du[0] + lambda1 * u_value * du[1] - lambda2 * hess[1, 1]
    return u_value, residual


def _batched_point_quantities(
    state: dict[str, Any],
    points: jax.Array,
    lower_bounds: jax.Array,
    upper_bounds: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return jax.vmap(_point_quantities, in_axes=(None, 0, None, None))(
        state,
        points,
        lower_bounds,
        upper_bounds,
    )


def _predict_batch(
    network_params: Any,
    points: jax.Array,
    lower_bounds: jax.Array,
    upper_bounds: jax.Array,
) -> jax.Array:
    raw = jnp.squeeze(
        forward_mlp(network_params, points, lower_bounds, upper_bounds),
        axis=-1,
    )
    return raw - jnp.mean(raw)


def _loss_from_state(
    state: dict[str, Any],
    train_points: jax.Array,
    train_values: jax.Array,
    lower_bounds: jax.Array,
    upper_bounds: jax.Array,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    predicted_u, residual_f = _batched_point_quantities(
        state,
        train_points,
        lower_bounds,
        upper_bounds,
    )
    lambda1, lambda2 = _lambda_values(state)
    mse_u = jnp.mean((predicted_u - train_values) ** 2)
    mse_f = jnp.mean(residual_f**2)
    return mse_u + mse_f, {
        "mse_u": mse_u,
        "mse_f": mse_f,
        "lambda1": lambda1,
        "lambda2": lambda2,
    }


BATCHED_PREDICT = jax.jit(_predict_batch)
LOSS_AND_GRAD_STATE = jax.jit(jax.value_and_grad(_loss_from_state, has_aux=True))


def _benchmark_loss(loss_and_grad, state: dict[str, Any], steps: int) -> dict[str, float]:
    compile_start = time.perf_counter()
    first_value = loss_and_grad(state)
    first_loss = first_value[0][0]
    first_loss.block_until_ready()
    block_tree(first_value)
    compile_plus_first = time.perf_counter() - compile_start

    steady_times: list[float] = []
    for _ in range(steps):
        start = time.perf_counter()
        value = loss_and_grad(state)
        value[0][0].block_until_ready()
        block_tree(value)
        steady_times.append(time.perf_counter() - start)

    return {
        "compile_plus_first_run_sec": compile_plus_first,
        "steady_state_median_sec": float(np.median(steady_times)),
        "steady_state_min_sec": float(np.min(steady_times)),
    }


def _initial_state(layers: list[int], seed: int, lambda1_init: float, lambda2_init: float) -> dict[str, Any]:
    key = jax.random.PRNGKey(seed)
    network = init_mlp(layers, key)
    safe_lambda2 = max(float(lambda2_init), 1.0e-8)
    return {
        "network": network,
        "lambda1": jnp.asarray(lambda1_init, dtype=jnp.float64),
        "lambda2_raw": jnp.asarray(math.log(safe_lambda2), dtype=jnp.float64),
    }


def run_identification_case(
    *,
    data_path: str | Path,
    n_train: int,
    noise_level: float,
    seed: int,
    layers: list[int],
    lambda1_true: float,
    lambda2_true: float,
    lambda1_init: float,
    lambda2_init: float,
    training_cfg: dict[str, Any],
    benchmark_cfg: dict[str, Any],
    snapshots: list[float],
) -> dict[str, Any]:
    raw_data = load_burgers_shock(data_path)
    staged = sample_burgers_ct_scattered_data(raw_data, n_samples=n_train, seed=seed)
    noisy_values = add_relative_gaussian_noise(staged["train_values"], noise_level, seed + 1)

    lower_bounds = jnp.asarray(
        [float(raw_data["t"].min()), float(raw_data["x"].min())],
        dtype=jnp.float64,
    )
    upper_bounds = jnp.asarray(
        [float(raw_data["t"].max()), float(raw_data["x"].max())],
        dtype=jnp.float64,
    )

    train_points = jnp.asarray(staged["train_points"], dtype=jnp.float64)
    train_values = jnp.asarray(noisy_values, dtype=jnp.float64)
    full_points = jnp.asarray(staged["full_points"], dtype=jnp.float64)

    state0 = _initial_state(
        layers,
        seed=seed,
        lambda1_init=lambda1_init,
        lambda2_init=lambda2_init,
    )
    flat0, unravel = ravel_pytree(state0)
    loss_and_grad = LOSS_AND_GRAD_STATE

    benchmark: dict[str, float] = {}
    if bool(benchmark_cfg.get("enabled", True)):
        benchmark = _benchmark_loss(
            lambda state: loss_and_grad(
                state,
                train_points,
                train_values,
                lower_bounds,
                upper_bounds,
            ),
            state0,
            int(benchmark_cfg["steady_state_steps"]),
        )

    last_eval: dict[str, float] = {}

    def objective(flat_state_np: np.ndarray):
        flat_state = jnp.asarray(flat_state_np, dtype=jnp.float64)
        state = unravel(flat_state)
        (loss_value, aux), grad_tree = loss_and_grad(
            state,
            train_points,
            train_values,
            lower_bounds,
            upper_bounds,
        )
        grad_value, _ = ravel_pytree(grad_tree)
        block_tree((loss_value, aux, grad_value))
        last_eval["loss"] = float(loss_value)
        last_eval["mse_u"] = float(aux["mse_u"])
        last_eval["mse_f"] = float(aux["mse_f"])
        last_eval["lambda1"] = float(aux["lambda1"])
        last_eval["lambda2"] = float(aux["lambda2"])
        return float(loss_value), np.asarray(grad_value, dtype=np.float64)

    optimizer_name = str(training_cfg.get("optimizer", "jaxopt_lbfgs"))
    train_start = time.perf_counter()
    if optimizer_name == "scipy_lbfgsb":
        result = scipy.optimize.minimize(
            objective,
            x0=np.asarray(flat0, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": int(training_cfg["maxiter"]),
                "maxfun": int(training_cfg["maxfun"]),
                "maxls": int(training_cfg["maxls"]),
                "ftol": float(training_cfg["ftol"]),
                "gtol": float(training_cfg["gtol"]),
                "iprint": int(training_cfg["iprint"]),
            },
        )
        train_duration = time.perf_counter() - train_start
        state_star = unravel(jnp.asarray(result.x, dtype=jnp.float64))
        optimizer_metrics = {
            "optimizer_success": bool(result.success),
            "optimizer_status": int(result.status),
            "optimizer_message": str(result.message),
            "optimizer_iterations": int(result.nit),
            "optimizer_function_evals": int(result.nfev),
            "optimizer_gradient_evals": int(result.nfev),
        }
        final_loss_value = float(result.fun)
    elif optimizer_name == "jaxopt_lbfgs":
        solver = jaxopt.LBFGS(
            fun=LOSS_AND_GRAD_STATE,
            value_and_grad=True,
            has_aux=True,
            maxiter=int(training_cfg["maxiter"]),
            tol=float(training_cfg["gtol"]),
            maxls=int(training_cfg["maxls"]),
            history_size=int(training_cfg.get("history_size", 10)),
            stop_if_linesearch_fails=bool(training_cfg.get("stop_if_linesearch_fails", False)),
            jit=True,
            verbose=bool(int(training_cfg.get("iprint", 0)) > 0),
        )
        state_star, opt_state = solver.run(
            state0,
            train_points,
            train_values,
            lower_bounds,
            upper_bounds,
        )
        block_tree((state_star, opt_state))
        train_duration = time.perf_counter() - train_start
        last_eval["loss"] = float(opt_state.value)
        if opt_state.aux:
            last_eval["mse_u"] = float(opt_state.aux["mse_u"])
            last_eval["mse_f"] = float(opt_state.aux["mse_f"])
            last_eval["lambda1"] = float(opt_state.aux["lambda1"])
            last_eval["lambda2"] = float(opt_state.aux["lambda2"])
        error_value = float(opt_state.error)
        failed_linesearch = bool(opt_state.failed_linesearch)
        success = (not failed_linesearch) and (
            error_value <= float(training_cfg["gtol"])
            or int(opt_state.iter_num) < int(training_cfg["maxiter"])
        )
        optimizer_metrics = {
            "optimizer_success": success,
            "optimizer_status": 0 if success else 1,
            "optimizer_message": (
                f"jaxopt_lbfgs error={error_value:.3e}, "
                f"failed_linesearch={failed_linesearch}"
            ),
            "optimizer_iterations": int(opt_state.iter_num),
            "optimizer_function_evals": int(opt_state.num_fun_eval),
            "optimizer_gradient_evals": int(opt_state.num_grad_eval),
        }
        final_loss_value = float(opt_state.value)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    predicted_full = np.asarray(
        BATCHED_PREDICT(state_star["network"], full_points, lower_bounds, upper_bounds)
    ).reshape(
        staged["grid_x"].shape[0],
        staged["grid_t"].shape[0],
    )
    exact_grid = staged["grid_usol"]
    relative_l2_error = float(
        np.linalg.norm(predicted_full - exact_grid) / np.linalg.norm(exact_grid)
    )
    snapshot_data = snapshot_slices(staged["grid_t"], predicted_full, exact_grid, snapshots)
    snapshot_errors = {
        f"{snapshot['time']:.2f}": float(
            np.linalg.norm(snapshot["predicted"] - snapshot["exact"])
            / np.linalg.norm(snapshot["exact"])
        )
        for snapshot in snapshot_data
    }
    lambda1_pred = float(state_star["lambda1"])
    lambda2_pred = float(np.exp(np.asarray(state_star["lambda2_raw"])))
    lambda1_rel_error = float(abs(lambda1_pred - lambda1_true) / abs(lambda1_true))
    lambda2_rel_error = float(abs(lambda2_pred - lambda2_true) / abs(lambda2_true))

    metrics = {
        "relative_l2_error": relative_l2_error,
        "snapshot_relative_l2": snapshot_errors,
        "max_snapshot_relative_l2": float(max(snapshot_errors.values())),
        "final_loss": final_loss_value,
        "train_seconds": train_duration,
        "lambda1_true": float(lambda1_true),
        "lambda2_true": float(lambda2_true),
        "lambda1_pred": lambda1_pred,
        "lambda2_pred": lambda2_pred,
        "lambda1_rel_error": lambda1_rel_error,
        "lambda2_rel_error": lambda2_rel_error,
        "noise_level": float(noise_level),
        **optimizer_metrics,
        "last_eval": last_eval,
        "benchmark": benchmark,
        "jax_backend": jax.default_backend(),
        "local_device_count": jax.local_device_count(),
        "dtype": "float64",
        "layers": layers,
        "n_train": n_train,
        "seed": seed,
        "optimizer": optimizer_name,
    }
    return {
        "metrics": metrics,
        "staged": staged,
        "train_values": noisy_values,
        "predicted_grid": predicted_full,
        "exact_grid": exact_grid,
        "snapshot_data": snapshot_data,
    }


def _format_equation(lambda1: float, lambda2: float) -> str:
    lambda1_text = "" if abs(lambda1 - 1.0) < 5.0e-6 else f"{lambda1:.5f}"
    if not lambda1_text:
        lhs = "u_t + uu_x"
    else:
        lhs = f"u_t + {lambda1_text}uu_x"
    return rf"${lhs} - {lambda2:.7f}u_{{xx}} = 0$"


def _render_figure(
    figure_path: Path,
    train_points: np.ndarray,
    grid_t: np.ndarray,
    grid_x: np.ndarray,
    predicted_grid: np.ndarray,
    snapshot_data: list[dict[str, Any]],
    lambda1_true: float,
    lambda2_true: float,
    lambda1_clean: float,
    lambda2_clean: float,
    lambda1_noise: float,
    lambda2_noise: float,
) -> None:
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    tt, xx = np.meshgrid(grid_t, grid_x, indexing="xy")
    fig = plt.figure(figsize=(12, 10))
    layout = gridspec.GridSpec(3, 3, height_ratios=[1.5, 1.2, 0.9], hspace=0.5, wspace=0.35)

    top_ax = fig.add_subplot(layout[0, :])
    heat = top_ax.pcolormesh(tt, xx, predicted_grid, shading="auto", cmap="rainbow")
    top_ax.scatter(
        train_points[:, 0],
        train_points[:, 1],
        s=12,
        c="black",
        marker="P",
        linewidths=0.0,
        alpha=0.9,
        label=f"Data ({train_points.shape[0]} points)",
    )
    for snapshot in snapshot_data:
        top_ax.axvline(snapshot["time"], color="white", linestyle="--", linewidth=1.0)
    top_ax.set_xlabel(r"$t$")
    top_ax.set_ylabel(r"$x$")
    top_ax.set_title(r"$u(t,x)$")
    top_ax.legend(loc="upper left", frameon=False)
    fig.colorbar(heat, ax=top_ax, fraction=0.03, pad=0.02)

    grid_x = np.asarray(grid_x)
    for index, snapshot in enumerate(snapshot_data):
        ax = fig.add_subplot(layout[1, index])
        ax.plot(grid_x, snapshot["exact"], color="blue", linewidth=2.2, label="Exact")
        ax.plot(
            grid_x,
            snapshot["predicted"],
            color="red",
            linewidth=2.2,
            linestyle="--",
            label="Prediction",
        )
        ax.set_title(rf"$t = {snapshot['time']:.2f}$")
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$u(t,x)$")
        ax.grid(alpha=0.25)
        if index == 0:
            ax.legend(loc="lower center", bbox_to_anchor=(1.55, -0.55), ncol=2, frameon=False)

    table_ax = fig.add_subplot(layout[2, :])
    table_ax.axis("off")
    cell_text = [
        ["Correct PDE", _format_equation(lambda1_true, lambda2_true)],
        ["Identified PDE (clean data)", _format_equation(lambda1_clean, lambda2_clean)],
        ["Identified PDE (1% noise)", _format_equation(lambda1_noise, lambda2_noise)],
    ]
    table = table_ax.table(
        cellText=cell_text,
        cellLoc="center",
        colWidths=[0.35, 0.45],
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.0, 1.6)

    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_figure(config_path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(config_path).read_text())
    data_cfg = config["data"]
    model_cfg = config["model"]
    training_cfg = config["training"]
    benchmark_cfg = config["benchmark"]
    snapshots = [float(value) for value in data_cfg["snapshots"]]

    clean_result = run_identification_case(
        data_path=data_cfg["path"],
        n_train=int(data_cfg["n_train"]),
        noise_level=float(data_cfg["noise_levels"]["clean"]),
        seed=int(config["seed"]),
        layers=model_cfg["layers"],
        lambda1_true=float(data_cfg["lambda1_true"]),
        lambda2_true=float(data_cfg["lambda2_true"]),
        lambda1_init=float(model_cfg["lambda1_init"]),
        lambda2_init=float(model_cfg["lambda2_init"]),
        training_cfg=training_cfg,
        benchmark_cfg=benchmark_cfg,
        snapshots=snapshots,
    )
    noisy_result = run_identification_case(
        data_path=data_cfg["path"],
        n_train=int(data_cfg["n_train"]),
        noise_level=float(data_cfg["noise_levels"]["noisy"]),
        seed=int(config["seed"]),
        layers=model_cfg["layers"],
        lambda1_true=float(data_cfg["lambda1_true"]),
        lambda2_true=float(data_cfg["lambda2_true"]),
        lambda1_init=float(model_cfg["lambda1_init"]),
        lambda2_init=float(model_cfg["lambda2_init"]),
        training_cfg=training_cfg,
        benchmark_cfg=benchmark_cfg,
        snapshots=snapshots,
    )

    output_cfg = config["output"]
    figure_path = Path(output_cfg["figure_path"])
    _render_figure(
        figure_path=figure_path,
        train_points=clean_result["staged"]["train_points"],
        grid_t=clean_result["staged"]["grid_t"],
        grid_x=clean_result["staged"]["grid_x"],
        predicted_grid=clean_result["predicted_grid"],
        snapshot_data=clean_result["snapshot_data"],
        lambda1_true=float(data_cfg["lambda1_true"]),
        lambda2_true=float(data_cfg["lambda2_true"]),
        lambda1_clean=float(clean_result["metrics"]["lambda1_pred"]),
        lambda2_clean=float(clean_result["metrics"]["lambda2_pred"]),
        lambda1_noise=float(noisy_result["metrics"]["lambda1_pred"]),
        lambda2_noise=float(noisy_result["metrics"]["lambda2_pred"]),
    )

    metrics = {
        "target_id": config["target_id"],
        "config_path": str(config_path),
        "clean": clean_result["metrics"],
        "noisy": noisy_result["metrics"],
        "lambda1_clean_rel_error": float(clean_result["metrics"]["lambda1_rel_error"]),
        "lambda2_clean_rel_error": float(clean_result["metrics"]["lambda2_rel_error"]),
        "lambda1_noise_rel_error": float(noisy_result["metrics"]["lambda1_rel_error"]),
        "lambda2_noise_rel_error": float(noisy_result["metrics"]["lambda2_rel_error"]),
        "max_snapshot_relative_l2": float(clean_result["metrics"]["max_snapshot_relative_l2"]),
    }
    metrics_path = Path(output_cfg["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return {
        "figure_path": str(figure_path),
        "metrics_path": str(metrics_path),
        "metrics": metrics,
    }
