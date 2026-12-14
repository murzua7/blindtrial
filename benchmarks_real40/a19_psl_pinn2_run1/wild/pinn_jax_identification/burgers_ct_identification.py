from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize

from .networks import Params, apply_mlp, init_mlp, parameter_count


ModelParams = dict[str, Any]


@dataclass
class TrainState:
    model: ModelParams
    adam_history: list[dict[str, float]]
    lbfgs_result: dict[str, Any]
    lbfgs_history: list[dict[str, float]]


def normalize_tx(tx: jax.Array, lb: jax.Array, ub: jax.Array) -> jax.Array:
    return 2.0 * (tx - lb) / (ub - lb) - 1.0


def predict_u(model: ModelParams, tx: jax.Array, lb: jax.Array, ub: jax.Array) -> jax.Array:
    normalized = normalize_tx(tx, lb, ub)
    return apply_mlp(model["network"], normalized).reshape(-1)


def effective_lambda2(model: ModelParams, lambda2_parameterization: str) -> jax.Array:
    if lambda2_parameterization == "raw":
        return model["lambda2"]
    if lambda2_parameterization == "exp":
        return jnp.exp(model["lambda2"])
    raise ValueError(
        f"Unsupported lambda2_parameterization={lambda2_parameterization!r}. Expected 'raw' or 'exp'."
    )


def ordered_tx(t: jax.Array, x: jax.Array, input_order: str) -> jax.Array:
    if input_order == "xt":
        return jnp.stack([x, t])
    if input_order == "tx":
        return jnp.stack([t, x])
    raise ValueError(f"Unsupported input_order={input_order!r}. Expected 'tx' or 'xt'.")


def scalar_u(
    model: ModelParams,
    t: jax.Array,
    x: jax.Array,
    lb: jax.Array,
    ub: jax.Array,
    input_order: str,
) -> jax.Array:
    tx = ordered_tx(t, x, input_order)[None, :]
    return predict_u(model, tx, lb, ub)[0]


scalar_u_t = jax.grad(scalar_u, argnums=1)
scalar_u_x = jax.grad(scalar_u, argnums=2)
scalar_u_xx = jax.grad(scalar_u_x, argnums=2)


def scalar_residual(
    model: ModelParams,
    t: jax.Array,
    x: jax.Array,
    lb: jax.Array,
    ub: jax.Array,
    input_order: str,
    lambda2_parameterization: str,
) -> jax.Array:
    u_value = scalar_u(model, t, x, lb, ub, input_order)
    u_t = scalar_u_t(model, t, x, lb, ub, input_order)
    u_x = scalar_u_x(model, t, x, lb, ub, input_order)
    u_xx = scalar_u_xx(model, t, x, lb, ub, input_order)
    lambda2 = effective_lambda2(model, lambda2_parameterization)
    return u_t + model["lambda1"] * u_value * u_x - lambda2 * u_xx


def residual_batch(
    model: ModelParams,
    tx: jax.Array,
    lb: jax.Array,
    ub: jax.Array,
    input_order: str,
    lambda2_parameterization: str,
) -> jax.Array:
    def residual_row(row: jax.Array) -> jax.Array:
        if input_order == "xt":
            x_value = row[0]
            t_value = row[1]
        elif input_order == "tx":
            t_value = row[0]
            x_value = row[1]
        else:
            raise ValueError(f"Unsupported input_order={input_order!r}. Expected 'tx' or 'xt'.")
        return scalar_residual(model, t_value, x_value, lb, ub, input_order, lambda2_parameterization)

    return jax.vmap(residual_row)(tx)


def loss_components(
    model: ModelParams,
    batch: dict[str, jax.Array],
    input_order: str,
    lambda2_parameterization: str,
) -> tuple[jax.Array, jax.Array]:
    pred_u = predict_u(model, batch["tx_u"], batch["lb"], batch["ub"])
    pred_f = residual_batch(
        model,
        batch["tx_f"],
        batch["lb"],
        batch["ub"],
        input_order,
        lambda2_parameterization,
    )
    mse_u = jnp.mean((pred_u - batch["u"]) ** 2)
    mse_f = jnp.mean(pred_f**2)
    return mse_u, mse_f


def total_loss(
    model: ModelParams,
    batch: dict[str, jax.Array],
    input_order: str,
    lambda2_parameterization: str,
) -> jax.Array:
    mse_u, mse_f = loss_components(model, batch, input_order, lambda2_parameterization)
    return mse_u + mse_f


def total_loss_with_aux(
    model: ModelParams,
    batch: dict[str, jax.Array],
    input_order: str,
    lambda2_parameterization: str,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    mse_u, mse_f = loss_components(model, batch, input_order, lambda2_parameterization)
    total = mse_u + mse_f
    return total, (mse_u, mse_f)


def to_jax_batch(batch: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    return {key: jnp.asarray(value) for key, value in batch.items()}


def init_model(config: dict[str, Any]) -> ModelParams:
    model_seed = int(config.get("model_seed", config.get("seed", config["sample_seed"])))
    key = jax.random.PRNGKey(model_seed)
    layer_sizes = [int(v) for v in config["layer_sizes"]]
    network = init_mlp(
        key,
        layer_sizes,
        scheme=str(config.get("init_scheme", "glorot_normal")),
    )
    return {
        "network": network,
        "lambda1": jnp.asarray(float(config.get("lambda1_init", 0.0)), dtype=jnp.float64),
        "lambda2": jnp.asarray(float(config.get("lambda2_init", 0.0)), dtype=jnp.float64),
    }
def make_adam_step(
    input_order: str,
    lambda2_parameterization: str,
    learning_rate: float,
):
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    def step_impl(
        model: ModelParams,
        first_moment: ModelParams,
        second_moment: ModelParams,
        step_index: int,
        batch: dict[str, jax.Array],
    ):
        (total, (mse_u, mse_f)), grads = jax.value_and_grad(
            total_loss_with_aux,
            argnums=0,
            has_aux=True,
        )(model, batch, input_order, lambda2_parameterization)

        first_moment = jax.tree_util.tree_map(
            lambda m, g: beta1 * m + (1.0 - beta1) * g,
            first_moment,
            grads,
        )
        second_moment = jax.tree_util.tree_map(
            lambda v, g: beta2 * v + (1.0 - beta2) * (g * g),
            second_moment,
            grads,
        )

        bias1 = 1.0 - beta1**step_index
        bias2 = 1.0 - beta2**step_index

        corrected_m = jax.tree_util.tree_map(lambda m: m / bias1, first_moment)
        corrected_v = jax.tree_util.tree_map(lambda v: v / bias2, second_moment)

        model = jax.tree_util.tree_map(
            lambda p, m, v: p - learning_rate * m / (jnp.sqrt(v) + eps),
            model,
            corrected_m,
            corrected_v,
        )
        return model, first_moment, second_moment, total, mse_u, mse_f

    return jax.jit(step_impl, donate_argnums=(0, 1, 2))


def train_burgers_ct_identification(
    config: dict[str, Any],
    batch_np: dict[str, np.ndarray],
) -> tuple[TrainState, dict[str, Any]]:
    model = init_model(config)
    batch = to_jax_batch(batch_np)
    input_order = str(config.get("input_order", "tx")).strip().lower()
    lambda2_parameterization = str(config.get("lambda2_parameterization", "raw")).strip().lower()

    adam_cfg = config.get("optimizer", {}).get("adam", {})
    adam_steps = int(adam_cfg.get("steps", 0))
    adam_lr = float(adam_cfg.get("lr", 1e-3))

    adam_history: list[dict[str, float]] = []
    if adam_steps > 0:
        step_fn = make_adam_step(input_order, lambda2_parameterization, adam_lr)
        first_moment = jax.tree_util.tree_map(jnp.zeros_like, model)
        second_moment = jax.tree_util.tree_map(jnp.zeros_like, model)
        for step_index in range(1, adam_steps + 1):
            model, first_moment, second_moment, total, mse_u, mse_f = step_fn(
                model,
                first_moment,
                second_moment,
                step_index,
                batch,
            )
            if step_index == 1 or step_index % 100 == 0 or step_index == adam_steps:
                adam_history.append(
                    {
                        "step": float(step_index),
                        "loss": float(total),
                        "mse_u": float(mse_u),
                        "mse_f": float(mse_f),
                    }
                )

    flat_model, unravel = ravel_pytree(model)

    def flat_total_loss(flat: jax.Array) -> jax.Array:
        return total_loss(unravel(flat), batch, input_order, lambda2_parameterization)

    def flat_loss_components(flat: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        current_model = unravel(flat)
        mse_u, mse_f = loss_components(current_model, batch, input_order, lambda2_parameterization)
        return (
            mse_u,
            mse_f,
            current_model["lambda1"],
            effective_lambda2(current_model, lambda2_parameterization),
        )

    objective = jax.jit(jax.value_and_grad(flat_total_loss))
    component_eval = jax.jit(flat_loss_components)

    lbfgs_cfg = config.get("optimizer", {}).get("lbfgs", {})
    maxiter = int(lbfgs_cfg.get("maxiter", 50))
    maxfun = int(lbfgs_cfg.get("maxfun", maxiter * 5))
    maxls = int(lbfgs_cfg.get("maxls", 50))
    gtol = float(lbfgs_cfg.get("gtol", 1e-8))
    ftol = float(lbfgs_cfg.get("ftol", 0.0))
    lbfgs_history: list[dict[str, float]] = []

    def scipy_objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        loss_value, grad_value = objective(jnp.asarray(flat))
        return float(loss_value), np.asarray(grad_value, dtype=np.float64)

    def scipy_callback(flat: np.ndarray) -> None:
        mse_u, mse_f, lambda1, lambda2 = component_eval(jnp.asarray(flat))
        lbfgs_history.append(
            {
                "loss": float(mse_u + mse_f),
                "mse_u": float(mse_u),
                "mse_f": float(mse_f),
                "lambda1": float(lambda1),
                "lambda2": float(lambda2),
            }
        )

    result = minimize(
        fun=scipy_objective,
        x0=np.asarray(flat_model, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        callback=scipy_callback,
        options={
            "maxiter": maxiter,
            "maxfun": maxfun,
            "maxls": maxls,
            "gtol": gtol,
            "ftol": ftol,
            "iprint": -1,
        },
    )

    model = unravel(jnp.asarray(result.x))
    mse_u, mse_f, _, _ = component_eval(jnp.asarray(result.x))
    metrics = evaluate_burgers_ct_identification(model, batch_np, config)
    metrics.update(
        {
            "loss": float(mse_u + mse_f),
            "mse_u": float(mse_u),
            "mse_f": float(mse_f),
            "parameter_count": parameter_count(model["network"]) + 2,
            "lbfgs_status": int(result.status),
            "lbfgs_success": bool(result.success),
            "lbfgs_message": str(result.message),
            "lbfgs_nit": int(result.nit),
            "lbfgs_nfev": int(result.nfev),
        }
    )
    state = TrainState(
        model=model,
        adam_history=adam_history,
        lbfgs_result={
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "nit": int(result.nit),
            "nfev": int(result.nfev),
        },
        lbfgs_history=lbfgs_history,
    )
    return state, metrics


def predict_grid(
    model: ModelParams,
    t_values: np.ndarray,
    x_values: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    input_order: str,
) -> np.ndarray:
    tt, xx = np.meshgrid(t_values, x_values, indexing="xy")
    if input_order == "xt":
        tx = np.column_stack([xx.reshape(-1), tt.reshape(-1)])
    else:
        tx = np.column_stack([tt.reshape(-1), xx.reshape(-1)])
    prediction = predict_u(
        model,
        jnp.asarray(tx),
        jnp.asarray(lb),
        jnp.asarray(ub),
    )
    return np.asarray(prediction).reshape(x_values.size, t_values.size)


def evaluate_burgers_ct_identification(
    model: ModelParams,
    batch_np: dict[str, np.ndarray],
    config: dict[str, Any],
) -> dict[str, Any]:
    input_order = str(config.get("input_order", "tx")).strip().lower()
    lambda2_parameterization = str(config.get("lambda2_parameterization", "raw")).strip().lower()
    prediction = predict_grid(
        model=model,
        t_values=batch_np["t"],
        x_values=batch_np["x"],
        lb=batch_np["lb"],
        ub=batch_np["ub"],
        input_order=input_order,
    )
    exact = batch_np["u_grid"]
    rel_l2 = np.linalg.norm(exact - prediction) / np.linalg.norm(exact)

    snapshot_metrics: dict[str, float] = {}
    for snapshot_time in config.get("snapshot_times", []):
        index = int(np.argmin(np.abs(batch_np["t"] - snapshot_time)))
        key = f"snapshot_rel_l2_t{snapshot_time:.2f}".replace(".", "")
        snapshot_metrics[key] = float(
            np.linalg.norm(exact[:, index] - prediction[:, index]) / np.linalg.norm(exact[:, index])
        )

    true_lambda1 = float(config["true_lambda1"])
    true_lambda2 = float(config["true_lambda2"])
    lambda1 = float(model["lambda1"])
    lambda2 = float(effective_lambda2(model, lambda2_parameterization))
    lambda1_pct_error = abs(lambda1 - true_lambda1) / abs(true_lambda1) * 100.0
    lambda2_pct_error = abs(lambda2 - true_lambda2) / abs(true_lambda2) * 100.0

    return {
        "lambda1": lambda1,
        "lambda2": lambda2,
        "lambda2_parameterization": lambda2_parameterization,
        "lambda1_pct_error": float(lambda1_pct_error),
        "lambda2_pct_error": float(lambda2_pct_error),
        "prediction": prediction,
        "relative_l2_error": float(rel_l2),
        "snapshot_metrics": snapshot_metrics,
    }
