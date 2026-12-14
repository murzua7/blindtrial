from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize

from .networks import Params, apply_mlp, init_mlp, parameter_count


@dataclass
class TrainState:
    params: Params
    adam_history: list[dict[str, float]]
    lbfgs_result: dict[str, Any]
    lbfgs_history: list[dict[str, float]]


def normalize_tx(tx: jax.Array, lb: jax.Array, ub: jax.Array) -> jax.Array:
    bmin = jnp.min(tx, axis=0)
    bmax = jnp.max(tx, axis=0)
    return 2.0 * (tx - bmin) / jnp.maximum(bmax - bmin, 1e-8) - 1.0


def predict_u(params: Params, tx: jax.Array, lb: jax.Array, ub: jax.Array) -> jax.Array:
    normalized = normalize_tx(tx, lb, ub)
    return apply_mlp(params, normalized).reshape(-1)


def ordered_tx(t: jax.Array, x: jax.Array, input_order: str) -> jax.Array:
    if input_order == "xt":
        return jnp.stack([x, t])
    if input_order == "tx":
        return jnp.stack([t, x])
    raise ValueError(f"Unsupported input_order={input_order!r}. Expected 'tx' or 'xt'.")


def scalar_u(
    params: Params,
    t: jax.Array,
    x: jax.Array,
    lb: jax.Array,
    ub: jax.Array,
    input_order: str,
) -> jax.Array:
    tx = ordered_tx(t, x, input_order)[None, :]
    return predict_u(params, tx, lb, ub)[0]


scalar_u_t = jax.grad(scalar_u, argnums=1)
scalar_u_x = jax.grad(scalar_u, argnums=2)
scalar_u_xx = jax.grad(scalar_u_x, argnums=2)


def scalar_residual(
    params: Params,
    t: jax.Array,
    x: jax.Array,
    lb: jax.Array,
    ub: jax.Array,
    input_order: str,
    viscosity: float,
) -> jax.Array:
    u_value = scalar_u(params, t, x, lb, ub, input_order)
    u_t = scalar_u_t(params, t, x, lb, ub, input_order)
    u_x = scalar_u_x(params, t, x, lb, ub, input_order)
    u_xx = scalar_u_xx(params, t, x, lb, ub, input_order)
    return u_t + u_value * u_x - viscosity * u_xx


def residual_batch(
    params: Params,
    tx: jax.Array,
    lb: jax.Array,
    ub: jax.Array,
    input_order: str,
    viscosity: float,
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
        return scalar_residual(params, t_value, x_value, lb, ub, input_order, viscosity)

    return jax.vmap(residual_row)(tx)


def loss_components(
    params: Params,
    batch: dict[str, jax.Array],
    input_order: str,
    viscosity: float,
) -> tuple[jax.Array, jax.Array]:
    pred_u = predict_u(params, batch["tx_u"], batch["lb"], batch["ub"])
    pred_f = residual_batch(params, batch["tx_f"], batch["lb"], batch["ub"], input_order, viscosity)
    mse_u = jnp.mean((pred_u - batch["u"]) ** 2)
    mse_f = jnp.mean(pred_f**2)
    return mse_u, mse_f


def total_loss(params: Params, batch: dict[str, jax.Array], input_order: str, viscosity: float) -> jax.Array:
    mse_u, mse_f = loss_components(params, batch, input_order, viscosity)
    return mse_u + mse_f


def total_loss_with_aux(
    params: Params,
    batch: dict[str, jax.Array],
    input_order: str,
    viscosity: float,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    mse_u, mse_f = loss_components(params, batch, input_order, viscosity)
    total = mse_u + mse_f
    return total, (mse_u, mse_f)


def to_jax_batch(batch: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    converted: dict[str, jax.Array] = {}
    for key, value in batch.items():
        converted[key] = jnp.asarray(value)
    return converted


def make_adam_step(input_order: str, viscosity: float, learning_rate: float):
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    @jax.jit
    def step(
        params: Params,
        first_moment: Params,
        second_moment: Params,
        step_index: int,
        batch: dict[str, jax.Array],
    ):
        (total, (mse_u, mse_f)), grads = jax.value_and_grad(
            total_loss_with_aux,
            argnums=0,
            has_aux=True,
        )(params, batch, input_order, viscosity)

        first_moment = jax.tree_util.tree_map(
            lambda m, g: beta1 * m + (1.0 - beta1) * g, first_moment, grads
        )
        second_moment = jax.tree_util.tree_map(
            lambda v, g: beta2 * v + (1.0 - beta2) * (g * g), second_moment, grads
        )

        bias1 = 1.0 - beta1**step_index
        bias2 = 1.0 - beta2**step_index

        corrected_m = jax.tree_util.tree_map(lambda m: m / bias1, first_moment)
        corrected_v = jax.tree_util.tree_map(lambda v: v / bias2, second_moment)

        params = jax.tree_util.tree_map(
            lambda p, m, v: p - learning_rate * m / (jnp.sqrt(v) + eps),
            params,
            corrected_m,
            corrected_v,
        )
        return params, first_moment, second_moment, total, mse_u, mse_f

    return step


def train_burgers_ct(config: dict[str, Any], batch_np: dict[str, np.ndarray]) -> tuple[TrainState, dict[str, Any]]:
    key = jax.random.PRNGKey(int(config["seed"]))
    layer_sizes = [int(v) for v in config["layer_sizes"]]
    params = init_mlp(
        key,
        layer_sizes,
        scheme=str(config.get("init_scheme", "glorot_normal")),
    )
    batch = to_jax_batch(batch_np)
    viscosity = float(config["viscosity"])
    input_order = str(config.get("input_order", "tx")).strip().lower()

    adam_cfg = config.get("optimizer", {}).get("adam", {})
    adam_steps = int(adam_cfg.get("steps", 0))
    adam_lr = float(adam_cfg.get("lr", 1e-3))

    adam_history: list[dict[str, float]] = []
    if adam_steps > 0:
        step_fn = make_adam_step(input_order, viscosity, adam_lr)
        first_moment = jax.tree_util.tree_map(jnp.zeros_like, params)
        second_moment = jax.tree_util.tree_map(jnp.zeros_like, params)
        for step_index in range(1, adam_steps + 1):
            params, first_moment, second_moment, total, mse_u, mse_f = step_fn(
                params,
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

    flat_params, unravel = ravel_pytree(params)

    def flat_total_loss(flat: jax.Array) -> jax.Array:
        return total_loss(unravel(flat), batch, input_order, viscosity)

    def flat_loss_components(flat: jax.Array) -> tuple[jax.Array, jax.Array]:
        return loss_components(unravel(flat), batch, input_order, viscosity)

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
        mse_u, mse_f = component_eval(jnp.asarray(flat))
        lbfgs_history.append(
            {
                "loss": float(mse_u + mse_f),
                "mse_u": float(mse_u),
                "mse_f": float(mse_f),
            }
        )

    result = minimize(
        fun=scipy_objective,
        x0=np.asarray(flat_params, dtype=np.float64),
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

    params = unravel(jnp.asarray(result.x))
    mse_u, mse_f = component_eval(jnp.asarray(result.x))
    metrics = evaluate_burgers_ct(params, batch_np, config)
    metrics.update(
        {
            "loss": float(mse_u + mse_f),
            "mse_u": float(mse_u),
            "mse_f": float(mse_f),
            "parameter_count": parameter_count(params),
            "lbfgs_status": int(result.status),
            "lbfgs_success": bool(result.success),
            "lbfgs_message": str(result.message),
            "lbfgs_nit": int(result.nit),
            "lbfgs_nfev": int(result.nfev),
        }
    )
    state = TrainState(
        params=params,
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
    params: Params,
    t_values: np.ndarray,
    x_values: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> np.ndarray:
    tt, xx = np.meshgrid(t_values, x_values, indexing="xy")
    tx = np.column_stack([tt.reshape(-1), xx.reshape(-1)])
    prediction = predict_u(
        params,
        jnp.asarray(tx),
        jnp.asarray(lb),
        jnp.asarray(ub),
    )
    return np.asarray(prediction).reshape(x_values.size, t_values.size)


def evaluate_burgers_ct(params: Params, batch_np: dict[str, np.ndarray], config: dict[str, Any]) -> dict[str, Any]:
    prediction = predict_grid(
        params=params,
        t_values=batch_np["t"],
        x_values=batch_np["x"],
        lb=batch_np["lb"],
        ub=batch_np["ub"],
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

    return {
        "relative_l2_error": float(rel_l2),
        "snapshot_metrics": snapshot_metrics,
        "prediction": prediction,
    }
