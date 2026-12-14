from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class Example1RunConfig:
    basis_size: int
    betas: tuple[float, ...]
    alpha0_factor: float
    alpha1: float
    gradient_mode: str
    total_steps: int
    burn_in: int
    thinning: int
    display_samples: int
    grid_size: int
    quadrature_points: int
    seed: int
    interval_quantiles: tuple[float, float]

    @property
    def harmonics(self) -> int:
        return (self.basis_size - 1) // 2

    @property
    def collected_samples(self) -> int:
        return (self.total_steps - self.burn_in) // self.thinning


def exact_solution_np(x: np.ndarray) -> np.ndarray:
    return 5.0 - 4.0 * np.exp(-x) + (0.1 - 5.0 + 4.0 / math.e) * x


def q_source_np(x: np.ndarray) -> np.ndarray:
    return np.exp(-x)


def boundary_curve_jax(x: jnp.ndarray) -> jnp.ndarray:
    return 1.0 - 0.9 * x


def boundary_curve_prime_jax(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.full_like(x, -0.9)


def _feature_vectors_np(x: float, harmonics: int) -> tuple[np.ndarray, np.ndarray]:
    js = np.arange(1, harmonics + 1, dtype=np.float64)
    cos_terms = np.cos(2.0 * math.pi * js * x)
    sin_terms = np.sin(2.0 * math.pi * js * x)
    design = np.concatenate([np.array([1.0]), cos_terms, sin_terms])
    design_prime = np.concatenate(
        [
            np.array([0.0]),
            -2.0 * math.pi * js * sin_terms,
            2.0 * math.pi * js * cos_terms,
        ]
    )
    a = x * (1.0 - x) * design
    b = (1.0 - 2.0 * x) * design + x * (1.0 - x) * design_prime
    return a, b


def exact_gaussian_statistics(basis_size: int, beta: float, quadrature_points: int, grid_size: int) -> dict[str, np.ndarray]:
    harmonics = (basis_size - 1) // 2
    A, linear = energy_quadrature_terms(basis_size, quadrature_points)
    mean_theta = -np.linalg.solve(A, linear)
    cov_theta = np.linalg.inv(beta * A)

    grid = np.linspace(0.0, 1.0, grid_size)
    basis_rows = np.stack([_feature_vectors_np(float(x), harmonics)[0] for x in grid], axis=0)
    mean_field = boundary_curve_np(grid) + basis_rows @ mean_theta
    var_field = np.einsum("gi,ij,gj->g", basis_rows, cov_theta, basis_rows)
    return {
        "grid": grid,
        "mean_theta": mean_theta,
        "cov_theta": cov_theta,
        "mean_field": mean_field,
        "std_field": np.sqrt(np.maximum(var_field, 0.0)),
    }


def energy_quadrature_terms(basis_size: int, quadrature_points: int) -> tuple[np.ndarray, np.ndarray]:
    harmonics = (basis_size - 1) // 2
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_points)
    xs = 0.5 * (nodes + 1.0)
    ws = 0.5 * weights

    dim = basis_size
    A = np.zeros((dim, dim), dtype=np.float64)
    linear = np.zeros(dim, dtype=np.float64)
    for x, w in zip(xs, ws):
        a, b = _feature_vectors_np(float(x), harmonics)
        bc_prime = -0.9
        A += w * 0.25 * np.outer(b, b)
        linear += w * (0.25 * bc_prime * b + math.exp(-x) * a)
    return A, linear


def boundary_curve_np(x: np.ndarray) -> np.ndarray:
    return 1.0 - 0.9 * x


def q_source_jax(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.exp(-x)


@partial(jax.jit, static_argnames=("harmonics",))
def feature_vectors_jax(x: jnp.ndarray, harmonics: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    js = jnp.arange(1, harmonics + 1, dtype=jnp.float64)
    cos_terms = jnp.cos(2.0 * jnp.pi * js * x)
    sin_terms = jnp.sin(2.0 * jnp.pi * js * x)
    design = jnp.concatenate([jnp.array([1.0], dtype=jnp.float64), cos_terms, sin_terms])
    design_prime = jnp.concatenate(
        [
            jnp.array([0.0], dtype=jnp.float64),
            -2.0 * jnp.pi * js * sin_terms,
            2.0 * jnp.pi * js * cos_terms,
        ]
    )
    a = x * (1.0 - x) * design
    b = (1.0 - 2.0 * x) * design + x * (1.0 - x) * design_prime
    return a, b


@partial(jax.jit, static_argnames=("harmonics",))
def field_values_from_theta(theta_samples: jnp.ndarray, grid: jnp.ndarray, harmonics: int) -> jnp.ndarray:
    a_rows = jax.vmap(lambda x: feature_vectors_jax(x, harmonics)[0])(grid)
    return boundary_curve_jax(grid)[None, :] + theta_samples @ a_rows.T


def build_chain_runner(config: Example1RunConfig):
    harmonics = config.harmonics
    total_steps = config.total_steps
    if config.gradient_mode == "exact_quadrature":
        A_np, linear_np = energy_quadrature_terms(config.basis_size, config.quadrature_points)
        A = jnp.asarray(A_np)
        linear = jnp.asarray(linear_np)
    else:
        A = None
        linear = None

    @partial(jax.jit, static_argnames=())
    def run_chain(beta: float, seed: int) -> jnp.ndarray:
        initial_theta = jnp.zeros((config.basis_size,), dtype=jnp.float64)
        master_key = jax.random.PRNGKey(seed)
        step_indices = jnp.arange(total_steps, dtype=jnp.int32)

        def body(carry, step_index):
            key, theta = carry
            key, x_key, noise_key = jax.random.split(key, 3)
            if config.gradient_mode == "exact_quadrature":
                grad_u = A @ theta + linear
            else:
                x = jax.random.uniform(x_key, shape=(), minval=0.0, maxval=1.0, dtype=jnp.float64)
                a, b = feature_vectors_jax(x, harmonics)
                phi_prime = boundary_curve_prime_jax(x) + jnp.dot(b, theta)
                grad_u = 0.25 * phi_prime * b - q_source_jax(x) * a
            step_id = step_index.astype(jnp.float64) + 1.0
            eps_t = (config.alpha0_factor / beta) / jnp.power(step_id, config.alpha1)
            noise = jax.random.normal(noise_key, shape=theta.shape, dtype=jnp.float64) * jnp.sqrt(eps_t)
            next_theta = theta - eps_t * (beta * grad_u) + noise
            return (key, next_theta), next_theta

        (_, _), states = jax.lax.scan(body, (master_key, initial_theta), step_indices)
        return states

    return run_chain


def summarize_chain(config: Example1RunConfig, beta: float, states: np.ndarray, exact_stats: dict[str, np.ndarray]) -> dict[str, object]:
    samples = states[config.burn_in :: config.thinning]
    if samples.shape[0] > config.collected_samples:
        samples = samples[: config.collected_samples]
    grid = jnp.asarray(exact_stats["grid"])
    sample_curves = np.asarray(field_values_from_theta(jnp.asarray(samples), grid, config.harmonics))
    mean_curve = sample_curves.mean(axis=0)
    std_curve = sample_curves.std(axis=0, ddof=1)
    lower_q, upper_q = config.interval_quantiles
    interval = np.quantile(sample_curves, [lower_q, upper_q], axis=0)
    exact_mean = exact_stats["mean_field"]
    rmse = float(np.sqrt(np.mean((mean_curve - exact_mean) ** 2)))
    mean_interval_width = float(np.mean(interval[1] - interval[0]))
    std_l2 = float(np.linalg.norm(std_curve))
    return {
        "beta": beta,
        "theta_samples": samples,
        "sample_curves": sample_curves,
        "mean_curve": mean_curve,
        "std_curve": std_curve,
        "interval_lower": interval[0],
        "interval_upper": interval[1],
        "rmse_mean": rmse,
        "mean_interval_width": mean_interval_width,
        "std_l2": std_l2,
    }


def run_example1(config: Example1RunConfig) -> dict[str, object]:
    run_chain = build_chain_runner(config)
    basis_diagnostics = []
    for candidate_basis in (39, 41):
        stats = exact_gaussian_statistics(
            basis_size=candidate_basis,
            beta=config.betas[0],
            quadrature_points=config.quadrature_points,
            grid_size=config.grid_size,
        )
        basis_diagnostics.append(
            {
                "basis_size": candidate_basis,
                "grid_l2_std": float(np.linalg.norm(stats["std_field"])),
                "mean_theta_l2": float(np.linalg.norm(stats["mean_theta"])),
            }
        )

    exact_by_beta = {
        beta: exact_gaussian_statistics(
            basis_size=config.basis_size,
            beta=beta,
            quadrature_points=config.quadrature_points,
            grid_size=config.grid_size,
        )
        for beta in config.betas
    }

    timing_records = []
    results_by_beta: dict[float, dict[str, object]] = {}
    for index, beta in enumerate(config.betas):
        seed = config.seed + index
        start = time.perf_counter()
        states = run_chain(beta, seed)
        states.block_until_ready()
        first_run_s = time.perf_counter() - start

        start = time.perf_counter()
        states = run_chain(beta, seed)
        states.block_until_ready()
        steady_state_s = time.perf_counter() - start

        states_np = np.asarray(states)
        results_by_beta[beta] = summarize_chain(config, beta, states_np, exact_by_beta[beta])
        timing_records.append(
            {
                "beta": beta,
                "compile_plus_first_run_s": first_run_s,
                "steady_state_run_s": steady_state_s,
            }
        )

    return {
        "basis_diagnostics": basis_diagnostics,
        "timings": timing_records,
        "results_by_beta": results_by_beta,
        "exact_by_beta": exact_by_beta,
    }
