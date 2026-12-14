from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import qmc


def load_burgers_shock(path: str | Path) -> dict[str, np.ndarray]:
    raw = loadmat(Path(path))
    x = np.asarray(raw["x"], dtype=np.float64).reshape(-1)
    t = np.asarray(raw["t"], dtype=np.float64).reshape(-1)
    usol = np.asarray(raw["usol"], dtype=np.float64)
    return {"x": x, "t": t, "usol": usol}


def load_kdv(path: str | Path) -> dict[str, np.ndarray]:
    raw = loadmat(Path(path))
    x = np.asarray(raw["x"], dtype=np.float64).reshape(-1)
    t = np.asarray(raw["tt"], dtype=np.float64).reshape(-1)
    usol = np.asarray(raw["uu"], dtype=np.float64)
    return {"x": x, "t": t, "usol": usol}


def load_cylinder_nektar_wake(path: str | Path) -> dict[str, np.ndarray]:
    raw = loadmat(Path(path))
    x_star = np.asarray(raw["X_star"], dtype=np.float64)
    u_star = np.asarray(raw["U_star"], dtype=np.float64)
    p_star = np.asarray(raw["p_star"], dtype=np.float64)
    t = np.asarray(raw["t"], dtype=np.float64).reshape(-1)
    return {
        "x_star": x_star,
        "u_star": u_star,
        "p_star": p_star,
        "t": t,
    }


def sample_burgers_ct_training_data(
    data: dict[str, np.ndarray],
    n_u: int,
    n_f: int,
    seed: int,
) -> dict[str, np.ndarray]:
    x = data["x"]
    t = data["t"]
    usol = data["usol"]

    xx, tt = np.meshgrid(x, t, indexing="ij")

    initial_points = np.column_stack([np.zeros_like(x), x])
    initial_values = usol[:, 0]

    boundary_t = t
    left_points = np.column_stack([boundary_t, np.full_like(boundary_t, x[0])])
    left_values = usol[0, :]
    right_points = np.column_stack([boundary_t, np.full_like(boundary_t, x[-1])])
    right_values = usol[-1, :]

    candidate_points = np.vstack([initial_points, left_points, right_points])
    candidate_values = np.concatenate([initial_values, left_values, right_values])

    _, unique_idx = np.unique(candidate_points, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)
    candidate_points = candidate_points[unique_idx]
    candidate_values = candidate_values[unique_idx]

    rng = np.random.default_rng(seed)
    train_idx = rng.choice(candidate_points.shape[0], size=n_u, replace=False)

    sampler = qmc.LatinHypercube(d=2, seed=seed + 1)
    unit_samples = sampler.random(n_f)
    lower = np.array([t.min(), x.min()], dtype=np.float64)
    upper = np.array([t.max(), x.max()], dtype=np.float64)
    collocation = qmc.scale(unit_samples, lower, upper)

    full_points = np.column_stack([tt.reshape(-1), xx.reshape(-1)])
    full_values = usol.reshape(-1)

    return {
        "train_points": candidate_points[train_idx],
        "train_values": candidate_values[train_idx],
        "collocation_points": collocation.astype(np.float64),
        "full_points": full_points.astype(np.float64),
        "full_values": full_values.astype(np.float64),
        "grid_x": x,
        "grid_t": t,
        "grid_usol": usol,
    }


def sample_burgers_ct_scattered_data(
    data: dict[str, np.ndarray],
    n_samples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    x = data["x"]
    t = data["t"]
    usol = data["usol"]

    xx, tt = np.meshgrid(x, t, indexing="ij")
    full_points = np.column_stack([tt.reshape(-1), xx.reshape(-1)]).astype(np.float64)
    full_values = usol.reshape(-1).astype(np.float64)

    rng = np.random.default_rng(seed)
    train_idx = rng.choice(full_points.shape[0], size=n_samples, replace=False)

    return {
        "train_points": full_points[train_idx],
        "train_values": full_values[train_idx],
        "full_points": full_points,
        "full_values": full_values,
        "grid_x": x,
        "grid_t": t,
        "grid_usol": usol,
    }


def add_relative_gaussian_noise(values: np.ndarray, noise_level: float, seed: int) -> np.ndarray:
    if noise_level <= 0.0:
        return np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    sigma = float(noise_level) * float(np.std(values))
    noise = sigma * rng.standard_normal(values.shape)
    return np.asarray(values, dtype=np.float64) + noise.astype(np.float64)


def _sample_dt_snapshots(
    data: dict[str, np.ndarray],
    t_n: float,
    t_np1: float,
    n_n: int,
    n_np1: int | None,
    seed: int,
) -> dict[str, np.ndarray | float]:
    x = data["x"]
    t = data["t"]
    usol = data["usol"]

    idx_n = int(np.argmin(np.abs(t - t_n)))
    idx_np1 = int(np.argmin(np.abs(t - t_np1)))
    actual_t_n = float(t[idx_n])
    actual_t_np1 = float(t[idx_np1])

    u_n = np.asarray(usol[:, idx_n], dtype=np.float64)
    u_np1 = np.asarray(usol[:, idx_np1], dtype=np.float64)

    rng = np.random.default_rng(seed)
    n_np1_value = n_n if n_np1 is None else n_np1
    idx_train_n = rng.choice(x.shape[0], size=n_n, replace=False)
    idx_train_np1 = rng.choice(x.shape[0], size=n_np1_value, replace=False)

    return {
        "t_n": actual_t_n,
        "t_np1": actual_t_np1,
        "x_full": np.asarray(x, dtype=np.float64),
        "u_n_full": u_n,
        "u_np1_full": u_np1,
        "x_n_train": np.asarray(x[idx_train_n], dtype=np.float64),
        "u_n_train": u_n[idx_train_n],
        "x_np1_train": np.asarray(x[idx_train_np1], dtype=np.float64),
        "u_np1_train": u_np1[idx_train_np1],
        "grid_x": np.asarray(x, dtype=np.float64),
        "grid_t": np.asarray(t, dtype=np.float64),
        "grid_usol": np.asarray(usol, dtype=np.float64),
    }


def sample_burgers_dt_snapshots(
    data: dict[str, np.ndarray],
    t_n: float,
    t_np1: float,
    n_n: int,
    n_np1: int | None,
    seed: int,
) -> dict[str, np.ndarray | float]:
    return _sample_dt_snapshots(
        data=data,
        t_n=t_n,
        t_np1=t_np1,
        n_n=n_n,
        n_np1=n_np1,
        seed=seed,
    )


def sample_kdv_dt_snapshots(
    data: dict[str, np.ndarray],
    t_n: float,
    t_np1: float,
    n_n: int,
    n_np1: int | None,
    seed: int,
) -> dict[str, np.ndarray | float]:
    return _sample_dt_snapshots(
        data=data,
        t_n=t_n,
        t_np1=t_np1,
        n_n=n_n,
        n_np1=n_np1,
        seed=seed,
    )


def sample_navier_stokes_training_data(
    data: dict[str, np.ndarray],
    n_train: int,
    seed: int,
    time_stride: int,
    representative_time: float,
    time_start_index: int | None = None,
    time_count: int | None = None,
) -> dict[str, np.ndarray | float | int]:
    x_star = np.asarray(data["x_star"], dtype=np.float64)
    u_star = np.asarray(data["u_star"], dtype=np.float64)
    p_star = np.asarray(data["p_star"], dtype=np.float64)
    t = np.asarray(data["t"], dtype=np.float64)

    start_idx = 0 if time_start_index is None else int(time_start_index)
    if start_idx < 0 or start_idx >= t.shape[0]:
        raise ValueError(f"time_start_index={start_idx} is outside the available range 0..{t.shape[0]-1}.")
    stop_idx = t.shape[0]
    if time_count is not None:
        stop_idx = min(start_idx + int(time_count), t.shape[0])
    time_indices = np.arange(start_idx, stop_idx, int(time_stride), dtype=np.int32)
    if time_indices.size == 0:
        raise ValueError(
            "The requested Navier-Stokes time window produced zero usable snapshots. "
            f"start={start_idx}, stop={stop_idx}, stride={time_stride}."
        )
    t_used = t[time_indices]
    n_space = x_star.shape[0]
    n_pool = n_space * t_used.shape[0]

    tiled_x = np.repeat(x_star[:, 0][:, None], t_used.shape[0], axis=1)
    tiled_y = np.repeat(x_star[:, 1][:, None], t_used.shape[0], axis=1)
    tiled_t = np.repeat(t_used[None, :], n_space, axis=0)
    full_points = np.column_stack(
        [
            tiled_t.reshape(-1),
            tiled_x.reshape(-1),
            tiled_y.reshape(-1),
        ]
    ).astype(np.float64)
    u_full = np.asarray(u_star[:, 0, :][:, time_indices], dtype=np.float64).reshape(-1)
    v_full = np.asarray(u_star[:, 1, :][:, time_indices], dtype=np.float64).reshape(-1)

    rng = np.random.default_rng(seed)
    train_idx = rng.choice(n_pool, size=n_train, replace=False)

    rep_idx = int(np.argmin(np.abs(t - representative_time)))
    representative_t = float(t[rep_idx])

    return {
        "train_points": full_points[train_idx],
        "train_u": u_full[train_idx],
        "train_v": v_full[train_idx],
        "train_indices": train_idx.astype(np.int64),
        "train_fraction": float(n_train / n_pool),
        "full_pool_size": int(n_pool),
        "time_indices": time_indices,
        "time_stride": int(time_stride),
        "time_start_index": int(time_indices[0]),
        "time_count": int(time_indices.shape[0]),
        "representative_time_index": rep_idx,
        "representative_time": representative_t,
        "spatial_points": x_star,
        "exact_u_slice": np.asarray(u_star[:, 0, rep_idx], dtype=np.float64),
        "exact_v_slice": np.asarray(u_star[:, 1, rep_idx], dtype=np.float64),
        "exact_p_slice": np.asarray(p_star[:, rep_idx], dtype=np.float64),
        "x_bounds": np.asarray([x_star[:, 0].min(), x_star[:, 0].max()], dtype=np.float64),
        "y_bounds": np.asarray([x_star[:, 1].min(), x_star[:, 1].max()], dtype=np.float64),
        "t_bounds": np.asarray([t_used.min(), t_used.max()], dtype=np.float64),
    }


def snapshot_slices(
    grid_t: np.ndarray,
    predicted_grid: np.ndarray,
    exact_grid: np.ndarray,
    snapshot_times: list[float],
) -> list[dict[str, np.ndarray | float]]:
    slices: list[dict[str, np.ndarray | float]] = []
    for target_t in snapshot_times:
        idx = int(np.argmin(np.abs(grid_t - target_t)))
        slices.append(
            {
                "time": float(grid_t[idx]),
                "predicted": predicted_grid[:, idx],
                "exact": exact_grid[:, idx],
            }
        )
    return slices
