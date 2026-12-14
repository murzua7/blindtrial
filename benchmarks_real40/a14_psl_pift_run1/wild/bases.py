from __future__ import annotations

import jax.numpy as jnp


def fourier_series_1d(x: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
    """Real-valued Fourier series with one constant term and paired cos/sin modes."""
    x = jnp.asarray(x)
    theta = jnp.asarray(theta)
    num_harmonics = (theta.shape[0] - 1) // 2
    constant = theta[0]
    cos_coeffs = theta[1 : 1 + num_harmonics]
    sin_coeffs = theta[1 + num_harmonics :]
    if num_harmonics == 0:
        return jnp.broadcast_to(constant, x.shape)
    freqs = jnp.arange(1, num_harmonics + 1, dtype=x.dtype)
    angles = 2.0 * jnp.pi * x[..., None] * freqs
    cos_part = jnp.sum(jnp.cos(angles) * cos_coeffs, axis=-1)
    sin_part = jnp.sum(jnp.sin(angles) * sin_coeffs, axis=-1)
    return constant + cos_part + sin_part


def fourier_series_1d_derivative(x: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
    x = jnp.asarray(x)
    theta = jnp.asarray(theta)
    num_harmonics = (theta.shape[0] - 1) // 2
    if num_harmonics == 0:
        return jnp.zeros_like(x)
    cos_coeffs = theta[1 : 1 + num_harmonics]
    sin_coeffs = theta[1 + num_harmonics :]
    freqs = jnp.arange(1, num_harmonics + 1, dtype=x.dtype)
    angles = 2.0 * jnp.pi * x[..., None] * freqs
    frequency_scale = 2.0 * jnp.pi * freqs
    cos_grad = -jnp.sin(angles) * frequency_scale * cos_coeffs
    sin_grad = jnp.cos(angles) * frequency_scale * sin_coeffs
    return jnp.sum(cos_grad + sin_grad, axis=-1)


def boundary_satisfied_field_1d(
    x: jnp.ndarray,
    theta: jnp.ndarray,
    boundary_left: float,
    boundary_right: float,
) -> jnp.ndarray:
    x = jnp.asarray(x)
    psi = fourier_series_1d(x, theta)
    return (1.0 - x) * boundary_left + x * boundary_right + (1.0 - x) * x * psi


def boundary_satisfied_field_1d_derivative(
    x: jnp.ndarray,
    theta: jnp.ndarray,
    boundary_left: float,
    boundary_right: float,
) -> jnp.ndarray:
    x = jnp.asarray(x)
    psi = fourier_series_1d(x, theta)
    psi_prime = fourier_series_1d_derivative(x, theta)
    return (boundary_right - boundary_left) + (1.0 - 2.0 * x) * psi + (1.0 - x) * x * psi_prime


def real_fourier_product_terms_2d(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """Return the 3 x 3 real Fourier product basis on [-1, 1]^2 in row-major order."""
    x = jnp.asarray(x)
    y = jnp.asarray(y)
    basis_x = (
        jnp.ones_like(x),
        jnp.cos(jnp.pi * x),
        jnp.sin(jnp.pi * x),
    )
    basis_y = (
        jnp.ones_like(y),
        jnp.cos(jnp.pi * y),
        jnp.sin(jnp.pi * y),
    )
    return jnp.stack(
        [basis_x[ix] * basis_y[iy] for ix in range(3) for iy in range(3)],
        axis=0,
    )


def real_fourier_product_terms_2d_with_gradients(
    x: jnp.ndarray,
    y: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    x = jnp.asarray(x)
    y = jnp.asarray(y)
    basis_x = (
        jnp.ones_like(x),
        jnp.cos(jnp.pi * x),
        jnp.sin(jnp.pi * x),
    )
    basis_y = (
        jnp.ones_like(y),
        jnp.cos(jnp.pi * y),
        jnp.sin(jnp.pi * y),
    )
    basis_x_grad = (
        jnp.zeros_like(x),
        -jnp.pi * jnp.sin(jnp.pi * x),
        jnp.pi * jnp.cos(jnp.pi * x),
    )
    basis_y_grad = (
        jnp.zeros_like(y),
        -jnp.pi * jnp.sin(jnp.pi * y),
        jnp.pi * jnp.cos(jnp.pi * y),
    )
    terms = []
    terms_dx = []
    terms_dy = []
    for ix in range(3):
        for iy in range(3):
            terms.append(basis_x[ix] * basis_y[iy])
            terms_dx.append(basis_x_grad[ix] * basis_y[iy])
            terms_dy.append(basis_x[ix] * basis_y_grad[iy])
    return jnp.stack(terms, axis=0), jnp.stack(terms_dx, axis=0), jnp.stack(terms_dy, axis=0)
