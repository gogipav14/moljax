"""
JIT-compiled kernels for FFT operations.

This module provides optimized, JIT-compiled versions of core FFT computations
for maximum performance. These kernels avoid Python overhead and enable
GPU acceleration.

Key optimizations:
- @jax.jit decorators on pure numerical functions
- Static argument handling for array shapes
- Fused operations to minimize memory bandwidth
"""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

# =============================================================================
# φ-functions (JIT-compiled)
# =============================================================================
#
# phi_n(z) = (exp(z) - sum_{j<n} z^j/j!) / z^n, so phi_1 = (e^z - 1)/z,
# phi_2 = (e^z - 1 - z)/z^2 and phi_3 = (e^z - 1 - z - z^2/2)/z^3. The
# direct formula cancels the n leading terms of exp(z) and loses about n
# decades of relative accuracy per decade below |z| = 1: in float64 phi_3
# at |z| = 1e-2 is off by 3e-10 to 7e-10, and in float32 it is unusable
# below |z| = 0.1. Below a threshold the Taylor series
# sum_{j<16} z^j/(j+n)! is used instead. Sixteen terms give 4e-15 at
# |z| = 0.5 in float64 and 9e-8 at |z| = 2 in float32, both below the
# direct formula's error there, so the switch sits at |z| = 0.5 in double
# and |z| = 2 in single precision, chosen from the dtype's epsilon at
# trace time. The functions accept complex z (advection eigenvalues);
# fft_integrators imports them so there is a single implementation.
#
# Above the threshold, phi_2 and phi_3 use the recurrence
# phi_{n+1}(z) = (phi_n(z) - 1/n!) / z, which divides by z one time for each
# level. The equivalent quotient with z^2 or z^3 in the denominator
# overflows for a stiff mode: in float32, z^3 is infinite above
# |z| = 7e12 (phi_3 became 0) and z^2 above |z| = 1.8e19 (phi_3 became NaN
# and phi_2 became 0). The recurrence has the same rounding error as the
# quotient where the quotient is finite, and it stays correct while 1/|z|
# is a normal number.

_PHI_TAYLOR_TERMS = 16


def _phi_taylor(z: jnp.ndarray, n: int) -> jnp.ndarray:
    """sum_{j<16} z^j / (j+n)! by Horner's rule; coefficients are exact Python floats."""
    result = 1.0 / math.factorial(_PHI_TAYLOR_TERMS - 1 + n)
    for j in range(_PHI_TAYLOR_TERMS - 2, -1, -1):
        result = 1.0 / math.factorial(j + n) + z * result
    return result


def _phi_series_radius(z: jnp.ndarray) -> float:
    """|z| below which the series beats the direct formula: 0.5 in double, 2.0 in single."""
    return 0.5 if jnp.finfo(z.dtype).eps < 1e-10 else 2.0


@jax.jit
def phi1(z: jnp.ndarray) -> jnp.ndarray:
    """φ₁(z) = (exp(z) - 1) / z, series below the precision-dependent radius.

    jnp.where evaluates both branches and their gradients, so each branch's
    blow-up outside its own domain would otherwise produce a NaN cotangent
    even though jnp.where only selects the finite one: the direct branch's
    0/0 at z = 0, and the Taylor branch's Horner polynomial overflowing for
    large |z| (a degree-15 polynomial in float32 z = -1e4 overflows to -inf,
    and jnp.where's zero cotangent times inf is NaN). Both branches get a
    safe placeholder substituted into their own unused region first (the
    idiom already used for the Helmholtz denominators, e.g.
    fft_solvers.py:338).
    """
    small = jnp.abs(z) < _phi_series_radius(z)
    safe_z = jnp.where(small, 1.0, z)
    direct = (jnp.exp(safe_z) - 1.0) / safe_z
    safe_z_series = jnp.where(small, z, 0.0)
    return jnp.where(small, _phi_taylor(safe_z_series, 1), direct)


@jax.jit
def phi2(z: jnp.ndarray) -> jnp.ndarray:
    """φ₂(z) = (exp(z) - 1 - z) / z², series below the precision-dependent radius.

    See phi1 for why each branch uses a safe placeholder for z, and the
    note above phi1 for why the direct branch is the recurrence.
    """
    small = jnp.abs(z) < _phi_series_radius(z)
    safe_z = jnp.where(small, 1.0, z)
    direct = ((jnp.exp(safe_z) - 1.0) / safe_z - 1.0) / safe_z
    safe_z_series = jnp.where(small, z, 0.0)
    return jnp.where(small, _phi_taylor(safe_z_series, 2), direct)


@jax.jit
def phi3(z: jnp.ndarray) -> jnp.ndarray:
    """φ₃(z) = (exp(z) - 1 - z - z²/2) / z³, series below the precision-dependent radius.

    See phi1 for why each branch uses a safe placeholder for z, and the
    note above phi1 for why the direct branch is the recurrence.
    """
    small = jnp.abs(z) < _phi_series_radius(z)
    safe_z = jnp.where(small, 1.0, z)
    direct = (((jnp.exp(safe_z) - 1.0) / safe_z - 1.0) / safe_z - 0.5) / safe_z
    safe_z_series = jnp.where(small, z, 0.0)
    return jnp.where(small, _phi_taylor(safe_z_series, 3), direct)


# =============================================================================
# ETD Step Kernels (JIT-compiled)
# =============================================================================

@jax.jit
def etd1_kernel_1d(
    u: jnp.ndarray,
    N: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """JIT-compiled ETD1 kernel for 1D fields.

    Computes: u_new = ifft(exp(dt*λ) * fft(u) + dt * φ₁(dt*λ) * fft(N))

    Args:
        u: Current field values
        N: Nonlinear term values
        eigenvalues: FFT eigenvalues λ(k)
        dt: Time step

    Returns:
        Updated field values
    """
    z = dt * eigenvalues
    exp_z = jnp.exp(z)
    phi1_z = phi1(z)

    u_hat = jnp.fft.fft(u)
    N_hat = jnp.fft.fft(N)

    u_new_hat = exp_z * u_hat + dt * phi1_z * N_hat
    return jnp.real(jnp.fft.ifft(u_new_hat))


@jax.jit
def etd1_kernel_2d(
    u: jnp.ndarray,
    N: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """JIT-compiled ETD1 kernel for 2D fields (full fft2)."""
    z = dt * eigenvalues
    exp_z = jnp.exp(z)
    phi1_z = phi1(z)

    u_hat = jnp.fft.fft2(u)
    N_hat = jnp.fft.fft2(N)

    u_new_hat = exp_z * u_hat + dt * phi1_z * N_hat
    return jnp.real(jnp.fft.ifft2(u_new_hat))


@jax.jit
def etd1_kernel_2d_rfft(
    u: jnp.ndarray,
    N: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """JIT-compiled ETD1 kernel for 2D fields using rfft2 (real fields)."""
    ny, nx = u.shape
    z = dt * eigenvalues
    exp_z = jnp.exp(z)
    phi1_z = phi1(z)

    u_hat = jnp.fft.rfft2(u)
    N_hat = jnp.fft.rfft2(N)

    u_new_hat = exp_z * u_hat + dt * phi1_z * N_hat
    return jnp.fft.irfft2(u_new_hat, s=(ny, nx))


@jax.jit
def etd2_kernel_1d(
    u: jnp.ndarray,
    N_curr: jnp.ndarray,
    N_prev: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """JIT-compiled ETD2 kernel for 1D fields.

    ETD2 formula:
        u_{n+1} = exp(dt*L)*u_n + φ₁(dt*L)*dt*N_n + φ₂(dt*L)*dt*(N_n - N_{n-1})
    """
    z = dt * eigenvalues
    exp_z = jnp.exp(z)
    phi1_z = phi1(z)
    phi2_z = phi2(z)

    u_hat = jnp.fft.fft(u)
    N_curr_hat = jnp.fft.fft(N_curr)
    N_prev_hat = jnp.fft.fft(N_prev)

    u_new_hat = (exp_z * u_hat +
                 dt * phi1_z * N_curr_hat +
                 dt * phi2_z * (N_curr_hat - N_prev_hat))
    return jnp.real(jnp.fft.ifft(u_new_hat))


@jax.jit
def etdrk4_kernel_1d(
    u: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float,
    N_func_vals: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
) -> jnp.ndarray:
    """JIT-compiled ETDRK4 kernel for 1D fields.

    Cox-Matthews 4th order scheme. N_func_vals contains (N_a, N_b, N_c, N_d)
    evaluated at the four stages.
    """
    N_a, N_b, N_c, N_d = N_func_vals
    z = dt * eigenvalues

    exp_z = jnp.exp(z)

    phi1_z = phi1(z)
    phi2_z = phi2(z)
    phi3_z = phi3(z)

    # Coefficients
    b1 = phi1_z - 3*phi2_z + 4*phi3_z
    b2 = 2*phi2_z - 4*phi3_z
    b3 = 2*phi2_z - 4*phi3_z
    b4 = -phi2_z + 4*phi3_z

    u_hat = jnp.fft.fft(u)
    N_a_hat = jnp.fft.fft(N_a)
    N_b_hat = jnp.fft.fft(N_b)
    N_c_hat = jnp.fft.fft(N_c)
    N_d_hat = jnp.fft.fft(N_d)

    u_new_hat = (exp_z * u_hat +
                 dt * (b1 * N_a_hat + b2 * N_b_hat + b3 * N_c_hat + b4 * N_d_hat))
    return jnp.real(jnp.fft.ifft(u_new_hat))


# =============================================================================
# FFT Solve Kernels (JIT-compiled)
# =============================================================================

@jax.jit
def helmholtz_solve_1d(
    rhs: jnp.ndarray,
    laplacian_symbol: jnp.ndarray,
    dt: float,
    D: float,
) -> jnp.ndarray:
    """JIT-compiled Helmholtz solve: (I - dt*D*Δ)u = rhs."""
    rhs_hat = jnp.fft.fft(rhs)
    denom = 1.0 - dt * D * laplacian_symbol
    u_hat = rhs_hat / denom
    return jnp.real(jnp.fft.ifft(u_hat))


@jax.jit
def helmholtz_solve_2d(
    rhs: jnp.ndarray,
    laplacian_symbol: jnp.ndarray,
    dt: float,
    D: float,
) -> jnp.ndarray:
    """JIT-compiled 2D Helmholtz solve."""
    rhs_hat = jnp.fft.fft2(rhs)
    denom = 1.0 - dt * D * laplacian_symbol
    u_hat = rhs_hat / denom
    return jnp.real(jnp.fft.ifft2(u_hat))


@jax.jit
def helmholtz_solve_2d_rfft(
    rhs: jnp.ndarray,
    laplacian_symbol: jnp.ndarray,
    dt: float,
    D: float,
) -> jnp.ndarray:
    """JIT-compiled 2D Helmholtz solve using rfft2 (real fields)."""
    ny, nx = rhs.shape
    rhs_hat = jnp.fft.rfft2(rhs)
    denom = 1.0 - dt * D * laplacian_symbol
    u_hat = rhs_hat / denom
    return jnp.fft.irfft2(u_hat, s=(ny, nx))


@jax.jit
def advdiff_solve_1d(
    rhs: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """JIT-compiled advection-diffusion solve with complex eigenvalues."""
    rhs_hat = jnp.fft.fft(rhs)
    denom = 1.0 - dt * eigenvalues
    denom = jnp.where(jnp.abs(denom) < 1e-14, 1e-14, denom)
    u_hat = rhs_hat / denom
    return jnp.real(jnp.fft.ifft(u_hat))


# =============================================================================
# Batched Operations (JIT-compiled)
# =============================================================================

@jax.jit
def batched_fft_solve_1d(
    rhs_stack: jnp.ndarray,
    laplacian_symbol: jnp.ndarray,
    dt: float,
    D: float,
) -> jnp.ndarray:
    """JIT-compiled batched Helmholtz solve for multiple fields.

    Args:
        rhs_stack: Shape (n_fields, nx) - stacked RHS arrays
        laplacian_symbol: Shape (nx,) - shared laplacian symbol
        dt: Time step
        D: Diffusion coefficient

    Returns:
        Solution stack of shape (n_fields, nx)
    """
    rhs_hat = jnp.fft.fft(rhs_stack, axis=-1)
    denom = 1.0 - dt * D * laplacian_symbol
    u_hat = rhs_hat / denom
    return jnp.real(jnp.fft.ifft(u_hat, axis=-1))


@jax.jit
def batched_exp_matvec_1d(
    u_stack: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """JIT-compiled batched exp(dt*L)*u for multiple fields."""
    u_hat = jnp.fft.fft(u_stack, axis=-1)
    exp_lam = jnp.exp(dt * eigenvalues)
    result_hat = exp_lam * u_hat
    return jnp.real(jnp.fft.ifft(result_hat, axis=-1))


# =============================================================================
# Integration Loop (JIT-compiled with lax.fori_loop)
# =============================================================================

def make_etd1_integrator(eigenvalues: jnp.ndarray, nonlinear_fn):
    """Create a JIT-compiled ETD1 integrator for a specific problem.

    Args:
        eigenvalues: FFT eigenvalues (fixed for this integrator)
        nonlinear_fn: Function u -> N(u) (must be JIT-compatible)

    Returns:
        JIT-compiled function (u0, t0, dt, n_steps) -> (u_final, t_final)
    """
    @partial(jax.jit, static_argnums=(3,))
    def integrate(u0: jnp.ndarray, t0: float, dt: float, n_steps: int):
        """Run n_steps of ETD1."""
        init = (u0, t0, dt)
        (u_final, t_final, _), _ = lax.scan(
            lambda carry, _: (
                (etd1_kernel_1d(carry[0], nonlinear_fn(carry[0]), eigenvalues, dt),
                 carry[1] + dt, dt),
                None
            ),
            init,
            None,
            length=n_steps
        )
        return u_final, t_final

    return integrate


# =============================================================================
# Benchmark Utilities
# =============================================================================

def benchmark_jit_speedup(
    u: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float = 0.01,
    n_iterations: int = 100,
) -> dict:
    """Benchmark JIT vs non-JIT performance.

    Returns timing comparison for various operations.
    """
    import time

    # Warmup JIT compilation
    _ = helmholtz_solve_1d(u, eigenvalues.real, dt, 0.01)
    _ = etd1_kernel_1d(u, u, eigenvalues, dt)

    results = {}

    # Benchmark Helmholtz solve
    t0 = time.perf_counter()
    for _ in range(n_iterations):
        _ = helmholtz_solve_1d(u, eigenvalues.real, dt, 0.01)
    jax.block_until_ready(_)
    results['helmholtz_jit_ms'] = (time.perf_counter() - t0) / n_iterations * 1000

    # Benchmark ETD1 kernel
    t0 = time.perf_counter()
    for _ in range(n_iterations):
        _ = etd1_kernel_1d(u, u, eigenvalues, dt)
    jax.block_until_ready(_)
    results['etd1_jit_ms'] = (time.perf_counter() - t0) / n_iterations * 1000

    # Benchmark batched solve
    u_stack = jnp.stack([u, u, u, u], axis=0)
    t0 = time.perf_counter()
    for _ in range(n_iterations):
        _ = batched_fft_solve_1d(u_stack, eigenvalues.real, dt, 0.01)
    jax.block_until_ready(_)
    results['batched_solve_jit_ms'] = (time.perf_counter() - t0) / n_iterations * 1000

    return results


# =============================================================================
# Batched Operations with vmap (Multi-field PDEs)
# =============================================================================

@jax.jit
def batched_etd1_kernel_1d(
    u_stack: jnp.ndarray,
    N_stack: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """Batched ETD1 kernel for multiple fields sharing the same linear operator.

    Args:
        u_stack: Shape (n_fields, nx) - stacked field values
        N_stack: Shape (n_fields, nx) - stacked nonlinear terms
        eigenvalues: Shape (nx,) - shared eigenvalues
        dt: Time step

    Returns:
        Updated field stack of shape (n_fields, nx)
    """
    z = dt * eigenvalues
    exp_z = jnp.exp(z)
    phi1_z = phi1(z)

    # Batched FFT along last axis
    u_hat = jnp.fft.fft(u_stack, axis=-1)
    N_hat = jnp.fft.fft(N_stack, axis=-1)

    # Broadcasting: eigenvalues (nx,) broadcasts with (n_fields, nx)
    u_new_hat = exp_z * u_hat + dt * phi1_z * N_hat
    return jnp.real(jnp.fft.ifft(u_new_hat, axis=-1))


@jax.jit
def batched_etd2_kernel_1d(
    u_stack: jnp.ndarray,
    N_curr_stack: jnp.ndarray,
    N_prev_stack: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """Batched ETD2 kernel for multiple fields.

    Args:
        u_stack: Shape (n_fields, nx)
        N_curr_stack: Shape (n_fields, nx) - current nonlinear terms
        N_prev_stack: Shape (n_fields, nx) - previous nonlinear terms
        eigenvalues: Shape (nx,)
        dt: Time step

    Returns:
        Updated field stack of shape (n_fields, nx)
    """
    z = dt * eigenvalues
    exp_z = jnp.exp(z)
    phi1_z = phi1(z)
    phi2_z = phi2(z)

    u_hat = jnp.fft.fft(u_stack, axis=-1)
    N_curr_hat = jnp.fft.fft(N_curr_stack, axis=-1)
    N_prev_hat = jnp.fft.fft(N_prev_stack, axis=-1)

    u_new_hat = (exp_z * u_hat +
                 dt * phi1_z * N_curr_hat +
                 dt * phi2_z * (N_curr_hat - N_prev_hat))
    return jnp.real(jnp.fft.ifft(u_new_hat, axis=-1))


def _make_batched_etd1_step(eigenvalues: jnp.ndarray, n_fields: int):
    """Create a vmap-based ETD1 step for n_fields.

    Returns a JIT-compiled function that steps n_fields simultaneously,
    each with potentially different nonlinear terms.
    """
    # Single-field ETD1 step (without @jax.jit to allow vmap)
    def single_etd1(u, N):
        z = 0.01 * eigenvalues  # dt fixed for closure
        exp_z = jnp.exp(z)
        phi1_z = phi1(z)
        u_hat = jnp.fft.fft(u)
        N_hat = jnp.fft.fft(N)
        u_new_hat = exp_z * u_hat + 0.01 * phi1_z * N_hat
        return jnp.real(jnp.fft.ifft(u_new_hat))

    # vmap over batch dimension
    batched_step = jax.vmap(single_etd1, in_axes=(0, 0))

    return jax.jit(batched_step)


@jax.jit
def multi_operator_etd1_1d(
    u_stack: jnp.ndarray,
    N_stack: jnp.ndarray,
    eigenvalues_stack: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """ETD1 for multiple fields with different operators.

    Unlike batched_etd1_kernel_1d, this handles the case where each field
    has its own linear operator (e.g., different diffusion coefficients).

    Args:
        u_stack: Shape (n_fields, nx)
        N_stack: Shape (n_fields, nx)
        eigenvalues_stack: Shape (n_fields, nx) - each field has own eigenvalues
        dt: Time step

    Returns:
        Updated field stack
    """
    z = dt * eigenvalues_stack  # (n_fields, nx)
    exp_z = jnp.exp(z)
    phi1_z = phi1(z)

    u_hat = jnp.fft.fft(u_stack, axis=-1)
    N_hat = jnp.fft.fft(N_stack, axis=-1)

    u_new_hat = exp_z * u_hat + dt * phi1_z * N_hat
    return jnp.real(jnp.fft.ifft(u_new_hat, axis=-1))


# =============================================================================
# 2D Batched Operations
# =============================================================================

@jax.jit
def batched_etd1_kernel_2d(
    u_stack: jnp.ndarray,
    N_stack: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """Batched 2D ETD1 kernel for multiple fields.

    Args:
        u_stack: Shape (n_fields, ny, nx)
        N_stack: Shape (n_fields, ny, nx)
        eigenvalues: Shape (ny, nx) - shared 2D eigenvalues
        dt: Time step

    Returns:
        Updated field stack of shape (n_fields, ny, nx)
    """
    z = dt * eigenvalues
    exp_z = jnp.exp(z)
    phi1_z = phi1(z)

    # Batched 2D FFT over last two axes
    u_hat = jnp.fft.fft2(u_stack, axes=(-2, -1))
    N_hat = jnp.fft.fft2(N_stack, axes=(-2, -1))

    u_new_hat = exp_z * u_hat + dt * phi1_z * N_hat
    return jnp.real(jnp.fft.ifft2(u_new_hat, axes=(-2, -1)))


@jax.jit
def batched_etd1_kernel_2d_rfft(
    u_stack: jnp.ndarray,
    N_stack: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """Batched 2D ETD1 kernel using rfft2 (real fields).

    Args:
        u_stack: Shape (n_fields, ny, nx)
        N_stack: Shape (n_fields, ny, nx)
        eigenvalues: Shape (ny, nx//2+1) - rfft eigenvalues
        dt: Time step

    Returns:
        Updated field stack of shape (n_fields, ny, nx)
    """
    spatial_shape = u_stack.shape[-2:]
    z = dt * eigenvalues
    exp_z = jnp.exp(z)
    phi1_z = phi1(z)

    u_hat = jnp.fft.rfft2(u_stack, axes=(-2, -1))
    N_hat = jnp.fft.rfft2(N_stack, axes=(-2, -1))

    u_new_hat = exp_z * u_hat + dt * phi1_z * N_hat
    return jnp.fft.irfft2(u_new_hat, s=spatial_shape, axes=(-2, -1))


@jax.jit
def batched_helmholtz_solve_2d(
    rhs_stack: jnp.ndarray,
    laplacian_symbol: jnp.ndarray,
    dt: float,
    D: float,
) -> jnp.ndarray:
    """Batched 2D Helmholtz solve for multiple fields.

    Args:
        rhs_stack: Shape (n_fields, ny, nx)
        laplacian_symbol: Shape (ny, nx)
        dt: Time step
        D: Diffusion coefficient

    Returns:
        Solution stack of shape (n_fields, ny, nx)
    """
    rhs_hat = jnp.fft.fft2(rhs_stack, axes=(-2, -1))
    denom = 1.0 - dt * D * laplacian_symbol
    u_hat = rhs_hat / denom
    return jnp.real(jnp.fft.ifft2(u_hat, axes=(-2, -1)))


@jax.jit
def batched_helmholtz_solve_2d_rfft(
    rhs_stack: jnp.ndarray,
    laplacian_symbol: jnp.ndarray,
    dt: float,
    D: float,
) -> jnp.ndarray:
    """Batched 2D Helmholtz solve using rfft2 (real fields).

    Args:
        rhs_stack: Shape (n_fields, ny, nx)
        laplacian_symbol: Shape (ny, nx//2+1) - rfft laplacian symbol
        dt: Time step
        D: Diffusion coefficient

    Returns:
        Solution stack of shape (n_fields, ny, nx)
    """
    spatial_shape = rhs_stack.shape[-2:]
    rhs_hat = jnp.fft.rfft2(rhs_stack, axes=(-2, -1))
    denom = 1.0 - dt * D * laplacian_symbol
    u_hat = rhs_hat / denom
    return jnp.fft.irfft2(u_hat, s=spatial_shape, axes=(-2, -1))


# =============================================================================
# Batched Operations Benchmark
# =============================================================================

def benchmark_batched_scaling(
    nx: int = 256,
    n_fields_list: list = None,
    n_iterations: int = 50,
) -> dict:
    """Benchmark batched operations scaling with number of fields.

    Args:
        nx: Grid size
        n_fields_list: List of number of fields to test
        n_iterations: Number of timed iterations

    Returns:
        Dictionary with timing results
    """
    import time

    if n_fields_list is None:
        n_fields_list = [1, 2, 4, 8, 16, 32]

    dx = 1.0 / nx
    D = 0.01
    dt = 0.01

    # Create eigenvalues
    k = jnp.fft.fftfreq(nx, d=dx) * 2 * jnp.pi
    lap_sym = -k**2
    eigenvalues = D * lap_sym

    x = jnp.linspace(0, 1, nx, endpoint=False)
    u_base = jnp.sin(2 * jnp.pi * x)
    N_base = 0.1 * u_base**2

    results = {
        'nx': nx,
        'n_fields': n_fields_list,
        'shared_op_ms': [],
        'multi_op_ms': [],
        'sequential_ms': [],
    }

    for n_fields in n_fields_list:
        # Setup stacks
        u_stack = jnp.stack([u_base] * n_fields, axis=0)
        N_stack = jnp.stack([N_base] * n_fields, axis=0)
        eig_stack = jnp.stack([eigenvalues] * n_fields, axis=0)

        # Warmup
        _ = batched_etd1_kernel_1d(u_stack, N_stack, eigenvalues, dt)
        _ = multi_operator_etd1_1d(u_stack, N_stack, eig_stack, dt)
        jax.block_until_ready(_)

        # Shared operator (batched)
        t0 = time.perf_counter()
        for _ in range(n_iterations):
            result = batched_etd1_kernel_1d(u_stack, N_stack, eigenvalues, dt)
        jax.block_until_ready(result)
        results['shared_op_ms'].append((time.perf_counter() - t0) / n_iterations * 1000)

        # Multiple operators
        t0 = time.perf_counter()
        for _ in range(n_iterations):
            result = multi_operator_etd1_1d(u_stack, N_stack, eig_stack, dt)
        jax.block_until_ready(result)
        results['multi_op_ms'].append((time.perf_counter() - t0) / n_iterations * 1000)

        # Sequential (for comparison)
        t0 = time.perf_counter()
        for _ in range(n_iterations):
            outputs = []
            for i in range(n_fields):
                out = etd1_kernel_1d(u_stack[i], N_stack[i], eigenvalues, dt)
                outputs.append(out)
            result = jnp.stack(outputs, axis=0)
        jax.block_until_ready(result)
        results['sequential_ms'].append((time.perf_counter() - t0) / n_iterations * 1000)

    return results


def print_batched_scaling_report(results: dict):
    """Print formatted report of batched scaling benchmark."""
    print("\n" + "=" * 70)
    print("Batched Operations Scaling Report")
    print("=" * 70)
    print(f"Grid size: {results['nx']}")
    print()
    print(f"{'Fields':>8} | {'Shared Op':>12} | {'Multi Op':>12} | {'Sequential':>12} | {'Speedup':>8}")
    print("-" * 70)

    for i, n in enumerate(results['n_fields']):
        shared = results['shared_op_ms'][i]
        multi = results['multi_op_ms'][i]
        seq = results['sequential_ms'][i]
        speedup = seq / shared if shared > 0 else 0

        print(f"{n:>8} | {shared:>12.4f} | {multi:>12.4f} | {seq:>12.4f} | {speedup:>8.1f}x")

    print("-" * 70)
    print("Shared Op: All fields share same linear operator (most efficient)")
    print("Multi Op:  Each field has different linear operator")
    print("Sequential: Loop over fields (baseline)")
    print("Speedup: Sequential / Shared Op")
