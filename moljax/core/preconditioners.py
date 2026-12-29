"""
Preconditioners for Newton-Krylov solver in MOL-JAX.

This module provides preconditioners for the implicit time stepping:
- IdentityPreconditioner: No preconditioning (baseline)
- BlockJacobiPreconditioner: Per-field diagonal scaling
- DiffusionPreconditioner: Approximate (I - dt*D*Laplacian)^-1 via Jacobi
- FFTDiffusionPreconditioner: Exact (I - dt*D*Laplacian)^-1 via FFT for periodic

Design decisions:
- Preconditioners operate on StateDict (multi-field PyTree)
- Apply method takes (residual, context) and returns preconditioned residual
- Context contains grid, dt, params needed for preconditioning
- All operations are JIT-compatible with static iteration counts
- FFT preconditioner requires periodic BCs and precomputed FFT cache
"""

from dataclasses import dataclass
from typing import Any, Protocol

import jax.numpy as jnp
from jax import lax

from moljax.core.grid import Grid1D, GridType
from moljax.core.operators import laplacian_1d, laplacian_2d
from moljax.core.state import StateDict


class PrecondContext:
    """
    Context passed to a preconditioner's apply method, and to prepare.

    newton_krylov_solve also sets state, the Newton start value x0, so that
    a preconditioner can linearize a reaction there.
    """

    def __init__(
        self,
        grid: GridType,
        dt: float,
        params: dict[str, Any],
        **kwargs
    ):
        self.grid = grid
        self.dt = dt
        self.params = params
        for k, v in kwargs.items():
            setattr(self, k, v)


class Preconditioner(Protocol):
    """
    Protocol for preconditioners.

    A preconditioner can also have a method prepare(context). If it does,
    newton_krylov_solve calls it once per solve, outside the Krylov loop, and
    uses the apply method of the object that it returns. Work that depends on
    the state or on the step, and not on the residual, belongs there.
    """
    name: str

    def apply(self, r: StateDict, context: PrecondContext) -> StateDict:
        """Apply M^-1 to residual r."""
        ...


@dataclass(frozen=True)
class IdentityPreconditioner:
    """
    Identity preconditioner (no preconditioning).

    M^-1 = I, so apply just returns the input unchanged.
    """
    name: str = "identity"

    def apply(self, r: StateDict, context: PrecondContext) -> StateDict:
        """Return residual unchanged."""
        return r


@dataclass(frozen=True)
class BlockJacobiPreconditioner:
    """
    Block Jacobi preconditioner.

    Applies diagonal scaling to each field independently.
    The scaling factors are derived from the dominant term in the Jacobian.

    For diffusion-dominated problems: scale ~ 1 / (1 + dt * D / dx^2)
    For advection-dominated problems: scale ~ 1 / (1 + dt * v / dx)

    Attributes:
        diffusion_keys: Dict mapping field name to diffusion coeff param key
        advection_keys: Dict mapping field name to velocity param key
    """
    name: str = "block_jacobi"
    diffusion_keys: dict[str, str] = None
    advection_keys: dict[str, str] = None

    def apply(self, r: StateDict, context: PrecondContext) -> StateDict:
        """Apply block Jacobi scaling to each field."""
        grid = context.grid
        dt = context.dt
        params = context.params

        dx2 = grid.min_dx2
        dx = grid.min_dx

        result = {}
        for name, r_field in r.items():
            scale = 1.0

            # Diffusion contribution
            if self.diffusion_keys is not None and name in self.diffusion_keys:
                D_key = self.diffusion_keys[name]
                D = params.get(D_key, 0.0)
                # Jacobian diagonal: 1 - dt * D * (-4/dx^2) for 2D Laplacian
                scale += dt * D * 4.0 / dx2

            # Advection contribution
            if self.advection_keys is not None and name in self.advection_keys:
                v_key = self.advection_keys[name]
                v = params.get(v_key, 0.0)
                v_abs = jnp.abs(v) if jnp.ndim(v) == 0 else jnp.max(jnp.abs(v))
                scale += dt * v_abs / dx

            # Apply scaling
            result[name] = r_field / scale

        return result


@dataclass(frozen=True)
class DiffusionPreconditioner:
    """
    Diffusion-based preconditioner.

    Approximately inverts (I - dt * D * Laplacian) for each diffusive field
    using a fixed number of weighted Jacobi iterations.

    For periodic BCs, this could use FFT (implemented in Step 2).
    For non-periodic BCs, uses iterative weighted Jacobi.

    Attributes:
        field_diffusivities: Dict mapping field name to diffusion param key
        n_iterations: Number of Jacobi iterations (default 5)
        omega: Relaxation parameter (default 2/3 for 2D Jacobi)
    """
    name: str = "diffusion"
    field_diffusivities: dict[str, str] = None
    n_iterations: int = 5
    omega: float = 0.6667

    def apply(self, r: StateDict, context: PrecondContext) -> StateDict:
        """Apply approximate diffusion inverse to each field."""
        grid = context.grid
        dt = context.dt
        params = context.params

        result = {}
        for name, r_field in r.items():
            if self.field_diffusivities is not None and name in self.field_diffusivities:
                D_key = self.field_diffusivities[name]
                D = params.get(D_key, 0.0)

                if D > 1e-14:
                    # Apply weighted Jacobi iterations to approximately solve
                    # (I - dt*D*Laplacian) * x = r
                    x = self._jacobi_solve(r_field, grid, dt, D)
                    result[name] = x
                else:
                    result[name] = r_field
            else:
                result[name] = r_field

        return result

    def _jacobi_solve(
        self,
        rhs: jnp.ndarray,
        grid: GridType,
        dt: float,
        D: float
    ) -> jnp.ndarray:
        """
        Weighted Jacobi iterations for A x = rhs, A = I - dt*D*Laplacian.

        Splitting A = M - N with M = diag(A) (the Jacobi splitting), the
        damped update is:
            x_new = x + omega * M^-1 * (rhs - A @ x)
                  = x + omega * (rhs - x + dt*D*Laplacian(x)) / diag

        where diag = 1 + dt*D*(4/dx^2) for 2D (stencil diagonal), i.e. the
        1 from A's identity term plus dt*D times the Laplacian stencil's
        own (negative) diagonal entry -4/dx^2 (2D) or -2/dx^2 (1D),
        negated. Using the full Laplacian(x) (rather than just its
        off-diagonal neighbors) in the numerator is correct here because
        the "- x" term already cancels the diagonal contribution
        Laplacian(x) contributes through x's own entry; the previous
        formula (1-omega)*x + omega*(rhs + dt*D*Laplacian(x))/diag dropped
        that "-x" term and instead scaled x by (1-omega) outright, which
        double-counts the diagonal: it divides by diag (which already
        includes the Laplacian's diagonal) while never subtracting x's own
        contribution to Laplacian(x) from the numerator, so a converged
        constant field is not a fixed point.
        """
        if isinstance(grid, Grid1D):
            diag = 1.0 + dt * D * 2.0 / grid.dx ** 2
            def lap_fn(x):
                return laplacian_1d(x, grid)
        else:
            diag = 1.0 + dt * D * (2.0 / grid.dx ** 2 + 2.0 / grid.dy ** 2)
            def lap_fn(x):
                return laplacian_2d(x, grid)

        def iteration(x, _):
            # x_new = x + omega * (rhs - x + dt*D*Laplacian(x)) / diag
            lap_x = lap_fn(x)
            residual = rhs - x + dt * D * lap_x
            x_new = x + self.omega * residual / diag
            return x_new, None

        # Initial guess is rhs (corresponds to M=I)
        x0 = rhs
        x_final, _ = lax.scan(iteration, x0, None, length=self.n_iterations)

        return x_final


@dataclass(frozen=True)
class FFTDiffusionPreconditioner:
    """
    FFT-based exact diffusion preconditioner for periodic domains.

    Exactly inverts (I - dt * D * Laplacian) for each diffusive field
    using FFT. This is the optimal preconditioner for diffusion-dominated
    problems with periodic boundary conditions.

    Attributes:
        field_diffusivity_keys: Dict mapping field name to diffusivity param key
        fft_cache: Precomputed FFT cache (laplacian symbol)
        fallback: Optional fallback preconditioner for non-FFT compatible fields
    """
    name: str = "fft_diffusion"
    field_diffusivity_keys: dict[str, str] = None
    fft_cache: Any = None  # FFTCache1D or FFTCache2D
    fallback: Any | None = None  # Fallback preconditioner

    def apply(self, r: StateDict, context: PrecondContext) -> StateDict:
        """
        Apply FFT-based diffusion inverse to each field.

        For each field with diffusivity > 0, exactly solves:
        (I - dt*D*Laplacian) * x = r

        Args:
            r: Residual StateDict
            context: Context with grid, dt, params

        Returns:
            Preconditioned residual
        """
        from moljax.core.fft_solvers import solve_helmholtz

        grid = context.grid
        dt = context.dt
        params = context.params

        if self.fft_cache is None:
            # No FFT cache, fall back to identity or fallback preconditioner
            if self.fallback is not None:
                return self.fallback.apply(r, context)
            return r

        result = {}
        for name, r_field in r.items():
            D_key = self.field_diffusivity_keys.get(name, None) if self.field_diffusivity_keys else None
            D = params.get(D_key, 0.0) if D_key else 0.0

            if D > 1e-14:
                # Check if array is already interior-sized (no ghost cells)
                interior_size = grid.nx if isinstance(grid, Grid1D) else (grid.ny, grid.nx)
                is_interior_only = (r_field.shape == (interior_size,) if isinstance(grid, Grid1D)
                                    else r_field.shape == interior_size)

                # Extract interior if needed
                if is_interior_only:
                    r_interior = r_field
                elif hasattr(grid, 'interior_slice'):
                    if isinstance(grid.interior_slice, tuple):
                        sl_y, sl_x = grid.interior_slice
                        r_interior = r_field[sl_y, sl_x]
                    else:
                        r_interior = r_field[grid.interior_slice]
                else:
                    r_interior = r_field

                # Solve using FFT, through rfft2 when the cache holds the
                # half spectrum (its symbol has shape (ny, nx//2 + 1))
                x_interior = solve_helmholtz(
                    r_interior,
                    self.fft_cache.laplacian_symbol,
                    dt,
                    D,
                    use_rfft=getattr(self.fft_cache, 'use_rfft', False)
                )

                # The FFT cache (fft_cache.laplacian_symbol) is typically
                # built once at float64 (create_fft_cache's default) and
                # reused across every apply() call regardless of the
                # residual's own dtype. Dividing a float32 FFT of
                # r_interior by that float64 denominator inside
                # solve_helmholtz promotes the result to float64, so a
                # float32 residual comes back float32 with a Newton solve
                # that JVPs through this preconditioner: jax.jvp then sees
                # a float32 primal and a float64 tangent, a hard TypeError
                # when there are no ghost cells (the array is stored
                # directly) and a FutureWarning-then-silent-downcast when
                # it is embedded back with .at[...].set (which JAX warns
                # will become an error). Casting back to the residual's
                # own dtype here makes the preconditioner apply in that
                # dtype regardless of the cache's, so it works with a
                # default (float64) cache and a float32 state alike.
                x_interior = x_interior.astype(r_interior.dtype)

                # Embed back if needed
                if is_interior_only:
                    x_field = x_interior
                elif hasattr(grid, 'interior_slice'):
                    if isinstance(grid.interior_slice, tuple):
                        sl_y, sl_x = grid.interior_slice
                        x_field = r_field.at[sl_y, sl_x].set(x_interior)
                    else:
                        x_field = r_field.at[grid.interior_slice].set(x_interior)
                else:
                    x_field = x_interior

                result[name] = x_field
            else:
                # No diffusion, pass through
                result[name] = r_field

        return result


def _speed(v) -> float:
    """|v| for a scalar velocity, |vx| + |vy| for a 2D velocity tuple."""
    if isinstance(v, (tuple, list)):
        return sum(abs(c) for c in v)
    return abs(v)


def _odd_symbol_wavenumber(k: jnp.ndarray, n: int, axis: int = -1) -> jnp.ndarray:
    """
    Wavenumbers for a first-derivative symbol, with the Nyquist mode zeroed.

    fftfreq stores the Nyquist frequency of an even-length axis as -pi/d
    and rfftfreq as +pi/d. The odd symbol -i v k is then not Hermitian at
    that mode: the real part of the full inverse transform silently
    discards an imaginary residue (5.5e-3 of the result on the test grid)
    and the half-spectrum path treats the same mode differently, so the
    two disagreed by 2.1e-3. Setting the derivative of the Nyquist mode to
    zero is the usual convention for a real grid function; it keeps the
    spectrum Hermitian and the two paths agree to rounding.

    The Nyquist bin is identified by integer index, not by comparing
    floating-point wavenumbers with a relative tolerance: fftfreq's
    float32 rounding error at that bin is about 1.4e-6 relative, which
    swamped a 1e-12 tolerance and let the mode through unmasked (the
    Nyquist advection eigenvalue on a float32 Grid1D.uniform(10, 0, 1)
    stayed 31.4159j instead of 0). For an even-length axis of size ``n``,
    that bin sits at index ``n // 2`` whether ``k`` is a full fftfreq
    spectrum of length ``n`` or an rfftfreq half-spectrum of length
    ``n // 2 + 1`` (its last index): rfftfreq only ever covers
    ``0 .. n // 2``, so the same index works for both layouts. An
    odd-length axis has no bin exactly at +-pi/dx, so there is nothing to
    mask.

    Args:
        k: Wavenumber array; may be broadcast to more dimensions than the
            transformed axis (e.g. a 2D cache's kx/ky), so long as ``axis``
            names the axis that varies over ``n`` (or ``n // 2 + 1``) bins.
        n: Number of grid points along the transformed axis (the full
            length, even for an rfft half-spectrum array).
        axis: Axis of ``k`` corresponding to ``n``.
    """
    if n % 2 != 0:
        return k
    nyquist_idx = n // 2
    size = k.shape[axis]
    positions = jnp.arange(size)
    shape = [1] * k.ndim
    shape[axis] = size
    is_nyquist = (positions == nyquist_idx).reshape(shape)
    return jnp.where(is_nyquist, 0.0, k)


@dataclass(frozen=True)
class FFTAdvectionDiffusionPreconditioner:
    """
    FFT-based exact advection-diffusion preconditioner for periodic domains.

    Exactly inverts (I - dt * L) where L = -v·∇ + D*Δ for each field
    using FFT. This handles complex eigenvalues from the advection term.

    For advection-diffusion:
        λ(k) = -i*v*k + D*(2*cos(k*dx) - 2)/dx²
        (I - dt*L)^{-1} in Fourier space: u_hat / (1 - dt*λ(k))

    Attributes:
        field_diffusivity_keys: Dict mapping field name to diffusivity param key
        field_velocity_keys: Dict mapping field name to velocity param key
        fft_cache: Precomputed FFT cache (laplacian symbol and wavenumbers)
        fallback: Optional fallback preconditioner
    """
    name: str = "fft_advection_diffusion"
    field_diffusivity_keys: dict[str, str] = None
    field_velocity_keys: dict[str, str] = None
    fft_cache: Any = None  # FFTCache1D or FFTCache2D
    fallback: Any | None = None

    def apply(self, r: StateDict, context: PrecondContext) -> StateDict:
        """
        Apply FFT-based advection-diffusion inverse to each field.

        For each field, exactly solves:
        (I - dt*(-v·∇ + D*Δ)) * x = r

        Args:
            r: Residual StateDict
            context: Context with grid, dt, params

        Returns:
            Preconditioned residual
        """

        grid = context.grid
        dt = context.dt
        params = context.params

        if self.fft_cache is None:
            if self.fallback is not None:
                return self.fallback.apply(r, context)
            return r

        result = {}
        for name, r_field in r.items():
            D_key = self.field_diffusivity_keys.get(name, None) if self.field_diffusivity_keys else None
            D = params.get(D_key, 0.0) if D_key else 0.0

            v_key = self.field_velocity_keys.get(name, None) if self.field_velocity_keys else None
            v = params.get(v_key, 0.0) if v_key else 0.0
            speed = _speed(v)

            if D > 1e-14 or speed > 1e-14:
                # Check if array is already interior-sized (no ghost cells)
                interior_size = grid.nx if isinstance(grid, Grid1D) else (grid.ny, grid.nx)
                is_interior_only = (r_field.shape == (interior_size,) if isinstance(grid, Grid1D)
                                    else r_field.shape == interior_size)

                # Extract interior if needed
                if is_interior_only:
                    r_interior = r_field
                elif hasattr(grid, 'interior_slice'):
                    if isinstance(grid.interior_slice, tuple):
                        sl_y, sl_x = grid.interior_slice
                        r_interior = r_field[sl_y, sl_x]
                    else:
                        r_interior = r_field[grid.interior_slice]
                else:
                    r_interior = r_field

                # Build eigenvalues: λ(k) = -i*v*k + D*laplacian_symbol
                lam_diff = D * self.fft_cache.laplacian_symbol if D > 1e-14 else 0.0

                if isinstance(grid, Grid1D):
                    k = _odd_symbol_wavenumber(self.fft_cache.k, grid.nx)
                    lam_adv = -1j * v * k if speed > 1e-14 else 0.0
                    denom = 1.0 - dt * (lam_diff + lam_adv)
                    denom = jnp.where(jnp.abs(denom) < 1e-14, 1e-14, denom)
                    x_interior = jnp.real(jnp.fft.ifft(jnp.fft.fft(r_interior) / denom))
                else:
                    # 2D case; v may be a tuple (vx, vy). kx varies along the
                    # last axis (columns) and ky along the first (rows,
                    # broadcast across columns) regardless of whether the
                    # cache is full-spectrum or half-spectrum (rfft) in x.
                    kx = _odd_symbol_wavenumber(self.fft_cache.kx, grid.nx, axis=-1)
                    ky = _odd_symbol_wavenumber(self.fft_cache.ky, grid.ny, axis=0)
                    vx, vy = v if isinstance(v, (tuple, list)) else (v, 0.0)
                    lam_adv = -1j * (vx * kx + vy * ky) if speed > 1e-14 else 0.0
                    denom = 1.0 - dt * (lam_diff + lam_adv)
                    denom = jnp.where(jnp.abs(denom) < 1e-14, 1e-14, denom)

                    # The cache decides the transform: a half-spectrum cache
                    # has symbols of shape (ny, nx//2 + 1) and needs rfft2.
                    if getattr(self.fft_cache, 'use_rfft', False):
                        ny, nx = r_interior.shape
                        x_interior = jnp.fft.irfft2(jnp.fft.rfft2(r_interior) / denom, s=(ny, nx))
                    else:
                        x_interior = jnp.real(jnp.fft.ifft2(jnp.fft.fft2(r_interior) / denom))

                # Embed back if needed
                if is_interior_only:
                    x_field = x_interior
                elif hasattr(grid, 'interior_slice'):
                    if isinstance(grid.interior_slice, tuple):
                        sl_y, sl_x = grid.interior_slice
                        x_field = r_field.at[sl_y, sl_x].set(x_interior)
                    else:
                        x_field = r_field.at[grid.interior_slice].set(x_interior)
                else:
                    x_field = x_interior

                result[name] = x_field
            else:
                # No advection or diffusion, pass through
                result[name] = r_field

        return result


def create_gray_scott_preconditioner() -> BlockJacobiPreconditioner:
    """Create preconditioner for Gray-Scott model."""
    return BlockJacobiPreconditioner(
        diffusion_keys={'u': 'Du', 'v': 'Dv'}
    )


def create_advdiff_preconditioner(field_names: list) -> BlockJacobiPreconditioner:
    """Create preconditioner for advection-diffusion model."""
    diff_keys = {name: 'D' for name in field_names}
    adv_keys = {name: 'vx' for name in field_names}
    return BlockJacobiPreconditioner(
        diffusion_keys=diff_keys,
        advection_keys=adv_keys
    )


def create_diffusion_preconditioner(
    field_diffusivities: dict[str, str],
    n_iterations: int = 5
) -> DiffusionPreconditioner:
    """
    Create diffusion-based preconditioner.

    Args:
        field_diffusivities: Dict mapping field name to param key for D
        n_iterations: Number of Jacobi iterations

    Returns:
        DiffusionPreconditioner instance
    """
    return DiffusionPreconditioner(
        field_diffusivities=field_diffusivities,
        n_iterations=n_iterations
    )


def create_fft_preconditioner(
    field_diffusivity_keys: dict[str, str],
    fft_cache,
    fallback: Any | None = None
) -> FFTDiffusionPreconditioner:
    """
    Create FFT-based diffusion preconditioner for periodic domains.

    fft_cache may be a different (typically wider) dtype than the state it
    ends up applied to, e.g. the default float64 cache from create_fft_cache
    used with a float32 model under x64: FFTDiffusionPreconditioner.apply
    casts its output back to the residual's own dtype, so a float32 state
    works with the default cache without a dtype mismatch.

    Args:
        field_diffusivity_keys: Dict mapping field name to diffusivity param key
        fft_cache: Precomputed FFT cache (from create_fft_cache)
        fallback: Optional fallback preconditioner

    Returns:
        FFTDiffusionPreconditioner instance
    """
    return FFTDiffusionPreconditioner(
        field_diffusivity_keys=field_diffusivity_keys,
        fft_cache=fft_cache,
        fallback=fallback
    )


def create_gray_scott_fft_preconditioner(fft_cache) -> FFTDiffusionPreconditioner:
    """Create FFT preconditioner for Gray-Scott model."""
    return FFTDiffusionPreconditioner(
        field_diffusivity_keys={'u': 'Du', 'v': 'Dv'},
        fft_cache=fft_cache
    )


def create_advdiff_fft_preconditioner(
    field_diffusivity_keys: dict[str, str],
    field_velocity_keys: dict[str, str],
    fft_cache,
    fallback: Any | None = None
) -> FFTAdvectionDiffusionPreconditioner:
    """
    Create FFT-based advection-diffusion preconditioner.

    Args:
        field_diffusivity_keys: Dict mapping field name to diffusivity param key
        field_velocity_keys: Dict mapping field name to velocity param key
        fft_cache: Precomputed FFT cache
        fallback: Optional fallback preconditioner

    Returns:
        FFTAdvectionDiffusionPreconditioner instance
    """
    return FFTAdvectionDiffusionPreconditioner(
        field_diffusivity_keys=field_diffusivity_keys,
        field_velocity_keys=field_velocity_keys,
        fft_cache=fft_cache,
        fallback=fallback
    )
