"""
Tests for non-periodic FFT solvers (Dirichlet/Neumann BCs).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.fft import dct, idct

jax.config.update("jax_enable_x64", True)

from moljax.core.fft_nonperiodic import (
    BCType,
    check_compatibility_neumann,
    create_nonperiodic_fft_cache,
    dct_I,
    dct_I_2d,
    dst_I,
    dst_I_fast,
    etd1_dirichlet,
    etd1_neumann,
    etd1_neumann_cell,
    etd1_neumann_node,
    idct_I,
    idct_I_2d,
    idst_I,
    idst_I_fast,
    laplacian_symbol_dirichlet,
    laplacian_symbol_neumann,
    laplacian_symbol_neumann_cell,
    laplacian_symbol_neumann_node,
    project_to_compatible,
    solve_helmholtz_dirichlet,
    solve_helmholtz_neumann,
    solve_poisson_dirichlet,
    solve_poisson_neumann_cell,
    solve_poisson_neumann_node,
)


class TestTransformRoundTrips:
    """Every transform pair in the module is an inverse pair, for even and odd N.

    The slow DST-I pair once carried a factor 2 in the forward transform
    that the inverse did not undo, so idst_I(dst_I(x)) returned 2x.
    """

    PAIRS_1D = {
        'dst_I': (dst_I, idst_I),
        'dst_I_fast': (dst_I_fast, idst_I_fast),
        'dct_I': (dct_I, idct_I),
        'dct_II_ortho': (lambda x: dct(x, type=2, norm='ortho'),
                         lambda X: idct(X, type=2, norm='ortho')),
    }

    @pytest.mark.parametrize("name", sorted(PAIRS_1D))
    @pytest.mark.parametrize("N", [32, 31])
    def test_round_trip_1d(self, name, N):
        forward, inverse = self.PAIRS_1D[name]
        x = jnp.asarray(np.random.default_rng(N).standard_normal(N))
        err = float(jnp.max(jnp.abs(inverse(forward(x)) - x)))
        assert err < 1e-12, f"{name}, N={N}: round-trip error {err:.2e}"

    @pytest.mark.parametrize("shape", [(16, 24), (15, 23), (16, 23)])
    def test_round_trip_dct_I_2d(self, shape):
        x = jnp.asarray(np.random.default_rng(shape[0]).standard_normal(shape))
        err = float(jnp.max(jnp.abs(idct_I_2d(dct_I_2d(x)) - x)))
        assert err < 1e-12, f"dct_I_2d, shape {shape}: round-trip error {err:.2e}"

    @pytest.mark.parametrize("N", [32, 31])
    def test_slow_and_fast_dst_agree(self, N):
        """Both DST-I implementations compute the same unnormalized sum."""
        x = jnp.asarray(np.random.default_rng(N).standard_normal(N))
        err = float(jnp.max(jnp.abs(dst_I(x) - dst_I_fast(x))))
        assert err < 1e-12, f"N={N}: dst_I and dst_I_fast differ by {err:.2e}"


class TestDST:
    """Test DST implementation."""

    def test_dst_inverse_identity(self):
        """DST followed by IDST recovers original."""
        N = 32
        x = jnp.sin(jnp.pi * jnp.arange(1, N+1) / (N+1))

        X = dst_I_fast(x)
        x_recovered = idst_I_fast(X)

        assert jnp.allclose(x, x_recovered, rtol=1e-10)

    def test_dst_sine_wave(self):
        """DST of sin(kπx) is concentrated at mode k."""
        N = 64
        L = 1.0
        dx = L / (N + 1)
        x_grid = jnp.arange(1, N + 1) * dx

        # sin(πx) - first mode
        f = jnp.sin(jnp.pi * x_grid)
        F = dst_I_fast(f)

        # Mode 1 should dominate
        assert jnp.abs(F[0]) > 0.9 * jnp.linalg.norm(F)


class TestEigenvalues:
    """Test eigenvalue formulas."""

    def test_dirichlet_eigenvalues_negative(self):
        """Dirichlet Laplacian eigenvalues are all negative."""
        N = 32
        dx = 0.1
        lam = laplacian_symbol_dirichlet(N, dx)

        assert jnp.all(lam < 0)

    def test_dirichlet_eigenvalues_ordering(self):
        """Eigenvalues increase in magnitude with k."""
        N = 32
        dx = 0.1
        lam = laplacian_symbol_dirichlet(N, dx)

        # |λ_k| increases with k
        assert jnp.all(jnp.diff(jnp.abs(lam)) >= 0)

    def test_neumann_eigenvalues_zero_mode(self):
        """Neumann Laplacian has zero eigenvalue at k=0."""
        N = 32
        dx = 0.1
        lam = laplacian_symbol_neumann(N, dx)

        assert jnp.abs(lam[0]) < 1e-14
        assert jnp.all(lam[1:] < 0)


class TestPoissonSolver:
    """Test Poisson equation solvers."""

    def test_poisson_dirichlet_manufactured(self):
        """Verify Poisson solve with manufactured solution."""
        N = 64
        L = 1.0
        dx = L / (N + 1)
        x = jnp.arange(1, N + 1) * dx

        # Manufactured solution: u = sin(πx) satisfies Δu = -π²sin(πx)
        u_exact = jnp.sin(jnp.pi * x)
        rhs = -jnp.pi**2 * jnp.sin(jnp.pi * x)

        lam = laplacian_symbol_dirichlet(N, dx)
        u_computed = solve_poisson_dirichlet(rhs, lam)

        # Note: discrete Laplacian eigenvalue differs from continuous
        # so we compare against discrete solution
        assert jnp.allclose(u_computed, u_exact, rtol=0.05)

    def test_poisson_neumann_compatibility(self):
        """Neumann Poisson requires compatible RHS."""
        N = 32

        # Incompatible RHS (non-zero integral)
        rhs_bad = jnp.ones(N)
        assert not check_compatibility_neumann(rhs_bad)

        # Make compatible
        rhs_good = project_to_compatible(rhs_bad)
        assert check_compatibility_neumann(rhs_good)

    def test_node_centered_compatibility_uses_trapezoidal_weights(self):
        """The node-centred (DCT-I) null vector is trapezoidal, not uniform.

        The default DCT-I Laplacian's end rows are [-2, 2]/dx**2, so its
        left null vector is (1, 2, ..., 2, 1): half weight at each
        endpoint.  A plain sum instead accepts rhs = [1, -1, 0, 0] (whose
        plain sum is zero, but whose trapezoidal-weighted sum is -0.5) and
        rejects the solvable rhs = [2, -1, 0, 0] (plain sum 1, trapezoidal
        sum exactly 0).
        """
        N, dx = 4, 1.0
        rhs_bad = jnp.array([1.0, -1.0, 0.0, 0.0])
        rhs_good = jnp.array([2.0, -1.0, 0.0, 0.0])

        assert not check_compatibility_neumann(rhs_bad, centering="node")
        assert check_compatibility_neumann(rhs_good, centering="node")

        # Solving the wrongly-accepted rhs anyway leaves a uniform residual
        # of exactly 1/6 (the projection of rhs onto the excluded null
        # mode, spread by the pseudo-inverse), not the rounding-level
        # residual a genuinely compatible rhs solves to.
        lam = laplacian_symbol_neumann_node(N, dx)
        u_bad = solve_poisson_neumann_node(rhs_bad, lam)
        end_row = jnp.array([-2.0, 2.0, 0.0, 0.0]) / dx**2
        residual_bad = jnp.dot(end_row, u_bad) - rhs_bad[0]
        assert residual_bad == pytest.approx(1.0 / 6.0, abs=1.0e-9)

        u_good = solve_poisson_neumann_node(rhs_good, lam)
        residual_good = jnp.dot(end_row, u_good) - rhs_good[0]
        assert abs(residual_good) < 1.0e-10

    @pytest.mark.parametrize("centering", ["node", "cell"])
    def test_projected_random_rhs_solves_at_rounding_level(self, centering):
        """A projected random RHS is compatible and solves to rounding error.

        Exercises the fix end to end for both centerings: project a random
        (generically incompatible) RHS, confirm the projection reports
        compatible under its own centering, solve, and check the discrete
        Laplacian residual directly (not through ``check_compatibility``,
        which would not catch a projection that zeroes the wrong integral).
        """
        N, dx = 4, 1.0
        rng = np.random.default_rng(0)
        random_rhs = jnp.asarray(rng.standard_normal(N))
        projected = project_to_compatible(random_rhs, centering=centering)
        assert check_compatibility_neumann(projected, centering=centering)

        if centering == "node":
            lam = laplacian_symbol_neumann_node(N, dx)
            solved = solve_poisson_neumann_node(projected, lam)
            columns = [
                idct_I(lam * dct_I(jnp.zeros(N).at[i].set(1.0))) for i in range(N)
            ]
        else:
            lam = laplacian_symbol_neumann_cell(N, dx)
            solved = solve_poisson_neumann_cell(projected, lam)
            columns = [
                idct(lam * dct(jnp.zeros(N).at[i].set(1.0), type=2, norm="ortho"), type=2, norm="ortho")
                for i in range(N)
            ]
        dense_laplacian = jnp.stack(columns, axis=1)
        residual = dense_laplacian @ solved - projected
        assert float(jnp.max(jnp.abs(residual))) < 1.0e-10

    def test_cell_centered_compatibility_is_unaffected_by_the_fix(self):
        """Cell-centred (DCT-II) compatibility already used the right measure.

        Its null vector is uniform, so a plain sum was already correct;
        this pins that ``centering='cell'`` continues to behave exactly as
        the historical (centering-less) implementation did.
        """
        N = 8
        rhs_bad = jnp.ones(N)
        assert not check_compatibility_neumann(rhs_bad, centering="cell")
        rhs_good = project_to_compatible(rhs_bad, centering="cell")
        assert check_compatibility_neumann(rhs_good, centering="cell")
        np.testing.assert_allclose(np.asarray(rhs_good), np.zeros(N), atol=1.0e-12)

    @pytest.mark.parametrize("centering", ["node", "cell"])
    def test_large_domain_keeps_small_nonzero_modes(self, centering):
        """Only the zero eigenvalue is the null mode, for each grid spacing.

        The symbol scales as 1/dx**2, so the solution of the same right side
        scales as dx**2. The solvers masked each mode with |lambda| < 1e-14.
        With N = 16 and dx = 2.5e6 (a domain length of about 4e7), the
        lowest nonzero eigenvalues are below 1e-14, and the old solvers
        dropped them.
        """
        N = 16
        rng = np.random.default_rng(1)
        rhs = project_to_compatible(jnp.asarray(rng.standard_normal(N)), centering=centering)
        if centering == "node":
            symbol, solve = laplacian_symbol_neumann_node, solve_poisson_neumann_node
        else:
            symbol, solve = laplacian_symbol_neumann_cell, solve_poisson_neumann_cell
        dx = 2.5e6
        lam = symbol(N, dx)
        assert float(jnp.min(jnp.abs(lam[1:]))) < 1.0e-14
        u_unit = solve(rhs, symbol(N, 1.0))
        u_large = solve(rhs, lam)
        np.testing.assert_allclose(
            np.asarray(u_large), dx**2 * np.asarray(u_unit), rtol=1.0e-9, atol=1.0e-9 * dx**2
        )


class TestHelmholtzSolver:
    """Test Helmholtz equation solvers."""

    def test_helmholtz_dirichlet_identity_limit(self):
        """Helmholtz → identity as dt → 0."""
        N = 32
        L = 1.0
        dx = L / (N + 1)
        x = jnp.arange(1, N + 1) * dx

        rhs = jnp.sin(2 * jnp.pi * x)
        lam = laplacian_symbol_dirichlet(N, dx)

        # Small dt: solution ≈ rhs
        u = solve_helmholtz_dirichlet(rhs, lam, dt=1e-10, D=1.0)
        assert jnp.allclose(u, rhs, rtol=1e-8)

    def test_helmholtz_neumann_identity_limit(self):
        """Helmholtz → identity as dt → 0."""
        N = 32
        dx = 0.1

        rhs = jnp.cos(jnp.pi * jnp.arange(N) / N)
        lam = laplacian_symbol_neumann(N, dx)

        u = solve_helmholtz_neumann(rhs, lam, dt=1e-10, D=1.0)
        assert jnp.allclose(u, rhs, rtol=1e-8)

    def test_helmholtz_dirichlet_residual(self):
        """Verify (I - dt·D·Δ)u = f residual."""
        N = 32
        L = 1.0
        dx = L / (N + 1)
        dt = 0.01
        D = 0.1

        x = jnp.arange(1, N + 1) * dx
        rhs = jnp.sin(jnp.pi * x) + 0.5 * jnp.sin(3 * jnp.pi * x)

        lam = laplacian_symbol_dirichlet(N, dx)
        u = solve_helmholtz_dirichlet(rhs, lam, dt, D)

        # Check residual in spectral space
        u_hat = dst_I_fast(u)
        rhs_hat = dst_I_fast(rhs)
        residual_hat = (1.0 - dt * D * lam) * u_hat - rhs_hat

        assert jnp.linalg.norm(residual_hat) < 1e-10


class TestETD:
    """Test ETD integrators for non-periodic BCs."""

    def test_etd1_dirichlet_diffusion_decay(self):
        """ETD1 with Dirichlet BCs shows correct diffusion decay."""
        N = 64
        L = 1.0
        dx = L / (N + 1)
        D = 0.01
        dt = 0.01

        x = jnp.arange(1, N + 1) * dx

        # Initial condition: sin(πx)
        u0 = jnp.sin(jnp.pi * x)
        N_term = jnp.zeros_like(u0)  # Pure diffusion

        lam = laplacian_symbol_dirichlet(N, dx)
        eigenvalues = D * lam

        # One ETD1 step
        u1 = etd1_dirichlet(u0, N_term, eigenvalues, dt)

        # Expected: exp(λ₁·dt) decay for mode 1
        # λ₁ ≈ -D·π²/L² for continuous case

        # First mode should decay
        rel_change = jnp.linalg.norm(u1) / jnp.linalg.norm(u0)
        assert rel_change < 1.0  # Decaying

    def test_etd1_neumann_constant_preserved(self):
        """ETD1 with Neumann BCs preserves constant (λ₀ = 0)."""
        N = 32
        dx = 0.1
        D = 0.1
        dt = 0.1

        # Constant initial condition
        u0 = jnp.ones(N) * 5.0

        lam = laplacian_symbol_neumann(N, dx)
        eigenvalues = D * lam

        # Multiple steps
        u = u0
        for _ in range(10):
            u = etd1_neumann(u, jnp.zeros_like(u), eigenvalues, dt)

        # Should remain constant
        assert jnp.allclose(u, u0, rtol=1e-10)


class TestCache:
    """Test FFT cache creation."""

    def test_cache_dirichlet(self):
        """Cache creation for Dirichlet BCs."""
        cache = create_nonperiodic_fft_cache(32, 0.1, BCType.DIRICHLET)

        assert cache.N == 32
        assert cache.bc_type == 'dirichlet'
        assert len(cache.laplacian_symbol) == 32

    def test_cache_neumann(self):
        """Cache creation for Neumann BCs."""
        cache = create_nonperiodic_fft_cache(32, 0.1, BCType.NEUMANN)

        assert cache.N == 32
        assert cache.bc_type == 'neumann'
        assert jnp.abs(cache.laplacian_symbol[0]) < 1e-14

    def test_cache_string_input(self):
        """Cache accepts string BC type."""
        cache = create_nonperiodic_fft_cache(32, 0.1, 'dirichlet')
        assert cache.bc_type == 'dirichlet'


class TestNeumannGradients:
    """Neumann layouts always carry a k=0 mode with eigenvalue exactly zero
    (the constant mode has no Laplacian response). _etd1_coefficients and
    solve_poisson_neumann_{node,cell} used to divide by that eigenvalue
    before jnp.where masked the result; jnp.where differentiates both of
    its branches, so the 0/0 in the unselected branch produced a NaN
    gradient even though it was never the branch in effect.
    """

    N, DX, DT = 4, 1.0, 0.1

    def test_etd1_neumann_node_grad_wrt_D_finite_and_matches_fd(self):
        u = jnp.ones(self.N)
        N_u = jnp.ones(self.N)
        lam = laplacian_symbol_neumann_node(self.N, self.DX)

        def loss(D):
            return jnp.sum(etd1_neumann_node(u, N_u, D * lam, self.DT))

        for D0 in (0.0, 1.0):
            grad = jax.grad(loss)(D0)
            assert jnp.isfinite(grad), f"d/dD at D={D0} is not finite: {grad}"
            eps = 1e-6
            fd = (loss(D0 + eps) - loss(D0 - eps)) / (2 * eps)
            assert abs(float(grad) - float(fd)) < 1e-5, (
                f"D={D0}: grad={float(grad)} vs finite-difference={float(fd)}"
            )

    def test_etd1_neumann_cell_grad_wrt_D_finite_and_matches_fd(self):
        u = jnp.ones(self.N)
        N_u = jnp.ones(self.N)
        lam = laplacian_symbol_neumann_cell(self.N, self.DX)

        def loss(D):
            return jnp.sum(etd1_neumann_cell(u, N_u, D * lam, self.DT))

        for D0 in (0.0, 1.0):
            grad = jax.grad(loss)(D0)
            assert jnp.isfinite(grad), f"d/dD at D={D0} is not finite: {grad}"
            eps = 1e-6
            fd = (loss(D0 + eps) - loss(D0 - eps)) / (2 * eps)
            assert abs(float(grad) - float(fd)) < 1e-5, (
                f"D={D0}: grad={float(grad)} vs finite-difference={float(fd)}"
            )

    def test_poisson_neumann_node_grad_finite_and_matches_fd(self):
        lam = laplacian_symbol_neumann_node(self.N, self.DX)
        rhs = jnp.array([2.0, -1.0, 0.0, 0.0])

        def loss(rhs):
            return jnp.sum(solve_poisson_neumann_node(rhs, lam) ** 2)

        grad = jax.grad(loss)(rhs)
        assert jnp.all(jnp.isfinite(grad)), f"grad is not finite: {grad}"

        eps = 1e-6
        fd = jnp.array([
            (loss(rhs.at[i].add(eps)) - loss(rhs.at[i].add(-eps))) / (2 * eps)
            for i in range(self.N)
        ])
        assert jnp.allclose(grad, fd, atol=1e-4), f"grad={grad} vs finite-difference={fd}"

    def test_poisson_neumann_cell_grad_finite_and_matches_fd(self):
        lam = laplacian_symbol_neumann_cell(self.N, self.DX)
        rhs = jnp.array([2.0, -1.0, 0.0, 0.0])

        def loss(rhs):
            return jnp.sum(solve_poisson_neumann_cell(rhs, lam) ** 2)

        grad = jax.grad(loss)(rhs)
        assert jnp.all(jnp.isfinite(grad)), f"grad is not finite: {grad}"

        eps = 1e-6
        fd = jnp.array([
            (loss(rhs.at[i].add(eps)) - loss(rhs.at[i].add(-eps))) / (2 * eps)
            for i in range(self.N)
        ])
        assert jnp.allclose(grad, fd, atol=1e-4), f"grad={grad} vs finite-difference={fd}"


def test_dst_I_fast_keeps_float32_when_x64_is_on():
    """A float32 input stays float32: the zero pads must not promote it to float64."""
    jax.config.update("jax_enable_x64", True)
    x = jnp.linspace(0.1, 1.0, 9, dtype=jnp.float32)
    assert jax.eval_shape(dst_I_fast, x).dtype == jnp.float32
    assert jax.eval_shape(idst_I_fast, x).dtype == jnp.float32
    assert dst_I_fast(x).dtype == jnp.float32
