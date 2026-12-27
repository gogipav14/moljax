"""
Tests for Newton-Krylov solver.

Verifies:
- NK converges on simple nonlinear system
- JVP matches finite difference approximation
- Preconditioner improves convergence
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

# The BDF2 order tests resolve second-order errors down to 1e-4 at
# newton_tol=1e-13, which needs float64.
jax.config.update("jax_enable_x64", True)

import moljax.core.stepping as stepping
from moljax.core.bc import BCType, FieldBCSpec
from moljax.core.fft_solvers import laplacian_symbol_1d
from moljax.core.grid import Grid1D, Grid2D
from moljax.core.model import MOLModel, create_gray_scott_periodic_fft
from moljax.core.newton_krylov import (
    NKParams,
    _gmres_solve,
    _jvp_matvec,
    bdf2_alpha0,
    create_bdf2_residual,
    create_implicit_residual,
    newton_krylov_solve,
)
from moljax.core.operators import LinearOp, NonlinearOp, laplacian_1d
from moljax.core.preconditioners import (
    BlockJacobiPreconditioner,
    IdentityPreconditioner,
    create_fft_preconditioner,
)


class TestNKConvergence:
    """Test Newton-Krylov convergence."""

    def test_nk_converges_quadratic(self):
        """Test NK converges on x^2 - 1 = 0."""
        grid = Grid1D.uniform(1, 0.0, 1.0)

        def residual(x):
            return {'u': x['u'] ** 2 - 1.0}

        x0 = {'u': jnp.array([0.5, 0.5, 0.5])}

        result = newton_krylov_solve(
            residual_fn=residual,
            x0=x0,
            grid=grid,
            params={},
            nk_params=NKParams(newton_tol=1e-8)
        )

        # Should converge to x = 1 (positive root starting from 0.5)
        assert result.stats.converged, "NK should converge"
        assert jnp.allclose(result.solution['u'], 1.0, atol=1e-6), \
            f"Solution {result.solution['u']} should be ~1.0"

    def test_nk_converges_linear(self):
        """Test NK converges on linear system 2x - 4 = 0."""
        grid = Grid1D.uniform(1, 0.0, 1.0)

        def residual(x):
            return {'u': 2.0 * x['u'] - 4.0}

        x0 = {'u': jnp.array([0.0, 0.0, 0.0])}

        result = newton_krylov_solve(
            residual_fn=residual,
            x0=x0,
            grid=grid,
            params={},
            nk_params=NKParams(newton_tol=1e-10)
        )

        assert result.stats.converged
        assert jnp.allclose(result.solution['u'], 2.0, atol=1e-8)

    def test_nk_multi_field(self):
        """Test NK on multi-field system."""
        grid = Grid1D.uniform(1, 0.0, 1.0)

        # System: u^2 + v^2 - 2 = 0
        #         u - v = 0
        # Solution: u = v = 1

        def residual(x):
            u, v = x['u'], x['v']
            return {
                'u': u ** 2 + v ** 2 - 2.0,
                'v': u - v
            }

        x0 = {
            'u': jnp.array([0.5, 0.5, 0.5]),
            'v': jnp.array([0.8, 0.8, 0.8])
        }

        result = newton_krylov_solve(
            residual_fn=residual,
            x0=x0,
            grid=grid,
            params={},
            nk_params=NKParams(newton_tol=1e-8)
        )

        assert result.stats.converged
        assert jnp.allclose(result.solution['u'], 1.0, atol=1e-6)
        assert jnp.allclose(result.solution['v'], 1.0, atol=1e-6)


class TestJVP:
    """Test JVP-based Jacobian-vector products."""

    def test_jvp_matches_finite_diff(self):
        """Test that JVP matches finite difference approximation."""

        def residual(x):
            return {'u': x['u'] ** 2}

        x = {'u': jnp.array([2.0, 2.0, 2.0])}
        v = {'u': jnp.array([1.0, 1.0, 1.0])}

        # JVP: J @ v = d/dx[F(x)] @ v = 2*x * v
        Jv_jvp = _jvp_matvec(residual, x, v)

        # Finite difference: (F(x + eps*v) - F(x)) / eps
        # Use larger eps for float32 stability
        eps = 1e-4
        x_plus = {'u': x['u'] + eps * v['u']}
        Jv_fd = {'u': (residual(x_plus)['u'] - residual(x)['u']) / eps}

        # Relax tolerance for float32
        assert jnp.allclose(Jv_jvp['u'], Jv_fd['u'], rtol=0.1), \
            f"JVP {Jv_jvp['u']} doesn't match FD {Jv_fd['u']}"

    def test_jvp_linear_operator(self):
        """Test JVP on linear operator gives exact Jacobian."""

        A = jnp.array([[2.0, 1.0], [0.0, 3.0]])

        def residual(x):
            u = x['u']
            return {'u': A @ u}

        x = {'u': jnp.array([1.0, 2.0])}
        v = {'u': jnp.array([1.0, 0.0])}

        # For linear F(x) = Ax, J = A, so J @ v = A @ v
        Jv = _jvp_matvec(residual, x, v)
        expected = A @ v['u']

        assert jnp.allclose(Jv['u'], expected)


class TestPreconditioner:
    """Test preconditioner effects."""

    def test_identity_preconditioner(self):
        """Test that identity preconditioner doesn't change residual."""
        precond = IdentityPreconditioner()

        r = {'u': jnp.array([1.0, 2.0, 3.0])}

        from moljax.core.grid import Grid1D
        from moljax.core.preconditioners import PrecondContext

        grid = Grid1D.uniform(3, 0.0, 1.0)
        context = PrecondContext(grid=grid, dt=0.1, params={})

        r_precond = precond.apply(r, context)

        assert jnp.allclose(r_precond['u'], r['u'])

    def test_block_jacobi_scales(self):
        """Test that block Jacobi applies scaling."""
        precond = BlockJacobiPreconditioner(
            diffusion_keys={'u': 'D'}
        )

        r = {'u': jnp.ones(5) * 10.0}

        from moljax.core.grid import Grid1D
        from moljax.core.preconditioners import PrecondContext

        grid = Grid1D.uniform(3, 0.0, 1.0)
        context = PrecondContext(grid=grid, dt=0.1, params={'D': 1.0})

        r_precond = precond.apply(r, context)

        # Should scale down due to diffusion term
        # scale = 1 + dt * D * 4/dx^2
        scale = 1.0 + 0.1 * 1.0 * 4.0 / grid.dx ** 2
        expected = r['u'] / scale

        assert jnp.allclose(r_precond['u'], expected)


def _periodic_diffusion_model(nx: int = 16, D: float = 1.0) -> tuple[MOLModel, Grid1D]:
    """Linear periodic diffusion model u_t = D*Laplacian(u), for preconditioner tests."""
    grid = Grid1D.uniform(nx, 0.0, 1.0)

    def diffusion_rhs(state, grid, t, params):
        return {'u': D * laplacian_1d(state['u'], grid)}

    op = LinearOp(name="diffusion", apply=diffusion_rhs)
    model = MOLModel(
        grid=grid,
        bc_spec={'u': FieldBCSpec.periodic()},
        params={'D': D, 'dtype': jnp.float64},
        linear_ops=(op,),
    )
    return model, grid


class TestPreconditionerEffectiveStep:
    """B1: cn_step and bdf2_step must hand the preconditioner the step that
    actually appears in their own Newton Jacobian, not the outer dt.

    CN's residual is y_new - y_old - (dt/2)(F_old + F_new), so its Jacobian
    is I - (dt/2)*F'(y_new): the preconditioner needs dt/2. BDF2's residual
    is alpha0*y_new + ... - dt*F(y_new) (alpha0 = (1+2w)/(1+w), see
    bdf2_alpha0), so its Jacobian is alpha0*I - dt*F'(y_new): the
    preconditioner needs dt/alpha0, and its output needs a 1/alpha0 scale to
    approximate J^-1 rather than the un-scaled inverse of the left-hand
    side's non-identity leading coefficient.
    """

    @staticmethod
    def _spy_newton_krylov_solve(monkeypatch):
        """Records the kwargs stepping.py's newton_krylov_solve call site receives."""
        calls: dict = {}
        original = stepping.newton_krylov_solve

        def spy(*args, **kwargs):
            calls.update(kwargs)
            return original(*args, **kwargs)

        monkeypatch.setattr(stepping, "newton_krylov_solve", spy)
        return calls

    def test_cn_step_passes_half_dt_to_preconditioner(self, monkeypatch):
        model, grid = _periodic_diffusion_model()
        y0 = {'u': jnp.zeros(grid.nx_total)}
        dt = 0.37

        calls = self._spy_newton_krylov_solve(monkeypatch)
        stepping.cn_step(model, y0, 0.0, dt, preconditioner=IdentityPreconditioner())

        assert calls.get("precond_dt") == pytest.approx(dt / 2.0)
        assert calls.get("precond_scale", 1.0) == pytest.approx(1.0)

    def test_bdf2_step_passes_dt_over_alpha0_and_scales_output(self, monkeypatch):
        model, grid = _periodic_diffusion_model()
        y0 = {'u': jnp.zeros(grid.nx_total)}
        y_prev = {'u': jnp.zeros(grid.nx_total)}
        dt, dt_prev = 0.4, 0.3

        calls = self._spy_newton_krylov_solve(monkeypatch)
        stepping.bdf2_step(model, y0, y_prev, 0.0, dt, dt_prev, preconditioner=IdentityPreconditioner())

        alpha0 = bdf2_alpha0(dt, dt_prev)
        assert calls.get("precond_dt") == pytest.approx(dt / alpha0)
        assert calls.get("precond_scale") == pytest.approx(1.0 / alpha0)

    def test_fft_preconditioner_eigenvalues_are_one_with_effective_step(self):
        """Closed-form check on a periodic constant-coefficient grid: with
        precond_dt matching the Jacobian's own coefficient, M^-1 J is the
        identity in Fourier space for every mode, not just approximately so.

        On a 16-point grid at dt*D = 1 (constant step, so BDF2's w = 1 and
        alpha0 = 1.5): passing the outer dt (the pre-fix behavior) gives CN
        eigenvalues spanning [0.50, 1.0] and BDF2 eigenvalues spanning
        [1.00, 1.5]; passing dt/2 (CN) or dt/alpha0 with a 1/alpha0 output
        scale (BDF2) collapses both to 1 within 1e-10.
        """
        nx = 16
        dx = 1.0 / nx
        D = 1.0
        dt = 1.0
        lam = laplacian_symbol_1d(nx, dx)

        # CN: J = I - (dt/2) D L, M^-1 = (I - precond_dt D L)^-1.
        J_cn = 1.0 - (dt / 2.0) * D * lam
        eig_cn_before = J_cn / (1.0 - dt * D * lam)
        eig_cn_after = J_cn / (1.0 - (dt / 2.0) * D * lam)
        assert float(jnp.min(eig_cn_before)) < 0.6
        assert float(jnp.max(jnp.abs(eig_cn_after - 1.0))) < 1e-10

        # BDF2 at a constant step: alpha0 = 1.5.
        dt_prev = dt
        alpha0 = bdf2_alpha0(dt, dt_prev)
        J_bdf2 = alpha0 - dt * D * lam
        eig_bdf2_before = J_bdf2 / (1.0 - dt * D * lam)
        eig_bdf2_after = (1.0 / alpha0) * J_bdf2 / (1.0 - (dt / alpha0) * D * lam)
        assert float(jnp.max(eig_bdf2_before)) > 1.4
        assert float(jnp.max(jnp.abs(eig_bdf2_after - 1.0))) < 1e-10


class TestNKRobustness:
    """Test NK solver robustness features."""

    def test_nk_reports_failure_on_divergence(self):
        """Test NK reports non-convergence when it can't converge."""
        grid = Grid1D.uniform(1, 0.0, 1.0)

        # System with no solution: x^2 + 1 = 0 (real)
        def residual(x):
            return {'u': x['u'] ** 2 + 1.0}

        x0 = {'u': jnp.array([0.5, 0.5, 0.5])}

        result = newton_krylov_solve(
            residual_fn=residual,
            x0=x0,
            grid=grid,
            params={},
            nk_params=NKParams(max_newton_iters=5, newton_tol=1e-10)
        )

        # Should not converge
        assert not result.stats.converged or float(result.stats.final_res_norm) > 0.1

    def test_nk_iteration_count(self):
        """Test that NK tracks iteration count."""
        grid = Grid1D.uniform(1, 0.0, 1.0)

        def residual(x):
            return {'u': x['u'] - 1.0}

        x0 = {'u': jnp.array([0.0, 0.0, 0.0])}

        result = newton_krylov_solve(
            residual_fn=residual,
            x0=x0,
            grid=grid,
            params={},
            nk_params=NKParams(newton_tol=1e-10)
        )

        # Linear system should converge quickly (within a few iterations)
        assert int(result.stats.newton_iters) <= 5

    def test_nk_lin_iters_counts_the_krylov_iterations(self):
        """lin_iters is the number of GMRES iterations that the solves used.

        The Jacobian here is a multiple of the identity (all components are
        equal), so each GMRES solve needs exactly one iteration, far below
        the budget of 7 for each Newton step.
        """
        grid = Grid1D.uniform(1, 0.0, 1.0)

        def residual(x):
            return {'u': x['u'] ** 2 - 1.0}

        result = newton_krylov_solve(
            residual_fn=residual,
            x0={'u': jnp.array([0.5, 0.5, 0.5])},
            grid=grid,
            params={},
            nk_params=NKParams(newton_tol=1e-8, max_krylov_iters=7)
        )

        assert bool(result.stats.converged)
        assert int(result.stats.lin_iters) == int(result.stats.newton_iters)

    def test_gmres_stops_at_the_tolerance_and_restarts(self):
        """_gmres_solve: early stop, restart cycles, left preconditioner, count."""
        from moljax.core.newton_krylov import _gmres_solve

        rng = np.random.default_rng(0)
        n = 40
        A = jnp.asarray(np.eye(n) + 0.3 * rng.standard_normal((n, n)) / np.sqrt(n))
        b = jnp.asarray(rng.standard_normal(n))
        x_exact = jnp.linalg.solve(A, b)

        x, iters = _gmres_solve(lambda v: A @ v, b, jnp.zeros(n), tol=1e-10, max_iters=40, restart=40)
        assert float(jnp.linalg.norm(A @ x - b)) <= 2e-10 * float(jnp.linalg.norm(b))
        assert 1 < int(iters) < 40

        # Restart cycles of 5 still reach the tolerance, with more iterations.
        x_r, iters_r = _gmres_solve(lambda v: A @ v, b, jnp.zeros(n), tol=1e-10, max_iters=200, restart=5)
        assert float(jnp.linalg.norm(x_r - x_exact)) < 1e-8
        assert int(iters_r) >= int(iters)

        # The exact inverse as preconditioner: one iteration.
        Ainv = jnp.linalg.inv(A)
        x_p, iters_p = _gmres_solve(lambda v: A @ v, b, jnp.zeros(n), tol=1e-10, max_iters=40,
                                    restart=40, M=lambda v: Ainv @ v)
        assert int(iters_p) == 1
        assert float(jnp.linalg.norm(x_p - x_exact)) < 1e-9

        # The budget is a ceiling: 3 iterations cannot reach 1e-10 here.
        x_b, iters_b = _gmres_solve(lambda v: A @ v, b, jnp.zeros(n), tol=1e-10, max_iters=3, restart=3)
        assert int(iters_b) == 3

        # A right-hand side of zero needs no iteration.
        x_0, iters_0 = _gmres_solve(lambda v: A @ v, jnp.zeros(n), jnp.zeros(n), tol=1e-10,
                                    max_iters=40, restart=40)
        assert int(iters_0) == 0 and float(jnp.linalg.norm(x_0)) == 0.0

    def test_nk_converged_on_last_allowed_iteration(self):
        """The flag describes the returned iterate, not the one before it.

        x - 1 = 0 is solved exactly by the first Newton step, so with
        max_newton_iters=1 the returned x is the root and converged must
        be True with a residual norm at rounding level.
        """
        grid = Grid1D.uniform(1, 0.0, 1.0)

        def residual(x):
            return {'u': x['u'] - 1.0}

        x0 = {'u': jnp.array([0.0, 0.0, 0.0])}

        result = newton_krylov_solve(
            residual_fn=residual,
            x0=x0,
            grid=grid,
            params={},
            nk_params=NKParams(max_newton_iters=1, newton_tol=1e-10)
        )

        assert bool(result.stats.converged)
        assert int(result.stats.newton_iters) == 1
        assert float(result.stats.final_res_norm) < 1e-10
        assert jnp.allclose(result.solution['u'], 1.0, atol=1e-10)

    def test_nk_reported_residual_is_residual_of_solution(self):
        """final_res_norm equals ||F(x)|| at the returned x, converged or not."""
        grid = Grid1D.uniform(1, 0.0, 1.0)

        def residual(x):
            return {'u': x['u'] ** 2 - 2.0}

        x0 = {'u': jnp.array([0.5, 3.0, 1.0])}

        for max_iters in (1, 2, 20):
            result = newton_krylov_solve(
                residual_fn=residual,
                x0=x0,
                grid=grid,
                params={},
                nk_params=NKParams(max_newton_iters=max_iters, newton_tol=1e-12)
            )
            true_norm = float(jnp.linalg.norm(residual(result.solution)['u']))
            reported = float(result.stats.final_res_norm)
            assert abs(reported - true_norm) <= 1e-12 * max(1.0, true_norm), \
                f"max_iters={max_iters}: reported {reported:.3e}, actual {true_norm:.3e}"
            assert bool(result.stats.converged) == (true_norm < 1e-12)

    def test_failed_line_search_does_not_increase_residual(self):
        """When no backtracked candidate satisfies the decrease test, the
        iterate must never move to a step with a larger residual than where
        it started.

        atan(x) from x0 = 10 is the classic Newton overshoot example: the
        full Newton step (and every halving tried within max_backtrack=3)
        lands further from the root than the start, so the line search
        finds nothing to accept. The old fallback applied the untried full
        step anyway (the same candidate the line search never even
        evaluated against the decrease test), which increased the residual
        from about 2.548 to about 2.708 (checked by direct reproduction).
        The fix keeps the best candidate actually tried, which here is none
        of them, so the iterate must stay unchanged.
        """
        grid = Grid1D.uniform(1, 0.0, 1.0)

        def residual(x):
            return {'u': jnp.arctan(x['u'])}

        x0 = {'u': jnp.array([10.0, 10.0, 10.0])}
        r0_norm = float(jnp.linalg.norm(residual(x0)['u']))

        result = newton_krylov_solve(
            residual_fn=residual,
            x0=x0,
            grid=grid,
            params={},
            nk_params=NKParams(max_newton_iters=1, max_backtrack=3, newton_tol=1e-12)
        )

        r1_norm = float(result.stats.final_res_norm)
        assert r1_norm <= r0_norm + 1e-10, \
            f"line search increased the residual: {r0_norm:.6f} -> {r1_norm:.6f}"
        # No candidate improved on the start, so the iterate is unchanged.
        assert jnp.allclose(result.solution['u'], x0['u'])
        assert not bool(result.stats.converged)

    def test_stagnated_newton_exits_early(self):
        """A stagnated step must exit the loop instead of repeating it.

        atan(x) from x0 = 10 is the same overshoot case as
        test_failed_line_search_does_not_increase_residual: no candidate in
        the line search improves on the entering iterate, so every
        subsequent Newton step recomputes the identical residual, the
        identical GMRES solve and the identical rejected candidates. Before
        the fix, newton_cond only checked iter_count and converged, so with
        max_newton_iters=20 the loop ran all 20 iterations doing nothing.
        The fix adds a stagnated flag that exits after the first such step.
        """
        grid = Grid1D.uniform(1, 0.0, 1.0)

        def residual(x):
            return {'u': jnp.arctan(x['u'])}

        x0 = {'u': jnp.array([10.0, 10.0, 10.0])}

        result = newton_krylov_solve(
            residual_fn=residual,
            x0=x0,
            grid=grid,
            params={},
            nk_params=NKParams(max_newton_iters=20, max_backtrack=3, newton_tol=1e-12)
        )

        assert int(result.stats.newton_iters) < 20, \
            f"stagnated step should exit early, got {int(result.stats.newton_iters)} iterations"
        assert int(result.stats.newton_iters) == 1
        assert not bool(result.stats.converged)

    def test_zero_backtrack_applies_the_damped_step(self):
        """max_backtrack=0 must mean "no line search", not "no step".

        F(x) = x - 1 is linear, so the undamped Newton step from any x0
        lands exactly on the root in one iteration. With max_backtrack=0,
        lax.scan ran its backtracking body zero times, so best_x_flat/
        best_r_norm never left their initial values (the starting iterate,
        alpha=0) and the fallback returned x0 unchanged: Newton became a
        no-op that reported the step as not converged despite dx_flat
        having been computed correctly. The fix applies the configured
        damped step unconditionally when max_backtrack=0 and evaluates its
        residual, so a single iteration must converge here exactly as it
        did before commit 614ccdd introduced the best-candidate fallback.
        """
        grid = Grid1D.uniform(1, 0.0, 1.0)

        def residual(x):
            return {'u': x['u'] - 1.0}

        x0 = {'u': jnp.array([0.0])}

        result = newton_krylov_solve(
            residual_fn=residual,
            x0=x0,
            grid=grid,
            params={},
            nk_params=NKParams(max_newton_iters=1, max_backtrack=0, newton_tol=1e-12)
        )

        assert jnp.allclose(result.solution['u'], 1.0), \
            f"max_backtrack=0 left the iterate at {result.solution['u']}, expected 1.0"
        assert bool(result.stats.converged)
        assert float(result.stats.final_res_norm) < 1e-12


class TestGmresBudget:
    """max_krylov_iters is the total Krylov budget: _gmres_solve must derive
    gmres's own restart/maxiter pair from it (restart_used =
    min(budget, NKParams.restart), maxiter = ceil(budget / restart_used))
    instead of passing the budget straight through as gmres's maxiter with
    restart left at its default of 20.

    Before the fix, max_iters=1 passed straight through as maxiter still
    left restart at gmres's default of 20, which gmres itself clips to the
    problem size (8, for the system below): a single restart cycle then
    still built the full 8-dimensional Krylov space and solved the 8x8
    diagonal system to machine precision, so a documented per-step budget
    of 1 had no effect on the solve at all.
    """

    def test_budget_of_one_leaves_a_residual_on_diag_1_to_8(self):
        """diag(1..8) x = ones, x0 = 0. A single Krylov direction cannot
        reach the exact solution (the diagonal isn't a scalar multiple of
        the identity), so the residual after a budget of 1 must be well
        above machine precision.
        """
        n = 8
        diag = jnp.arange(1, n + 1, dtype=jnp.float64)
        b = jnp.ones(n, dtype=jnp.float64)

        call_count = 0

        def matvec(v):
            nonlocal call_count
            call_count += 1
            return diag * v

        x, budget = _gmres_solve(
            matvec=matvec, b=b, x0=jnp.zeros(n, dtype=jnp.float64),
            tol=1e-12, max_iters=1, restart=20,
        )

        residual = float(jnp.linalg.norm(b - diag * x))
        assert residual > 1e-3, (
            f"a Krylov budget of 1 must not reach near machine precision, "
            f"got residual {residual:.3e}"
        )
        assert budget == 1
        # jax.scipy.sparse.linalg.gmres builds its Krylov loop with
        # lax.while_loop, so outside jit the Python-level matvec is only
        # invoked a handful of times while tracing (the actual iteration
        # count runs inside the compiled loop, invisible to a Python-side
        # counter); this only guards against a gross regression such as
        # the old restart=20 default rebuilding the whole trace per
        # restart cycle.
        assert call_count < 20, f"unexpectedly many matvec traces: {call_count}"

    def test_budget_covering_the_system_still_solves_exactly(self):
        """A budget >= the system size must still solve exactly: the derived
        restart/maxiter pair must not under-cap a budget that should be
        sufficient for an exact Krylov solve.
        """
        n = 8
        diag = jnp.arange(1, n + 1, dtype=jnp.float64)
        b = jnp.ones(n, dtype=jnp.float64)

        x, budget = _gmres_solve(
            matvec=lambda v: diag * v, b=b, x0=jnp.zeros(n, dtype=jnp.float64),
            tol=1e-12, max_iters=8, restart=20,
        )

        residual = float(jnp.linalg.norm(b - diag * x))
        assert residual < 1e-8, residual
        assert budget == 8

    def test_default_nk_params_restart_is_twenty(self):
        """NKParams.restart defaults to gmres's own default restart size."""
        assert NKParams().restart == 20


def _dense_complex_system(dtype=jnp.complex128):
    """A dense 12 x 12 complex system randn + 1j*randn + 6*I (seed 0)."""
    rng = np.random.default_rng(0)
    n = 12
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)) + 6.0 * np.eye(n)
    b = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    return jnp.asarray(A, dtype=dtype), jnp.asarray(b, dtype=dtype)


class TestGmresComplexAndPrecision:
    """_gmres_solve on complex systems and in single precision.

    The Arnoldi projections must use the complex conjugate and the Givens
    rotations must be unitary. The outer loop must stop on the true
    residual, not on the estimate of the cycle. The earlier code gave a
    true residual of 6.93 on the diagonal system and 31.8 on the dense
    system, and it stopped the float32 system after 2 iterations with a
    true residual of 1.7e-4.
    """

    def test_complex_diagonal_system_reaches_the_tolerance(self):
        """diag(1+1j, 2-1j) x = (1+2j, 2-1j) with cycles of 2."""
        A = jnp.diag(jnp.array([1 + 1j, 2 - 1j], dtype=jnp.complex128))
        b = jnp.array([1 + 2j, 2 - 1j], dtype=jnp.complex128)

        x, iters = _gmres_solve(lambda v: A @ v, b, jnp.zeros_like(b), tol=1e-10,
                                max_iters=20, restart=2)

        assert x.dtype == jnp.complex128
        assert float(jnp.linalg.norm(b - A @ x)) <= 1e-10 * float(jnp.linalg.norm(b))
        # Two distinct eigenvalues: one cycle of 2 iterations solves it.
        assert int(iters) == 2

    def test_complex_dense_system_reaches_the_tolerance(self):
        """The dense 12 x 12 complex system with cycles of 12."""
        A, b = _dense_complex_system()

        x, iters = _gmres_solve(lambda v: A @ v, b, jnp.zeros_like(b), tol=1e-10,
                                max_iters=60, restart=12)

        assert float(jnp.linalg.norm(b - A @ x)) <= 1e-10 * float(jnp.linalg.norm(b))
        assert float(jnp.linalg.norm(x - jnp.linalg.solve(A, b))) < 1e-10
        assert 1 <= int(iters) <= 12

    def test_complex_dense_system_with_a_left_preconditioner(self):
        """The dense complex system with M = inverse of the diagonal of A."""
        A, b = _dense_complex_system()
        Minv = jnp.diag(1.0 / jnp.diag(A))

        x, iters = _gmres_solve(lambda v: A @ v, b, jnp.zeros_like(b), tol=1e-10,
                                max_iters=60, restart=12, M=lambda v: Minv @ v)

        # The stop test is on the preconditioned residual.
        assert (float(jnp.linalg.norm(Minv @ (b - A @ x)))
                <= 1e-10 * float(jnp.linalg.norm(Minv @ b)))
        assert float(jnp.linalg.norm(x - jnp.linalg.solve(A, b))) < 1e-10
        assert 1 <= int(iters) <= 12

    def test_single_precision_keeps_the_dtype(self):
        """complex64 and float32 systems give a result of the same dtype.

        The residual is calculated in double precision. The limit of
        1e-5 times the norm of b is the tolerance; the solve reaches it
        well inside the budget of 60 iterations.
        """
        A, b = _dense_complex_system(jnp.complex64)
        A_real, b_real = jnp.real(A), jnp.real(b)
        for A_s, b_s, dtype in ((A, b, jnp.complex64), (A_real, b_real, jnp.float32)):
            assert A_s.dtype == dtype and b_s.dtype == dtype
            x, iters = _gmres_solve(lambda v, A_s=A_s: A_s @ v, b_s, jnp.zeros_like(b_s),
                                    tol=1e-5, max_iters=60, restart=12)
            assert x.dtype == dtype
            A64 = np.asarray(A_s, dtype=np.complex128)
            b64 = np.asarray(b_s, dtype=np.complex128)
            residual = np.linalg.norm(b64 - A64 @ np.asarray(x, dtype=np.complex128))
            assert residual <= 1e-5 * np.linalg.norm(b64), (dtype, residual)
            assert int(iters) < 60

    def test_float32_stops_on_the_true_residual(self):
        """diag(1, 1e-4) x = (1, 1) in float32 with cycles of 2.

        The first cycle builds the complete Krylov space (2 iterations),
        and its estimate is below the limit 1e-6 * sqrt(2) = 1.4e-6. The
        true residual of its iterate is 1.7e-4 in float32. The outer loop
        must then start a second cycle, so the solve uses more than 2
        iterations and its true residual is at or below the limit. The
        float32 rounding of x[1] = 1e4 is about 6e-4, which gives a
        residual of about 6e-8, so the limit is attainable.
        """
        A = jnp.diag(jnp.array([1.0, 1e-4], dtype=jnp.float32))
        b = jnp.ones(2, dtype=jnp.float32)

        x, iters = _gmres_solve(lambda v: A @ v, b, jnp.zeros_like(b), tol=1e-6,
                                max_iters=20, restart=2)

        assert x.dtype == jnp.float32
        limit = 1e-6 * float(jnp.linalg.norm(b))
        assert float(jnp.linalg.norm(b - A @ x)) <= limit
        assert int(iters) > 2

    def test_float32_unreachable_tolerance_ends_at_the_cycle_budget(self):
        """A tolerance below float32 rounding stops at the cycle budget.

        The loop must not run without end when the true residual cannot
        reach the tolerance. A dense 12 x 12 float32 system has a true
        residual far above 1e-12 * norm(b) at float32 rounding. With
        max_iters = 60 and restart = 12, there are 5 cycles of 12
        iterations, so the solve uses the full budget of 60 and stops.
        """
        rng = np.random.default_rng(0)
        A = jnp.asarray(np.eye(12) + 0.3 * rng.standard_normal((12, 12)), dtype=jnp.float32)
        b = jnp.asarray(rng.standard_normal(12), dtype=jnp.float32)

        x, iters = _gmres_solve(lambda v: A @ v, b, jnp.zeros_like(b), tol=1e-12,
                                max_iters=60, restart=12)

        assert x.dtype == jnp.float32
        assert int(iters) == 60
        residual = float(jnp.linalg.norm(b - A @ x))
        assert np.isfinite(residual) and residual > 1e-12 * float(jnp.linalg.norm(b))

    def test_real_float64_results_are_unchanged(self):
        """A real float64 system gives the same counts and solution as before.

        The values were measured with the earlier code (real Givens
        rotations, stop on the estimate). The solutions of the earlier
        and the new code were bitwise equal.
        """
        rng = np.random.default_rng(3)
        n = 30
        A = jnp.asarray(np.eye(n) + 0.5 * rng.standard_normal((n, n)) / np.sqrt(n))
        b = jnp.asarray(rng.standard_normal(n))
        expected = {
            4: (31, [0.8771489931854293, 2.1084662764647573, 0.291893236592645, 0.6820181001500846]),
            30: (24, [0.8771489932757599, 2.1084662764162676, 0.29189323661730504, 0.6820181002184134]),
        }
        for restart, (count, head) in expected.items():
            x, iters = _gmres_solve(lambda v: A @ v, b, jnp.zeros(n), tol=1e-10,
                                    max_iters=200, restart=restart)
            assert int(iters) == count
            np.testing.assert_allclose(np.asarray(x)[:4], head, rtol=0, atol=1e-13)
            assert float(jnp.linalg.norm(b - A @ x)) <= 1e-10 * float(jnp.linalg.norm(b))

    def test_nk_solves_a_complex_linear_problem(self):
        """newton_krylov_solve accepts a complex state (ravel_pytree keeps
        the complex dtype and jax.jvp of a complex linear map is A v).

        F(u) = A u - b on the dense complex system: one Newton step with a
        Krylov tolerance of 1e-12 solves it.
        """
        A, b = _dense_complex_system()
        grid = Grid1D.uniform(1, 0.0, 1.0)

        result = newton_krylov_solve(
            residual_fn=lambda s: {'u': A @ s['u'] - b},
            x0={'u': jnp.zeros(12, dtype=jnp.complex128)},
            grid=grid,
            params={},
            nk_params=NKParams(newton_tol=1e-9, krylov_tol=1e-12, max_krylov_iters=24, restart=12),
        )

        assert result.solution['u'].dtype == jnp.complex128
        assert bool(result.stats.converged)
        assert int(result.stats.newton_iters) == 1
        assert float(jnp.linalg.norm(result.solution['u'] - jnp.linalg.solve(A, b))) < 1e-10


class TestGmresBreakdownOnSingularSystem:
    """A breakdown on an inconsistent singular system gives a finite iterate.

    For A = diag(1, 0) and b = (0, 1), A b = 0, so the Krylov space stops
    growing after one vector and the triangular factor has a zero diagonal.
    The back substitution divided by zero, and the solve returned NaN. The
    cycle now solves only the nonsingular leading block. The minimum of
    norm(b - A x) on the Krylov space is then at x = x0.
    """

    def test_inconsistent_singular_system_gives_finite_iterate(self):
        A = jnp.diag(jnp.array([1.0, 0.0]))
        b = jnp.array([0.0, 1.0])
        x, _ = _gmres_solve(lambda v: A @ v, b, jnp.zeros(2), tol=1e-6, max_iters=20)
        np.testing.assert_array_equal(np.asarray(x), np.zeros(2))

    def test_consistent_singular_system_is_unchanged(self):
        A = jnp.diag(jnp.array([1.0, 0.0]))
        b = jnp.array([1.0, 0.0])
        x, _ = _gmres_solve(lambda v: A @ v, b, jnp.zeros(2), tol=1e-6, max_iters=20)
        np.testing.assert_array_equal(np.asarray(x), np.array([1.0, 0.0]))


class TestLineSearchDepth:
    """backtrack_step's lax.scan must stop evaluating candidates once one
    has been accepted, so its cost tracks where a solve happens to accept,
    not the configured max_backtrack ceiling.
    """

    def test_line_search_cost_does_not_scale_with_max_backtrack(self):
        """arctan(x) from x0 = [10, 10, 10] (the same overshoot case as
        test_failed_line_search_does_not_increase_residual, on a Grid1D.
        uniform(1, ...) grid, with NKParams(max_newton_iters=20,
        newton_tol=1e-12)) converges in 12 Newton iterations along the
        identical trajectory for every max_backtrack in (4, 6, 8, 12)
        (max_backtrack=3 stagnates instead, see
        test_stagnated_newton_exits_early).

        Before this test's fix, backtrack_step's lax.scan body called
        residual_fn(x_new) unconditionally on every one of its
        max_backtrack iterations even after a candidate had already been
        accepted, so counting residual_fn executions with
        jax.debug.callback (which fires once per real execution and
        survives the jax.jvp calls the Krylov matvecs make) gave 113 / 137
        / 161 / 209 evaluations for max_backtrack = 4 / 6 / 8 / 12 on this
        checkout: identical solutions, growing cost. The fix short-circuits
        the scan body once accepted is True, so all four depths must cost
        the same.
        """
        grid = Grid1D.uniform(1, 0.0, 1.0)
        x0 = {'u': jnp.array([10.0, 10.0, 10.0])}

        def make_residual():
            calls: list[int] = []

            def residual(x):
                jax.debug.callback(lambda: calls.append(1))
                return {'u': jnp.arctan(x['u'])}

            return residual, calls

        counts = {}
        solutions = {}
        res_norms = {}
        for mb in (4, 6, 8, 12):
            residual, calls = make_residual()
            result = newton_krylov_solve(
                residual_fn=residual,
                x0=x0,
                grid=grid,
                params={},
                nk_params=NKParams(max_newton_iters=20, newton_tol=1e-12, max_backtrack=mb)
            )
            jax.block_until_ready(result)
            counts[mb] = len(calls)
            solutions[mb] = result.solution['u']
            res_norms[mb] = float(result.stats.final_res_norm)

        assert counts[4] == counts[6] == counts[8] == counts[12], \
            f"residual evaluation count scales with max_backtrack: {counts}"
        for mb in (6, 8, 12):
            assert jnp.allclose(solutions[mb], solutions[4]), \
                f"solution at max_backtrack={mb} differs from max_backtrack=4"
            assert res_norms[mb] == res_norms[4], \
                f"final_res_norm at max_backtrack={mb} differs from max_backtrack=4"


class TestDefaultBacktrackDepth:
    """NKParams.max_backtrack defaults to 8, not 3: with backtrack_factor =
    0.5 the old default of 3 only reaches alpha = 0.25 before the line
    search gives up, which is not deep enough for a good but long Newton
    direction, and stiff wide-front porous-medium solves stalled there.
    """

    def test_deeper_default_backtracking_rescues_an_overshoot_solve(self):
        """The arctan overshoot solve from x0 = [10, 10, 10] (the same case
        as test_failed_line_search_does_not_increase_residual) converges
        under the NKParams default (max_backtrack=8) but stagnates after a
        single Newton iteration at max_backtrack=3, exactly the failure
        mode the default is raised to avoid.
        """
        grid = Grid1D.uniform(1, 0.0, 1.0)

        def residual(x):
            return {'u': jnp.arctan(x['u'])}

        x0 = {'u': jnp.array([10.0, 10.0, 10.0])}

        default_result = newton_krylov_solve(
            residual_fn=residual,
            x0=x0,
            grid=grid,
            params={},
            nk_params=NKParams(max_newton_iters=20, newton_tol=1e-8)
        )
        assert bool(default_result.stats.converged), \
            "the default max_backtrack should converge this solve"

        shallow_result = newton_krylov_solve(
            residual_fn=residual,
            x0=x0,
            grid=grid,
            params={},
            nk_params=NKParams(max_newton_iters=20, newton_tol=1e-8, max_backtrack=3)
        )
        assert int(shallow_result.stats.newton_iters) == 1
        assert not bool(shallow_result.stats.converged)

    def test_default_max_backtrack_reaches_alpha_below_one_percent(self):
        """NKParams.max_backtrack defaults to 8, deep enough that
        backtrack_factor ** (max_backtrack - 1), the smallest alpha the
        line search tries before giving up, is at most 1%.
        """
        params = NKParams()
        assert params.max_backtrack == 8
        assert params.backtrack_factor ** (params.max_backtrack - 1) <= 0.01


def decay_model(nx: int = 4) -> MOLModel:
    """y' = -y on every grid point, periodic, so exp(-t) is the exact solution."""
    grid = Grid1D.uniform(nx, 0.0, 1.0)
    op = NonlinearOp(name="decay", apply=lambda s, g, t, p: {'y': -s['y']})
    return MOLModel(
        grid=grid,
        bc_spec={'y': FieldBCSpec(kind=BCType.PERIODIC)},
        params={'dtype': jnp.float64},
        nonlinear_ops=(op,)
    )


def bdf2_run(model: MOLModel, steps: list[float]) -> tuple[float, float]:
    """Advance y' = -y from t=0 with the given step sequence.

    The first step is taken from the exact solution so only BDF2 itself is
    measured. Returns (y at the end, end time).
    """
    n = model.grid.nx_total
    nk = NKParams(newton_tol=1e-13, max_newton_iters=20)

    @jax.jit
    def step(y, y_prev, t_new, dt, dt_prev):
        residual = create_bdf2_residual(model, y, y_prev, t_new, dt, dt_prev)
        guess = {'y': 2.0 * y['y'] - y_prev['y']}
        result = newton_krylov_solve(residual, guess, model.grid, model.params, nk_params=nk)
        return result.solution, result.stats.converged

    t = steps[0]
    y_prev = {'y': jnp.ones(n)}
    y = {'y': jnp.full(n, np.exp(-t))}
    dt_prev = steps[0]
    for dt in steps[1:]:
        y_new, converged = step(y, y_prev, t + dt, dt, dt_prev)
        assert bool(converged)
        y_prev, y = y, y_new
        t, dt_prev = t + dt, dt
    return float(y['y'][1]), t


def observed_orders(errors: list[float], ratio: float = 2.0) -> list[float]:
    return [np.log(errors[i] / errors[i + 1]) / np.log(ratio) for i in range(len(errors) - 1)]


class TestBDF2Residual:
    """create_bdf2_residual must give a second-order method."""

    def test_bdf2_order(self):
        """Constant steps 0.1, 0.05, 0.025 to t=1: consecutive orders at least 1.9."""
        model = decay_model()
        errors = []
        for dt in (0.1, 0.05, 0.025):
            n_steps = int(round(1.0 / dt))
            y_end, t_end = bdf2_run(model, [dt] * n_steps)
            assert abs(t_end - 1.0) < 1e-12
            errors.append(abs(y_end - np.exp(-1.0)))

        orders = observed_orders(errors)
        assert all(o >= 1.9 for o in orders), f"errors {errors}, orders {orders}"

    def test_bdf2_order_alternating_steps(self):
        """Steps alternate 0.1, 0.05 (then halved twice) to t=0.9: orders at least 1.9.

        The variable-step coefficients are exercised on every step since
        dt/dt_prev is 1/2 or 2, never 1.
        """
        model = decay_model()
        errors = []
        for scale in (1.0, 0.5, 0.25):
            n_pairs = int(round(0.9 / (0.15 * scale)))
            steps = [0.1 * scale, 0.05 * scale] * n_pairs
            y_end, t_end = bdf2_run(model, steps)
            assert abs(t_end - 0.9) < 1e-12
            errors.append(abs(y_end - np.exp(-0.9)))

        orders = observed_orders(errors)
        assert all(o >= 1.9 for o in orders), f"errors {errors}, orders {orders}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_fixed_dt_returns_the_newton_krylov_totals():
    """integrate_fixed_dt sums the counts of the single steps."""
    from moljax.core.grid import Grid2D
    from moljax.core.model import create_gray_scott_periodic_fft
    from moljax.core.preconditioners import IdentityPreconditioner
    from moljax.core.stepping import IntegratorType, cn_step, integrate_fixed_dt

    grid = Grid2D.uniform(16, 16, 0.0, 1.0, 0.0, 1.0, n_ghost=1)
    model, _, _ = create_gray_scott_periodic_fft(grid)
    key = jax.random.PRNGKey(0)
    shape = model.create_initial_state()["u"].shape
    y0 = {"u": 1.0 - 0.3 * jax.random.uniform(key, shape, dtype=model.dtype),
          "v": 0.3 * jax.random.uniform(jax.random.fold_in(key, 1), shape, dtype=model.dtype)}
    y0 = model.apply_bcs(y0, 0.0)
    nk = NKParams(max_newton_iters=10, max_krylov_iters=20, restart=20,
                  newton_tol=1e-9, krylov_tol=1e-3)
    dt, n_steps = 0.5, 4

    y, newton, krylov = y0, 0, 0
    for i in range(n_steps):
        y, stats = cn_step(model, y, i * dt, dt, IdentityPreconditioner(), nk)
        newton += int(stats.newton_iters)
        krylov += int(stats.lin_iters)

    out = integrate_fixed_dt(model, y0, 0.0, n_steps * dt, dt, method=IntegratorType.CN,
                             nk_params=nk, return_status=True, return_stats=True)
    assert len(out) == 5
    totals = out[4]
    assert newton > 0 and krylov > 0
    assert int(totals.newton_iters) == newton
    assert int(totals.lin_iters) == krylov

    out = integrate_fixed_dt(model, y0, 0.0, n_steps * 1e-4, 1e-4, method=IntegratorType.RK4,
                             return_stats=True)
    assert len(out) == 4
    assert int(out[3].newton_iters) == 0 and int(out[3].lin_iters) == 0


class Recorder:
    """Counts the traces of prepare, and returns the FFT preconditioner."""
    name = 'recorder'

    def __init__(self, inner):
        self.inner, self.states = inner, []

    def prepare(self, context):
        self.states.append(context.state)
        return self.inner

    def apply(self, r, context):
        raise AssertionError('apply of the unprepared object must not be used')


def backward_euler_problem():
    grid = Grid2D.uniform(16, 16, 0.0, 2.5, 0.0, 2.5)
    model, cache, _ = create_gray_scott_periodic_fft(grid)
    x, y = grid.meshgrid(include_ghost=True)
    q = jnp.exp(-8.0 * ((x - 1.25) ** 2 + (y - 1.25) ** 2))
    y0 = model.apply_bcs({'u': 1.0 - 0.5 * q, 'v': 0.25 * q}, 0.0)
    residual = create_implicit_residual(model, y0, 0.5, 0.5, method='be')
    return model, y0, residual, create_fft_preconditioner({'u': 'Du', 'v': 'Dv'}, cache)


def test_prepare_runs_once_with_the_start_value():
    model, y0, residual, inner = backward_euler_problem()
    recorder = Recorder(inner)
    result = newton_krylov_solve(residual, y0, model.grid, model.params, preconditioner=recorder, dt=0.5)
    plain = newton_krylov_solve(residual, y0, model.grid, model.params, preconditioner=inner, dt=0.5)
    assert int(result.stats.newton_iters) > 1
    assert len(recorder.states) == 1
    for name in y0:
        np.testing.assert_array_equal(np.asarray(recorder.states[0][name]), np.asarray(y0[name]))
        np.testing.assert_array_equal(np.asarray(result.solution[name]), np.asarray(plain.solution[name]))


def test_apply_without_prepare_reads_the_start_value():
    """An existing apply-only preconditioner can read x0 from the context."""
    grid = Grid1D.uniform(1, 0.0, 1.0)
    x0 = {"u": jnp.full((grid.nx_total,), 0.5)}

    class StateAware:
        name = "state-aware"

        def apply(self, r, context):
            assert context.state is x0
            return {"u": r["u"] / (2 * context.state["u"])}

    def residual(x):
        return {"u": x["u"] ** 2 - 1.0}

    solution = newton_krylov_solve(residual, x0, grid, {}, preconditioner=StateAware())
    assert bool(solution.stats.converged)
    np.testing.assert_allclose(solution.solution["u"], 1.0, rtol=0, atol=1e-8)
