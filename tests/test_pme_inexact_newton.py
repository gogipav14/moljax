"""Smoke tests for the experimental adaptive inexact-Newton PME harness."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import pytest

from moljax.experimental.node_centered import NodeCenteredDirichletGrid
from moljax.experimental.nonlinear_diffusion import barenblatt
from moljax.experimental.pme_inexact_newton import (
    InexactNewtonConfig,
    PMEBackwardEulerProblem,
    solve_pme_inexact_newton,
)


def _wide_state(grid: NodeCenteredDirichletGrid) -> jax.Array:
    """Return the m=2 wide-front state without importing a benchmark module."""
    return barenblatt(grid.x_coords() / 3.0, 0.1, 2.0, b=1.0)


def test_inexact_newton_adapts_forcing_and_reaches_the_same_root() -> None:
    """Adaptive forcing remains non-vacuous and preconditioner-independent."""
    grid = NodeCenteredDirichletGrid.uniform(64, -4.0, 4.0)
    previous = _wide_state(grid)
    problem = PMEBackwardEulerProblem(previous, grid, 2.0, 2.0e-2, 1.0e-5)
    config = InexactNewtonConfig(
        nonlinear_tolerance=1.0e-8,
        max_newton_iters=20,
        max_gmres_iters=128,
    )
    results = {
        method: solve_pme_inexact_newton(problem, method=method, config=config)
        for method in ("tau_blend", "frozen_mean", "frozen_bulk", "identity")
    }

    reference = results["tau_blend"].solution
    for result in results.values():
        assert result.converged
        assert result.final_residual_norm <= config.nonlinear_tolerance
        assert all(step.forcing_target_met for step in result.steps)
        for step in result.steps:
            expected = abs(step.residual_norm_after - step.linear_model_residual_norm)
            expected /= step.residual_norm_before
            safe = step.eta ** ((1.0 + 5.0**0.5) / 2.0)
            if safe > config.ew_safeguard_threshold:
                expected = max(expected, safe)
            assert step.next_eta == pytest.approx(
                max(config.eta_min, min(config.eta_max, expected))
            )
        assert [step.next_eta for step in result.steps[:-1]] == [
            step.eta for step in result.steps[1:]
        ]
        assert jnp.linalg.norm(result.solution - reference) <= 1.0e-7 * jnp.linalg.norm(reference)


def test_inexact_newton_gmres_breakdown_is_relative_to_the_column_scale() -> None:
    """A small but healthy Arnoldi column is not a breakdown.

    With dt = 1e-10 the identity-preconditioned Jacobian is I plus a tiny
    perturbation, so every Arnoldi subdiagonal is far below sqrt(eps) while
    GMRES still has progress to make.  An absolute sqrt(eps) threshold stopped
    after one iteration at a relative residual near 4e-9.
    """
    grid = NodeCenteredDirichletGrid.uniform(8, -1.0, 1.0)
    previous = jnp.linspace(0.1, 1.0, grid.nx, dtype=jnp.float64)
    problem = PMEBackwardEulerProblem(previous, grid, 2.0, 1.0e-10, 1.0e-5)
    config = InexactNewtonConfig(
        nonlinear_tolerance=1.0e-14,
        max_newton_iters=4,
        max_gmres_iters=16,
        eta_initial=1.0e-10,
    )
    result = solve_pme_inexact_newton(problem, method="identity", config=config)
    assert result.converged
    assert result.final_residual_norm <= config.nonlinear_tolerance
    assert all(step.forcing_target_met for step in result.steps)



@pytest.mark.parametrize(("start", "backtracks", "step_length"), [(0.9, 0, 1.0), (0.5, 1, 0.5)])
def test_line_search_tests_full_step_and_final_halving(start, backtracks, step_length):
    class Cubic:
        dt = 0.02
        grid = NodeCenteredDirichletGrid.uniform(8, -1.0, 1.0)
        previous_state = jnp.full((grid.nx,), start)

        def residual(self, state):
            return state**3 - 1.0

        def jacobian_action(self, state, vector):
            return 3.0 * state**2 * vector

    result = solve_pme_inexact_newton(
        Cubic(),
        method="identity",
        config=InexactNewtonConfig(max_newton_iters=1, max_backtracks=backtracks),
    )
    assert result.steps[0].step_length == step_length
    assert not result.converged
    assert result.status == "max_newton_iters"


class _ScalarNewton:
    dt = 0.02
    grid = NodeCenteredDirichletGrid.uniform(8, -1.0, 1.0)

    def __init__(self, value=1.1, *, jacobian_scale=1.0):
        self.previous_state = jnp.full((self.grid.nx,), value)
        self.jacobian_scale = jacobian_scale

    def residual(self, state):
        return state**3 - 1.0

    def jacobian_action(self, state, vector):
        return self.jacobian_scale * 3.0 * state**2 * vector


def test_newton_rejects_nonfinite_residual_and_gmres_action() -> None:
    with pytest.raises(FloatingPointError, match="initial Newton residual is non-finite"):
        solve_pme_inexact_newton(_ScalarNewton(float("nan")), method="identity")
    with pytest.raises(FloatingPointError, match="GMRES Arnoldi action is non-finite"):
        solve_pme_inexact_newton(_ScalarNewton(jacobian_scale=float("nan")), method="identity")


def test_gmres_failure_reports_the_forcing_target() -> None:
    with pytest.raises(RuntimeError, match="GMRES did not meet the Eisenstat--Walker forcing target"):
        solve_pme_inexact_newton(_ScalarNewton(jacobian_scale=0.0), method="identity")


def test_line_search_rejects_a_bad_full_step_with_no_backtracks() -> None:
    with pytest.raises(RuntimeError, match="Newton line search failed"):
        solve_pme_inexact_newton(
            _ScalarNewton(0.5), method="identity", config=InexactNewtonConfig(max_backtracks=0)
        )


def test_fixed_tight_forcing_recovers_quadratic_newton_convergence() -> None:
    result = solve_pme_inexact_newton(
        _ScalarNewton(),
        method="identity",
        config=InexactNewtonConfig(
            eta_initial=1e-10, eta_min=1e-10, eta_max=1e-10, nonlinear_tolerance=1e-14,
        ),
    )
    assert result.status == "converged"
    assert len(result.steps) >= 3
    for step in result.steps[:3]:
        ratio = step.residual_norm_after / step.residual_norm_before**2
        assert 0.05 < ratio < 0.2
        assert step.gmres_iterations == 1
