"""Tests of the mean-field inverse and its integration with the Newton solver."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from moljax.core.bc import FieldBCSpec
from moljax.core.fft_solvers import create_fft_cache, create_fft_cache_2d_rfft
from moljax.core.grid import Grid1D, Grid2D
from moljax.core.model import (
    MOLModel,
    create_schnakenberg_periodic_fft,
)
from moljax.core.newton_krylov import NKParams, create_implicit_residual, newton_krylov_solve
from moljax.core.operators import LinearOp, NonlinearOp, laplacian_1d, laplacian_2d
from moljax.core.preconditioners import (
    FFTDiffusionPreconditioner,
    PrecondContext,
    create_fft_preconditioner,
)
from moljax.experimental.mean_field import create_mean_field_preconditioner

KEYS = {'u': 'Du', 'v': 'Dv'}


def linear_reaction_model(matrix, diffusivities, grid):
    """u_t = D Laplacian(u) + A u: the preconditioner is then the exact inverse."""
    names = tuple('abcdef'[:len(diffusivities)])
    params = {'D' + n: d for n, d in zip(names, diffusivities, strict=True)}
    laplacian = laplacian_1d if isinstance(grid, Grid1D) else laplacian_2d
    model = MOLModel(
        grid=grid,
        bc_spec={n: FieldBCSpec.periodic() for n in names},
        params=params | {'dtype': jnp.float64},
        linear_ops=(LinearOp('diffusion', lambda s, g, t, p: {n: p['D' + n] * laplacian(s[n], g) for n in names}),),
        nonlinear_ops=(NonlinearOp('reaction', lambda s, g, t, p: {
            n: sum(matrix[i][j] * s[m] for j, m in enumerate(names)) for i, n in enumerate(names)}),),
    )
    return model, {n: 'D' + n for n in names}


def random_state(model, seed=0):
    rng = np.random.default_rng(seed)
    grid = model.grid
    shape = (grid.nx,) if isinstance(grid, Grid1D) else (grid.ny, grid.nx)
    state = {n: jnp.pad(jnp.asarray(rng.normal(size=shape)), grid.n_ghost) for n in model.bc_spec}
    return model.apply_bcs(state, 0.0)


def dense_solution(model, matrix, diffusivities, rhs, dt):
    """Solve (I - dt (D L + A)) x = rhs with a dense matrix built from the model's own Laplacian."""
    grid = model.grid
    interior = grid.interior_slice
    names = tuple(rhs)
    laplacian = laplacian_1d if isinstance(grid, Grid1D) else laplacian_2d
    shape = rhs[names[0]][interior].shape
    n = int(np.prod(shape))

    def column(e):
        padded = {m: jnp.pad(e.reshape(shape), grid.n_ghost) for m in names}
        return laplacian(model.apply_bcs(padded, 0.0)[names[0]], grid)[interior].ravel()

    lap = np.asarray(jax.vmap(column)(jnp.eye(n))).T
    system = np.eye(n * len(names)) - dt * (np.kron(np.diag(diffusivities), lap) + np.kron(np.asarray(matrix), np.eye(n)))
    flat = np.concatenate([np.asarray(rhs[m][interior]).ravel() for m in names])
    return np.linalg.solve(system, flat).reshape(len(names), *shape)


@pytest.mark.parametrize('create_cache', [create_fft_cache, create_fft_cache_2d_rfft])
@pytest.mark.parametrize('matrix, diffusivities', [
    ([[2.0, -5.0], [3.0, -4.0]], [0.3, 1.7]),
    ([[1.0, -2.0, 0.5], [0.0, -30.0, 4.0], [2.0, 1.0, -300.0]], [0.4, 0.0, 1.1]),
])
def test_exact_for_a_linear_reaction_in_2d(matrix, diffusivities, create_cache):
    grid = Grid2D.uniform(6, 7, 0.0, 1.0, 0.0, 1.5)
    model, keys = linear_reaction_model(matrix, diffusivities, grid)
    M = create_mean_field_preconditioner(model, create_cache(grid, jnp.float64), keys)
    r = random_state(model)
    context = PrecondContext(grid=grid, dt=0.05, params=model.params, state=random_state(model, 1))
    x = M.prepare(context).apply(r, context)
    expected = dense_solution(model, matrix, diffusivities, r, 0.05)
    for i, name in enumerate(r):
        np.testing.assert_allclose(np.asarray(x[name][grid.interior_slice]), expected[i], rtol=1e-10, atol=1e-12)


def test_exact_for_a_linear_reaction_in_1d():
    grid = Grid1D.uniform(9, 0.0, 1.0)
    matrix, diffusivities = [[2.0, -5.0], [3.0, -4.0]], [0.3, 1.7]
    model, keys = linear_reaction_model(matrix, diffusivities, grid)
    M = create_mean_field_preconditioner(model, create_fft_cache(grid, jnp.float64), keys)
    r = random_state(model)
    context = PrecondContext(grid=grid, dt=0.05, params=model.params, state=r)
    x = M.prepare(context).apply(r, context)
    expected = dense_solution(model, matrix, diffusivities, r, 0.05)
    for i, name in enumerate(r):
        np.testing.assert_allclose(np.asarray(x[name][grid.interior_slice]), expected[i], rtol=1e-10, atol=1e-12)


def test_without_a_reaction_it_is_the_fft_preconditioner():
    grid = Grid2D.uniform(8, 8, 0.0, 1.0, 0.0, 1.0)
    model, keys = linear_reaction_model([[0.0, 0.0], [0.0, 0.0]], [0.3, 1.7], grid)
    model = replace(model, nonlinear_ops=())
    cache = create_fft_cache(grid, jnp.float64)
    r = random_state(model)
    context = PrecondContext(grid=grid, dt=0.05, params=model.params, state=r)
    x = create_mean_field_preconditioner(model, cache, keys).apply(r, context)
    expected = create_fft_preconditioner(keys, cache).apply(r, context)
    for name in r:
        np.testing.assert_allclose(np.asarray(x[name]), np.asarray(expected[name]), rtol=1e-12, atol=1e-14)


def test_mean_jacobian_against_the_analytic_one():
    """Schnakenberg: J = gamma [[-1 + 2uv, u^2], [-2uv, -u^2]], averaged over the interior."""
    grid = Grid2D.uniform(8, 8, 0.0, 1.0, 0.0, 1.0)
    model, cache, _ = create_schnakenberg_periodic_fft(grid)
    state = random_state(model)
    state = {k: v.at[0, 0].set(1e6) for k, v in state.items()}  # a ghost entry must not count
    M = create_mean_field_preconditioner(model, cache, KEYS)
    got = M.mean_jacobian(PrecondContext(grid=grid, dt=0.1, params=model.params, state=state))
    u, v = (np.asarray(state[k][grid.interior_slice]) for k in 'uv')
    expected = 1000.0 * np.array([[np.mean(-1 + 2 * u * v), np.mean(u**2)], [np.mean(-2 * u * v), -np.mean(u**2)]])
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-12)


def test_a_singular_mode_falls_back_to_diffusion():
    """With J = 1/dt the constant mode of I - dt (D L + J) is zero."""
    grid = Grid2D.uniform(6, 6, 0.0, 1.0, 0.0, 1.0)
    model, keys = linear_reaction_model([[20.0]], [0.3], grid)
    M = create_mean_field_preconditioner(model, create_fft_cache(grid, jnp.float64), keys)
    context = PrecondContext(grid=grid, dt=0.05, params=model.params, state=random_state(model))
    ones = {'a': jnp.ones_like(context.state['a'])}
    x = M.prepare(context).apply(ones, context)
    np.testing.assert_allclose(np.asarray(x['a']), 1.0, rtol=1e-12)


def test_float32_state_with_the_default_cache():
    grid = Grid2D.uniform(8, 8, 0.0, 1.0, 0.0, 1.0)
    model, cache, _ = create_schnakenberg_periodic_fft(grid)
    state = {k: v.astype(jnp.float32) for k, v in random_state(model).items()}
    context = PrecondContext(grid=grid, dt=0.01, params=model.params, state=state)
    x = create_mean_field_preconditioner(model, cache, KEYS).prepare(context).apply(state, context)
    assert all(v.dtype == jnp.float32 for v in x.values())


def test_homogeneous_state_needs_one_krylov_iteration():
    """At a homogeneous state the mean Jacobian is the Jacobian, so the first solve is exact."""
    grid = Grid2D.uniform(16, 16, 0.0, 1.0, 0.0, 1.0)
    model, cache, _ = create_schnakenberg_periodic_fft(grid)
    y0 = {'u': jnp.full((18, 18), 1.0), 'v': jnp.full((18, 18), 0.9)}
    noise = random_state(model)
    residual = create_implicit_residual(model, y0, 0.01, 0.01, method='be')

    def shifted(y):
        return {k: v - 1e-3 * noise[k] for k, v in residual(y).items()}

    nk = NKParams(max_newton_iters=1)
    mean_field = newton_krylov_solve(shifted, y0, grid, model.params, dt=0.01, nk_params=nk,
                                     preconditioner=create_mean_field_preconditioner(model, cache, KEYS))
    diffusion = newton_krylov_solve(shifted, y0, grid, model.params, dt=0.01, nk_params=nk,
                                    preconditioner=FFTDiffusionPreconditioner(field_diffusivity_keys=KEYS, fft_cache=cache))
    assert int(mean_field.stats.lin_iters) <= 2
    assert int(diffusion.stats.lin_iters) > 5


def test_requires_periodic_boundaries_and_a_start_state():
    grid = Grid1D.uniform(6, 0.0, 1.0)
    model, keys = linear_reaction_model([[1.0]], [0.3], grid)
    cache = create_fft_cache(grid, jnp.float64)
    with pytest.raises(ValueError, match="requires periodic boundaries"):
        create_mean_field_preconditioner(
            replace(model, bc_spec={"a": FieldBCSpec.dirichlet()}), cache, keys,
        )
    preconditioner = create_mean_field_preconditioner(model, cache, keys)
    with pytest.raises(ValueError, match="requires a Newton start state"):
        preconditioner.prepare(PrecondContext(grid, 0.01, model.params))
