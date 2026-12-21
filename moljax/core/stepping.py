"""
Time stepping schemes for MOL-JAX.

This module provides time integration methods:
- Explicit: Euler, SSPRK3, RK4
- Implicit: BE, CN, BDF2 (using Newton-Krylov)
- IMEX: Strang splitting and IMEX-Euler (diffusion implicit via FFT, reaction explicit)
- Adaptive integration via JIT-friendly lax.while_loop

Design decisions:
- All integrators are pure functions suitable for JIT
- Method selection via IntEnum + lax.switch (no recompilation)
- Adaptive stepping uses static-shape output buffers
- Error estimation via step doubling or embedded pairs
- Accept/reject logic via lax.cond (no Python branching)
- IMEX integrators use FFT for implicit diffusion, explicit RK for reactions
"""

from collections.abc import Callable
from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from moljax.core.bc import BCType
from moljax.core.dt_policy import (
    CFLParams,
    ControllerState,
    PIDParams,
    compute_error_order,
    create_initial_controller_state,
    heisenberg_cfl_dt,
    propose_dt,
)
from moljax.core.model import (
    CompiledDriverCache,
    MOLModel,
    state_cache_key,
    static_cache_key,
)

# Re-exported: the drivers this clears are the integrators' own, so this
# module is where a caller (or a test counting compilations) will look for
# it. The registry itself lives with the identity helpers in model.
from moljax.core.model import clear_compiled_drivers as clear_compiled_drivers
from moljax.core.newton_krylov import (
    NKParams,
    NKStats,
    _rhs_like,
    bdf2_alpha0,
    create_bdf2_residual,
    create_implicit_residual,
    newton_krylov_solve,
)
from moljax.core.preconditioners import IdentityPreconditioner, Preconditioner
from moljax.core.state import (
    StateDict,
    scaled_error_norm,
    tree_add,
    tree_axpy,
    tree_norm_inf,
    tree_scale,
    tree_sub,
    tree_zeros_like,
)
from moljax.core.utils import (
    StatusCode,
    allocate_scalar_history,
    allocate_state_history,
    get_interior,
    is_finite,
    save_to_history,
)


class IntegratorType(IntEnum):
    """Time integrator types."""
    EULER = 0
    SSPRK3 = 1
    RK4 = 2
    BE = 3          # Backward Euler
    CN = 4          # Crank-Nicolson
    BDF2 = 5
    IMEX_EULER = 6  # IMEX with Euler for reaction, implicit diffusion
    IMEX_STRANG = 7 # IMEX Strang splitting (2nd order)


# =============================================================================
# Explicit Integrators
# =============================================================================

def euler_step(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float
) -> StateDict:
    """
    Forward Euler step: y_{n+1} = y_n + dt * F(y_n, t_n).

    First-order accurate. Simple but conditionally stable.

    Args:
        model: MOLModel with rhs method
        y: Current state (with BCs applied)
        t: Current time
        dt: Time step

    Returns:
        New state at t + dt
    """
    F = model.rhs(y, t)
    return tree_axpy(y, dt, F)


def ssprk3_step(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float
) -> StateDict:
    """
    Strong Stability Preserving RK3 (Shu-Osher form).

    Third-order accurate. Good for hyperbolic problems.

    Stage 1: y1 = y + dt * F(y, t)
    Stage 2: y2 = 3/4*y + 1/4*y1 + 1/4*dt*F(y1, t+dt)
    Stage 3: y_new = 1/3*y + 2/3*y2 + 2/3*dt*F(y2, t+dt/2)

    Args:
        model: MOLModel with rhs method
        y: Current state
        t: Current time
        dt: Time step

    Returns:
        New state at t + dt
    """
    # Stage 1
    F0 = model.rhs(y, t)
    y1 = tree_axpy(y, dt, F0)

    # Stage 2
    F1 = model.rhs(y1, t + dt)
    y2 = tree_add(tree_scale(y, 0.75), tree_scale(y1, 0.25))
    y2 = tree_axpy(y2, 0.25 * dt, F1)

    # Stage 3
    F2 = model.rhs(y2, t + 0.5 * dt)
    y_new = tree_add(tree_scale(y, 1.0 / 3.0), tree_scale(y2, 2.0 / 3.0))
    y_new = tree_axpy(y_new, 2.0 / 3.0 * dt, F2)

    return y_new


def rk4_step(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float
) -> StateDict:
    """
    Classical 4th-order Runge-Kutta.

    k1 = F(y, t)
    k2 = F(y + dt/2*k1, t + dt/2)
    k3 = F(y + dt/2*k2, t + dt/2)
    k4 = F(y + dt*k3, t + dt)
    y_new = y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    Args:
        model: MOLModel with rhs method
        y: Current state
        t: Current time
        dt: Time step

    Returns:
        New state at t + dt
    """
    k1 = model.rhs(y, t)
    k2 = model.rhs(tree_axpy(y, 0.5 * dt, k1), t + 0.5 * dt)
    k3 = model.rhs(tree_axpy(y, 0.5 * dt, k2), t + 0.5 * dt)
    k4 = model.rhs(tree_axpy(y, dt, k3), t + dt)

    # y_new = y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    update = tree_add(k1, tree_scale(k2, 2.0))
    update = tree_add(update, tree_scale(k3, 2.0))
    update = tree_add(update, k4)

    return tree_axpy(y, dt / 6.0, update)


# =============================================================================
# Implicit Integrators
# =============================================================================

# _newton_start rejects a predictor whose max-abs exceeds this many times
# the max-abs of y. Explicit Euler is only conditionally stable, so past the
# explicit CFL limit the Nyquist mode is amplified rather than damped: at
# 100x the limit the amplification factor for diffusion is about -199 (far
# past this threshold), while at 5x the limit it is only about 10 (this
# threshold's own value), which is why 5x is not also rejected: the point is
# to catch a badly amplified predictor, not a merely stiff step.
_NEWTON_PREDICTOR_MAX_GROWTH = 10.0


def _predictor_is_valid(model: MOLModel, y_pred: StateDict, y: StateDict) -> jnp.ndarray:
    """
    Whether a Newton-start predictor is finite and not wildly amplified.

    The growth test is a ratio, max-abs(y_pred) <= growth * max-abs(y),
    rather than an absolute floor on max-abs(y_pred): an absolute floor
    would make the guard depend on the state's units (a field measured in
    different units would trip a fixed floor at a different physical
    amplification), where the ratio test does not.

    A pure ratio test has its own failure at y = 0: a cold start with only
    an external source term (y = 0, F(y, t) != 0) makes
    growth * max-abs(y) exactly 0, so any nonzero, perfectly finite
    predictor was rejected and the step fell back to y = 0 again, discarding
    the only informative predictor available. The ratio test is now skipped
    when max-abs(y) is exactly 0, accepting any finite predictor there
    instead; away from y = 0 the test is unchanged.
    """
    norm_y = tree_norm_inf(y, model.grid)
    norm_pred = tree_norm_inf(y_pred, model.grid)
    finite = is_finite(y_pred)
    not_amplified = jnp.logical_or(
        norm_y == 0.0, norm_pred <= _NEWTON_PREDICTOR_MAX_GROWTH * norm_y
    )
    return jnp.logical_and(finite, not_amplified)


def _newton_start(model: MOLModel, y: StateDict, t: float, dt: float) -> StateDict:
    """
    Explicit-Euler predictor for the implicit steps, falling back to y.

    The predictor is only a Newton start, but a right-hand side that is
    singular at t and finite at t + dt (a forcing term like t^(-1/2), or an
    overflow in dt * F) makes it non-finite, and Newton seeded with inf
    returns NaN even though the implicit step itself is well posed. The
    predictor is kept rather than replaced by y, because Newton and GMRES
    iteration counts depend on the initial residual.

    A finite predictor can still be badly wrong: at dt well past the
    explicit CFL limit, explicit Euler amplifies the Nyquist mode instead of
    damping it, and Newton seeded with an oscillatory, wildly overscaled
    predictor wastes iterations undoing the overshoot rather than benefiting
    from a good start. See _predictor_is_valid for the growth guard and
    _NEWTON_PREDICTOR_MAX_GROWTH for the threshold and why it is 10x rather
    than tighter.
    """
    y_pred = euler_step(model, y, t, dt)
    # A float64 t can widen the predictor of a float32 state. The two
    # branches of the lax.cond need the same dtype, so each field takes
    # the dtype of the matching field of y. A same-dtype predictor is
    # unchanged.
    y_pred = _rhs_like(y_pred, y)
    return lax.cond(_predictor_is_valid(model, y_pred, y), lambda: y_pred, lambda: y)


def _bdf2_predictor(
    model: MOLModel, y: StateDict, y_prev: StateDict, dt: float, dt_prev: float
) -> StateDict:
    """
    Ratio-aware BDF2 predictor: (1+w) y_n - w y_{n-1}, w = dt/dt_prev.

    This is linear extrapolation through (t_n - dt_prev, y_prev) and
    (t_n, y), evaluated at t_n + dt; it reduces to 2 y_n - y_{n-1} only at
    a constant step (w = 1). The constant-step formula silently assumes
    w = 1 at every ratio: at w = 0.1 on y' = -y (y_prev = 1 at t = 0,
    y = exp(-1) at t = 1) it predicts -0.264, the wrong sign, while
    (1+w) y_n - w y_{n-1} gives 0.305 against the exact 0.333 at t = 1.1
    (8.5 percent). A linear problem hides this: Newton takes the same one
    step to the exact solution from either start. A nonlinear residual's
    first evaluation does not, so a badly signed predictor costs the
    iterations this fixes.

    Guarded the same way as _newton_start (see _predictor_is_valid): fall
    back to y if the predictor is not finite or is wildly amplified.
    """
    omega = dt / dt_prev
    y_pred = tree_axpy(tree_scale(y, 1.0 + omega), -omega, y_prev)
    return lax.cond(_predictor_is_valid(model, y_pred, y), lambda: y_pred, lambda: y)


def be_step(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float,
    preconditioner: Preconditioner | None = None,
    nk_params: NKParams | None = None
) -> tuple[StateDict, NKStats]:
    """
    Backward Euler step: y_{n+1} = y_n + dt * F(y_{n+1}, t_{n+1}).

    First-order accurate but A-stable (unconditionally stable for linear).
    Solves nonlinear system using Newton-Krylov.

    Args:
        model: MOLModel with rhs method
        y: Current state
        t: Current time
        dt: Time step
        preconditioner: Optional preconditioner for NK solver
        nk_params: Newton-Krylov parameters

    Returns:
        Tuple of (new_state, nk_stats)
    """
    t_new = t + dt

    # Create residual: R(y_new) = y_new - y - dt * F(y_new, t_new)
    residual_fn = create_implicit_residual(model, y, t_new, dt, method="be")

    # Initial guess: explicit Euler, guarded by _newton_start
    y_init = _newton_start(model, y, t, dt)

    # Solve
    result = newton_krylov_solve(
        residual_fn=residual_fn,
        x0=y_init,
        grid=model.grid,
        params=model.params,
        preconditioner=preconditioner,
        nk_params=nk_params,
        dt=dt
    )

    return result.solution, result.stats


def cn_step(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float,
    preconditioner: Preconditioner | None = None,
    nk_params: NKParams | None = None
) -> tuple[StateDict, NKStats]:
    """
    Crank-Nicolson step: y_{n+1} = y_n + dt/2 * (F(y_n, t_n) + F(y_{n+1}, t_{n+1})).

    Second-order accurate and A-stable.

    Args:
        model: MOLModel with rhs method
        y: Current state
        t: Current time
        dt: Time step
        preconditioner: Optional preconditioner
        nk_params: Newton-Krylov parameters

    Returns:
        Tuple of (new_state, nk_stats)
    """
    t_new = t + dt

    # Create residual for CN
    residual_fn = create_implicit_residual(model, y, t_new, dt, method="cn")

    # Initial guess: explicit Euler, guarded by _newton_start
    y_init = _newton_start(model, y, t, dt)

    # Solve. CN's Jacobian is I - (dt/2)*F'(y_new), so the preconditioner
    # must see dt/2, not the outer dt: a linear FFT diffusion preconditioner
    # built from the wrong step only approximately inverts the Jacobian
    # (measured eigenvalues in [0.6, 1.0] at dt*D = 1 instead of exactly 1).
    result = newton_krylov_solve(
        residual_fn=residual_fn,
        x0=y_init,
        grid=model.grid,
        params=model.params,
        preconditioner=preconditioner,
        nk_params=nk_params,
        dt=dt,
        precond_dt=dt / 2.0
    )

    return result.solution, result.stats


def bdf2_step(
    model: MOLModel,
    y: StateDict,
    y_prev: StateDict,
    t: float,
    dt: float,
    dt_prev: float,
    preconditioner: Preconditioner | None = None,
    nk_params: NKParams | None = None
) -> tuple[StateDict, NKStats]:
    """
    BDF2 step (variable step size).

    Second-order accurate and A-stable.

    Args:
        model: MOLModel with rhs method
        y: Current state (y_n)
        y_prev: Previous state (y_{n-1})
        t: Current time
        dt: Current time step
        dt_prev: Previous time step
        preconditioner: Optional preconditioner
        nk_params: Newton-Krylov parameters

    Returns:
        Tuple of (new_state, nk_stats)
    """
    t_new = t + dt

    # Create residual for BDF2
    residual_fn = create_bdf2_residual(model, y, y_prev, t_new, dt, dt_prev)

    # Initial guess: ratio-aware linear extrapolation (see _bdf2_predictor)
    y_init = _bdf2_predictor(model, y, y_prev, dt, dt_prev)

    # Solve. BDF2's Jacobian is alpha0*I - dt*F'(y_new) (alpha0 = 1.5 at a
    # constant step), so the preconditioner must see dt/alpha0 and its
    # output must be scaled by 1/alpha0 to approximate J^-1; passing the raw
    # dt alone left measured eigenvalues in [1.1, 1.5] instead of exactly 1.
    alpha0 = bdf2_alpha0(dt, dt_prev)
    result = newton_krylov_solve(
        residual_fn=residual_fn,
        x0=y_init,
        grid=model.grid,
        params=model.params,
        preconditioner=preconditioner,
        nk_params=nk_params,
        dt=dt,
        precond_dt=dt / alpha0,
        precond_scale=1.0 / alpha0
    )

    return result.solution, result.stats


# =============================================================================
# IMEX Integrators
# =============================================================================

def _imex_split_is_valid(model: MOLModel, diffusivities: dict[str, float]) -> None:
    """
    Reject a model the FFT diffusion split cannot represent.

    The split inverts (I - dt D Delta) with Delta the periodic discrete
    Laplacian, built from the FFT symbol
    (2 cos(k dx) - 2)/dx^2 + (2 cos(k dy) - 2)/dy^2, which is the symbol of
    the same second-difference stencil the models' own Laplacian operators
    use. That identification only holds on a periodic field: on a Dirichlet
    or Neumann field the FFT solve inverts an operator the model does not
    have, and the explicit part below would subtract a diffusion term that
    is not the one being treated implicitly. A per-field diffusivity is not
    ambiguous (Gray-Scott's Du and Dv are handled independently, field by
    field), so only the boundary conditions and unknown field names are
    checked here.

    Raised at the stepper's Python level, so it fires once per trace rather
    than silently producing a wrong step.
    """
    for name, D in diffusivities.items():
        if D <= 0:
            continue
        if name not in model.bc_spec:
            raise ValueError(
                f"diffusivities names field {name!r}, which the model does not have "
                f"(its fields are {sorted(model.bc_spec)}); the IMEX split cannot tell "
                f"which field's diffusion it is meant to treat implicitly"
            )
        kind = model.bc_spec[name].kind
        if kind != BCType.PERIODIC:
            raise ValueError(
                f"the IMEX FFT diffusion split needs periodic boundary conditions, but "
                f"field {name!r} has {BCType(kind).name} and diffusivity {D}. The split "
                f"inverts the periodic discrete Laplacian, which is not the operator the "
                f"model applies at a {BCType(kind).name} boundary; use a non-periodic "
                f"solver, or pass diffusivities without {name!r} and let the field's "
                f"diffusion be integrated explicitly"
            )


def _split_equals_model_diffusion(model: MOLModel, diffusivities: dict[str, float]) -> bool:
    """
    Whether the IMEX split removes exactly the linear part of the model.

    True only when the model states that its linear operators are
    D * Laplacian (metadata['linear_ops_are_fft_diffusion']), names the
    parameter that holds D for each field
    (metadata['fft_diffusion_params'], for example {'u': 'Du', 'v': 'Dv'}),
    and each value of ``diffusivities`` is equal to the current value of
    that parameter in model.params.

    The comparison uses model.params, which is what the linear operators
    read, and not metadata['diffusivities']. A factory returns that
    dictionary to the caller, so a caller who changes the split in place
    would change the two sides of a comparison with it and get the direct
    path for a split that does not match the model.

    A value that is not concrete (a tracer) gives False: the general path
    is always correct.
    """
    if not model.metadata.get("linear_ops_are_fft_diffusion", False):
        return False
    names = model.metadata.get("fft_diffusion_params")
    if not names or set(names) != set(diffusivities):
        return False
    try:
        return all(
            name in model.params and float(diffusivities[field]) == float(model.params[name])
            for field, name in names.items()
        )
    except (TypeError, ValueError, jax.errors.JAXTypeError):
        return False


def _imex_explicit_rhs(
    model: MOLModel,
    y: StateDict,
    t: float,
    fft_cache,
    diffusivities: dict[str, float]
) -> StateDict:
    """
    Everything in the model's right-hand side the FFT split does not handle.

    The IMEX steppers used to take model.nonlinear_rhs as the explicit
    part, which silently assumed that a model's linear operators are
    exactly the diffusion the FFT solve inverts. That is false for
    create_advection_diffusion_model, which folds advection into the same
    LinearOp as the diffusion: with D = 0 the FFT solve was the identity,
    the explicit part was zero because the model has no nonlinear
    operators, and every IMEX step left the state exactly where it was
    while the true right-hand side had max-abs about 1 (the adaptive IMEX
    driver reported SUCCESS on a state that never moved).

    The explicit part is now model.rhs minus the diffusion the split
    treats implicitly, D * Delta y, taken with the same D and through the
    same spectral operator the Helmholtz solve inverts
    (diffusion_rhs_fft), so the two cancel to roundoff rather than to
    truncation error. For a reaction-diffusion model, whose linear
    operator is exactly D * Laplacian, the subtraction leaves the reaction
    and nothing else; for advection-diffusion it leaves the advection.

    A model with no linear operators states a right-hand side that
    contains no diffusion at all (the split's D is then the model's entire
    linear part, supplied through diffusivities rather than through an
    operator), so there is nothing to subtract and the explicit part is
    model.rhs unchanged. A model with linear operators is taken to carry
    the split's diffusion among them, which every factory in model.py
    does. Cost: one Laplacian evaluation per stage on top of the model's
    own right-hand side.
    """
    from moljax.core.fft_solvers import diffusion_rhs_fft

    if len(model.linear_ops) == 0 and len(model.nonlinear_ops) == 0:
        return tree_zeros_like(y)

    # Direct path. A model can state that its linear operators are exactly
    # the diffusion D * Laplacian, with D read from model.params (the
    # create_*_periodic_fft factories do; see _split_equals_model_diffusion).
    # When the split uses those same values, the subtraction below would
    # remove the complete linear part, so the explicit part is the nonlinear
    # part and nothing else.
    # This saves one stencil Laplacian and one FFT Laplacian for each field
    # and stage. The two paths agree to rounding.
    if _split_equals_model_diffusion(model, diffusivities):
        # model.rhs applies the boundary conditions first; do the same here.
        return model.nonlinear_rhs(model.apply_bcs(y, t), t)

    explicit = model.rhs(y, t)
    if len(model.linear_ops) == 0:
        return explicit
    return tree_sub(explicit, diffusion_rhs_fft(y, model.grid, diffusivities, fft_cache))


def imex_euler_step(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float,
    fft_cache,
    diffusivities: dict[str, float]
) -> StateDict:
    """
    IMEX Euler step: diffusion implicit (FFT), everything else explicit.

    The split is:
    1. Compute the explicit part E(y, t): the model's right-hand side
       minus the diffusion the FFT solve treats implicitly
       (see _imex_explicit_rhs)
    2. Form RHS: y + dt * E(y, t)
    3. Solve (I - dt * D * Δ) y_new = RHS for each diffusive field

    First-order accurate overall.

    Args:
        model: MOLModel with diffusion and reaction terms
        y: Current state (with BCs applied)
        t: Current time
        dt: Time step
        fft_cache: Precomputed FFT cache for diffusion solve
        diffusivities: Dict mapping field name to diffusion coefficient

    Returns:
        New state at t + dt

    Raises:
        ValueError: if the model's boundary conditions or field names make
            the split ill-defined (see _imex_split_is_valid)
    """
    from moljax.core.fft_solvers import apply_diffusion_inverse_fft

    _imex_split_is_valid(model, diffusivities)

    # Apply boundary conditions
    y = model.apply_bcs(y, t)

    # Explicit part: everything the implicit diffusion solve does not do
    N = _imex_explicit_rhs(model, y, t, fft_cache, diffusivities)

    # Form RHS for diffusion solve: y + dt * N
    rhs = tree_axpy(y, dt, N)

    # Solve (I - dt * D * Δ) y_new = rhs using FFT
    y_new = apply_diffusion_inverse_fft(rhs, model.grid, dt, diffusivities, fft_cache)

    # Apply boundary conditions to result
    y_new = model.apply_bcs(y_new, t + dt)

    return y_new


def _imex_heun_explicit_step(
    model: MOLModel,
    y_star: StateDict,
    t: float,
    dt: float,
    fft_cache,
    diffusivities: dict[str, float]
) -> StateDict:
    """
    The explicit part of one IMEX-Strang step: Heun's method over [t, t + dt].

    y** = y* + dt/2 * (E(y*, t) + E(y* + dt * E(y*, t), t + dt)), with E from
    _imex_explicit_rhs. Boundary conditions are applied to the predictor and
    to the result.
    """
    # k1 = E(y*, t)
    R1 = _imex_explicit_rhs(model, y_star, t, fft_cache, diffusivities)

    # y_tilde = y* + dt * k1
    y_tilde = tree_axpy(y_star, dt, R1)
    y_tilde = model.apply_bcs(y_tilde, t + dt)

    # k2 = E(y_tilde, t + dt)
    R2 = _imex_explicit_rhs(model, y_tilde, t + dt, fft_cache, diffusivities)

    # y** = y* + dt/2 * (k1 + k2)
    R_avg = tree_add(R1, R2)
    y_double = tree_axpy(y_star, 0.5 * dt, R_avg)

    return model.apply_bcs(y_double, t + dt)


def imex_strang_step(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float,
    fft_cache,
    diffusivities: dict[str, float]
) -> StateDict:
    """
    IMEX Strang splitting step (2nd order).

    The split is:
    1. Half diffusion step, exact (FFT): y* = exp(dt/2 * D * Δ) y
    2. Full explicit step with Heun's method over [t, t + dt]:
       y** = y* + dt/2 * (E(y*, t) + E(y* + dt * E(y*, t), t + dt)),
       E being the model's right-hand side minus the diffusion the FFT
       half-steps already apply (see _imex_explicit_rhs)
    3. Half diffusion step, exact (FFT): y_new = exp(dt/2 * D * Δ) y**

    Strang splitting is second order only when every sub-step is at least
    second order. An earlier version took the half diffusion steps with
    backward Euler, (I - dt/2 * D * Δ)^-1, and evaluated Heun's first
    stage at t + dt/2; the backward Euler sub-steps are first order and so
    was the composition (observed orders 0.97, 0.99, 0.99 on
    u_t = u_xx - 0.3 u). The exponential is exact for the linear part and
    Heun's stages sit at the ends of the reaction interval, which gives
    orders 2.03, 2.02, 2.01 on the same problem.

    Args:
        model: MOLModel with diffusion and reaction terms
        y: Current state
        t: Current time
        dt: Time step
        fft_cache: Precomputed FFT cache
        diffusivities: Dict mapping field name to diffusion coefficient

    Returns:
        New state at t + dt

    Raises:
        ValueError: if the model's boundary conditions or field names make
            the split ill-defined (see _imex_split_is_valid)
    """
    from moljax.core.fft_solvers import apply_diffusion_exp_fft

    _imex_split_is_valid(model, diffusivities)

    dt_half = dt / 2.0

    # Apply boundary conditions
    y = model.apply_bcs(y, t)

    # Step 1: Half diffusion step (exact)
    y_star = apply_diffusion_exp_fft(y, model.grid, dt_half, diffusivities, fft_cache)
    y_star = model.apply_bcs(y_star, t + dt_half)

    # Step 2: Full explicit step using Heun's method (explicit 2nd order)
    y_double = _imex_heun_explicit_step(model, y_star, t, dt, fft_cache, diffusivities)

    # Step 3: Half diffusion step (exact)
    y_new = apply_diffusion_exp_fft(y_double, model.grid, dt_half, diffusivities, fft_cache)
    y_new = model.apply_bcs(y_new, t + dt)

    return y_new


def imex_ssprk2_step(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float,
    fft_cache,
    diffusivities: dict[str, float]
) -> StateDict:
    """
    IMEX-SSP2(2,2,2) step of Pareschi and Russo (2nd order).

    With L the diffusion operator (implicit, solved by FFT), R the
    explicit part (the model's right-hand side minus L y, see
    _imex_explicit_rhs) and gamma = 1 - 1/sqrt(2):

        U1 = (I - gamma dt L)^-1 y
        U2 = (I - gamma dt L)^-1 [y + dt R(U1, t) + (1 - 2 gamma) dt L U1]
        y_new = y + dt/2 [R(U1, t) + R(U2, t + dt)] + dt/2 [L U1 + L U2]

    Explicit tableau c = (0, 1), A = [[0, 0], [1, 0]], b = (1/2, 1/2);
    implicit tableau c = (gamma, 1 - gamma), A = [[gamma, 0],
    [1 - 2 gamma, gamma]], b = (1/2, 1/2). The implicit part is an
    L-stable DIRK and the pair is second order (Pareschi and Russo,
    J. Sci. Comput. 25, 2005).

    The scheme this replaces averaged y with a second backward Euler
    stage, y_new = y/2 + (I - dt L)^-1 (U1 + dt R(U1))/2, which pairs a
    first-order implicit part with the explicit Heun stages and converged
    at first order (observed orders 0.98, 0.99, 1.00 on u_t = u_xx - 0.3 u,
    against 1.89, 1.95, 1.98 here).

    Args:
        model: MOLModel with diffusion and reaction terms
        y: Current state
        t: Current time
        dt: Time step
        fft_cache: Precomputed FFT cache
        diffusivities: Dict mapping field name to diffusion coefficient

    Returns:
        New state at t + dt

    Raises:
        ValueError: if the model's boundary conditions or field names make
            the split ill-defined (see _imex_split_is_valid)
    """
    from moljax.core.fft_solvers import apply_diffusion_inverse_fft_with_laplacian

    _imex_split_is_valid(model, diffusivities)

    gamma = 1.0 - 1.0 / 2.0 ** 0.5

    def reaction(state, time):
        return _imex_explicit_rhs(model, state, time, fft_cache, diffusivities)

    # Apply boundary conditions
    y = model.apply_bcs(y, t)

    # Stage 1: U1 = (I - gamma dt L)^-1 y. L1 = L U1 is read off the same
    # u_hat the Helmholtz solve already computed (see
    # apply_diffusion_inverse_fft_with_laplacian), one inverse FFT reusing
    # spectral data the solve paid for anyway. An earlier version recovered
    # L1 algebraically as (U1 - y) / (gamma * dt): correct in exact
    # arithmetic, since (I - gamma dt L) U1 = y, but it subtracts nearly
    # equal states and divides by a small number, which amplifies FFT
    # roundoff badly in float32 whenever the stage update is small or dt
    # is small (error grew under dt refinement instead of shrinking).
    U1, L1 = apply_diffusion_inverse_fft_with_laplacian(
        y, model.grid, gamma * dt, diffusivities, fft_cache
    )
    U1 = model.apply_bcs(U1, t + gamma * dt)
    R1 = reaction(U1, t)

    # Stage 2: U2 = (I - gamma dt L)^-1 [y + dt R1 + (1 - 2 gamma) dt L1]
    rhs2 = tree_axpy(tree_axpy(y, dt, R1), (1.0 - 2.0 * gamma) * dt, L1)
    U2, L2 = apply_diffusion_inverse_fft_with_laplacian(
        rhs2, model.grid, gamma * dt, diffusivities, fft_cache
    )
    U2 = model.apply_bcs(U2, t + (1.0 - gamma) * dt)
    R2 = reaction(U2, t + dt)

    # Update: y + dt/2 (R1 + R2) + dt/2 (L1 + L2)
    y_new = tree_axpy(y, 0.5 * dt, tree_add(tree_add(R1, R2), tree_add(L1, L2)))
    y_new = model.apply_bcs(y_new, t + dt)

    return y_new


# =============================================================================
# Error Estimation
# =============================================================================

def estimate_error_doubling(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float,
    step_fn: Callable
) -> tuple[StateDict, StateDict]:
    """
    Estimate error using step doubling.

    Takes one full step of size dt and two half steps of size dt/2. The
    error returned is the raw difference y_half - y_full, not divided by
    (2^p - 1); callers that need a Richardson-extrapolated error must
    apply that scaling themselves using the method's order.

    Args:
        model: MOLModel
        y: Current state
        t: Current time
        dt: Time step
        step_fn: Step function (model, y, t, dt) -> y_new

    Returns:
        Tuple of (y_new, error_estimate)
    """
    # Full step
    y_full = step_fn(model, y, t, dt)

    # Two half steps
    y_half1 = step_fn(model, y, t, dt / 2.0)
    y_half2 = step_fn(model, y_half1, t + dt / 2.0, dt / 2.0)

    # Error estimate (unscaled by order factor)
    error = tree_sub(y_half2, y_full)

    # Return the more accurate solution (half steps) and error
    return y_half2, error


def estimate_error_implicit(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float,
    y_be: StateDict,
    y_cn: StateDict
) -> StateDict:
    """
    Estimate error for implicit methods by comparing BE and CN.

    Since BE is O(dt) and CN is O(dt^2), the difference is an error estimate.

    Args:
        model: MOLModel
        y: Current state
        t: Current time
        dt: Time step
        y_be: BE solution
        y_cn: CN solution

    Returns:
        Error estimate
    """
    return tree_sub(y_cn, y_be)


def estimate_error_imex_doubling(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float,
    fft_cache,
    diffusivities: dict[str, float],
    use_strang: bool = True
) -> tuple[StateDict, StateDict]:
    """
    Estimate error for IMEX methods using step doubling.

    Takes one full step of size dt and two half steps of size dt/2.

    Args:
        model: MOLModel
        y: Current state
        t: Current time
        dt: Time step
        fft_cache: FFT cache
        diffusivities: Diffusion coefficients
        use_strang: Use Strang splitting (True) or IMEX Euler (False)

    Returns:
        Tuple of (y_new, error_estimate)
    """
    if use_strang:
        def step_fn(m, y, t, dt):
            return imex_strang_step(m, y, t, dt, fft_cache, diffusivities)
    else:
        def step_fn(m, y, t, dt):
            return imex_euler_step(m, y, t, dt, fft_cache, diffusivities)

    # Full step
    y_full = step_fn(model, y, t, dt)

    # Two half steps
    y_half1 = step_fn(model, y, t, dt / 2.0)
    y_half2 = step_fn(model, y_half1, t + dt / 2.0, dt / 2.0)

    # Error estimate
    error = tree_sub(y_half2, y_full)

    # Return the more accurate solution (half steps)
    return y_half2, error


# =============================================================================
# Unified Step Function
# =============================================================================

def step_explicit(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float,
    method: int
) -> StateDict:
    """
    Take a single explicit step using specified method.

    Uses lax.switch to select method without recompilation.

    Args:
        model: MOLModel
        y: Current state
        t: Current time
        dt: Time step
        method: IntegratorType enum value (0, 1, or 2)

    Returns:
        New state
    """
    step_fns = [
        lambda: euler_step(model, y, t, dt),
        lambda: ssprk3_step(model, y, t, dt),
        lambda: rk4_step(model, y, t, dt),
    ]

    return lax.switch(method, step_fns)


def step_explicit_with_error(
    model: MOLModel,
    y: StateDict,
    t: float,
    dt: float,
    method: int
) -> tuple[StateDict, StateDict]:
    """
    Take explicit step with error estimation via step doubling.

    Args:
        model: MOLModel
        y: Current state
        t: Current time
        dt: Time step
        method: IntegratorType enum value

    Returns:
        Tuple of (new_state, error_estimate)
    """
    def euler_with_err():
        return estimate_error_doubling(model, y, t, dt, euler_step)

    def ssprk3_with_err():
        return estimate_error_doubling(model, y, t, dt, ssprk3_step)

    def rk4_with_err():
        return estimate_error_doubling(model, y, t, dt, rk4_step)

    step_fns = [euler_with_err, ssprk3_with_err, rk4_with_err]
    return lax.switch(method, step_fns)


# =============================================================================
# Adaptive Integration with lax.while_loop
# =============================================================================

def _time_dtype() -> jnp.dtype:
    """
    The dtype time is carried in, independent of the state's dtype.

    Time and state are different quantities with different dynamic
    ranges. A float32 state is a deliberate choice about the field; it is
    not a statement that the clock fits in 24 bits of mantissa. Carrying
    t in the state's dtype made a float32 run at t0 = 1e6 with dt = 0.01
    stop advancing altogether: 1e6 + 0.01 rounds back to 1e6 in float32
    (the spacing there is 0.0625), so every step returned to the same
    instant. Time therefore follows JAX's default float type, which is
    float64 when x64 is enabled and float32 when it is not.

    When x64 is off there is no wider type to fall back on, so the
    integrators validate that dt is representable at t0 instead (see
    _validate_time_resolution).
    """
    return jnp.dtype(jnp.result_type(float))


def _validate_time_resolution(t0: float, t_end: float, dt: float, caller: str) -> None:
    """
    Reject a run whose time step is invisible at its own start time.

    t0 + dt == t0 in the time dtype means the clock cannot move: the run
    would take its steps, advance nothing, and report either a frozen
    t_final or MAX_STEPS_REACHED. That is a caller error, caught here
    with a message that says what to do about it, rather than a silently
    wrong answer.

    Skipped when t0, t_end or dt is a tracer: there is nothing to compare
    then, and raising inside jit is not possible anyway.
    """
    dtype = _time_dtype()
    try:
        t0_c = jnp.array(t0, dtype=dtype)
        dt_c = jnp.array(dt, dtype=dtype)
        span = jnp.array(t_end, dtype=dtype) - t0_c
        stuck = bool((t0_c + dt_c == t0_c) & (dt_c > 0.0) & (span > 0.0))
    except (jax.errors.ConcretizationTypeError, TypeError):
        return
    if stuck:
        raise ValueError(
            f"{caller}: dt={dt} is not representable at t0={t0} in {dtype.name} "
            f"(t0 + dt == t0), so time cannot advance. Enable x64 "
            f"(jax.config.update('jax_enable_x64', True)), or shift the time "
            f"origin so that t0 is comparable in size to dt."
        )


def _check_dt0(dt0: float, caller: str) -> None:
    """
    Reject a first step of an adaptive driver that is not positive and finite.

    A negative dt0 ran the clock backward and the run reported SUCCESS.
    Skipped when dt0 is a tracer, as in _validate_time_resolution. The
    compiled drivers then stop through _dt0_start_status.
    """
    try:
        ok = bool(jnp.isfinite(dt0) & (jnp.asarray(dt0) > 0))
    except (jax.errors.ConcretizationTypeError, TypeError):
        return
    if not ok:
        raise ValueError(f"{caller}: dt0 must be positive and finite, got dt0={dt0}")


def _dt0_start_status(dt0) -> jnp.ndarray:
    """
    Start status of an adaptive driver for its first step dt0.

    _check_dt0 cannot examine a dt0 that is a tracer, so a caller inside
    jax.jit got a run with a dt0 that is not positive and finite: the
    limits of the first step made a valid step from it and the run
    reported SUCCESS. The compiled driver now starts with a failure
    status for such a dt0 and takes no step: NON_FINITE_VALUES for a NaN
    or an infinite dt0, DT_TOO_SMALL for a dt0 that is zero or negative.
    """
    dt0 = jnp.asarray(dt0)
    return jnp.where(
        jnp.isfinite(dt0),
        jnp.where(dt0 > 0, StatusCode.RUNNING, StatusCode.DT_TOO_SMALL),
        StatusCode.NON_FINITE_VALUES,
    ).astype(jnp.int32)


# The IntegratorType values that adaptive_integrate and integrate_fixed_dt
# can step. The IMEX values have their own drivers (adaptive_integrate_imex
# and integrate_imex_fixed_dt), because they need an FFT cache and the
# diffusivities.
_MOL_METHODS = frozenset({
    IntegratorType.EULER, IntegratorType.SSPRK3, IntegratorType.RK4,
    IntegratorType.BE, IntegratorType.CN, IntegratorType.BDF2,
})


def _check_mol_method(method, caller: str) -> None:
    """
    Reject a method value that the MOLModel drivers cannot step.

    The drivers select the step with "method < 3 is explicit, else
    implicit". Without this check, an unknown value (for example an IMEX
    value or 8) runs as BDF2 and gives no message.
    """
    try:
        known = int(method) in _MOL_METHODS
    except (TypeError, ValueError):
        known = False
    if not known:
        names = ", ".join(f"{m.name}={int(m)}" for m in sorted(_MOL_METHODS))
        raise ValueError(
            f"{caller}: method {method!r} is not supported; use one of {names}. "
            f"For the IMEX methods, use the IMEX drivers."
        )


def _error_estimate_converged(*solves) -> jnp.ndarray:
    """
    Whether every solve feeding an error estimate reached a finite answer.

    An embedded error estimate is a difference of two solves, and it is
    only a measure of truncation error if both of them actually solved
    their equations. When they do not, the difference measures nothing:
    two solves that stall at the same iterate give exactly zero, which
    the controller reads as a perfect step. On
    u' = -2u^2(u - 1/2), u0 = 1, dt = 1 with max_newton_iters = 1,
    Crank-Nicolson converges to 0.5 and backward Euler fails at 0.5,
    err = y_cn - y_be = 0, and the step was accepted with y = 0.5 against
    the reference 0.6510085678.

    Takes (stats, state) pairs and folds their convergence and
    finiteness into one flag, which the integrator's accept test reads
    through NKStats.converged: a step whose estimate is not trustworthy
    is rejected and its dt cut, exactly like a failed primary solve.
    """
    ok = jnp.array(True)
    for stats, state in solves:
        ok = jnp.logical_and(ok, jnp.logical_and(stats.converged, is_finite(state)))
    return ok


def _converged_stats_dtype(stats: NKStats, dtype: jnp.dtype) -> NKStats:
    """
    Put a solve's residual norm back in the state's dtype.

    Same reason as _to_state_dtype: a float64 t can widen the residual of
    a float32 state, and the two branches of a lax.cond (one of which is
    the zero-residual record _converged_stats builds in the state's
    dtype) have to agree.
    """
    return stats._replace(final_res_norm=stats.final_res_norm.astype(dtype))


def _to_state_dtype(state: StateDict, dtype: jnp.dtype) -> StateDict:
    """
    Put a step's result back in the state's own dtype.

    Time is carried in float64 (see _time_dtype) while the state may be
    float32, and a right-hand side that uses t (a forcing or source term)
    returns float64 under JAX's promotion rules, which would silently
    widen the state and, inside lax.scan or lax.while_loop, break the
    carry's dtype outright. The state's declared dtype wins; only the
    clock is kept wide.
    """
    return {name: field.astype(dtype) for name, field in state.items()}


# Consecutive rejections allowed for one step before the adaptive
# integrators give up on it. The budget is per step, not per run: a run
# that keeps accepting steps never sees it, while a step that keeps
# failing is stopped even when dt has not yet reached dt_min. Ten is
# CVODE's default for consecutive nonlinear solver failures (MXNCF), and
# every rejection here cuts dt by at least a factor 2, so ten of them
# shrink dt by 1e-3 or more: a well-posed step that still fails after
# that had a proposal wrong by three orders of magnitude.
_DEFAULT_MAX_REJECTIONS_PER_STEP = 10


def _converged_stats(dtype: jnp.dtype) -> NKStats:
    """
    NKStats standing in for a step that involved no Newton solve.

    The explicit branches of the integrators and the frozen no-op step of
    a failed fixed-step run both have to produce an NKStats to keep the
    two sides of a lax.cond in agreement; a converged, zero-iteration,
    zero-residual record is the neutral element for the accept/reject
    logic that reads it.
    """
    return NKStats(
        converged=jnp.array(True),
        newton_iters=jnp.array(0, dtype=jnp.int32),
        lin_iters=jnp.array(0, dtype=jnp.int32),
        final_res_norm=jnp.array(0.0, dtype=dtype)
    )


class AdaptiveState(NamedTuple):
    """State for adaptive integration while_loop."""
    # Current solution
    t: jnp.ndarray
    y: StateDict
    dt: jnp.ndarray

    # History for BDF2
    y_prev: StateDict
    dt_prev: jnp.ndarray
    step_count: jnp.ndarray  # For BDF2 startup

    # Controller state
    controller: ControllerState

    # Output buffers (pre-allocated)
    t_history: jnp.ndarray
    y_history: dict[str, jnp.ndarray]
    dt_history: jnp.ndarray
    write_idx: jnp.ndarray

    # Statistics
    n_accepted: jnp.ndarray
    n_rejected: jnp.ndarray
    status: jnp.ndarray


class AdaptiveResult(NamedTuple):
    """Result of adaptive integration."""
    t_final: jnp.ndarray
    y_final: StateDict
    t_history: jnp.ndarray
    y_history: dict[str, jnp.ndarray]
    dt_history: jnp.ndarray
    n_steps: jnp.ndarray
    n_accepted: jnp.ndarray
    n_rejected: jnp.ndarray
    status: jnp.ndarray


# The compiled adaptive while loops, one per set of static parameters, and
# the IMEX ones kept apart from them. Same reason as _FIXED_DRIVERS: the
# loop's Python closure used to be rebuilt per call, so three identical
# adaptive_integrate calls compiled the same while loop three times, about
# 4 s each on an 8x8 Gray-Scott model.
_ADAPTIVE_DRIVERS = CompiledDriverCache("stepping.adaptive_integrate")
_ADAPTIVE_IMEX_DRIVERS = CompiledDriverCache("stepping.adaptive_integrate_imex")


def _build_adaptive_driver(model, method, max_steps, save_every, cfl_params, pid_params,
                           preconditioner, nk_params, max_rejections_per_step):
    """
    Compile adaptive_integrate's while loop for one set of static parameters.

    Everything that shapes the loop stays a closure constant: the method,
    which selects the step branches; max_steps and save_every, which size
    the output buffers; and the parameter records. The state and the three
    times are arguments, because none of them changes the trace. t_end is
    only ever compared with the clock, and dt0 only seeds a step size the
    controller immediately takes over, so a sweep over either compiles once.
    """

    def run(y0, t0, t_end, dt0):
        dtype = model.dtype
        # Time is carried wider than the state when x64 is on: see
        # _time_dtype for why the clock does not follow the field's dtype.
        time_dtype = _time_dtype()

        # Get the power of h in this method's local error estimate.
        order = compute_error_order(method)

        # Compute initial CFL-limited dt for explicit methods, in the model's
        # dtype so both lax.cond branches below agree
        is_explicit = method < 3
        dt_cfl = heisenberg_cfl_dt(model.grid, model.params, cfl_params, dtype=dtype)
        dt_init = lax.cond(
            is_explicit,
            # A strongly typed float64 dt0 with a float32 model gave a
            # float64 minimum here, and the two branches did not agree.
            lambda: jnp.minimum(dt0, dt_cfl).astype(dtype),
            lambda: jnp.array(dt0, dtype=dtype)
        )
        # The controller keeps each later step in [dt_min, dt_max]; the
        # first step obeys the same limits.
        dt_init = jnp.clip(dt_init, pid_params.dt_min, pid_params.dt_max).astype(dtype)

        # Allocate output buffers. +1 for the initial state at t0, +1 more for
        # a forced save of the final accepted state when it does not land on a
        # save_every boundary (see should_save in accept_step).
        max_saves = max_steps // save_every + 2
        t_history = allocate_scalar_history(max_saves, time_dtype)
        y_history = allocate_state_history(y0, model.grid, max_saves, interior_only=True, dtype=dtype)
        dt_history = allocate_scalar_history(max_saves, dtype)

        # Initialize state
        controller = create_initial_controller_state(dtype)

        init_state = AdaptiveState(
            t=jnp.array(t0, dtype=time_dtype),
            y=y0,
            dt=dt_init,
            y_prev=y0,  # Will be updated after first step
            dt_prev=dt_init,
            step_count=jnp.array(0, dtype=jnp.int32),
            controller=controller,
            t_history=t_history.at[0].set(t0),
            y_history=save_to_history(y_history, y0, model.grid, 0, interior_only=True),
            dt_history=dt_history,
            write_idx=jnp.array(1, dtype=jnp.int32),
            n_accepted=jnp.array(0, dtype=jnp.int32),
            n_rejected=jnp.array(0, dtype=jnp.int32),
            status=_dt0_start_status(dt0)
        )

        def cond_fn(state: AdaptiveState) -> jnp.ndarray:
            """Continue while t < t_end and not at max steps or error."""
            running = state.status == StatusCode.RUNNING
            not_done = state.t < t_end
            space_left = state.write_idx < max_saves
            # max_steps is a limit on the accepted steps. The history
            # capacity alone let a run take up to
            # (max_steps // save_every + 1) * save_every accepted steps.
            steps_left = state.n_accepted < max_steps
            return jnp.logical_and(
                jnp.logical_and(running, not_done), jnp.logical_and(space_left, steps_left)
            )

        def body_fn(state: AdaptiveState) -> AdaptiveState:
            """Single step of adaptive integration."""

            # Clamp dt to not overshoot. The remaining span is computed in
            # the time dtype and then taken back to the state's dtype, so dt
            # stays in the state's dtype and the state is not widened by it.
            dt_clamped = jnp.minimum(state.dt, (t_end - state.t).astype(dtype))

            # Take step based on method type
            def explicit_step():
                y_new, err = step_explicit_with_error(model, state.y, state.t, dt_clamped, method)
                return (_to_state_dtype(y_new, dtype), _to_state_dtype(err, dtype),
                        _converged_stats(dtype))

            def implicit_step():
                # For implicit: use BE + CN comparison for error
                # Or for BDF2 after startup, use BE as error estimator
                def be_only():
                    y_be, stats_be = be_step(model, state.y, state.t, dt_clamped, preconditioner, nk_params)
                    # BE's local error is dt^2/2 y'' + O(dt^3), which the
                    # difference to a Crank-Nicolson step measures. The earlier
                    # estimate dt F(y_be) is the size of the update, not of its
                    # error: it never fell below the tolerance and every step
                    # was rejected.
                    y_cn, stats_cn = cn_step(model, state.y, state.t, dt_clamped, preconditioner, nk_params)
                    err = tree_sub(y_cn, y_be)
                    # This branch also runs for the BDF2 startup step (use_be is
                    # is_be OR bdf2_startup), where y_cn is already computed for
                    # err and is itself second-order accurate. Returning y_be
                    # there made the startup step first order while the
                    # controller's error scaling (order 2 for BDF2 everywhere)
                    # still treated err as a second-order estimate. The BE
                    # method itself must keep y_be: y_cn is not its solution.
                    # The convergence stats must follow the same choice: the
                    # BDF2 startup step is accepted or rejected on whether CN
                    # converged, not on BE's status, otherwise an unconverged
                    # CN state could be accepted as the startup history entry
                    # just because BE happened to converge.
                    y_result = lax.cond(bdf2_startup, lambda: y_cn, lambda: y_be)
                    stats_result = lax.cond(bdf2_startup, lambda: stats_cn, lambda: stats_be)
                    # err is y_cn - y_be on both branches, so the estimate is
                    # only meaningful if both solves converged; whichever one
                    # is not the step's own solution is an auxiliary whose
                    # failure must reject the step just the same.
                    stats_result = stats_result._replace(
                        converged=_error_estimate_converged((stats_be, y_be), (stats_cn, y_cn))
                    )
                    return y_result, err, stats_result

                def cn_with_err():
                    y_cn, stats = cn_step(model, state.y, state.t, dt_clamped, preconditioner, nk_params)
                    # The backward Euler solve is an auxiliary, but the error
                    # estimate is its difference from y_cn: its stats decide
                    # the step just as much as Crank-Nicolson's own.
                    y_be, stats_be = be_step(model, state.y, state.t, dt_clamped, preconditioner, nk_params)
                    err = tree_sub(y_cn, y_be)
                    stats = stats._replace(
                        converged=_error_estimate_converged((stats, y_cn), (stats_be, y_be))
                    )
                    return y_cn, err, stats

                def bdf2_with_err():
                    y_bdf2, stats = bdf2_step(
                        model, state.y, state.y_prev, state.t, dt_clamped, state.dt_prev,
                        preconditioner, nk_params
                    )
                    # Compare with BE for error. As in cn_with_err, the
                    # auxiliary solve's convergence is part of the estimate's
                    # validity, not a detail of how it was computed.
                    y_be, stats_be = be_step(model, state.y, state.t, dt_clamped, preconditioner, nk_params)
                    err = tree_sub(y_bdf2, y_be)
                    stats = stats._replace(
                        converged=_error_estimate_converged((stats, y_bdf2), (stats_be, y_be))
                    )
                    return y_bdf2, err, stats

                # Select based on method and step count
                is_be = method == 3
                is_cn = method == 4
                is_bdf2 = method == 5
                bdf2_startup = jnp.logical_and(is_bdf2, state.step_count < 1)

                # Use BE for: BE method OR BDF2 startup
                use_be = jnp.logical_or(is_be, bdf2_startup)

                y_new, err, stats = lax.cond(
                    use_be,
                    be_only,
                    lambda: lax.cond(is_cn, cn_with_err, bdf2_with_err)
                )
                return (_to_state_dtype(y_new, dtype), _to_state_dtype(err, dtype),
                        _converged_stats_dtype(stats, dtype))

            y_new, err, nk_stats = lax.cond(method < 3, explicit_step, implicit_step)

            # Compute error ratio
            err_ratio = scaled_error_norm(err, y_new, model.grid, pid_params.atol, pid_params.rtol)
            err_ratio = jnp.maximum(err_ratio, 1e-10)  # Avoid division issues

            # Accept/reject decision
            accept = err_ratio <= 1.0

            # Check for finite values
            finite = is_finite(y_new)
            accept = jnp.logical_and(accept, finite)

            # For implicit: also check NK convergence
            accept = lax.cond(
                method >= 3,
                lambda: jnp.logical_and(accept, nk_stats.converged),
                lambda: accept
            )

            # Compute new dt. The controller is told the real accept/reject
            # decision, not just err_ratio <= 1: a step whose solve failed
            # must never see the PID's growth term, or dt is pushed back up
            # faster than the rejection halves it and the step is retried
            # forever.
            dt_new, new_controller = propose_dt(
                method=method,
                grid=model.grid,
                params=model.params,
                state=state.y,
                t=state.t,
                dt_old=dt_clamped,
                err_ratio=err_ratio,
                controller_state=state.controller,
                nk_stats=nk_stats,
                cfl_params=cfl_params,
                pid_params=pid_params,
                order=order,
                accepted=accept
            )

            # Update state based on accept/reject
            def accept_step():
                # should_save is evaluated on the accepted-step count *after*
                # this step, so saves land on steps save_every, 2*save_every,
                # ... instead of one step early (the pre-increment count starts
                # at 0, so `% save_every == 0` was true on the very first
                # accepted step). The final accepted step is always saved too,
                # so t_end is in the history even when it falls short of the
                # next save_every boundary.
                next_n_accepted = state.n_accepted + 1
                is_final_step = dt_clamped >= (t_end - state.t)
                should_save = jnp.logical_or((next_n_accepted % save_every) == 0, is_final_step)
                new_t_hist = lax.cond(
                    should_save,
                    lambda: state.t_history.at[state.write_idx].set(state.t + dt_clamped),
                    lambda: state.t_history
                )
                new_y_hist = lax.cond(
                    should_save,
                    lambda: save_to_history(state.y_history, y_new, model.grid, state.write_idx, True),
                    lambda: state.y_history
                )
                new_dt_hist = lax.cond(
                    should_save,
                    lambda: state.dt_history.at[state.write_idx - 1].set(dt_clamped),
                    lambda: state.dt_history
                )
                new_write_idx = lax.cond(
                    should_save,
                    lambda: state.write_idx + 1,
                    lambda: state.write_idx
                )

                return AdaptiveState(
                    t=state.t + dt_clamped,
                    y=y_new,
                    dt=dt_new,
                    y_prev=state.y,
                    dt_prev=dt_clamped,
                    step_count=state.step_count + 1,
                    controller=new_controller,
                    t_history=new_t_hist,
                    y_history=new_y_hist,
                    dt_history=new_dt_hist,
                    write_idx=new_write_idx,
                    n_accepted=state.n_accepted + 1,
                    n_rejected=state.n_rejected,
                    status=state.status
                )

            def reject_step():
                # Keep state, update dt and reject count
                # More aggressive shrink on reject
                dt_reject = jnp.maximum(dt_new * 0.5, pid_params.dt_min)

                # Carry the controller the proposal built, not the one that
                # went in: its consecutive_rejects counter is what bounds the
                # attempts spent on a single step. Nothing else in it differs
                # on a rejection (handle_rejected_step keeps prev_err_ratio
                # and prevprev_err_ratio unchanged).
                n_rejects = new_controller.consecutive_rejects
                # Stop only when the rejected step was already at dt_min.
                # A test on dt_reject stopped before a trial at dt_min: with
                # dt_min = 0.1, a rejected step of 0.2 proposed 0.1 and the
                # run stopped with DT_TOO_SMALL, but a step of 0.1 passes.
                # The comparison has no margin and uses the step dtype, so
                # a rejected step of 0.109 also gets its trial at 0.1.
                new_status = jnp.where(
                    dt_clamped <= jnp.asarray(pid_params.dt_min).astype(dt_clamped.dtype),
                    jnp.array(StatusCode.DT_TOO_SMALL, dtype=jnp.int32),
                    jnp.where(
                        n_rejects >= max_rejections_per_step,
                        jnp.array(StatusCode.MAX_ATTEMPTS_REACHED, dtype=jnp.int32),
                        state.status
                    )
                )

                return AdaptiveState(
                    t=state.t,
                    y=state.y,
                    dt=dt_reject,
                    y_prev=state.y_prev,
                    dt_prev=state.dt_prev,
                    step_count=state.step_count,
                    controller=new_controller,
                    t_history=state.t_history,
                    y_history=state.y_history,
                    dt_history=state.dt_history,
                    write_idx=state.write_idx,
                    n_accepted=state.n_accepted,
                    n_rejected=state.n_rejected + 1,
                    status=new_status
                )

            new_state = lax.cond(accept, accept_step, reject_step)

            # Check for non-finite
            new_state = lax.cond(
                jnp.logical_not(finite),
                lambda: new_state._replace(status=jnp.array(StatusCode.NON_FINITE_VALUES, dtype=jnp.int32)),
                lambda: new_state
            )

            return new_state

        # Run integration
        final_state = lax.while_loop(cond_fn, body_fn, init_state)

        # Set final status
        final_status = lax.cond(
            final_state.t >= t_end,
            lambda: jnp.array(StatusCode.SUCCESS, dtype=jnp.int32),
            lambda: lax.cond(
                jnp.logical_or(
                    final_state.write_idx >= max_saves, final_state.n_accepted >= max_steps
                ),
                lambda: jnp.array(StatusCode.MAX_STEPS_REACHED, dtype=jnp.int32),
                lambda: final_state.status
            )
        )

        return AdaptiveResult(
            t_final=final_state.t,
            y_final=final_state.y,
            t_history=final_state.t_history,
            y_history=final_state.y_history,
            dt_history=final_state.dt_history,
            n_steps=final_state.write_idx,
            n_accepted=final_state.n_accepted,
            n_rejected=final_state.n_rejected,
            status=final_status
        )

    return jax.jit(run)


def _adaptive_driver(model, y0, method, max_steps, save_every, cfl_params, pid_params,
                     preconditioner, nk_params, max_rejections_per_step):
    """Look up, or build, the compiled adaptive loop for these parameters."""
    key = _driver_key("adaptive_integrate", model, y0, (
        static_cache_key(method),
        max_steps,
        save_every,
        static_cache_key(cfl_params),
        static_cache_key(pid_params),
        static_cache_key(preconditioner),
        static_cache_key(nk_params),
        static_cache_key(max_rejections_per_step),
    ))
    return _ADAPTIVE_DRIVERS.get_or_build(key, lambda: _build_adaptive_driver(
        model, method, max_steps, save_every, cfl_params, pid_params, preconditioner,
        nk_params, max_rejections_per_step
    ))


def adaptive_integrate(
    model: MOLModel,
    y0: StateDict,
    t0: float,
    t_end: float,
    dt0: float,
    method: int = IntegratorType.RK4,
    max_steps: int = 10000,
    cfl_params: CFLParams | None = None,
    pid_params: PIDParams | None = None,
    preconditioner: Preconditioner | None = None,
    nk_params: NKParams | None = None,
    save_every: int = 1,
    max_rejections_per_step: int = _DEFAULT_MAX_REJECTIONS_PER_STEP
) -> AdaptiveResult:
    """
    Adaptive time integration using lax.while_loop.

    This is the main driver for solving PDEs. It uses:
    - Error estimation via step doubling (explicit) or method comparison (implicit)
    - PID controller for dt adjustment
    - CFL limiter for explicit methods
    - Accept/reject logic via lax.cond

    All array shapes are static; output buffers are pre-allocated.

    Args:
        model: MOLModel to integrate
        y0: Initial state (with ghost cells)
        t0: Initial time
        t_end: Final time
        dt0: Initial time step. It must be positive and finite. The driver
            clips the first step to [pid_params.dt_min, pid_params.dt_max].
        method: IntegratorType enum value: EULER, SSPRK3, RK4, BE, CN or
            BDF2. Other values raise ValueError (use adaptive_integrate_imex
            for the IMEX methods).
        max_steps: Maximum number of accepted steps. A run that needs more
            stops with StatusCode.MAX_STEPS_REACHED after exactly max_steps
            accepted steps. The value also sets the size of the history
            buffers.
        cfl_params: CFL parameters (default created if None)
        pid_params: PID parameters (default created if None)
        preconditioner: Preconditioner for implicit methods
        nk_params: NK parameters for implicit methods
        save_every: Save every N accepted steps to history
        max_rejections_per_step: Consecutive rejections allowed for one
            step before the run stops with StatusCode.MAX_ATTEMPTS_REACHED.
            This budget is independent of max_steps, which counts accepted
            steps only and so never bounds a step that is rejected forever.

    Returns:
        AdaptiveResult with final state and histories. status is
        StatusCode.MAX_ATTEMPTS_REACHED if one step used up its rejection
        budget.

    Notes:
        The compiled while loop is cached and reused; see
        integrate_fixed_dt. Here t0, t_end and dt0 are arguments of the
        compiled loop rather than constants in it, so a sweep over any of
        them reuses one executable; the method, max_steps, save_every and
        the parameter records are what a new one is built for.
    """
    if cfl_params is None:
        cfl_params = CFLParams()
    if pid_params is None:
        pid_params = PIDParams()
    if preconditioner is None:
        preconditioner = IdentityPreconditioner()
    if nk_params is None:
        nk_params = NKParams()

    _check_mol_method(method, "adaptive_integrate")
    _check_dt0(dt0, "adaptive_integrate")
    _validate_time_resolution(t0, t_end, dt0, "adaptive_integrate")

    driver = _adaptive_driver(model, y0, method, max_steps, save_every, cfl_params,
                             pid_params, preconditioner, nk_params, max_rejections_per_step)
    return driver(y0, t0, t_end, dt0)


# =============================================================================
# Fixed-Step Integration (simpler, faster for known stable dt)
# =============================================================================

def _fixed_step_count(t0: float, t_end: float, dt: float, save_every: int) -> int:
    """
    Number of steps of size dt that cover [t0, t_end] exactly.

    A fixed-step run has no clamping of the last step, so dt must divide the
    interval: truncating (t_end - t0)/dt and adding one, as this code once
    did, ran past t_end by up to a full step. Rounding absorbs the floating
    point error of (t_end - t0)/dt (0.5/0.05 is 10.000000000000002) and the
    check below rejects a genuine mismatch.
    """
    span = t_end - t0
    if dt <= 0.0 or span <= 0.0:
        raise ValueError(f"need dt > 0 and t_end > t0, got dt={dt}, t0={t0}, t_end={t_end}")
    if save_every < 1:
        raise ValueError(f"save_every must be at least 1, got {save_every}")
    n_steps = int(round(span / dt))
    if n_steps < 1 or abs(n_steps * dt - span) > 1e-9 * span:
        raise ValueError(
            f"dt={dt} does not divide the interval [{t0}, {t_end}] into whole steps "
            f"({span / dt:.12g} steps); pick dt = (t_end - t0)/n for an integer n"
        )
    return n_steps


def _run_fixed_steps(advance: Callable, carry, n_steps: int, save_every: int, grid,
                     run_block: Callable | None = None):
    """
    Run n_steps of advance(carry), keeping the state after every save_every-th step.

    The outer lax.scan emits once per block of save_every steps, so the
    history has n_steps // save_every entries and nothing is stored for the
    steps in between; the inner lax.fori_loop runs the block. Steps left
    over when save_every does not divide n_steps are taken after the scan
    so the returned carry is always at t_end. The saved states hold
    interior points only, the layout the adaptive integrators use.

    run_block(carry, n), when given, replaces the default block of n calls
    of advance. It must return the carry after exactly n steps (n >= 1 is a
    Python integer). A method can then combine work across the steps of one
    block (see _build_imex_fixed_driver).
    """
    n_saves = n_steps // save_every
    n_tail = n_steps - n_saves * save_every

    if run_block is None:
        def run_block(c, n):
            return lax.fori_loop(0, n, lambda _, c_in: advance(c_in), c)

    def save_body(c, _):
        c = run_block(c, save_every)
        y_interior = {name: get_interior(field, grid) for name, field in c.y.items()}
        return c, (c.t, y_interior)

    carry, (t_history, y_history) = lax.scan(save_body, carry, None, length=n_saves)
    if n_tail > 0:
        carry = run_block(carry, n_tail)
    return t_history, y_history, carry


_FIXED_STATUS_NAMES = {
    StatusCode.NK_FAILED: "NK_FAILED (a Newton-Krylov solve did not converge)",
    StatusCode.NON_FINITE_VALUES: "NON_FINITE_VALUES (the state stopped being finite)",
}


def _raise_on_failed_fixed_run(status: jnp.ndarray, caller: str) -> None:
    """
    Raise if a fixed-step run's status is anything but SUCCESS.

    A fixed-step run has no accept/reject machinery to fall back on, so a
    failed step is fatal rather than merely informative and an exception
    is the honest report. Raising is impossible under jit, where status is
    a tracer; the check is skipped there (the caller is expected to pass
    return_status=True and check for itself, which the docstring says).
    """
    try:
        failed = bool(status != StatusCode.SUCCESS)
    except jax.errors.ConcretizationTypeError:
        return
    if failed:
        code = int(status)
        name = _FIXED_STATUS_NAMES.get(code, f"status {code}")
        raise RuntimeError(
            f"{caller} stopped advancing: {name}. The state returned is the last "
            f"one before the failure. Pass return_status=True to get the status "
            f"as a fourth return value instead of this exception."
        )


# The compiled fixed-step loops, one per set of static parameters. A loop
# is built as a closure over those parameters and handed to jax.jit; before
# this cache the closure was rebuilt on every call, so it was a new Python
# object each time and JAX's compilation cache could not recognize it.
# Three identical integrate_fixed_dt calls on an 8x8 Gray-Scott model
# compiled the same scan three times, 2.3 to 2.8 s each.
_FIXED_DRIVERS = CompiledDriverCache("stepping.integrate_fixed_dt")

# The IMEX fixed-step loops, kept apart from _FIXED_DRIVERS so that one
# family's sweep cannot evict the other's drivers.
_IMEX_FIXED_DRIVERS = CompiledDriverCache("stepping.integrate_imex_fixed_dt")


class _FixedScanState(NamedTuple):
    """
    Carry of integrate_fixed_dt's compiled loop.

    Declared at module level rather than inside the driver: a NamedTuple
    built per call is a distinct pytree node type every time, which is by
    itself enough to make an otherwise identical trace unreusable, whatever
    else is cached.
    """
    t: jnp.ndarray
    y: StateDict
    y_prev: StateDict
    dt_prev: jnp.ndarray
    step: jnp.ndarray
    status: jnp.ndarray
    newton_iters: jnp.ndarray
    lin_iters: jnp.ndarray


class FixedStepStats(NamedTuple):
    """
    Newton-Krylov totals of one integrate_fixed_dt run.

    newton_iters and lin_iters are the sums of NKStats.newton_iters and
    NKStats.lin_iters over the steps that the run took. A failed step is
    in the sums. The steps after a failed step do no work and add zero.
    The explicit methods give zero for the two totals.
    """
    newton_iters: jnp.ndarray
    lin_iters: jnp.ndarray


class _ImexFixedScanState(NamedTuple):
    """Carry of integrate_imex_fixed_dt's compiled loop (see _FixedScanState)."""
    t: jnp.ndarray
    y: StateDict
    step: jnp.ndarray


def _driver_key(name, model, y0, statics: tuple) -> tuple:
    """
    The cache key shared by every compiled driver in this module.

    Everything that determines the trace goes in: the model (identity plus
    the contents of its mutable parts, see MOLModel.compile_key), the
    structure and avals of the state, the x64 flag (it decides the dtype
    time is carried in, and tests toggle it), and whatever static
    parameters the caller's driver adds. What is left out is what the
    driver takes as an argument and JAX therefore keys itself: the state's
    values and the times.

    Keying a model or a preconditioner partly by id is safe because the
    cache entry holds the driver, the driver's closure holds those objects,
    and a live object's id cannot have been recycled.
    """
    return (name, model.compile_key, state_cache_key(y0),
            bool(jax.config.jax_enable_x64)) + statics


def _build_fixed_driver(model, method, dt, n_steps, save_every, preconditioner, nk_params):
    """
    Compile integrate_fixed_dt's loop for one set of static parameters.

    dt, the step count and save_every are closure constants because they
    are what the loop is built out of: dt is baked into every step's
    arithmetic exactly as the caller passed it (a Python float stays weakly
    typed and promotes as it always did), the step count sets the scan's
    length and save_every its block size. The state and the start time are
    arguments, so a run that only differs in its initial condition or in
    where its clock starts reuses the same executable.
    """

    def run(y0, t0):
        # Time is carried wider than the state when x64 is on (see
        # _time_dtype), and each timestamp is t0 + i*dt rather than a running
        # sum: the sum drifts by one rounding per step, the product by one in
        # total, and the step index is exact.
        time_dtype = _time_dtype()
        t0_time = jnp.array(t0, dtype=time_dtype)
        dt_time = jnp.array(dt, dtype=time_dtype)
        # A Python float stays weakly typed, as before. A strongly typed
        # step (np.float64, a subclass of float, with a float32 model)
        # takes the model dtype:
        # as float64 it gave the Newton residual a float64 tangent.
        dt_step = dt if type(dt) in (int, float) else jnp.asarray(dt).astype(model.dtype)
        # The totals of a long run can exceed the int32 range, so they use
        # int64 when x64 is on.
        count_dtype = jnp.int64 if jax.config.jax_enable_x64 else jnp.int32

        def advance(carry: _FixedScanState) -> _FixedScanState:
            """Single fixed step, a no-op once an earlier step has failed."""

            def explicit():
                y_new = step_explicit(model, carry.y, carry.t, dt_step, method)
                return _to_state_dtype(y_new, model.dtype), _converged_stats(model.dtype)

            def implicit():
                is_be = method == 3
                is_cn = method == 4

                def do_be():
                    return be_step(model, carry.y, carry.t, dt_step, preconditioner, nk_params)

                def do_cn():
                    return cn_step(model, carry.y, carry.t, dt_step, preconditioner, nk_params)

                def do_bdf2():
                    # BDF2 with BE startup for first step
                    use_be = carry.step < 1
                    return lax.cond(
                        use_be,
                        lambda: be_step(model, carry.y, carry.t, dt_step, preconditioner, nk_params),
                        lambda: bdf2_step(model, carry.y, carry.y_prev, carry.t, dt_step, carry.dt_prev, preconditioner, nk_params)
                    )

                y_new, stats = lax.cond(
                    is_be,
                    do_be,
                    lambda: lax.cond(is_cn, do_cn, do_bdf2)
                )
                return _to_state_dtype(y_new, model.dtype), _converged_stats_dtype(stats, model.dtype)

            def take_step():
                return lax.cond(method < 3, explicit, implicit)

            def frozen():
                # A failed run stops advancing: the state is already the last
                # good one, so repeating it costs nothing and keeps the scan's
                # shapes and the history layout exactly as they were.
                return carry.y, _converged_stats(model.dtype)

            running = carry.status == StatusCode.RUNNING
            y_step, nk_stats = lax.cond(running, take_step, frozen)

            finite = is_finite(y_step)
            ok = jnp.logical_and(finite, nk_stats.converged)
            failure = jnp.where(
                finite,
                jnp.array(StatusCode.NK_FAILED, dtype=jnp.int32),
                jnp.array(StatusCode.NON_FINITE_VALUES, dtype=jnp.int32)
            )
            new_status = jnp.where(ok, carry.status, failure)

            # On failure keep the last good state and its BDF2 history.
            y_new, y_prev_new = lax.cond(
                ok,
                lambda: (y_step, carry.y),
                lambda: (carry.y, carry.y_prev)
            )

            next_step = carry.step + 1

            return _FixedScanState(
                t=t0_time + next_step.astype(time_dtype) * dt_time,
                y=y_new,
                y_prev=y_prev_new,
                dt_prev=jnp.array(dt, dtype=model.dtype),
                step=next_step,
                status=new_status,
                newton_iters=carry.newton_iters + nk_stats.newton_iters.astype(count_dtype),
                lin_iters=carry.lin_iters + nk_stats.lin_iters.astype(count_dtype)
            )

        init_carry = _FixedScanState(
            t=t0_time,
            y=y0,
            y_prev=y0,
            dt_prev=jnp.array(dt, dtype=model.dtype),
            step=jnp.array(0, dtype=jnp.int32),
            status=jnp.array(StatusCode.RUNNING, dtype=jnp.int32),
            newton_iters=jnp.array(0, dtype=count_dtype),
            lin_iters=jnp.array(0, dtype=count_dtype)
        )

        t_history, y_history, final_carry = _run_fixed_steps(
            advance, init_carry, n_steps, save_every, model.grid
        )

        status = jnp.where(
            final_carry.status == StatusCode.RUNNING,
            jnp.array(StatusCode.SUCCESS, dtype=jnp.int32),
            final_carry.status
        )
        stats = FixedStepStats(newton_iters=final_carry.newton_iters,
                               lin_iters=final_carry.lin_iters)
        return t_history, y_history, final_carry.y, status, stats

    return jax.jit(run)


def _fixed_driver(model, y0, method, dt, n_steps, save_every, preconditioner, nk_params):
    """Look up, or build, the compiled fixed-step loop for these parameters."""
    key = _driver_key("integrate_fixed_dt", model, y0, (
        static_cache_key(method),
        static_cache_key(dt),
        n_steps,
        save_every,
        static_cache_key(preconditioner),
        static_cache_key(nk_params),
    ))
    return _FIXED_DRIVERS.get_or_build(key, lambda: _build_fixed_driver(
        model, method, dt, n_steps, save_every, preconditioner, nk_params
    ))


def integrate_fixed_dt(
    model: MOLModel,
    y0: StateDict,
    t0: float,
    t_end: float,
    dt: float,
    method: int = IntegratorType.RK4,
    save_every: int = 1,
    preconditioner: Preconditioner | None = None,
    nk_params: NKParams | None = None,
    return_status: bool = False,
    return_stats: bool = False
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray], StateDict]:
    """
    Fixed time step integration with compiled loops.

    Faster than adaptive for problems where stable dt is known. Takes
    exactly (t_end - t0)/dt steps; dt must divide the interval (see
    _fixed_step_count).

    Every step is checked the way the adaptive integrator checks one: the
    step's state must be finite and, for the implicit methods, its
    Newton-Krylov solve must have converged. The first step that fails
    freezes the state (it and every later step become no-ops) and records
    a StatusCode, so a failed solve can no longer be returned as an
    ordinary result.

    Args:
        model: MOLModel
        y0: Initial state (with ghost cells)
        t0: Initial time
        t_end: Final time
        dt: Fixed time step
        method: IntegratorType: EULER, SSPRK3, RK4, BE, CN or BDF2. Other
            values raise ValueError (use integrate_imex_fixed_dt for IMEX).
        save_every: Keep the state after every save_every-th step
        preconditioner: For implicit methods
        nk_params: For implicit methods
        return_status: Return the run's StatusCode as a fourth element
            instead of raising on failure (see below)
        return_stats: Return a FixedStepStats (the Newton and Krylov
            iteration totals of the run) as the last element

    Returns:
        Tuple of (t_history, y_history, final_state). The histories hold
        one entry per saved step (the initial state is not included) and
        the saved fields are interior points only, shape
        (n_steps // save_every, *interior_shape); final_state is the full
        padded state at t_end.

        With return_status=True the tuple is
        (t_history, y_history, final_state, status), status being one of
        StatusCode.SUCCESS, StatusCode.NK_FAILED or
        StatusCode.NON_FINITE_VALUES as a JAX scalar.

        With return_stats=True a FixedStepStats is the last element of the
        tuple, after the status when return_status is also True.

    Raises:
        RuntimeError: if the run did not reach t_end with every step
            converged and finite and return_status is False.

    Notes:
        The compiled loop is cached and reused. A call whose static
        parameters match an earlier one's runs the executable that call
        built instead of tracing a new one: this model object with these
        params, this method, dt, step count and save_every, this
        preconditioner and these NKParams, and a state of the same
        structure, shapes and dtypes. The cache holds 32 entries, each
        pinning what its loop closes over (the model included);
        clear_compiled_drivers empties it.

        The public surface was chosen to keep the default return a
        three-element tuple: every caller in the tree (and every
        documented example) unpacks exactly three values, and the
        adaptive integrator's AdaptiveResult, whose status field this
        mirrors, is a different type entirely. Failure is therefore
        surfaced as an exception by default, and as data only when asked
        for. Raising is not possible under jit, so a caller that traces
        this function must pass return_status=True and check the status
        itself; the check is skipped rather than failing on a tracer.
    """
    if preconditioner is None:
        preconditioner = IdentityPreconditioner()
    if nk_params is None:
        nk_params = NKParams()

    _check_mol_method(method, "integrate_fixed_dt")
    n_steps = _fixed_step_count(t0, t_end, dt, save_every)
    _validate_time_resolution(t0, t_end, dt, "integrate_fixed_dt")

    driver = _fixed_driver(model, y0, method, dt, n_steps, save_every,
                           preconditioner, nk_params)
    t_history, y_history, y_final, status, stats = driver(y0, t0)
    tail = (stats,) if return_stats else ()

    if return_status:
        return (t_history, y_history, y_final, status) + tail

    _raise_on_failed_fixed_run(status, "integrate_fixed_dt")
    return (t_history, y_history, y_final) + tail


# =============================================================================
# IMEX Adaptive Integration
# =============================================================================

def _build_adaptive_imex_driver(model, fft_cache, diffusivities, use_strang, max_steps,
                                save_every, cfl_params, pid_params, max_rejections_per_step):
    """Compile adaptive_integrate_imex's while loop (see _build_adaptive_driver)."""
    from moljax.core.dt_policy import imex_cfl_dt, propose_dt_imex

    def run(y0, t0, t_end, dt0):
        dtype = model.dtype
        # See adaptive_integrate: the clock does not follow the field's dtype.
        time_dtype = _time_dtype()

        # Power of h in this method's local error estimate.
        order = compute_error_order(
            IntegratorType.IMEX_STRANG if use_strang else IntegratorType.IMEX_EULER
        )

        # Compute initial IMEX CFL-limited dt (no diffusion limit), in the
        # model's dtype so the loop carry keeps one dtype
        dt_cfl = imex_cfl_dt(model.grid, model.params, cfl_params, dtype=dtype)
        dt_init = jnp.minimum(jnp.array(dt0, dtype=dtype), dt_cfl)
        # The first step obeys the controller limits, as each later step does.
        dt_init = jnp.clip(dt_init, pid_params.dt_min, pid_params.dt_max).astype(dtype)

        # Allocate output buffers. +1 for the initial state at t0, +1 more for
        # a forced save of the final accepted state when it does not land on a
        # save_every boundary (see should_save in accept_step).
        max_saves = max_steps // save_every + 2
        t_history = allocate_scalar_history(max_saves, time_dtype)
        y_history = allocate_state_history(y0, model.grid, max_saves, interior_only=True, dtype=dtype)
        dt_history = allocate_scalar_history(max_saves, dtype)

        # Initialize state
        controller = create_initial_controller_state(dtype)

        init_state = AdaptiveState(
            t=jnp.array(t0, dtype=time_dtype),
            y=y0,
            dt=dt_init,
            y_prev=y0,
            dt_prev=dt_init,
            step_count=jnp.array(0, dtype=jnp.int32),
            controller=controller,
            t_history=t_history.at[0].set(t0),
            y_history=save_to_history(y_history, y0, model.grid, 0, interior_only=True),
            dt_history=dt_history,
            write_idx=jnp.array(1, dtype=jnp.int32),
            n_accepted=jnp.array(0, dtype=jnp.int32),
            n_rejected=jnp.array(0, dtype=jnp.int32),
            status=_dt0_start_status(dt0)
        )

        def cond_fn(state: AdaptiveState) -> jnp.ndarray:
            running = state.status == StatusCode.RUNNING
            not_done = state.t < t_end
            space_left = state.write_idx < max_saves
            # max_steps is a limit on the accepted steps. The history
            # capacity alone let a run take up to
            # (max_steps // save_every + 1) * save_every accepted steps.
            steps_left = state.n_accepted < max_steps
            return jnp.logical_and(
                jnp.logical_and(running, not_done), jnp.logical_and(space_left, steps_left)
            )

        def body_fn(state: AdaptiveState) -> AdaptiveState:
            # Clamp dt to not overshoot (see adaptive_integrate for the cast)
            dt_clamped = jnp.minimum(state.dt, (t_end - state.t).astype(dtype))

            # Take IMEX step with error estimation
            if use_strang:
                y_new, err = estimate_error_imex_doubling(
                    model, state.y, state.t, dt_clamped, fft_cache, diffusivities, use_strang=True
                )
            else:
                y_new, err = estimate_error_imex_doubling(
                    model, state.y, state.t, dt_clamped, fft_cache, diffusivities, use_strang=False
                )
            y_new = _to_state_dtype(y_new, dtype)
            err = _to_state_dtype(err, dtype)

            # Compute error ratio
            err_ratio = scaled_error_norm(err, y_new, model.grid, pid_params.atol, pid_params.rtol)
            err_ratio = jnp.maximum(err_ratio, 1e-10)

            # Accept/reject decision
            accept = err_ratio <= 1.0

            # Check for finite values
            finite = is_finite(y_new)
            accept = jnp.logical_and(accept, finite)

            # Compute new dt using IMEX policy (no diffusion limit)
            dt_new, new_controller = propose_dt_imex(
                grid=model.grid,
                params=model.params,
                state=state.y,
                t=state.t,
                dt_old=dt_clamped,
                err_ratio=err_ratio,
                controller_state=state.controller,
                cfl_params=cfl_params,
                pid_params=pid_params,
                order=order,
                accepted=accept
            )

            # Update state based on accept/reject
            def accept_step():
                # See adaptive_integrate.accept_step: evaluate should_save on
                # the post-increment accepted count, and always save the final
                # accepted step so t_end is in the history.
                next_n_accepted = state.n_accepted + 1
                is_final_step = dt_clamped >= (t_end - state.t)
                should_save = jnp.logical_or((next_n_accepted % save_every) == 0, is_final_step)
                new_t_hist = lax.cond(
                    should_save,
                    lambda: state.t_history.at[state.write_idx].set(state.t + dt_clamped),
                    lambda: state.t_history
                )
                new_y_hist = lax.cond(
                    should_save,
                    lambda: save_to_history(state.y_history, y_new, model.grid, state.write_idx, True),
                    lambda: state.y_history
                )
                new_dt_hist = lax.cond(
                    should_save,
                    lambda: state.dt_history.at[state.write_idx - 1].set(dt_clamped),
                    lambda: state.dt_history
                )
                new_write_idx = lax.cond(
                    should_save,
                    lambda: state.write_idx + 1,
                    lambda: state.write_idx
                )

                return AdaptiveState(
                    t=state.t + dt_clamped,
                    y=y_new,
                    dt=dt_new,
                    y_prev=state.y,
                    dt_prev=dt_clamped,
                    step_count=state.step_count + 1,
                    controller=new_controller,
                    t_history=new_t_hist,
                    y_history=new_y_hist,
                    dt_history=new_dt_hist,
                    write_idx=new_write_idx,
                    n_accepted=state.n_accepted + 1,
                    n_rejected=state.n_rejected,
                    status=state.status
                )

            def reject_step():
                dt_reject = jnp.maximum(dt_new * 0.5, pid_params.dt_min)
                # See adaptive_integrate.reject_step: the proposal's
                # controller carries the consecutive_rejects counter that
                # bounds the attempts spent on a single step.
                n_rejects = new_controller.consecutive_rejects
                # Stop only when the rejected step was already at dt_min.
                # A test on dt_reject stopped before a trial at dt_min: with
                # dt_min = 0.1, a rejected step of 0.2 proposed 0.1 and the
                # run stopped with DT_TOO_SMALL, but a step of 0.1 passes.
                # The comparison has no margin and uses the step dtype, so
                # a rejected step of 0.109 also gets its trial at 0.1.
                new_status = jnp.where(
                    dt_clamped <= jnp.asarray(pid_params.dt_min).astype(dt_clamped.dtype),
                    jnp.array(StatusCode.DT_TOO_SMALL, dtype=jnp.int32),
                    jnp.where(
                        n_rejects >= max_rejections_per_step,
                        jnp.array(StatusCode.MAX_ATTEMPTS_REACHED, dtype=jnp.int32),
                        state.status
                    )
                )

                return AdaptiveState(
                    t=state.t,
                    y=state.y,
                    dt=dt_reject,
                    y_prev=state.y_prev,
                    dt_prev=state.dt_prev,
                    step_count=state.step_count,
                    controller=new_controller,
                    t_history=state.t_history,
                    y_history=state.y_history,
                    dt_history=state.dt_history,
                    write_idx=state.write_idx,
                    n_accepted=state.n_accepted,
                    n_rejected=state.n_rejected + 1,
                    status=new_status
                )

            new_state = lax.cond(accept, accept_step, reject_step)

            # Check for non-finite
            new_state = lax.cond(
                jnp.logical_not(finite),
                lambda: new_state._replace(status=jnp.array(StatusCode.NON_FINITE_VALUES, dtype=jnp.int32)),
                lambda: new_state
            )

            return new_state

        # Run integration
        final_state = lax.while_loop(cond_fn, body_fn, init_state)

        # Set final status
        final_status = lax.cond(
            final_state.t >= t_end,
            lambda: jnp.array(StatusCode.SUCCESS, dtype=jnp.int32),
            lambda: lax.cond(
                jnp.logical_or(
                    final_state.write_idx >= max_saves, final_state.n_accepted >= max_steps
                ),
                lambda: jnp.array(StatusCode.MAX_STEPS_REACHED, dtype=jnp.int32),
                lambda: final_state.status
            )
        )

        return AdaptiveResult(
            t_final=final_state.t,
            y_final=final_state.y,
            t_history=final_state.t_history,
            y_history=final_state.y_history,
            dt_history=final_state.dt_history,
            n_steps=final_state.write_idx,
            n_accepted=final_state.n_accepted,
            n_rejected=final_state.n_rejected,
            status=final_status
        )

    return jax.jit(run)


def _adaptive_imex_driver(model, y0, fft_cache, diffusivities, use_strang, max_steps,
                          save_every, cfl_params, pid_params, max_rejections_per_step):
    """Look up, or build, the compiled adaptive IMEX loop for these parameters."""
    key = _driver_key("adaptive_integrate_imex", model, y0, (
        static_cache_key(fft_cache),
        static_cache_key(diffusivities),
        bool(use_strang),
        max_steps,
        save_every,
        static_cache_key(cfl_params),
        static_cache_key(pid_params),
        static_cache_key(max_rejections_per_step),
    ))
    return _ADAPTIVE_IMEX_DRIVERS.get_or_build(key, lambda: _build_adaptive_imex_driver(
        model, fft_cache, diffusivities, use_strang, max_steps, save_every, cfl_params,
        pid_params, max_rejections_per_step
    ))


def adaptive_integrate_imex(
    model: MOLModel,
    y0: StateDict,
    t0: float,
    t_end: float,
    dt0: float,
    fft_cache,
    diffusivities: dict[str, float],
    use_strang: bool = True,
    max_steps: int = 10000,
    cfl_params: CFLParams | None = None,
    pid_params: PIDParams | None = None,
    save_every: int = 1,
    max_rejections_per_step: int = _DEFAULT_MAX_REJECTIONS_PER_STEP
) -> AdaptiveResult:
    """
    Adaptive IMEX time integration using lax.while_loop.

    Uses IMEX splitting: diffusion implicit (FFT), reaction explicit.
    The dt is NOT limited by diffusion CFL since diffusion is implicit.

    Args:
        model: MOLModel to integrate
        y0: Initial state (with ghost cells)
        t0: Initial time
        t_end: Final time
        dt0: Initial time step. It must be positive and finite. The driver
            clips the first step to [pid_params.dt_min, pid_params.dt_max].
        fft_cache: Precomputed FFT cache for diffusion solve
        diffusivities: Dict mapping field name to diffusion coefficient
        use_strang: Use Strang splitting (True) or IMEX Euler (False)
        max_steps: Maximum number of accepted steps (see adaptive_integrate)
        cfl_params: CFL parameters (for advection/reaction limiting)
        pid_params: PID parameters
        save_every: Save every N accepted steps
        max_rejections_per_step: Consecutive rejections allowed for one
            step before the run stops with StatusCode.MAX_ATTEMPTS_REACHED
            (see adaptive_integrate)

    Returns:
        AdaptiveResult with final state and histories

    Notes:
        The compiled while loop is cached and reused; see
        integrate_fixed_dt and adaptive_integrate. The FFT cache and the
        diffusivities are part of what a loop is built for.
    """
    if cfl_params is None:
        cfl_params = CFLParams()
    if pid_params is None:
        pid_params = PIDParams()

    _check_dt0(dt0, "adaptive_integrate_imex")
    _validate_time_resolution(t0, t_end, dt0, "adaptive_integrate_imex")

    driver = _adaptive_imex_driver(model, y0, fft_cache, diffusivities, use_strang,
                                  max_steps, save_every, cfl_params, pid_params,
                                  max_rejections_per_step)
    return driver(y0, t0, t_end, dt0)


def _build_imex_fixed_driver(model, dt, n_steps, save_every, fft_cache, diffusivities,
                             use_strang):
    """Compile integrate_imex_fixed_dt's loop (see _build_fixed_driver)."""

    def run(y0, t0):
        # See integrate_fixed_dt: time is carried wider than the state and
        # each timestamp is t0 + i*dt rather than a running sum.
        time_dtype = _time_dtype()
        t0_time = jnp.array(t0, dtype=time_dtype)
        dt_time = jnp.array(dt, dtype=time_dtype)

        def advance(carry: _ImexFixedScanState) -> _ImexFixedScanState:
            if use_strang:
                y_new = imex_strang_step(model, carry.y, carry.t, dt, fft_cache, diffusivities)
            else:
                y_new = imex_euler_step(model, carry.y, carry.t, dt, fft_cache, diffusivities)
            next_step = carry.step + 1
            return _ImexFixedScanState(
                t=t0_time + next_step.astype(time_dtype) * dt_time,
                y=_to_state_dtype(y_new, model.dtype),
                step=next_step
            )

        def strang_block(carry: _ImexFixedScanState, n: int) -> _ImexFixedScanState:
            """n Strang steps with the adjacent half diffusion steps combined.

            Two half diffusion steps in sequence are one full diffusion step,
            exp(dt/2 D Lap) exp(dt/2 D Lap) = exp(dt D Lap). So n steps are
            D(dt/2), then n - 1 times [Heun(dt), D(dt)], then Heun(dt),
            D(dt/2). The result is that of n calls of imex_strang_step up to
            rounding, with one diffusion solve for each step and not two. A
            block ends with the closing half step, so each saved state and
            the final state are complete steps.
            """
            from moljax.core.fft_solvers import apply_diffusion_exp_fft

            _imex_split_is_valid(model, diffusivities)
            grid = model.grid

            def step_time(step):
                return t0_time + step.astype(time_dtype) * dt_time

            def heun(y, step):
                y = _imex_heun_explicit_step(model, y, step_time(step), dt, fft_cache,
                                             diffusivities)
                return _to_state_dtype(y, model.dtype)

            def diffuse(y, tau, t_bc):
                y = apply_diffusion_exp_fft(y, grid, tau, diffusivities, fft_cache)
                return _to_state_dtype(model.apply_bcs(y, t_bc), model.dtype)

            y = model.apply_bcs(carry.y, carry.t)
            y = diffuse(y, dt / 2.0, carry.t + dt_time / 2)

            def body(_, state):
                y, step = state
                y = heun(y, step)
                return diffuse(y, dt, step_time(step + 1) + dt_time / 2), step + 1

            y, step = lax.fori_loop(0, n - 1, body, (y, carry.step))
            y = heun(y, step)
            step = step + 1
            y = diffuse(y, dt / 2.0, step_time(step))
            return _ImexFixedScanState(t=step_time(step), y=y, step=step)

        init_carry = _ImexFixedScanState(t=t0_time, y=y0, step=jnp.array(0, dtype=jnp.int32))

        t_history, y_history, final_carry = _run_fixed_steps(
            advance, init_carry, n_steps, save_every, model.grid,
            run_block=strang_block if use_strang else None
        )

        return t_history, y_history, final_carry.y

    return jax.jit(run)


def _imex_fixed_driver(model, y0, dt, n_steps, save_every, fft_cache, diffusivities,
                       use_strang):
    """Look up, or build, the compiled IMEX fixed-step loop for these parameters."""
    key = _driver_key("integrate_imex_fixed_dt", model, y0, (
        static_cache_key(dt),
        n_steps,
        save_every,
        static_cache_key(fft_cache),
        static_cache_key(diffusivities),
        bool(use_strang),
    ))
    return _IMEX_FIXED_DRIVERS.get_or_build(key, lambda: _build_imex_fixed_driver(
        model, dt, n_steps, save_every, fft_cache, diffusivities, use_strang
    ))


def integrate_imex_fixed_dt(
    model: MOLModel,
    y0: StateDict,
    t0: float,
    t_end: float,
    dt: float,
    fft_cache,
    diffusivities: dict[str, float],
    use_strang: bool = True,
    save_every: int = 1
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray], StateDict]:
    """
    Fixed time step IMEX integration with compiled loops.

    Takes exactly (t_end - t0)/dt steps; dt must divide the interval (see
    _fixed_step_count).

    Args:
        model: MOLModel
        y0: Initial state (with ghost cells)
        t0: Initial time
        t_end: Final time
        dt: Fixed time step
        fft_cache: FFT cache
        diffusivities: Diffusion coefficients
        use_strang: Use Strang splitting or IMEX Euler
        save_every: Keep the state after every save_every-th step

    Returns:
        Tuple of (t_history, y_history, final_state), laid out as in
        integrate_fixed_dt: one history entry per saved step, interior
        points only, and the full padded state at t_end.

    Notes:
        The compiled loop is cached and reused; see integrate_fixed_dt.

        With use_strang, the steps between two saved states share their
        diffusion solves: the closing half diffusion step of one step and the
        opening half step of the next are one full step. The result equals
        repeated imex_strang_step calls up to rounding. The saving is one
        diffusion solve for each step that is not followed by a save, so a
        large save_every is faster than save_every=1.
    """
    n_steps = _fixed_step_count(t0, t_end, dt, save_every)
    _validate_time_resolution(t0, t_end, dt, "integrate_imex_fixed_dt")

    driver = _imex_fixed_driver(model, y0, dt, n_steps, save_every, fft_cache,
                               diffusivities, use_strang)
    return driver(y0, t0)
