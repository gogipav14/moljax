"""
Time step policy for MOL-JAX.

This module provides automatic time step selection:
- Heisenberg/CFL limiter for explicit methods
- PI controller for adaptive stepping (parameters in PIDParams)
- Implicit robustness limiter based on Newton-Krylov stats
- IMEX-aware dt limiting (no diffusion limit when diffusion is implicit)

Design decisions:
- All policies are JIT-compatible (no Python branching)
- Controller state is passed through carry for while_loop compatibility
- Conservative default constants for stability
- dt is always clamped to [dt_min, dt_max]
- IMEX methods: diffusion CFL is not limiting when treated implicitly
"""

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax.numpy as jnp
from jax import lax

from moljax.core.grid import Grid2D, GridType
from moljax.core.state import StateDict

# Real-axis linear stability boundaries R_stab for the explicit
# IntegratorType values (moljax.core.stepping.IntegratorType: EULER=0,
# SSPRK3=1, RK4=2). Duplicated here as plain ints instead of importing the
# enum, since stepping.py imports from this module. z = dt * lambda is
# stable (|R(z)| <= 1) for a real lambda < 0 when -R_stab <= z <= 0:
#   Euler:  R(z) = 1 + z, root at z = -2.
#   SSPRK3: a 3-stage, 3rd-order explicit RK method has stability function
#       equal to the truncated exponential series 1 + z + z^2/2 + z^3/6
#       (any s-stage, order-s explicit RK method with s <= 4 does, since
#       matching the Taylor series to that order fixes the stability
#       polynomial); its real root is at z ~= -2.5127.
#   RK4: the classical 4-stage, 4th-order method's stability function is
#       1 + z + z^2/2 + z^3/6 + z^4/24; its real root is at z ~= -2.7853.
_EXPLICIT_STABILITY_BOUNDARY: dict[int, float] = {
    0: 2.0,      # Euler
    1: 2.5127,   # SSPRK3
    2: 2.7853,   # RK4
}
_DEFAULT_STABILITY_BOUNDARY = _EXPLICIT_STABILITY_BOUNDARY[0]  # Euler


def _stability_boundary(method: int) -> float:
    """R_stab for an explicit IntegratorType value; Euler's (the most
    restrictive of the three) for anything not in the table.
    """
    return _EXPLICIT_STABILITY_BOUNDARY.get(int(method), _DEFAULT_STABILITY_BOUNDARY)


@dataclass(frozen=True)
class CFLParams:
    """
    Parameters for CFL-based time step limiting.

    Attributes:
        safety: Safety factor (default 0.9)
        dt_min: Minimum allowed dt (default 1e-12)
        dt_max: Maximum allowed dt (default 1.0)
        cfl_advection: CFL number for advection (default 0.5). Used only by
            imex_cfl_dt (IMEX's explicit advection is not coupled to an
            implicit diffusion term the way heisenberg_cfl_dt's combined
            bound is); heisenberg_cfl_dt derives its own advection
            contribution from the selected integrator's stability
            boundary instead (see _EXPLICIT_STABILITY_BOUNDARY).
        cfl_diffusion: CFL number for diffusion (default 0.25 for 2D). Not
            used by heisenberg_cfl_dt for the same reason as
            cfl_advection above; kept for callers that still construct
            CFLParams with it and for any external diffusion-only use.
        cfl_wave: CFL number for wave/acoustic (default 0.5)
    """
    safety: float = 0.9
    dt_min: float = 1e-12
    dt_max: float = 1.0
    cfl_advection: float = 0.5
    cfl_diffusion: float = 0.25
    cfl_wave: float = 0.5


@dataclass(frozen=True)
class PIDParams:
    """
    Parameters for the adaptive time step controller.

    The controller is a PI controller. It has no derivative term. The
    class keeps the name PIDParams for API stability. In short form, the
    controller computes:
        dt_new = dt * safety * err_ratio^(-kI) * prev_err_ratio^(kP)

    where err_ratio = error_norm (should be <= 1 for accepted step).
    The exact form in pid_controller_dt divides kI and kP by the exponent q
    of the local error estimate, and the proportional factor is a ratio:
        dt_new = dt * safety * err_ratio^(-kI/q)
                 * (prev_err_ratio / err_ratio)^(kP/q)

    The controller does not use ControllerState.prevprev_err_ratio.

    Attributes:
        safety: Safety factor (default 0.9)
        kI: Integral coefficient (default 0.7/order for PI controller)
        kP: Proportional coefficient (default 0.4/order for PI controller)
        dt_min: Minimum allowed dt (default 1e-12)
        dt_max: Maximum allowed dt (default 1.0)
        max_factor: Maximum dt growth factor (default 5.0)
        min_factor: Maximum dt shrink factor (default 0.2)
        atol: Absolute tolerance for error (default 1e-6)
        rtol: Relative tolerance for error (default 1e-4)
    """
    safety: float = 0.9
    kI: float = 0.7  # Scaled by 1/order in controller
    kP: float = 0.4  # Scaled by 1/order in controller
    dt_min: float = 1e-12
    dt_max: float = 1.0
    max_factor: float = 5.0
    min_factor: float = 0.2
    atol: float = 1e-6
    rtol: float = 1e-4


class ControllerState(NamedTuple):
    """
    State for adaptive dt controller, passed through while_loop carry.

    Attributes:
        prev_err_ratio: Error ratio from previous step
        prevprev_err_ratio: Error ratio from two steps ago. The controller
            stores this value but does not read it, because the controller
            is PI (see PIDParams). The field stays for API stability.
        consecutive_rejects: Number of consecutive rejected steps
    """
    prev_err_ratio: jnp.ndarray
    prevprev_err_ratio: jnp.ndarray
    consecutive_rejects: jnp.ndarray


def create_initial_controller_state(dtype: jnp.dtype = jnp.float64) -> ControllerState:
    """Create initial controller state."""
    return ControllerState(
        prev_err_ratio=jnp.array(1.0, dtype=dtype),
        prevprev_err_ratio=jnp.array(1.0, dtype=dtype),
        consecutive_rejects=jnp.array(0, dtype=jnp.int32)
    )


def heisenberg_cfl_dt(
    grid: GridType,
    params: dict[str, Any],
    cfl_params: CFLParams,
    dtype: jnp.dtype | None = None,
    method: int = 0
) -> jnp.ndarray:
    """
    Compute CFL-limited time step (Heisenberg limiter).

    Considers:
    - Advection + diffusion: bounded jointly (see below), not by separately
      taking min(advection limit, diffusion limit).
    - Wave: dt <= cfl_wave * dx / c

    Advection and diffusion are combined into a single linear-stability
    bound on the discrete spatial operator, rather than limited
    independently and combined with min(): on the checkerboard Fourier
    mode (k*dx = k*dy = pi), first-order upwind advection contributes a
    real eigenvalue -2*|v|/dx per axis (its numerical diffusion) and
    2nd-order central diffusion contributes -4*D/dx^2 per axis, and these
    add on the SAME mode. The most negative real eigenvalue of the
    combined 2D operator is therefore

        lambda_max = -(4*D/dx^2 + 4*D/dy^2 + 2*|vx|/dx + 2*|vy|/dy)

    (dropping the y terms for a 1D grid), and the stable dt is
    dt <= R_stab / |lambda_max|, where R_stab is the real-axis stability
    boundary of the selected explicit integrator (Euler: 2, SSPRK3: about
    2.51, RK4: about 2.79; see _EXPLICIT_STABILITY_BOUNDARY). Taking
    min(cfl_advection * dx / v, cfl_diffusion * dx^2 / D) instead (the
    previous behavior) under-counts the combined operator whenever both
    terms are present: on a periodic 16x16 grid with D=1, vx=32 (dx = dy =
    1/16), that gave dt = 8.789e-4, but the checkerboard eigenvalue is
    -3072 (diffusion -2048 plus upwind -1024) so z = dt*lambda = -2.7,
    which is unstable for both Euler (R(z) = -1.7) and SSPRK3
    (R(z) = -1.3355). With D = 0 or v = 0 this reduces to the classical
    single-term limit (e.g. dx^2/(4*D) at safety=1 for pure 2D diffusion
    with Euler, R_stab = 2).

    This bound assumes upwind advection, whose numerical diffusion is what
    makes its contribution to lambda_max real; central advection (see
    moljax.core.operators, use_upwind=False) has a purely imaginary
    symbol instead, is not covered by this real-axis analysis, and this
    function does not know which scheme the caller's model actually uses.
    cfl_advection and cfl_diffusion are no longer used by this function
    (only by imex_cfl_dt, whose diffusion is implicit).

    Args:
        grid: Grid defining spacing
        params: Dict with velocities, diffusivities, wave speed
        cfl_params: CFL parameters
        dtype: dtype of the returned dt. The adaptive integrators carry dt
            in the model's dtype and combine it with this limit inside
            lax.cond, whose branches must agree; a float32 model under
            x64 would otherwise meet a float64 limit. Defaults to JAX's
            default float type.
        method: IntegratorType value (plain int) of the explicit
            integrator being limited; selects R_stab. Defaults to Euler
            (0), the most restrictive of the three explicit methods, so an
            unspecified method never under-restricts dt.

    Returns:
        Maximum stable dt, as a scalar of the requested dtype
    """
    if dtype is None:
        dtype = jnp.result_type(float)
    dx = grid.dx
    dy = grid.dy if isinstance(grid, Grid2D) else None

    # Advection + diffusion, combined (see docstring above).
    vx = jnp.abs(params.get('vx', 0.0))
    vy = jnp.abs(params.get('vy', 0.0)) if dy is not None else jnp.array(0.0)

    D = params.get('D', 0.0)
    Du = params.get('Du', 0.0)
    Dv = params.get('Dv', 0.0)
    D_max = jnp.maximum(D, jnp.maximum(Du, Dv))

    lam_x = 4.0 * D_max / dx ** 2 + 2.0 * vx / dx
    lam_y = (4.0 * D_max / dy ** 2 + 2.0 * vy / dy) if dy is not None else 0.0
    lam_max = lam_x + lam_y

    r_stab = _stability_boundary(method)
    dt_combined = lax.cond(
        lam_max > 1e-14,
        lambda: r_stab / lam_max,
        lambda: cfl_params.dt_max
    )
    dt = jnp.minimum(jnp.array(cfl_params.dt_max), dt_combined)

    # Wave/acoustic CFL: an independent hyperbolic constraint, unrelated to
    # the advection-diffusion operator above.
    dx_wave = grid.min_dx
    K = params.get('K', 0.0)
    rho = params.get('rho', 1.0)
    c_wave = params.get('wave_speed', 0.0)
    c_acoustic = lax.cond(
        K > 1e-14,
        lambda: jnp.sqrt(K / rho),
        lambda: 0.0
    )
    c = jnp.maximum(c_wave, c_acoustic)
    dt_wave = lax.cond(
        c > 1e-14,
        lambda: cfl_params.cfl_wave * dx_wave / c,
        lambda: cfl_params.dt_max
    )
    dt = jnp.minimum(dt, dt_wave)

    # Apply safety factor and clamp
    dt = cfl_params.safety * dt
    dt = jnp.clip(dt, cfl_params.dt_min, cfl_params.dt_max)

    return dt.astype(dtype)


def pid_controller_dt(
    dt_old: jnp.ndarray,
    err_ratio: jnp.ndarray,
    controller_state: ControllerState,
    pid_params: PIDParams,
    order: int = 4
) -> tuple[jnp.ndarray, ControllerState]:
    """
    PI controller for adaptive time step (see PIDParams for the name).

    Computes new dt based on error ratio using PI formula:
        factor = (1/err_ratio)^(kI/order) * (prev_err/err_ratio)^(kP/order)
        dt_new = dt_old * safety * clip(factor, min_factor, max_factor)

    Args:
        dt_old: Current time step
        err_ratio: Current error norm (should be <= 1 for accepted step)
        controller_state: Previous controller state
        pid_params: PID parameters
        order: Power of h in the local error estimate (for scaling coefficients)

    Returns:
        Tuple of (dt_new, new_controller_state)
    """
    # Scale coefficients by order
    kI = pid_params.kI / order
    kP = pid_params.kP / order

    # Avoid division by zero
    err_safe = jnp.maximum(err_ratio, 1e-10)
    prev_err_safe = jnp.maximum(controller_state.prev_err_ratio, 1e-10)

    # PI formula
    factor = jnp.power(1.0 / err_safe, kI) * jnp.power(prev_err_safe / err_safe, kP)

    # Clip factor
    factor = jnp.clip(factor * pid_params.safety, pid_params.min_factor, pid_params.max_factor)

    # Compute new dt
    dt_new = dt_old * factor
    dt_new = jnp.clip(dt_new, pid_params.dt_min, pid_params.dt_max)

    # Update controller state
    new_state = ControllerState(
        prev_err_ratio=err_ratio,
        prevprev_err_ratio=controller_state.prev_err_ratio,
        consecutive_rejects=jnp.array(0, dtype=jnp.int32)
    )

    return dt_new, new_state


def handle_rejected_step(
    dt_old: jnp.ndarray,
    err_ratio: jnp.ndarray,
    controller_state: ControllerState,
    pid_params: PIDParams,
    order: int = 4
) -> tuple[jnp.ndarray, ControllerState]:
    """
    Handle a rejected step by reducing dt more aggressively.

    Args:
        dt_old: Current time step that was rejected
        err_ratio: Error ratio that caused rejection (> 1)
        controller_state: Current controller state
        pid_params: PID parameters
        order: Power of h in the local error estimate

    Returns:
        Tuple of (dt_new, new_controller_state)
    """
    # Simple reduction based on error
    # dt_new = dt_old * safety * (1/err_ratio)^(1/order)
    kI = pid_params.kI / order
    err_safe = jnp.maximum(err_ratio, 1.0)
    factor = pid_params.safety * jnp.power(1.0 / err_safe, kI)
    factor = jnp.clip(factor, pid_params.min_factor, 1.0)  # Never grow on reject

    dt_new = dt_old * factor
    dt_new = jnp.clip(dt_new, pid_params.dt_min, pid_params.dt_max)

    # Update state: increment reject counter
    n_rejects = controller_state.consecutive_rejects + 1
    new_state = ControllerState(
        prev_err_ratio=controller_state.prev_err_ratio,  # Keep old
        prevprev_err_ratio=controller_state.prevprev_err_ratio,
        consecutive_rejects=n_rejects
    )

    return dt_new, new_state


class NKStats(NamedTuple):
    """Newton-Krylov solver statistics for implicit dt control."""
    converged: jnp.ndarray
    newton_iters: jnp.ndarray
    lin_iters: jnp.ndarray
    final_res_norm: jnp.ndarray


def implicit_robustness_dt(
    dt_old: jnp.ndarray,
    nk_stats: NKStats,
    dt_min: float = 1e-12,
    dt_max: float = 1.0,
    growth_factor: float = 1.0,
    shrink_factor: float = 0.5,
    fast_iters_threshold: int = 3
) -> jnp.ndarray:
    """
    Restrict dt based on Newton-Krylov convergence.

    The error controller owns step growth. A failed Newton solve retains the
    inherited shrink, while a converged solve leaves the proposal unchanged,
    regardless of its iteration count. ``growth_factor`` is retained for API
    compatibility but capped at 1, so it can request an additional
    restriction after a fast solve but can never enlarge the PI proposal.
    A value above 1 has no effect. The default is 1.0 (it was 1.2 before the
    cap).

    This separation matters for the inherited PI form. Under the asymptotic
    model ``err ∝ h**order``, if a post-controller factor ``g`` is applied
    after every fast solve, the shipped PI form has the steady-state fixed
    point ``e* = (safety * g)**(order / kI)``. Here ``kI`` is the un-normalized
    ``PIDParams.kI`` (0.7 by default); the controller itself divides it by
    ``order``. The former default ``g = 1.2`` gave ``safety * g = 0.9 * 1.2 > 1``,
    which placed ``e*`` above the acceptance boundary and created a
    deterministic rejection cycle.

    Args:
        dt_old: Current time step
        nk_stats: Statistics from NK solver
        dt_min: Minimum dt
        dt_max: Maximum dt
        growth_factor: Legacy fast-solve factor, capped at 1 (default 1.0)
        shrink_factor: Factor to shrink dt on failed convergence
        fast_iters_threshold: Threshold for "fast" convergence

    Returns:
        New dt
    """
    capped_fast_factor = jnp.minimum(
        jnp.asarray(growth_factor, dtype=dt_old.dtype),
        jnp.asarray(1.0, dtype=dt_old.dtype),
    )
    dt_new = lax.cond(
        nk_stats.converged,
        lambda: dt_old,
        lambda: dt_old * shrink_factor,
    )
    dt_new = lax.cond(
        jnp.logical_and(
            nk_stats.converged,
            nk_stats.newton_iters <= fast_iters_threshold,
        ),
        lambda: dt_new * capped_fast_factor,
        lambda: dt_new,
    )

    return jnp.clip(dt_new, dt_min, dt_max)


def propose_dt(
    method: int,
    grid: GridType,
    params: dict[str, Any],
    state: StateDict,
    t: jnp.ndarray,
    dt_old: jnp.ndarray,
    err_ratio: jnp.ndarray,
    controller_state: ControllerState,
    nk_stats: NKStats | None = None,
    cfl_params: CFLParams | None = None,
    pid_params: PIDParams | None = None,
    order: int = 4,
    accepted: jnp.ndarray | None = None
) -> tuple[jnp.ndarray, ControllerState]:
    """
    Unified dt proposal function for all methods.

    Args:
        method: Integrator type (0-2 explicit, 3-5 implicit)
        grid: Grid defining spacing
        params: Model parameters
        state: Current state
        t: Current time
        dt_old: Previous time step
        err_ratio: Error ratio from current step
        controller_state: Controller state
        nk_stats: NK statistics (for implicit methods)
        cfl_params: CFL parameters (default created if None)
        pid_params: PID parameters (default created if None)
        order: Power of h in the local error estimate
        accepted: The integrator's own accept/reject decision. Pass it: a
            small error ratio is not by itself an acceptance, since the
            step must also be finite and its Newton-Krylov solve must have
            converged, and an error estimate built from a failed solve can
            be arbitrarily small (two failed solves that stall at the same
            iterate give exactly zero). Defaults to err_ratio <= 1.0, the
            error test alone.

    Returns:
        Tuple of (proposed_dt, new_controller_state)

    Notes:
        A rejected step never grows dt: handle_rejected_step's factor is
        clipped to at most 1 (safety = 0.9 makes it strictly smaller) and
        the implicit robustness limiter can only shrink it further when
        the solve did not converge. A repeatedly failing step therefore
        sees a monotonically decreasing dt rather than one the PID's
        growth term pushes back up. See adaptive_integrate's
        max_rejections_per_step for the budget that stops such a step.
    """
    if cfl_params is None:
        cfl_params = CFLParams()
    if pid_params is None:
        pid_params = PIDParams()

    # Whether the step was accepted (the error test alone, unless the
    # caller passed its own decision)
    if accepted is None:
        accepted = err_ratio <= 1.0

    # Compute base dt from controller
    def accepted_dt():
        dt_pid, new_state = pid_controller_dt(
            dt_old, err_ratio, controller_state, pid_params, order
        )
        return dt_pid, new_state

    def rejected_dt():
        dt_rej, new_state = handle_rejected_step(
            dt_old, err_ratio, controller_state, pid_params, order
        )
        return dt_rej, new_state

    dt_adaptive, new_controller_state = lax.cond(
        accepted,
        accepted_dt,
        rejected_dt
    )

    # For explicit methods (0-2), also enforce CFL. The limit is taken in
    # dt_old's dtype so the two lax.cond branches below agree, and in the
    # selected method's own stability boundary (method is an implicit type
    # here when is_explicit is False, in which case dt_cfl is computed but
    # unused below).
    is_explicit = method < 3
    dt_cfl = heisenberg_cfl_dt(grid, params, cfl_params, dtype=dt_old.dtype, method=method)

    dt_final = lax.cond(
        is_explicit,
        lambda: jnp.minimum(dt_adaptive, dt_cfl),
        lambda: dt_adaptive
    )

    # For implicit methods with NK stats, apply robustness limiter
    if nk_stats is not None:
        is_implicit = method >= 3
        # The limiter must use the limits of the controller. Its own default
        # dt_max is 1.0, which capped every implicit adaptive run at dt = 1
        # whatever pid_params.dt_max was.
        dt_robust = implicit_robustness_dt(
            dt_final, nk_stats, dt_min=pid_params.dt_min, dt_max=pid_params.dt_max
        )
        dt_final = lax.cond(
            is_implicit,
            lambda: dt_robust,
            lambda: dt_final
        )

    # Final clamp
    dt_final = jnp.clip(dt_final, pid_params.dt_min, pid_params.dt_max)

    return dt_final, new_controller_state


# Power of h in the local error estimate supplied to the controller for each
# IntegratorType value (moljax.core.stepping.IntegratorType). This is one
# larger than a method's order for a step-doubling estimate. For the implicit
# comparison estimates it is the order of the lower-order method whose defect
# dominates the difference. Plain ints are used for the same reason as
# _EXPLICIT_STABILITY_BOUNDARY: stepping.py imports from this module.
_ERROR_ORDER: dict[int, int] = {
    0: 2,  # EULER: Euler step doubling, O(h**2)
    1: 4,  # SSPRK3: SSPRK3 step doubling, O(h**4)
    2: 5,  # RK4: RK4 step doubling, O(h**5)
    3: 2,  # BE: CN - BE, dominated by BE's O(h**2) local error
    4: 2,  # CN: CN - BE, still measuring BE's O(h**2) local error
    5: 2,  # BDF2: BDF2 - BE, dominated by BE's O(h**2) local error
    6: 2,  # IMEX_EULER: IMEX Euler step doubling, O(h**2)
    7: 3,  # IMEX_STRANG: Strang step doubling, O(h**3)
}


def compute_error_order(method: int) -> int:
    """
    Get the power of ``h`` in a method's local error estimate.

    Each IntegratorType value has an explicit entry. An unknown value
    raises: a default order would give the controller a wrong exponent
    and no message.

    Explicit and IMEX methods use step doubling, so a method of order ``p``
    supplies an estimate proportional to ``h**(p + 1)``. BE uses the
    CN--BE difference, while CN and BDF2 compare their second-order solution
    with BE; all three differences are dominated by BE's ``O(h**2)`` local
    error. The controller therefore needs ``[2, 4, 5, 2, 2, 2, 2, 3]``, not
    the methods' convergence orders.

    Args:
        method: Integrator type enum value

    Returns:
        Power of ``h`` used to scale the error controller

    Raises:
        ValueError: If method is not an IntegratorType value.
    """
    try:
        key = int(method)
    except (TypeError, ValueError):
        key = None
    if key is None or key not in _ERROR_ORDER:
        raise ValueError(
            f"compute_error_order: unknown method {method!r}; "
            f"known IntegratorType values are {sorted(_ERROR_ORDER)}"
        )
    return _ERROR_ORDER[key]


# =============================================================================
# IMEX-Specific CFL Limits
# =============================================================================

def imex_cfl_dt(
    grid,
    params: dict[str, Any],
    cfl_params: CFLParams,
    dtype: jnp.dtype | None = None
) -> jnp.ndarray:
    """
    Compute CFL-limited time step for IMEX methods.

    For IMEX with implicit diffusion, the diffusion CFL is NOT limiting.
    Only advection/wave CFL and reaction stiffness limits apply.

    Args:
        grid: Grid defining spacing
        params: Dict with velocities, wave speed, reaction rates
        cfl_params: CFL parameters
        dtype: dtype of the returned dt (see heisenberg_cfl_dt); defaults
            to JAX's default float type

    Returns:
        Maximum stable dt for explicit part of IMEX, as a scalar of the
        requested dtype
    """
    if dtype is None:
        dtype = jnp.result_type(float)
    dx = grid.min_dx

    # Start with dt_max
    dt = jnp.array(cfl_params.dt_max)

    # Advection CFL (still explicit in IMEX)
    vx = jnp.abs(params.get('vx', 0.0))
    vy = jnp.abs(params.get('vy', 0.0))
    v_max = vx + vy
    dt_adv = lax.cond(
        v_max > 1e-14,
        lambda: cfl_params.cfl_advection * dx / v_max,
        lambda: cfl_params.dt_max
    )
    dt = jnp.minimum(dt, dt_adv)

    # Wave/acoustic CFL (still explicit if hyperbolic)
    K = params.get('K', 0.0)
    rho = params.get('rho', 1.0)
    c_wave = params.get('wave_speed', 0.0)
    c_acoustic = lax.cond(
        K > 1e-14,
        lambda: jnp.sqrt(K / rho),
        lambda: 0.0
    )
    c = jnp.maximum(c_wave, c_acoustic)
    dt_wave = lax.cond(
        c > 1e-14,
        lambda: cfl_params.cfl_wave * dx / c,
        lambda: cfl_params.dt_max
    )
    dt = jnp.minimum(dt, dt_wave)

    # Reaction stiffness limit (heuristic)
    # For Gray-Scott: F+k ~ 0.1, so dt ~ 5
    # This is a soft limit; reactions are explicit in IMEX
    F = params.get('F', 0.0)
    k = params.get('k', 0.0)
    r = params.get('r', 0.0)  # For Fisher-KPP
    reaction_rate = jnp.maximum(F + k, r)
    dt_react = lax.cond(
        reaction_rate > 1e-14,
        lambda: 0.5 / reaction_rate,
        lambda: cfl_params.dt_max
    )
    dt = jnp.minimum(dt, dt_react)

    # NOTE: Diffusion CFL is NOT included here since diffusion is implicit

    # Apply safety factor and clamp
    dt = cfl_params.safety * dt
    dt = jnp.clip(dt, cfl_params.dt_min, cfl_params.dt_max)

    return dt.astype(dtype)


def estimate_reaction_stiffness(
    state: StateDict,
    params: dict[str, Any]
) -> jnp.ndarray:
    """
    Estimate reaction stiffness for dt limiting.

    Returns max |df/du| across all fields, which limits the explicit
    reaction time step.

    Args:
        state: Current state
        params: Model parameters

    Returns:
        Estimated reaction stiffness bound
    """
    # Common reaction stiffness estimates
    stiffness = jnp.array(0.0)

    # Gray-Scott: |df/du| ~ v^2 + F, |df/dv| ~ 2*u*v + (F+k)
    if 'F' in params and 'k' in params:
        F = params['F']
        k = params['k']
        stiffness = jnp.maximum(stiffness, F + k)
        if 'u' in state and 'v' in state:
            # More refined estimate using current state
            v_max = jnp.max(jnp.abs(state['v']))
            u_max = jnp.max(jnp.abs(state['u']))
            stiffness = jnp.maximum(stiffness, v_max**2 + F)
            stiffness = jnp.maximum(stiffness, 2*u_max*v_max + F + k)

    # Fisher-KPP: |df/du| = r * |1 - 2u| <= r
    if 'r' in params:
        stiffness = jnp.maximum(stiffness, params['r'])

    return stiffness


def propose_dt_imex(
    grid,
    params: dict[str, Any],
    state: StateDict,
    t: jnp.ndarray,
    dt_old: jnp.ndarray,
    err_ratio: jnp.ndarray,
    controller_state: ControllerState,
    cfl_params: CFLParams | None = None,
    pid_params: PIDParams | None = None,
    order: int = 2,
    accepted: jnp.ndarray | None = None
) -> tuple[jnp.ndarray, ControllerState]:
    """
    Propose dt for IMEX methods.

    Similar to propose_dt but uses IMEX CFL (no diffusion limit).

    Args:
        grid: Grid defining spacing
        params: Model parameters
        state: Current state
        t: Current time
        dt_old: Previous time step
        err_ratio: Error ratio from current step
        controller_state: Controller state
        cfl_params: CFL parameters
        pid_params: PID parameters
        order: Power of h in this method's local error estimate
        accepted: The integrator's own accept/reject decision; see
            propose_dt. Defaults to err_ratio <= 1.0.

    Returns:
        Tuple of (proposed_dt, new_controller_state)
    """
    if cfl_params is None:
        cfl_params = CFLParams()
    if pid_params is None:
        pid_params = PIDParams()

    # Whether the step was accepted (the error test alone, unless the
    # caller passed its own decision)
    if accepted is None:
        accepted = err_ratio <= 1.0

    # Compute base dt from controller
    def accepted_dt():
        dt_pid, new_state = pid_controller_dt(
            dt_old, err_ratio, controller_state, pid_params, order
        )
        return dt_pid, new_state

    def rejected_dt():
        dt_rej, new_state = handle_rejected_step(
            dt_old, err_ratio, controller_state, pid_params, order
        )
        return dt_rej, new_state

    dt_adaptive, new_controller_state = lax.cond(
        accepted,
        accepted_dt,
        rejected_dt
    )

    # Apply IMEX CFL limit (no diffusion constraint), in dt_old's dtype so
    # the loop carry keeps the model's dtype.
    dt_cfl = imex_cfl_dt(grid, params, cfl_params, dtype=dt_old.dtype)
    dt_final = jnp.minimum(dt_adaptive, dt_cfl)

    # Final clamp
    dt_final = jnp.clip(dt_final, pid_params.dt_min, pid_params.dt_max)

    return dt_final, new_controller_state


# =============================================================================
# ETD Policy
# =============================================================================

def propose_dt_etd(
    dt_old: jnp.ndarray,
    err_ratio: jnp.ndarray,
    controller_state: ControllerState,
    pid_params: PIDParams | None = None,
    order: int = 4,
    accepted: jnp.ndarray | None = None
) -> tuple[jnp.ndarray, ControllerState]:
    """
    Propose dt for the exponential (ETD) integrators.

    The ETD integrators apply exp(dt*L) exactly, so the linear operator
    gives no CFL limit. This policy therefore has no diffusion limit and
    no reaction limit. Only the PI controller (see PIDParams) and the
    clamp to [dt_min, dt_max] set dt.

    Args:
        dt_old: Time step of the step that was tried
        err_ratio: Error ratio of that step. Give a large finite value for
            a step with non-finite values: a NaN here makes dt NaN.
        controller_state: Controller state
        pid_params: Controller parameters
        order: Order of the method
        accepted: The integrator's own accept/reject decision; see
            propose_dt. Defaults to err_ratio <= 1.0.

    Returns:
        Tuple of (proposed_dt, new_controller_state). The proposed dt has
        the dtype of dt_old.
    """
    if pid_params is None:
        pid_params = PIDParams()
    if accepted is None:
        accepted = err_ratio <= 1.0

    def accepted_dt():
        dt_new, state = pid_controller_dt(dt_old, err_ratio, controller_state, pid_params, order)
        return dt_new.astype(dt_old.dtype), state

    def rejected_dt():
        dt_new, state = handle_rejected_step(dt_old, err_ratio, controller_state, pid_params, order)
        return dt_new.astype(dt_old.dtype), state

    dt_new, new_state = lax.cond(accepted, accepted_dt, rejected_dt)
    dt_new = jnp.clip(dt_new, pid_params.dt_min, pid_params.dt_max).astype(dt_old.dtype)
    return dt_new, new_state
