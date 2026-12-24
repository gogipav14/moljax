"""Smoke tests for the targeted matrix-free pseudospectral estimator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import linalg as sparse_linalg

from moljax.conditioning import LinearizedOperator
from moljax.experimental import pseudospectral_criterion_matrix_free as criterion
from moljax.experimental.pseudospectral_criterion_matrix_free import (
    _CachedSigmaEstimator,
    assess_targeted_pseudospectral_connectivity,
    estimate_operator_norm,
    estimate_sigma_min_matrix_free,
    matrix_free_ritz_values,
)


def _diagonal_operator(entries: list[float]) -> LinearizedOperator:
    diagonal = jnp.asarray(entries, dtype=jnp.float64)

    def action(vector: jax.Array) -> jax.Array:
        return diagonal * vector

    return LinearizedOperator(action, action, diagonal.size)


@pytest.mark.parametrize("check_residual", [True, False], ids=["check-on", "check-off"])
def test_matrix_free_sigma_min_matches_dense_diagonal_value(check_residual) -> None:
    """Full-step Arnoldi recovers the shifted minimum singular value."""
    entries = [1.0, 1.2, 1.4, 1.6]
    operator = _diagonal_operator(entries)
    point = 1.3 + 0.2j
    result = estimate_sigma_min_matrix_free(
        operator,
        point,
        arnoldi_steps=operator.n,
        operator_norm_scale=2.0,
        check_residual=check_residual,
    )
    dense = np.diag(entries)
    truth = np.linalg.svd(point * np.eye(operator.n) - dense, compute_uv=False)[-1]
    assert result.estimate == pytest.approx(truth, rel=1.0e-12, abs=1.0e-12)
    assert result.normal_residual_norm < 1.0e-12
    assert result.operator_applications == (8 if check_residual else 4) * result.arnoldi_steps + 2


@pytest.mark.parametrize(("steps", "case"), [
    (1, "normal"),
    (2, "normal"),
    (5, "normal"),
    (10, "normal"),
    (5, "propack_fallback"),
    (10, "breakdown"),
])
@pytest.mark.parametrize("check_residual", [True, False], ids=["check-on", "check-off"])
def test_arnoldi_reports_every_operator_application(steps: int, case: str, check_residual, monkeypatch) -> None:
    rng = np.random.default_rng(42)
    matrix = jnp.asarray(rng.normal(size=(10, 10)) + 1j * rng.normal(size=(10, 10)))
    counted = {"forward": 0, "adjoint": 0}
    point = 0.1 + 0.2j
    if case == "breakdown":
        matrix = jnp.eye(10)
        point = 0j

    def fail_propack(operator, **kwargs):
        vector = np.ones(10, dtype=np.complex128)
        operator.matvec(vector)
        operator.matvec(vector)
        operator.rmatvec(vector)
        raise ValueError("test PROPACK fallback")

    if case == "propack_fallback":
        monkeypatch.setattr(sparse_linalg, "svds", fail_propack)

    def count(role: str, vector: jax.Array) -> None:
        # A callback depending on the vector observes every member of a vmap batch.
        def increment(_):
            counted[role] += 1

        jax.debug.callback(increment, vector[0])

    def forward(vector: jax.Array) -> jax.Array:
        count("forward", vector)
        return matrix @ vector

    def adjoint(vector: jax.Array) -> jax.Array:
        count("adjoint", vector)
        return matrix.conj().T @ vector

    result = estimate_sigma_min_matrix_free(
        LinearizedOperator(forward, adjoint, 10),
        point,
        arnoldi_steps=steps,
        operator_norm_scale=20.0,
        refine_with_propack=case == "propack_fallback",
        check_residual=check_residual,
    )
    jax.effects_barrier()

    assert result.solver == "normal_arnoldi"
    assert result.arnoldi_steps == (1 if case == "breakdown" else steps)
    assert result.operator_applications == counted["forward"] + counted["adjoint"]
    assert result.forward_applications == counted["forward"]
    assert result.adjoint_applications == counted["adjoint"]
    assert result.forward_adjoint_pairs == min(counted.values())
    assert result.propack_operator_applications == (3 if case == "propack_fallback" else 0)
    directional = (4 if check_residual else 2) * result.arnoldi_steps + 1
    assert result.forward_applications == directional + (2 if case == "propack_fallback" else 0)
    assert result.adjoint_applications == directional + (1 if case == "propack_fallback" else 0)


def _counted_matrix_operator(matrix):
    calls = []

    def count(_):
        calls.append(1)

    def action(value):
        jax.debug.callback(count, value[0])
        return matrix @ value

    def adjoint(value):
        jax.debug.callback(count, value[0])
        return matrix.conj().T @ value

    return LinearizedOperator(action, adjoint, matrix.shape[0]), calls


@pytest.mark.parametrize(("breakdown", "steps", "expected"), [(False, 12, 48), (True, 1, 4)])
@pytest.mark.parametrize("check_residual", [True, False], ids=["check-on", "check-off"])
def test_runtime_records_ritz_applications(monkeypatch, breakdown, steps, expected, check_residual) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from benchmarks import pme_dst_tau_blend_pseudospectral_runtime_estimator as runtime

    @dataclass
    class PathEstimate:
        elapsed_seconds: float = 0.0

    rng = np.random.default_rng(42)
    matrix = jnp.asarray(rng.normal(size=(14, 14)) + 1j * rng.normal(size=(14, 14)))
    if breakdown:
        matrix = jnp.eye(14, dtype=jnp.complex128)
    operator, calls = _counted_matrix_operator(matrix)
    monkeypatch.setattr(runtime, "_state", lambda *_: None)
    monkeypatch.setattr(runtime, "_operator", lambda *_: operator)
    monkeypatch.setattr(runtime, "materialize_dense_operator", lambda *_: None)
    monkeypatch.setattr(runtime, "estimate_operator_norm", lambda *_, **__: (1.0, 0, 0.0))
    monkeypatch.setattr(runtime, "_sigma_validation", lambda *_, **__: {})
    monkeypatch.setattr(
        runtime, "assess_targeted_pseudospectral_connectivity", lambda *_, **__: PathEstimate()
    )
    payload = runtime._one_record(
        2, "tau_blend", None,
        {
            "eigenvalues": [[1.0, 0.0]],
            "spectrum": {"minimum_singular_value": 1.0, "maximum_singular_value": 1.0},
        },
        {"iterations": [1], "all_converged": True, "median_seconds": 1.0, "iqr_seconds": 0.0},
        None,
        runtime.RuntimeEstimatorConfig(),
        check_residual=check_residual,
    )
    record = payload["fully_matrix_free_runtime_estimate"]
    jax.effects_barrier()

    assert record["ritz_arnoldi_steps"] == steps
    assert len(calls) == (expected if check_residual else expected // 2)
    assert record["ritz_operator_applications"] == len(calls)
    assert payload["provenance"]["check_residual"] is check_residual


@pytest.mark.parametrize(("scale", "expected"), [(0.0, 2), (1.0, 48)])
def test_operator_norm_reports_applications_on_each_exit(scale, expected) -> None:
    operator, calls = _counted_matrix_operator(scale * jnp.eye(4))
    _, reported, _ = estimate_operator_norm(operator)
    jax.effects_barrier()

    assert len(calls) == expected
    assert reported == len(calls)


def test_robust_refinement_is_matrix_free_and_matches_dense() -> None:
    """The robust path, including its fallback, never requires a dense matrix."""
    entries = np.linspace(0.01, 4.0, 16).tolist()
    operator = _diagonal_operator(entries)
    result = estimate_sigma_min_matrix_free(
        operator,
        0.0j,
        arnoldi_steps=operator.n,
        operator_norm_scale=5.0,
        refine_with_propack=True,
    )
    assert result.solver in {"propack", "normal_arnoldi"}
    assert result.estimate == pytest.approx(0.01, rel=1.0e-10, abs=1.0e-12)
    assert result.forward_applications > 0
    assert result.adjoint_applications > 0


def test_exact_spectrum_paths_give_qualitative_certificate_without_rate() -> None:
    """Complete spectral authority certifies paths but not an untraced contour."""
    entries = np.array([1.0, 1.2, 1.4, 1.6])
    operator = _diagonal_operator(entries.tolist())
    result = assess_targeted_pseudospectral_connectivity(
        operator,
        entries,
        spectrum_source="exact test spectrum",
        spectrum_complete=True,
        exact_spectrum_points=True,
        epsilon_zero_lower_bound=1.0,
        arnoldi_steps=operator.n,
        operator_norm_scale=2.0,
        anchor_count=entries.size,
        maximum_sigma_min_evaluations=32,
    )
    assert result.certified
    assert not result.provisional
    assert result.window_nonempty
    assert result.eps_connect_path_upper is not None
    assert result.eps_connect_path_upper < result.epsilon_zero_lower_bound
    assert not result.rate_bound_available
    assert "Trefethen" in result.rate_bound_reason


def test_reduced_ritz_mode_is_explicitly_provisional() -> None:
    """A matrix-free reduced spectrum cannot be promoted to a certificate."""
    entries = np.array([1.0, 1.2, 1.4, 1.6])
    operator = _diagonal_operator(entries.tolist())
    ritz, _, _ = matrix_free_ritz_values(operator, arnoldi_steps=operator.n)
    result = assess_targeted_pseudospectral_connectivity(
        operator,
        ritz,
        spectrum_source="test Ritz values",
        spectrum_complete=False,
        exact_spectrum_points=False,
        arnoldi_steps=operator.n,
        operator_norm_scale=2.0,
        anchor_count=ritz.size,
        maximum_sigma_min_evaluations=32,
    )
    assert not result.certified
    assert result.provisional
    assert result.verdict == "provisional_window"
    assert result.window_nonempty


def _nonfinite_ritz_operator(value) -> LinearizedOperator:
    diagonal = jnp.asarray([0.25, 0.75, 1.25, 1.75, 2.25, 2.75])

    def forward(vector):
        return (diagonal * vector).at[0].set(value)

    return LinearizedOperator(forward, lambda v: diagonal * v, diagonal.size)


@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "inf"])
def test_matrix_free_ritz_rejects_nonfinite_values(value) -> None:
    with pytest.raises(ValueError, match=r"^Ritz values must be finite$"):
        matrix_free_ritz_values(_nonfinite_ritz_operator(value), arnoldi_steps=4)


def test_matrix_free_ritz_rejects_overflow_from_a_finite_operator(monkeypatch) -> None:
    matrix = jnp.full((4, 4), 1e308, dtype=jnp.float64)

    def action(vector):
        return matrix @ vector

    # Arnoldi normalises this start to entries of 1/2, so each row sum overflows.
    monkeypatch.setattr(criterion, "_deterministic_start", lambda n, seed: jnp.ones(n))
    operator = LinearizedOperator(action, action, matrix.shape[0])

    with pytest.raises(ValueError, match=r"^Ritz values must be finite$"):
        matrix_free_ritz_values(operator, arnoldi_steps=1)


def test_runtime_ritz_prepass_rejects_nonfinite_values(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from benchmarks import pme_dst_tau_blend_pseudospectral_runtime_estimator as runtime

    config = runtime.RuntimeEstimatorConfig(spectrum_arnoldi_steps=4)
    with pytest.raises(ValueError, match=r"^Ritz values must be finite$"):
        runtime._ritz_paths(_nonfinite_ritz_operator(np.nan), 4.0, 2, config, check_residual=False)


def test_near_zero_separated_spectrum_is_not_certified() -> None:
    """Connecting a wide normal spectrum engulfs a near-origin eigenvalue."""
    entries = np.array([0.01, 1.0])
    operator = _diagonal_operator(entries.tolist())
    result = assess_targeted_pseudospectral_connectivity(
        operator,
        entries,
        spectrum_source="exact test spectrum",
        spectrum_complete=True,
        exact_spectrum_points=True,
        epsilon_zero_lower_bound=0.01,
        arnoldi_steps=operator.n,
        operator_norm_scale=1.5,
        anchor_count=entries.size,
        maximum_sigma_min_evaluations=16,
    )
    assert not result.certified
    assert result.verdict == "not_certified"
    assert not result.window_nonempty


def test_tiny_distinct_shifts_do_not_share_cache_entries() -> None:
    entries = [6.0e-16, 2.0e-15]
    result = assess_targeted_pseudospectral_connectivity(
        _diagonal_operator(entries),
        entries,
        spectrum_source="exact test spectrum",
        spectrum_complete=True,
        exact_spectrum_points=True,
        epsilon_zero_lower_bound=entries[0],
        arnoldi_steps=2,
        operator_norm_scale=entries[1],
        refine_origin_with_propack=False,
    )
    assert result.sigma_min_evaluations >= 2
    assert not result.certified
    assert not result.window_nonempty


def test_shifted_norm_avoids_cancellation_in_normal_rayleigh_quotient() -> None:
    matrix = jnp.array([[1.0, 1.0], [1.0, 1.0 + 2.0**-48]])
    products = []

    def forward(vector):
        product = matrix @ vector
        products.append(product)
        return product

    operator = LinearizedOperator(forward, lambda v: matrix @ v, 2)
    estimator = _CachedSigmaEstimator(
        operator, arnoldi_steps=2, operator_norm_scale=2.1, seed=20261025,
        maximum_evaluations=1, guard_rounding=True,
    )
    result = estimator.evaluate(0.0j)
    assert result.estimate == float(jnp.linalg.norm(products[-1]))
    assert estimator.path_value(result) >= 2.0**-49


def test_certification_checks_the_supplied_adjoint() -> None:
    good = _diagonal_operator([1.0, 4.0])
    wrong = LinearizedOperator(good.matvec, lambda v: -good.matvec_adjoint(v), good.n)
    with pytest.raises(ValueError, match="adjoint failed"):
        assess_targeted_pseudospectral_connectivity(
            wrong,
            [1.0, 4.0],
            spectrum_source="exact test spectrum",
            spectrum_complete=True,
            exact_spectrum_points=True,
            epsilon_zero_lower_bound=1.0,
            arnoldi_steps=2,
            operator_norm_scale=4.0,
        )


def test_truncated_arnoldi_does_not_claim_converged() -> None:
    matrix = jnp.eye(8) + jnp.eye(8, k=1) - jnp.eye(8, k=-1)
    operator = LinearizedOperator(lambda v: matrix @ v, lambda v: matrix.T @ v, 8)
    result = estimate_sigma_min_matrix_free(operator, 0.0j, arnoldi_steps=2, operator_norm_scale=3.0)
    assert not result.converged
    assert result.normal_residual_norm > 1.0e-8 * 3.0**2


def _nonnormal_operator():
    matrix = jnp.diag(jnp.array([1.0, 1.2, 1.4, 1.6])) + jnp.diag(jnp.full(3, 0.35), 1)
    return matrix, LinearizedOperator(
        lambda v: matrix @ v, lambda v: matrix.conj().T @ v, matrix.shape[0]
    )


def test_truncated_nonnormal_estimate_remains_an_upper_bound() -> None:
    matrix, operator = _nonnormal_operator()
    point = 1.1 + 0.2j
    exact = np.linalg.svd(point * np.eye(operator.n) - np.asarray(matrix), compute_uv=False)[-1]
    result = estimate_sigma_min_matrix_free(
        operator, point, arnoldi_steps=2, operator_norm_scale=2.0
    )
    assert result.arnoldi_steps == 2 < operator.n
    assert result.estimate >= exact
    assert not result.converged


def test_origin_propack_budget_abstains_on_nonnormal_operator() -> None:
    _, operator = _nonnormal_operator()
    result = assess_targeted_pseudospectral_connectivity(
        operator, [1.0, 1.2, 1.4, 1.6],
        spectrum_source="analytic triangular spectrum", spectrum_complete=True,
        exact_spectrum_points=True, epsilon_zero_lower_bound=0.25,
        arnoldi_steps=2, operator_norm_scale=2.0, origin_propack_operator_budget=1,
    )
    assert result.verdict == "unresolved"
    assert result.reason_code == "origin_refinement_budget_exhausted"
    assert result.origin_propack_operator_applications == 1
    assert result.operator_applications == 3  # Includes the adjoint check.
    assert result.epsilon_zero_estimate is None
    assert not result.certified and not result.window_nonempty


def test_certification_rejects_pavlovs_undersized_operator_scale() -> None:
    matrix = jnp.array([[1.0, 1.0], [1.0, 1.0 + 2.0**-48]])
    operator = LinearizedOperator(lambda v: matrix @ v, lambda v: matrix @ v, 2)
    with pytest.raises(ValueError, match=r"scale 0\.001 .* lower bound .* point 0j"):
        assess_targeted_pseudospectral_connectivity(
            operator,
            np.linalg.eigvalsh(np.asarray(matrix)),
            spectrum_source="dense test spectrum",
            spectrum_complete=True,
            exact_spectrum_points=True,
            epsilon_zero_lower_bound=2.0**-49,
            arnoldi_steps=2,
            operator_norm_scale=1.0e-3,
        )


@pytest.mark.parametrize("point", [0.0j, -0.5 + 0.25j])
@pytest.mark.parametrize("check_residual", [True, False], ids=["check-on", "check-off"])
def test_norm_scale_at_dense_norm_keeps_guarded_path_value(point, check_residual) -> None:
    operator = _diagonal_operator([1.0, 0.5])
    estimator = _CachedSigmaEstimator(
        operator, arnoldi_steps=2, operator_norm_scale=1.0, seed=20261025,
        maximum_evaluations=1, guard_rounding=True, check_residual=check_residual,
    )
    result = estimator.evaluate(point)
    singular_values = np.linalg.svd(point * np.eye(2) - np.diag([1.0, 0.5]), compute_uv=False)
    assert 0.0 < result.shifted_norm_lower_bound <= singular_values[0] * (1.0 + 4.0e-15)
    assert estimator.path_value(result) >= singular_values[-1]
    assert result.operator_applications == (18 if check_residual else 10)


@pytest.mark.parametrize("refine_with_propack", [False, True])
def test_shifted_norm_scale_is_checked_only_in_guarded_paths(refine_with_propack) -> None:
    operator = _diagonal_operator([1.0, 0.5])
    estimator = _CachedSigmaEstimator(
        operator, arnoldi_steps=2, operator_norm_scale=0.1, seed=20261025,
        maximum_evaluations=1, guard_rounding=False,
    )
    result = estimator.evaluate(0.0j, refine_with_propack=refine_with_propack)
    assert result.shifted_norm_lower_bound > 0.1
    assert (result.solver == "propack") == refine_with_propack
    assert estimator.path_value(result) == result.estimate

    guarded = _CachedSigmaEstimator(
        operator, arnoldi_steps=2, operator_norm_scale=0.1, seed=20261025,
        maximum_evaluations=1, guard_rounding=True,
    )
    with pytest.raises(ValueError, match=r"scale 0\.1 .* lower bound .* point 0j"):
        guarded.evaluate(0.0j, refine_with_propack=refine_with_propack)


def test_pavlovs_truncated_diagonal_is_not_relatively_converged() -> None:
    result = estimate_sigma_min_matrix_free(
        _diagonal_operator([1.0e-5, 3.0e-5, 1.0]), 0.0j,
        arnoldi_steps=2, operator_norm_scale=1.0,
    )
    assert result.normal_residual_norm > 1.0e-8 * result.squared_rayleigh_quotient
    assert not result.converged


@pytest.mark.parametrize("refine_with_propack", [False, True])
def test_well_separated_diagonal_is_relatively_converged(refine_with_propack) -> None:
    result = estimate_sigma_min_matrix_free(
        _diagonal_operator([0.25, 1.0, 4.0]), 0.0j,
        arnoldi_steps=3, operator_norm_scale=4.0, refine_with_propack=refine_with_propack,
    )
    assert result.estimate == pytest.approx(0.25)
    assert result.converged


def test_origin_replacement_counts_the_original_arnoldi_evaluation(monkeypatch) -> None:
    base = _diagonal_operator([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    counts = {"forward": 0, "adjoint": 0}

    def count(role, action, vector):
        def increment(_):
            counts[role] += 1

        jax.debug.callback(increment, vector[0])
        return action(vector)

    operator = LinearizedOperator(
        lambda v: count("forward", base.matvec, v),
        lambda v: count("adjoint", base.matvec_adjoint, v),
        base.n,
    )

    def refine_origin(shifted, **_kwargs):
        # Fix the callback schedule so the test is independent of the SciPy version.
        vector = np.eye(1, base.n, dtype=np.complex128)[0]
        for _ in range(7):
            shifted.matvec(vector)
        for _ in range(8):
            shifted.rmatvec(vector)
        return None, None, vector[None, :]

    monkeypatch.setattr(sparse_linalg, "svds", refine_origin)
    result = assess_targeted_pseudospectral_connectivity(
        operator, [0.0, 1.0, 2.0],
        spectrum_source="reduced diagonal spectrum",
        spectrum_complete=False, exact_spectrum_points=False,
        arnoldi_steps=4, operator_norm_scale=2.5, anchor_count=3,
        maximum_sigma_min_evaluations=4, check_residual=True,
    )
    jax.effects_barrier()
    assert result.sigma_min_evaluations == 4
    assert result.operator_applications == sum(counts.values()) == 119
    assert result.origin_propack_operator_applications == 17


def test_replacement_spends_budget_without_advancing_cache_seed(monkeypatch) -> None:
    import moljax.experimental.pseudospectral_criterion_matrix_free as matrix_free

    original = matrix_free.estimate_sigma_min_matrix_free
    seeds = []

    def estimate(*args, **kwargs):
        seeds.append(kwargs["seed"])
        # Use the same deterministic Arnoldi estimate for both attempts.
        return original(*args, **kwargs | {"refine_with_propack": False})

    monkeypatch.setattr(matrix_free, "estimate_sigma_min_matrix_free", estimate)
    estimator = _CachedSigmaEstimator(
        _diagonal_operator([1.0, 2.0]), arnoldi_steps=2,
        operator_norm_scale=2.0, seed=100, maximum_evaluations=3,
    )
    assert estimator.evaluate(0j) is not None
    assert estimator.evaluate(0j, refine_with_propack=True) is not None
    cached = estimator.evaluate(1j)
    assert cached is not None and estimator.evaluate(1j) is cached
    assert seeds == [100, 101, 101]
    assert estimator.evaluate(2j) is None


@pytest.mark.parametrize("integer_type", [np.int8, int, np.int32, np.int64])
def test_arnoldi_count_does_not_inherit_the_steps_integer_type(integer_type) -> None:
    result = estimate_sigma_min_matrix_free(
        _diagonal_operator(np.linspace(1.0, 2.0, 48).tolist()),
        0.1 + 0.2j,
        arnoldi_steps=integer_type(40),
        operator_norm_scale=2.0,
        check_residual=True,
    )
    assert result.arnoldi_steps == 40
    assert (result.forward_applications, result.adjoint_applications) == (161, 161)
    assert result.operator_applications == 322
    assert type(result.operator_applications) is int


@pytest.mark.parametrize(("check_residual", "expected"), [(True, 17), (False, 9)])
def test_four_step_breakdown_counts_products_per_direction(check_residual, expected) -> None:
    matrix = jnp.diag(jnp.repeat(jnp.array([1.0, 1.25, 1.5, 1.75]), 2))
    counts = {"forward": 0, "adjoint": 0}

    def count(role, vector):
        def increment(_):
            counts[role] += 1

        jax.debug.callback(increment, vector[0])
        return matrix @ vector

    operator = LinearizedOperator(lambda v: count("forward", v), lambda v: count("adjoint", v), 8)
    result = estimate_sigma_min_matrix_free(
        operator, 0j, arnoldi_steps=8, operator_norm_scale=2.0, check_residual=check_residual,
    )
    jax.effects_barrier()
    assert result.arnoldi_steps == 4
    assert (result.forward_applications, result.adjoint_applications) == (expected, expected)
    assert counts == {"forward": expected, "adjoint": expected}


@pytest.mark.parametrize("check_residual", [True, False], ids=["check-on", "check-off"])
def test_propack_applications_include_both_final_residual_products(monkeypatch, check_residual) -> None:
    counts = {"forward": 0, "adjoint": 0}
    diagonal = jnp.linspace(0.5, 1.0, 10)

    def action(role, vector):
        counts[role] += 1
        return diagonal * vector

    def refine(shifted, **_kwargs):
        # Exercise the reported callback totals independently of a native solver's schedule.
        vector = np.eye(1, diagonal.size, dtype=np.complex128)[0]
        for _ in range(1429):
            shifted.matvec(vector)
        for _ in range(1430):
            shifted.rmatvec(vector)
        return None, None, vector[None, :]

    monkeypatch.setattr(sparse_linalg, "svds", refine)
    operator = LinearizedOperator(lambda v: action("forward", v), lambda v: action("adjoint", v), diagonal.size)
    result = estimate_sigma_min_matrix_free(
        operator, 0j, arnoldi_steps=2, operator_norm_scale=1.0, refine_with_propack=True,
        check_residual=check_residual,
    )
    assert result.solver == "propack"
    assert result.forward_applications == counts["forward"] == 1430
    assert result.adjoint_applications == counts["adjoint"] == 1431
    assert result.operator_applications == 2861


@pytest.mark.parametrize("steps", [1, 4])
def test_nonfinite_action_has_same_outcome_with_and_without_residual_check(steps) -> None:
    entries = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]
    diagonal = jnp.asarray(entries)

    def forward(vector):
        return (diagonal * vector).at[0].set(jnp.nan)

    operator = LinearizedOperator(forward, lambda v: diagonal * v, len(entries))
    count_and_timing = {
        "forward_applications", "adjoint_applications",
        "operator_applications", "forward_adjoint_pairs", "elapsed_seconds",
    }

    def numerics(result):
        return {key: value for key, value in asdict(result).items() if key not in count_and_timing}

    def sigma(check):
        return numerics(estimate_sigma_min_matrix_free(
            operator, 0.5j, arnoldi_steps=steps, operator_norm_scale=4.0, check_residual=check,
        ))

    def ritz(check):
        values, completed, _ = matrix_free_ritz_values(operator, arnoldi_steps=steps, check_residual=check)
        return values, completed

    def path(check, trusted=False):
        return numerics(assess_targeted_pseudospectral_connectivity(
            operator, entries, spectrum_source="diagonal fixture",
            spectrum_complete=trusted, exact_spectrum_points=trusted,
            epsilon_zero_lower_bound=0.25 if trusted else None,
            anchor_count=3, maximum_sigma_min_evaluations=12,
            arnoldi_steps=steps, operator_norm_scale=4.0, refine_origin_with_propack=False,
            bisection_iterations=2, check_residual=check,
        ))

    for estimator in (sigma, ritz, path, lambda check: path(check, trusted=True)):
        try:
            expected = estimator(True)
        except (ValueError, np.linalg.LinAlgError) as error:
            with pytest.raises(type(error)) as off:
                estimator(False)
            assert type(off.value) is type(error)
        else:
            np.testing.assert_equal(estimator(False), expected)
