"""Reproduce the archived PME origin values with the default PROPACK budget."""

import importlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from moljax.conditioning import LinearizedOperator
from moljax.experimental.pseudospectral_criterion_matrix_free import (
    _PropackBudgetExhausted,
    assess_targeted_pseudospectral_connectivity,
    estimate_sigma_min_matrix_free,
    matrix_free_ritz_values,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"


@pytest.mark.parametrize("index", range(4))
def test_pme_archive_with_default_origin_budget(index, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    bench = importlib.import_module("pme_dst_tau_blend_pseudospectral_runtime_estimator")
    archive = json.loads(
        (RESULTS / "pme_dst_tau_blend_pseudospectral_runtime_estimator.json").read_text()
    )
    audit = json.loads((RESULTS / "tau_blend_origin_budget_audit.json").read_text())
    cap = audit["measured_default"]["default"]
    assert isinstance(cap, int)
    config = bench.RuntimeEstimatorConfig(**archive["config"])
    row = archive["records"][index]
    exponent, method = row["m"], row["method"]
    scale = row["operator_norm_scale"]["matrix_free_estimate_with_safety_factor"]
    spectra = bench._stored_spectral_records(config)
    grid = bench.NodeCenteredDirichletGrid.uniform(config.nx, config.x_min, config.x_max)
    jax.config.update("jax_enable_x64", True)
    op = bench._operator(bench._state(grid, exponent, config), grid, exponent, method, config)
    exact_points = bench._complex_values(spectra[exponent, method]["eigenvalues"])
    ritz_points, _, _ = matrix_free_ritz_values(
        op, arnoldi_steps=config.spectrum_arnoldi_steps, seed=20261060 + exponent
    )
    for field, points, exact, seed in (
        ("exact_spectrum_sparse_paths", exact_points, True, 20261050),
        ("fully_matrix_free_runtime_estimate", ritz_points, False, 20261070),
    ):
        old = row[field]
        new = assess_targeted_pseudospectral_connectivity(
            op,
            points,
            spectrum_source=old["spectrum_source"],
            spectrum_complete=exact,
            exact_spectrum_points=exact,
            epsilon_zero_lower_bound=old["epsilon_zero_lower_bound"],
            arnoldi_steps=config.sigma_arnoldi_steps,
            operator_norm_scale=scale,
            anchor_count=len(points),
            maximum_sigma_min_evaluations=config.maximum_sigma_min_evaluations,
            bisection_iterations=config.bisection_iterations,
            seed=seed + exponent,
        )
        assert new.verdict == old["verdict"]
        assert new.epsilon_zero_estimate == pytest.approx(
            old["epsilon_zero_estimate"], rel=1e-12, abs=1e-14
        )
        assert new.epsilon_zero_lower_bound == old["epsilon_zero_lower_bound"]
        assert 0 < new.origin_propack_operator_applications <= cap

    old = row["sigma_min_validation"]["points"][0]["matrix_free"]
    new = estimate_sigma_min_matrix_free(
        op,
        0j,
        arnoldi_steps=config.sigma_arnoldi_steps,
        operator_norm_scale=scale,
        seed=20261030,
        refine_with_propack=True,
        propack_operator_budget=cap,
    )
    tolerance = 1.0e-6 if new.solver == "propack" else 1.0e-8
    assert new.converged == (
        old["normal_residual_norm"] <= tolerance * old["squared_rayleigh_quotient"]
    )
    assert new.estimate == pytest.approx(old["estimate"], rel=1e-12, abs=1e-14)
    assert 0 < new.propack_operator_applications <= cap
    jax.clear_caches()


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_default_origin_budget_abstains_on_large_nonnormal_operator():
    jax.config.update("jax_enable_x64", True)
    n = 4096

    @jax.jit
    def forward(v):
        return v - jnp.pad(v[1:], (0, 1))

    @jax.jit
    def adjoint(v):
        return v - jnp.pad(v[:-1], (1, 0))

    op = LinearizedOperator(forward, adjoint, n)
    result = assess_targeted_pseudospectral_connectivity(
        op,
        [1.0],
        spectrum_source="triangular spectrum",
        spectrum_complete=True,
        exact_spectrum_points=True,
        arnoldi_steps=2,
        operator_norm_scale=2.0,
    )
    assert result.verdict == "unresolved"
    assert result.reason_code == "origin_refinement_budget_exhausted"
    assert result.origin_propack_operator_applications == 2560
    assert result.epsilon_zero_estimate is None



@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_small_propack_budget_counts_denials_without_applying_products() -> None:
    jax.config.update("jax_enable_x64", True)
    n = 40
    matrix = jnp.eye(n) - jnp.eye(n, k=1)
    applications = 0

    def apply(action: jax.Array, vector: jax.Array) -> jax.Array:
        nonlocal applications
        applications += 1
        return action @ vector

    op = LinearizedOperator(
        lambda v: apply(matrix, v), lambda v: apply(matrix.conj().T, v), n,
    )
    with pytest.raises(_PropackBudgetExhausted) as exc_info:
        estimate_sigma_min_matrix_free(
            op, 0j, operator_norm_scale=2.0, refine_with_propack=True, propack_operator_budget=6,
        )
    exhaustion = exc_info.value
    assert exhaustion.operator_applications == applications <= 6
    assert exhaustion.denied_callbacks > 0
