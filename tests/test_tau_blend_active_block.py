"""Fast algebra and protocol checks for tau-blend active-block helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pytest

from benchmarks import tau_blend_active_block as audit
from benchmarks.tau_blend_benchmark_support import git_head, sha256_file
from benchmarks.tau_blend_mask_analysis import (
    build_state,
    cfl_mask,
    helmholtz,
    jacobian,
    one_inverse_matrix,
)
from moljax.experimental.tau_blend_active_block import (
    DenseFovDisk,
    emulate_merged_policy,
    extract_active_block,
    lemma1_iteration_bound,
    lemma6_tail_lower_bound,
    true_residual_gmres,
    unrestarted_gmres,
)


def _current_resume_provenance() -> dict[str, str]:
    return {
        "git_commit": git_head(),
        "script_sha256": sha256_file(audit.__file__),
        "backend": jax.default_backend(),
    }


@pytest.mark.parametrize("exchange_rows", [False, True])
def test_pending_direct_refresh_preserves_other_evidence(
    tmp_path: Path, monkeypatch, exchange_rows: bool
) -> None:
    """The selected-degree refresh changes only the pending direct certificate."""
    source = Path(audit.__file__).parent / "results" / "tau_blend_active_block.json"
    output = tmp_path / source.name
    # Put the copy into the pending state. The test then does not depend on
    # the state of the committed file.
    before = json.loads(source.read_text())
    before["provenance"].update(_current_resume_provenance())
    direct = before["direct_regularized_full_MJ_certificates"]
    if exchange_rows:
        direct[0], direct[1] = direct[1], direct[0]
    row_128 = next(i for i, row in enumerate(direct) if row["nx"] == 128)
    entry_128 = next(
        i for i, item in enumerate(direct[row_128]["certificate_ladder"]) if item["certified"]
    )
    pending = direct[row_128]["certificate_ladder"][entry_128]
    if pending["recomputation"]["status"] == "recomputed":
        before["certificate_recomputation"]["recomputed_ladder_entries"] -= 1
    pending["recomputation"] = {"status": "pending second-host recomputation"}
    before["certificate_recomputation"]["pending_second_host"] = (
        "direct regularized full MJ at N=128"
    )
    output.write_text(json.dumps(before))

    def refresh(row: dict) -> dict:
        selected = next(item for item in row["certificate_ladder"] if item["certified"])
        assert (row["nx"], selected["grid"], selected["degree"]) == (128, 565, 12)
        selected["contour_modulus_bound"] = 0.125
        return row

    monkeypatch.setattr(audit, "refresh_full_protocol", refresh)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tau_blend_active_block.py",
            "--resume",
            "--nx",
            "128",
            "--refresh-full-selected",
            "--output",
            str(output),
        ],
    )
    audit.main()
    after = json.loads(output.read_text())
    assert after["cases"] == before["cases"]
    assert after["decision_summary"] == before["decision_summary"]
    assert after["ordering_check"] == before["ordering_check"]
    after_direct = after["direct_regularized_full_MJ_certificates"]
    assert [row for i, row in enumerate(after_direct) if i != row_128] == [
        row for i, row in enumerate(direct) if i != row_128
    ]
    updated = after_direct[row_128]["certificate_ladder"][entry_128]
    assert updated["contour_modulus_bound"] == 0.125
    assert updated["recomputation"]["status"] == "recomputed"
    assert updated["recomputation"]["host"] == "second host"
    assert "pending_second_host" not in after["certificate_recomputation"]
    assert (
        after["certificate_recomputation"]["recomputed_ladder_entries"]
        == before["certificate_recomputation"]["recomputed_ladder_entries"] + 1
    )
    # The count of the summary is equal to the count of the recomputed entries.
    ladders = [row["Y_certificate_ladder"] for row in after["cases"]]
    ladders += [row["certificate_ladder"] for row in after["direct_regularized_full_MJ_certificates"]]
    recomputed = sum(
        item.get("recomputation", {}).get("status") == "recomputed"
        for ladder in ladders
        for item in ladder
    )
    assert after["certificate_recomputation"]["recomputed_ladder_entries"] == recomputed


def _state(nx: int, m: int = 4) -> dict:
    config = SimpleNamespace(
        x_min=-4.0,
        x_max=4.0,
        t0=0.1,
        halfwidth=3.0,
        epsilon=1.0e-5,
    )
    return build_state(nx, m, 0.02, config)


def _blocks(nx: int):
    state = _state(nx)
    mask = cfl_mask(state, state["D"], 0.1)
    preconditioner = one_inverse_matrix(state, state["D"], mask)
    zeroed = np.where(mask, 0.0, state["D"])
    j0 = jacobian(state["L"], zeroed, state["dt"])
    return (
        state,
        mask,
        extract_active_block(preconditioner @ j0, mask),
        extract_active_block(preconditioner @ state["J"], mask),
    )


def _polynomial(matrix: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    value = np.zeros_like(matrix)
    power = np.eye(matrix.shape[0])
    for coefficient in coefficients:
        value += coefficient * power
        power = power @ matrix
    return value


def test_j0_has_exact_identity_block_and_regularization_preserves_y() -> None:
    """The block hypotheses hold exactly at both fast test dimensions."""
    for nx in (32, 64):
        _, _, j0, regularized = _blocks(nx)
        assert np.count_nonzero(j0.E) == 0
        assert np.count_nonzero(j0.F) == 0
        assert np.array_equal(j0.Y, regularized.Y)


def test_lemma1_polynomial_block_identity() -> None:
    """The claimed block polynomial identity holds for random q."""
    rng = np.random.default_rng(20261110)
    for nx in (32, 64):
        _, _, blocks, _ = _blocks(nx)
        coefficients = rng.normal(size=5)
        dimension = blocks.E.shape[0] + blocks.Y.shape[0]
        operator = np.block(
            [
                [np.eye(blocks.E.shape[0]), blocks.X],
                [np.zeros_like(blocks.F), blocks.Y],
            ]
        )
        q_operator = _polynomial(operator, coefficients)
        p_operator = (np.eye(dimension) - operator) @ q_operator
        q_y = _polynomial(blocks.Y, coefficients)
        expected = np.block(
            [
                [np.zeros_like(blocks.E), -blocks.X @ q_y],
                [np.zeros_like(blocks.F), (np.eye(blocks.Y.shape[0]) - blocks.Y) @ q_y],
            ]
        )
        assert np.allclose(p_operator, expected, rtol=2.0e-13, atol=2.0e-13)


def test_lemma6_lower_bound_never_exceeds_dense_tail_count() -> None:
    """The rank-corrected lower bound is below the measured scalar tail."""
    for nx in (32, 64):
        state = _state(nx)
        diffusivity = state["D"]
        floor = float(diffusivity.min())
        rank = int(np.count_nonzero(diffusivity > floor))
        reference = float(diffusivity.max())
        preconditioned = helmholtz(state, reference) @ state["J"]
        measured = int(np.count_nonzero(np.abs(np.linalg.eigvals(preconditioned)) < 0.1))
        bound = lemma6_tail_lower_bound(
            -state["lam"],
            diffusivity_floor=floor,
            scalar_reference=reference,
            dt=state["dt"],
            magnitude_threshold=0.1,
            rank_correction=rank,
        )
        assert bound.lower_bound <= measured


def _synthetic_fov(*, rate: float, enclosed: bool) -> DenseFovDisk:
    return DenseFovDisk(
        angles=np.asarray([0.0]),
        supports=np.asarray([1.0]),
        boundary=np.asarray([1.0 + 0.0j]),
        center=1.0 + 0.0j,
        radius=rate,
        disk_rate=rate,
        origin_enclosed=enclosed,
    )


def test_policy_emulation_uses_merged_thresholds() -> None:
    """Synthetic exact inputs exercise adequate, investigate and abstention."""
    operator = np.diag([1.0, 1.1, 1.2, 1.3])
    adequate = emulate_merged_policy(operator, _synthetic_fov(rate=0.2, enclosed=False))
    investigate = emulate_merged_policy(operator, _synthetic_fov(rate=1.1, enclosed=False))
    indeterminate = emulate_merged_policy(operator, _synthetic_fov(rate=0.2, enclosed=True))
    assert adequate["verdict"] == "adequate"
    assert investigate["verdict"] == "investigate"
    assert indeterminate["verdict"] == "indeterminate"
    assert adequate["thresholds"] == {
        "rate_threshold": 0.9,
        "eps_zero_threshold": 0.1,
        "max_right_real_outliers": 0,
    }
    assert len(adequate["policy_emulation_notes"]) == 4


def test_true_residual_protocol_returns_verified_counts() -> None:
    """The protocol records both stop conventions and verifies the true residual."""
    rng = np.random.default_rng(20261110)
    for nx in (32, 64):
        operator = np.diag(np.linspace(0.2, 2.0, nx)) + 0.02 * np.diag(
            np.ones(nx - 1),
            1,
        )
        preconditioner = np.diag(1.0 / np.diag(operator))
        rhs = rng.normal(size=nx)
        result = true_residual_gmres(
            preconditioner,
            operator,
            rhs,
            tolerance=1.0e-10,
        )
        residual = np.linalg.norm(rhs - operator @ result["x"]) / np.linalg.norm(rhs)
        assert result["converged"]
        assert residual == result["secondary_ratio"]
        assert residual <= 1.0e-10
        assert result["true_stop_count"] is not None
        assert result["preconditioned_stop_count"] is not None


def test_single_grid_refresh_truncates_later_entries_and_uses_all_degrees(monkeypatch) -> None:
    """An earlier certificate becomes the selected grid with recorded provenance."""
    state = {"D": np.ones(2), "L": np.eye(2), "J": np.eye(2), "dt": 1.0}
    monkeypatch.setattr(audit, "_state", lambda nx, m: state)
    monkeypatch.setattr(
        audit,
        "_preconditioner",
        lambda state, method: (np.eye(2), np.zeros(2, dtype=bool), np.ones(1)),
    )
    monkeypatch.setattr(audit, "jacobian", lambda *args: np.eye(2))
    monkeypatch.setattr(
        audit,
        "extract_active_block",
        lambda *args: SimpleNamespace(Y=np.eye(2), lemma1_constant=1.0),
    )
    seen_degrees = []

    def assess(matrix, **settings):
        seen_degrees.append(settings["polynomial_degrees"])
        return SimpleNamespace(certified=True, grid=settings["grid_points_per_axis"])

    monkeypatch.setattr(audit, "assess_dense_pseudospectral_criterion", assess)
    monkeypatch.setattr(
        audit,
        "_certificate_summary",
        lambda result, wall, constant: {"certified": result.certified, "grid": result.grid},
    )
    monkeypatch.setattr(audit, "benchmark_provenance", lambda script, wall: {"git_commit": "test"})
    row = {
        "nx": 32,
        "m": 2,
        "method": "cfl_reference_blend_B3",
        "Y_certificate_ladder": [
            {"grid": 121, "certified": False},
            {"grid": 241, "certified": True},
        ],
        "merged_policy": {"verdict": "indeterminate"},
    }
    refreshed = audit.refresh_case_grid(row, 121)
    assert [entry["grid"] for entry in refreshed["Y_certificate_ladder"]] == [121]
    assert refreshed["Y_certificate_selected"]["grid"] == 121
    assert refreshed["union"] == "certified"
    assert refreshed["Y_certificate_selected"]["recomputation"]["git_commit"] == "test"

    full = {"nx": 32, "certificate_ladder": [{"grid": 121, "certified": True}]}
    assert (
        audit.refresh_full_grid(full)["certificate_ladder"][0]["recomputation"]["git_commit"]
        == "test"
    )
    assert seen_degrees == [audit.DEGREES, audit.DEGREES]

    monkeypatch.setattr(
        audit,
        "assess_dense_pseudospectral_criterion",
        lambda *args, **kwargs: SimpleNamespace(certified=False, grid=121),
    )
    with pytest.raises(RuntimeError, match="selected certificate lost"):
        audit.refresh_case_grid(refreshed, 121)



@pytest.mark.parametrize("row", [0, 1])
def test_lemma1_refuses_nonidentity_inactive_columns(row: int) -> None:
    operator = np.eye(2)
    operator[row, 0] += 0.1
    blocks = extract_active_block(operator, np.array([True, False]))
    assert lemma1_iteration_bound(
        polynomial_degree=4,
        contour_modulus_bound=0.25,
        theorem_prefactor=1.0,
        blocks=blocks,
        target_tolerance=1.0e-8,
    ) is None



def test_null_preconditioned_rhs_is_not_true_residual_convergence() -> None:
    result = true_residual_gmres(
        np.diag([1.0, 0.0]), np.eye(2), np.array([0.0, 1.0]), tolerance=1.0e-8
    )
    assert result["preconditioned_stop_count"] == 0
    assert result["true_stop_count"] is None
    assert result["secondary_ratio"] == 1.0
    assert result["breakdown"] and not result["converged"]



@pytest.mark.parametrize(("field", "recorded"), [
    ("script_sha256", "previous-script-hash"),
    ("backend", "previous-backend"),
])
def test_resume_rejects_mismatched_script_or_backend(tmp_path: Path, monkeypatch, field, recorded):
    source = Path(audit.__file__).parent / "results" / "tau_blend_active_block.json"
    checkpoint = json.loads(source.read_text())
    current = _current_resume_provenance()
    checkpoint["provenance"] = {**current, field: recorded}
    output = tmp_path / source.name
    original = json.dumps(checkpoint)
    output.write_text(original)
    monkeypatch.setattr(sys, "argv", ["tau_blend_active_block.py", "--resume", "--output", str(output)])

    with pytest.raises(ValueError) as error:
        audit.main()

    assert field in str(error.value)
    assert repr(recorded) in str(error.value)
    assert repr(current[field]) in str(error.value)
    assert output.read_text() == original


def test_resume_complete_checkpoint_does_not_write(tmp_path: Path, monkeypatch) -> None:
    source = Path(audit.__file__).parent / "results" / "tau_blend_active_block.json"
    output = tmp_path / source.name
    checkpoint = json.loads(source.read_text())
    checkpoint["provenance"].update(_current_resume_provenance())
    original = json.dumps(checkpoint).encode()
    output.write_bytes(original)
    monkeypatch.setattr(sys, "argv", ["tau_blend_active_block.py", "--resume", "--output", str(output)])

    def reject_write(*args, **kwargs):
        pytest.fail("a complete checkpoint should not be rewritten")

    monkeypatch.setattr(audit, "write_json", reject_write)
    audit.main()
    assert output.read_bytes() == original


def test_resume_complete_checkpoint_at_another_head_raises(tmp_path: Path, monkeypatch) -> None:
    source = Path(audit.__file__).parent / "results" / "tau_blend_active_block.json"
    original = source.read_bytes()
    recorded = json.loads(original)["provenance"]["git_commit"]
    output = tmp_path / source.name
    output.write_bytes(original)
    monkeypatch.setattr(sys, "argv", ["tau_blend_active_block.py", "--resume", "--output", str(output)])

    with pytest.raises(ValueError) as error:
        audit.main()

    assert str(error.value) == f"checkpoint repository head {recorded!r} differs from current {git_head()!r}"
    assert output.read_bytes() == original


@pytest.mark.parametrize(("degree", "prefactor"), [(0, 1.0), (-4, 1.0), (3, np.inf), (3.5, 1.0)])
def test_lemma1_abstains_for_invalid_degree_or_prefactor(degree, prefactor) -> None:
    blocks = extract_active_block(np.eye(3), np.array([True, False, False]))
    assert lemma1_iteration_bound(
        polynomial_degree=degree,
        contour_modulus_bound=0.5,
        theorem_prefactor=prefactor,
        blocks=blocks,
        target_tolerance=1e-8,
    ) is None


@pytest.mark.parametrize("which", ["operator", "rhs", "secondary"])
def test_unrestarted_dense_gmres_rejects_complex_inputs(which) -> None:
    operator = np.eye(2)
    rhs = np.ones(2)
    secondary = None
    if which == "operator":
        operator = operator.astype(complex)
    elif which == "rhs":
        rhs = rhs.astype(complex)
    else:
        secondary = (operator, rhs.astype(complex))
    with pytest.raises(TypeError, match="only real operators"):
        unrestarted_gmres(operator, rhs, 1e-8, 4, secondary=secondary)


@pytest.mark.parametrize("difference", ["head", "configuration"])
def test_resume_rejects_mismatched_checkpoint(tmp_path: Path, monkeypatch, difference) -> None:
    source = Path(audit.__file__).parent / "results" / "tau_blend_active_block.json"
    checkpoint = json.loads(source.read_text())
    checkpoint["provenance"].update(_current_resume_provenance())
    head = checkpoint["provenance"]["git_commit"]
    if difference == "head":
        checkpoint["provenance"]["git_commit"] = "earlier-test-revision"
        message = rf"repository head.*earlier-test-revision.*{head}"
    else:
        checkpoint["configuration"]["epsilon_samples"] = 5
        message = r"configuration.*'epsilon_samples': 5.*'epsilon_samples': 6"

    output = tmp_path / source.name
    original = json.dumps(checkpoint)
    output.write_text(original)
    monkeypatch.setattr(sys, "argv", ["tau_blend_active_block.py", "--resume", "--output", str(output)])
    with pytest.raises(ValueError, match=message):
        audit.main()
    assert output.read_text() == original


def test_resume_appends_provenance_and_records_current_run(tmp_path: Path, monkeypatch) -> None:
    source = Path(audit.__file__).parent / "results" / "tau_blend_active_block.json"
    checkpoint = json.loads(source.read_text())
    record = checkpoint["cases"].pop(0)
    provenance = _current_resume_provenance()
    previous = {**provenance, "wall_seconds": 1.0}
    earlier = {**provenance, "wall_seconds": 2.0}
    current = {**provenance, "wall_seconds": 3.0}
    checkpoint.update(provenance=previous, resumed_from=[earlier], schema="previous-schema")
    output = tmp_path / source.name
    output.write_text(json.dumps(checkpoint))
    monkeypatch.setattr(
        sys, "argv", [
            "tau_blend_active_block.py", "--resume", "--skip-full",
            "--nx", str(record["nx"]), "--m", str(record["m"]), "--method", record["method"],
            "--output", str(output),
        ],
    )
    monkeypatch.setattr(audit, "analyze_case", lambda *_: record)
    monkeypatch.setattr(audit, "benchmark_provenance", lambda *_: current)
    clock = iter((0.0, current["wall_seconds"]))
    monkeypatch.setattr(audit, "perf_counter", lambda: next(clock))
    audit.main()
    result = json.loads(output.read_text())
    assert result["provenance"] == current
    assert result["resumed_from"] == [earlier, previous]
    assert result["schema"] == "tau_blend_active_block_v1"
    assert result["cases"] == [*checkpoint["cases"], record]


@pytest.mark.parametrize("entries", [[0.0, 1.0], [1.0, 1.0]])
def test_ill_scaled_invariant_gmres_uses_measured_residual(entries) -> None:
    matrix = np.diag([1.0, 1.0e-12])
    rhs = np.asarray(entries)
    result = true_residual_gmres(np.eye(2), matrix, rhs, tolerance=1.0e-8)
    measured = np.linalg.norm(rhs - matrix @ result["x"]) / np.linalg.norm(rhs)
    assert result["secondary_ratio"] == measured
    assert result["converged"] == (measured <= 1.0e-8)
    assert result["breakdown"] != result["converged"]


def test_exact_happy_breakdown_is_convergence() -> None:
    result = unrestarted_gmres(np.diag([1.0, 0.5]), np.array([1.0, 0.0]), 1.0e-8, 2)
    assert not result["breakdown"]
    assert result["converged"]
    assert result["primary_ratio"] == 0.0
    assert result["iterations"] == 1


def test_singular_invariant_subspace_reports_its_measured_residual() -> None:
    result = unrestarted_gmres(np.zeros((2, 2)), np.ones(2), 1.0e-8, 2)
    assert result["breakdown"] and not result["converged"]
    assert result["primary_ratio"] == 1.0


def test_checkpoints_keep_startup_identity_after_script_changes(tmp_path, monkeypatch) -> None:
    script = tmp_path / "tau_blend_active_block.py"
    script.write_text("# start-up contents\n")
    output = tmp_path / "checkpoint.json"
    initial = {"script_sha256": sha256_file(script), "git_commit": "start-head", "backend": "cpu"}
    environment = {"git_commit": "start-head", "backend": "cpu"}
    writes = []
    provenance_calls = []

    def provenance(path, wall):
        provenance_calls.append(path)
        return {**environment, "script_sha256": sha256_file(path), "wall_seconds": wall}

    def write(path, payload):
        writes.append(payload["provenance"])
        path.write_text(json.dumps(payload))
        script.write_text("# changed during the run\n")
        environment.update(git_commit="changed-head", backend="changed-backend")

    monkeypatch.setattr(audit, "__file__", str(script))
    monkeypatch.setattr(audit, "benchmark_provenance", provenance)
    monkeypatch.setattr(audit, "write_json", write)
    clock = iter((0.0, 1.0, 2.0))
    monkeypatch.setattr(audit, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(audit, "analyze_case", lambda nx, m, method: {"nx": nx, "m": m, "method": method})
    monkeypatch.setattr(audit, "decision_summary", lambda _rows: {})
    monkeypatch.setattr(audit, "ordering_check", lambda _rows: {})
    monkeypatch.setattr(sys, "argv", [
        str(script), "--nx", "128", "256", "--m", "2", "--method", "cfl_reference_blend_B3",
        "--skip-full", "--output", str(output),
    ])

    audit.main()

    assert writes == [{**initial, "wall_seconds": 1.0}, {**initial, "wall_seconds": 2.0}]
    assert provenance_calls == [str(script)]
    assert sha256_file(script) != initial["script_sha256"]
