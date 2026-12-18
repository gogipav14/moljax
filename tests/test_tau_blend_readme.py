"""Fail-closed rendering checks for the tau-blend mask-analysis report."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.make_tau_blend_mask_facts import render_facts
from benchmarks.make_tau_blend_readme import FILES, OUTPUT, _fmt, render
from benchmarks.tau_blend_mask_analysis import build_state


def _copy_results(destination: Path) -> None:
    source = OUTPUT.parent
    for filename in FILES.values():
        shutil.copy2(source / filename, destination / filename)


def _mutate(destination: Path, filename: str, change) -> None:
    path = destination / filename
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")


def test_readme_is_deterministic_current_and_whitespace_clean() -> None:
    """Two renders agree and reproduce the committed README exactly."""
    first = render()
    second = render()
    assert first == second
    assert all(line == line.rstrip() for line in first.splitlines())
    assert "[RENDERER:" not in first
    assert "<!--" not in first
    assert "`N = 1024, m = 8` every single reference caps" in first
    assert "GMRES `J_0` (true) | GMRES `J_0` (preconditioned)" in first
    prose = " ".join(first.split())
    assert "(53 against 57 for the repository blend)" in prose
    assert "(16 against 13, preconditioned, and 17 against 15, true residual)" in prose
    assert OUTPUT.read_text(encoding="utf-8") == first


def test_direct_certificate_table_labels_both_residuals() -> None:
    """Compare direct certificates to the matching residual convention."""
    section = render().split("### Direct certificates for the regularized operator", 1)[1]
    direct = section.split("## 7.", 1)[0]
    assert "GMRES `J` (true) | GMRES `J` (preconditioned)" in direct
    rows = [line for line in direct.splitlines() if line.startswith(("| 128 ", "| 512 ", "| 1024 "))]
    assert [row.split("|")[-3:-1] for row in rows] == [
        [" 10 ", " 9 "],
        [" 15 ", " 14 "],
        [" 19 ", " 17 "],
    ]
    assert "/cases/*/gmres_regularized/preconditioned_stop_count" in direct


def test_lemma6_failure_is_rejected(tmp_path: Path) -> None:
    """A failed scalar-tail lower bound cannot enter the report."""
    _copy_results(tmp_path)

    def fail(document: dict) -> None:
        document["lemma6"][0]["passes"] = False
        document["lemma6"][0]["margin"] = -1

    _mutate(tmp_path, FILES["lemma"], fail)
    with pytest.raises(RuntimeError, match="Lemma 6 lower-bound evidence"):
        render(tmp_path)


def test_missing_origin_only_certificate_evidence_is_rejected(tmp_path: Path) -> None:
    """A centred-enclosure claim requires its origin-only comparison."""
    _copy_results(tmp_path)

    def remove_origin_bound(document: dict) -> None:
        row = next(
            item for item in document["cases"] if item["Y_certificate_selected"]["certified"]
        )
        row["Y_certificate_selected"]["contour_modulus_bound_origin_only"] = None

    _mutate(tmp_path, FILES["active"], remove_origin_bound)
    with pytest.raises(RuntimeError, match="origin-only contour evidence is missing"):
        render(tmp_path)


def test_selected_degree_direct_refresh_renders_without_counterfactual(tmp_path: Path) -> None:
    """A direct refresh of one degree cannot supply an all-degree comparison."""
    _copy_results(tmp_path)

    def refresh(document: dict) -> None:
        selected = document["direct_regularized_full_MJ_certificates"][0]["certificate_ladder"][0]
        selected["recomputation"]["status"] = "recomputed"

    _mutate(tmp_path, FILES["active"], refresh)
    assert "selected-degree-only direct refresh at N = 128" in render(tmp_path)


def test_certified_slower_than_abstained_is_rejected(tmp_path: Path) -> None:
    """The ordering claim fails closed when a certified method becomes slower."""
    _copy_results(tmp_path)

    def slow(document: dict) -> None:
        row = next(
            item
            for item in document["cases"]
            if item["nx"] == 128 and item["m"] == 4 and item["method"] == "cfl_reference_blend_B3"
        )
        row["gmres_regularized"]["true_stop_count"] = 25

    _mutate(tmp_path, FILES["active"], slow)
    with pytest.raises(RuntimeError, match="certified method is slower"):
        render(tmp_path)


def test_nonempty_m2_repository_mask_is_rejected(tmp_path: Path) -> None:
    """The m=2 motivation cannot render if the repository mask becomes non-empty."""
    _copy_results(tmp_path)

    def unmask(document: dict) -> None:
        row = next(
            item
            for item in document["cases"]
            if item["m"] == 2 and item["method"] == "repository_blend_B3"
        )
        row["inactive_count"] = 1

    _mutate(tmp_path, FILES["active"], unmask)
    with pytest.raises(RuntimeError, match="repository mask is non-empty at m = 2"):
        render(tmp_path)


def test_baseline_blend_near_zero_tail_is_rejected(tmp_path: Path) -> None:
    """Part II cannot claim a zero-free blend after a spectral regression."""
    _copy_results(tmp_path)

    def add_tail(document: dict) -> None:
        row = next(item for item in document["spectral_records"] if item["method"] == "tau_blend")
        row["spectrum"]["near_zero_eigenvalue_count"] = 1

    _mutate(tmp_path, FILES["baseline"], add_tail)
    with pytest.raises(RuntimeError, match="blend has a near-zero eigenvalue"):
        render(tmp_path)


def test_loose_tolerance_speed_claim_is_rejected(tmp_path: Path) -> None:
    """Part II fails closed if the blend becomes faster in a loose-tolerance case."""
    _copy_results(tmp_path)

    def make_blend_fast(document: dict) -> None:
        row = next(
            item
            for item in document["work_precision_records"]
            if item["nx"] == 512 and item["m"] == 2 and item["requested_relative_residual"] == 0.01
        )
        row["methods"]["tau_blend"]["median_seconds"] = 0.0

    _mutate(tmp_path, FILES["baseline"], make_blend_fast)
    with pytest.raises(RuntimeError, match="not slower than the fastest scalar"):
        render(tmp_path)


def test_shared_part_i_part_ii_states_and_stopping_counts_match() -> None:
    """The two studies share states and their left-preconditioned counts."""
    active = json.loads((OUTPUT.parent / FILES["active"]).read_text(encoding="utf-8"))
    baseline = json.loads((OUTPUT.parent / FILES["baseline"]).read_text(encoding="utf-8"))
    config = baseline["config"]
    tight = min(config["work_tolerances"])
    work = {
        (row["nx"], row["m"]): row
        for row in baseline["work_precision_records"]
        if row["requested_relative_residual"] == tight
    }
    shared = (
        (512, 2, "repository_blend_B3", 0),
        (1024, 2, "repository_blend_B3", 1),
        (512, 4, "cfl_reference_blend_B3", 0),
        (512, 8, "cfl_reference_blend_B3", 0),
        (1024, 4, "cfl_reference_blend_B3", 0),
        (1024, 8, "cfl_reference_blend_B3", 0),
    )
    for nx, m, method, allowance in shared:
        part_i = next(
            row
            for row in active["cases"]
            if row["nx"] == nx and row["m"] == m and row["method"] == method
        )
        part_i_state = build_state(
            nx,
            m,
            config["analysis_dt"],
            SimpleNamespace(
                x_min=config["x_min"],
                x_max=config["x_max"],
                t0=config["t0"],
                halfwidth=config["halfwidth"],
                epsilon=config["epsilon"],
            ),
        )["u"]
        nonnegative = np.maximum(part_i_state, 0.0)
        cutoff = max(
            config["positivity_absolute_floor"],
            config["positivity_relative_floor"] * np.max(nonnegative),
        )
        part_ii_state = np.where(nonnegative >= cutoff, nonnegative, 0.0)
        assert np.array_equal(part_i_state, np.asarray(part_ii_state))
        part_ii = work[(nx, m)]["methods"]["tau_blend"]["iterations"][0]
        assert abs(part_ii - part_i["gmres_regularized"]["preconditioned_stop_count"]) <= allowance


def test_shared_stopping_count_mismatch_is_rejected(tmp_path: Path) -> None:
    """A Part-II blend count outside the recorded one-step mismatch fails closed."""
    _copy_results(tmp_path)

    def change_count(document: dict) -> None:
        row = next(
            item
            for item in document["work_precision_records"]
            if item["nx"] == 512
            and item["m"] == 2
            and item["requested_relative_residual"] == 1.0e-8
        )
        row["methods"]["tau_blend"]["iterations"][0] += 1

    _mutate(tmp_path, FILES["baseline"], change_count)
    with pytest.raises(RuntimeError, match="Part I/II blend stopping counts disagree"):
        render(tmp_path)


def test_key_values_match_the_facts_renderer() -> None:
    """Representative Part-I values are shared with the facts sheet evidence."""
    readme = render()
    facts, _ = render_facts()
    active = json.loads((OUTPUT.parent / FILES["active"]).read_text(encoding="utf-8"))
    lemma = json.loads((OUTPUT.parent / FILES["lemma"]).read_text(encoding="utf-8"))
    values = (
        active["decision_summary"]["Y_certified_count"],
        active["cases"][9]["Y_spectrum"]["sigma_min"],
        active["direct_regularized_full_MJ_certificates"][0]["certificate_ladder"][0]["rho"],
        min(row["margin"] for row in lemma["lemma6"]),
    )
    for value in values:
        shown = _fmt(value)
        assert shown in readme
        assert shown in facts


def test_direct_refresh_host_does_not_depend_on_the_row_order(tmp_path: Path) -> None:
    """The recomputation paragraph finds the N = 128 record by its grid size."""
    _copy_results(tmp_path)
    reference = render(tmp_path)

    def exchange(document: dict) -> None:
        rows = document["direct_regularized_full_MJ_certificates"]
        rows[0], rows[1] = rows[1], rows[0]

    _mutate(tmp_path, FILES["active"], exchange)
    start = "**Recomputation.**"
    paragraph = render(tmp_path).split(start)[1].split("Source:")[0]
    assert paragraph == reference.split(start)[1].split("Source:")[0]
    assert "second" in paragraph


def test_inconsistent_pending_flag_is_rejected(tmp_path: Path) -> None:
    """A pending flag with a recomputed N = 128 record is an error."""
    _copy_results(tmp_path)

    def add_flag(document: dict) -> None:
        document["certificate_recomputation"]["pending_second_host"] = "direct N=128"

    _mutate(tmp_path, FILES["active"], add_flag)
    with pytest.raises(ValueError, match="do not agree"):
        render(tmp_path)


def test_duplicate_direct_row_is_rejected(tmp_path: Path) -> None:
    """Two direct N = 128 rows make the host of the refresh ambiguous."""
    _copy_results(tmp_path)

    def duplicate(document: dict) -> None:
        rows = document["direct_regularized_full_MJ_certificates"]
        rows.append(rows[0])

    _mutate(tmp_path, FILES["active"], duplicate)
    with pytest.raises(ValueError):
        render(tmp_path)


def test_dense_rerun_is_named_by_revision_and_dates_the_changes() -> None:
    assert "pme_dst_tau_blend_pseudospectral_criterion_92e279e.json" in FILES.values()
    prose = " ".join(render().split())
    assert "The archived rerun at `92e279e` predates the later dense-criterion changes" in prose


def test_runtime_cost_report_leads_with_same_host_ratio() -> None:
    report = render()
    header = "| m | Method | Same-host denominator ratio | Cross-host archived denominator ratio |"
    assert header in report
    assert "| 8 | frozen_mean | 0.316 | 0.533 |" in report
    assert "at 0.316 times the cost of a same-host solve" in " ".join(report.split())
