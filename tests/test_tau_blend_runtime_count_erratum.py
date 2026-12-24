"""Checks for the archive-linked τ-blend runtime count correction."""

import hashlib
import json
import sys

import numpy as np
import pytest

from benchmarks import tau_blend_runtime_count_erratum as erratum


def test_count_erratum_checksums_match_the_archives():
    document = json.loads(erratum.OUTPUT.read_bytes())
    for name in ("archive", "origin_audit"):
        source = document[name]
        assert hashlib.sha256((erratum.ROOT / source["path"]).read_bytes()).hexdigest() == source["sha256"]
    assert document["archive"]["sha256"] == erratum.ARCHIVE_SHA256
    assert document["replay"]["archive_sha256_verified_after_replay"]
    assert document["replay"]["all_counts_agree"]


def test_count_erratum_matches_archived_steps_and_products():
    archive = json.loads(erratum.ARCHIVE.read_bytes())
    document = json.loads(erratum.OUTPUT.read_bytes())
    audit = json.loads(erratum.ORIGIN_AUDIT.read_bytes())
    origins = {row["pointer"]: row for row in audit["measured_default"]["candidate"]["rows"]}
    assert {key: value for key, value in document.items() if key != "replay"} == erratum.derive()
    assert len(document["records"]) == len(archive["records"]) == 4
    for index, (original, corrected) in enumerate(zip(archive["records"], document["records"], strict=True)):
        assert corrected["record_index"] == index
        assert (corrected["m"], corrected["method"]) == (original["m"], original["method"])
        assert set(corrected["paths"]) == {erratum.EXACT, erratum.PROVISIONAL}
        for mode, path in corrected["paths"].items():
            before = original[mode]
            origin = origins[f"/records/{index}/{mode}"]
            products = origin["forward"] + origin["adjoint"]
            adjoint_check = 2 if mode == erratum.EXACT else 0
            pairs, remainder = divmod(before["operator_applications"] - products - adjoint_check, 2)
            steps = pairs - before["sigma_min_evaluations"] + 1
            assert remainder == 0
            assert path == {
                "sigma_min_evaluations": before["sigma_min_evaluations"],
                "origin_propack_operator_applications": products,
                "adjoint_check_applications": adjoint_check,
                "completed_arnoldi_steps": steps,
                "archived": {
                    "operator_applications": before["operator_applications"],
                    "forward_adjoint_pairs": before["forward_adjoint_pairs"],
                },
                "corrected": {
                    "operator_applications": 8 * steps + 2 * (before["sigma_min_evaluations"] - 1)
                    + products + adjoint_check,
                    "forward_adjoint_pairs": 4 * steps + before["sigma_min_evaluations"] - 1
                    + min(origin["forward"], origin["adjoint"]) + adjoint_check // 2,
                },
            }
        ritz = original[erratum.PROVISIONAL]
        assert corrected["ritz_prepass"] == {
            "ritz_arnoldi_steps": ritz["ritz_arnoldi_steps"],
            "archived_ritz_operator_applications": ritz["ritz_operator_applications"],
            "corrected_ritz_operator_applications": 4 * ritz["ritz_arnoldi_steps"],
        }

    guide = document["reproduction_guide_m4_exact"]
    path = document["records"][1]["paths"][erratum.EXACT]
    for convention, key in (("archived_convention", "archived"), ("corrected_convention", "corrected")):
        total = path[key]["operator_applications"]
        origin = path["origin_propack_operator_applications"]
        assert guide[convention] == {
            "archive_environment_total": total,
            "newer_environment_total": total - origin + guide["newer_environment_propack_products"],
            "path_applications": total - origin - path["adjoint_check_applications"],
        }


def test_count_erratum_refuses_a_one_byte_archive_change(tmp_path, monkeypatch):
    original = erratum.ARCHIVE.read_bytes()
    assert original.endswith(b"\n")
    modified = tmp_path / "archive.json"
    modified.write_bytes(original[:-1] + b" ")
    output = tmp_path / "erratum.json"
    monkeypatch.setattr(sys, "argv", ["erratum", "--archive", str(modified), "--output", str(output)])

    with pytest.raises(ValueError, match=r"archive\.json SHA-256 .* differs from expected"):
        erratum.main()

    assert not output.exists()


def test_count_erratum_defaults_to_stdout_without_overwriting_the_record(tmp_path, monkeypatch, capsys):
    committed = erratum.OUTPUT
    original = committed.read_bytes()
    protected_copy = tmp_path / committed.name
    protected_copy.write_bytes(original)
    monkeypatch.setattr(erratum, "OUTPUT", protected_copy)
    monkeypatch.setattr(sys, "argv", ["erratum"])

    erratum.main()

    assert protected_copy.read_bytes() == original
    assert committed.read_bytes() == original
    assert json.loads(capsys.readouterr().out) == erratum.derive()

    output = tmp_path / "explicit.json"
    monkeypatch.setattr(sys, "argv", ["erratum", "--output", str(output)])
    erratum.main()
    assert json.loads(output.read_text()) == erratum.derive()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(("actual", "expected"), [
    (1.0 + 5e-11, 1.0),
    (0.0, -0.0),
    (float("inf"), float("inf")),
    (float("-inf"), float("-inf")),
    (float("nan"), float("nan")),
])
def test_replay_float_agreement(actual, expected):
    differences = erratum._check_replay("/records/0/path", {"bound": actual}, {"bound": expected})
    assert 0.0 <= differences["bound"] <= erratum.FLOAT_RELATIVE_TOLERANCE


@pytest.mark.parametrize(("field", "actual", "expected"), [
    ("sigma_min_evaluations", 4, 3),
    ("sigma_min_evaluations", 3.0, 3),
    ("sigma_min_evaluations", True, 1),
    ("certified", False, True),
    ("certified", 1, True),
    ("verdict", "provisional_window", "certified"),
    ("eps_connect_path_upper", 0.0, None),
    ("sampled_path_maximum", 1.00000001, 1.0),
    ("sampled_path_maximum", 1.0, float("inf")),
    ("sampled_path_maximum", float("inf"), 1.0),
    ("sampled_path_maximum", float("inf"), float("-inf")),
    ("sampled_path_maximum", 1.0, float("nan")),
    ("sampled_path_maximum", float("nan"), 1.0),
])
def test_replay_rejects_mismatches(field, actual, expected):
    with pytest.raises(RuntimeError) as raised:
        erratum._check_replay("/records/0/path", {field: actual}, {field: expected})
    message = str(raised.value)
    assert f"/records/0/path/{field} returned {actual!r}, expected {expected!r}" in message
    if isinstance(expected, float):
        assert "relative tolerance 1e-09" in message


def test_replay_rejects_float32_rounding_above_tolerance():
    archived = 0.8700104890325625
    replayed = np.float32(archived)
    pointer = f"/records/0/{erratum.PROVISIONAL}"
    field = "sampled_path_maximum"

    with pytest.raises(RuntimeError) as raised:
        erratum._check_replay(pointer, {field: replayed}, {field: archived})

    assert str(raised.value) == (
        f"replay {pointer}/{field} returned {replayed!r}, expected {archived!r}"
        " (relative tolerance 1e-09)"
    )


def test_replay_accepts_matching_numpy_float64():
    archived = 0.8700104890325625
    actual = {"sampled_path_maximum": np.float64(archived)}
    expected = {"sampled_path_maximum": archived}
    assert erratum._check_replay("/records/0/path", actual, expected) == {"sampled_path_maximum": 0.0}


def test_replay_reports_the_tolerance_and_maximum_per_field(monkeypatch):
    monkeypatch.syspath_prepend(str(erratum.ROOT / "benchmarks"))
    from benchmarks import pme_dst_tau_blend_pseudospectral_runtime_estimator as runtime

    archive = json.loads(erratum.ARCHIVE.read_bytes())
    corrections = erratum.derive()
    archive["records"] = archive["records"][:1]
    corrections["records"] = corrections["records"][:1]
    recorded = archive["records"][0]
    correction = corrections["records"][0]
    replayed = []
    for mode, multiplier in ((erratum.EXACT, 1.0 + 2e-11), (erratum.PROVISIONAL, 1.0 + 5e-11)):
        path = correction["paths"][mode]
        replayed.append({
            **recorded[mode],
            **path["corrected"],
            "origin_propack_operator_applications": path["origin_propack_operator_applications"],
        })
        replayed[-1]["sampled_path_maximum"] *= multiplier
    replayed[1]["ritz_operator_applications"] = correction["ritz_prepass"]["corrected_ritz_operator_applications"]
    monkeypatch.setattr(runtime, "_connectivity_estimates", lambda *args, **kwargs: replayed)
    monkeypatch.setattr(runtime, "_state", lambda *args: None)
    monkeypatch.setattr(runtime, "_operator", lambda *args: None)

    replay = erratum._replay(archive, corrections, None)

    field = "sampled_path_maximum"
    actual = replayed[1][field]
    expected = recorded[erratum.PROVISIONAL][field]
    assert replay["float_relative_tolerance"] == 1e-9
    assert replay["max_float_relative_difference"] == {
        "eps_connect_path_upper": 0.0,
        "sampled_path_maximum": abs(actual - expected) / max(abs(actual), abs(expected)),
        "lipschitz_path_upper": 0.0,
        "spectrum_coverage_upper": 0.0,
    }
    assert replay["archive_fields_agree"] == list(erratum.REPLAY_FIELDS)


def test_replay_reports_the_float64_difference_of_a_float32_value(monkeypatch):
    monkeypatch.syspath_prepend(str(erratum.ROOT / "benchmarks"))
    from benchmarks import pme_dst_tau_blend_pseudospectral_runtime_estimator as runtime

    archive = json.loads(erratum.ARCHIVE.read_bytes())
    corrections = erratum.derive()
    archive["records"] = archive["records"][:1]
    corrections["records"] = corrections["records"][:1]
    recorded = archive["records"][0]
    correction = corrections["records"][0]
    field = "sampled_path_maximum"
    archived = 1.0 + 5e-10
    actual = np.float32(1.0)
    recorded[erratum.PROVISIONAL][field] = archived
    replayed = [
        {
            **recorded[mode],
            **correction["paths"][mode]["corrected"],
            "origin_propack_operator_applications": correction["paths"][mode]["origin_propack_operator_applications"],
        }
        for mode in erratum.PATH_FIELDS
    ]
    replayed[1][field] = actual
    replayed[1]["ritz_operator_applications"] = correction["ritz_prepass"]["corrected_ritz_operator_applications"]
    monkeypatch.setattr(runtime, "_connectivity_estimates", lambda *args, **kwargs: replayed)
    monkeypatch.setattr(runtime, "_state", lambda *args: None)
    monkeypatch.setattr(runtime, "_operator", lambda *args: None)

    replay = erratum._replay(archive, corrections, None)

    observed = replay["max_float_relative_difference"][field]
    assert isinstance(observed, float)
    assert observed == (archived - float(actual)) / archived
    assert 0 < observed < erratum.FLOAT_RELATIVE_TOLERANCE
