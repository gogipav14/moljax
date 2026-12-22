"""Checks for the archive-linked τ-blend runtime count correction."""

import hashlib
import json
import sys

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
