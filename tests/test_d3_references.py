"""Regression checks for the D0b reference error accounting."""

import json

from benchmarks import d3_references as refs


def test_primary_d0b_estimates_reproduce_bitwise():
    manifest = json.loads(refs.MANIFEST.read_text())
    for case, source in json.loads(refs.D0B_B1.read_text()).items():
        expected = refs.d0b_expected(source)
        assert expected == {k: v for k, v in manifest["cases"][case].items() if k != "arrays"}
        assert expected["est_err"].hex() == source["est_err"].hex()


def test_fallback_estimates_the_returned_endpoint():
    assert refs.reference_estimate(8.0, 16.0) is None
    archived = {"branch": "fallback", "d1": 8.0, "d2": 16.0, "d3": 1.0, "est_err": 1 / 15}
    result = refs.d0b_expected(archived)
    assert result["p32"] == 4.0
    assert result["est_err"] == 16 / 15
