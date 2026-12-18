"""Verify the new presentation and provenance fields without remeasuring data."""

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

from benchmarks.make_tau_blend_readme import OUTPUT
from benchmarks.make_tau_blend_table_csvs import tables, write_csvs
from benchmarks.tau_blend_benchmark_support import blas_thread_provenance


def test_blas_provenance_records_actual_threadpools_without_paths(monkeypatch) -> None:
    monkeypatch.setitem(
        sys.modules,
        "threadpoolctl",
        SimpleNamespace(
            threadpool_info=lambda: [
                {
                    "user_api": "blas", "num_threads": 6, "internal_api": "test BLAS",
                    "version": "1.2", "filepath": "irrelevant private path",
                },
                {"user_api": "openmp", "num_threads": 4},
            ],
        ),
    )
    assert blas_thread_provenance() == {
        "status": "recorded",
        "libraries": [{"internal_api": "test BLAS", "version": "1.2", "num_threads": 6}],
    }


def test_every_readme_table_csv_matches_the_archived_values(tmp_path: Path) -> None:
    expected = list(tables(OUTPUT.read_text(encoding="utf-8")))
    assert write_csvs(OUTPUT, tmp_path) == len(expected) == 17
    committed = OUTPUT.parent / "tau_blend_tables"
    for filename in tmp_path.glob("*.csv"):
        archived = committed / filename.name
        if filename.name == "11-10-cost-of-the-certificate-and-a-corrected-claim.csv":
            # Section 10 now leads with the same-host column. Its archived CSV
            # keeps the original schema, but all four rows still match.
            with archived.open(newline="", encoding="utf-8") as handle:
                old_header, *old_rows = csv.reader(handle)
            with filename.open(newline="", encoding="utf-8") as handle:
                new_header, *new_rows = csv.reader(handle)
            assert old_header == [
                "m", "Method", "Archived denominator ratio", "Same-host denominator ratio",
            ]
            assert new_header == [
                "m", "Method", "Same-host denominator ratio", "Cross-host archived denominator ratio",
            ]
            assert new_rows == [[m, method, same, cross] for m, method, cross, same in old_rows]
        else:
            assert filename.read_bytes() == archived.read_bytes()
    with (tmp_path / "index.csv").open(newline="", encoding="utf-8") as handle:
        index = list(csv.DictReader(handle))
    entry = next(r for r in index if r["README heading"] == "Direct certificates for the regularized operator")
    with (tmp_path / entry["File"]).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["GMRES `J` (true)"], row["GMRES `J` (preconditioned)"]) for row in rows] == [
        ("10", "9"), ("15", "14"), ("19", "17")
    ]


def test_csv_handles_an_escaped_markdown_pipe() -> None:
    assert list(tables("# T\n| Foo | Bar |\n|---|---:|\n| a \\| b | 2 |\n")) == [
        ("T", [["Foo", "Bar"], ["a | b", "2"]])
    ]
