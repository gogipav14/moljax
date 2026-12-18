"""Verify the new presentation and provenance fields without remeasuring data."""

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

from benchmarks import tau_blend_benchmark_support as support
from benchmarks.make_tau_blend_readme import OUTPUT
from benchmarks.make_tau_blend_table_csvs import tables, write_csvs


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
    assert support.blas_thread_provenance() == {
        "status": "recorded",
        "libraries": [{"internal_api": "test BLAS", "version": "1.2", "num_threads": 6}],
    }


def test_package_versions_match_benchmark_provenance(tmp_path: Path, monkeypatch) -> None:
    script = tmp_path / "benchmark.py"
    script.write_text("# Temporary benchmark script.\n", encoding="utf-8")
    monkeypatch.setattr(support, "REPOSITORY", tmp_path)
    monkeypatch.setattr(support, "git_head", lambda: "test-revision")

    versions = support.package_versions()
    assert set(versions) == {"python", "jax", "jaxlib", "numpy", "scipy"}
    assert all(isinstance(value, str) and value.strip() for value in versions.values())

    provenance = support.benchmark_provenance(script, wall_seconds=0.0)
    assert {key: provenance[key] for key in versions} == versions


def test_every_readme_table_csv_is_committed_and_current(tmp_path: Path) -> None:
    expected = list(tables(OUTPUT.read_text(encoding="utf-8")))
    assert write_csvs(OUTPUT, tmp_path) == len(expected) == 17
    committed = OUTPUT.parent / "tau_blend_tables"
    for filename in tmp_path.glob("*.csv"):
        assert filename.read_bytes() == (committed / filename.name).read_bytes()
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
