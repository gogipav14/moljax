import hashlib
import json
import sys
from subprocess import CompletedProcess

import pytest

from benchmarks import d3_references as references
from benchmarks import d3_reproduction as reproduction
from benchmarks import d3_work_precision as d3
from benchmarks import d3_work_precision_analysis as analysis
from benchmarks import d3b_fixed_pairs as fixed
from benchmarks import d3b_graded_decomposition as graded
from benchmarks import make_d3_summaries


def test_stage_a_retries_failures_without_erasing_the_log(tmp_path, monkeypatch):
    tasks = [("P1", 8, "S0", value) for value in (0.1, 0.01, 0.001)]
    earlier = [
        {"problem": name, "N": n, "config": config, "rtol": rtol, "status": status}
        for (name, n, config, rtol), status in zip(
            tasks, ("worker failed", "not run (time)", "non-finite"), strict=True
        )
    ]
    log = tmp_path / "stage_a.jsonl"
    for row in earlier:
        d3.append(log, row)
    original = log.read_bytes()
    calls = []

    def worker(mode, name, n, config, value, strict):
        calls.append((name, n, config, value))
        output = {"problem": name, "N": n, "config": config, "status": "finite"}
        return CompletedProcess([], 0, stdout=json.dumps(output))

    monkeypatch.setattr(d3, "WORK_DIR", tmp_path)
    monkeypatch.setattr(d3, "_tasks", lambda: iter(tasks))
    monkeypatch.setattr(d3, "_worker", worker)
    monkeypatch.setattr(d3, "verify_references", lambda: None)
    monkeypatch.setattr(d3, "check_environment", lambda strict: {})
    d3.stage_a()
    assert calls == tasks[:2]
    assert log.read_bytes().startswith(original)
    assert [row["status"] for row in analysis.read_rows(tmp_path)] == [
        "finite",
        "finite",
        "non-finite",
    ]
    d3.stage_a()
    assert calls == tasks[:2]


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ([4, 4], "current data contain duplicate"),
        ([4], r"missing=\[.+\]; extra=\[\]"),
        ([4, 8, 16], r"missing=\[\]; extra=\[.+\]"),
    ],
)
def test_compare_requires_exact_unique_keys(steps, message):
    row = {"problem": "P1", "N": 8, "config": "F"}
    source = [dict(row, steps=value) for value in (4, 8)]
    current = [dict(row, steps=value) for value in steps]
    with pytest.raises(RuntimeError, match=message):
        reproduction.compare(source, current, ())


def test_documented_regeneration_from_empty_work_directory(tmp_path, monkeypatch):
    results = tmp_path / "benchmarks/results"
    results.mkdir(parents=True)
    work = tmp_path / "work"
    row = {
        "problem": "P1",
        "N": 8,
        "config": "S0",
        "rtol": 0.001,
        "NFE": 12,
        "success": True,
        "validity": "valid",
        "status": "finite",
        "error_inf_relative": 0.001,
    }
    manifest = results / "d3_references.json"
    archive = results / "d3_references.npz"
    monkeypatch.setattr(references, "CASES", (("P1", 8),))
    monkeypatch.setattr(references, "D3_CONFIRMATION", {"P1_8": (1e-12, "exact")})
    monkeypatch.setattr(references, "MANIFEST", manifest)
    monkeypatch.setattr(references, "OUTPUT", archive)
    references.main()
    runner = tmp_path / "runner_measured.py"
    runner.write_text("from benchmarks.d3_work_precision import setup\n")
    historical = {
        "git_commit": "historical-head",
        "script_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
    }
    fresh = {"git_commit": "fresh-head", "script_sha256": "fresh-runner-sha"}

    def stage_a(strict):
        assert not list(work.iterdir())
        (work / "stage_a.jsonl").write_text(json.dumps(row) + "\n")

    monkeypatch.setattr(d3, "ROOT", tmp_path)
    monkeypatch.setattr(d3, "WORK_DIR", None)
    monkeypatch.setattr(d3, "REFS", archive)
    monkeypatch.setattr(d3, "REF_MANIFEST", manifest)
    monkeypatch.setattr(d3, "CASES", (("P1", 8),))
    monkeypatch.setattr(d3, "check_environment", lambda strict=False: fresh)
    monkeypatch.setattr(d3, "_tasks", lambda: iter([("P1", 8, "S0", 0.001)]))
    monkeypatch.setattr(d3, "stage_a", stage_a)
    monkeypatch.setattr(d3, "probes", lambda strict: (work / "probe_P1_8.json").write_text("{}"))
    monkeypatch.setattr(analysis, "timing_plan", lambda rows: {})
    monkeypatch.setattr(analysis, "determinism", lambda *args: {})
    monkeypatch.setattr(analysis, "run_timing", lambda *args: None)
    monkeypatch.setattr(analysis, "timed_summary", lambda *args: {})
    monkeypatch.setattr(make_d3_summaries, "RESULTS", results)
    monkeypatch.setattr(make_d3_summaries, "REPORT", results / "D3B_SUMMARY.md")
    monkeypatch.setattr(make_d3_summaries, "render", lambda payload, exports=None: "D3 fixture\n")
    monkeypatch.setattr(make_d3_summaries, "render_d3b_base", lambda payload: "D3b fixture\n")
    monkeypatch.setattr(make_d3_summaries, "render_full", lambda exports=None: "D3b fixture\n")
    monkeypatch.setattr(sys, "argv", ["d3_work_precision.py", "all", "--work-dir", str(work)])
    d3.main()

    payload = json.loads((results / "d3_work_precision.json").read_text())
    assert payload["provenance"]["script_sha256"] == fresh["script_sha256"]
    monkeypatch.setattr(fixed, "D3_JSON", results / "d3_work_precision.json")
    monkeypatch.setattr(fixed, "OUTPUT", results / "d3b_fixed_pairs.json")
    monkeypatch.setattr(fixed, "REPORT", results / "D3B_SUMMARY.md")
    monkeypatch.setattr(fixed, "SCRATCH", None)
    monkeypatch.setattr(fixed, "RAW", None)
    monkeypatch.setattr(fixed, "nfe_check", lambda: {})
    monkeypatch.setattr(fixed, "spot_check", lambda _: [])

    def run_ladders(_):
        fixed.RAW.write_text("")
        return []

    monkeypatch.setattr(fixed, "run_ladders", run_ladders)
    monkeypatch.setattr(graded, "OUTPUT", results / "d3b_graded_decomposition.json")
    monkeypatch.setattr(graded, "REPORT", results / "D3B_SUMMARY.md")
    monkeypatch.setattr(graded, "render", lambda: {"decomposition": [], "ladders": []})
    monkeypatch.setattr(
        sys, "argv", ["d3b_fixed_pairs.py", "all", "--work-dir", str(tmp_path / "fixed")]
    )
    fixed.main()
    graded.main()
    monkeypatch.setattr(sys, "argv", ["make_d3_summaries.py"])
    make_d3_summaries.main()
    assert (results / "D3_SUMMARY.md").read_text() == "D3 fixture\n"
    assert (results / "D3B_SUMMARY.md").read_text() == "D3b fixture\n"
    study = tmp_path / "study.json"
    study.write_text(json.dumps({"records": [row]}))
    study_d3b = tmp_path / "study_d3b.json"
    study_d3b.write_text('{"ladders": []}')
    monkeypatch.setattr(reproduction, "RESULTS", results)

    def historical_blob(args, cwd):
        assert args == [
            "git",
            "show",
            f"{reproduction.RUNNER_BLOB_COMMIT}:benchmarks/results/d3_work_precision.json",
        ]
        return json.dumps({"provenance": historical}).encode()

    monkeypatch.setattr(reproduction.subprocess, "check_output", historical_blob)
    reproduction.main(study, study_d3b, runner)
    report = json.loads((results / "d3_reproduction.json").read_text())
    assert report["runner_refactor"]["measurement_head_commit"] == historical["git_commit"]
    assert report["runner_refactor"]["all_identical"]
    assert report["d3"]["records_identical"] == 1
