"""CPU checks for the study's planning, sealing and device kernels."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import d3_gpu_confirmation as gpu


@pytest.fixture
def work():
    scratch = Path.home() / "moljax_scratch"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        yield Path(directory)


@pytest.mark.parametrize(("delta", "expected"), [(1, True), (3, True), (4, False)])
def test_count_band(delta, expected):
    cpu = {"attempts": 201, "success": True, "error_inf_relative": 1.0}
    gpu_row = {**cpu, "attempts": 201 + delta}
    assert gpu.count_gate(cpu, gpu_row)["pass"] is expected
    assert not gpu.count_gate(cpu, {**gpu_row, "success": False})["pass"]


@pytest.mark.parametrize(
    ("ratio", "expected"), [(0.899, False), (0.9, True), (1.1, True), (1.101, False)]
)
def test_error_band_and_model(ratio, expected):
    cpu = {"attempts": 10, "success": True, "error_inf_relative": 1.0}
    row = {**cpu, "attempts": 8, "error_inf_relative": ratio}
    assert gpu.count_gate(cpu, row)["pass"] is expected
    assert not gpu.count_gate(cpu, {**row, "attempts": 7})["pass"]
    assert gpu.model_gate([0.75, 0.8, 1.5, 1.1, 0.7], 5)["pass"]
    assert not gpu.model_gate([0.74, 0.8, 1.5, 1.1, 0.7], 5)["pass"]


def test_cap_plan():
    times = {"slow": 6, "fast": 1}
    full = gpu.plan_cap(times, 10, 800)
    assert (full["fallback"], full["over_cap"], full["predicted_seconds"]) == (False, False, 717)
    fallback = gpu.plan_cap(times, 10, 400)
    assert fallback["runs"] == {"slow": 4, "fast": 10}
    assert (fallback["fallback"], fallback["over_cap"], fallback["predicted_seconds"]) == (
        True,
        False,
        357,
    )
    assert gpu.plan_cap(times, 10, 350)["over_cap"]
    assert gpu.plan_cap({"exact": 5}, 0, 100)["runs"] == {"exact": 10}


def model_inputs():
    records = {}
    for config, transforms, nfe in [("S0", 54, 12), ("E0b", 22, 5)]:
        for i, error in enumerate((1e-5, 1e-3)):
            key = f"{config}{i}"
            attempts = 4 // (i + 1)
            records[key] = {
                "id": key,
                "problem": "P2",
                "N": 128,
                "config": config,
                "success": True,
                "error_inf_relative": error,
                "attempts": attempts,
                "NFE": nfe * attempts,
                "transforms": transforms * attempts,
            }
    micro = [
        {"id": key, "median_seconds": seconds}
        for key, seconds in {
            "P2/128/fft": 0.001,
            "P2/128/S0": 0.2,
            "P2/128/E0b": 0.1,
            "P2/512/S0": 0.3,
            "P2/512/E0b": 0.2,
        }.items()
    ]
    return records, micro


def test_parent_models_do_not_touch_devices(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("parent touched JAX devices")

    monkeypatch.setattr(gpu.d3.jax, "devices", forbidden)
    monkeypatch.setattr(gpu.d3.jax, "default_backend", forbidden)
    records, micro = model_inputs()
    result = gpu.predictions(records, micro, "model-check")
    assert result["records"]["S00"] == pytest.approx({"M1": 4 * 54 * 0.001, "M2": 0.8})
    assert result["Q_pred"]["P2/128/E0b"] == pytest.approx(2)
    assert result["Q_proj"]["P2/512"] == pytest.approx(1.5)
    bracket = list(records.values())[:2]
    values = {"S00": 0.8, "S01": 0.4}
    assert gpu.bracket_values(bracket, values)["value"] == pytest.approx((0.8 * 0.4) ** 0.5)
    assert gpu.bracket_values(bracket, values, {"S00": 1e-7, "S01": 1e-6})[
        "bracket_from_cpu_errors"
    ]
    assert gpu.plan_cap({"a": 0.8}, 0, 100)["predicted_seconds"] == pytest.approx(80.8)


def test_bootstrap_seed():
    first = {"ids": ("a", "b"), "weight": 0.5}
    second = {"ids": ("c", "d"), "weight": 0.5}
    values = {"a": [1.0, 1.2, 1.3], "b": [0.8, 0.9], "c": [0.5, 0.6], "d": [0.4, 0.5]}
    a = gpu.bootstrap(first, second, values, np.random.default_rng(gpu.BOOT_SEED))
    b = gpu.bootstrap(first, second, values, np.random.default_rng(gpu.BOOT_SEED))
    assert a == b
    assert 1 < a[0] < a[1] < 4


def test_table_is_the_frozen_selection():
    records = gpu.source_rows()
    protocol = gpu.PROTOCOL.read_text()
    table = protocol.split("## Table 1. Confirmation records\n")[1].split("\nSource:")[0]
    ids = [line.split("|")[1].strip() for line in table.splitlines() if line.startswith("| P")]
    assert len(records) == 34 and all(r["config"] != "E0a" for r in records.values())
    assert ids == list(records)
    assert protocol.endswith(gpu.protocol_tables())


@pytest.mark.parametrize("folder", ["home", "root", "content", "Users"])
def test_identifier_paths(folder):
    assert gpu.identifiers({"tag": ["prefix/" + folder + "/suffix"]}, "fake-host", "fake-user")


def test_identifier_drive_host_user():
    assert gpu.identifiers("My" + "Drive", "fake-host", "fake-user")
    assert gpu.identifiers("data from FAKE-HOST", "fake-host", "fake-user")
    assert gpu.identifiers("data for fake-user", "fake-host", "fake-user")
    assert not gpu.identifiers({"tag": "laptop CPU (AMD Ryzen 7 5800H)"}, "fake-host", "fake-user")


def child(*args):
    return subprocess.run(
        [sys.executable, str(Path(gpu.__file__).resolve()), *map(str, args)],
        cwd=gpu.ROOT,
        env={**os.environ, "PYTHONPATH": ".", "JAX_PLATFORMS": "cpu"},
        text=True,
        capture_output=True,
        timeout=40,
        check=False,
    )


def test_run_requires_gpu(work):
    out = child("run", "--work-dir", work)
    assert out.returncode != 0
    assert "requires a GPU backend" in out.stderr


def test_microbench_child(work):
    payload = {
        "case": ("P2", 16),
        "tasks": [
            ("S0", None, 0.1, (1e-7, 1e-4)),
            ("E0b", None, 0.1, (1e-7, 1e-4)),
            ("F", 1000, 0.1, None),
        ],
    }
    out = child("_child", "microbench", work, gpu.json.dumps(payload))
    assert out.returncode == 0, out.stderr
    rows = gpu.rows(work, "microbench")
    assert [r["config"] for r in rows] == ["S0", "E0b", "F"]
    assert all(0 < r["median_seconds"] < float("inf") for r in rows)


def test_validate_fails_if_prediction_is_tampered(work):
    records = gpu.source_rows()
    selected = gpu.selected_records("smoke", records)
    for (name, n), tasks in gpu.micro_tasks(records, "smoke").items():
        for config, steps, _, _ in tasks:
            gpu.append(
                work,
                "microbench",
                {
                    "id": gpu.micro_key(name, n, config, steps),
                    "K": 200,
                    "seconds": [0.001] * gpu.MICRO_RUNS,
                    **gpu.stats([0.001] * gpu.MICRO_RUNS),
                },
            )
    predictions = gpu.predictions(selected, gpu.rows(work, "microbench"), "smoke", records)
    assert set(predictions["Q_proj"]) == {"P2/64", "P2/128"}
    sealed = {"mode": "smoke", "predictions": predictions, "memory_budget_gb": 4.5}
    gpu.put(work / "predictions.json", sealed)
    gpu.put(
        work / "seal.json",
        {
            "predictions_sha256": gpu.sha(work / "predictions.json"),
            "sealed_utc": "2026-12-02T00:00:00+00:00",
        },
    )
    times = {key: p["M2"] for key, p in predictions["records"].items()}
    plan = {**gpu.plan_cap(times, 0, 3600, True), "priced_cap_seconds": 3600}
    gpu.put(work / "plan.json", plan)
    gpu.put(work / "status.json", {"status": "complete"})
    gpu.append(work, "env", {"backend": "cpu", "x64": True})
    for key, r in selected.items():
        gpu.append(
            work,
            "counts",
            {
                "id": key,
                "attempts": r["attempts"],
                "error_inf_relative": r["error_inf_relative"],
                "success": True,
                "peak_bytes_in_use": None,
            },
        )
    for key, session, block, rep in sorted(gpu.timing_units(plan, gpu.rows(work, "counts"))):
        gpu.append(
            work,
            "timing",
            {
                "id": key,
                "session": session,
                "block": block,
                "rep": rep,
                "seconds": times[key],
                "endpoint_sha256": "0" * 64,
                "utc": "2026-12-02T00:00:01+00:00",
            },
        )
    gpu.append(work, "phases", {"phase": "summary", "seconds": 0.01})
    gpu.write_final(work, gpu.summary(work, sealed))
    assert gpu.validate(work) == 0

    timing = work / "timing.jsonl"
    timing.write_bytes(b"".join(timing.read_bytes().splitlines(keepends=True)[:-1]))
    with pytest.raises(RuntimeError, match="use summarize --allow-incomplete"):
        gpu.summarize(work)
    assert gpu.summarize(work, allow_incomplete=True) == 0
    partial = gpu.read(work / "final/d3_gpu_confirmation.json")
    assert partial["integrity"]["timing units"] == "incomplete"
    assert partial["gates"]["G-count"] == "PASS"
    assert any(r["n_present"] == 1 and r["n_planned"] == 2 for r in partial["missing_units"])
    assert gpu.validate(work) == 0

    sealed["predictions"]["scale_seconds"] = 1
    gpu.put(work / "predictions.json", sealed)
    assert gpu.validate(work) != 0


def test_truncated_last_row_is_redone(work, capsys):
    path = work / "counts.jsonl"
    path.write_bytes(b'{"id":"done"}\n{"id":"to')
    assert gpu.rows(work, "counts") == [{"id": "done"}]
    assert "Warning: skipping a truncated final line in counts.jsonl" in capsys.readouterr().out
    gpu.append(work, "counts", {"id": "todo"})
    assert gpu.rows(work, "counts") == [{"id": "done"}, {"id": "todo"}]
    path.write_bytes(b'{"id":\n{"id":"done"}\n')
    with pytest.raises(gpu.json.JSONDecodeError):
        gpu.rows(work, "counts")


def test_lost_work_dir_after_env_stops_once(work, monkeypatch, capsys):
    def env(task, directory, **payload):
        assert task == "env" and directory == work
        gpu.append(work, "env", {"backend": "cpu"})

    def gone():
        shutil.rmtree(work)
        return original()

    original = gpu.source_rows
    monkeypatch.setattr(gpu, "child", env)
    monkeypatch.setattr(gpu, "source_rows", gone)
    args = SimpleNamespace(
        work_dir=work, mode="smoke", max_hours=3.0, memory_budget_gb=4.5, allow_cpu=False
    )
    assert gpu.run(args) == 1
    out = capsys.readouterr()
    assert not out.err
    (line,) = out.out.splitlines()
    assert "Last completed unit: env." in line and 'smoke --work-dir "$WORK_DIR"' in line


def test_partial_timing_unit_is_archived_and_restarted(work, monkeypatch):
    identifier = gpu.SMOKE_IDS[0]
    record = gpu.source_rows()[identifier]
    count = {"id": identifier, "success": True}
    gpu.append(work, "counts", count)
    plan = {"blocks": 2, "runs": {identifier: 2}}
    expected = gpu.timing_units(plan, [count])
    partial = {"id": identifier, "session": "B", "block": 0, "rep": 0, "seconds": 9.0}
    gpu.append(work, "timing", partial)
    sentinel = {**partial, "session": "A"}
    gpu.append(work, "timing", sentinel)
    monkeypatch.setattr(gpu.analysis, "timing_callable", lambda row: lambda: {})
    monkeypatch.setattr(gpu, "ready", lambda out: out)
    monkeypatch.setattr(gpu, "clock", lambda call: (call(), 0.5))
    monkeypatch.setattr(gpu, "device_memory", lambda key: None)

    def launch(task, directory, **payload):
        assert task == "timing" and directory == work
        assert gpu.rows(work, "timing") == [sentinel]
        gpu.cli_child(task, directory, payload)

    deadline = time.monotonic() + 30
    assert gpu.resume_timing(work, [record], "B", plan, expected, deadline, launch)
    assert gpu.rows(work, "timing.discarded") == [partial]
    active = gpu.rows(work, "timing")
    assert active[0] == sentinel
    order = []
    for block in range(2):
        reps = [0, 1]
        gpu.random.Random(gpu.SEEDS["B"] + 1000 * 64 + 100 * block + ord("1")).shuffle(reps)
        order.extend((block, rep) for rep in reps)
    assert [(r["block"], r["rep"]) for r in active[1:]] == order
    assert all(r["seconds"] == 0.5 for r in active[1:])
    assert gpu.resume_timing(work, [record], "B", plan, expected, deadline, launch)


def test_partial_ratio_label_keeps_per_record_sizes():
    ids = ("P5_128_S0_a", "P5_128_E0b_b")
    expected = {(key, "B", 0, rep) for key in ids for rep in range(50)}
    ratio = {"Q_time": 2.908}
    data = {
        "B": {
            "records": {ids[0]: {"n_runs": 32}, ids[1]: {"n_runs": 35}},
            "ratios": {"P5/128/E0b": ratio},
        }
    }
    gpu.mark_partial_timing(data, expected)
    assert ratio == {
        "Q_time": 2.908,
        "status": "partial (32 of 50, 35 of 50)",
        "n_present": 67,
        "n_planned": 100,
    }


def test_scale_child_and_projection_table(work):
    script = """
import sys
import time
from pathlib import Path
from benchmarks import d3_gpu_confirmation as gpu
gpu.SCALE = {("P2", 64): {"E0b": (3e-4,)}}
gpu.SCALE_RUNS = 2
gpu.cli_child("scale", Path(sys.argv[1]), {
    "case": ("P2", 64), "budget": 4.5e9, "deadline": time.monotonic() + 30,
})
"""
    out = subprocess.run(
        [sys.executable, "-c", script, str(work)],
        cwd=gpu.ROOT,
        env={**os.environ, "PYTHONPATH": ".", "JAX_PLATFORMS": "cpu"},
        text=True,
        capture_output=True,
        timeout=40,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    (row,) = gpu.rows(work, "scale")
    assert row["id"] == "P2_64_E0b_0.0003"
    assert row["success"] and row["status"] == gpu.d3.StatusCode.SUCCESS
    assert row["attempts"] > 0 and gpu.valid_samples(row, 2)
    assert row["peak_bytes_in_use"] is None
    assert {"max_steps", "save_every", "atol", "rhs_uses_time"} <= row.keys()
    records, micro = model_inputs()
    micro.extend(
        {"id": f"P2/64/{name}", "median_seconds": cost}
        for name, cost in (("S0", 0.3), ("E0b", 0.1))
    )
    projection = gpu.predictions(records, micro, "model-check")
    data = {
        "records": [],
        "counts": [],
        "timing": {},
        "microbenchmarks": [],
        "scale": [row],
        "predictions": projection,
        "gates": {},
    }
    table = gpu.csv_tables(data)
    assert table["scale"] == [row]
    assert {r["case"]: r["Q_proj"] for r in table["Q_proj"]}["P2/64"] == pytest.approx(3)
