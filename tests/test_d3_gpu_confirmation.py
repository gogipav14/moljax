"""CPU checks for the study's planning, sealing and device kernels."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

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
    gpu.write_final(work, gpu.summary(work, sealed))
    assert gpu.validate(work) == 0
    sealed["predictions"]["scale_seconds"] = 1
    gpu.put(work / "predictions.json", sealed)
    assert gpu.validate(work) != 0
