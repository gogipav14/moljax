"""Run the sealed D3 GPU protocol. From the checkout, set PYTHONPATH=.

Use smoke, run, summarize, validate, or model-check with --work-dir DIRECTORY.
Use summarize --allow-incomplete to report an interrupted run without any device work.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import json
import math
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmarks import d3_work_precision as d3
from benchmarks import d3_work_precision_analysis as analysis

ROOT = d3.ROOT
RESULTS = ROOT / "benchmarks/results"
PROTOCOL = RESULTS / "D3_GPU_PROTOCOL.md"
SOURCE = RESULTS / "d3_work_precision.json"
CPU_LABEL = "laptop CPU (AMD Ryzen 7 5800H)"
SEEDS = {"A": 20261202, "B": 20261203}
BOOT_SEED, BOOT_SAMPLES = 20261116, 2000
BLOCKS, RUNS, FALLBACK_RUNS, FALLBACK_SECONDS = 5, 10, 4, 5
TARGET = analysis.TIMING_TARGET
COUNT_FRACTION, COUNT_MIN, ERROR_BAND = 0.01, 2, (0.9, 1.1)
MODEL_BAND, MODEL_SHARE = (0.75, 1.5), 0.8
MAX_HOURS, MEM_GB, WORK_ARRAYS = 3, 4.5, 64
MICRO_SECONDS, MICRO_MAX_K, MICRO_RUNS, H_STRIDE = 0.2, 20000, 7, 1e-6
HEADLINE = ("P2/128/E0b", "P2/256/E0b", "P5/64/E0b", "P5/128/E0b")
CONFIGS = ("F", "S0", "E0b")
SCALE_GRIDS = (64, 128, 256, 512, 1024)
SCALE_RUNS = 10
SCALE = {
    ("P2", 512): {"S0": (1e-5, 3e-5), "E0b": (1e-4, 3e-4)},
    ("P5", 256): {"S0": (3e-8, 1e-7), "E0b": (1e-6, 3e-6)},
}
SMOKE_IDS = ("P1_64_S0_0.001", "P2_128_E0b_0.0003")
MODEL_IDS = (
    "P2_128_F_64",
    "P2_128_S0_3e-05",
    "P2_128_E0b_0.0003",
    "P4_64_S0_3e-08",
    "P4_64_E0b_3e-07",
    "P5_64_E0b_3e-06",
)
ENV_KEYS = (
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_ALLOCATOR",
    "XLA_FLAGS",
    "JAX_PLATFORMS",
)
RAW = ("env", "microbench", "counts", "timing", "scale", "phases")
FILES = ("predictions.json", "seal.json", "plan.json", "status.json")


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def put(path, data):
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def jsonl_entries(path):
    if not path.parent.is_dir():
        raise FileNotFoundError("work directory lost")
    if not path.exists():
        return [], None
    lines = path.read_bytes().splitlines(keepends=True)
    parsed = []
    offset = 0
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if i != len(lines) - 1 or line.endswith(b"\n"):
                raise
            print(f"Warning: skipping a truncated final line in {path.name}", flush=True)
            return parsed, offset
        parsed.append(row)
        offset += len(line)
    return parsed, None


def rows(work, phase):
    return jsonl_entries(work / f"{phase}.jsonl")[0]


def append(work, phase, row):
    if identifiers(row):
        raise ValueError(f"disallowed identifier in {phase}")
    path = work / f"{phase}.jsonl"
    with path.open("a+b") as handle:
        end = handle.tell()
        separator = b""
        if end:
            handle.seek(-1, os.SEEK_END)
            if handle.read() != b"\n":
                _, truncated_at = jsonl_entries(path)
                if truncated_at is not None:
                    handle.truncate(truncated_at)
                else:
                    separator = b"\n"
        handle.write(separator + (json.dumps(row, allow_nan=False) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())


def identifiers(value, host=None, user=None):
    """Report pattern labels only, not the identifiers themselves."""
    host = socket.gethostname() if host is None else host
    user = getpass.getuser() if user is None else user
    prefixes = tuple("/" + folder + "/" for folder in ("home", "root", "content", "Users"))
    patterns = [(p, p) for p in (*prefixes, "My" + "Drive")]
    patterns += [("host name", host), ("user name", user)]
    if isinstance(value, dict):
        return identifiers(list(value.items()), host, user)
    if isinstance(value, (tuple, list)):
        return sorted({hit for item in value for hit in identifiers(item, host, user)})
    if isinstance(value, str):
        return [label for label, token in patterns if token and token.lower() in value.lower()]
    return []


def source_rows(data=None):
    data = read(SOURCE) if data is None else data
    index = {analysis.record_id(row): (i, row) for i, row in enumerate(data["records"])}
    result = {}
    for entry in data["timing_plan"]["selected"]:
        if entry["config"] not in CONFIGS:
            continue
        i, row = index[entry["id"]]
        if not analysis.usable(row) or row["error_inf_relative"] != entry["relative_error"]:
            raise ValueError("confirmation row does not match the CPU timing plan")
        result[entry["id"]] = {**row, "id": entry["id"], "source": f"/records/{i}"}
    if len(result) != 34:
        raise ValueError("expected 34 confirmation records")
    return result


def case_key(row):
    return row["problem"], row["N"]


def groups(records):
    result = defaultdict(list)
    for row in records:
        result[(*case_key(row), row["config"])].append(row)
    return result


def bracket_values(records, values, errors=None):
    """Use the frozen NFE bracket, even if the secondary cost is not monotone."""
    pair = analysis.bracket(records)
    if pair is None:
        return None
    ids = [row["id"] for row in pair]
    if not all(key in values for key in ids):
        return None
    cpu_errors = [row["error_inf_relative"] for row in pair]
    new_errors = [errors.get(key) for key in ids] if errors is not None else cpu_errors
    good = (
        all(e is not None and math.isfinite(e) and e > 0 for e in new_errors)
        and min(new_errors) <= TARGET <= max(new_errors)
        and new_errors[0] != new_errors[1]
    )
    e0, e1 = new_errors if good else cpu_errors
    weight = math.log(TARGET / e0) / math.log(e1 / e0)
    y0, y1 = [values[key] for key in ids]
    return {
        "value": math.exp(math.log(y0) + weight * (math.log(y1) - math.log(y0))),
        "weight": weight,
        "ids": ids,
        "bracket_from_cpu_errors": errors is not None and not good,
    }


def case_ratios(interpolated):
    result = {}
    for (name, n, config), other in interpolated.items():
        baseline = interpolated.get((name, n, "S0"))
        if baseline is not None and config != "S0":
            result[f"{name}/{n}/{config}"] = baseline["value"] / other["value"]
    return result


def cpu_context(records, data, study):
    grouped = groups(records.values())
    result = {}
    for metric in ("attempts", "NFE", "transforms"):
        interpolated = {
            key: bracket_values(group, {r["id"]: r[metric] for r in group})
            for key, group in grouped.items()
        }
        for key, q in case_ratios(interpolated).items():
            result.setdefault(key, {})[metric] = q
    for key, row in result.items():
        name, n, config = key.split("/")
        s0 = analysis.interpolate(grouped[name, int(n), "S0"], TARGET)
        comparator = analysis.interpolate(grouped[name, int(n), config], TARGET)
        if s0 / comparator != row["NFE"]:
            raise ValueError("Q NFE differs from the D3 interpolator")
        for label, source in (("study", study), ("rerun", data)):
            row[label] = source["timing"]["ratios"].get(key)
    return result


def count_gate(cpu, measured):
    delta = measured.get("attempts")
    delta = delta - cpu["attempts"] if delta is not None else None
    band = max(COUNT_MIN, math.ceil(COUNT_FRACTION * cpu["attempts"]))
    error = measured.get("error_inf_relative")
    ratio = error / cpu["error_inf_relative"] if error is not None else None
    same_success = measured.get("success") == cpu["success"]
    return {
        "attempt_delta": delta,
        "attempt_band": band,
        "success_unchanged": same_success,
        "error_ratio": ratio,
        "pass": delta is not None
        and abs(delta) <= band
        and same_success
        and ratio is not None
        and ERROR_BAND[0] <= ratio <= ERROR_BAND[1],
    }


def model_gate(ratios, total):
    inside = sum(MODEL_BAND[0] <= r <= MODEL_BAND[1] for r in ratios)
    return {"inside": inside, "total": total, "pass": total > 0 and inside / total >= MODEL_SHARE}


def plan_cap(times, scale_seconds, cap_seconds, smoke=False):
    blocks = 1 if smoke else BLOCKS
    runs = {key: 2 if smoke else RUNS for key in times}

    def price():
        return (
            sum(t * (1 + len(SEEDS) * blocks * runs[key]) for key, t in times.items())
            + scale_seconds
        )

    full = price()
    fallback = full > cap_seconds and not smoke
    if fallback:
        runs.update({key: FALLBACK_RUNS for key, t in times.items() if t > FALLBACK_SECONDS})
    seconds = price()
    return {
        "blocks": blocks,
        "runs": runs,
        "fallback": fallback,
        "full_seconds": full,
        "predicted_seconds": seconds,
        "needed_hours": seconds / 3600,
        "over_cap": seconds > cap_seconds,
    }


def micro_key(name, n, config, steps=None):
    return f"{name}/{n}/{config}" + (f"/{steps}" if steps is not None else "")


def cell_key(row):
    return micro_key(
        *case_key(row), row["config"], row.get("steps") if row["config"] == "F" else None
    )


def micro_tasks(records, mode):
    grouped = groups(records.values())
    cases = {case_key(row) for row in records.values()}
    if mode == "smoke":
        cases = {("P1", 64), ("P2", 128), ("P2", 64)}
    elif mode == "run":
        cases |= {(name, n) for name in ("P2", "P5") for n in SCALE_GRIDS}
    tasks = {}
    for name, n in sorted(cases):
        largest = max(k[1] for k in grouped if k[0] == name)
        native = any(k[:2] == (name, n) for k in grouped)
        grid = n if native else largest
        _, _, final, _, _, _ = d3.PROBLEM_SETTINGS[name]
        same = {config: grouped.get((name, grid, config), []) for config in CONFIGS}
        anchor = min(same["S0"] or same["E0b"], key=lambda r: r["error_inf_relative"])
        tasks[name, n] = [("fft", None, None, None)]
        for config, options in same.items():
            if config == "F":
                tasks[name, n].extend(
                    (config, r["steps"], final / r["steps"], None) for r in options
                )
            elif options:
                row = min(options, key=lambda r: r["error_inf_relative"])
                tasks[name, n].append(
                    (config, None, final / anchor["attempts"], (row["atol"], row["rtol"]))
                )
    return tasks


def predictions(records, micro, mode, confirmation=None):
    costs = {r["id"]: r["median_seconds"] for r in micro}
    result = {}
    for row in records.values():
        n_transform = (9 if row["config"] == "F" else d3.TRANSFORMS_PER_FIELD[row["config"]]) * len(
            d3.PROBLEM_SETTINGS[row["problem"]][3]
        )
        if n_transform * row["attempts"] != row["transforms"]:
            raise ValueError("committed transform count disagrees with D3 constants")
        result[row["id"]] = {
            "M1": row["transforms"] * costs[micro_key(*case_key(row), "fft")],
            "M2": row["attempts"] * costs[cell_key(row)],
        }
    times = {key: row["M2"] for key, row in result.items()}
    grouped = groups(records.values())
    at_target = {
        key: value
        for key, group in grouped.items()
        if (value := bracket_values(group, times)) is not None
    }
    q = case_ratios(at_target)
    q.pop("P4/64/E0b", None)  # No pre-registered headline prediction on Hopf.
    proj = {}
    scale_seconds = 0.0
    reference_records = confirmation if mode == "smoke" and confirmation is not None else records
    projection_groups = groups(reference_records.values())
    attempts = {key: row["attempts"] for key, row in reference_records.items()}
    for name in ("P2", "P5"):
        grids = [row["N"] for row in reference_records.values() if row["problem"] == name]
        if not grids:
            continue
        largest = max(grids)
        s0 = bracket_values(projection_groups[name, largest, "S0"], attempts)
        e0 = bracket_values(projection_groups[name, largest, "E0b"], attempts)
        if s0 and e0:
            for n in SCALE_GRIDS:
                a, b = [costs.get(micro_key(name, n, c)) for c in ("S0", "E0b")]
                if a and b:
                    proj[f"{name}/{n}"] = s0["value"] / e0["value"] * a / b
    if mode == "run":
        for (name, n), configs in SCALE.items():
            largest = max(r["N"] for r in records.values() if r["problem"] == name)
            for config, tolerances in configs.items():
                for rtol in tolerances:
                    ref = next(r for r in grouped[name, largest, config] if r["rtol"] == rtol)
                    scale_seconds += (
                        (1 + SCALE_RUNS) * ref["attempts"] * costs[micro_key(name, n, config)]
                    )
    return {"records": result, "Q_pred": q, "Q_proj": proj, "scale_seconds": scale_seconds}


def stats(values):
    q25, median, q75 = np.quantile(values, (0.25, 0.5, 0.75))
    return {"median_seconds": float(median), "IQR_seconds": float(q75 - q25), "n_runs": len(values)}


def bootstrap(baseline, other, by_id, rng):
    def sampled(entry):
        lo, hi = (
            float(np.median(rng.choice(by_id[key], len(by_id[key]), replace=True)))
            for key in entry["ids"]
        )
        return math.exp(math.log(lo) + entry["weight"] * (math.log(hi) - math.log(lo)))

    ratios = [sampled(baseline) / sampled(other) for _ in range(BOOT_SAMPLES)]
    return np.quantile(ratios, (0.025, 0.975)).tolist()


def timing_summary(records, timings, counts):
    grouped = groups(records.values())
    errors = {r["id"]: r.get("error_inf_relative") for r in counts}
    result = {}
    for session in (*SEEDS, "pooled"):
        by_id = defaultdict(list)
        for row in timings:
            if session == "pooled" or row["session"] == session:
                by_id[row["id"]].append(row)
        values = {key: [r["seconds"] for r in runs] for key, runs in by_id.items()}
        detail = {
            key: {
                **stats(values[key]),
                "distinct_endpoint_hashes": len({r["endpoint_sha256"] for r in runs}),
            }
            for key, runs in by_id.items()
        }
        interpolated = {
            key: value
            for key, group in grouped.items()
            if (
                value := bracket_values(
                    group, {k: v["median_seconds"] for k, v in detail.items()}, errors
                )
            )
            is not None
        }
        ratios = {}
        rng = np.random.default_rng(BOOT_SEED)
        for key, item in interpolated.items():
            name, n, config = key
            baseline = interpolated.get((name, n, "S0"))
            if config != "S0" and baseline is not None:
                ratios[f"{name}/{n}/{config}"] = {
                    "Q_time": baseline["value"] / item["value"],
                    "bootstrap_95pct": bootstrap(baseline, item, values, rng),
                    "bracket_from_cpu_errors": item["bracket_from_cpu_errors"]
                    or baseline["bracket_from_cpu_errors"],
                }
        result[session] = {
            "records": detail,
            "interpolated": {f"{p}/{n}/{c}": v for (p, n, c), v in interpolated.items()},
            "ratios": ratios,
        }
    return result


def device_memory(key):
    memory = d3.jax.devices()[0].memory_stats()
    return memory.get(key) if memory else None


def environment(mode, allow_cpu):
    jax = d3.jax
    backend = jax.default_backend()
    if not jax.config.jax_enable_x64:
        raise RuntimeError("D3 GPU confirmation requires x64")
    if mode == "model-check" and backend != "cpu":
        raise RuntimeError("model-check requires the CPU backend")
    if mode == "run" and backend != "gpu" and not (backend == "cpu" and allow_cpu):
        raise RuntimeError("run requires a GPU backend; --allow-cpu is for testing only")
    if Path(d3.moljax.__file__).resolve().parent != ROOT / "moljax":
        raise RuntimeError("moljax imported outside the benchmark checkout")
    d3.verify_references()
    device = jax.devices()[0]
    smi = shutil.which("nvidia-smi")
    query = "name,driver_version,memory.total,clocks.sm,temperature.gpu"
    info = (
        subprocess.run(
            [smi, f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if smi
        else None
    )
    kind = device.device_kind
    slug = "cpu" if backend == "cpu" else re.sub(r"[^a-z0-9]+", "-", kind.lower()).strip("-")
    if not slug:
        raise ValueError("device kind has no usable slug")
    return {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "script_sha256": sha(Path(__file__)),
        "protocol_sha256": sha(PROTOCOL),
        "cpu_source_sha256": sha(SOURCE),
        "python": sys.version.split()[0],
        "jax": jax.__version__,
        "jaxlib": d3.jaxlib.__version__,
        "numpy": np.__version__,
        "scipy": d3.scipy.__version__,
        "backend": backend,
        "x64": bool(jax.config.jax_enable_x64),
        "device_kind": kind,
        "device_slug": slug,
        "host_label": CPU_LABEL if backend == "cpu" else None,
        "device_count": len(jax.devices()),
        "bytes_limit": device_memory("bytes_limit"),
        "environment": {key: os.environ.get(key) for key in ENV_KEYS},
        "nvidia_smi": info,
        "recorded_utc": utc(),
    }


def ready(out):
    return d3.jax.tree.map(d3.jax.block_until_ready, out)


def finite(out):
    return all(np.all(np.isfinite(np.asarray(v))) for v in d3.jax.tree.leaves(out))


def clock(call):
    start = time.perf_counter()
    out = ready(call())
    return out, time.perf_counter() - start


def micro_cell(name, n, tasks, work=None):
    jax, jnp = d3.jax, d3.jnp
    y0, ops, rhs, _, _ = d3.setup(name, n)
    done = {r["id"] for r in rows(work, "microbench")} if work is not None else set()
    for config, steps, h0, tolerance in tasks:
        key = micro_key(name, n, config, steps)
        if key in done:
            continue
        divisor = 1
        if config == "fft":
            divisor = 2

            @jax.jit
            def loop(k, a):
                def body(_, x):
                    return jnp.fft.irfft2(jnp.fft.rfft2(x), s=(n, n))

                return jax.lax.fori_loop(0, k, body, a)
        elif config == "F":

            @jax.jit
            def loop(k, y):
                def body(i, state):
                    t = i * h0
                    return d3._etdrk4_step_at(state, t, t + h0 / 2, t + h0, h0, ops, rhs)

                return jax.lax.fori_loop(0, k, body, y)
        else:
            atol, rtol = tolerance

            @jax.jit
            def loop(k, y):
                def body(state):
                    i, accum, all_finite = state
                    h = h0 * (1 + H_STRIDE * i)
                    if config == "S0":
                        low = d3._etdrk4_step_at(y, 0.0, h / 2, h, h, ops, rhs)
                        half = d3._etdrk4_step_at(y, 0.0, h / 4, h / 2, h / 2, ops, rhs)
                        high = d3._etdrk4_step_at(half, h / 2, 3 * h / 4, h, h / 2, ops, rhs)
                        err = {f: (high[f] - low[f]) * (1 / 15) for f in y}
                    else:
                        times = tuple(float(c) * h for c in d3.ERK43ZB.c)
                        high, low = d3.pair_step_at(y, times, h, ops, rhs, d3.ERK43ZB)
                        err = {f: high[f] - low[f] for f in y}
                    norm = d3.scaled_error_norm_interior(err, high, atol, rtol)
                    outputs_finite = all_finite
                    for y_out in (low, high):
                        for value in y_out.values():
                            outputs_finite = outputs_finite & jnp.all(jnp.isfinite(value))
                    return i + 1, accum + norm, outputs_finite

                _, total, ok = jax.lax.while_loop(lambda state: state[0] < k, body, (0, 0.0, True))
                return jnp.where(ok, total, jnp.nan)

        initial = next(iter(y0.values())) if config == "fft" else y0

        def measure(k):
            out, seconds = clock(lambda: loop(k, initial))
            if not finite(out):
                raise RuntimeError(f"non-finite microbenchmark output: {key}, K={k}")
            return seconds

        measure(1)  # Compile before calibration; K stays traced.
        k = 1
        while (seconds := measure(k)) < MICRO_SECONDS and k < MICRO_MAX_K:
            k = min(MICRO_MAX_K, max(2 * k, math.ceil(1.05 * MICRO_SECONDS * k / seconds)))
        measure(k)
        elapsed = [measure(k) for _ in range(MICRO_RUNS)]
        row = {
            "id": key,
            "problem": name,
            "N": n,
            "config": config,
            "steps": steps,
            "h": h0,
            "K": k,
            "seconds": [v / (divisor * k) for v in elapsed],
            "reached_calibration_target": seconds >= MICRO_SECONDS,
            "peak_bytes_in_use": device_memory("peak_bytes_in_use"),
        }
        row.update(stats(row["seconds"]))
        if work is not None:
            append(work, "microbench", row)
        yield row


def estimated_bytes(name, n, cap, save_every):
    state_bytes = len(d3.PROBLEM_SETTINGS[name][3]) * n * n * 8
    return (cap // save_every + 2 + WORK_ARRAYS) * state_bytes


def adaptive_solver(row, setup):
    y0, ops, rhs, _, final = setup
    method = d3.METHODS.get(row["config"], "etdrk4")
    pid = d3.PIDParams(atol=row["atol"], rtol=row["rtol"], dt_max=final)

    def call():
        return d3.etd_integrate_adaptive(
            y0,
            (0.0, final),
            1e-4 * final,
            ops,
            rhs,
            method=method,
            rhs_uses_time=row["rhs_uses_time"],
            pid_params=pid,
            max_steps=row["max_steps"],
            save_every=row["save_every"],
        )

    return call


def count_cell(work, selected, budget):
    done = {r["id"] for r in rows(work, "counts")}
    for row in selected:
        key = row["id"]
        if key in done:
            continue
        name, n = case_key(row)
        fixed = row["config"] == "F"
        cap, save = (row["steps"], row["steps"]) if fixed else (row["max_steps"], row["save_every"])
        size = estimated_bytes(name, n, cap, save)
        if size > budget:
            append(work, "counts", {"id": key, "skip": "memory precheck", "estimated_bytes": size})
            continue
        setup = d3.setup(name, n)
        call = analysis.timing_callable(row) if fixed else adaptive_solver(row, setup)

        def run():
            out, seconds = clock(call)
            state = out if fixed else out.y_final
            success = finite(state) if fixed else bool(out.success)
            accepted = row["steps"] if fixed else int(out.n_accepted)
            rejected = 0 if fixed else int(out.n_rejected)
            result = {
                "accepted": accepted,
                "rejected": rejected,
                "attempts": accepted + rejected,
                "success": success,
                "status": ("finite" if success else "non-finite") if fixed else int(out.status),
                "endpoint_sha256": d3.endpoint_sha(state),
                "roughness": {"status": "fixed step"} if fixed else d3.roughness(out, save),
            }
            if success:
                ref = d3.reference(name, n, setup[3], setup[4])
                result.update(d3.error_summary(state, ref, name, n))
            return result, seconds

        first, elapsed = run()
        second, _ = run()
        append(
            work,
            "counts",
            {
                "id": key,
                **first,
                "estimated_bytes": size,
                "first_call_seconds": elapsed,
                "NFE": first["attempts"] * (4 if fixed else d3.NFE[row["config"]]),
                "repeat_identical": all(
                    first[k] == second[k] for k in ("accepted", "rejected", "endpoint_sha256")
                ),
                "peak_bytes_in_use": device_memory("peak_bytes_in_use"),
                "gate": count_gate(row, first),
            },
        )


def timing_cell(work, selected, session, plan, deadline):
    counts = {r["id"]: r for r in rows(work, "counts")}
    selected = [r for r in selected if "skip" not in counts[r["id"]] and counts[r["id"]]["success"]]
    if not selected:
        return
    name, n = case_key(selected[0])
    schedules = [
        [(r["id"], block, rep) for r in selected for rep in range(plan["runs"][r["id"]])]
        for block in range(plan["blocks"])
    ]
    callables = {}
    for row in selected:
        key = row["id"]
        if row["config"] != "F" and (
            row["atol"] != 1e-3 * row["rtol"] or row["rhs_uses_time"] != (row["config"] != "E0b")
        ):
            raise RuntimeError("CPU source row has different options from timing_callable")
        callables[key] = analysis.timing_callable(row)
        ready(callables[key]())
    for block, schedule in enumerate(schedules):
        if time.monotonic() >= deadline:
            return
        random.Random(SEEDS[session] + 1000 * n + 100 * block + ord(name[1])).shuffle(schedule)
        for key, block, rep in schedule:
            state, seconds = clock(callables[key])
            append(
                work,
                "timing",
                {
                    "id": key,
                    "session": session,
                    "block": block,
                    "rep": rep,
                    "seconds": seconds,
                    "endpoint_sha256": d3.endpoint_sha(state),
                    "utc": utc(),
                    "peak_bytes_in_use": device_memory("peak_bytes_in_use"),
                },
            )
        if time.monotonic() >= deadline:
            return


def scale_cell(work, case, budget, deadline):
    name, n = case
    done = {r["id"] for r in rows(work, "scale")}
    for config, tolerances in SCALE[case].items():
        for rtol in tolerances:
            row = {
                "problem": name,
                "N": n,
                "config": config,
                "rtol": rtol,
                "atol": 1e-3 * rtol,
                "rhs_uses_time": config != "E0b",
            }
            key = analysis.record_id(row)
            if key in done:
                continue
            if time.monotonic() >= deadline:
                return
            setup = d3.setup(name, n)
            cap = 1024
            while True:
                save, _ = d3.history_settings(n, len(setup[0]), cap)
                size = estimated_bytes(name, n, cap, save)
                if size > budget:
                    append(
                        work,
                        "scale",
                        {"id": key, **row, "skip": "memory precheck", "estimated_bytes": size},
                    )
                    break
                row.update(max_steps=cap, save_every=save)
                solve = adaptive_solver(row, setup)
                out, _ = clock(solve)
                status, success = int(out.status), bool(out.success)
                attempts = int(out.n_accepted) + int(out.n_rejected)
                del out
                if status != d3.StatusCode.MAX_STEPS_REACHED or cap == 200000:
                    values = [clock(solve)[1] for _ in range(SCALE_RUNS)] if success else []
                    append(
                        work,
                        "scale",
                        {
                            "id": key,
                            **row,
                            "attempts": attempts,
                            "success": success,
                            "status": status,
                            "seconds": values,
                            "peak_bytes_in_use": device_memory("peak_bytes_in_use"),
                            **(stats(values) if values else {}),
                        },
                    )
                    break
                cap = min(cap * 2, 200000)


def selected_records(mode, confirmation):
    ids = SMOKE_IDS if mode == "smoke" else MODEL_IDS if mode == "model-check" else confirmation
    return {key: confirmation[key] for key in ids}


def checked_seal(work, *, allow_missing=False):
    path = work / "predictions.json"
    seal_path = work / "seal.json"
    timing = rows(work, "timing") + rows(work, "timing.discarded")
    if allow_missing and not path.exists() and not seal_path.exists() and not timing:
        return None
    seal = read(seal_path)
    if seal["predictions_sha256"] != sha(path):
        raise ValueError("predictions checksum mismatch")
    sealed = datetime.fromisoformat(seal["sealed_utc"])
    if any(datetime.fromisoformat(r["utc"]) <= sealed for r in timing):
        raise ValueError("timing rows do not follow the prediction seal")
    return read(path)


def timing_units(plan, counts):
    return {
        (r["id"], session, block, rep)
        for r in counts
        if r.get("success")
        for session in SEEDS
        for block in range(plan["blocks"])
        for rep in range(plan["runs"][r["id"]])
    }


def timing_key(row):
    return row["id"], row["session"], row["block"], row["rep"]


def case_timing(rows_, session, ids):
    return [r for r in rows_ if r["session"] == session and r["id"] in ids]


def split_partial_timing(work, timing, partial):
    """Retain the old rows before replacing the active JSONL."""
    archived = rows(work, "timing.discarded")
    old = set(map(json.dumps, archived))
    for row in partial:
        if json.dumps(row) not in old:
            append(work, "timing.discarded", row)
    keys = {timing_key(r) for r in partial}
    temporary = work / "timing.writing"
    temporary.write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in timing if timing_key(r) not in keys)
    )
    temporary.replace(work / "timing.jsonl")


def scale_ids():
    return {
        f"{name}_{n}_{method}_{r}"
        for (name, n), methods in SCALE.items()
        for method, tolerances in methods.items()
        for r in tolerances
    }


def matched_ids(raw, expected):
    return len(raw) == len(expected) and {r["id"] for r in raw} == set(expected)


def valid_samples(row, expected):
    samples = row["seconds"]
    return (
        len(samples) == expected
        and all(math.isfinite(value) and value > 0 for value in samples)
        and all(row.get(key) == value for key, value in stats(samples).items())
    )


def unit_check(actual, expected):
    ids = {r["id"] for r in actual}
    if len(actual) != len(ids) or not ids <= set(expected):
        return False
    return True if ids == set(expected) else "incomplete"


def timing_coverage(selected, count, timing, plan):
    observed = {timing_key(row) for row in timing}
    if plan is None:
        return [], set(), "incomplete" if not timing else False
    # Until a count result exists, keep that record in the planned schedule.
    by_id = {r["id"]: r for r in count}
    expected = timing_units(
        plan, [by_id.get(key, {"id": key, "success": True}) for key in selected]
    )
    check = (
        False
        if not observed <= expected or len(observed) != len(timing)
        else True
        if observed == expected
        else "incomplete"
    )
    coverage = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for unit in expected:
        key, session, _, _ = unit
        p, n = case_key(selected[key])
        counts = coverage[session, p, n][key]
        counts[0] += unit in observed
        counts[1] += 1
    partial = []
    for (session, p, n), per_id in sorted(coverage.items()):
        if any(a < b for a, b in per_id.values()):
            partial.append(
                {
                    "phase": "timing",
                    "session": session,
                    "case": f"{p}/{n}",
                    "n_present": sum(a for a, _ in per_id.values()),
                    "n_planned": sum(b for _, b in per_id.values()),
                    "records": {
                        key: {
                            "n_present": a,
                            "n_planned": b,
                            "status": f"partial ({a} of {b})" if a < b else "complete",
                        }
                        for key, (a, b) in sorted(per_id.items())
                    },
                }
            )
    return partial, expected, check


def mark_partial_timing(timing_info, expected):
    for session, value in timing_info.items():
        by_id = defaultdict(int)
        for key, timing_session, _, _ in expected:
            if session in (timing_session, "pooled"):
                by_id[key] += 1
        for key, row in value["records"].items():
            row["n_planned"] = by_id[key]
            if row["n_runs"] < by_id[key]:
                row["status"] = f"partial ({row['n_runs']} of {by_id[key]})"
        for key, ratio in value["ratios"].items():
            case = key.rsplit("/", 1)[0]
            sizes = [
                (value["records"].get(name, {}).get("n_runs", 0), n)
                for name, n in by_id.items()
                if name.startswith(case.replace("/", "_") + "_")
            ]
            missing = sorted(
                {(present, planned) for present, planned in sizes if present < planned}
            )
            if missing:
                labels = ", ".join(f"{present} of {planned}" for present, planned in missing)
                ratio["status"] = f"partial ({labels})"
                ratio["n_present"] = sum(present for present, _ in sizes)
                ratio["n_planned"] = sum(planned for _, planned in sizes)


def model_diagnostics(timing_info, pred, total):
    ratios = {
        session: {
            key: {m: row["median_seconds"] / pred["records"][key][m] for m in ("M1", "M2")}
            for key, row in values["records"].items()
            if key in pred["records"]
        }
        for session, values in timing_info.items()
    }
    diagnostics = {}
    for session, entries in ratios.items():
        values = [r["M2"] for r in entries.values()]
        coverage = model_gate(values, total)
        diagnostics[session] = {
            "measured": len(values),
            "inside": coverage["inside"],
            "total": total,
            "min": min(values, default=None),
            "median": float(np.median(values)) if values else None,
            "max": max(values, default=None),
            "outside": [
                key for key, r in entries.items() if not MODEL_BAND[0] <= r["M2"] <= MODEL_BAND[1]
            ],
        }
    return ratios, diagnostics


def summary(work, sealed, *, allow_incomplete=False):
    mode = sealed["mode"] if sealed else "run"
    confirmation = source_rows()
    selected = selected_records(mode, confirmation)
    env_rows = rows(work, "env")
    if len(env_rows) > 1:
        raise ValueError("duplicate environment unit")
    env = env_rows[0] if env_rows else None
    plan = read(work / "plan.json") if (work / "plan.json").is_file() else None
    status = (
        read(work / "status.json") if (work / "status.json").is_file() else {"status": "incomplete"}
    )
    micro, count, timing, scale, phases = (
        rows(work, p) for p in ("microbench", "counts", "timing", "scale", "phases")
    )
    pred = sealed["predictions"] if sealed else {"records": {}, "Q_pred": {}, "Q_proj": {}}
    expected_micro = {
        micro_key(name, n, config, steps)
        for (name, n), tasks in micro_tasks(confirmation, mode).items()
        for config, steps, _, _ in tasks
    }
    rehearsal = mode == "smoke"
    expected_scale = set() if rehearsal else scale_ids()
    partial, expected_timing, timing_check = timing_coverage(selected, count, timing, plan)
    missing = [
        {"phase": name}
        for name, present in (
            ("env", env),
            ("predictions and seal", sealed),
            ("plan", plan),
        )
        if present is None
    ]
    for phase, actual, expected in (
        ("microbench", micro, expected_micro),
        ("counts", count, selected),
        ("scale", scale, expected_scale),
    ):
        absent = sorted(set(expected) - {r["id"] for r in actual})
        if absent:
            missing.append(
                {
                    "phase": phase,
                    "n_present": len(expected) - len(absent),
                    "n_planned": len(expected),
                    "missing_ids": absent,
                }
            )
    missing.extend(partial)
    original_summary = any(r["phase"] == "summary" for r in phases)
    if not original_summary:
        missing.append({"phase": "summary"})

    timing_info = timing_summary(selected, timing, count)
    mark_partial_timing(timing_info, expected_timing)
    for row in count:
        if "skip" not in row:
            row["gate"] = count_gate(selected[row["id"]], row)
    model, diagnostics = model_diagnostics(timing_info, pred, len(selected))
    pooled = model_gate([r["M2"] for r in model["pooled"].values()], len(selected))
    memory = [
        r.get("peak_bytes_in_use") for r in [*micro, *count, *timing, *scale] if "skip" not in r
    ]
    memory_peaks = {
        phase: max(
            (r["peak_bytes_in_use"] for r in units if r.get("peak_bytes_in_use") is not None),
            default=None,
        )
        for phase, units in (
            ("microbench", micro),
            ("counts", count),
            ("timing", timing),
            ("scale", scale),
        )
    }
    headline = {
        key: {s: timing_info[s]["ratios"].get(key, {}).get("bootstrap_95pct") for s in SEEDS}
        for key in HEADLINE
    }
    headline_cases = {key.rsplit("/", 1)[0] for key in HEADLINE}
    evaluations = {
        "G-env": bool(env and env["backend"] == "gpu" and env["x64"]),
        "G-mem": bool(memory) and all(v is not None and 0 <= v <= MEM_GB * 1e9 for v in memory),
        "G-count": len(count) == len(selected)
        and all(r.get("gate", {}).get("pass") for r in count),
        "G-model": pooled["pass"],
        "G-headline": all(
            ci is not None and ci[0] > 1 for v in headline.values() for ci in v.values()
        ),
    }
    missing_phases = {unit["phase"] for unit in missing}
    needed = {
        "G-env": {"env"},
        "G-mem": {"env", "microbench", "counts", "plan", "timing", "scale"},
        "G-count": {"counts"},
        "G-model": {"predictions and seal", "microbench", "counts", "plan", "timing"},
        "G-headline": {"counts", "plan"},
    }
    gates = {key: "PASS" if value else "FAIL" for key, value in evaluations.items()}
    reasons = {key: sorted(missing_phases & phases_) for key, phases_ in needed.items()}
    reasons["G-headline"].extend(
        f"timing session {r['session']} {r['case']}" for r in partial if r["case"] in headline_cases
    )
    for key, unavailable in reasons.items():
        if unavailable:
            gates[key] = "incomplete"
    if rehearsal:
        for key in ("G-env", "G-mem", "G-model", "G-headline"):
            gates[key] = "N/A (CPU rehearsal)" if env and env["backend"] == "cpu" else "N/A (smoke)"
    elif env and env["backend"] == "cpu":
        gates["G-env"] = "N/A (allow-cpu test)"
        gates["G-mem"] = "N/A (allow-cpu test)"

    plan_match = (
        plan_cap(
            {key: value["M2"] for key, value in pred["records"].items()},
            pred["scale_seconds"],
            plan["priced_cap_seconds"],
            rehearsal,
        )
        if plan and sealed
        else None
    )
    micro_check = unit_check(micro, expected_micro)
    scale_check = unit_check(scale, expected_scale)
    integrity = {
        "plan": all(plan[k] == value for k, value in plan_match.items())
        if plan_match
        else "incomplete",
        "microbenchmark units": micro_check
        if all(valid_samples(r, MICRO_RUNS) and 1 <= r["K"] <= MICRO_MAX_K for r in micro)
        else False,
        "count units": unit_check(count, selected),
        "timing units": timing_check
        if all(math.isfinite(r["seconds"]) and r["seconds"] > 0 for r in timing)
        else False,
        "scale units": scale_check
        if all(
            valid_samples(r, SCALE_RUNS) if r.get("success") else not r.get("seconds")
            for r in scale
        )
        else False,
        "predictions reproduced": sealed["predictions"]
        == predictions(selected, micro, mode, confirmation)
        if sealed and micro_check is True
        else "incomplete",
        "status": True if status["status"] == "complete" and original_summary else "incomplete",
    }
    times = defaultdict(float)
    for row in phases:
        times[row["phase"]] += row["seconds"]
    data = read(SOURCE)
    study = read(RESULTS / "d3_timing_study_session.json")
    return {
        "mode": mode,
        "status": status,
        "provenance": env,
        "allow_incomplete": allow_incomplete,
        "missing_units": missing,
        "plan": plan,
        "seal": read(work / "seal.json") if sealed else None,
        "predictions": pred,
        "records": list(selected.values()),
        "counts": count,
        "microbenchmarks": micro,
        "timing": timing_info,
        "scale": scale,
        "cpu_context": cpu_context(confirmation, data, study),
        "model_ratios": model["pooled"],
        "model_ratios_by_session": model,
        "model_diagnostics": diagnostics,
        "model_coverage": pooled if gates["G-model"] != "incomplete" else {**pooled, "pass": None},
        "peak_bytes_by_phase": memory_peaks,
        "headline_intervals": headline,
        "gates": gates,
        "gate_reasons": {
            key: ", ".join(reasons[key]) for key, value in gates.items() if value == "incomplete"
        },
        "integrity": integrity,
        "runtime_by_phase_seconds": dict(times),
        "no_cpu_bracket": [r for r in data["timing_plan"]["no_bracket"] if r["config"] in CONFIGS],
        "work_sha256": {
            name: sha(work / name)
            for name in (*FILES, *(f"{p}.jsonl" for p in RAW), "timing.discarded.jsonl")
            if (work / name).is_file()
        },
    }


def csv_tables(data):
    def keyed(items, key="id"):
        return [{key: k, **v} for k, v in items.items()]

    return {
        "records": data["records"],
        "counts": data["counts"],
        **{
            f"timing_{session}": keyed(values["records"])
            for session, values in data["timing"].items()
        },
        "ratios": [
            {"session": session, "comparison": key, **row}
            for session, values in data["timing"].items()
            for key, row in values["ratios"].items()
        ],
        "microbenchmarks": data["microbenchmarks"],
        "scale": data["scale"],
        "Q_proj": keyed(
            {k: {"Q_proj": v} for k, v in data["predictions"]["Q_proj"].items()}, "case"
        ),
        "gates": [
            {"gate": key, "status": v, "reason": data["gate_reasons"].get(key, "")}
            for key, v in data["gates"].items()
        ],
    }


EMPTY_COLUMNS = {
    "timing_A": ("id", "median_seconds", "IQR_seconds", "n_runs", "distinct_endpoint_hashes"),
    "timing_B": ("id", "median_seconds", "IQR_seconds", "n_runs", "distinct_endpoint_hashes"),
    "timing_pooled": ("id", "median_seconds", "IQR_seconds", "n_runs", "distinct_endpoint_hashes"),
    "ratios": ("session", "comparison", "Q_time", "bootstrap_95pct", "bracket_from_cpu_errors"),
    "scale": (
        "id",
        "problem",
        "N",
        "config",
        "rtol",
        "attempts",
        "success",
        "median_seconds",
        "IQR_seconds",
        "peak_bytes_in_use",
    ),
    "Q_proj": ("case", "Q_proj"),
}


def csv_text(name, records):
    from io import StringIO

    stream = StringIO(newline="")
    columns = list(dict.fromkeys(k for row in records for k in row)) or EMPTY_COLUMNS.get(
        name, ("id",)
    )
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(
        {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
        for row in records
    )
    return stream.getvalue().encode()


def rendered(data):
    return {
        "d3_gpu_confirmation.json": (json.dumps(data, indent=2, allow_nan=False) + "\n").encode(),
        **{f"{name}.csv": csv_text(name, records) for name, records in csv_tables(data).items()},
    }


def digest_list(files):
    return "".join(f"{sha(path)}  {path.name}\n" for path in sorted(files))


def write_final(work, data):
    final = work / "final"
    final.mkdir(exist_ok=True)
    for name, value in rendered(data).items():
        (final / name).write_bytes(value)
    (final / "SHA256SUMS").write_text(
        digest_list(p for p in final.iterdir() if p.name != "SHA256SUMS")
    )


def print_checks(checks):
    print("Check | Result", flush=True)
    for key, ok in checks.items():
        print(f"{key} | {'PASS' if ok is True else 'FAIL' if ok is False else ok}", flush=True)


def validate(work, *, allow_incomplete=False):
    checks = {}
    try:
        final = work / "final"
        files = [p for p in final.iterdir() if p.name != "SHA256SUMS"]
        checks["SHA256SUMS"] = (final / "SHA256SUMS").read_text() == digest_list(files)
        stored = read(final / "d3_gpu_confirmation.json")
        raw = {name: sha(work / name) for name in stored["work_sha256"]}
        checks["raw SHA-256"] = raw == stored["work_sha256"]
        checks["identifier scan"] = not identifiers(
            [
                stored,
                *(rows(work, p) for p in (*RAW, "timing.discarded")),
                *(read(work / f) for f in FILES if (work / f).is_file()),
            ]
        )
        sealed = checked_seal(work, allow_missing=stored["allow_incomplete"])
        checks["prediction seal precedes timing"] = True if sealed else "incomplete"
        fresh = summary(work, sealed, allow_incomplete=stored["allow_incomplete"])
        expected_files = rendered(fresh)
        checks["summaries and CSV files"] = (
            fresh == stored
            and set(expected_files) == {path.name for path in files}
            and all((final / name).read_bytes() == value for name, value in expected_files.items())
        )
        checks.update(fresh["integrity"])
        checks.update(fresh["gates"])
        allow_incomplete = allow_incomplete or stored["allow_incomplete"]
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        # Keep paths and raw input values out of the report.
        checks["could not verify inputs (" + type(exc).__name__ + ")"] = False
    print_checks(checks)
    return int(
        not all(
            value is True
            or value == "PASS"
            or str(value).startswith("N/A")
            or (allow_incomplete and value == "incomplete")
            for value in checks.values()
        )
    )


def summarize(work, *, allow_incomplete=False):
    sealed = checked_seal(work, allow_missing=allow_incomplete)
    data = summary(work, sealed, allow_incomplete=allow_incomplete)
    if not allow_incomplete and data["missing_units"]:
        raise RuntimeError("work directory is incomplete; use summarize --allow-incomplete")
    if any(value is False for value in data["integrity"].values()):
        raise RuntimeError("raw units do not agree with the sealed plan")
    write_final(work, data)
    report(data)
    return 0


def report(data):
    print_checks(
        {
            key: f"{v} ({data['gate_reasons'][key]} missing)" if key in data["gate_reasons"] else v
            for key, v in data["gates"].items()
        }
    )
    for unit in data["missing_units"]:
        print("Missing unit " + json.dumps(unit), flush=True)
    print("Comparison | A | B | pooled | Q_pred | CPU rerun", flush=True)
    for key, value in data["cpu_context"].items():
        entries = [data["timing"][s]["ratios"].get(key, {}) for s in ("A", "B", "pooled")]
        cells = [
            (f"{r['Q_time']:.4g}" + (f" {r['status']}" if "status" in r else "")) if r else "—"
            for r in entries
        ]
        for number in (
            data["predictions"]["Q_pred"].get(key),
            (value["rerun"] or {}).get("Q_time_vs_S0"),
        ):
            cells.append(f"{number:.4g}" if number is not None else "—")
        print(" | ".join([key, *cells]), flush=True)
    print("Phase seconds " + json.dumps(data["runtime_by_phase_seconds"]), flush=True)


def record_model_check(work, confirmation):
    selected = selected_records("model-check", confirmation)
    pred = predictions(selected, rows(work, "microbench"), "model-check")
    result = []
    print("Record | Committed CPU s | M2 s | Committed/M2 | Committed/M1", flush=True)
    for key, row in selected.items():
        cpu = row["steady_seconds"]
        m1, m2 = (pred["records"][key][model] for model in ("M1", "M2"))
        result.append(
            {
                "id": key,
                "cpu_seconds": cpu,
                "M1": m1,
                "M2": m2,
                "ratio_M2": cpu / m2,
                "ratio_M1": cpu / m1,
            }
        )
        print(f"{key} | {cpu:.6g} | {m2:.6g} | {cpu / m2:.4g} | {cpu / m1:.4g}", flush=True)
    put(work / "model_check.json", result)


def cli_child(task, work, payload):
    if task == "env":
        info = environment(payload["mode"], payload["allow_cpu"])
        previous = rows(work, "env")
        if previous:
            if {k: v for k, v in info.items() if k not in ("recorded_utc", "nvidia_smi")} != {
                k: v for k, v in previous[0].items() if k not in ("recorded_utc", "nvidia_smi")
            }:
                raise RuntimeError("environment differs from the original invocation")
        else:
            append(work, "env", info)
        return
    if task == "microbench":
        tuple(micro_cell(*payload["case"], payload["tasks"], work))
    elif task == "counts":
        count_cell(work, payload["records"], payload["budget"])
    elif task == "timing":
        timing_cell(
            work, payload["records"], payload["session"], payload["plan"], payload["deadline"]
        )
    elif task == "scale":
        scale_cell(work, tuple(payload["case"]), payload["budget"], payload["deadline"])


def child(task, work, **payload):
    if not work.is_dir():
        raise FileNotFoundError("work directory lost")
    start = time.perf_counter()
    process = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "_child",
            task,
            str(work),
            json.dumps(payload),
        ],
        cwd=ROOT,
        check=False,
        text=True,
        stderr=subprocess.PIPE,
    )
    if not work.is_dir():
        raise FileNotFoundError("work directory lost")
    if process.stderr:
        print(process.stderr.rstrip(), file=sys.stderr, flush=True)
    phase = f"timing {payload['session']}" if task == "timing" else task
    append(
        work,
        "phases",
        {"phase": phase, "seconds": time.perf_counter() - start, "exit": process.returncode},
    )
    if process.returncode:
        raise RuntimeError(f"{task} child failed (exit {process.returncode})")


def run(args):
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    progress = ["no completed unit"]
    try:
        return run_units(args, work, progress)
    except FileNotFoundError:
        if work.is_dir():
            raise
        flags = f"--max-hours {args.max_hours:g} --memory-budget-gb {args.memory_budget_gb:g}"
        if args.allow_cpu:
            flags += " --allow-cpu"
        print(
            f"Work directory lost. Last completed unit: {progress[0]}. Restore WORK_DIR, then resume: "
            f'PYTHONPATH=. python benchmarks/d3_gpu_confirmation.py {args.mode} --work-dir "$WORK_DIR" {flags}',
            flush=True,
        )
        return 1


def resume_timing(work, records, session, plan, expected, deadline, launch):
    ids = {r["id"] for r in records}
    wanted = {k for k in expected if k[0] in ids and k[1] == session}
    timing = rows(work, "timing")
    active = case_timing(timing, session, ids)
    done = {timing_key(row) for row in active}
    if not done <= wanted or len(done) != len(active):
        raise RuntimeError("timing rows do not agree with the planned unit")
    if done == wanted:
        return True
    if time.monotonic() >= deadline:
        return False
    if active:
        split_partial_timing(work, timing, active)
    launch("timing", work, records=records, session=session, plan=plan, deadline=deadline)
    return {timing_key(r) for r in case_timing(rows(work, "timing"), session, ids)} == wanted


def run_units(args, work, progress):
    mode = args.mode
    start = time.monotonic()
    cap, budget = args.max_hours * 3600, args.memory_budget_gb * 1e9
    deadline = start + cap
    child("env", work, mode=mode, allow_cpu=args.allow_cpu)
    progress[0] = "env"
    confirmation = source_rows()
    selected = selected_records(mode, confirmation)
    for case, tasks in micro_tasks(confirmation, mode).items():
        if mode == "model-check" and case not in {case_key(r) for r in selected.values()}:
            continue
        done = {r["id"] for r in rows(work, "microbench")}
        if mode == "model-check":
            wanted = {cell_key(r) for r in selected.values()} | {micro_key(*case, "fft")}
            tasks = [t for t in tasks if micro_key(*case, t[0], t[1]) in wanted]
        if any(micro_key(*case, config, steps) not in done for config, steps, _, _ in tasks):
            child("microbench", work, case=case, tasks=tasks)
            progress[0] = f"microbench {case[0]}/{case[1]}"
    if mode == "model-check":
        record_model_check(work, confirmation)
        return 0

    phase_start = time.perf_counter()
    base = {
        "mode": mode,
        "memory_budget_gb": args.memory_budget_gb,
        "predictions": predictions(selected, rows(work, "microbench"), mode, confirmation),
    }
    started_timing = bool(rows(work, "timing") or rows(work, "timing.discarded"))
    if (work / "predictions.json").exists():
        sealed = checked_seal(work)
        if sealed != base:
            raise RuntimeError("existing predictions or frozen options differ")
    else:
        if started_timing:
            raise RuntimeError("existing timing rows have no prediction seal")
        with (work / "predictions.json").open("x") as handle:
            handle.write(json.dumps(base, indent=2, allow_nan=False) + "\n")
        put(
            work / "seal.json",
            {"predictions_sha256": sha(work / "predictions.json"), "sealed_utc": utc()},
        )
        sealed = base
    pred = sealed["predictions"]
    times = {key: r["M2"] for key, r in pred["records"].items()}
    if started_timing:
        plan = read(work / "plan.json")
    else:
        plan = {
            **plan_cap(times, pred["scale_seconds"], cap, mode == "smoke"),
            "priced_cap_seconds": cap,
        }
        put(work / "plan.json", plan)
    append(
        work,
        "phases",
        {"phase": "predictions and plan", "seconds": time.perf_counter() - phase_start},
    )
    progress[0] = "predictions and plan"
    by_case = defaultdict(list)
    for row in selected.values():
        by_case[case_key(row)].append(row)
    done = {r["id"] for r in rows(work, "counts")}
    for (p, n), records in by_case.items():
        if any(r["id"] not in done for r in records):
            child("counts", work, records=records, budget=budget)
            progress[0] = f"counts {p}/{n}"

    def finish(status, **extra):
        put(work / "status.json", {"status": status, **extra})
        phase_start = time.perf_counter()
        summary(work, sealed)
        append(work, "phases", {"phase": "summary", "seconds": time.perf_counter() - phase_start})
        data = summary(work, sealed, allow_incomplete=status != "complete")
        write_final(work, data)
        progress[0] = "summary"
        if status == "complete" and mode == "run" and data["provenance"]["backend"] == "gpu":
            slug = data["provenance"]["device_slug"]
            shutil.copytree(work / "final", RESULTS / "d3_gpu" / slug, dirs_exist_ok=True)
        result = validate(work) if mode == "smoke" and status == "complete" else 0
        print(status, flush=True)
        if "needed_hours" in extra:
            print(f"Needed --max-hours: {extra['needed_hours']:.4g}", flush=True)
        report(data)
        return result

    if plan["predicted_seconds"] > cap and not started_timing:
        return finish("over runtime cap", needed_hours=plan["needed_hours"])
    counts = rows(work, "counts")
    expected = timing_units(plan, counts)
    for session in SEEDS:
        for (p, n), records in by_case.items():
            if not resume_timing(work, records, session, plan, expected, deadline, child):
                return finish("stopped at cap")
            progress[0] = f"timing {session} {p}/{n}"
    if mode == "run":
        for case in SCALE:
            name, n = case
            done = {r["id"] for r in rows(work, "scale")}
            if any(key.startswith(f"{name}_{n}_") for key in scale_ids() - done):
                if time.monotonic() >= deadline:
                    return finish("stopped at cap")
                child("scale", work, case=case, budget=budget, deadline=deadline)
                done = {r["id"] for r in rows(work, "scale")}
                if any(key.startswith(f"{name}_{n}_") for key in scale_ids() - done):
                    return finish("stopped at cap")
            progress[0] = f"scale {name}/{n}"
        if not matched_ids(rows(work, "scale"), scale_ids()):
            return finish("stopped at cap")
    return finish("complete")


def protocol_tables():
    data = read(SOURCE)
    records = source_rows(data)
    study = read(RESULTS / "d3_timing_study_session.json")
    context = cpu_context(records, data, study)
    output = [
        "## Table 1. Confirmation records",
        "",
        "| id | Problem/N | Config | CPU attempts or steps | CPU relative error | CPU steady seconds | JSON path |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for key, row in records.items():
        output.append(
            f"| {key} | {row['problem']}/{row['N']} | {row['config']} | {row['attempts']} | "
            f"{row['error_inf_relative']:.8g} | {row['steady_seconds']:.8g} | `{row['source']}` |"
        )
    output += [
        "",
        "Source: `d3_work_precision.json`, `/timing_plan/selected/*` and "
        "`/records/*/{attempts,steps,error_inf_relative,steady_seconds}`.",
        "",
        "## Table 2. CPU context at 1e-4",
        "",
        "Q is S0 divided by the comparator. All three work metrics use each configuration's NFE Pareto bracket. "
        "A dash means at least one configuration has no bracket.",
        "",
        "| Problem/N | Comparator | Q attempts | Q NFE | Q transforms | CPU study Q time | CPU rerun Q time | Work JSON paths | Timing JSON path in each file |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    grouped = groups(records.values())
    for name, n in d3.CASES:
        for config in ("E0b", "F"):
            key = f"{name}/{n}/{config}"
            row = context.get(key)
            if row:
                paths = ", ".join(
                    f"`{r['source']}`" for meth in ("S0", config) for r in grouped[name, n, meth]
                )
                pointer = f"`/timing/ratios/{key.replace('/', '~1')}/Q_time_vs_S0`"
                values = [f"{row[m]:.8g}" for m in ("attempts", "NFE", "transforms")]
                values += [
                    f"{row[s]['Q_time_vs_S0']:.8g}" if row[s] else "—" for s in ("study", "rerun")
                ]
                values += [paths, pointer]
            else:
                values = ["—"] * 7
            output.append("| " + " | ".join([f"{name}/{n}", config, *values]) + " |")
    output += [
        "",
        "Source: `d3_work_precision.json`, `/records/*/{attempts,NFE,transforms,error_inf_relative}` "
        "and `/timing/ratios/*/Q_time_vs_S0`; `d3_timing_study_session.json`, "
        "`/timing/ratios/*/Q_time_vs_S0`.",
        "",
    ]
    return "\n".join(output)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_child":
        task, work, payload = sys.argv[2:]
        try:
            cli_child(task, Path(work), json.loads(payload))
        except (RuntimeError, FileNotFoundError) as err:
            print(f"Stopped: {err}", file=sys.stderr, flush=True)
            return 1
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "run", "summarize", "validate", "model-check"))
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--max-hours", type=float, default=MAX_HOURS)
    parser.add_argument("--memory-budget-gb", type=float, default=MEM_GB)
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.max_hours, args.memory_budget_gb)):
        parser.error("time and memory limits must be finite and positive")
    try:
        if args.mode == "validate":
            return validate(args.work_dir, allow_incomplete=args.allow_incomplete)
        if args.mode == "summarize":
            return summarize(args.work_dir, allow_incomplete=args.allow_incomplete)
        return run(args)
    except (RuntimeError, FileNotFoundError, ValueError) as err:
        reason = (
            "a required input file is missing" if isinstance(err, FileNotFoundError) else str(err)
        )
        print(f"Stopped: {reason}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
