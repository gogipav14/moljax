#!/usr/bin/env python3
"""Time the optional Arnoldi factorization residual on the archived PME cases."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import jax
import pme_dst_tau_blend_pseudospectral_runtime_estimator as runtime

from benchmarks import tau_blend_runtime_count_erratum as erratum
from benchmarks.tau_blend_benchmark_support import git_head, package_versions

WARMUP_PAIRS = 2
TIMED_PAIRS = 50


def distribution(values):
    lower, _, upper = quantiles(values, method="inclusive")
    return {"median": median(values), "q1": lower, "q3": upper}


def measure(
    state, operator, spectra, origin_lower_bound, m, config, mode, check_residual,
):
    jax.block_until_ready(state)
    start = perf_counter()
    scale, norm_products, _ = runtime.estimate_operator_norm(
        operator, power_steps=config.power_steps, seed=20261040 + m,
    )
    if mode == "exact":
        estimate = runtime._exact_paths(
            operator, spectra, origin_lower_bound, scale, m, config, check_residual=check_residual,
        )
    else:
        estimate = runtime._ritz_paths(operator, scale, m, config, check_residual=check_residual)
    jax.block_until_ready((scale, estimate))
    elapsed = perf_counter() - start
    path_products = estimate["operator_applications"]
    ritz_products = estimate.get("ritz_operator_applications", 0)
    return {
        "seconds": elapsed,
        "operator_applications": norm_products + path_products + ritz_products,
        "norm_scale_applications": norm_products, "path_applications": path_products,
        "ritz_applications": ritz_products,
        "verdict": estimate["verdict"], "path_upper": estimate["eps_connect_path_upper"],
        "sigma_min_evaluations": estimate["sigma_min_evaluations"],
        "origin_propack_applications": estimate["origin_propack_operator_applications"],
    }


def pairs(run, count, trace, *, m, method, mode, timed):
    data = []
    for index in range(count):
        order = ("on", "off") if index % 2 == 0 else ("off", "on")
        measurements = {name: run(name == "on") for name in order}
        row = {
            "m": m, "method": method, "mode": mode, "timed": timed, "pair": index + 1,
            "order": list(order), "measurements": measurements,
        }
        trace.write(json.dumps(row, allow_nan=False) + "\n")
        trace.flush()
        data.append(row)
        if timed and (index + 1) % 10 == 0:
            print(f"{m} {method} {mode}: {index + 1}/{count} timed pairs", flush=True)
    return data


def summaries(rows):
    by_setting = {
        label: {
            "seconds": distribution([row["measurements"][label]["seconds"] for row in rows]),
            "application_counts": {
                key: sorted({row["measurements"][label][key] for row in rows})
                for key in ("operator_applications", "path_applications", "ritz_applications", "norm_scale_applications")
            },
        }
        for label in ("on", "off")
    }
    return by_setting | {
        "paired_off_over_on": distribution([
            row["measurements"]["off"]["seconds"] / row["measurements"]["on"]["seconds"] for row in rows
        ]),
    }


def report_markdown(report):
    def describe(q):
        return f"{q['median']:.6g} [{q['q1']:.6g}, {q['q3']:.6g}]"

    def products(item):
        return ", ".join(str(v) for v in item["application_counts"]["operator_applications"])

    lines = [
        "# Paired timing of the optional Arnoldi factorization residual",
        "",
        "| m | Method | Mode | Check on, s | Check off, s | Paired off/on | Applications on | Applications off |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["results"]:
        s = row["statistics"]
        lines.append(
            f"| {row['m']} | {row['method']} | {row['mode']} | "
            f"{describe(s['on']['seconds'])} | {describe(s['off']['seconds'])} | "
            f"{describe(s['paired_off_over_on'])} | {products(s['on'])} | {products(s['off'])} |"
        )
    info = report["provenance"]
    lines.extend(["", "Each time and ratio is the median [Q1, Q3] over 50 pairs.",
                  "", f"The {info['cpu_model']} laptop had {info['available_kib'] / 1048576:.3f} GiB "
                      f"available and {info['swap_used_kib'] / 1024:.3f} MiB of swap in use at admission."])
    return "\n".join(lines) + "\n"


def cpu_model():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        key, _, model = line.partition(":")
        if key.strip() == "model name":
            return model.strip().removesuffix(" with Radeon Graphics")
    raise RuntimeError("The CPU model was unavailable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--available-kib", type=int, required=True)
    parser.add_argument("--swap-used-kib", type=int, required=True)
    args = parser.parse_args()
    if args.available_kib < 6 * 1024**2 or not 0 <= args.swap_used_kib <= 256 * 1024:
        parser.error("laptop admission requires 6 GiB available and at most 256 MiB swap in use")
    args.output.mkdir(parents=True, exist_ok=False)
    archive_path = erratum.ARCHIVE
    archive = erratum._verified_json(archive_path, erratum.ARCHIVE_SHA256)
    config = runtime.RuntimeEstimatorConfig(**archive["config"])
    assert config.nx == 512 and len(archive["records"]) == 4
    spectra = runtime._stored_spectral_records(config)
    grid = runtime.NodeCenteredDirichletGrid.uniform(config.nx, config.x_min, config.x_max)
    report = {
        "provenance": {
            "commit": git_head(), "backend": jax.default_backend(), **package_versions(),
            "cpu_model": cpu_model(),
            "available_kib": args.available_kib, "swap_used_kib": args.swap_used_kib,
            "archive_sha256": erratum.ARCHIVE_SHA256,
        },
        "config": config._asdict(),
        "design": {"warmup_pairs": WARMUP_PAIRS, "timed_pairs": TIMED_PAIRS},
        "results": [],
    }
    with (args.output / "pairs.jsonl").open("x") as trace:
        for case in archive["records"]:
            m, method = case["m"], case["method"]
            spectral = spectra[m, method]
            state = runtime._state(grid, m, config)
            operator = runtime._operator(state, grid, m, method, config)
            exact = runtime._complex_values(spectral["eigenvalues"])
            origin = float(spectral["spectrum"]["minimum_singular_value"])
            for mode in ("exact", "ritz"):
                print(f"{m} {method} {mode}: warming both settings", flush=True)

                run = partial(measure, state, operator, exact, origin, m, config, mode)

                pairs(run, WARMUP_PAIRS, trace, m=m, method=method, mode=mode, timed=False)
                samples = pairs(run, TIMED_PAIRS, trace, m=m, method=method, mode=mode, timed=True)
                report["results"].append({
                    "m": m, "method": method, "mode": mode, "pairs": samples, "statistics": summaries(samples),
                })
            jax.clear_caches()
    print("TIMED_PAIRS_COMPLETE", flush=True)
    (args.output / "residual_timing.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output / "RESIDUAL_TIMING.md").write_text(report_markdown(report))


if __name__ == "__main__":
    main()
