#!/usr/bin/env python3
"""Derive corrected PME runtime counts without replacing archived measurements.

From the repository root, run `python -m benchmarks.tau_blend_runtime_count_erratum`
to print JSON on standard output. Pass `--output PATH` to write a file explicitly.
Add `--replay` to validate the counts with the current estimator. It compares
integers, flags and verdicts exactly and floats with a relative tolerance of
1e-9, recorded alongside the maximum relative differences in the output.
The replay uses the archived norm scale and skips GMRES timing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from numbers import Integral, Real
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
ARCHIVE = RESULTS / "pme_dst_tau_blend_pseudospectral_runtime_estimator.json"
ARCHIVE_SHA256 = "66a8f390adb42bae68314eb424ffbbcb151bf77a585339293fec0c2bd11d32e6"
ORIGIN_AUDIT = RESULTS / "tau_blend_origin_budget_audit.json"
ORIGIN_AUDIT_SHA256 = "7dc1e804feddc64f0f51a326f8637f067d5f6a34faa251418c9ae7473c360d49"
OUTPUT = RESULTS / "pme_dst_tau_blend_pseudospectral_runtime_estimator_count_erratum.json"
EXACT = "exact_spectrum_sparse_paths"
PROVISIONAL = "fully_matrix_free_runtime_estimate"
PATH_FIELDS = (EXACT, PROVISIONAL)
FLOAT_RELATIVE_TOLERANCE = 1e-9
REPLAY_FIELDS = (
    "certified",
    "verdict",
    "eps_connect_path_upper",
    "sampled_path_maximum",
    "lipschitz_path_upper",
    "spectrum_coverage_upper",
    "sigma_min_evaluations",
)


def _verified_json(path: Path, expected_digest: str) -> dict[str, Any]:
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != expected_digest:
        raise ValueError(f"{path.name} SHA-256 {digest} differs from expected {expected_digest}")
    return json.loads(source)


def derive(archive_path: Path = ARCHIVE) -> dict[str, Any]:
    """Recover completed steps and counts from the pinned archive and origin audit."""
    archive = _verified_json(archive_path, ARCHIVE_SHA256)
    audit = _verified_json(ORIGIN_AUDIT, ORIGIN_AUDIT_SHA256)
    origins = {row["pointer"]: row for row in audit["measured_default"]["candidate"]["rows"]}
    records = []
    for index, row in enumerate(archive["records"]):
        paths = {}
        for mode, adjoint_check in ((EXACT, 2), (PROVISIONAL, 0)):
            pointer = f"/records/{index}/{mode}"
            archived = row[mode]
            origin = origins[pointer]
            origin_products = origin["products"]
            evaluations = archived["sigma_min_evaluations"]
            old_applications = archived["operator_applications"]
            old_pairs = archived["forward_adjoint_pairs"]
            arnoldi_evaluations = evaluations - 1
            old_arnoldi_pairs, remainder = divmod(old_applications - origin_products - adjoint_check, 2)
            steps = old_arnoldi_pairs - arnoldi_evaluations
            if (
                origin["solver"] != "propack"
                or origin_products != origin["forward"] + origin["adjoint"]
                or remainder != 0
                or not arnoldi_evaluations <= steps <= arnoldi_evaluations * archived["arnoldi_steps_per_evaluation"]
                or old_pairs != old_arnoldi_pairs + min(origin["forward"], origin["adjoint"]) + adjoint_check // 2
            ):
                raise ValueError(f"inconsistent archived counts at {pointer}")

            paths[mode] = {
                "sigma_min_evaluations": evaluations,
                "origin_propack_operator_applications": origin_products,
                "adjoint_check_applications": adjoint_check,
                "completed_arnoldi_steps": steps,
                "archived": {"operator_applications": old_applications, "forward_adjoint_pairs": old_pairs},
                "corrected": {
                    "operator_applications": old_applications + 6 * steps,
                    "forward_adjoint_pairs": old_pairs + 3 * steps,
                },
            }
        ritz = row[PROVISIONAL]
        records.append({
            "record_index": index,
            "m": row["m"],
            "method": row["method"],
            "paths": paths,
            "ritz_prepass": {
                "ritz_arnoldi_steps": ritz["ritz_arnoldi_steps"],
                "archived_ritz_operator_applications": ritz["ritz_operator_applications"],
                "corrected_ritz_operator_applications": 4 * ritz["ritz_arnoldi_steps"],
            },
        })

    # The guide compares two replays of the exact-spectrum call. The newer
    # environment used 1,213 PROPACK products, with the same path products.
    archived_path = next(row["paths"][EXACT] for row in records if row["m"] == 4 and row["method"] == "tau_blend")
    archived_origin = archived_path["origin_propack_operator_applications"]
    newer_origin = 1213
    archived_total = archived_path["archived"]["operator_applications"]
    corrected_total = archived_path["corrected"]["operator_applications"]
    overhead = archived_origin + archived_path["adjoint_check_applications"]
    return {
        "schema": "tau_blend_runtime_count_erratum_v1",
        "purpose": "Correct the operator counts in the runtime archive while preserving the original measurements.",
        "archive": {"path": ARCHIVE.relative_to(ROOT).as_posix(), "sha256": ARCHIVE_SHA256},
        "origin_audit": {
            "path": ORIGIN_AUDIT.relative_to(ROOT).as_posix(),
            "sha256": ORIGIN_AUDIT_SHA256,
            "source": "/measured_default/candidate/rows",
        },
        "counting_convention": (
            "Calls to the supplied LinearizedOperator per vector, counting each member of a batched call."
        ),
        "derivation": {
            "completed_arnoldi_steps": (
                "(archived applications - audited origin PROPACK applications - adjoint check applications) "
                "/ 2 - (sigma_min evaluations - 1). The archived Arnoldi accounting charged k + 1 pairs "
                "per evaluation, with one PROPACK origin evaluation per path."
            ),
            "operator_applications": "archived applications + 6 * completed Arnoldi steps",
            "forward_adjoint_pairs": "archived pairs + 3 * completed Arnoldi steps",
            "ritz_operator_applications": "4 * completed Ritz steps",
        },
        "records": records,
        "reproduction_guide_m4_exact": {
            "archived_convention": {
                "archive_environment_total": archived_total,
                "newer_environment_total": archived_total + newer_origin - archived_origin,
                "path_applications": archived_total - overhead,
            },
            "corrected_convention": {
                "archive_environment_total": corrected_total,
                "newer_environment_total": corrected_total + newer_origin - archived_origin,
                "path_applications": corrected_total - overhead,
            },
            "newer_environment_propack_products": newer_origin,
        },
        "archive_measurements": (
            "The pinned archive retains its verdicts, path bounds, sigma_min evaluation counts, "
            "timings and cost ratios. The origin PROPACK counts come from the pinned audit. "
            "The replay verifies the verdicts, path bounds, evaluation counts and PROPACK products "
            "without replacing the archived timings or ratios."
        ),
    }


def _check_replay(pointer: str, actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, float]:
    differences = {}
    for key, value in expected.items():
        replayed = actual[key]
        mismatch = f"replay {pointer}/{key} returned {replayed!r}, expected {value!r}"
        if isinstance(value, bool):
            agrees = isinstance(replayed, bool) and replayed == value
        elif isinstance(value, int):
            agrees = isinstance(replayed, Integral) and not isinstance(replayed, bool) and replayed == value
        elif isinstance(value, float):
            relative = 0.0
            agrees = False
            if isinstance(replayed, Real) and not isinstance(replayed, bool):
                replayed = float(replayed)
                value = float(value)
                if math.isfinite(replayed) and math.isfinite(value):
                    scale = max(abs(replayed), abs(value))
                    difference = abs(replayed - value)
                    agrees = difference <= FLOAT_RELATIVE_TOLERANCE * scale
                    relative = difference / scale if scale else 0.0
                else:
                    agrees = replayed == value or (math.isnan(replayed) and math.isnan(value))
            if not agrees:
                raise RuntimeError(f"{mismatch} (relative tolerance {FLOAT_RELATIVE_TOLERANCE:g})")
            differences[key] = float(relative)
        else:
            agrees = replayed == value
        if not agrees:
            raise RuntimeError(mismatch)
    return differences


def _replay(archive: dict[str, Any], corrections: dict[str, Any], host: str | None) -> dict[str, Any]:
    import jax

    # The benchmark scripts use sibling imports when run as entry points.
    benchmarks = str(ROOT / "benchmarks")
    if benchmarks not in sys.path:
        sys.path.insert(0, benchmarks)
    from benchmarks import pme_dst_tau_blend_pseudospectral_runtime_estimator as runtime
    from benchmarks.tau_blend_benchmark_support import git_head, package_versions

    config = runtime.RuntimeEstimatorConfig(**archive["config"])
    config = config._replace(spectral_results_path=str(ROOT / config.spectral_results_path))
    spectra = runtime._stored_spectral_records(config)
    grid = runtime.NodeCenteredDirichletGrid.uniform(config.nx, config.x_min, config.x_max)
    max_float_relative_difference: dict[str, float] = {}
    for row, correction in zip(archive["records"], corrections["records"], strict=True):
        index = correction["record_index"]
        m, method = row["m"], row["method"]
        spectral = spectra[m, method]
        operator = runtime._operator(runtime._state(grid, m, config), grid, m, method, config)
        exact, provisional = runtime._connectivity_estimates(
            operator,
            runtime._complex_values(spectral["eigenvalues"]),
            float(spectral["spectrum"]["minimum_singular_value"]),
            row["operator_norm_scale"]["matrix_free_estimate_with_safety_factor"],
            m,
            config,
            check_residual=True,
        )
        for mode, replayed in zip(PATH_FIELDS, (exact, provisional), strict=True):
            path = correction["paths"][mode]
            differences = _check_replay(f"/records/{index}/{mode}", replayed, {
                **{field: row[mode][field] for field in REPLAY_FIELDS},
                **path["corrected"],
                "origin_propack_operator_applications": path["origin_propack_operator_applications"],
            })
            for field, difference in differences.items():
                max_float_relative_difference[field] = max(max_float_relative_difference.get(field, 0.0), difference)
        ritz = correction["ritz_prepass"]
        _check_replay(f"/records/{index}/{PROVISIONAL}", provisional, {
            "ritz_arnoldi_steps": ritz["ritz_arnoldi_steps"],
            "ritz_operator_applications": ritz["corrected_ritz_operator_applications"],
        })
        print(
            f"Record {index}, m={m}, method={method}: both paths and the Ritz prepass agree.",
            file=sys.stderr, flush=True,
        )

    versions = package_versions()
    return {
        "git_commit": git_head(),
        "backend": jax.default_backend(),
        "host": host,
        **{name: versions[name] for name in ("jax", "jaxlib", "numpy", "scipy")},
        "all_counts_agree": True,
        "archive_fields_agree": list(REPLAY_FIELDS),
        "float_relative_tolerance": FLOAT_RELATIVE_TOLERANCE,
        "max_float_relative_difference": max_float_relative_difference,
        "audited_origin_propack_counts_agree": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, help="Write JSON to PATH instead of standard output.")
    parser.add_argument("--replay", action="store_true", help="Verify with a count-only replay.")
    parser.add_argument("--host", help="Host label to record with the replay.")
    args = parser.parse_args()
    if args.output is not None and args.output.resolve() in (
        ARCHIVE.resolve(), ORIGIN_AUDIT.resolve(), args.archive.resolve()
    ):
        parser.error("--output must differ from the input archives")

    corrections = derive(args.archive)
    if args.replay:
        archive = _verified_json(args.archive, ARCHIVE_SHA256)
        corrections["replay"] = _replay(archive, corrections, args.host)
        _verified_json(args.archive, ARCHIVE_SHA256)
        corrections["replay"]["archive_sha256_verified_after_replay"] = True
    document = json.dumps(corrections, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        sys.stdout.write(document)
    else:
        args.output.write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
