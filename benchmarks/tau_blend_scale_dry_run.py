"""Dry-run the optional sampling domain on every inventoried dense record."""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import jax
import numpy as np
from scipy.linalg import eigvals

# These archived entry points share sibling imports when run as scripts.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pme_breakdown import _initial_state
from pme_dst_tau_blend_pseudospectral_criterion import CriterionConfig, _stage_config
from pme_dst_tau_blend_stage1_validation import _project_physical_state

from moljax.experimental.node_centered import NodeCenteredDirichletGrid
from moljax.experimental.pme_dst_tau_blend import build_pme_tau_blend_linearization
from moljax.experimental.pseudospectral_criterion import (
    _domain_from_spectrum_extrema,
    materialize_dense_operator,
)

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results"


@lru_cache(maxsize=3)
def legacy_extrema(settings, m):
    """Materialise only the archived operator and replay its eigenvalue setup."""
    config = CriterionConfig(**dict(settings))
    grid = NodeCenteredDirichletGrid.uniform(config.nx, config.x_min, config.x_max)
    state, _ = _project_physical_state(
        _initial_state(grid, m, config.t0, config.halfwidth), _stage_config(config)
    )
    linear = build_pme_tau_blend_linearization(
        state, grid, float(m), config.analysis_dt, config.epsilon,
        reference_count=config.reference_count,
    )
    eigenvalues = eigvals(materialize_dense_operator(linear.operator.matvec, linear.operator.n))
    return (
        float(eigenvalues.real.min()),
        float(eigenvalues.real.max()),
        float(np.abs(eigenvalues.imag).max()),
    )


def extrema(record):
    return record["minimum_real"], record["maximum_real"], record["maximum_abs_imag"]


def dry_run(results: Path):
    # This inventories the grids, not the SVD sample/fit decisions they feed.
    inventory = json.loads((results / "tau_blend_dense_r1_audit.json").read_text())
    archives = {
        file: json.loads((results / file).read_text()) for file in inventory["inputs"]
    }
    out = []
    for row in inventory["rows"]:
        file, pointer = row["file"], row["pointer"]
        doc = archives[file]
        head, index, *_ = pointer.strip("/").split("/")
        index = int(index)
        item = {"file": file, "pointer": pointer}
        if row["status"] == "not_computed_in_archive":
            out.append(item | {"status": "not computed in archive"})
            continue
        if head == "records":
            config = doc["config"]
            settings = tuple(
                (k, config[k]) for k in (
                    "nx", "x_min", "x_max", "t0", "halfwidth", "analysis_dt", "epsilon",
                    "reference_count",
                )
            )
            limits = legacy_extrema(settings, doc[head][index]["m"])
            padding = config["domain_padding_fraction"]
            source = "eigenvalues from the archived operator construction"
        elif head == "rows":
            limits = extrema(doc[head][index])
            padding = 0.75
            source = "archived active-block spectrum extrema"
        elif head == "cases":
            limits = extrema(doc[head][index]["Y_spectrum"])
            padding = 0.75
            source = "archived Y spectrum extrema"
        else:
            assert head == "direct_regularized_full_MJ_certificates"
            direct = doc[head][index]
            case = next(
                c for c in doc["cases"] if all(direct[k] == c[k] for k in ("nx", "m", "method"))
            )
            limits = extrema(case["MJ_spectrum"])
            padding = 0.75
            source = "archived full regularized M J spectrum extrema"
        old = _domain_from_spectrum_extrema(*limits, padding)
        new = _domain_from_spectrum_extrema(*limits, padding, spectrum_relative=True)
        out.append(item | {
            "status": "initial grid changes" if old != new else "initial grid unchanged",
            "domain_order": ["real_min", "real_max", "imag_min", "imag_max"],
            "initial_domain": old,
            "spectrum_relative_initial_domain": new,
            "spectrum_extrema_source": source,
            "archived_certified": row["certified"],
            "archived_iterations": row["old_iterations"],
        })
    return {
        "scope": "Domain dry run only. Does not resample singular values, fit polynomials, "
                 "or assert counterfactual verdicts. Initial grids are inputs to any fallback.",
        "default": "unchanged (option off)",
        "rows": out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    args.output.write_text(json.dumps(dry_run(args.results), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
