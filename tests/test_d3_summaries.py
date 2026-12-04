"""Checks for the committed D3 and D3b Markdown and CSV tables."""

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
DOCUMENTS = ("D3_SUMMARY.md", "D3B_SUMMARY.md")
INPUTS = (
    "d3_work_precision.json",
    "d3b_fixed_pairs.json",
    "d3b_graded_decomposition.json",
    "d3_references.json",
    "d3_timing_study_session.json",
    "d3_reproduction.json",
)


def _matches(data, pointer):
    nodes = [data]
    for token in pointer.split("/")[1:]:
        key = token.replace("~1", "/").replace("~0", "~")
        next_nodes = []
        for node in nodes:
            if key == "*":
                next_nodes.extend(node.values() if isinstance(node, dict) else node)
            elif isinstance(node, dict) and key in node:
                next_nodes.append(node[key])
            elif isinstance(node, list) and key.isdecimal() and int(key) < len(node):
                next_nodes.append(node[int(key)])
        nodes = next_nodes
        if not nodes:
            return False
    return bool(nodes)


def test_rendered_summaries_are_committed_and_idempotent():
    code = (
        "import json; from pathlib import Path; "
        "from benchmarks.make_d3_summaries import d3, render, render_full, RESULTS; "
        "p=json.loads((RESULTS/'d3_work_precision.json').read_text()); "
        "a={}; b={}; "
        "first=[render(p,a),render_full(a)]; second=[render(p,b),render_full(b)]; "
        "assert first==second and a==b; print(json.dumps((first,a,d3.PROBLEM_SETTINGS,d3.CASES)))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=dict(os.environ, JAX_PLATFORMS="cpu", PYTHONPATH=str(ROOT)),
        capture_output=True,
        text=True,
        check=True,
    )
    rendered, tables, settings, cases = json.loads(proc.stdout)
    for name, value in zip(DOCUMENTS, rendered, strict=True):
        assert value.encode("utf-8") == (RESULTS / name).read_bytes()
    linked = set()
    for summary in rendered:
        for rows, table in re.findall(
            r"(?m)((?:^\|.*\|\n)+)\nSource: [^\n]+\nCSV: \[([^\]]+)\]", summary
        ):
            linked.add(table)
            with (RESULTS / table).open(newline="") as stream:
                assert len(list(csv.reader(stream))) == len(rows.splitlines()) - 1
        assert summary.count("\n| ---") == len(re.findall(r"(?m)^CSV: ", summary))
    assert linked == tables.keys() | {"d3_matched_accuracy.csv"}
    for name, value in tables.items():
        assert value.encode("utf-8") == (RESULTS / name).read_bytes()
    _check_csv(
        "d3_problems.csv",
        [
            dict(
                problem=problem,
                model=model,
                fields=", ".join(diffusivities),
                domain_length=length,
                final_time=final,
                diffusivities=", ".join(f"{key}={value!r}" for key, value in diffusivities.items()),
                grids=", ".join(f"{n}²" for case, n in cases if case == problem),
                rhs_reads_time=reads_time,
                regime=regime,
            )
            for problem, (
                model,
                length,
                final,
                diffusivities,
                reads_time,
                regime,
            ) in settings.items()
        ],
    )


def _check_csv(name, expected):
    with (RESULTS / name).open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames
        fields = reader.fieldnames
        rows = [tuple(row[key] for key in fields) for row in reader]
    assert set(fields) <= {key for row in expected for key in row}, name
    wanted = [
        tuple("" if row.get(key) is None else str(row[key]) for key in fields) for row in expected
    ]
    assert Counter(rows) == Counter(wanted), name


def test_d3_csv_values_use_full_precision_sources():
    d3 = json.loads((RESULTS / "d3_work_precision.json").read_text())
    study = json.loads((RESULTS / "d3_timing_study_session.json").read_text())["timing"]
    thresholds = d3["settings"]["H1_thresholds"]
    _check_csv(
        "d3_configurations.csv",
        [
            dict(
                configuration=config,
                meaning=meaning,
                NFE_per_attempt=d3["settings"]["NFE_per_attempt"].get(config),
                NFE_per_fixed_step=4 if config in ("F", "F_g") else None,
            )
            for config, meaning in re.findall(
                r"(?m)^\| (S0|sensitivity|E0a|E0b|F|F_g) \| ([^|]+?) \| [^|]+ \|$",
                (RESULTS / "D3_SUMMARY.md").read_text(),
            )
        ],
    )
    _check_csv(
        "d3_matched_accuracy.csv",
        [
            dict(problem=problem, N=n, config=config, **row)
            for key, rows in d3["matched_targets"].items()
            for problem, n, config in [key.split("/")]
            if config in ("E0a", "E0b")
            for row in rows
        ],
    )
    _check_csv(
        "d3_h1_by_problem.csv",
        [
            dict(
                pair=pair,
                problem=problem,
                matched_targets=len(cell["per_target"]),
                median_Q=q,
                at_least_1_15=q is not None and q >= thresholds["support_Q"],
                below_0_90=q is not None and q < thresholds["loss_Q"],
            )
            for pair, result in d3["hypotheses"]["H1"].items()
            for problem, cell in result["by_problem"].items()
            for q in [cell["median_Q"]]
        ],
    )
    _check_csv(
        "d3_h3.csv",
        [dict(case_method_baseline=key, **cell) for key, cell in d3["hypotheses"]["H3"].items()],
    )
    _check_csv(
        "d3_estimator_power.csv",
        [
            dict(
                case=f"{probe['problem']}/{probe['N']}",
                method=entry["method"],
                time_fraction=entry["target_fraction"],
                median_slope=entry["median_slope_k_ge_2"],
                nominal_power=entry["nominal_power"],
            )
            for probe in d3["estimator_power"]
            for entry in probe["entries"]
        ],
    )
    _check_csv(
        "d3_tolerance_slopes.csv",
        [
            dict(case_method=key, slope=row["slope"], valid_records=row["n"])
            for key, row in d3["tolerance_proportionality"].items()
        ],
    )
    _check_csv(
        "d3_reference_confirmation.csv",
        [dict(case=key, **row) for key, row in d3["reference_confirmation"].items()],
    )
    _check_csv(
        "d3_timing_no_bracket.csv",
        [dict(configuration=row["config"], **row) for row in d3["timing_plan"]["no_bracket"]],
    )

    def timing_columns(row, prefix):
        lo, hi = row["bootstrap_95pct"]
        return {
            f"{prefix}ratio": row["Q_time_vs_S0"],
            f"{prefix}lower_95pct": lo,
            f"{prefix}upper_95pct": hi,
        }

    ratios = d3["timing"]["ratios"]
    _check_csv(
        "d3_timing_ratios.csv",
        [
            dict(case_method=key, **timing_columns(row, ""))
            | {"time_ratio_vs_S0": row["Q_time_vs_S0"]}
            for key, row in ratios.items()
        ],
    )
    sessions = []
    for key, row in ratios.items():
        previous = study["ratios"][key]
        lo, hi = row["bootstrap_95pct"]
        old_lo, old_hi = previous["bootstrap_95pct"]
        sessions.append(
            dict(
                case_pair=key,
                overlap=lo <= old_hi and old_lo <= hi,
                **timing_columns(previous, "study_"),
                **timing_columns(row, "current_"),
            )
        )
    _check_csv("d3_timing_sessions.csv", sessions)
    _check_csv(
        "d3_timing_spread.csv",
        [
            dict(
                record_id=key,
                current_IQR_over_median=row["IQR_seconds"] / row["median_seconds"],
                study_IQR_over_median=study["records"][key]["IQR_seconds"]
                / study["records"][key]["median_seconds"],
            )
            for key, row in d3["timing"]["records"].items()
        ],
    )
    indeterminate = Counter(
        f"{r['problem']}/{r['N']}/{r['config']}"
        for r in d3["records"]
        if r.get("validity") == "indeterminate"
    )
    excluded = d3["stage_a"]["excluded_counts"]
    _check_csv(
        "d3_exclusions.csv",
        [
            dict(
                case_configuration=key,
                indeterminate=indeterminate[key],
                error_above_1e_2=total - indeterminate[key],
            )
            for key, total in excluded.items()
        ]
        + [
            dict(
                case_configuration="Total",
                indeterminate=indeterminate.total(),
                error_above_1e_2=sum(excluded.values()) - indeterminate.total(),
            )
        ],
    )


def test_d3b_csv_values_use_full_precision_sources():
    fixed = json.loads((RESULTS / "d3b_fixed_pairs.json").read_text())
    graded = json.loads((RESULTS / "d3b_graded_decomposition.json").read_text())
    _check_csv("d3b_ladders.csv", fixed["ladders"])
    _check_csv("d3b_decomposition.csv", [row | row["factors"] for row in fixed["decomposition"]])
    _check_csv("d3b_graded_decomposition.csv", graded["decomposition"])
    _check_csv(
        "d3b_missing.csv",
        [
            dict(
                row, reason="; ".join("{config}: {reason}".format(**x) for x in row["unavailable"])
            )
            for row in fixed["missing"]
        ],
    )


def test_every_pointer_resolves_and_table_sources_are_separate():
    inputs = [json.loads((RESULTS / name).read_text()) for name in INPUTS]
    top_level_keys = set().union(*(data.keys() for data in inputs))
    for name in DOCUMENTS:
        lines = (RESULTS / name).read_text().splitlines()
        for line, following in zip(lines, lines[1:], strict=False):
            if line.startswith("|") and line.endswith("|"):
                assert not following or following.startswith("|"), (name, line, following)
        tokens = re.findall(r"`([^`]+)`", "\n".join(lines))
        for token in tokens:
            if "/" in token and any(
                token.lstrip("/").startswith(f"{key}/") for key in top_level_keys
            ):
                assert token.startswith("/"), (name, token)
        pointers = [token for token in tokens if token.startswith("/")]
        assert pointers
        for pointer in pointers:
            assert any(_matches(data, pointer) for data in inputs), (name, pointer)


def test_runner_refactor_record_names_the_committed_runners():
    d3 = json.loads((RESULTS / "d3_work_precision.json").read_text())
    record = json.loads((RESULTS / "d3_reproduction.json").read_text())["runner_refactor"]
    assert record["measured_runner_sha256"] == d3["provenance"]["measurement"]["script_sha256"]
    assert (
        record["current_runner_sha256"]
        == hashlib.sha256((ROOT / "benchmarks/d3_work_precision.py").read_bytes()).hexdigest()
    )
    assert record["all_identical"]
    assert {row["case"].replace("/", "_") for row in record["cases"]} == set(
        d3["reference_confirmation"]
    )
