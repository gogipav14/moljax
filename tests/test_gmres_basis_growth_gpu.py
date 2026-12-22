"""Portable agreement, counter and checkpoint tests for the GPU benchmark."""

import json
from collections import Counter
from itertools import groupby
from types import SimpleNamespace

import jax
import pytest

from benchmarks import gmres_basis_growth_gpu as gpu

NUMPY_INITIAL_DIGESTS = {
    ("schnakenberg", 64): "ead14c85baef8bc998ca07407033a1e3c7583a33d97b46efb2c8f045ed6f145d",
    ("schnakenberg", 128): "f6c7165c62102be8521d134758ec1bc3d1b2cf24b3bf615576157e2f5636f742",
    ("gray_scott", 64): "78f8344e386137d05c4aa6a26c439ff8bed50aed6a64860ce86b6f2a991661f2",
    ("gray_scott", 128): "5b4b447c88ad5a2f5c01f6d53e2661ce06710adedca21ccc772517908efffcd8",
    ("hopf", 64): "b9ab2d7494309b70baea4af682cf3588338f2b0ae4a6e22d70a60db5e2ef2660",
    ("hopf", 128): "cc4d6f1fc99714714d10e39089a3998c1378ebc788b84abf4fd12213c304d448",
    ("turing", 64): "42c764c65c3b6260ee4988be4a27f78eb7dd8966047d59b64058f36c1a608f21",
    ("turing", 128): "f029406b0c97466fb685bc5795b71d307c355c710acfd7fa4a98063ecfa6a517",
}

@pytest.fixture(autouse=True)
def x64():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.clear_caches()
        jax.config.update("jax_enable_x64", old)


@pytest.mark.parametrize("kind", ["short", "real", "complex"])
def test_agreement(kind):
    result = gpu.agreement_fixture(kind)
    assert result["passed"], result
    assert result["active"] == (kind != "short")
    if kind == "short":
        assert result["iterations"]["D0"] == result["iterations"]["E"] < 20
    else:
        assert 20 < result["iterations"]["E"] == result["iterations"]["D1"] <= 50


def test_e_breakdown_inherits_release_zero_pivot_guard():
    diagonal = gpu.jnp.array([1.0, 0.0])
    residual = gpu.jnp.array([0.0, 1.0])
    x0 = gpu.jnp.array([0.125, 0.0])

    def run(r, x):
        def action(v):
            return diagonal * v

        trial, iterations, grown, _, _ = gpu.grow_cycle(action, r, x, 1, 2, 0.0, 2)
        reference, reference_iterations = gpu.nk._gmres_cycle(action, r, x, 2, 0.0)
        return trial, iterations, grown, reference, reference_iterations

    trial, iterations, grown, reference, reference_iterations = gpu.blocked(jax.jit(run)(residual, x0))
    assert iterations == reference_iterations == 1
    assert grown == 0
    assert gpu.bitwise(trial, reference)
    assert gpu.bitwise(trial, x0)


@pytest.mark.parametrize("arm", gpu.ARMS)
@pytest.mark.parametrize("index", [0, 1], ids=["cn", "bdf2"])
def test_counted_endpoint_and_observer(arm, index):
    problem = gpu.Problem(gpu.CONFIGS[index], 8)
    counts = Counter()

    def observe(primary, auxiliary):
        counts.update(dict(zip(gpu.WORK, map(int, primary), strict=True)))
        counts.update(dict(zip(gpu.WORK, map(int, auxiliary), strict=True)))

    args = (problem.initial_state(42), 0.0, gpu.WARM_HORIZON, gpu.DT0)
    expected = gpu.blocked(problem.driver(arm, counted=False)(*args))
    actual, work = gpu.blocked(problem.driver(arm)(*args))
    reference = gpu.blocked(problem.driver(arm, observer=observe)(*args))
    jax.effects_barrier()
    assert int(actual.status) == gpu.st.StatusCode.SUCCESS
    assert all(
        gpu.bitwise(x, y)
        for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True)
    )
    assert all(
        gpu.bitwise(x, y)
        for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(reference), strict=True)
    )
    assert dict(zip(gpu.WORK, map(int, work), strict=True)) == counts
    assert counts["jvps"] > 0


@pytest.mark.parametrize("system,n", list(NUMPY_INITIAL_DIGESTS))
def test_seed42_initial_state(system, n):
    config = next(c for c in gpu.CONFIGS if (c.system, c.n) == (system, n))
    digest = gpu.state_digest(gpu.Problem(config).initial_state(42))
    assert digest == NUMPY_INITIAL_DIGESTS[system, n]


def test_missing_or_duplicate_source_anchor_raises():
    for anchor in ("not in core", "r0"):
        with pytest.raises(ValueError, match="Missing or duplicate"):
            gpu.clone(gpu.nk._gmres_cycle, [(anchor, "unused")])


def test_wrong_pin_raises():
    with pytest.raises(RuntimeError, match="Pin mismatch"):
        gpu.check_core({gpu.nk: "0" * 64})


def test_postrelease_stepping_pin_is_refused(monkeypatch):
    release_sha = gpu.sha
    main_stepping = "47653de86335605977f779fef078168f4b632aa28c182f5762a9c57f92cbd009"

    def digest(path):
        return main_stepping if path == gpu.st.__file__ else release_sha(path)

    monkeypatch.setattr(gpu, "sha", digest)
    with pytest.raises(RuntimeError, match=r"Pin mismatch for moljax.core.stepping"):
        gpu.check_core()


def test_fallback_ladder():
    configs = gpu.CONFIGS
    prices = {str(c.index): dict.fromkeys(gpu.ARMS, 1.0) for c in configs}
    limit = gpu.budget_plan(configs, list(gpu.SEEDS), prices, 1e-8)
    assert [row["action"] for row in limit["fallback"]] == list(gpu.FALLBACKS)
    assert {row["seed"] for row in limit["units"]} == {42}
    assert [r["index"] for r in limit["configurations"]] == list(range(10))
    assert all(r["hypothesis_seeds"] == [42, 43, 44] for r in limit["configurations"])


def test_first_price_includes_triangular_finish():
    state = object()

    def segment(action, residual, m, tol, limit):
        assert (action, residual, m, tol, limit) == ("action", "rhs", 20, 0.0, 20)
        return state, None

    def finish(zero, m, actual):
        assert (zero, m, actual) == ("zero", 20, state)
        return "solution", 20

    assert gpu.first_segment_with_finish(segment, finish, "action", "rhs", "zero") == (
        state, ("solution", 20),
    )


def test_cpu_pipeline_seals_resumes_and_summarises(tmp_path, monkeypatch):
    # Real arithmetic and file writes at N=8. Checkpoint the first trajectory
    # before resuming the child with a truncated journal tail.
    index = 0
    payload = tmp_path / "counts.json"
    assert gpu.count_units(SimpleNamespace(
        config=[index], arms=list(gpu.ARMS), size_override=8, t_end_override=0.01,
        seed=42, output=payload,
    ))
    args = gpu.parser().parse_args([
        "--work-dir", str(tmp_path), "--config", str(index),
        "--cpu-counts", str(payload), "--allow-cpu", "--size-override", "8",
        "--t-end-override", "0.01", "--seeds", "42", "--budget-hours", "1e-15", "--max-hours", "20",
    ])

    # Exercise the parent through agreement and the seal before interrupting.
    monkeypatch.setattr(gpu, "SAMPLES", 2)

    def interrupted(*_args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(gpu, "launch_child", interrupted)
        with pytest.raises(KeyboardInterrupt):
            gpu.run_study(args)
    seal_file = tmp_path / "seal.json"
    original_seal = seal_file.read_bytes()
    sealed = gpu.read(tmp_path / "predictions.json")
    first = sealed["plan"]["units"][0]
    row = next(r for r in gpu.read(payload)["records"] if r["arm"] == first["arm"])
    gpu.append(tmp_path, "trajectories", first | row | {
        "seconds": 1.0, "compilation_seconds": None, "peak_bytes": None,
        "status": "DT_TOO_SMALL", "t_final": 0.001, "incomplete_reason": "DT_TOO_SMALL",
    })
    with (tmp_path / "trajectories.jsonl").open("a") as out:
        out.write('{"interrupted":')
    # In-process child on the CPU for a short test, with the same worker entry.
    def worker(work, index, deadline, ids):
        gpu.trajectory_worker(SimpleNamespace(work_dir=work, index=index, deadline=deadline))(ids)

    monkeypatch.setattr(gpu, "launch_child", worker)
    assert gpu.run_study(args) == 0
    assert seal_file.read_bytes() == original_seal
    final = tmp_path / "final"
    results = gpu.read(final / "gmres_basis_growth_gpu.json")
    assert results["rehearsal"] and not results["gates"]["G-env"]
    assert results["trajectories"][0]["seconds"] == 1.0
    assert results["trajectories"][0]["incomplete_reason"] == "DT_TOO_SMALL"
    assert not results["gates"]["G-complete"]
    assert len(results["trajectories"]) == len(sealed["plan"]["units"])
    for line in (final / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split()
        assert checksum == gpu.sha(final / name)
    with (tmp_path / "predictions.json").open("a") as out:
        out.write(" ")
    with pytest.raises(RuntimeError, match="seal does not match"):
        gpu.checked_seal(tmp_path, sealed["identity"])


def test_trajectory_order_is_control_major_then_schnakenberg_seed_major():
    seeds = [42, 43]
    rows = gpu.units(gpu.CONFIGS, seeds, 0)
    controls = [c.index for c in gpu.CONFIGS if c.control]
    schnakenberg = [c.index for c in gpu.CONFIGS if not c.control]
    expected = [(i, s, 0) for i in controls for s in seeds]
    expected += [(i, s, 0) for s in seeds for i in schnakenberg]
    expected += [
        (i, 42, rep) for i in sorted(controls + [0, 1])
        for rep in range(1, 5 if i in controls else 3)
    ]
    groups = [(key, list(group)) for key, group in groupby(
        rows, key=lambda row: (row["index"], row["seed"], row["repeat"]),
    )]
    assert [key for key, _ in groups] == expected
    for (index, seed, repeat), group in groups:
        config = gpu.CONFIGS[index]
        arms = gpu.ARMS if config.control or (seed == 42 and not repeat) else gpu.ARMS[1:]
        assert [row["arm"] for row in group] == gpu.shuffled(arms, config, seed)


def test_trajectory_batches_wait_for_each_child_and_keep_noise_separate(tmp_path, monkeypatch):
    rows = gpu.units([gpu.CONFIGS[i] for i in (0, 1, 4)], [42, 43], 0)
    gpu.append(tmp_path, "trajectories", rows[0])
    launched = []

    def child(command, *, cwd, text, input, check):
        assert cwd == gpu.ROOT and text and check
        i = int(command[command.index("--index") + 1])
        launched.append((i, json.loads(input)))

    monkeypatch.setattr(gpu.subprocess, "run", child)
    gpu.run_trajectory_batches(tmp_path, {"units": rows}, float("inf"))
    expected = [(4, None, False), (0, 42, False), (1, 42, False),
                (0, 43, False), (1, 43, False), (0, None, True),
                (1, None, True), (4, None, True)]
    assert launched == [
        (i, [row["id"] for row in rows[1:] if row["index"] == i and bool(row["repeat"]) == noise
             and (seed is None or row["seed"] == seed)])
        for i, seed, noise in expected
    ]


def test_same_runner_aggregation(tmp_path):
    args = gpu.parser().parse_args([
        "aggregate", "--layout", "same-runner", "--artifacts", str(tmp_path),
        "--job-status", str(tmp_path / "jobs.json"), "--output", str(tmp_path / "output.json"),
        "--run-link", "https://example.org/run", "--commit", "test",
    ])
    gpu.dump(args.job_status, [{"jobs": [{"name": "Counts 0", "conclusion": "success"}]}])
    for arm in gpu.ARMS:
        gpu.dump(tmp_path / f"counts-0-{arm}.json", {
            "rehearsal": False, "provenance": {"commit": args.commit},
            "records": [{
                "index": 0, "arm": arm, "seed": 42, "runner_cpu_model": "Test CPU",
                "runner_isa": ["avx2", "fma"], "status": "SUCCESS", "t_final": 1.0, "t_end": 1.0,
            }],
        })
    artifact = tmp_path / "counts-0-E.json"
    original = gpu.read(artifact)
    for field, unequal in (("runner_cpu_model", "Another CPU"), ("runner_isa", ["avx2"])):
        gpu.dump(artifact, original | {"records": [original["records"][0] | {field: unequal}]})
        with pytest.raises(ValueError, match="CPU model or ISA mismatch"):
            gpu.aggregate_counts(args)
        assert not args.output.exists()
    gpu.dump(artifact, original)
    gpu.aggregate_counts(args)
    result = gpu.read(args.output)
    assert result["layout"] == "same-runner"
    assert [row["arm"] for row in result["records"]] == list(gpu.ARMS)
    assert {failure["index"] for failure in result["failures"]} == set(range(1, 10))
    before = args.output.read_bytes()
    with pytest.raises(FileExistsError, match="Counts output already exists"):
        gpu.aggregate_counts(args)
    assert args.output.read_bytes() == before


def test_gpu_run_refuses_per_arm_counts(tmp_path, monkeypatch):
    payload = tmp_path / "counts.json"
    gpu.dump(payload, {"rehearsal": False, "records": []})
    monkeypatch.setattr(gpu, "provenance", lambda path: {"backend": "gpu", "x64": True})
    args = gpu.parser().parse_args(["--work-dir", str(tmp_path), "--cpu-counts", str(payload)])
    with pytest.raises(ValueError, match="Per-arm counts can mix runner-dependent trajectories"):
        gpu.run_study(args)
    assert not (tmp_path / "predictions.json").exists()


def test_invocation_budget_defaults_to_total():
    parser = gpu.parser()
    assert gpu.invocation_hours(parser.parse_args([])) == 20.0
    assert gpu.invocation_hours(parser.parse_args(["--budget-hours", "7"])) == 7.0


def test_default_counts_path_targets_release_recount():
    assert gpu.parser().parse_args([]).cpu_counts.name == "cpu_seed42_counts_same_runner_v1_3_2.json"


def test_short_invocation_warns_before_the_device_gate(tmp_path, monkeypatch, capsys):
    args = gpu.parser().parse_args(["--work-dir", str(tmp_path), "--max-hours", "3"])
    monkeypatch.setattr(gpu, "provenance", lambda path: {"backend": "cpu"})
    with pytest.raises(RuntimeError, match="G-env requires a GPU"):
        gpu.run_study(args)
    assert "--max-hours is below --budget-hours" in capsys.readouterr().err


def test_incomplete_trajectory_has_reason():
    problem = SimpleNamespace(config=gpu.CONFIGS[0], n=8)
    state = {"u": gpu.jnp.zeros(1)}
    result = SimpleNamespace(
        y_final=state, n_accepted=1, n_rejected=2, status=gpu.st.StatusCode.DT_TOO_SMALL,
        t_final=0.1,
    )
    record = gpu.row_for_result(problem, "E", 42, 1.0, state, result, [0] * len(gpu.WORK))
    assert not gpu.complete(record)
    assert record["incomplete_reason"] == "DT_TOO_SMALL"


@pytest.fixture
def priced_summary(tmp_path):
    config = gpu.CONFIGS[0]
    key = gpu.problem_key(config)
    prices = {
        "c20": {"median": 1.0}, "c50": {"median": 3.0}, "cE_first": {"median": 2.0},
        "cE_grown": {"median": 8.0}, "c_res": {"median": 0.25},
    }
    ordinary = dict.fromkeys(gpu.WORK, 0) | {"lin_iters": 27, "residual_evaluations": 4}
    rows = [
        {
            "index": config.index, "arm": arm, "seed": 42, "size": config.n,
            "accepted": 1, "rejected": 0, "status": "SUCCESS", "t_end": 1.0, "t_final": 1.0,
            "initial_sha256": "cpu-initial", "endpoint_sha256": "endpoint",
            "counts": ordinary | {"grown_iterations": 7 if arm == "E" else 0},
        }
        for arm in gpu.ARMS
    ]
    input_doc = {"rehearsal": True, "records": rows}
    gpu.append(tmp_path, "microbench", {"id": key, "metrics": prices, "peak_bytes": None})
    gpu.append(tmp_path, "microbench-after", {
        "id": key, "metrics": {k: {"median": 2 * p["median"]} for k, p in prices.items()},
        "peak_bytes": None,
    })
    gpu.append(tmp_path, "env", {"id": "device", "passed": False})
    gpu.append(tmp_path, "agree", {"id": "fixtures", "passed": True, "peak_bytes": None})
    cost, ratios = gpu.predictions(
        (config,), gpu.journal(tmp_path, "microbench"), input_doc, rehearsal=True, size=None, horizon=1.0
    )
    plan = gpu.budget_plan((config,), [42], cost, 0)
    sealed = gpu.write_seal(
        tmp_path, {"rehearsal": True, "provenance": {}, "memory_budget_gb": 4.5},
        plan, cost, ratios, 0,
    )
    for unit in plan["units"]:
        arm = unit["arm"]
        row = next(r for r in rows if r["arm"] == arm)
        gpu.append(tmp_path, "trajectories", unit | row | {
            "configuration": config.id, "seconds": 2 * cost["0"][arm], "peak_bytes": None,
            "initial_sha256": "different-initial" if arm == "E" else row["initial_sha256"],
        })
    result, _ = gpu.summary(tmp_path, sealed, input_doc, {})
    return result


def test_count_matched_price_uses_run_counts_and_pre_seal_prices(priced_summary):
    row = next(r for r in priced_summary["trajectories"] if r["arm"] == "E")
    assert row["count_matched_seconds"] == row["predicted_seconds"] == 97.0
    assert row["measured_over_count_matched"] == 2.0
    assert next(r for r in priced_summary["price_model"] if r["arm"] == "E") == {
        "index": 0, "arm": "E", "median_measured_over_count_matched": 2.0,
    }


def test_initial_state_comparison_reports_both_outcomes(priced_summary):
    entries = {row["arm"]: row for row in priced_summary["seed42_cpu_count_comparison"]}
    assert entries["D0"]["initial_matches"] is True
    assert entries["D0"]["run"]["initial_sha256"] == "cpu-initial"
    assert entries["E"]["initial_matches"] is False
    assert entries["E"]["run"]["initial_sha256"] == "different-initial"


def test_copy_results_never_overwrites(tmp_path):
    final = tmp_path / "final"
    final.mkdir()
    record, manifest = final / "results.json", final / "SHA256SUMS"
    record.write_text("{}\n")
    manifest.write_text(f"{gpu.sha(record)}  {record.name}\n")
    destination = tmp_path / "results" / "device"
    files = [record, manifest]
    gpu.copy_results(files, destination)
    old_mtime = (destination / record.name).stat().st_mtime_ns
    gpu.copy_results(files, destination)
    assert (destination / record.name).stat().st_mtime_ns == old_mtime
    record.write_text('{"different": true}\n')
    manifest.write_text(f"{gpu.sha(record)}  {record.name}\n")
    with pytest.raises(FileExistsError, match="Different results already exist"):
        gpu.copy_results(files, destination)
    assert (destination / record.name).read_text() == "{}\n"
    assert record.read_text() == '{"different": true}\n'


def compare_synthetic_pairs(index, arm, reference, pairs, statuses=None):
    config = gpu.CONFIGS[index]
    seeds = list(range(42, 42 + len(pairs)))
    rows = []
    statuses = statuses or {}
    for seed, (trial, baseline) in zip(seeds, pairs, strict=True):
        for name, (seconds, iterations) in ((arm, trial), (reference, baseline)):
            status = statuses.get((seed, name), "SUCCESS")
            rows.append(gpu.unit(config, seed, name, 0) | {
                "status": status, "t_final": 1.0 if status == "SUCCESS" else 0.1, "t_end": 1.0,
                "accepted": 1, "rejected": 0, "seconds": seconds,
                "counts": dict.fromkeys(gpu.WORK, 0) | {"lin_iters": iterations},
            })
    plan = {"units": rows, "configurations": [{"index": index, "hypothesis_seeds": seeds}]}
    ratios, hypotheses = gpu.comparisons(plan, rows)
    label = f"{arm}/{reference}"
    return [row for row in ratios if row["ratio"] == label], next(
        row for row in hypotheses if row["ratio"] == label
    )


@pytest.mark.parametrize("index, reference", [(0, "D1"), (4, "D0")])
def test_incomplete_e_counts_against_complete_reference(index, reference):
    ratios, hypothesis = compare_synthetic_pairs(
        index, "E", reference, [((1.0, 100), (1.0, 100))] * 3,
        {(42, "E"): "DT_TOO_SMALL", (43, "E"): "DT_TOO_SMALL", (44, reference): "DT_TOO_SMALL"},
    )
    assert [row["deciding_value"] for row in ratios] == ["Infinity", "Infinity", None]
    assert ratios[2]["exclusion_reason"] == "Reference incomplete"
    assert hypothesis["median"] == "Infinity"
    assert hypothesis["status"] == "fail"
    assert hypothesis["over_seeds"]["bootstrap_95"] == ["Infinity", "Infinity"]
    json.dumps([ratios, hypothesis], allow_nan=False)


def test_too_few_assessed_seeds_is_not_assessable():
    _, hypothesis = compare_synthetic_pairs(
        0, "E", "D1", [((1.0, 100), (1.0, 100))] * 3,
        {(42, "D1"): "DT_TOO_SMALL", (43, "D1"): "DT_TOO_SMALL"},
    )
    assert hypothesis["status"] == "not assessable"


def test_hg2_identical_counts_use_wall_time():
    (row,), hypothesis = compare_synthetic_pairs(0, "E", "D1", [((1.02, 100), (1.0, 100))])
    assert row["counts_identical"]
    assert row["deciding_value"] == row["value"] == 1.02
    assert row["decided_by"] == "wall time"
    assert hypothesis["hypothesis"] == "HG2"
    assert hypothesis["median"] == 1.02


def test_hg2_diverged_pair_uses_wall_time():
    (row,), hypothesis = compare_synthetic_pairs(0, "E", "D1", [((1.25, 125), (1.0, 100))])
    assert not row["counts_identical"]
    assert row["value"] == 1.25
    assert row["time_per_krylov_iteration_ratio"] == 1.0
    assert row["deciding_value"] == 1.25
    assert row["decided_by"] == "wall time"
    assert hypothesis["median"] == 1.25


@pytest.mark.parametrize(
    "trial,wall_time_median,deciding_median,passing_pairs,status",
    [((1.25, 125), 1.25, 1.25, 0, "fail"), ((1.0, 80), 1.0, 1.0, 3, "pass")],
    ids=["wall-fails-per-iteration-passes", "wall-passes-per-iteration-fails"],
)
def test_hg2_status_uses_deciding_values(trial, wall_time_median, deciding_median, passing_pairs, status):
    _, hypothesis = compare_synthetic_pairs(0, "E", "D1", [(trial, (1.0, 100))] * 3)
    assert hypothesis["status"] == status
    assert hypothesis["wall_time_median"] == wall_time_median
    assert hypothesis["median"] == deciding_median
    assert hypothesis["passing_pairs"] == passing_pairs
    assert hypothesis["over_seeds"]["geometric_mean"] == pytest.approx(deciding_median)
    assert hypothesis["wall_time_over_seeds"]["geometric_mean"] == pytest.approx(wall_time_median)


def test_hg1_diverged_control_pair_uses_wall_time():
    (row,), hypothesis = compare_synthetic_pairs(4, "E", "D0", [((1.25, 125), (1.0, 100))])
    assert not row["counts_identical"]
    assert row["time_per_krylov_iteration_ratio"] == 1.0
    assert row["deciding_value"] == 1.25
    assert row["decided_by"] == "wall time"
    assert hypothesis["hypothesis"] == "HG1"
    assert hypothesis["status"] == "fail"
    assert "wall_time_median" not in hypothesis


@pytest.mark.parametrize("seconds,status", [(0.99, "pass"), (1.0, "fail")])
def test_hg0_keeps_strict_wall_time_rule(seconds, status):
    (row,), hypothesis = compare_synthetic_pairs(0, "D1", "D0", [((seconds, 125), (1.0, 100))])
    assert row["time_per_krylov_iteration_ratio"] < 1.0
    assert row["deciding_value"] == seconds
    assert row["decided_by"] == "wall time"
    assert hypothesis["hypothesis"] == "HG0"
    assert hypothesis["status"] == status
    assert hypothesis["passing_pairs"] is None


def test_hg2_reports_wall_time_and_diverged_pairs():
    _, hypothesis = compare_synthetic_pairs(
        0, "E", "D1", [((0.9, 100), (1.0, 100)), ((1.1, 110), (1.0, 100)), ((1.2, 120), (1.0, 100))]
    )
    assert hypothesis["complete"] == 3
    assert hypothesis["identical_count_pairs"] == 1
    assert hypothesis["diverged_pairs"] == 2
    assert hypothesis["median"] == 1.1
    assert hypothesis["wall_time_median"] == 1.1
    assert hypothesis["over_seeds"]["geometric_mean"] == pytest.approx((0.9 * 1.1 * 1.2) ** (1 / 3))
    assert hypothesis["wall_time_over_seeds"]["geometric_mean"] == pytest.approx((0.9 * 1.1 * 1.2) ** (1 / 3))


def test_hg2_zero_iterations_still_uses_wall_time():
    ratios, hypothesis = compare_synthetic_pairs(
        0, "E", "D1", [((1.0, 100), (1.0, 100)), ((1.5, 0), (1.0, 100)), ((1.6, 100), (1.0, 0))]
    )
    for row in ratios[1:]:
        assert row["time_per_krylov_iteration_ratio"] is None
        assert row["deciding_value"] == row["value"]
        assert row["decided_by"] == "wall time"
    assert hypothesis["complete"] == hypothesis["assessed"] == 3
    assert hypothesis["planned"] == 3
    assert hypothesis["status"] == "fail"
    assert hypothesis["passing_pairs"] == 1
    assert hypothesis["diverged_pairs"] == 2
    assert hypothesis["wall_time_median"] == 1.5
