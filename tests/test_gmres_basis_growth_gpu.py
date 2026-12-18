"""Portable agreement, counter and checkpoint tests for the GPU benchmark."""

from collections import Counter
from types import SimpleNamespace

import jax
import pytest

from benchmarks import gmres_basis_growth_gpu as gpu
from moljax.core.grid import Grid2D
from moljax.experimental.brusselator_conditioning import (
    REGIMES,
    _initial_state,
    build_brusselator_system,
)

NUMPY_INITIAL_DIGESTS = {
    ("schnakenberg", 64): "ead14c85baef8bc998ca07407033a1e3c7583a33d97b46efb2c8f045ed6f145d",
    ("schnakenberg", 128): "f6c7165c62102be8521d134758ec1bc3d1b2cf24b3bf615576157e2f5636f742",
    ("gray_scott", 64): "78f8344e386137d05c4aa6a26c439ff8bed50aed6a64860ce86b6f2a991661f2",
    ("gray_scott", 128): "5b4b447c88ad5a2f5c01f6d53e2661ce06710adedca21ccc772517908efffcd8",
}
STATE_CASES = tuple(NUMPY_INITIAL_DIGESTS) + tuple(
    (system, n) for system in ("hopf", "turing") for n in (64, 128)
)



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


@pytest.mark.parametrize("system,n", STATE_CASES)
def test_seed42_initial_state(system, n):
    config = next(c for c in gpu.CONFIGS if (c.system, c.n) == (system, n))
    if system in REGIMES:
        # Stage E's periodic Problem passes these arguments to the shared
        # model and initial-state builders. Evaluate the reference on the
        # same backend and JAX release because jax.random.normal is versioned.
        regime = REGIMES[system]
        length = regime.domain_length
        grid = Grid2D.uniform(n, n, 0.0, length, 0.0, length)
        model, _, _ = build_brusselator_system(regime, grid)
        reference = gpu.state_digest(_initial_state(model, regime, 0.01, 42))
    else:
        reference = NUMPY_INITIAL_DIGESTS[system, n]
    assert gpu.state_digest(gpu.Problem(config).initial_state(42)) == reference


def test_missing_or_duplicate_source_anchor_raises():
    for anchor in ("not in core", "r0"):
        with pytest.raises(ValueError, match="Missing or duplicate"):
            gpu.clone(gpu.nk._gmres_cycle, [(anchor, "unused")])


def test_wrong_pin_raises():
    with pytest.raises(RuntimeError, match="Pin mismatch"):
        gpu.check_core({gpu.nk: "0" * 64})


def test_fallback_ladder():
    configs = gpu.CONFIGS
    prices = {str(c.index): dict.fromkeys(gpu.ARMS, 1.0) for c in configs}
    limit = gpu.budget_plan(configs, list(gpu.SEEDS), prices, 1e-8)
    assert [row["action"] for row in limit["fallback"]] == list(gpu.FALLBACKS)
    assert {row["seed"] for row in limit["units"]} == {42}
    assert [r["index"] for r in limit["configurations"]] == list(range(10))
    assert all(r["hypothesis_seeds"] == [42, 43, 44] for r in limit["configurations"])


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
        "--t-end-override", "0.01", "--seeds", "42", "--budget-hours", "1e-15",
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
    })
    with (tmp_path / "trajectories.jsonl").open("a") as out:
        out.write('{"interrupted":')
    # In-process child on the CPU for a short test, with the same worker entry.
    def worker(work, index, deadline):
        gpu.trajectories_child(SimpleNamespace(work_dir=work, index=index, deadline=deadline))

    monkeypatch.setattr(gpu, "launch_child", worker)
    assert gpu.run_study(args) == 0
    assert seal_file.read_bytes() == original_seal
    final = tmp_path / "final"
    results = gpu.read(final / "gmres_basis_growth_gpu.json")
    assert results["rehearsal"] and not results["gates"]["G-env"]
    assert results["trajectories"][0]["seconds"] == 1.0
    assert len(results["trajectories"]) == len(sealed["plan"]["units"])
    for line in (final / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split()
        assert checksum == gpu.sha(final / name)
    with (tmp_path / "predictions.json").open("a") as out:
        out.write(" ")
    with pytest.raises(RuntimeError, match="seal does not match"):
        gpu.checked_seal(tmp_path, sealed["identity"])
