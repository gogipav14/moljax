"""Reproduce the GMRES basis-growth GPU study from the repository root."""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import version
from itertools import groupby, product
from pathlib import Path
from statistics import median
from textwrap import indent
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.flatten_util import ravel_pytree

from moljax.core import newton_krylov as nk
from moljax.core import stepping as st
from moljax.core.grid import Grid2D
from moljax.core.model import create_gray_scott_periodic_fft, create_schnakenberg_periodic_fft
from moljax.core.preconditioners import create_fft_preconditioner
from moljax.experimental.brusselator_conditioning import (
    REGIMES,
    build_brusselator_system,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
OUTPUT = RESULTS / "gmres_basis_growth_gpu"
PROTOCOL = RESULTS / "GMRES_BASIS_GROWTH_GPU_PROTOCOL.md"
BASE = "fcdc38c"
ARMS = ("D0", "D1", "E")
SEEDS = (42, 43, 44, 45, 46)
DT0 = 0.01
WARM_HORIZON = 0.06
MAX_STEPS = 2_000_000
STATUS_NAMES = {code: name for name, code in vars(st.StatusCode).items() if name.isupper()}
MEMORY_GB = 4.5
SAMPLES = 100
WORK = (
    "jvps", "preconditioner_applies", "residual_evaluations", "lin_iters",
    "gmres_cycles", "exhausted_corrections", "newton_iters", "grown_cycles", "grown_iterations",
)
CORE_PINS = {
    nk: "70ee286b8a8175ebb3e02430cb3a616623f4d0a4444f6aa172de9e936d7c9575",
    st: "7257c39d6f4a153035fd2b57bbc6a7e223dd8dfe6ce36ef6c806cec530d3ae9d",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_core(pins=CORE_PINS):
    for module, expected in pins.items():
        actual = sha(module.__file__)
        if actual != expected:
            raise RuntimeError(f"Pin mismatch for {module.__name__}: {actual}, expected {expected}")


check_core()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Missing or duplicate core source anchor {old!r}")
    return source.replace(old, new)


def section(source, first, last=None):
    for anchor in (first,) if last is None else (first, last):
        replace_once(source, anchor, anchor)
    return source[source.index(first):source.index(last) if last is not None else None]


def clone(function, edits=(), **bindings):
    source = inspect.getsource(function)
    for old, new in edits:
        source = replace_once(source, old, new)
    namespace = function.__globals__ | bindings
    exec(compile(source, f"<basis growth {function.__name__}>", "exec"), namespace)
    return namespace[function.__name__]


def core_cycle_parts():
    source = inspect.getsource(nk._gmres_cycle)
    return (
        section(source, "    beta = jnp.linalg.norm(r0)", "    index = jnp.arange(m + 1)"),
        section(source, "    def body(state):", "    V, H, _, g, k = lax.while_loop("),
        section(source, "    # Solve the k-by-k triangular system"),
    )


@lru_cache(maxsize=2)
def cycle_kernels(track_history):
    """Reuse the pinned CGS2 loop body byte for byte."""
    initial, body, finish = core_cycle_parts()
    source = """def segment(matvec, r0, m, tol_abs, limit, state=None, history=None):
    dtype = r0.dtype
    index = jnp.arange(m + 1)
    if state is None:
"""
    source += indent(initial, "    ")
    source += """        state = V0, H0, Q0, g0, jnp.array(0, dtype=jnp.int32)

    def cond(state):
        _, _, _, g, k = state
        return (k < limit) & (jnp.abs(g[k]) > tol_abs)

"""
    source += body
    if track_history:
        source += """    if history is None:
        beta = jnp.abs(state[3][0])
        history = jnp.zeros((m + 1,), dtype=beta.dtype).at[0].set(beta)

    def traced_body(carry):
        state, history = carry
        state = body(state)
        g, k = state[3:]
        return state, history.at[k].set(jnp.abs(g[k]))

    return lax.while_loop(lambda carry: cond(carry[0]), traced_body, (state, history))
"""
    else:
        source += "    return lax.while_loop(cond, body, state), None\n"
    source += """
def finish(x0, m, state):
    V, H, _, g, k = state
    dtype = V.dtype
""" + finish
    namespace = nk._gmres_cycle.__globals__.copy()
    exec(compile(source, "<basis growth pinned cycle>", "exec"), namespace)
    return namespace["segment"], namespace["finish"]


def extend_cycle(segment, op, residual, first, history, restart, budget, tol_abs, remaining):
    V, H, Q, g, k = first
    extra = budget - restart
    expanded = (
        jnp.pad(V, ((0, extra), (0, 0))),
        jnp.pad(H, ((0, extra), (0, extra))),
        jnp.eye(budget + 1, dtype=Q.dtype).at[:restart + 1, :restart + 1].set(Q),
        jnp.pad(g, (0, extra)),
        k,
    )
    trace = jnp.pad(history, (0, extra)) if history is not None else None
    return segment(op, residual, budget, tol_abs, remaining, expanded, trace)


def grow_cycle(op, residual, x0, restart, budget, tol_abs, remaining, *, trace=False):
    segment, finish = cycle_kernels(trace)
    first, history = segment(op, residual, restart, tol_abs, jnp.minimum(restart, remaining))
    extra = budget - restart

    def grow():
        state, history_grown = extend_cycle(
            segment, op, residual, first, history, restart, budget, tol_abs, remaining
        )
        x, k = finish(x0, budget, state)
        return x, k, jnp.int32(1), k - restart, history_grown

    def short():
        x, k = finish(x0, restart, first)
        return x, k, jnp.int32(0), jnp.int32(0), jnp.pad(history, (0, extra)) if trace else None

    g, k = first[3:]
    return lax.cond((k == restart) & (jnp.abs(g[k]) > tol_abs) & (k < remaining), grow, short)


@lru_cache(maxsize=1)
def core_counted():
    return clone(nk._gmres_solve, (
        ("x, _, _, iters, _ = lax.while_loop", "x, _, res, iters, cycles = lax.while_loop"),
        ("return x, iters", """products = iters + 1 + cycles
    applies = products + 1 if M is not None else jnp.zeros_like(products)
    return x, iters, products, applies, cycles, (cycles == maxiter) & (res > tol_abs), jnp.int32(0), jnp.int32(0)"""),
    ))


def grow_solve(matvec, b, x0, tol, max_iters, restart=20, M=None, *, counted=False):
    if max_iters <= restart:
        fallback = core_counted() if counted else nk._gmres_solve
        return fallback(matvec, b, x0, tol, max_iters, restart, M)
    restart = max(1, min(max_iters, restart))
    op = matvec if M is None else lambda v: M(matvec(v))
    rhs = b if M is None else M(b)
    tol_abs = tol * jnp.linalg.norm(rhs)

    def cond(state):
        _, _, norm, k, _, _, _ = state
        return (k < max_iters) & (norm > tol_abs)

    def body(state):
        x, residual, _, k, cycles, grown, grown_iters = state
        x, used, growth, extra, _ = grow_cycle(
            op, residual, x, restart, max_iters, tol_abs, max_iters - k
        )
        residual = rhs - op(x)
        return x, residual, jnp.linalg.norm(residual), k + used, cycles + 1, grown + growth, grown_iters + extra

    residual = rhs - op(x0)
    zero = jnp.int32(0)
    init = (x0, residual, jnp.linalg.norm(residual), zero, zero, zero, zero)
    x, _, norm, iters, cycles, grown, grown_iters = lax.while_loop(cond, body, init)
    if not counted:
        return x, iters
    products = iters + 1 + cycles
    applies = products + 1 if M is not None else jnp.zeros_like(products)
    return x, iters, products, applies, cycles, (iters == max_iters) & (norm > tol_abs), grown, grown_iters


@lru_cache(maxsize=3)
def newton_with_work(arm):
    """Port the Stage E observer's Newton and line-search counters."""
    def solve(*args, **kwargs):
        return grow_solve(*args, **kwargs, counted=True) if arm == "E" else core_counted()(*args, **kwargs)

    return clone(nk.newton_krylov_solve, (
        ("        stagnated: jnp.ndarray", "        stagnated: jnp.ndarray\n        work: tuple"),
        ("dx_flat, lin_iters = _gmres_solve",
         "dx_flat, lin_iters, jvps, applies, cycles, exhausted, grown, grown_iters = _gmres_solve"),
        ("return lax.cond(accepted, lambda: carry, try_candidate), None",
         "return lax.cond(accepted, lambda: carry, try_candidate), jnp.logical_not(accepted)"),
        ("        if nk_params.max_backtrack == 0:",
         "        trials = jnp.int32(1)\n        if nk_params.max_backtrack == 0:"),
        ("r_bt_norm, accepted, best_x_flat, best_r_norm), _ = lax.scan",
         "r_bt_norm, accepted, best_x_flat, best_r_norm), tried = lax.scan"),
        ("            x_final_flat = lax.cond(accepted,",
         "            trials = jnp.sum(tried, dtype=jnp.int32)\n            x_final_flat = lax.cond(accepted,"),
        ("            stagnated=stagnated\n", """            stagnated=stagnated,
            work=add_work(state.work, (
                jvps, applies, 1 + trials, lin_iters, cycles, exhausted.astype(jnp.int32),
                jnp.int32(1), grown, grown_iters,
            ))
"""),
        ("        stagnated=jnp.array(False)\n", """        stagnated=jnp.array(False),
        work=tuple(jnp.int32(name == "residual_evaluations") for name in WORK)
"""),
        ("return NKResult(solution=solution, stats=stats)",
         "return NKResult(solution=solution, stats=stats), final_state.work"),
    ), _gmres_solve=solve, add_work=add_work, WORK=WORK)


def add_work(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


@lru_cache(maxsize=6)
def steps(arm, counted):
    functions = st.be_step, st.cn_step, st.bdf2_step
    if not counted:
        newton = clone(nk.newton_krylov_solve, _gmres_solve=grow_solve if arm == "E" else nk._gmres_solve)
        return tuple(clone(step, newton_krylov_solve=newton) for step in functions)
    return tuple(clone(step, (
        ("result = newton_krylov_solve(", "result, work = newton_krylov_solve("),
        ("return result.solution, result.stats", "return result.solution, result.stats, work"),
    ), newton_krylov_solve=newton_with_work(arm)) for step in functions)


def driver_edits(observer):
    """Expose the work of both solves along the pinned Stage B/E branches."""
    source = inspect.getsource(st._build_adaptive_driver)
    old = section(source, "                def be_only():", "                # Select based on method")
    branches = old
    for name in ("be_only", "cn_with_err", "bdf2_with_err"):
        following = {"be_only": "cn_with_err", "cn_with_err": "bdf2_with_err"}.get(name)
        branch = section(old, f"                def {name}():", f"                def {following}():" if following else None)
        new = replace_once(branch, "y_be, stats_be = be_step(", "y_be, stats_be, be_work = be_step(")
        lhs = {"be_only": "y_cn, stats_cn", "cn_with_err": "y_cn, stats", "bdf2_with_err": "y_bdf2, stats"}[name]
        new = replace_once(new, lhs + " = ", lhs + ", work = ")
        ret = {"be_only": "y_result, err, stats_result", "cn_with_err": "y_cn, err, stats", "bdf2_with_err": "y_bdf2, err, stats"}[name]
        new = replace_once(new, "return " + ret, f"return {ret}, work, be_work")
        branches = replace_once(branches, branch, new)
    edits = [
        (old, branches),
        ("y_new, err, stats = lax.cond(", "y_new, err, stats, work, be_work = lax.cond("),
        ("_converged_stats_dtype(stats, dtype))", "_converged_stats_dtype(stats, dtype), work, be_work)"),
        ("y_new, err, nk_stats = lax.cond(method < 3, explicit_step, implicit_step)",
         "y_new, err, nk_stats, work, be_work = implicit_step()"),
    ]
    if observer:
        # Host accumulation mirrors the ported Stage E observer, for tests only.
        return edits + [(
            "            return new_state\n",
            """            io_callback(observer, (), work, be_work, ordered=True)
            return new_state
""",
        )]
    return edits + [
        ("        def body_fn(state: AdaptiveState) -> AdaptiveState:",
         "        def body_fn(carry):"),
        ('            """Single step of adaptive integration."""',
         '            state, totals = carry'),
        ("            return new_state\n",
         "            return new_state, add_work(totals, add_work(work, be_work))\n"),
        ("final_state = lax.while_loop(cond_fn, body_fn, init_state)",
         """zero = tuple(jnp.int32(0) for _ in WORK)
        final_state, totals = lax.while_loop(lambda carry: cond_fn(carry[0]), body_fn, (init_state, zero))"""),
        ("        return AdaptiveResult(", "        result = AdaptiveResult("),
        ("    return jax.jit(run)", "        return result, totals\n\n    return jax.jit(run)"),
    ]


@dataclass(frozen=True)
class Configuration:
    index: int
    system: str
    n: int
    method: str

    @property
    def id(self):
        return f"{self.system}_{self.n}_periodic_{self.method}_0.0001_D1"

    @property
    def control(self):
        return self.system != "schnakenberg"


CONFIGS = tuple(
    Configuration(i, system, n, method)
    for i, (system, n, method) in enumerate((
        ("schnakenberg", 64, "cn"), ("schnakenberg", 64, "bdf2"),
        ("schnakenberg", 128, "cn"), ("schnakenberg", 128, "bdf2"),
        *((system, n, "cn") for n in (64, 128) for system in ("gray_scott", "hopf", "turing")),
    ))
)


class Problem:
    def __init__(self, config, n=None):
        self.config = config
        self.n = n or config.n
        system = config.system
        if system in REGIMES:
            regime = REGIMES[system]
            length, self.final = regime.domain_length, regime.reference_final_time
        elif system == "schnakenberg":
            length, self.final = 1.0, 100.0
        else:
            length, self.final = 2.5, 10000.0
        self.grid = grid = Grid2D.uniform(self.n, self.n, 0.0, length, 0.0, length)
        if system == "schnakenberg":
            self.model, cache, _ = create_schnakenberg_periodic_fft(
                grid, Du=1, Dv=40, a=0.1, b=0.9, gamma=1000
            )
        elif system == "gray_scott":
            self.model, cache, _ = create_gray_scott_periodic_fft(
                grid, Du=2e-5, Dv=1e-5, F=0.035, k=0.065
            )
        else:
            self.model, cache, _ = build_brusselator_system(regime, grid)
        self.preconditioner = create_fft_preconditioner({"u": "Du", "v": "Dv"}, cache)
        self.method = getattr(st.IntegratorType, config.method.upper())
        self.pid = st.PIDParams(rtol=1e-4, atol=1e-6, dt_max=5.0 if system == "gray_scott" else 1.0)

    def initial_state(self, seed):
        system = self.config.system
        rng = np.random.RandomState(seed)
        if system in REGIMES:
            regime = REGIMES[system]
            shape = self.grid.ny_total, self.grid.nx_total
            state = {
                name: jnp.full(shape, steady, dtype=jnp.float64) + 0.01 * jnp.asarray(rng.randn(*shape))
                for name, steady in (("u", regime.a), ("v", regime.b / regime.a))
            }
            return self.model.apply_bcs(state, 0.0)
        if system == "schnakenberg":
            fields = [s + 0.01 * rng.randn(self.n, self.n) for s in (1.0, 0.9)]
        else:
            fields = [1 - 0.5 * rng.rand(self.n, self.n), 0.25 * rng.rand(self.n, self.n)]
        padded = {
            key: jnp.pad(jnp.asarray(field), self.grid.n_ghost)
            for key, field in zip(("u", "v"), fields, strict=True)
        }
        return self.model.apply_bcs(padded, 0.0)

    def driver(self, arm, *, counted=True, observer=None):
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm}")
        be, cn, bdf2 = steps(arm, counted)
        bindings = dict(be_step=be, cn_step=cn, bdf2_step=bdf2)
        if observer is not None:
            from jax.experimental import io_callback

            bindings.update(observer=observer, io_callback=io_callback)
        edits = driver_edits(observer is not None) if counted else ()
        builder = clone(st._build_adaptive_driver, edits, **bindings, add_work=add_work, WORK=WORK)
        params = nk.NKParams()._replace(restart=50 if arm == "D1" else 20)
        return builder(
            self.model, self.method, MAX_STEPS, MAX_STEPS, st.CFLParams(), self.pid,
            self.preconditioner, params, st._DEFAULT_MAX_REJECTIONS_PER_STEP,
        )


def state_digest(state):
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(np.asarray(state[key]).tobytes())
    return digest.hexdigest()


def bitwise(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def history_distance(reference, trial):
    n = min(len(reference), len(trial))
    denominator = np.maximum(np.abs(reference[:n]), np.finfo(reference.dtype).tiny)
    return float(np.max(np.abs(reference[:n] - trial[:n]) / denominator))


def agreement_fixture(kind):
    """Apply the Stage D gate, with its RHS and permutation baselines."""
    rng = np.random.default_rng(20261212)
    n = 64
    b = rng.normal(size=n)
    if kind == "short":
        matrix = np.diag(np.linspace(1.0, 2.0, n))
    else:
        complex_input = kind == "complex"
        a = -0.75 + 0.08j if complex_input else -0.75
        matrix = np.eye(n) + np.diag(np.full(n - 1, a), 1)
        if complex_input:
            b = b + 1j * b[::-1]
    tol = nk.NKParams().krylov_tol
    segment, finish = cycle_kernels(True)

    @jax.jit
    def run(matrix, b, p, noise):
        inverse = jnp.argsort(p)
        def op(v):
            return matrix @ v

        def permuted(v):
            return op(v[inverse])[p]

        zero = jnp.zeros_like(b)
        target = tol * jnp.linalg.norm(b)

        def traced(action, rhs, m):
            state, history = segment(action, rhs, m, target, m)
            x, k = finish(zero, m, state)
            return x, k, history

        x20, k20 = nk._gmres_cycle(op, b, zero, 20, target)
        x50, k50 = nk._gmres_cycle(op, b, zero, 50, target)
        _, kt20, h20 = traced(op, b, 20)
        _, kt50, h50 = traced(op, b, 50)
        xe, ke, grown, extra, he = grow_cycle(op, b, zero, 20, 50, target, 50, trace=True)
        xb, kb, hb = traced(op, b * (1 + noise), 50)
        xp, kp, hp = traced(permuted, b[p], 50)
        untraced_x, untraced_k, untraced_g, _, _ = grow_cycle(op, b, zero, 20, 50, target, 50)
        return (
            (x20, x50, xe, xb, xp[inverse], untraced_x),
            (k20, k50, ke, kb, kp, kt20, kt50, grown, extra, untraced_k, untraced_g),
            (h20, h50, he, hb, hp), target,
            tuple(jnp.linalg.norm(b - op(x)) / jnp.linalg.norm(b) for x in (x20, x50, untraced_x)),
        )

    values = jax.device_get(run(matrix, b, rng.permutation(n), rng.uniform(-1e-15, 1e-15, n)))
    xs, counts, histories, target, residuals = values
    k20, k50, ke, kb, kp, kt20, kt50, grown, extra, ku, gu = map(int, counts)
    h20, h50, he, hb, hp = [
        h[:k + 1] for h, k in zip(histories, (k20, k50, ke, kb, kp), strict=True)
    ]
    x20, x50, xe, xb, xp, xu = xs

    def relative(x, ref):
        return float(np.linalg.norm(x - ref) / (np.linalg.norm(ref) or 1.0))

    sb = {"x": relative(xb, x50), "h": history_distance(h50, hb)}
    sp = {"x": relative(xp, x50), "h": history_distance(h50, hp)}
    x_limit = 10 * max(sb["x"], sp["x"])
    h_limit = max(1e-10, 10 * max(sb["h"], sp["h"]))
    early = h20[-1] <= target
    x_diff = relative(xu, x20 if early else x50)
    h_diff = history_distance(h20 if early else h50, he)
    r20, r50, re = map(float, residuals)
    active = grown == 1 and not bitwise(x20, xu)
    if early:
        agreement = k20 == ku and bitwise(x20, xu) and gu == 0
    else:
        agreement = (
            k50 == ku and x_diff <= x_limit and h_diff <= h_limit
            and (r50 > tol or re <= tol) and active
        )
    return {
        "fixture": kind, "passed": bool(agreement and (k20, k50, ke, grown) == (kt20, kt50, ku, gu)),
        "reference": "D0 cycle" if early else "D1 cycle", "active": active,
        "iterations": {"D0": k20, "D1": k50, "E": ku, "grown": extra},
        "s_b": sb, "s_P": sp, "limits": {"x": x_limit, "history": h_limit},
        "difference": {"x": x_diff, "history": h_diff},
        "true_residual": {"D0": r20, "D1": r50, "E": re},
        "history": {"D0": h20.tolist(), "D1": h50.tolist(), "E": he.tolist()},
    }


def blocked(value):
    return jax.block_until_ready(value)


def peak_bytes():
    return (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use")


def memory_gate(limit):
    peak = peak_bytes()
    if jax.default_backend() == "gpu" and (peak is None or peak > limit):
        raise RuntimeError(f"G-mem failed (peak bytes {peak}, limit {limit:g})")
    return peak


def fit_stats(times):
    low, middle, high = map(float, np.quantile(times, [0.25, 0.5, 0.75]))
    return {"median": middle, "iqr": high - low, "min": float(min(times)), "max": float(max(times))}


def samples(function, args):
    warm = blocked(function(*args))
    times = []
    for _ in range(SAMPLES):
        start = perf_counter()
        blocked(function(*args))
        times.append(perf_counter() - start)
    return fit_stats(times), warm


def first_segment_with_finish(segment, finish, action, residual, zero):
    state, _ = segment(action, residual, 20, 0.0, 20)
    return state, finish(zero, 20, state)


def microbench(problem, limit):
    y = problem.initial_state(42)
    model = problem.model
    fn = nk.create_implicit_residual(model, y, DT0, DT0, "cn")
    guess = st._newton_start(model, y, 0.0, DT0)
    x, unpack = ravel_pytree(guess)
    context = nk.PrecondContext(grid=model.grid, dt=DT0 / 2.0, params=model.params)

    def residual(x):
        return ravel_pytree(fn(unpack(x)))[0]

    def inverse(v):
        return ravel_pytree(problem.preconditioner.apply(unpack(v), context))[0]

    def left(v):
        return inverse(jax.jvp(residual, (x,), (v,))[1])

    r = inverse(-residual(x))
    zero = jnp.zeros_like(r)
    metrics = {}
    for m in (20, 50):
        def cycle(r, zero, m=m):
            return nk._gmres_cycle(left, r, zero, m, 0.0)

        stats, (_, used) = samples(jax.jit(cycle), (r, zero))
        metrics[f"c{m}"] = per_iteration(stats, used, m)

    segment, finish = cycle_kernels(False)

    @jax.jit
    def first(r, zero):
        return first_segment_with_finish(segment, finish, left, r, zero)

    @jax.jit
    def grown(r, zero, state):
        result, _ = extend_cycle(segment, left, r, state, None, 20, 50, 0.0, 50)
        return finish(zero, 50, result)

    stats, (state, (_, used)) = samples(first, (r, zero))
    metrics["cE_first"] = per_iteration(stats, used, 20)
    stats, (_, used) = samples(grown, (r, zero, state))
    metrics["cE_grown"] = per_iteration(stats, used - state[-1], 30)
    metrics["c_res"], _ = samples(jax.jit(residual), (x,))
    return {"metrics": metrics, "samples": SAMPLES, "peak_bytes": memory_gate(limit)}


def per_iteration(stats, used, expected):
    if int(used) != expected:
        raise RuntimeError(f"Forced microbenchmark ran {int(used)} iterations, expected {expected}")
    return {key: value / expected for key, value in stats.items()}


def utc():
    return datetime.now(timezone.utc).isoformat()


def cpu_model():
    proc = Path("/proc/cpuinfo")
    if proc.is_file():
        for line in proc.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or None


def provenance(cpu_counts=None):
    device = jax.devices()[0]
    memory = device.memory_stats() or {}
    settings = {
        key: value if re.fullmatch(r"[a-zA-Z0-9._+-]+", value) else "<redacted>"
        for key, value in os.environ.items() if key.startswith("XLA_PYTHON_CLIENT_")
    }
    return {
        "base": BASE,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": sha(Path(__file__)),
        "protocol_sha256": sha(PROTOCOL),
        "cpu_counts_sha256": sha(cpu_counts) if cpu_counts is not None else None,
        "core_sha256": {module.__name__: sha(module.__file__) for module in CORE_PINS},
        "versions": {"python": platform.python_version()} | {
            name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")
        },
        "backend": jax.default_backend(), "x64": jax.config.jax_enable_x64,
        "device": device.device_kind if jax.default_backend() == "gpu" else cpu_model(),
        "device_bytes_limit": memory.get("bytes_limit"), "allocator_settings": settings,
    }


def dump(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def journal(work, phase):
    path = work / f"{phase}.jsonl"
    if not path.exists():
        return {}
    raw = path.read_bytes()
    # Removal of a partial tail prevents the next append joining it.
    if raw and not raw.endswith(b"\n"):
        intact, _, tail = raw.rpartition(b"\n")
        try:
            json.loads(tail)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raw = intact + b"\n" if intact else b""
        else:
            raw += b"\n"
        path.write_bytes(raw)
    values = {}
    for line in raw.splitlines():
        row = json.loads(line)
        if row["id"] in values:
            raise RuntimeError(f"Duplicate {phase} record {row['id']}")
        values[row["id"]] = row
    return values


def append(work, phase, row):
    work.mkdir(parents=True, exist_ok=True)
    with (work / f"{phase}.jsonl").open("a") as out:
        out.write(json.dumps(row | {"utc": utc()}, allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


def row_for_result(problem, arm, seed, final, y, result, totals):
    row = {
        "configuration": problem.config.id, "index": problem.config.index,
        "size": problem.n, "arm": arm, "seed": seed,
        "initial_sha256": state_digest(y), "endpoint_sha256": state_digest(result.y_final),
        "accepted": int(result.n_accepted), "rejected": int(result.n_rejected),
        "status": STATUS_NAMES[int(result.status)], "t_final": float(result.t_final),
        "t_end": final, "counts": dict(zip(WORK, map(int, totals), strict=True)),
    }
    if not complete(row):
        row["incomplete_reason"] = (
            row["status"] if row["status"] != "SUCCESS" else "Final time differs from t_end"
        )
    return row


def complete(row):
    return row["status"] == "SUCCESS" and row["t_final"] == row["t_end"]


def count_units(args):
    env = provenance()
    if env["backend"] != "cpu":
        raise RuntimeError("The prediction input uses the CPU backend")
    rows = []
    for config in args.config:
        problem = Problem(CONFIGS[config], args.size_override)
        final = args.t_end_override if args.t_end_override is not None else problem.final
        y = problem.initial_state(args.seed)
        for arm in args.arms:
            result, totals = blocked(problem.driver(arm)(y, 0.0, final, DT0))
            rows.append(row_for_result(problem, arm, args.seed, final, y, result, totals))
        jax.clear_caches()
    dump(args.output, {
        "schema": 1, "rehearsal": bool(args.size_override or args.t_end_override),
        "provenance": env, "records": rows,
    })
    return all(map(complete, rows))


def shuffled(arms, config, seed):
    arms = list(arms)
    random.Random(20261218 + 100 * config.index + seed).shuffle(arms)
    return arms


def planned_seeds(config, seeds, fallback):
    return seeds[:3] if fallback >= 4 or (config.n == 128 and fallback >= 3) else seeds


def units(configs, seeds, fallback):
    records = []
    for config in configs:
        active = planned_seeds(config, seeds, fallback)
        if fallback >= 5:
            active = active[:1]
        for seed in active:
            arms = ARMS if config.control or (
                seed == 42 and not (config.n == 128 and fallback >= 2)
            ) else ARMS[1:]
            records.extend(unit(config, seed, arm, 0) for arm in shuffled(arms, config, seed))
        if fallback >= 5:
            continue
        if config.control:
            repeats = 4
        else:
            repeats = 2 if config.n == 64 and fallback == 0 else 0
        if config.control or repeats:
            arms = ARMS if config.control else ARMS[1:]
            for repeat in range(1, repeats + 1):
                records.extend(unit(config, 42, arm, repeat) for arm in shuffled(arms, config, 42))
    controls = {config.index for config in configs if config.control}
    return sorted(records, key=lambda row: (
        row["repeat"] != 0, row["seed"], row["index"] not in controls, row["index"], row["repeat"],
    ))


def unit(config, seed, arm, repeat):
    return {
        "id": f"{config.index}:{seed}:{arm}:{repeat}", "index": config.index,
        "seed": seed, "arm": arm, "repeat": repeat,
    }


FALLBACKS = (
    "Drop Schnakenberg timing-noise repeats",
    "Drop D0 at 128²",
    "Use at most three seeds at 128²",
    "Use at most three seeds everywhere",
    "Stop after the seed-42 block",
)


def budget_plan(configs, seeds, cost, budget_seconds):
    changes = []
    for stage in range(len(FALLBACKS) + 1):
        records = units(configs, seeds, stage)
        total = sum(cost[str(row["index"])][row["arm"]] for row in records)
        if stage:
            changes.append({"action": FALLBACKS[stage - 1], "projected_seconds": total})
        if total <= budget_seconds or stage == len(FALLBACKS):
            return {
                "configurations": [
                    asdict(c) | {"id": c.id, "hypothesis_seeds": planned_seeds(c, seeds, stage)}
                    for c in configs
                ],
                "units": records, "projected_seconds": total, "fallback": changes,
                "budget_seconds": budget_seconds, "seed42_only": stage == len(FALLBACKS),
            }


def predicted_time(arm, counts, metrics):
    grown = counts["grown_iterations"]
    first = {"D0": "c20", "D1": "c50", "E": "cE_first"}[arm]
    return (
        (counts["lin_iters"] - grown) * metrics[first]["median"]
        + grown * metrics["cE_grown"]["median"]
        + counts["residual_evaluations"] * metrics["c_res"]["median"]
    )


def predictions(configs, prices, input_doc, *, rehearsal, size, horizon):
    if input_doc["rehearsal"] != rehearsal:
        raise ValueError("Counts-file rehearsal flag does not match the run")
    counts = {(r["index"], r["arm"]): r for r in input_doc["records"] if r["seed"] == 42}
    cost, ratios = {}, {}
    for config in configs:
        metrics = prices[problem_key(config)]["metrics"]
        totals = cost[str(config.index)] = {}
        for arm in ARMS:
            row = counts[(config.index, arm)]
            if not complete(row) or row["size"] != (size or config.n) or (
                horizon is not None and row["t_end"] != horizon
            ):
                raise ValueError(f"Unusable prediction counts for {config.id}, {arm}")
            totals[arm] = predicted_time(arm, row["counts"], metrics)
        ratios[str(config.index)] = {
            "D1/D0": totals["D1"] / totals["D0"],
            ("E/D0" if config.control else "E/D1"): totals["E"] / totals["D0" if config.control else "D1"],
        }
    return cost, ratios


def problem_key(config):
    return f"{config.system}:{config.n}"


def checked_seal(work, identity):
    path, seal_path = work / "predictions.json", work / "seal.json"
    if not path.exists() and not seal_path.exists():
        if any(journal(work, phase) for phase in ("trajectories", "noise")):
            raise RuntimeError("Timed rows exist without a seal")
        return None
    sealed = read(path)
    if sealed["identity"] != identity:
        raise RuntimeError("Existing plan does not match this run or the counts-file hash")
    if not seal_path.exists() and not any(journal(work, p) for p in ("trajectories", "noise")):
        # A crash can land between the two atomic writes. Keep the existing prediction.
        dump(seal_path, {"sha256": sha(path), "sealed_utc": sealed["sealed_utc"]})
    seal = read(seal_path)
    if sha(path) != seal["sha256"] or seal["sealed_utc"] != sealed["sealed_utc"]:
        raise RuntimeError("The prediction seal does not match predictions.json")
    for phase in ("trajectories", "noise"):
        if any(r["utc"] <= seal["sealed_utc"] for r in journal(work, phase).values()):
            raise RuntimeError("A timed record predates sealing")
    return sealed


def write_seal(work, identity, plan, cost, ratios, elapsed):
    doc = {
        "identity": identity, "plan": plan, "predicted_seconds": cost,
        "predicted_ratios_seed42": ratios, "sealed_utc": utc(), "phase_seconds": elapsed,
    }
    dump(work / "predictions.json", doc)
    dump(work / "seal.json", {"sha256": sha(work / "predictions.json"), "sealed_utc": doc["sealed_utc"]})
    return doc


def one_micro_phase(work, configs, args, phase):
    done = journal(work, phase)
    for config in configs:
        key = problem_key(config)
        if key in done:
            continue
        started = perf_counter()
        values = microbench(Problem(config, args.size_override), args.memory_budget_gb * 1e9)
        row = {"id": key, "phase_seconds": perf_counter() - started} | values
        append(work, phase, row)
        done[key] = row
        jax.clear_caches()
    return done


def trajectory_worker(args):
    work = args.work_dir
    sealed = read(work / "predictions.json")
    checked_seal(work, sealed["identity"])
    config = CONFIGS[args.index]
    identity = sealed["identity"]
    problem = Problem(config, identity["size_override"])
    final = identity["t_end_override"] or problem.final
    units_by_id = {r["id"]: r for r in sealed["plan"]["units"] if r["index"] == config.index}
    exe = {}
    states = {}

    def run_batch(ids):
        for key in ids:
            if perf_counter() >= args.deadline:
                return
            row = units_by_id[key]
            arm, seed = row["arm"], row["seed"]
            if seed not in states:
                states[seed] = blocked(problem.initial_state(seed))
            y = states[seed]
            compile_seconds = None
            if arm not in exe:
                fn = problem.driver(arm)
                start = perf_counter()
                exe[arm] = fn.lower(y, 0.0, WARM_HORIZON, DT0).compile()
                compile_seconds = perf_counter() - start
                blocked(exe[arm](y, 0.0, WARM_HORIZON, DT0))
            start = perf_counter()
            result, work_counts = blocked(exe[arm](y, 0.0, final, DT0))
            seconds = perf_counter() - start
            peak = memory_gate(identity["memory_budget_gb"] * 1e9)
            record = row | row_for_result(problem, arm, seed, final, y, result, work_counts) | {
                "seconds": seconds, "compilation_seconds": compile_seconds, "peak_bytes": peak,
            }
            append(work, "noise" if row["repeat"] else "trajectories", record)

    return run_batch


def trajectories_child(args):
    run_batch = trajectory_worker(args)
    for line in sys.stdin:
        run_batch(json.loads(line))
        print("completed", flush=True)
    return 0


def report_ratio(value):
    """Keep the extended-real failure value portable in JSON and CSV."""
    return "Infinity" if value == math.inf else value


def bootstrap(ratios):
    if not ratios:
        return None
    rng = np.random.default_rng(20261116)
    logs = np.log(ratios)
    means = np.mean(rng.choice(logs, size=(2000, len(logs))), axis=1)
    if np.isposinf(means).any():
        # Linear percentiles on the extended reals. Crossing into the
        # infinite tail has an infinite percentile, including at a tie.
        ordered = np.sort(means)
        limits = []
        for percentile in (0.025, 0.975):
            position = percentile * (len(ordered) - 1)
            lo, hi = math.floor(position), math.ceil(position)
            limits.append(
                math.inf if np.isposinf(ordered[hi]) else
                float(ordered[lo] + (position - lo) * (ordered[hi] - ordered[lo]))
            )
        return {
            "geometric_mean": "Infinity",
            "bootstrap_95": [report_ratio(math.exp(value)) for value in limits],
        }
    return {
        "geometric_mean": float(np.exp(logs.mean())),
        "bootstrap_95": np.exp(np.quantile(means, [0.025, 0.975])).tolist(),
    }


def paired_work(a, b):
    if a is None or b is None:
        return {"counts_identical": None, "count_difference_signs": None,
                "time_per_krylov_iteration_ratio": None}
    counts_a, counts_b = a["counts"], b["counts"]
    n_a, n_b = counts_a["lin_iters"], counts_b["lin_iters"]
    comparable = (*[k for k in WORK if not k.startswith("grown")], "accepted", "rejected")
    deltas = {k: int(np.sign((a | counts_a)[k] - (b | counts_b)[k])) for k in comparable}
    ratio = (a["seconds"] / n_a) / (b["seconds"] / n_b) if n_a and n_b else None
    return {"counts_identical": not any(deltas.values()), "count_difference_signs": deltas,
            "time_per_krylov_iteration_ratio": ratio}


def comparisons(plan, trajectory):
    by_key = {(r["index"], r["seed"], r["arm"]): r for r in trajectory}
    ratios, hypotheses = [], []
    for item in plan["configurations"]:
        idx = item["index"]
        config = CONFIGS[idx]
        tests = (("D1", "D0", None), ("E", "D0", "HG1")) if config.control else (
            ("D1", "D0", "HG0"), ("E", "D1", "HG2"),
        )
        for arm, ref, name in tests:
            planned = [r for r in plan["units"] if r["index"] == idx and r["arm"] == ref and not r["repeat"]]
            ref_seeds = sorted(r["seed"] for r in planned)
            if not ref_seeds:
                continue
            deciding_values, wall_times = [], []
            identical_pairs = 0
            for seed in ref_seeds:
                a, b = by_key.get((idx, seed, arm)), by_key.get((idx, seed, ref))
                row = {
                    "index": idx, "configuration": config.id, "seed": seed, "ratio": f"{arm}/{ref}",
                    "trial_status": a["status"] if a else None, "reference_status": b["status"] if b else None,
                } | paired_work(a, b)
                if not a or not b or not complete(a) or not complete(b):
                    trial_failed = a is not None and b is not None and complete(b) and name in ("HG1", "HG2")
                    if trial_failed:
                        deciding_values.append(math.inf)
                        explanation = a.get("incomplete_reason", a["status"])
                    elif b is None:
                        explanation = "Reference not run"
                    elif not complete(b):
                        explanation = "Reference incomplete"
                    elif a is None:
                        explanation = "Trial not run"
                    else:
                        explanation = "Trial incomplete"
                    ratios.append(row | {
                        "value": None,
                        "deciding_value": report_ratio(math.inf) if trial_failed else None,
                        "decided_by": "incomplete trial" if trial_failed else None,
                        "incomplete_reason" if trial_failed else "exclusion_reason": explanation,
                    })
                    continue
                ratio = a["seconds"] / b["seconds"]
                deciding_values.append(ratio)
                ratios.append(row | {"value": ratio, "deciding_value": ratio, "decided_by": "wall time"})
                wall_times.append(ratio)
                identical_pairs += row["counts_identical"]
            med = median(deciding_values) if deciding_values else None
            passing = sum(r <= 1.05 for r in deciding_values)
            planned_count = 1 if name == "HG0" else len(item["hypothesis_seeds"])
            required = planned_count - 1
            if name == "HG0":
                status = "not assessable" if not deciding_values else "pass" if deciding_values[0] < 1.0 else "fail"
            elif not deciding_values or len(deciding_values) < required:
                status = "not assessable"
            else:
                status = "pass" if med <= 1.05 and passing >= required else "fail"
            hypothesis = {
                "index": idx, "configuration": config.id, "hypothesis": name,
                "ratio": f"{arm}/{ref}", "complete": len(wall_times), "assessed": len(deciding_values),
                "planned": planned_count,
                "median": report_ratio(med), "passing_pairs": passing if name in ("HG1", "HG2") else None,
                "identical_count_pairs": identical_pairs,
                "status": status if name else "descriptive", "over_seeds": bootstrap(deciding_values),
            }
            if name == "HG2":
                hypothesis.update(
                    wall_time_median=median(wall_times) if wall_times else None,
                    wall_time_over_seeds=bootstrap(wall_times),
                    diverged_pairs=len(wall_times) - identical_pairs,
                )
            hypotheses.append(hypothesis)
    return ratios, hypotheses


def decision(rows, rehearsal, gates):
    if rehearsal or not all(gates[g] for g in ("G-env", "G-agree", "G-mem")):
        return {"outcome": "rehearsal" if rehearsal else "gates incomplete", "gpu_caveat": None}
    controls = [r for r in rows if r["hypothesis"] is None]
    tested = [r for r in rows if r["hypothesis"] in ("HG1", "HG2")]
    if controls and all(r["median"] is not None and r["median"] <= 1.10 for r in controls):
        outcome = "E is unneeded on the GPU"
    elif any(r["status"] == "fail" for r in tested):
        outcome = "The per-model setting only"
    elif tested and all(r["status"] == "pass" for r in tested) and any(
        r["median"] is not None and r["median"] > 1.10 for r in controls
    ):
        outcome = "E is worth offering"
    else:
        outcome = "not assessable"
    return {"outcome": outcome, "gpu_caveat": any(r["hypothesis"] == "HG0" and r["status"] == "fail" for r in rows)}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        if fields:
            writer.writeheader()
        writer.writerows({
            key: json.dumps(val, sort_keys=True) if isinstance(val, (dict, list)) else val
            for key, val in row.items()
        } for row in rows)


def summary(work, sealed, input_doc, elapsed):
    identity = sealed["identity"]
    plan = sealed["plan"]
    scans = {phase: journal(work, phase) for phase in ("trajectories", "noise")}
    records = [row for scan in scans.values() for row in scan.values()]
    costs = sealed["predicted_seconds"]
    prices = journal(work, "microbench")
    observed, noise = [], []
    matched_ratios = {}
    for row in records:
        index, arm = row["index"], row["arm"]
        metrics = prices[problem_key(CONFIGS[index])]["metrics"]
        matched = predicted_time(arm, row["counts"], metrics)
        ratio = row["seconds"] / matched if matched > 0 else None
        if ratio is not None:
            matched_ratios.setdefault((index, arm), []).append(ratio)
        observed.append(row | {
            "predicted_seconds": costs[str(index)][arm],
            "count_matched_seconds": matched,
            "measured_over_count_matched": ratio,
        })
    price_model = [
        {"index": index, "arm": arm, "median_measured_over_count_matched": median(values)}
        for (index, arm), values in sorted(matched_ratios.items())
    ]
    for index, arm in product((x["index"] for x in plan["configurations"]), ARMS):
        samples42 = [r for r in records if r["index"] == index and r["arm"] == arm and r["seed"] == 42 and complete(r)]
        if samples42:
            noise.append({
                "index": index, "arm": arm, "repeats": len(samples42),
                **fit_stats([r["seconds"] for r in samples42]),
                "endpoint_hashes": sorted({r["endpoint_sha256"] for r in samples42}),
            })
    try:
        by_count = {(r["index"], r["arm"]): r for r in input_doc["records"] if r["seed"] == 42}
        cpu_comparisons = []
        for row in scans["trajectories"].values():
            if row["seed"] != 42:
                continue
            index, arm = row["index"], row["arm"]
            cpu = by_count[(index, arm)]
            cpu_comparisons.append({
                "index": index, "arm": arm, "cpu": cpu,
                "run": {
                    key: row[key]
                    for key in ("accepted", "rejected", "counts", "endpoint_sha256", "initial_sha256")
                },
                "initial_matches": row["initial_sha256"] == cpu["initial_sha256"],
            })
    except KeyError as error:
        raise ValueError("A planned seed-42 trajectory lacks its CPU counterpart") from error
    micro = {"microbench": list(prices.values()), "microbench-after": list(journal(work, "microbench-after").values())}
    for rows in micro.values():
        for row in rows:
            row["c50_over_c20"] = row["metrics"]["c50"]["median"] / row["metrics"]["c20"]["median"]
    ratios, hypotheses = comparisons(plan, scans["trajectories"].values())
    memory_values = [r["peak_bytes"] for r in records + micro["microbench"] + micro["microbench-after"]]
    agree = journal(work, "agree")["fixtures"]
    memory_values.append(agree["peak_bytes"])
    gates = {
        "G-env": journal(work, "env")["device"]["passed"],
        "G-agree": agree["passed"],
        "G-mem": bool(memory_values) and all(
            n is not None and n <= identity["memory_budget_gb"] * 1e9 for n in memory_values
        ),
        "G-complete": len(records) == len(plan["units"]) and all(map(complete, records)),
    }
    prediction_rows = [
        {"index": int(idx), "arm": arm, "seconds": seconds}
        for idx, arms in costs.items() for arm, seconds in arms.items()
    ] + [
        {"index": int(idx), "ratio": ratio, "predicted_ratio": value}
        for idx, ratios in sealed["predicted_ratios_seed42"].items() for ratio, value in ratios.items()
    ]
    results = {
        "provenance": identity["provenance"], "rehearsal": identity["rehearsal"],
        "plan": plan, "seal": read(work / "seal.json"), "settings": identity,
        "phase_seconds": elapsed, "gates": gates, "agreement": agree,
        "trajectories": observed, "ratios": ratios, "hypotheses": hypotheses,
        "microbenchmarks": micro, "seed42_cpu_count_comparison": cpu_comparisons,
        "predictions": prediction_rows, "price_model": price_model,
        "timing_noise": noise, "decision": decision(hypotheses, identity["rehearsal"], gates),
    }
    final = work / "final"
    final.mkdir(exist_ok=True)
    output = {
        "trajectories": observed, "ratios": ratios, "hypotheses": hypotheses,
        "microbenchmarks": [r | {"phase": p} for p, rows in micro.items() for r in rows],
        "predictions": prediction_rows,
        "gates": [{"gate": k, "passed": v} for k, v in gates.items()],
    }
    for name, rows in output.items():
        write_csv(final / f"{name}.csv", rows)
    files = [final / "gmres_basis_growth_gpu.json", *(final / f"{name}.csv" for name in output)]
    return results, files


@contextmanager
def launch_child(work, index, deadline):
    with subprocess.Popen([
        sys.executable, "-m", "benchmarks.gmres_basis_growth_gpu", "child",
        "--work-dir", str(work), "--index", str(index), "--deadline", str(deadline),
    ], cwd=ROOT, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        def run_batch(ids):
            child.stdin.write(json.dumps(ids) + "\n")
            child.stdin.flush()
            if child.stdout.readline() != "completed\n":
                raise RuntimeError(f"Trajectory worker {index} stopped before finishing its batch")

        try:
            yield run_batch
        except BaseException:
            if child.poll() is None:
                child.terminate()
            raise
        finally:
            child.stdin.close()
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, child.args)


def run_trajectory_batches(work, plan, deadline):
    done = set(journal(work, "trajectories")) | set(journal(work, "noise"))
    pending = (r for r in plan["units"] if r["id"] not in done)
    with ExitStack() as stack:
        workers = {}
        for index, batch in groupby(pending, key=lambda row: row["index"]):
            if perf_counter() >= deadline:
                break
            if index not in workers:
                workers[index] = stack.enter_context(launch_child(work, index, deadline))
            workers[index]([row["id"] for row in batch])


def copy_results(files, destination):
    final = files[0].parent
    try:
        destination.mkdir(parents=True)
    except FileExistsError:
        manifest = destination / "SHA256SUMS"
        if manifest.is_file() and manifest.read_bytes() == (final / "SHA256SUMS").read_bytes():
            return
        raise FileExistsError(
            f"Different results already exist at {destination}. This run's results are in {final}."
        ) from None
    for path in files:
        shutil.copyfile(path, destination / path.name)


def invocation_hours(args):
    return args.budget_hours if args.max_hours is None else args.max_hours


def run_study(args):
    started = perf_counter()
    max_hours = invocation_hours(args)
    if max_hours < args.budget_hours:
        print(
            "Warning: --max-hours is below --budget-hours. Resume with the same command after the cap.",
            file=sys.stderr, flush=True,
        )
    deadline = started + max_hours * 3600
    work = args.work_dir
    env = provenance(args.cpu_counts)
    rehearsal = env["backend"] != "gpu"
    if rehearsal and not args.allow_cpu:
        raise RuntimeError("G-env requires a GPU. Use --allow-cpu only for a rehearsal")
    if not rehearsal and not env["x64"]:
        raise RuntimeError("G-env requires x64")
    if not rehearsal and (args.size_override or args.t_end_override or args.config != list(range(10))):
        raise ValueError("Configuration and horizon overrides are for CPU rehearsal only")
    identity = {
        "provenance": env, "rehearsal": rehearsal, "seeds": args.seeds, "configs": args.config,
        "size_override": args.size_override, "t_end_override": args.t_end_override,
        "budget_hours": args.budget_hours, "memory_budget_gb": args.memory_budget_gb,
    }
    configs = tuple(CONFIGS[i] for i in args.config)
    input_doc = read(args.cpu_counts)
    if not rehearsal and input_doc.get("layout", "per-arm") != "same-runner":
        raise ValueError(
            "GPU predictions require --cpu-counts with layout same-runner. "
            "Per-arm counts can mix runner-dependent trajectories in the arm ratios."
        )
    seal = checked_seal(work, identity)
    if journal(work, "env"):
        if journal(work, "env")["device"]["identity"] != identity:
            raise RuntimeError("Work directory belongs to a different study invocation")
    else:
        append(work, "env", {
            "id": "device", "passed": not rehearsal and env["x64"], "identity": identity,
            "phase_seconds": perf_counter() - started,
        })
    if not journal(work, "agree"):
        start = perf_counter()
        fixtures = [agreement_fixture(kind) for kind in ("short", "real", "complex")]
        agree = all(r["passed"] for r in fixtures) and any(r["active"] for r in fixtures)
        append(work, "agree", {
            "id": "fixtures", "passed": agree, "fixtures": fixtures,
            "peak_bytes": memory_gate(args.memory_budget_gb * 1e9), "phase_seconds": perf_counter() - start,
        })
    if not journal(work, "agree")["fixtures"]["passed"]:
        raise RuntimeError("G-agree failed. See agree.jsonl")
    if seal is None:
        prices = one_micro_phase(work, configs, args, "microbench")
        start = perf_counter()
        cost, ratios = predictions(
            configs, prices, input_doc, rehearsal=rehearsal, size=args.size_override, horizon=args.t_end_override
        )
        plan = budget_plan(configs, args.seeds, cost, args.budget_hours * 3600)
        seal = write_seal(work, identity, plan, cost, ratios, perf_counter() - start)
    plan = seal["plan"]
    dump(work / "plan.json", plan)
    print(
        f"Sealed {len(plan['units'])} units, projected {plan['projected_seconds'] / 3600:.4g} hours",
        flush=True,
    )
    if plan["seed42_only"]:
        first_stage = plan["fallback"][0]["projected_seconds"]
        print(f"Seed 42 only. Plan after first fallback needs {first_stage / 3600:.4g} hours", flush=True)
    jax.clear_caches()
    run_trajectory_batches(work, plan, deadline)
    remaining = len(plan["units"]) - len(journal(work, "trajectories")) - len(journal(work, "noise"))
    if remaining:
        print(f"Invocation cap reached. {remaining} checkpoint units remain", flush=True)
        return 0
    one_micro_phase(work, configs, args, "microbench-after")
    elapsed = {
        phase: sum(r["phase_seconds"] for r in journal(work, phase).values())
        for phase in ("env", "agree", "microbench", "microbench-after")
    }
    elapsed["predict"] = seal["phase_seconds"]
    for phase in ("trajectories", "noise"):
        rows = journal(work, phase).values()
        elapsed[phase] = sum(r["seconds"] for r in rows)
    start = perf_counter()
    result, files = summary(work, seal, input_doc, elapsed)
    elapsed["summary"] = perf_counter() - start
    result["phase_seconds"] = elapsed
    final = work / "final"
    dump(final / "gmres_basis_growth_gpu.json", result)
    checksums = final / "SHA256SUMS"
    checksums.write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(files)))
    files.append(checksums)
    if not rehearsal:
        name = re.sub(r"[^a-z0-9]+", "-", env["device"].lower()).strip("-")
        copy_results(files, OUTPUT / name)
    print(f"Finished {len(plan['units'])} units", flush=True)
    return 0


def aggregate_counts(args):
    """Assemble the workflow's in-run matrix artifacts in index and arm order."""
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"Counts output already exists: {args.output}")
    same_runner = args.layout == "same-runner"
    pattern = r"Counts (\d+)" if same_runner else r"Counts (\d+) (D0|D1|E)"
    jobs = read(args.job_status)
    conclusions = {
        (int(m[1]), None if same_runner else m[2]): row["conclusion"]
        for page in jobs for row in page["jobs"]
        if (m := re.fullmatch(pattern, row["name"]))
    }
    rows, failures, environments = [], [], {}
    runners = {}
    for config, arm in product(CONFIGS, ARMS):
        key = (config.index, arm)
        file = args.artifacts / f"counts-{config.index}-{arm}.json"
        status = conclusions.get((config.index, None if same_runner else arm), "missing")
        if file.exists():
            doc = read(file)
            if doc["rehearsal"] or doc["provenance"]["commit"] != args.commit:
                raise ValueError(f"Unmatched hosted output {file.name}")
            row, = doc["records"]
            if (row["index"], row["arm"], row["seed"]) != (*key, 42):
                raise ValueError(f"Unexpected job payload {file.name}")
            if same_runner:
                model, isa = row.get("runner_cpu_model"), row.get("runner_isa")
                if not model or not isinstance(isa, list):
                    raise ValueError(f"Missing runner CPU model or ISA in {file.name}")
                runner = (model, tuple(sorted(isa)))
                if runners.setdefault(config.index, runner) != runner:
                    raise ValueError(f"Runner CPU model or ISA mismatch at index {config.index}, arm {arm}")
            rows.append(row)
            environments[f"{config.index}:{arm}"] = doc["provenance"]
            if complete(row) and status == "success":
                continue
        failures.append({"index": config.index, "arm": arm, "conclusion": status, "returned": file.exists()})
    result = {
        "schema": 1, "rehearsal": False, "records": rows, "failures": failures,
        "workflow_run": args.run_link, "source_commit": args.commit, "environments": environments,
    }
    if same_runner:
        result["layout"] = args.layout
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        output.write(payload)
    print(f"Collected {len(rows)} of 30 results, {len(failures)} unsuccessful arms")


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "plan", "count", "child", "aggregate"), nargs="?", default="run")
    cli.add_argument("--max-hours", type=float, help="Hours per invocation (defaults to --budget-hours).")
    cli.add_argument("--budget-hours", type=float, default=20.0)
    cli.add_argument("--memory-budget-gb", type=float, default=MEMORY_GB)
    cli.add_argument("--allow-cpu", action="store_true")
    cli.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    cli.add_argument("--work-dir", type=Path)
    cli.add_argument("--cpu-counts", type=Path, default=OUTPUT / "cpu_seed42_counts_same_runner_v1_3_2.json")
    cli.add_argument("--size-override", type=int)
    cli.add_argument("--t-end-override", type=float)
    cli.add_argument("--config", type=int, nargs="+", choices=range(10), default=list(range(10)))
    cli.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--index", type=int, choices=range(10))
    cli.add_argument("--deadline", type=float)
    cli.add_argument("--artifacts", type=Path)
    cli.add_argument("--job-status", type=Path)
    cli.add_argument("--commit")
    cli.add_argument("--run-link")
    cli.add_argument("--layout", choices=("per-arm", "same-runner"), default="per-arm")
    return cli


def stop_on_signal(_signum, _frame):
    raise KeyboardInterrupt


def main():
    cli = parser()
    args = cli.parse_args()
    if args.mode == "plan":
        print(json.dumps([asdict(CONFIGS[i]) | {"id": CONFIGS[i].id} for i in args.config], indent=2))
        return 0
    if args.mode == "aggregate":
        aggregate_counts(args)
        return 0
    if args.mode == "count" and args.output is None:
        cli.error("count requires --output")
    if args.mode in ("run", "child") and args.work_dir is None:
        cli.error("run requires --work-dir")
    if args.mode == "run":
        if args.seeds != list(range(42, 42 + len(args.seeds))) or not set(args.seeds) <= set(SEEDS):
            cli.error("--seeds must be a prefix of 42 43 44 45 46")
        if not all(math.isfinite(x) and x > 0
                   for x in (invocation_hours(args), args.budget_hours, args.memory_budget_gb)):
            cli.error("Time and memory budgets must be finite and positive")
        if args.memory_budget_gb > MEMORY_GB:
            cli.error("The device-memory budget cannot exceed 4.5 GB")
        args.work_dir = args.work_dir.resolve()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    jax.config.update("jax_enable_x64", True)
    signal.signal(signal.SIGTERM, stop_on_signal)
    try:
        if args.mode == "count":
            return 0 if count_units(args) else 1
        if args.mode == "child":
            return trajectories_child(args)
        return run_study(args)
    except KeyboardInterrupt:
        print("Interrupted. Completed units remain in the work directory.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
