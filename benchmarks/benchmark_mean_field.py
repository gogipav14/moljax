"""Measure FFT and mean-field preconditioning on stiff periodic Schnakenberg.

Both arms call adaptive_integrate with the same model, initial state, method,
tolerances, first step and horizon. They choose their own steps. The FFT
arm uses --fft-budget as both the restart size and the iteration budget
(default 150). The mean-field arm uses restart 50 and a budget of 50.
RHS products are counted in one run per arm; timing and endpoint comparisons
use separate, callback-free runs after one warm-up per arm. The times measure
integration, including preconditioner setup, with compilation excluded.

Run, for example:
    python -m benchmarks.benchmark_mean_field results --seed 43 --method cn
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from moljax.core import Grid2D, IntegratorType, PIDParams
from moljax.core import stepping as st
from moljax.core.model import MOLModel, create_schnakenberg_periodic_fft
from moljax.core.newton_krylov import NKParams
from moljax.core.preconditioners import create_fft_preconditioner
from moljax.experimental.mean_field import create_mean_field_preconditioner

FIELDS = ("u", "v")
DIFFUSIVITIES = {"u": "Du", "v": "Dv"}


@dataclass(frozen=True)
class Problem:
    model: MOLModel
    fft_cache: object
    y0: dict

    def preconditioner(self, arm):
        if arm == "FFT":
            return create_fft_preconditioner(DIFFUSIVITIES, self.fft_cache)
        if arm == "mean-field":
            return create_mean_field_preconditioner(self.model, self.fft_cache, DIFFUSIVITIES)
        raise ValueError(f"Unknown preconditioner: {arm}")


def schnakenberg(size, seed):
    grid = Grid2D.uniform(size, size, 0.0, 1.0, 0.0, 1.0)
    model, cache, _ = create_schnakenberg_periodic_fft(grid)
    rng = np.random.RandomState(seed)
    y0 = {name: jnp.pad(jnp.asarray(base + 0.01 * rng.randn(size, size)), grid.n_ghost)
          for name, base in zip(FIELDS, (1.0, 0.9), strict=True)}
    return Problem(model, cache, model.apply_bcs(y0, 0.0))


def interior(state, grid):
    return {name: np.asarray(value[grid.interior_slice]) for name, value in state.items()}


def relative_inf(value, reference):
    error = float(np.max(np.abs(value - reference)))
    scale = float(np.max(np.abs(reference)))
    return error / scale if scale else (0.0 if error == 0 else None)


def phase_peak(target, candidate):
    spectrum = np.fft.fft2(target - target.mean()) * np.fft.fft2(candidate - candidate.mean()).conj()
    magnitude = np.abs(spectrum)
    supported = magnitude > np.finfo(float).eps * magnitude.max()
    phase = np.divide(spectrum, magnitude, out=np.zeros_like(spectrum), where=supported)
    peak = np.unravel_index(np.argmax(np.fft.ifft2(phase).real), target.shape)
    shape = np.asarray(target.shape)
    return (np.asarray(peak) + shape // 2) % shape - shape // 2


def distance(target, candidate):
    """Use one periodic translation for both fields, as in PC-M5."""
    x = np.stack([np.asarray(target[name], dtype=float) for name in FIELDS])
    y = np.stack([np.asarray(candidate[name], dtype=float) for name in FIELDS])
    raw = {name: relative_inf(y[i], x[i]) for i, name in enumerate(FIELDS)}
    if np.array_equal(x, y):
        return dict(raw=raw, aligned=raw.copy(), shift=[0.0, 0.0])
    shape = np.asarray(x.shape[-2:])
    frequencies = -2j * np.pi * np.stack(np.meshgrid(
        np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), indexing="ij",
    ))
    spectrum = np.fft.fft2(y, axes=(-2, -1))

    def translated_spectrum(shift):
        return spectrum * np.exp(np.einsum("i,ijk->jk", shift, frequencies))

    def residual(shift):
        return (np.fft.ifft2(translated_spectrum(shift), axes=(-2, -1)).real - x).ravel()

    def jacobian(shift):
        derivatives = frequencies[:, None] * translated_spectrum(shift)
        return np.fft.ifft2(derivatives, axes=(-2, -1)).real.reshape(2, -1).T

    start = phase_peak(x[0], y[0])
    result = least_squares(residual, start, jac=jacobian, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    if not result.success:
        return dict(raw=raw, aligned=None, shift=None, reason=result.message)
    shift = (result.x + shape / 2) % shape - shape / 2
    translated = np.fft.ifft2(translated_spectrum(shift), axes=(-2, -1)).real
    return dict(raw=raw, aligned={name: relative_inf(translated[i], x[i])
                                  for i, name in enumerate(FIELDS)}, shift=shift.tolist())


def integrate(problem, spec, preconditioner, model=None):
    """Retain the final state and leave the adaptive controller in core."""
    model = problem.model if model is None else model
    rtol = float(spec["rtol"])
    nk = NKParams(restart=spec["restart"], max_krylov_iters=spec.get("max_krylov_iters", 50),
                  newton_tol=spec["newton_tol"])
    return st.adaptive_integrate(
        model, problem.y0, 0.0, spec["horizon"], spec["dt0"],
        method=IntegratorType[spec["method"].upper()], max_steps=2_000_000,
        save_every=2_000_000, pid_params=PIDParams(rtol=rtol, atol=0.01 * rtol),
        nk_params=nk, preconditioner=preconditioner,
    )


def stats(result, horizon):
    accepted, rejected = int(result.n_accepted), int(result.n_rejected)
    return dict(complete=int(result.status) == 0 and float(result.t_final) == horizon,
                status=int(result.status), final_time=float(result.t_final),
                accepted=accepted, rejected=rejected, attempts=accepted + rejected)


def counted(problem, spec, preconditioner):
    """Count ordinary model RHS calls and JVPs separately."""
    counts = Counter(dict(rhs=0, jvps=0, solver_failures=0, error_rejections=0, newton=0, krylov=0))
    model = problem.model

    def bump(key, value):
        counts[key] += int(value)

    @jax.custom_jvp
    def rhs(state, t):
        jax.debug.callback(lambda: bump("rhs", 1), ordered=True)
        return model.rhs(state, t)

    @rhs.defjvp
    def product(primals, tangents):
        jax.debug.callback(lambda: bump("jvps", 1), ordered=True)
        return jax.jvp(model.rhs, primals, tangents)

    class CountedModel(MOLModel):
        def rhs(self, state, time):
            return rhs(state, time)

    def rejection(accepted, converged, error):
        if not bool(accepted):
            bump("solver_failures" if not bool(converged) else "error_rejections", not bool(converged) or error > 1)

    base_propose = st.propose_dt
    base_newton = st.newton_krylov_solve

    def propose(**kwargs):
        jax.debug.callback(rejection, kwargs["accepted"], kwargs["nk_stats"].converged,
                           kwargs["err_ratio"], ordered=True)
        return base_propose(**kwargs)

    def solve(*args, **kwargs):
        value = base_newton(*args, **kwargs)

        def iterations(n, k):
            bump("newton", n)
            bump("krylov", k)

        jax.debug.callback(iterations, value.stats.newton_iters, value.stats.lin_iters, ordered=True)
        return value

    with (patch.object(st, "propose_dt", propose),
          patch.object(st, "newton_krylov_solve", solve)):
        value = jax.block_until_ready(integrate(problem, spec, preconditioner, CountedModel(**vars(model))))
        jax.effects_barrier()
    return stats(value, spec["horizon"]) | dict(counts), value.y_final


def measure(job, output):
    problem = schnakenberg(job["size"], job["seed"])
    arms = ("FFT", "mean-field")
    fft_budget = job.get("fft_budget", 150)
    settings = {"FFT": job | {"restart": fft_budget, "max_krylov_iters": fft_budget},
                "mean-field": job | {"restart": 50, "max_krylov_iters": 50}}
    preconditioners = {arm: problem.preconditioner(arm) for arm in arms}
    data = {arm: {"counted": counted(problem, settings[arm], preconditioners[arm])[0], "trials": []}
            for arm in arms}
    saved = {}
    for arm in arms:
        jax.block_until_ready(integrate(problem, settings[arm], preconditioners[arm]))
    for repeat in range(max(job["repeats"].values())):
        for arm in arms if repeat % 2 == 0 else arms[::-1]:
            if repeat >= job["repeats"][arm]:
                continue
            start = perf_counter()
            result = jax.block_until_ready(integrate(problem, settings[arm], preconditioners[arm]))
            elapsed = perf_counter() - start
            outcome = stats(result, job["horizon"])
            data[arm]["trials"].append(outcome | {"seconds": elapsed})
            if outcome["complete"] and arm not in saved:
                saved[arm] = interior(result.y_final, problem.model.grid)
                residual = interior(problem.model.rhs(result.y_final, result.t_final), problem.model.grid)
                data[arm]["endpoint_rhs_inf"] = {f: float(np.max(np.abs(r))) for f, r in residual.items()}
    for row in data.values():
        seconds = [r["seconds"] for r in row["trials"]]
        row["median_seconds"] = median(seconds)
        row["range_seconds"] = [min(seconds), max(seconds)]
        row["matches_counted_counts"] = all(
            all(r[k] == row["counted"][k] for k in ("accepted", "rejected", "status"))
            for r in row["trials"]
        )
    output.mkdir(parents=True, exist_ok=False)
    if "FFT" in saved:
        np.savez(output / "fft_end.npz", **saved["FFT"])
    end = distance(saved["FFT"], saved["mean-field"]) if len(saved) == 2 else None
    return dict(job=job, arms=data, end_distance=end, versions={
        package: version(package) for package in ("jax", "jaxlib", "numpy", "scipy")
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--method", choices=("cn", "bdf2"), default="cn")
    parser.add_argument("--rtol", default="1e-4")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--fft-budget", type=int, default=150,
                        help="restart and maximum Krylov iterations for the FFT arm")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    if args.fft_budget < 1:
        parser.error("--fft-budget must be at least one")
    jax.config.update("jax_enable_x64", True)
    row = measure(dict(size=args.size, seed=args.seed, method=args.method, rtol=args.rtol,
                       horizon=100, dt0=0.01, restart=50, fft_budget=args.fft_budget, newton_tol=1e-7 if args.size == 128 else 1e-8,
                       repeats={"FFT": args.repeats, "mean-field": args.repeats}), args.output)
    (args.output / "measurement.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
