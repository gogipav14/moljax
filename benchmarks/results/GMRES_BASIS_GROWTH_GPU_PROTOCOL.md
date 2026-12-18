# GMRES basis growth on a GPU: pre-registered protocol (draft v0)

**Status.** Draft v0, 18 Dec 2026. Nothing is sealed yet.
- The script seals its predictions on the device, before the first timed trajectory.
- Until then, every change is listed in the change log with its reason.
- Items marked **[open]** are settled before sealing; the last section lists them.

## Questions
1. **Basis cost per iteration on a GPU.**
   - Core's cycle projects against its whole allocated basis on every Arnoldi iteration. On the laptop CPU, restart 50 therefore slowed the controls by 28–58% across Stages B, D and E (ratios 1.280–1.581, the range in #23). On Pavlov's CPU it slowed Gray–Scott by a factor of 2.30.
   - The question: how much does one Krylov iteration of the restart-50 cycle cost, relative to the restart-20 cycle, on a GPU at 64² and 128²?
2. **Solver E on a GPU, across realizations.** Does basis growth keep:
   - the controls at the default cost; and
   - Schnakenberg at the cost of running without restart?
3. **Schnakenberg's restart-50 gain on a GPU.** Do fewer JVPs (0.12–0.29 of the default on the CPU) still mean less wall time on a GPU?
4. **Descriptive.**
   - Do the GPU counts reproduce the CPU counts?
   - Do microbenchmarks on the device predict the trajectory times?

Counts settle the CPU findings; this study does not re-test them. GPU times are the new evidence.

## CPU evidence this study starts from

**Table A. Hosted CPU counts, seed 42, rtol 1e-4.** Each run had its own runner, and the CPU models differ between runs.

| Configuration | D0 accepted / rejected | D1 accepted / rejected | E accepted / rejected | JVPs D1 / D0 | JVPs E / D1 |
| --- | --- | --- | --- | ---: | ---: |
| Schnakenberg 64² CN | 6,293 / 6,171 | 1,576 / 1,074 | 1,576 / 1,074 | 0.292 | 1.000 |
| Schnakenberg 64² BDF2 | 7,579 / 7,554 | 1,552 / 1,024 | 1,552 / 1,024 | 0.175 | 1.000 |
| Schnakenberg 128² CN | 7,129 / 7,106 | 1,028 / 488 | 1,196 / 681 | 0.122 | 1.184 |
| Schnakenberg 128² BDF2 | 4,931 / 4,729 | 986 / 436 | 987 / 437 | 0.133 | 1.000 |

Source: `pc_m3_stage_b.json`, `/counts` (D0 = B0, D1 = B1), and `pc_m3_stage_e.json`, `/hosted_pairs` (E, with E / D1 taken against D1 of the same pair).
- At Schnakenberg 128² BDF2, the Stage E pair's D1 run gave 987 / 437 and 344,184 JVPs, against Stage B's 986 / 436 and 344,031 on another runner.
- That difference is the cross-host variation the count comparisons must allow for.

**Table B. Laptop CPU wall-time ratios** (medians of 5 runs; Schnakenberg medians of 3 runs, BDF2 1 run).

| Configuration | D1 / D0 | E / D0 | E / D1 |
| --- | ---: | ---: | ---: |
| Gray–Scott 64² CN | 1.461 | 1.026 | — |
| Hopf 64² CN | 1.416 | 0.994 | — |
| Turing 64² CN | 1.575 | 1.033 | — |
| Schnakenberg 64² CN | — | — | 1.213 |
| Schnakenberg 64² BDF2 | — | — | 0.947 |

Source: `pc_m3_stage_e.json`, `/timing`, and `/hypotheses/HE2/by_configuration`.
- The 1.213 is one diverged trajectory: E took 22% more attempts at rounding level and matched D1 per attempt.
- That is why Stage E's HE2 failed, and why this study compares distributions over realizations, not single trajectories.

## Arms
All three arms are built through the same substitution path, so they differ only in the linear solver and NKParams. Files under `moljax/` are unchanged.
- **D0:** core solver, restart 20, max_krylov_iters 50 (core's default; three cycles, 60 iterations at most).
- **D1:** core solver, restart 50, max_krylov_iters 50.
- **E:** solver E, restart 20, max_krylov_iters 50.

**Solver E** replaces core's `_gmres_solve` inside the benchmark process only.
- **First segment.** Each cycle starts with core's Arnoldi iteration on `restart_used + 1` rows. This is classical Gram–Schmidt with one reorthogonalization pass (CGS2), with Givens rotations. The loop body is core's `_gmres_cycle` body, extracted from the source.
- **Growth.** If the segment ends unconverged with budget left, the arrays are copied into `max_krylov_iters + 1` rows, and the same iteration continues without a restart.
- **Rules carried over.** The outer loop and the true-residual convergence test are core's. A solve never exceeds `max_krylov_iters` iterations.
- **Erratum.** The Stage E protocol called core's cycle "modified Gram–Schmidt with one reorthogonalization pass". It is CGS2, as Pavlov's review of #23 established. The Stage E protocol is left unchanged because its SHA-256 is recorded in its results.

## Problems and realizations
**Configurations.** The ids follow Stage B. There, the `_D1` suffix is the plan's diffusion setting, not the arm.
- **Schnakenberg, periodic:**
  - Du 1, Dv 40, a 0.1, b 0.9, γ 1000, L 1, t_end 100;
  - 64² and 128², CN and BDF2, rtol 1e-4.
- **Controls, periodic, CN, rtol 1e-4:**
  - Gray–Scott (Du 2e-5, Dv 1e-5, F 0.035, k 0.065, L 2.5, t_end 10000), Hopf and Turing (the Brusselator regimes);
  - at 64² and 128². **[open]** 128² is new for the controls; drop it if Pavlov prefers.
- **Shared settings:**
  - FFT diffusion preconditioner;
  - PIDParams with atol = rtol·0.01, and dt_max 5.0 for Gray–Scott, 1.0 otherwise;
  - dt0 = 0.01.

**Realizations** **[open: proposed to Pavlov]:**
- A realization is one seed of the initial perturbation, with the same seed in all three arms.
  - Schnakenberg: steady state + 0.01·randn from `np.random.RandomState(seed)`.
  - Gray–Scott: its random initial fields from the same generator.
  - Hopf and Turing: `_initial_state(model, regime, 0.01, seed)`.
- Seeds: 42, 43, 44, 45, 46 (K = 5).
- Seed 42 gives the initial states of the committed CPU studies.
- GPU reruns of one seed are expected to be bitwise identical, so they measure timing noise only, never realization spread.

## Records
| Tier | Configurations | Arms | Seeds | Runs per seed |
| --- | --- | --- | --- | --- |
| Paired | 4 Schnakenberg | D1, E | 42–46 | 1 |
| Context | 4 Schnakenberg | D0 | 42 | 1 |
| Controls | 6 (3 systems × 64², 128²) | D0, D1, E | 42–46 | 1 |
| Timing noise | 6 controls; Schnakenberg 64² CN and BDF2 | controls D0, D1, E; Schnakenberg D1, E | 42 | 5 for controls, 3 for Schnakenberg (count includes the seed's own run) |

## Measurements
**Microbenchmarks.** Paper style: warm-up, `block_until_ready`, median ± IQR over 100 runs. One Newton system per problem and size is built in-process at seed 42: the first CN correction from the initial state at h = dt0.
- **c₂₀(N), c₅₀(N):** one core cycle forced to its full length with tolerance 0 (20 and 50 iterations), divided by the iterations run.
- **c_E,first(N), c_E,grown(N):** solver E forced through a 20-iteration first segment and then grown to 50. The copy is included in the grown price.
- **c_res(N):** one Newton residual evaluation.
- The microbenchmarks run once before the trajectories, and once after them as a drift check (descriptive).

**Trajectories.** Each run records:
- the wall time, accepted and rejected attempts, and the final status;
- the endpoint SHA-256, computed after the timer stops;
- the work counts: JVPs, preconditioner applies, residual evaluations, Krylov iterations, GMRES cycles, exhausted corrections and Newton iterations. Solver E also records grown cycles and grown iterations.

The timed executable carries these counts as integers in its loop state, with no host callback (gate G-counter).

**Departure from the paper's 50–100 timed runs.** A Schnakenberg trajectory takes minutes, so trajectory times are single runs per seed, with the timing-noise tier alongside. The 100-run statistics apply to the microbenchmarks.

## Predictions (sealed before any timed trajectory)
The script writes `predictions.json` and records its SHA-256 and UTC time. A resumed run verifies and reuses it; it never regenerates it.

**Model.** T_pred = Krylov iterations × per-iteration price + residual evaluations × c_res(N).
- The per-iteration price is c₂₀ for D0, c₅₀ for D1, and c_E,first or c_E,grown for E's first-segment or grown iterations.
- The counts come from the committed hosted CPU run at seed 42 on this branch's base (`cpu_seed42_counts.json`, hashed in the provenance).
- The model omits controller, history and loop overheads, so it is expected to under-predict.

**Predicted ratios at seed 42:** E / D0 and D1 / D0 for each control; E / D1 and D1 / D0 for each Schnakenberg configuration.

## Gates
- **G-env:**
  - a GPU backend with x64 enabled;
  - the SHA-256 of `moljax/core/newton_krylov.py` and `moljax/core/stepping.py` equal to the values pinned at the branch's base.
- **G-agree,** on the device, before the microbenchmarks. On in-process fixtures:
  - where core's restart-20 cycle converges within its first segment, E's result and count are bitwise equal to core's;
  - otherwise E meets the Stage D agreement rule against core's restart-50 cycle;
  - an active-variant fixture shows E growing and differing bitwise from restart 20.

  A failure stops the run.
- **G-counter,** on the CPU, in the test suite:
  - the counted executable's endpoint is bitwise equal to the uncounted one's;
  - its counts equal those of the Stage B/E observer, for all three arms with CN and BDF2 at small N.
- **G-mem:** peak device memory per process ≤ 4.5 GB, as in D3.
- **G-complete:** every trajectory reaches t_end with status SUCCESS. An incomplete run is recorded with its reason and leaves its pair out of the ratios.

## Hypotheses
For a seed s with both runs complete, r_s = T_s(A) / T_s(B). A hypothesis holds for a configuration when both conditions are met:
- the median of r_s over seeds is ≤ the threshold;
- r_s ≤ the threshold in at least K − 1 of the K seeds.

The thresholds are Stage E's.

**Not assessable:** a configuration with fewer than K − 1 complete pairs.

- **HG1 (controls).** E / D0 ≤ 1.05 for every control.
- **HG2 (Schnakenberg).** E / D1 ≤ 1.05 for every Schnakenberg configuration.
- **HG0 (restart-50 gain, seed 42 only).** T(D1) < T(D0) for every Schnakenberg configuration that has a D0 record.

**Interpretation.**
- The per-Krylov-iteration ratio (T / Krylov iterations, E against D1) is reported beside HG2.
- It separates the solver's cost from trajectory divergence, but it does not decide HG2.

**Descriptive:**
- the D1 / D0 control ratios;
- c₅₀ / c₂₀ per size;
- the number of paired seeds with identical counts, and the sign of each difference;
- geometric-mean ratios with 95% bootstrap intervals over seeds (2,000 resamples, seed 20261116);
- the timing-noise tier as median ± IQR (controls) and min / median / max (Schnakenberg);
- the distinct endpoint hashes per repeated record.

## Decision
| Outcome | Next step |
| --- | --- |
| HG1 and HG2 pass, and D1 / D0 > 1.10 on at least one control (median over seeds) | **E is worth offering.** Design note to Pavlov: basis growth as an option in core, his choice, with the CPU and GPU evidence. |
| D1 / D0 ≤ 1.10 on every control | **E is unneeded on the GPU.** The restart-50 basis costs little there. The per-model setting suffices on the GPU, and E's value is limited to the CPU. |
| HG1 or HG2 fails | **The per-model setting only.** Solver E is reported as an observation. |
| HG0 fails | The documented wall-time range gains a GPU caveat; the count result stands. |

A failed or not-assessable hypothesis is reported as such. No threshold changes after data are seen.

## Timing procedure
- **Processes.** A parent process plans, checks the gates and seals the predictions. It runs one child process per configuration, through `sys.executable`.
- **Compilation.** The child compiles each arm's executable once, by a short-horizon warm-up (t_end 0.06, as in Stages B–E), then calls that same executable for every full-horizon run. Compile time is recorded separately; no timed run compiles.
- **Order.**
  - Seed blocks run in the order 42, 43, …
  - Within a (configuration, seed) unit, the arms run in an order shuffled by `random.Random(20261218 + 100 × configuration index + seed)`.
  - The timing-noise runs follow the seed blocks.
- **Timer.** `perf_counter` around the call and `block_until_ready`.

## Runtime budget and fallback
- **CPU-equivalent workload, from the hosted runner seconds** (cross-host, an estimate):
  - D1 + E for the four Schnakenberg configurations: about 1.04 h per seed;
  - D0 at seed 42: about 2.33 h, of which 1.95 h at 128².

  Source: `pc_m3_stage_b.json`, `/counts/*/runner_seconds` (B0, B1), and `pc_m3_stage_e.json`, `/hosted_pairs/*/runner_seconds` (E).
- **The predicted total.** The device time is not known in advance. The sealed model predicts the total from the microbenchmarks and the CPU counts.
- **Budget [open: Pavlov's choice].**
  - `--budget-hours` sets the total. The proposal is 6 hours.
  - `--max-hours` sets each invocation; the default is 3 hours.
  - A run that passes its invocation cap finishes the current trajectory and stops cleanly; it resumes from the JSONL.
- **Fallback, in this order,** while the predicted total exceeds the budget:
  1. the Schnakenberg timing-noise runs drop to the seed's own run;
  2. D0 at 128² is dropped (HG0 then covers 64² only);
  3. K = 3 (seeds 42–44) at 128²;
  4. K = 3 everywhere;
  5. stop after the seed-42 block and print the budget that would be needed.

  The steps taken are recorded.

## Interpretation rules
- **Count differences between devices.**
  - A trajectory can diverge at rounding level, so a CPU–GPU count difference is reported, not gated. Cross-host CPU differences reached 1.1–1.2% in our runs, and 4.4% on Pavlov's machine.
  - A difference is read against the spread over the GPU seeds.
- **Divergence between paired arms** is part of what the K − 1 of K rule absorbs. Two diverged seeds in the same direction are a real cost, not noise.
- **Consumer FP64 throughput.** Reduced FP64 throughput on a consumer card is part of what is measured. No result is extrapolated to data-centre GPUs.
- **The device.** The run on Pavlov's card is the out-of-sample test of the sealed predictions.

## Outputs and provenance
- **Work directory:**
  - JSONL files for env, agree, microbench, trajectory and timing-noise units;
  - `predictions.json` and its seal.

  Truncated lines are tolerated on resume.
- **`final/`:**
  - `gmres_basis_growth_gpu.json`;
  - CSVs (trajectories, ratios, hypotheses, microbenchmarks, predictions, gates);
  - `SHA256SUMS`;
  - all copied to `benchmarks/results/gmres_basis_growth_gpu/<device-slug>/`.
- **Provenance records:**
  - the commit;
  - the SHA-256 of the script, this protocol and `cpu_seed42_counts.json`;
  - the package versions (Python, jax, jaxlib, NumPy, SciPy);
  - the device name and memory;
  - the `XLA_PYTHON_CLIENT_*` settings.

  No host names, user names, device UUIDs or absolute paths are recorded.

## Not included
- 256², rtol 1e-6, and the DCT Turing configuration.
- Stage B's B2 arm, GMRES-DR, and low-synchronization Gram–Schmidt variants.
- Any change to `moljax/`.

## Open items before sealing
1. **The realization definition.** Proposed to Pavlov in the 18 Dec reply. If he prefers another, it replaces the realization section above.
2. **The GPU-hour budget, and whether the controls run at 128².** His choice.
3. **K and the timing-noise counts.** Confirmed or reduced once the budget is known.
4. **Re-pinning after #23 merges.** The `newton_krylov.py` pin is updated after a check that only the docstring changed.

## Change log
- 2026-12-18. Draft v0.
