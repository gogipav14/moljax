# GMRES basis growth on a GPU: pre-registered protocol (v1.1)

**Status.** Version 1.1, 19 Dec 2026. Nothing is sealed yet.
- The script seals its predictions on the device, before the first timed trajectory.
- Until then, every change is listed in the change log with its reason.
- Items marked **[open]** carry a default that holds unless Pavlov chooses otherwise. The last section lists them.

## Questions
1. **Basis cost per iteration on a GPU.**
   - Core's cycle projects against its whole allocated basis on every Arnoldi iteration.
   - On the laptop CPU, restart 50 therefore slowed the controls by 28–58% across Stages B, D and E (ratios 1.280–1.581, the range in #23). On Pavlov's CPU it slowed Gray–Scott by a factor of 2.30.
   - The question: how much does one Krylov iteration of the restart-50 cycle cost, relative to the restart-20 cycle, on a GPU at 64² and 128²?
2. **Solver E on a GPU, across realizations.** Does basis growth keep:
   - the controls at the default cost; and
   - Schnakenberg at the cost of running without restart?

   On one CPU host, E's trajectories are bitwise D1's (Table A). If that holds on the GPU, HG2 compares the two solvers on identical work.
3. **Schnakenberg's restart-50 gain on a GPU.** Do fewer JVPs (0.13–0.29 of the default in Table A) still mean less wall time on a GPU?
4. **Descriptive.**
   - Do the GPU counts reproduce the CPU counts?
   - Are E's counts equal to D1's on the GPU, as on one CPU host?
   - Do microbenchmarks on the device predict the trajectory times?

Counts settle the CPU findings; this study does not re-test them. GPU times are the new evidence.

## CPU evidence this study starts from

**Table A. Hosted CPU counts, seed 42, rtol 1e-4, all three arms of a configuration on one runner.**

| Index | Configuration | D0 accepted / rejected | D1 accepted / rejected | E accepted / rejected | JVPs D1 / D0 | E grown cycles |
| ---: | --- | --- | --- | --- | ---: | ---: |
| 0 | Schnakenberg 64² CN | 6,117 / 5,981 | 1,522 / 1,011 | 1,522 / 1,011 | 0.294 | 22,803 |
| 1 | Schnakenberg 64² BDF2 | 7,814 / 7,807 | 1,454 / 918 | 1,454 / 918 | 0.148 | 11,370 |
| 2 | Schnakenberg 128² CN | 5,851 / 5,727 | 1,183 / 667 | 1,183 / 667 | 0.168 | 15,366 |
| 3 | Schnakenberg 128² BDF2 | 5,017 / 4,822 | 990 / 441 | 990 / 441 | 0.132 | 6,384 |
| 4 | Gray–Scott 64² CN | 2,504 / 0 | 2,504 / 0 | 2,504 / 0 | 1.000 | 0 |
| 5 | Hopf 64² CN | 7,303 / 0 | 7,303 / 0 | 7,303 / 0 | 1.000 | 0 |
| 6 | Turing 64² CN | 360 / 1 | 360 / 1 | 360 / 1 | 0.991 | 85 |
| 7 | Gray–Scott 128² CN | 2,888 / 0 | 2,888 / 0 | 2,888 / 0 | 1.000 | 0 |
| 8 | Hopf 128² CN | 5,771 / 1 | 5,771 / 1 | 5,771 / 1 | 1.000 | 0 |
| 9 | Turing 128² CN | 358 / 2 | 358 / 2 | 358 / 2 | 0.994 | 69 |

Source: `benchmarks/results/gmres_basis_growth_gpu/cpu_seed42_counts_same_runner.json`, `/records`.
- **Where it ran.** Hosted run 50418764674, one runner per configuration.
- **Stack:** Python 3.12.3, JAX and jaxlib 0.12.1, NumPy 2.5.5, SciPy 1.18.1.
- **E against D1.** At every index, E's endpoint, accepted and rejected steps and every shared work counter equal D1's. E differs only in its growth counters.
- **E against D0.** Where E grew no cycle (indices 4, 5, 7 and 8), E equals D0 in every counter and the endpoint, and so does D1.
- **So on one CPU host,** the arms differ only where the algorithm differs, at a restart.
- **Exhausted corrections.** Under D1, the share of Newton corrections that end at the 50-iteration budget without meeting the GMRES tolerance is 91% (index 0), 83%, 87% and 73% (index 3).
- **Runner seconds** are descriptive only: one run per arm, in the fixed order D1, E, D0, with compile time included. On Schnakenberg, E / D1 is 0.73–0.93 on identical work.

**Table A2. Rounding branches at seed 42.** The distinct accepted / rejected outcomes recorded so far. The CN rows draw on all the sources below; the BDF2 rows on the two hosted counts files only. The sources:
- Stage B and Stage E (`pc_m3_stage_b.json`, `pc_m3_stage_e.json` on `experiment/schnakenberg-nk`);
- the per-arm hosted run 50343945820 (`cpu_seed42_counts.json`; JAX 0.11.2, one runner per arm);
- Table A;
- the laptop base check (`laptop_base_check_jax0.11.2.json`, `laptop_base_check_jax0.12.1.json`).

| Configuration | Arm | Outcomes (accepted / rejected) | Attempts, max / min |
| --- | --- | --- | ---: |
| Schnakenberg 64² CN | D1 and E | 1,462 / 945; 1,522 / 1,011; 1,576 / 1,074; 1,715 / 1,227; 1,745 / 1,261 | 1.249 |
| Schnakenberg 64² CN | D0 | 6,117 / 5,981; 6,293 / 6,171; 6,360 / 6,244 | 1.042 |
| Schnakenberg 128² CN | D1 and E | 1,027 / 487; 1,028 / 488; 1,183 / 667; 1,196 / 681 | 1.240 |
| Schnakenberg 128² CN | D0 | 5,851 / 5,727; 7,129 / 7,106 | 1.229 |
| Schnakenberg 64² BDF2 | D1 and E | 1,454 / 918; 1,552 / 1,024 | 1.086 |
| Schnakenberg 64² BDF2 | D0 | 7,579 / 7,554; 7,814 / 7,807 | 1.032 |
| Schnakenberg 128² BDF2 | D1 and E | 986 / 436; 987 / 437; 990 / 441 | 1.006 |
| Schnakenberg 128² BDF2 | D0 | 4,931 / 4,729; 5,017 / 4,822 | 1.019 |

- **The package stack moves the branch.** On the laptop CPU (AMD Ryzen 7 5800H), index 0 D1 gives 1,462 / 945 with JAX 0.11.2 and 1,745 / 1,261 with JAX 0.12.1, from the same initial state.
- **The host moves it too.** On the same 0.12.1 stack, Table A's runner gives 1,522 / 1,011.
- **E's outcome of 1,715 / 1,227** came from the Stage E implementation of E, which differed from D1 at rounding level on the laptop.
- **The controls are stable.** Their counts in Table A equal the per-arm run's, on another stack and other hosts. That includes Hopf and Turing, whose initial states differ between the two stacks.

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
- **First segment.** Each cycle starts with core's Arnoldi iteration on `restart_used + 1` rows.
  - This is classical Gram–Schmidt with one reorthogonalization pass (CGS2), with Givens rotations.
  - The loop body is core's `_gmres_cycle` body, extracted from the source.
- **Growth.** If the segment ends unconverged with budget left, the arrays are copied into `max_krylov_iters + 1` rows, and the same iteration continues without a restart.
- **Rules carried over.** The outer loop and the true-residual convergence test are core's. A solve never exceeds `max_krylov_iters` iterations.
- **Erratum.** The Stage E protocol called core's cycle "modified Gram–Schmidt with one reorthogonalization pass". It is CGS2, as Pavlov's review of #23 established. The Stage E protocol is left unchanged because its SHA-256 is recorded in its results.

## Problems and realizations
**Configurations.** The ids follow Stage B. There, the `_D1` suffix is the plan's diffusion setting, not the arm. The index is the one in Table A, and it also seeds the arm order.
- **Schnakenberg, periodic:**
  - Du 1, Dv 40, a 0.1, b 0.9, γ 1000, L 1, t_end 100;
  - 64² and 128², CN and BDF2, rtol 1e-4.
- **Controls, periodic, CN, rtol 1e-4:**
  - Gray–Scott (Du 2e-5, Dv 1e-5, F 0.035, k 0.065, L 2.5, t_end 10000), Hopf (a 1.0, b 3.4) and Turing (a 1.0, b 1.8);
  - the Brusselator regimes come from `moljax.experimental.brusselator_conditioning`;
  - at 64² and 128².
  - **[open]** 128² for the controls is new. The default keeps it: in the Table A run, each 128² control arm took 19–102 runner seconds.
- **Shared settings:**
  - FFT diffusion preconditioner;
  - PIDParams with atol = rtol·0.01, and dt_max 5.0 for Gray–Scott, 1.0 otherwise;
  - dt0 = 0.01.

**Realizations** **[open: proposed to Pavlov]:**
- **Definition.** A realization is one seed of the initial perturbation, with the same seed in all three arms. Seeds 42, 43, 44, 45, 46 (K = 5).
- **How each system draws its perturbation:**
  - Schnakenberg: steady state + 0.01·randn from `np.random.RandomState(seed)`;
  - Gray–Scott: its random initial fields from the same generator;
  - Hopf and Turing: `_initial_state(model, regime, 0.01, seed)`, which draws with `jax.random`.
- **The Brusselator draw depends on the package stack.** At seed 42, all four Hopf and Turing initial digests differ between the JAX 0.11.2 stack (NumPy 2.5.4) and the JAX 0.12.1 stack (NumPy 2.5.5). Within one stack they are identical on every CPU model recorded. The NumPy draws match on both stacks.
- **So, for Hopf and Turing,** a realization is (seed, package stack). All arms of one run share it. The run records every initial digest.
- **The alternative,** a NumPy-drawn Brusselator perturbation that does not depend on the stack, is Pavlov's choice. It would replace this paragraph and the Table A counts for those four configurations.
- **Seed 42** gives the initial states of Table A.
- **GPU reruns** of one seed are expected to be bitwise identical, so they measure timing noise only, never realization spread.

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
- the initial and endpoint SHA-256, computed outside the timer;
- the work counts: JVPs, preconditioner applies, residual evaluations, Krylov iterations, GMRES cycles, exhausted corrections and Newton iterations. Solver E also records grown cycles and grown iterations.

The timed executable carries these counts as integers in its loop state, with no host callback (gate G-counter).

**Departure from the paper's 50–100 timed runs.** A Schnakenberg trajectory takes minutes, so trajectory times are single runs per seed, with the timing-noise tier alongside. The 100-run statistics apply to the microbenchmarks.

## Predictions (sealed before any timed trajectory)
The script writes `predictions.json` and records its SHA-256 and UTC time. A resumed run verifies and reuses it; it never regenerates it.

**Model.** T_pred = Krylov iterations × per-iteration price + residual evaluations × c_res(N).
- **Per-iteration price:** c₂₀ for D0, c₅₀ for D1, and c_E,first or c_E,grown for E's first-segment or grown iterations.
- **Where the counts come from.** Table A's file, `cpu_seed42_counts_same_runner.json`, hashed in the provenance.
  - The script refuses any counts file whose layout is not same-runner, outside a rehearsal.
  - E's counts equal D1's there, so the sealed E / D1 prediction is a pure price ratio.
- **What the model omits:** controller, history and loop overheads.
- **Its direction is not asserted.** In the laptop rehearsal at N = 16, the counts matched exactly. Even so:
  - the controls were under-predicted (measured / predicted 1.44–2.74);
  - Schnakenberg was over-predicted (0.80–0.89);
  - the totals were 35.052 s measured against 40.237 s predicted.

**Predicted ratios at seed 42:** E / D0 and D1 / D0 for each control; E / D1 and D1 / D0 for each Schnakenberg configuration.

**How the sealed predictions are tested.** In two parts, both descriptive.
- **Count transfer:** the GPU counts against Table A, read against the branch spread of Table A2.
- **The price model:** measured time over the count-matched prediction, which is the same formula applied to the GPU run's own counts.

## Gates
- **G-env:**
  - a GPU backend with x64 enabled;
  - the SHA-256 of `moljax/core/newton_krylov.py` and `moljax/core/stepping.py` equal to the values pinned at the branch's base, bb07377.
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
**The rule.** For a seed s with both runs complete, r_s is the seed's deciding ratio of arm A to arm B. A hypothesis holds for a configuration when both of these are met:
- the median of r_s over seeds is ≤ the threshold;
- r_s ≤ the threshold in at least K − 1 of the K seeds.

The thresholds are Stage E's.

**The deciding ratio.** It is the wall-time ratio T_s(A) / T_s(B), except for HG2 on a diverged seed.
- **Diverged** means the counts or the accepted and rejected steps differ, growth counters aside.
- **On such a seed,** HG2 is decided by the per-Krylov-iteration ratio, (T_s(E) / iterations_s(E)) / (T_s(D1) / iterations_s(D1)).
- **What is still reported:** the wall-time ratio and the count differences.
- **Why.** E and D1 run the same GMRES iteration in exact arithmetic. So a divergence between them is a rounding branch, which favours neither arm in expectation. The branches in Table A2 differ by up to 25% in attempts, far more than the 5% threshold.

**Not assessable:** a configuration with fewer than K − 1 complete pairs.

- **HG1 (controls).** E / D0 ≤ 1.05 for every control, on wall time. Where E grows, it does less work than D0, and that difference is part of what HG1 measures.
- **HG2 (Schnakenberg).** E / D1 ≤ 1.05 for every Schnakenberg configuration, by the deciding ratio.
- **HG0 (restart-50 gain, seed 42 only).** T(D1) < T(D0) for every Schnakenberg configuration that has a D0 record.

**Descriptive:**
- the D1 / D0 control ratios;
- c₅₀ / c₂₀ per size;
- the number of paired seeds with identical counts, and the sign of each difference. Table A leads to the expectation that E equals D1 at every seed, and equals D0 where it grows no cycle; every exception is listed;
- the wall-time medians for HG2 beside its deciding medians;
- geometric-mean ratios with 95% bootstrap intervals over seeds (2,000 resamples, seed 20261116);
- the timing-noise tier as median ± IQR (controls) and min / median / max (Schnakenberg);
- the distinct endpoint hashes per repeated record;
- the count-matched predictions and their per-arm medians (`price_model`);
- `initial_matches`, which says whether each seed-42 initial state equals Table A's.

## Decision
The rows are checked in this order. The first that applies decides.

| Order | Outcome | Next step |
| ---: | --- | --- |
| 1 | D1 / D0 ≤ 1.10 on every control (median over seeds) | **E is unneeded on the GPU.** The restart-50 basis costs little there. The per-model setting suffices on the GPU, and E's value is limited to the CPU. |
| 2 | HG1 or HG2 fails | **The per-model setting only.** Solver E is reported as an observation. |
| 3 | HG1 and HG2 pass, and D1 / D0 > 1.10 on at least one control | **E is worth offering.** Design note to Pavlov: basis growth as an option in core, his choice, with the CPU and GPU evidence. |
| 4 | Otherwise | **Not assessable.** |

**Independently of the outcome:** if HG0 fails, the documented wall-time range gains a GPU caveat, and the count result stands.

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
- **CPU-equivalent workload, from Table A's runner seconds** (one runner per configuration, compile included, an estimate):
  - D1 + E for the four Schnakenberg configurations: about 1.01 h per seed;
  - D0 at seed 42: about 1.78 h, of which 1.31 h at 128²;
  - the six controls, three arms: about 0.23 h per seed;
  - the timing-noise tier: about 1.85 h.

  In all, about 9.8 h at K = 5. Source: `cpu_seed42_counts_same_runner.json`, `/records/*/runner_seconds`.
- **The predicted total.** The device time is not known in advance. The sealed model predicts the total from the microbenchmarks and Table A's counts.
- **Budget [open: Pavlov's choice].**
  - `--budget-hours` sets the total. The default is 6 hours.
  - `--max-hours` sets each invocation; the default is 3 hours.
  - A run that passes its invocation cap finishes the current trajectory and stops cleanly; it resumes from the JSONL.
- **Fallback, in this order,** while the predicted total exceeds the budget:
  1. the Schnakenberg timing-noise runs drop to the seed's own run;
  2. D0 at 128² is dropped (HG0 then covers 64² only);
  3. K = 3 (seeds 42–44) at 128²;
  4. K = 3 everywhere;
  5. stop after the seed-42 block and print the budget that would be needed.

  The steps taken are recorded.

## Running it
From the repository root, on the GPU machine:

```
python -m benchmarks.gmres_basis_growth_gpu run --work-dir <a new directory> --budget-hours 6 --max-hours 3
```

- Running the same command again resumes from the work directory.
- The results are copied to `benchmarks/results/gmres_basis_growth_gpu/<device-slug>/`. An existing folder with different results is never overwritten; the run stops with its results left in the work directory's `final/`.

## Interpretation rules
- **Count differences between devices.**
  - A trajectory can diverge at rounding level, so a CPU–GPU count difference is reported, not gated.
  - On the CPU, Schnakenberg's outcomes at seed 42 span up to 25% in attempts at CN, and up to 9% at BDF2 (64², restart 50), across hosts and stacks (Table A2). The controls did not move.
  - A GPU difference is read against Table A2 and against the spread over the GPU seeds.
- **Divergence between paired arms.**
  - On one CPU host, E and D1 never diverged (Table A).
  - If they diverge on the GPU, the divergence is reported, and HG2 decides that seed per Krylov iteration.
  - For HG1, a divergence where E grew no cycle is reported the same way. The wall-time ratio still decides.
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
  - `SHA256SUMS`.

  All are copied to `benchmarks/results/gmres_basis_growth_gpu/<device-slug>/`.
- **Provenance records:**
  - the commit;
  - the SHA-256 of the script, this protocol and the counts file;
  - the package versions (Python, jax, jaxlib, NumPy, SciPy);
  - the device name and memory;
  - the `XLA_PYTHON_CLIENT_*` settings.

  No host names, user names, device UUIDs or absolute paths are recorded.

## Not included
- 256², rtol 1e-6, and the DCT Turing configuration.
- Stage B's B2 arm, GMRES-DR, and low-synchronization Gram–Schmidt variants.
- Any change to `moljax/`.

## Open items before sealing
Each has a default, which holds unless Pavlov chooses otherwise.
1. **The realization definition.** Default: the one above, with the Brusselator realization tied to the package stack. If he prefers another, or the NumPy-drawn Brusselator perturbation, it replaces that section. With NumPy, the Table A counts for indices 5, 6, 8 and 9 are recounted.
2. **The GPU-hour budget.** Default: 6 hours.
3. **The controls at 128².** Default: kept.
4. **K and the timing-noise counts.** Confirmed or reduced once the budget is known.

**His package versions.** Table A was counted on JAX 0.12.1. On other versions the seed-42 Brusselator states differ, and the counts file can be regenerated on his versions by the hosted workflow before he runs.

## Change log
- **2026-12-18.** Draft v0.
- **2026-12-19.** Version 1.
  - **Table A replaced.** v0's Table A mixed runs from different hosts. Arm ratios from different runners mix rounding branches: in the per-arm run, index 0 gave an E / D1 of 1.097 in Krylov iterations from two CPU models. Table A is now the same-runner run, and Table A2 records the branches.
  - **The counts file is `cpu_seed42_counts_same_runner.json`.** A non-rehearsal run refuses any other layout. `cpu_seed42_counts.json` stays as the per-arm, cross-host record.
  - **The cross-host rule.** v0's "1.1–1.2% in our runs, and 4.4% on Pavlov's machine" rested on single BDF2 comparisons. The CN spread, up to 25% in attempts, was already in the Stage E results. The interpretation rules now use Table A2.
  - **HG2 on a diverged seed** is decided per Krylov iteration. Removed: "Two diverged seeds in the same direction are a real cost, not noise." Reason: the laptop base check and Table A2, before any GPU unit.
  - **Decision precedence** made explicit, as the script applies it. v0's rows 2 and 3 could both apply.
  - **The prediction model's direction** is no longer asserted, from the N = 16 rehearsal. The predictions are tested in two parts.
  - **The realization** for Hopf and Turing is tied to the package stack, from the initial digests.
  - **New descriptive outputs:** `count_matched_seconds`, `measured_over_count_matched`, `price_model`, `initial_matches`, and the runners' CPU flags in the counts file.
  - **The results copy** never overwrites.
  - **Housekeeping.**
    - The configuration index is defined (Table A).
    - The Brusselator regimes' source is named.
    - The runtime estimate is updated from Table A's runner seconds.
    - "Running it" is added.
    - Open item 4 of v0 (re-pinning after #23) is removed: the branch base, bb07377, is the #23 merge.
- **2026-12-19.** Version 1.1, before any GPU unit. Corrections to v1:
  - **The 128² control times** now come from Table A's run (19–102 runner seconds). v1 quoted another run's step times (15–218 s).
  - **Table A2 gains the BDF2 rows,** from the two hosted counts files.
  - **The interpretation rule** no longer says that BDF2 moved by at most one step. At 64² BDF2, restart 50 moved by 8.6% in attempts between the two hosted runs, and the default by 3.2%.
  - **The Brusselator digests** are attributed to the package stacks, not to JAX alone.
