# D3 GPU confirmation: pre-registered protocol

This protocol was fixed before any GPU measurement. Later changes are listed in the change log at the end, with their reason.

## Questions

1. **Wall-clock translation.** Do D3's count-based comparisons at the matched relative-error target 1e-4 carry over to GPU wall-clock time?
  - The comparisons are E0b (ERK43ZB, controller None) against S0 (ETDRK4 step doubling), and fixed-step F against S0.
2. **Count portability.** Do the adaptive step counts and errors measured on the laptop CPU reproduce on a GPU within a band fixed in advance?
3. **Predictability.** Do microbenchmarks taken on the device before any timed run predict the measured run times?

This study does not re-test H1. D3's H1 verdicts rest on CPU counts, which are bitwise reproducible on the laptop. GPU timings are secondary evidence, as CPU timings were.

## Records

- **Confirmation tier.** The committed D3 timing plan (`d3_work_precision.json`, `/timing_plan/selected`), without the E0a records, at the CPU grids. These are the pairs of Pareto records that bracket the 1e-4 target for each case and configuration.
  - E0a is excluded because H1 was not supported for E0a.
  - The step-size filters (S1x) are excluded because H2 was not assessable as frozen, and the filter code is not on this branch.
  - The generated table below lists every record with its CPU attempts (or steps) and CPU relative error.
- **Scale tier (descriptive).**
  - Records:
    - P2 at N = 512: S0 at rtol 1e-5 and 3e-5; E0b at rtol 1e-4 and 3e-4.
    - P5 at N = 256: S0 at rtol 3e-8 and 1e-7; E0b at rtol 1e-6 and 3e-6.
  - These are the rtols that bracket the target at the largest CPU grid of each problem.
  - No reference solutions exist at these grids, so this tier reports counts and times only, not errors.
  - It also includes per-attempt microbenchmarks at N ∈ {64, 128, 256, 512, 1024} for the P2 and P5 settings.

## Predictions (sealed before any timed run)

The script writes `predictions.json` and records its SHA-256 and UTC time before the first timed run. A resumed run reuses and verifies it; it never regenerates it.

Each prediction is computed from the CPU counts of the committed records and from microbenchmarks taken on the same device in the same invocation:

- **M1 (FFT floor):** T = attempts_CPU × transforms per attempt × t_transform(N). Here t_transform(N) is the median time of one real 2D float64 transform (half of an `rfft2`/`irfft2` round trip) at size N.
- **M2 (attempt model):** T = attempts_CPU × c_config(N). For fixed-step records, T = steps × c_F(N). Here c_config(N) is the median time of one attempt of that configuration, built from the same step functions the adaptive driver calls:
  - S0: one full and two half `_etdrk4_step_at` steps, plus the scaled error norm;
  - E0b: one `pair_step_at` with ERK43ZB, plus the scaled error norm;
  - F: one `_etdrk4_step_at` step at constant h.
  - Adaptive attempts are timed inside a `lax.while_loop` with a traced trip count and a step size that changes every iteration, so the coefficients cannot be hoisted out of the loop. F steps are timed in a fixed-count loop at constant h, as in `etd_integrate`.
- **Q_pred:** for each case, the M2 times are interpolated at the target in log–log space with the CPU errors of the bracketing records, and Q_pred = time(S0) / time(config).
- **Q_proj(N), scale projection:** [attempts_S0 / attempts_E0b at the target, largest CPU grid] × c_S0(N) / c_E0b(N). This assumes that attempt counts at matched accuracy do not depend on N, and is labelled as a projection.

## Gates and bands

- **G-env:** GPU backend and x64 enabled.
- **G-mem:** peak device memory per case process (`memory_stats()["peak_bytes_in_use"]`) ≤ 4.5 GB.
  - JAX's default preallocation leaves about a 6 GB pool on an 8 GB card.
  - The Colab rehearsal emulates a 6 GiB pool with `XLA_PYTHON_CLIENT_MEM_FRACTION`.
- **G-count, per record, against the CPU record:**
  - |attempts_GPU − attempts_CPU| ≤ max(2, ⌈0.01 · attempts_CPU⌉);
  - the success status is unchanged;
  - relative error ratio GPU / CPU ∈ [0.9, 1.1].
- **G-model (descriptive):** measured median / M2 ∈ [0.75, 1.5] for at least 80% of confirmation records. M1 is reported as a floor only.
- **G-headline:** E0b is faster than S0 at the 1e-4 target on P2/128, P2/256, P5/64 and P5/128. This requires the lower end of the 95% bootstrap interval of Q_time(E0b vs S0) to exceed 1 in both sessions.
  - P4/64 is reported without a prediction.
  - P1 has no E0b comparison (ERK43ZB is ineligible on P1), and P3 has no S0 bracket, so neither has an E0b-versus-S0 comparison.
- **Run-to-run:** the number of distinct endpoint hashes among each record's timed runs is reported.

## Timing

- **Sessions:** two, A and B, run back to back in separate processes. They capture within-day variation only; on the laptop CPU, between-session differences exceeded within-session intervals.
- **Runs:** for each record, an untimed warmup, then 5 shuffled blocks × 10 runs per session. Shuffle seeds are 20261202 (A) and 20261203 (B), with the D3 case offsets.
- **Timer:** `perf_counter` around the call and `block_until_ready`. Endpoint hashes are computed after the timer stops.
- **Statistics:** median ± IQR per record.
- **Time at the target:** log–log interpolation at 1e-4, using the GPU-measured errors of the same bracketing records.
  - If the GPU errors no longer bracket the target, the CPU errors are used and the case is marked.
- **Ratios:** Q_time per session, and pooled, with 2000 bootstrap resamples (seed 20261116, the D3 resampling).

## Runtime cap and memory

- **Default cap:** 3 hours (`--max-hours`).
- **Predicted total:** if the M2 prediction for the warmups, both sessions and the scale tier exceeds the cap, records predicted above 5 s drop to 4 runs per block, the D3 CPU fallback rule.
- If the total still exceeds the cap, the script stops after the count phase and prints the cap that would be needed.
- **Wall-clock guard:** if the elapsed time passes the cap during timing, the current block finishes and the run stops cleanly; it can be resumed.
- **Memory precheck:** each record is estimated as history bytes plus 64 × fields × N² × 8 bytes. Records above the budget are skipped, with the reason recorded.

## Interpretation rules

- A G-count miss is reported with its deviations; times are interpolated on GPU errors. A miss on a long-horizon pattern-forming case (P2, P3, P4) is read as roundoff amplification, not as a defect, unless the errors move outside the band.
- A G-headline miss is a first-class result: the NFE advantage of ERK43ZB does not survive on that device at that size.
- G-model misses are descriptive. They show where per-iteration loop, controller or history costs dominate.
- The Colab T4 run is a rehearsal on a different device. Results on the collaborator's card remain an out-of-sample test of the sealed predictions.

## Outputs

- **Work directory:** raw JSONL files for the env, microbenchmark, count, timing and scale units, plus `predictions.json` and its seal.
- **`final/`:** `d3_gpu_confirmation.json`, CSV files (records, counts, timing per session, ratios, microbenchmarks, scale, gates) and `SHA256SUMS`.
- **Repository copy:** `final/` is also copied to `benchmarks/results/d3_gpu/<device-slug>/` in the checkout.
- **Excluded:** no host names, user names or absolute paths are recorded.

## Change log

- 2026-12-03. Rehearsal on a Colab Tesla T4 (JAX 0.11.2, Python 3.13.16) at commit 8c327ad. It completed env, microbenchmarks, counts and timing session A, and session B except P5/128 (32–35 of 50 runs). The free Colab session ended before the scale tier and summary. Python 3.13 needed no code change.
- 2026-12-03. Hardening after the rehearsal: a summarize mode for incomplete runs; tolerance of truncated JSONL lines; a clean stop when the work dir is lost; partial timing units rerun on resume; a CPU test of the scale phase. No gate, band, seed, record list, tolerance or prediction formula changed.

## Table 1. Confirmation records

| id | Problem/N | Config | CPU attempts or steps | CPU relative error | CPU steady seconds | JSON path |
| --- | --- | --- | ---: | ---: | ---: | --- |
| P1_64_F_8 | P1/64 | F | 8 | 9.4346713e-05 | 0.001375527 | `/records/1` |
| P1_64_F_4 | P1/64 | F | 4 | 0.0024855962 | 0.000796199 | `/records/0` |
| P1_64_S0_0.0003 | P1/64 | S0 | 11 | 4.3907038e-05 | 0.01215877 | `/records/7` |
| P1_64_S0_0.001 | P1/64 | S0 | 10 | 0.00010940691 | 0.011464804 | `/records/6` |
| P2_128_F_128 | P2/128 | F | 128 | 3.4633313e-05 | 0.11096829 | `/records/44` |
| P2_128_F_64 | P2/128 | F | 64 | 0.00063118045 | 0.056257049 | `/records/43` |
| P2_128_S0_1e-05 | P2/128 | S0 | 44 | 5.522625e-05 | 0.17125506 | `/records/50` |
| P2_128_S0_3e-05 | P2/128 | S0 | 39 | 0.00011430212 | 0.15176636 | `/records/49` |
| P2_128_E0b_0.0001 | P2/128 | E0b | 55 | 4.3775667e-05 | 0.13060344 | `/records/81` |
| P2_128_E0b_0.0003 | P2/128 | E0b | 49 | 0.00012110544 | 0.11981435 | `/records/80` |
| P2_256_F_128 | P2/256 | F | 128 | 3.4166681e-05 | 0.2426824 | `/records/94` |
| P2_256_F_64 | P2/256 | F | 64 | 0.00068423871 | 0.1154229 | `/records/93` |
| P2_256_S0_1e-05 | P2/256 | S0 | 45 | 6.1688704e-05 | 0.49746335 | `/records/100` |
| P2_256_S0_3e-05 | P2/256 | S0 | 40 | 0.00012288268 | 0.46552234 | `/records/99` |
| P2_256_E0b_0.0001 | P2/256 | E0b | 59 | 5.2360005e-05 | 0.39193624 | `/records/131` |
| P2_256_E0b_0.0003 | P2/256 | E0b | 46 | 0.00016730919 | 0.35505333 | `/records/130` |
| P3_64_F_2048 | P3/64 | F | 2048 | 2.2146977e-05 | 0.43644293 | `/records/147` |
| P3_64_F_1024 | P3/64 | F | 1024 | 0.00017369395 | 0.22059064 | `/records/146` |
| P3_64_E0b_3e-08 | P3/64 | E0b | 1466 | 4.7935664e-05 | 0.73049029 | `/records/190` |
| P3_64_E0b_1e-07 | P3/64 | E0b | 1056 | 0.0001431452 | 0.53567113 | `/records/189` |
| P4_64_F_512 | P4/64 | F | 512 | 7.7698875e-06 | 0.1120072 | `/records/197` |
| P4_64_F_256 | P4/64 | F | 256 | 0.00012587331 | 0.056130694 | `/records/196` |
| P4_64_S0_1e-08 | P4/64 | S0 | 349 | 4.5983028e-05 | 0.47081331 | `/records/209` |
| P4_64_S0_3e-08 | P4/64 | S0 | 284 | 0.00010508491 | 0.33562749 | `/records/208` |
| P4_64_E0b_1e-07 | P4/64 | E0b | 660 | 6.3652202e-05 | 0.33716089 | `/records/240` |
| P4_64_E0b_3e-07 | P4/64 | E0b | 502 | 0.00018427153 | 0.2537959 | `/records/239` |
| P5_64_S0_3e-08 | P5/64 | S0 | 4876 | 5.6409031e-05 | 6.4832144 | `/records/265` |
| P5_64_S0_1e-07 | P5/64 | S0 | 3282 | 0.00018585636 | 4.5736049 | `/records/264` |
| P5_64_E0b_1e-06 | P5/64 | E0b | 4150 | 2.5477078e-05 | 2.0911508 | `/records/295` |
| P5_64_E0b_3e-06 | P5/64 | E0b | 2869 | 0.00010339849 | 1.4551234 | `/records/294` |
| P5_128_S0_3e-08 | P5/128 | S0 | 4101 | 8.8168133e-05 | 14.849076 | `/records/322` |
| P5_128_S0_1e-07 | P5/128 | S0 | 2708 | 0.00026282211 | 11.901847 | `/records/321` |
| P5_128_E0b_1e-06 | P5/128 | E0b | 3510 | 3.6136495e-05 | 13.344503 | `/records/352` |
| P5_128_E0b_3e-06 | P5/128 | E0b | 2445 | 0.00010947833 | 5.0448595 | `/records/351` |

Source: `d3_work_precision.json`, `/timing_plan/selected/*` and `/records/*/{attempts,steps,error_inf_relative,steady_seconds}`.

## Table 2. CPU context at 1e-4

Q is S0 divided by the comparator. All three work metrics use each configuration's NFE Pareto bracket. A dash means at least one configuration has no bracket.

| Problem/N | Comparator | Q attempts | Q NFE | Q transforms | CPU study Q time | CPU rerun Q time | Work JSON paths | Timing JSON path in each file |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| P1/64 | E0b | — | — | — | — | — | — | — |
| P1/64 | F | 1.2774417 | 3.832325 | 3.832325 | 9.9797461 | 10.220623 | `/records/7`, `/records/6`, `/records/1`, `/records/0` | `/timing/ratios/P1~164~1F/Q_time_vs_S0` |
| P2/128 | E0b | 0.79626085 | 1.911026 | 1.9544584 | 1.2888244 | 1.5033573 | `/records/50`, `/records/49`, `/records/81`, `/records/80` | `/timing/ratios/P2~1128~1E0b/Q_time_vs_S0` |
| P2/128 | F | 0.40127778 | 1.2038333 | 1.2038333 | 2.1543637 | 2.4723466 | `/records/50`, `/records/49`, `/records/44`, `/records/43` | `/timing/ratios/P2~1128~1F/Q_time_vs_S0` |
| P2/256 | E0b | 0.80669261 | 1.9360623 | 1.9800637 | 1.2623348 | 1.2756919 | `/records/100`, `/records/99`, `/records/131`, `/records/130` | `/timing/ratios/P2~1256~1E0b/Q_time_vs_S0` |
| P2/256 | F | 0.41496539 | 1.2448962 | 1.2448962 | 3.2427175 | 3.3055034 | `/records/100`, `/records/99`, `/records/94`, `/records/93` | `/timing/ratios/P2~1256~1F/Q_time_vs_S0` |
| P3/64 | E0b | — | — | — | — | — | — | — |
| P3/64 | F | — | — | — | — | — | — | — |
| P4/64 | E0b | 0.48938387 | 1.1745213 | 1.201215 | 1.0195534 | 1.6476751 | `/records/209`, `/records/208`, `/records/240`, `/records/239` | `/timing/ratios/P4~164~1E0b/Q_time_vs_S0` |
| P4/64 | F | 1.060664 | 3.1819921 | 3.1819921 | 5.2417789 | 9.388224 | `/records/209`, `/records/208`, `/records/197`, `/records/196` | `/timing/ratios/P4~164~1F/Q_time_vs_S0` |
| P5/64 | E0b | 1.3930068 | 3.3432162 | 3.4191984 | 3.9101297 | 5.7942259 | `/records/265`, `/records/264`, `/records/295`, `/records/294` | `/timing/ratios/P5~164~1E0b/Q_time_vs_S0` |
| P5/64 | F | — | — | — | — | — | — | — |
| P5/128 | E0b | 1.5523933 | 3.7257438 | 3.8104198 | 3.1146482 | 2.8531643 | `/records/322`, `/records/321`, `/records/352`, `/records/351` | `/timing/ratios/P5~1128~1E0b/Q_time_vs_S0` |
| P5/128 | F | — | — | — | — | — | — | — |

Source: `d3_work_precision.json`, `/records/*/{attempts,NFE,transforms,error_inf_relative}` and `/timing/ratios/*/Q_time_vs_S0`; `d3_timing_study_session.json`, `/timing/ratios/*/Q_time_vs_S0`.
