# D3 GPU confirmation on the RTX 5060

On the four registered matched-accuracy cases, adaptive ERK43ZB (E0b) took less time than step-doubling ETDRK4 (S0) in both sessions. All five registered gates passed.

Source: `nvidia-geforce-rtx-5060/d3_gpu_confirmation.json`, `/gates`, `/headline_intervals`.

Pavlov ran the study on 4 December 2026 at `33dcb32`, on an NVIDIA GeForce RTX 5060 (8 GB class, 8,151 MiB reported). The run used Python 3.12.3, JAX and jaxlib 0.11.2, and float64. The predictions were sealed at 15:21:06 UTC before timing.

Source: `nvidia-geforce-rtx-5060/d3_gpu_confirmation.json`, `/provenance`, `/seal/sealed_utc`.

## Matched accuracy

Each row reports the ratio of S0 time to E0b time at the target relative error of `1e-4`. Intervals are the session bootstrap intervals.

| Case | Session A, 95% interval | Session B, 95% interval | Pooled ratio | Sealed prediction |
| --- | ---: | ---: | ---: | ---: |
| P2 128² | 1.633–1.699 | 1.665–1.694 | 1.68 | 1.73 |
| P2 256² | 1.392–1.480 | 1.375–1.450 | 1.40 | 1.68 |
| P5 64² | 2.798–2.900 | 2.748–2.890 | 2.85 | 2.47 |
| P5 128² | 3.200–3.415 | 3.138–3.405 | 3.32 | 4.09 |

Source: `nvidia-geforce-rtx-5060/d3_gpu_confirmation.json`, `/headline_intervals`, `/timing/pooled/ratios`, and `/predictions/Q_pred`. Target: [D3_GPU_PROTOCOL.md](../D3_GPU_PROTOCOL.md), Questions.

Hopf P4 at 64² was not a headline case. Its pooled ratio was 1.010 and its interval (0.997–1.032) included 1.

Source: `nvidia-geforce-rtx-5060/d3_gpu_confirmation.json`, `/timing/pooled/ratios/P4~164~1E0b`.

## Gates, cost and scope

G-env, G-mem, G-count, G-model and G-headline all passed. For the pooled G-model check, 31 of 34 records were within the registered M2 band [0.75, 1.5]. The three misses were P1 records, as in the partial T4 rehearsal. The largest pooled ratio was 1.637.

Source: `nvidia-geforce-rtx-5060/d3_gpu_confirmation.json`, `/gates`, `/model_coverage` and `/model_diagnostics/pooled`. T4 comparison: [rehearsal JSON at the measured revision](https://github.com/GVourvachakis/moljax/blob/33dcb32/benchmarks/results/d3_gpu/tesla-t4-colab-rehearsal-partial/d3_gpu_confirmation.json), `/model_diagnostics/A/outside`.

Peak memory in use was 1.55 GB, below the 4.5 GB gate. Pavlov reported 2 h 8 min elapsed against a 1.60 h prediction. The sum of the separately recorded phase times was 1 h 58 min 16 s, which is not the whole-run wall time.

Source: `nvidia-geforce-rtx-5060/d3_gpu_confirmation.json`, `/peak_bytes_by_phase/scale`, `/plan/needed_hours` and `/runtime_by_phase_seconds`. Gate: [D3_GPU_PROTOCOL.md](../D3_GPU_PROTOCOL.md), Gates and bands. Elapsed time: [Pavlov’s result commit](https://github.com/gogipav14/moljax/commit/1c040b1496cfe75a854e5976bc0fc26967ec4d78), commit message.

The run used `XLA_PYTHON_CLIENT_PREALLOCATE=false` and NumPy 2.5.3. The reported allocator limit was 6.39 GB. The memory gate uses peak bytes in use, not that limit.

Source: `nvidia-geforce-rtx-5060/d3_gpu_confirmation.json`, `/provenance/environment/XLA_PYTHON_CLIENT_PREALLOCATE`, `/provenance/numpy`, `/provenance/bytes_limit` and `/gates/G-env`.

The scale tier reports counts and times only. It does not estimate a matched-accuracy ratio.

Source: `nvidia-geforce-rtx-5060/d3_gpu_confirmation.json`, `/scale`.

## Provenance on the merge base

The script, protocol and archived CPU source match the three recorded SHA-256 values on the prospective merge base. PR #16 added the primary-branch decision and Richardson distances and order to the D3 reference manifest. The reference array hashes and error estimates are unchanged, and the CPU study that contains the validity labels is byte-identical. The RTX 5060 files are unchanged.

Source: `nvidia-geforce-rtx-5060/d3_gpu_confirmation.json`, `/provenance`. Reference evidence: `../d3_references.json`, `/cases` and `/est_err_recipe`.
