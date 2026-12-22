# Reproduce the τ-blend benchmarks

The README and facts sheets can be rendered from the committed JSON without
repeating any measurement. Run the commands from the repository root in an
environment with JAX CPU or GPU as appropriate, JAX x64, NumPy, SciPy and the
development extras. Use a disposable checkout or pass `--output` to a scratch
path for new measurements. Do not mix results across different BLAS thread
counts without recording both counts.

## Mask and certificate study

| Order | Command | Purpose and rough cost |
| --- | --- | --- |
| 1 | `python benchmarks/tau_blend_mask_analysis.py` | Generate the PME states, masks and measured counts. Cost depends on the state and grid, especially at N = 1024. |
| 2 | `python benchmarks/tau_blend_cfl_fidelity.py` | Check the backward-Euler runs with the selected masks and tolerances. This includes trajectories, not just single solves. |
| 3 | `python benchmarks/tau_blend_lemma_checks.py` | Check the discrete identities and inequalities on both residual conventions. The archived job took about 2 minutes. |
| 4 | `python benchmarks/tau_blend_active_block.py --resume` | Compute the active and regularized certificates. Use the script's output and case switches for new runs. The per-case estimate is capped at 4 hours. The committed archive records 3ef3a63, so at a later head `--resume` stops with a `ValueError` from the head check. The current resume check also raises `ValueError` when the script SHA-256 or JAX backend differs from the checkpoint. To reproduce the archive, check out 3ef3a63. For a new run, use a new output file. |
| 5 | `python benchmarks/tau_blend_reference_count.py` | Vary the number of references and assess the qualifying active blocks. The archive took about 5 minutes. |
| 6 | `python benchmarks/tau_blend_cn_replay.py` | Do the bounded CN fidelity check. The archived invocation took about 2 seconds. |
| 7 | `python benchmarks/tau_blend_reproducibility.py` | Compare the delivery and reproduction records. The archived job took about 2 minutes. |

Sources: `tau_blend_active_block.json`, `/configuration/case_cap_seconds`;
`tau_blend_{lemma_checks,reference_count,cn_replay,reproducibility}.json`,
`/provenance/wall_seconds`. Exact archive settings are given in the README
and each script's `--help`. A full certificate replay may need substantially
more memory than the initial mask study.

## Single-reference baseline study

The order reflects data dependencies. Stateless phases at the same order are
independent. Times are approximate and refer to the recorded full phase unless
the row says otherwise.

| Order | Command | Purpose and rough cost |
| --- | --- | --- |
| 1 | `python benchmarks/pme_dst_tau_blend_poc.py` | Smoke comparison of coefficients, transforms and counted GMRES, about 2 minutes. |
| 2 | `python benchmarks/pme_dst_tau_blend_validation.py --resume` | Earlier validation sweep, about 31 minutes. |
| 2 | `python benchmarks/pme_dst_tau_blend_stage1_validation.py --resume` | Stage 1 matched work and measured solves, about 25 minutes. |
| 3 | `python benchmarks/pme_dst_tau_blend_spectral_analysis.py` | Materialise and describe the preconditioned spectrum, about 2 minutes. |
| 3 | `python benchmarks/pme_dst_tau_blend_inexact_newton.py` | Inexact-Newton step traces, about 5 minutes. |
| 4 | `python benchmarks/pme_dst_tau_blend_single_reference_baselines.py --resume` | Baselines at multiple tolerances and on evolved states, about 2 hours in the last archived invocation. |
| 4 | `python benchmarks/pme_dst_tau_blend_pseudospectral_criterion.py` | Dense pseudospectral assessment using spectral and Stage 1 inputs, about 4–7 minutes in the two archives. |
| 5 | `python benchmarks/pme_dst_tau_blend_pseudospectral_runtime_estimator.py` | Sparse path estimator using the archived timing and dense rows, about 1 minute in the legacy archive. |
| 5 | `python benchmarks/pme_dst_tau_blend_batching_audit.py` | Compare batch and sequential applies and solves. Select CPU/GPU and the archived inputs with the command's options; cost scales with warmups and repetitions, and the archive does not give a total. |

PROPACK operator counts can differ by a few products between library versions. Replayed at the archive's own revision (`6ba2cd9`) with JAX 0.12.1, jaxlib 0.12.1, NumPy 2.5.5 and SciPy 1.18.1, the `m = 4` τ-blend record of the runtime estimator gives 5,069 operator applications against the recorded 5,065, with the same verdict and path bound. Its origin PROPACK refinement took 1,213 products, and its origin estimate differs from the archived one by about 1e-15 relative. The archived run did not record its package versions. With JAX 0.11.2, jaxlib 0.11.2, NumPy 2.5.4 and SciPy 1.18.1, the replay at the same revision gives the recorded 5,065, with 1,209 products in the origin refinement and every other recorded value equal apart from the elapsed times. The path products are 3,854 in both environments. The [count erratum](pme_dst_tau_blend_pseudospectral_runtime_estimator_count_erratum.json) converts these pre-correction totals of 5,065 and 5,069 to 16,345 and 16,349, respectively, and the 3,854 path products to 15,134 in both environments.

The matrix-free estimators now skip the Arnoldi factorization residual by default, and
`check_residual=True` (benchmark CLI `--check-residual`) restores the archived application-count convention.

Sources: the corresponding `pme_dst_tau_blend_*.json` files,
`/runtime_seconds` or `/runtime_seconds_latest_invocation`. The two dense
archival timings come from `pme_dst_tau_blend_pseudospectral_criterion.json`
and `pme_dst_tau_blend_pseudospectral_criterion_92e279e.json`. The latter is
the same archived blob identified by its original filename in the dense and
scale audits.

## Render from committed files

| Order | Command | Cost |
| --- | --- | --- |
| 1 | `python -m benchmarks.make_tau_blend_mask_facts` | JSON reads and Markdown formatting, seconds. |
| 1 | `python -m benchmarks.make_tau_blend_baseline_facts` | JSON reads and Markdown formatting, seconds. |
| 2 | `python -m benchmarks.make_tau_blend_readme` | Merge the evidence into the README, seconds. |
| 3 | `python -m benchmarks.make_tau_blend_table_csvs` | Export every displayed table and its index. This keeps the displayed precision; source JSON has full precision. |
| 3 | `python -m benchmarks.make_tau_blend_figures` | Draw the existing figures without re-solving, seconds to tens of seconds. |

`benchmarks/tau_blend_benchmark_support.py` is an import-only provenance and
JSON helper. It has no separate command or compute stage.

The sampled `sigma_min_grid` values in `tau_blend_reference_count.json` are
kept as audit evidence with their real and imaginary axes. They preserve the
sampled surface used for the connectivity assessment, so it can be inspected
without repeating a dense SVD at every grid point. The current README uses
summary fields, not those surfaces. The separate figure generator reads the
surfaces in the dense single-reference criterion records.

To check the spectrum-relative domain option without resampling the archived
surfaces, run `python benchmarks/tau_blend_scale_dry_run.py --output PATH` with
a scratch output path. The committed inventory records the initial grid for
each archived assessment under both domain rules. At least one grid changes,
so `spectrum_relative_domain` remains off by default. This is a grid audit,
not a new certificate or an updated verdict.

Source: `tau_blend_scale_dry_run.json`, `/rows`.

## Origin-refinement budget

`assess_targeted_pseudospectral_connectivity` defaults to `origin_propack_operator_budget=2560`.
The cap counts forward and adjoint actions together, including the final residual check.
An exhausted call returns an unresolved result with reason code `origin_refinement_budget_exhausted`.
Pass `None` to use PROPACK's own limits only.

The 12 uncapped PME calls used 1,030 to 1,217 products.
The tested budget of 2,560 is twice the largest PME count rounded up to a multiple of 256.
All 12 calls reproduced the archived verdicts and origin values under that budget.
The Schnakenberg Newton operator from PC-M2 attempt 880 exhausted the budget in 11.887 s.
A 512-product cap exhausted before producing an origin estimate in every audited PME and 2D call.

Source: `tau_blend_origin_budget_audit.json`, `/measured_default`, `/pme/rows` and `/pc_m2/rows`.
