# GMRES basis growth on an RTX 5060

Results of the study in [the protocol](../../GMRES_BASIS_GROWTH_GPU_PROTOCOL.md), version 1.2, run at 5623397 (moljax 1.3.2) on 2026-12-23 and 2026-12-24 UTC. One session, 214 of 214 units, all with status SUCCESS. The four gates passed. The peak device memory was 152 MB. The files are the unchanged output of the script; `SHA256SUMS` covers them, but not this README.

**Outcome of the decision table: row 3, "E is worth offering".** HG0 and HG2 pass for the four Schnakenberg configurations, and HG1 passes for the six controls. The outcome is sensitive to timing noise: see the second point below.

Arms: D0 is restart 20 (the default), D1 is restart 50, E starts at 20 and grows the basis to 50 when it is necessary.

| Configuration | D1 / D0 | E / D1 | E / D0 |
| --- | ---: | ---: | ---: |
| Schnakenberg 64², CN | 0.329 (seed 42) | 1.007 | |
| Schnakenberg 64², BDF2 | 0.163 (seed 42) | 0.871 | |
| Schnakenberg 128², CN | 0.216 (seed 42) | 0.919 | |
| Schnakenberg 128², BDF2 | 0.180 (seed 42) | 0.941 | |
| Gray-Scott 64², CN | 0.865 | | 0.834 |
| Hopf 64², CN | 1.004 | | 1.014 |
| Turing 64², CN | 1.044 | | 1.010 |
| Gray-Scott 128², CN | 1.139 | | 1.036 |
| Hopf 128², CN | 1.107 | | 0.989 |
| Turing 128², CN | 1.106 | | 1.012 |

The values are wall-time ratios, median over five seeds, except where the table says seed 42.

## How to read them

- **Timing noise is large.** Repeats of the same seed and arm differ by 5 to 29% (slowest over fastest) on the controls. On Gray-Scott 64², E and D0 do identical work, and their ratio is between 0.77 and 1.09.
- **HG1 has no margin on five of the six controls.** They pass with four of five seeds, which is the minimum. The timing-noise runs are not part of the decision, but they show the sensitivity. If a repeat replaces the scheduled pair of seed 42, HG1 fails on Hopf 64² with repeat 3 (E / D0 = 1.080) and on Turing 64² with repeats 3 and 4 (1.121 and 1.144). Row 2 then applies. On three of the five controls E grew no cycle and did the same work as D0, so noise is the probable cause of the seed above 1.05.
- **Restart 50 costs more wall time on the controls at 128².** The medians of D1 / D0 are 1.106 to 1.139, and the ratios of the arm medians over the repeats at seed 42 are 1.12 to 1.22. Two of the three medians are near the 1.10 threshold of row 3. Gray-Scott 128² is above it on all five seeds. At 64² no cost is visible above the noise.
- **The microbenchmarks do not confirm this cost.** Their ratio of restart 50 to restart 20 for each iteration is not stable. For Turing 128² it is 0.70 before the trajectories and 1.10 after them.
- **HG2 compares different amounts of work.** E and D1 differ in the work counters on all 20 pairs, although they were equal on the CPU at seed 42. The weakest pass is Schnakenberg 64², CN: the median is 1.007, and one seed gives 1.146.
- **The runs are not bit-reproducible on this GPU.** For most repeated records, the same input gives two different endpoints. On Schnakenberg 64², CN at seed 42, E takes 2,622 attempts in the scheduled run and 2,319 in each repeat.
- **HG0 has one seed for each configuration.** Restart 50 was 3.0 to 6.1 times faster than the default there.
- All pairs are complete, so a stricter minimum of complete pairs for row 1 does not change the outcome.
