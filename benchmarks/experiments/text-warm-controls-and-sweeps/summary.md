# How do the masked-language control and regularization sweeps compare?

[Tested] Dataset v2 covers 30 runs in this series. Each directory contains training settings and pinned references to the eight weight snapshots and the final embedding bank. The [full report](../../text/results-v2.md) describes the untrained and lexical controls, paired comparisons and uncertainty.

## Retrieval by run

[Tested] Each number is the percentage of 1,024 technical descriptions that retrieve the matching MantisV2 signal among the top ten. Chance is 0.98%. The encoder trained on text only. Each map used 2,000 fit pairs and a separate 1,024 pairs to select the ridge penalty. The third column includes smaller penalties in a post hoc sensitivity check. Both columns use the same held-out gallery.

| Run | Original grid | Extended grid | Extended penalty |
|---|---:|---:|---:|
| [`euclid-log-sigreg-bn-b32-s42`](euclid-log-sigreg-bn-b32-s42/run.json) | 61.52 | 62.89 | 0.01 |
| [`euclid-log-sigreg-bn-b32-s43`](euclid-log-sigreg-bn-b32-s43/run.json) | 56.35 | 60.45 | 0.01 |
| [`fixed-sigreg-l0p02-bn-b128-s42`](fixed-sigreg-l0p02-bn-b128-s42/run.json) | 44.14 | 53.42 | 0.001 |
| [`fixed-sigreg-l0p02-bn-b128-s43`](fixed-sigreg-l0p02-bn-b128-s43/run.json) | 45.41 | 53.61 | 0.001 |
| [`fixed-sigreg-l0p02-bn-b32-s42`](fixed-sigreg-l0p02-bn-b32-s42/run.json) | 48.73 | 56.84 | 0.001 |
| [`fixed-sigreg-l0p02-bn-b32-s43`](fixed-sigreg-l0p02-bn-b32-s43/run.json) | 49.22 | 56.74 | 0.001 |
| [`fixed-sigreg-l0p1-bn-b128-s42`](fixed-sigreg-l0p1-bn-b128-s42/run.json) | 63.18 | 66.70 | 0.01 |
| [`fixed-sigreg-l0p1-bn-b128-s43`](fixed-sigreg-l0p1-bn-b128-s43/run.json) | 63.87 | 67.48 | 0.01 |
| [`fixed-sigreg-l0p1-bn-b32-s42`](fixed-sigreg-l0p1-bn-b32-s42/run.json) | 61.04 | 65.62 | 0.01 |
| [`fixed-sigreg-l0p1-bn-b32-s43`](fixed-sigreg-l0p1-bn-b32-s43/run.json) | 60.06 | 66.50 | 0.01 |
| [`fixed-sigreg-l0p25-bn-b128-s42`](fixed-sigreg-l0p25-bn-b128-s42/run.json) | 63.96 | 66.02 | 0.01 |
| [`fixed-sigreg-l0p25-bn-b128-s43`](fixed-sigreg-l0p25-bn-b128-s43/run.json) | 64.26 | 67.19 | 0.01 |
| [`fixed-sigreg-l0p5-bn-b32-s42`](fixed-sigreg-l0p5-bn-b32-s42/run.json) | 63.87 | 65.53 | 0.01 |
| [`fixed-sigreg-l0p5-bn-b32-s43`](fixed-sigreg-l0p5-bn-b32-s43/run.json) | 61.62 | 64.94 | 0.01 |
| [`mlm-only-b128-s42`](mlm-only-b128-s42/run.json) | 38.09 | 49.12 | 0.001 |
| [`mlm-only-b128-s43`](mlm-only-b128-s43/run.json) | 38.48 | 49.51 | 0.01 |
| [`sph-log-sigreg-eps0p004-bn-b128-s42`](sph-log-sigreg-eps0p004-bn-b128-s42/run.json) | 69.43 | 69.43 | 0.1 |
| [`sph-log-sigreg-eps0p004-bn-b128-s43`](sph-log-sigreg-eps0p004-bn-b128-s43/run.json) | 67.58 | 67.58 | 0.1 |
| [`sph-log-sigreg-p0p15-bn-b128-s42`](sph-log-sigreg-p0p15-bn-b128-s42/run.json) | 61.72 | 65.33 | 0.01 |
| [`sph-log-sigreg-p0p15-bn-b128-s43`](sph-log-sigreg-p0p15-bn-b128-s43/run.json) | 59.38 | 63.38 | 0.01 |
| [`visreg-l0p2-bn-b128-s42`](visreg-l0p2-bn-b128-s42/run.json) | 55.66 | 64.94 | 0.001 |
| [`visreg-l0p2-bn-b128-s43`](visreg-l0p2-bn-b128-s43/run.json) | 53.22 | 66.02 | 0.001 |
| [`visreg-l0p5-bn-b128-s42`](visreg-l0p5-bn-b128-s42/run.json) | 56.74 | 65.72 | 0.001 |
| [`visreg-l0p5-bn-b128-s43`](visreg-l0p5-bn-b128-s43/run.json) | 57.52 | 63.77 | 0.001 |
| [`visreg-l0p5-bn-b32-s42`](visreg-l0p5-bn-b32-s42/run.json) | 59.08 | 64.65 | 0.01 |
| [`visreg-l0p5-bn-b32-s43`](visreg-l0p5-bn-b32-s43/run.json) | 60.55 | 66.11 | 0.01 |
| [`visreg-l0p7-bn-b128-s42`](visreg-l0p7-bn-b128-s42/run.json) | 60.84 | 65.82 | 0.01 |
| [`visreg-l0p7-bn-b128-s43`](visreg-l0p7-bn-b128-s43/run.json) | 61.43 | 65.72 | 0.01 |
| [`visreg-l0p7-bn-b32-s42`](visreg-l0p7-bn-b32-s42/run.json) | 62.11 | 67.29 | 0.01 |
| [`visreg-l0p7-bn-b32-s43`](visreg-l0p7-bn-b32-s43/run.json) | 61.82 | 66.50 | 0.01 |

The original grid bottoms out at 0.1 and the extended grid at 0.000001. Estimates at a boundary remain sensitive to the grid. Compare matched settings and seeds. Scores reflect the fitted map and encoder together. The population and scoring changed from the [archived study](https://github.com/langotime/stable-ssl-losses/tree/776ff801804fd5f3159a0956c924f293eb5ca9ad/benchmarks/experiments/text-warm-controls-and-sweeps).

[Split and replay instructions](../../text/dataset-v2.md) · [All retrieval routes](../../reference/text_v2_runs.csv) · [Validation curves](../../reference/text_v2_sensitivity.csv)
