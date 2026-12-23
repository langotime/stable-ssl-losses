# How sensitive is short pretrained training to projector normalization?

[Tested] Dataset v2 covers 28 runs in this series. Each directory contains training settings and pinned references to the eight weight snapshots and the final embedding bank. The [full report](../../text/results-v2.md) describes the untrained and lexical controls, paired comparisons and uncertainty.

## Retrieval by run

[Tested] Each number is the percentage of 1,024 technical descriptions that retrieve the matching MantisV2 signal among the top ten. Chance is 0.98%. The encoder trained on text only. Each map used 2,000 fit pairs and a separate 1,024 pairs to select the ridge penalty. The third column includes smaller penalties in a post hoc sensitivity check. Both columns use the same held-out gallery.

| Run | Original grid | Extended grid | Extended penalty |
|---|---:|---:|---:|
| [`ccpr-0p01-ln-b128-s42`](ccpr-0p01-ln-b128-s42/run.json) | 70.51 | 70.51 | 0.1 |
| [`ccpr-0p01-ln-b128-s43`](ccpr-0p01-ln-b128-s43/run.json) | 69.73 | 69.73 | 0.1 |
| [`ccpr-0p01-ln-b32-s42`](ccpr-0p01-ln-b32-s42/run.json) | 65.82 | 65.82 | 0.1 |
| [`ccpr-0p01-ln-b32-s43`](ccpr-0p01-ln-b32-s43/run.json) | 65.04 | 65.04 | 0.1 |
| [`ccpr-invd-bn-b128-s42`](ccpr-invd-bn-b128-s42/run.json) | 70.31 | 70.31 | 0.1 |
| [`ccpr-invd-bn-b128-s43`](ccpr-invd-bn-b128-s43/run.json) | 68.85 | 68.85 | 0.1 |
| [`ccpr-invd-bn-b32-s42`](ccpr-invd-bn-b32-s42/run.json) | 65.33 | 65.33 | 0.1 |
| [`ccpr-invd-bn-b32-s43`](ccpr-invd-bn-b32-s43/run.json) | 65.23 | 66.70 | 0.01 |
| [`ccpr-invd-ln-b128-s42`](ccpr-invd-ln-b128-s42/run.json) | 67.48 | 67.48 | 0.1 |
| [`ccpr-invd-ln-b128-s43`](ccpr-invd-ln-b128-s43/run.json) | 68.55 | 68.55 | 0.1 |
| [`ccpr-invd-ln-b32-s42`](ccpr-invd-ln-b32-s42/run.json) | 59.86 | 59.86 | 0.1 |
| [`ccpr-invd-ln-b32-s43`](ccpr-invd-ln-b32-s43/run.json) | 61.13 | 61.13 | 0.1 |
| [`euclid-log-sigreg-bn-b128-s42`](euclid-log-sigreg-bn-b128-s42/run.json) | 64.55 | 64.55 | 0.1 |
| [`euclid-log-sigreg-bn-b128-s43`](euclid-log-sigreg-bn-b128-s43/run.json) | 66.02 | 66.02 | 0.1 |
| [`fixed-sigreg-l0p5-bn-b128-s42`](fixed-sigreg-l0p5-bn-b128-s42/run.json) | 63.09 | 63.09 | 0.1 |
| [`fixed-sigreg-l0p5-bn-b128-s43`](fixed-sigreg-l0p5-bn-b128-s43/run.json) | 63.38 | 63.38 | 0.1 |
| [`sigreg-bn-b32-s42`](sigreg-bn-b32-s42/run.json) | 64.65 | 65.72 | 0.01 |
| [`sigreg-bn-b32-s43`](sigreg-bn-b32-s43/run.json) | 63.38 | 66.80 | 0.01 |
| [`sph-log-sigreg-bn-b128-s42`](sph-log-sigreg-bn-b128-s42/run.json) | 68.55 | 69.43 | 0.01 |
| [`sph-log-sigreg-bn-b128-s43`](sph-log-sigreg-bn-b128-s43/run.json) | 67.77 | 69.73 | 0.01 |
| [`sph-log-sigreg-bn-b32-s42`](sph-log-sigreg-bn-b32-s42/run.json) | 64.26 | 66.70 | 0.01 |
| [`sph-log-sigreg-bn-b32-s43`](sph-log-sigreg-bn-b32-s43/run.json) | 63.96 | 66.50 | 0.01 |
| [`sph-log-swd-bn-b128-s42`](sph-log-swd-bn-b128-s42/run.json) | 69.14 | 69.14 | 0.1 |
| [`sph-log-swd-bn-b128-s43`](sph-log-swd-bn-b128-s43/run.json) | 68.36 | 68.36 | 0.1 |
| [`sph-log-swd-bn-b32-s42`](sph-log-swd-bn-b32-s42/run.json) | 62.50 | 65.82 | 0.01 |
| [`sph-log-swd-bn-b32-s43`](sph-log-swd-bn-b32-s43/run.json) | 62.89 | 67.48 | 0.01 |
| [`visreg-l0p85-bn-b128-s42`](visreg-l0p85-bn-b128-s42/run.json) | 62.01 | 66.31 | 0.01 |
| [`visreg-l0p85-bn-b128-s43`](visreg-l0p85-bn-b128-s43/run.json) | 62.40 | 65.72 | 0.01 |

The original grid bottoms out at 0.1 and the extended grid at 0.000001. Estimates at a boundary remain sensitive to the grid. Compare matched settings and seeds. Scores reflect the fitted map and encoder together. The population and scoring changed from the [archived study](https://github.com/langotime/stable-ssl-losses/tree/776ff801804fd5f3159a0956c924f293eb5ca9ad/benchmarks/experiments/text-warm-bn-ln).

[Split and replay instructions](../../text/dataset-v2.md) · [All retrieval routes](../../reference/text_v2_runs.csv) · [Validation curves](../../reference/text_v2_sensitivity.csv)
