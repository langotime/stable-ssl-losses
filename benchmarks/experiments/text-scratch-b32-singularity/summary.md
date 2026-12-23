# What happens with a small batch and a wide projector?

[Tested] Dataset v2 covers 19 runs in this series. Each directory contains training settings and pinned references to the eight weight snapshots and the final embedding bank. The [full report](../../text/results-v2.md) describes the untrained and lexical controls, paired comparisons and uncertainty.

## Retrieval by run

[Tested] Each number is the percentage of 1,024 technical descriptions that retrieve the matching MantisV2 signal among the top ten. Chance is 0.98%. The encoder trained on text only. Each map used 2,000 fit pairs and a separate 1,024 pairs to select the ridge penalty. The third column includes smaller penalties in a post hoc sensitivity check. Both columns use the same held-out gallery.

| Run | Original grid | Extended grid | Extended penalty |
|---|---:|---:|---:|
| [`scratch-b128-ang-mmd-bn-s42`](scratch-b128-ang-mmd-bn-s42/run.json) | 65.72 | 69.04 | 0.01 |
| [`scratch-b128-ang-mmd-ln-s42`](scratch-b128-ang-mmd-ln-s42/run.json) | 58.20 | 61.23 | 0.01 |
| [`scratch-b128-infonce-bn-s42`](scratch-b128-infonce-bn-s42/run.json) | 65.23 | 66.80 | 0.01 |
| [`scratch-b128-wristband-bn-s42`](scratch-b128-wristband-bn-s42/run.json) | 2.15 | 2.54 | 0.001 |
| [`scratch-b128-wristband-ln-s42`](scratch-b128-wristband-ln-s42/run.json) | 8.20 | 28.42 | 1e-05 |
| [`scratch-b32-ccpr-c0p01-ln-s42`](scratch-b32-ccpr-c0p01-ln-s42/run.json) | 63.48 | 64.65 | 0.01 |
| [`scratch-b32-ccpr-const-tan-bd-ln-s42`](scratch-b32-ccpr-const-tan-bd-ln-s42/run.json) | 65.92 | 68.85 | 0.01 |
| [`scratch-b32-ccpr-exact-b1-ln-s42`](scratch-b32-ccpr-exact-b1-ln-s42/run.json) | 65.53 | 68.65 | 0.001 |
| [`scratch-b32-ccpr-inv-d-ln-s42`](scratch-b32-ccpr-inv-d-ln-s42/run.json) | 57.23 | 59.67 | 0.01 |
| [`scratch-b32-ccpr-inv-min-bd-ln-s42`](scratch-b32-ccpr-inv-min-bd-ln-s42/run.json) | 64.84 | 66.41 | 0.01 |
| [`scratch-b32-ccpr-inv-sqrt-bd-ln-s42`](scratch-b32-ccpr-inv-sqrt-bd-ln-s42/run.json) | 62.89 | 63.38 | 0.0001 |
| [`scratch-b32-infonce-ln-s42`](scratch-b32-infonce-ln-s42/run.json) | 27.15 | 40.33 | 0.001 |
| [`scratch-b32-logdet-snr-ln-s42`](scratch-b32-logdet-snr-ln-s42/run.json) | 66.80 | 71.19 | 0.01 |
| [`scratch-b32-mmse-lw-ln-s42`](scratch-b32-mmse-lw-ln-s42/run.json) | 65.72 | 70.61 | 0.01 |
| [`scratch-b32-shared-gauss-ln-s42`](scratch-b32-shared-gauss-ln-s42/run.json) | 1.17 | 1.17 | 1e-05 |
| [`scratch-b32-sigreg-hist-ln-s42`](scratch-b32-sigreg-hist-ln-s42/run.json) | 38.28 | 48.54 | 0.001 |
| [`scratch-b32-unshrunk-mmse-ln-s42`](scratch-b32-unshrunk-mmse-ln-s42/run.json) | 0.98 | 1.46 | 1e-05 |
| [`warm-b128-infonce-bn-s42`](warm-b128-infonce-bn-s42/run.json) | 62.11 | 67.38 | 0.01 |
| [`warm-b128-infonce-ln-s42`](warm-b128-infonce-ln-s42/run.json) | 63.09 | 62.30 | 0.01 |

The original grid bottoms out at 0.1 and the extended grid at 0.000001. Estimates at a boundary remain sensitive to the grid. Compare matched settings and seeds. Scores reflect the fitted map and encoder together. The population and scoring changed from the [archived study](https://github.com/langotime/stable-ssl-losses/tree/776ff801804fd5f3159a0956c924f293eb5ca9ad/benchmarks/experiments/text-scratch-b32-singularity).

[Split and replay instructions](../../text/dataset-v2.md) · [All retrieval routes](../../reference/text_v2_runs.csv) · [Validation curves](../../reference/text_v2_sensitivity.csv)
