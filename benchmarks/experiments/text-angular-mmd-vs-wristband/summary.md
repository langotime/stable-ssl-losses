# How does Angular Log-MMD compare with its reference?

[Tested] Dataset v2 covers 6 runs in this series. Each directory contains training settings and pinned references to the eight weight snapshots and the final embedding bank. The [full report](../../text/results-v2.md) describes the untrained and lexical controls, paired comparisons and uncertainty.

## Retrieval by run

[Tested] Each number is the percentage of 1,024 technical descriptions that retrieve the matching MantisV2 signal among the top ten. Chance is 0.98%. The encoder trained on text only. Each map used 2,000 fit pairs and a separate 1,024 pairs to select the ridge penalty. The third column includes smaller penalties in a post hoc sensitivity check. Both columns use the same held-out gallery.

| Run | Original grid | Extended grid | Extended penalty |
|---|---:|---:|---:|
| [`warm-ang-mmd-bn-b128-s42`](warm-ang-mmd-bn-b128-s42/run.json) | 70.12 | 70.12 | 0.1 |
| [`warm-ang-mmd-bn-b32-s42`](warm-ang-mmd-bn-b32-s42/run.json) | 60.35 | 65.53 | 0.01 |
| [`warm-ang-mmd-ln-b128-s42`](warm-ang-mmd-ln-b128-s42/run.json) | 59.47 | 59.47 | 0.1 |
| [`warm-ang-mmd-ln-b32-s42`](warm-ang-mmd-ln-b32-s42/run.json) | 48.93 | 48.93 | 0.1 |
| [`warm-wristband-bn-b128-s42`](warm-wristband-bn-b128-s42/run.json) | 46.48 | 52.73 | 0.01 |
| [`warm-wristband-ln-b128-s42`](warm-wristband-ln-b128-s42/run.json) | 45.51 | 49.71 | 0.01 |

The original grid bottoms out at 0.1 and the extended grid at 0.000001. Estimates at a boundary remain sensitive to the grid. Compare matched settings and seeds. Scores reflect the fitted map and encoder together. The population and scoring changed from the [archived study](https://github.com/langotime/stable-ssl-losses/tree/776ff801804fd5f3159a0956c924f293eb5ca9ad/benchmarks/experiments/text-angular-mmd-vs-wristband).

[Split and replay instructions](../../text/dataset-v2.md) · [All retrieval routes](../../reference/text_v2_runs.csv) · [Validation curves](../../reference/text_v2_sensitivity.csv)
