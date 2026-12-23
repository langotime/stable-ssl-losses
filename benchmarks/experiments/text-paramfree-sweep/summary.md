# How do fixed objectives perform with a pretrained encoder?

[Tested] Dataset v2 covers 10 runs in this series. Each directory contains training settings and pinned references to the eight weight snapshots and the final embedding bank. The [full report](../../text/results-v2.md) describes the untrained and lexical controls, paired comparisons and uncertainty.

## Retrieval by run

[Tested] Each number is the percentage of 1,024 technical descriptions that retrieve the matching MantisV2 signal among the top ten. Chance is 0.98%. The encoder trained on text only. Each map used 2,000 fit pairs and a separate 1,024 pairs to select the ridge penalty. The third column includes smaller penalties in a post hoc sensitivity check. Both columns use the same held-out gallery.

| Run | Original grid | Extended grid | Extended penalty |
|---|---:|---:|---:|
| [`warm-ccpr-exact-b1-bn-b128-s42`](warm-ccpr-exact-b1-bn-b128-s42/run.json) | 71.78 | 71.78 | 0.1 |
| [`warm-ccpr-exact-b1-ln-b128-s42`](warm-ccpr-exact-b1-ln-b128-s42/run.json) | 68.85 | 68.85 | 1 |
| [`warm-logdet-snr-bn-b128-s42`](warm-logdet-snr-bn-b128-s42/run.json) | 71.78 | 71.78 | 0.1 |
| [`warm-logdet-snr-ln-b128-s42`](warm-logdet-snr-ln-b128-s42/run.json) | 72.95 | 72.95 | 0.1 |
| [`warm-mmse-lw-bn-b128-s42`](warm-mmse-lw-bn-b128-s42/run.json) | 73.83 | 73.83 | 0.1 |
| [`warm-mmse-lw-ln-b128-s42`](warm-mmse-lw-ln-b128-s42/run.json) | 73.24 | 73.24 | 0.1 |
| [`warm-shared-gauss-bn-b128-s42`](warm-shared-gauss-bn-b128-s42/run.json) | 54.00 | 56.64 | 0.01 |
| [`warm-shared-gauss-ln-b128-s42`](warm-shared-gauss-ln-b128-s42/run.json) | 43.36 | 43.46 | 0.01 |
| [`warm-sigreg-hist-bn-b128-s42`](warm-sigreg-hist-bn-b128-s42/run.json) | 61.33 | 61.62 | 0.01 |
| [`warm-sigreg-hist-ln-b128-s42`](warm-sigreg-hist-ln-b128-s42/run.json) | 37.89 | 37.89 | 0.1 |

The original grid bottoms out at 0.1 and the extended grid at 0.000001. Estimates at a boundary remain sensitive to the grid. Compare matched settings and seeds. Scores reflect the fitted map and encoder together. The population and scoring changed from the [archived study](https://github.com/langotime/stable-ssl-losses/tree/776ff801804fd5f3159a0956c924f293eb5ca9ad/benchmarks/experiments/text-paramfree-sweep).

[Split and replay instructions](../../text/dataset-v2.md) · [All retrieval routes](../../reference/text_v2_runs.csv) · [Validation curves](../../reference/text_v2_sensitivity.csv)
