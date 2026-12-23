# Does the preferred exponent change with initialization and training recipe?

[Tested] Dataset v2 covers 24 runs in this series. Each directory contains training settings and pinned references to the eight weight snapshots and the final embedding bank. The [full report](../../text/results-v2.md) describes the untrained and lexical controls, paired comparisons and uncertainty.

## Retrieval by run

[Tested] Each number is the percentage of 1,024 technical descriptions that retrieve the matching MantisV2 signal among the top ten. Chance is 0.98%. The encoder trained on text only. Each map used 2,000 fit pairs and a separate 1,024 pairs to select the ridge penalty. The third column includes smaller penalties in a post hoc sensitivity check. Both columns use the same held-out gallery.

| Run | Original grid | Extended grid | Extended penalty |
|---|---:|---:|---:|
| [`scratch-sigreg-p0p15-s42`](scratch-sigreg-p0p15-s42/run.json) | 18.65 | 44.43 | 0.0001 |
| [`scratch-sigreg-p0p15-s43`](scratch-sigreg-p0p15-s43/run.json) | 23.34 | 44.43 | 0.0001 |
| [`scratch-sigreg-p0p25-s42`](scratch-sigreg-p0p25-s42/run.json) | 63.77 | 68.26 | 0.01 |
| [`scratch-sigreg-p0p25-s43`](scratch-sigreg-p0p25-s43/run.json) | 63.87 | 67.87 | 0.01 |
| [`scratch-sigreg-p0p5-s42`](scratch-sigreg-p0p5-s42/run.json) | 60.84 | 66.80 | 0.0001 |
| [`scratch-sigreg-p0p5-s43`](scratch-sigreg-p0p5-s43/run.json) | 61.52 | 69.53 | 0.001 |
| [`scratch-swd-p0p15-s42`](scratch-swd-p0p15-s42/run.json) | 47.17 | 59.57 | 0.001 |
| [`scratch-swd-p0p15-s43`](scratch-swd-p0p15-s43/run.json) | 40.04 | 57.13 | 0.001 |
| [`scratch-swd-p0p25-s42`](scratch-swd-p0p25-s42/run.json) | 63.09 | 66.99 | 0.01 |
| [`scratch-swd-p0p25-s43`](scratch-swd-p0p25-s43/run.json) | 64.06 | 65.62 | 0.01 |
| [`scratch-swd-p0p5-s42`](scratch-swd-p0p5-s42/run.json) | 52.34 | 62.70 | 1e-06 |
| [`scratch-swd-p0p5-s43`](scratch-swd-p0p5-s43/run.json) | 58.79 | 66.41 | 0.001 |
| [`warm-sigreg-p0p15-s42`](warm-sigreg-p0p15-s42/run.json) | 42.77 | 46.58 | 0.01 |
| [`warm-sigreg-p0p15-s43`](warm-sigreg-p0p15-s43/run.json) | 16.60 | 39.94 | 0.0001 |
| [`warm-sigreg-p0p25-s42`](warm-sigreg-p0p25-s42/run.json) | 62.40 | 64.94 | 0.01 |
| [`warm-sigreg-p0p25-s43`](warm-sigreg-p0p25-s43/run.json) | 65.53 | 68.16 | 0.01 |
| [`warm-sigreg-p0p5-s42`](warm-sigreg-p0p5-s42/run.json) | 68.75 | 68.75 | 0.1 |
| [`warm-sigreg-p0p5-s43`](warm-sigreg-p0p5-s43/run.json) | 69.73 | 69.73 | 0.1 |
| [`warm-swd-p0p15-s42`](warm-swd-p0p15-s42/run.json) | 47.66 | 50.98 | 0.01 |
| [`warm-swd-p0p15-s43`](warm-swd-p0p15-s43/run.json) | 55.18 | 57.91 | 0.01 |
| [`warm-swd-p0p25-s42`](warm-swd-p0p25-s42/run.json) | 62.50 | 65.04 | 0.01 |
| [`warm-swd-p0p25-s43`](warm-swd-p0p25-s43/run.json) | 65.82 | 67.48 | 0.01 |
| [`warm-swd-p0p5-s42`](warm-swd-p0p5-s42/run.json) | 69.14 | 70.31 | 0.01 |
| [`warm-swd-p0p5-s43`](warm-swd-p0p5-s43/run.json) | 68.85 | 68.85 | 0.1 |

The original grid bottoms out at 0.1 and the extended grid at 0.000001. Estimates at a boundary remain sensitive to the grid. Compare matched settings and seeds. Scores reflect the fitted map and encoder together. The population and scoring changed from the [archived study](https://github.com/langotime/stable-ssl-losses/tree/776ff801804fd5f3159a0956c924f293eb5ca9ad/benchmarks/experiments/text-spherical-p-flip).

[Split and replay instructions](../../text/dataset-v2.md) · [All retrieval routes](../../reference/text_v2_runs.csv) · [Validation curves](../../reference/text_v2_sensitivity.csv)
