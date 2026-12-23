# How sensitive is CC-PR to its denominator floor?

[Tested] Dataset v2 covers 6 runs in this series. Each directory contains training settings and pinned references to the eight weight snapshots and the final embedding bank. The [full report](../../text/results-v2.md) describes the untrained and lexical controls, paired comparisons and uncertainty.

## Retrieval by run

[Tested] Each number is the percentage of 1,024 technical descriptions that retrieve the matching MantisV2 signal among the top ten. Chance is 0.98%. The encoder trained on text only. Each map used 2,000 fit pairs and a separate 1,024 pairs to select the ridge penalty. The third column includes smaller penalties in a post hoc sensitivity check. Both columns use the same held-out gallery.

| Run | Original grid | Extended grid | Extended penalty |
|---|---:|---:|---:|
| [`warm-ln-b32-c0p01-s42`](warm-ln-b32-c0p01-s42/run.json) | 58.98 | 58.98 | 0.1 |
| [`warm-ln-b32-const-tan-bd-s42`](warm-ln-b32-const-tan-bd-s42/run.json) | 64.84 | 64.84 | 0.1 |
| [`warm-ln-b32-exact-b1-s42`](warm-ln-b32-exact-b1-s42/run.json) | 69.53 | 69.53 | 0.1 |
| [`warm-ln-b32-inv-d-s42`](warm-ln-b32-inv-d-s42/run.json) | 55.86 | 55.86 | 1 |
| [`warm-ln-b32-inv-min-bd-s42`](warm-ln-b32-inv-min-bd-s42/run.json) | 67.19 | 67.19 | 0.1 |
| [`warm-ln-b32-inv-sqrt-bd-s42`](warm-ln-b32-inv-sqrt-bd-s42/run.json) | 60.35 | 60.35 | 1 |

The original grid bottoms out at 0.1 and the extended grid at 0.000001. Estimates at a boundary remain sensitive to the grid. Compare matched settings and seeds. Scores reflect the fitted map and encoder together. The population and scoring changed from the [archived study](https://github.com/langotime/stable-ssl-losses/tree/776ff801804fd5f3159a0956c924f293eb5ca9ad/benchmarks/experiments/text-ccpr-floor).

[Split and replay instructions](../../text/dataset-v2.md) · [All retrieval routes](../../reference/text_v2_runs.csv) · [Validation curves](../../reference/text_v2_sensitivity.csv)
