# How does the CC-PR floor interact with width and batch size?

[Tested] Dataset v2 covers 16 runs in this series. Each directory contains training settings and pinned references to the eight weight snapshots and the final embedding bank. The [full report](../../text/results-v2.md) describes the untrained and lexical controls, paired comparisons and uncertainty.

## Retrieval by run

[Tested] Each number is the percentage of 1,024 technical descriptions that retrieve the matching MantisV2 signal among the top ten. Chance is 0.98%. The encoder trained on text only. Each map used 2,000 fit pairs and a separate 1,024 pairs to select the ridge penalty. The third column includes smaller penalties in a post hoc sensitivity check. Both columns use the same held-out gallery.

| Run | Original grid | Extended grid | Extended penalty |
|---|---:|---:|---:|
| [`bn-d1024-b128-inv-d-s42`](bn-d1024-b128-inv-d-s42/run.json) | 7.23 | 24.41 | 1e-05 |
| [`bn-d256-b128-inv-d-s42`](bn-d256-b128-inv-d-s42/run.json) | 62.11 | 70.02 | 1e-05 |
| [`bn-d256-b32-inv-d-s42`](bn-d256-b32-inv-d-s42/run.json) | 0.98 | 8.20 | 1e-06 |
| [`bn-d64-b128-inv-d-s42`](bn-d64-b128-inv-d-s42/run.json) | 69.43 | 69.73 | 0.001 |
| [`ln-d1024-b128-c0p01-s42`](ln-d1024-b128-c0p01-s42/run.json) | 66.80 | 68.85 | 0.01 |
| [`ln-d1024-b128-exact-b1-s42`](ln-d1024-b128-exact-b1-s42/run.json) | 65.53 | 67.09 | 0.01 |
| [`ln-d1024-b128-inv-d-s42`](ln-d1024-b128-inv-d-s42/run.json) | 52.15 | 50.59 | 0.01 |
| [`ln-d1024-b32-c0p01-s42`](ln-d1024-b32-c0p01-s42/run.json) | 60.35 | 60.84 | 0.01 |
| [`ln-d1024-b32-exact-b1-s42`](ln-d1024-b32-exact-b1-s42/run.json) | 64.16 | 66.41 | 0.01 |
| [`ln-d1024-b32-inv-d-s42`](ln-d1024-b32-inv-d-s42/run.json) | 47.46 | 49.71 | 0.01 |
| [`ln-d1024-b512-c0p01-s42`](ln-d1024-b512-c0p01-s42/run.json) | 67.58 | 69.34 | 0.01 |
| [`ln-d1024-b512-inv-d-s42`](ln-d1024-b512-inv-d-s42/run.json) | 59.38 | 59.38 | 0.1 |
| [`ln-d256-b128-c0p01-s42`](ln-d256-b128-c0p01-s42/run.json) | 67.29 | 68.95 | 0.001 |
| [`ln-d256-b128-inv-d-s42`](ln-d256-b128-inv-d-s42/run.json) | 63.87 | 64.16 | 0.01 |
| [`ln-d64-b128-c0p01-s42`](ln-d64-b128-c0p01-s42/run.json) | 67.09 | 69.82 | 0.01 |
| [`ln-d64-b128-inv-d-s42`](ln-d64-b128-inv-d-s42/run.json) | 64.94 | 67.87 | 0.01 |

The original grid bottoms out at 0.1 and the extended grid at 0.000001. Estimates at a boundary remain sensitive to the grid. Compare matched settings and seeds. Scores reflect the fitted map and encoder together. The population and scoring changed from the [archived study](https://github.com/langotime/stable-ssl-losses/tree/776ff801804fd5f3159a0956c924f293eb5ca9ad/benchmarks/experiments/text-ccpr-width-batch-scaling).

[Split and replay instructions](../../text/dataset-v2.md) · [All retrieval routes](../../reference/text_v2_runs.csv) · [Validation curves](../../reference/text_v2_sensitivity.csv)
