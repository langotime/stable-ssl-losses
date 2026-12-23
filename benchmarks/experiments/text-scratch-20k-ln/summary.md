# How do corpus composition and twin placement affect the two spherical objectives?

[Tested] Dataset v2 covers 36 runs in this series. Each directory contains training settings and pinned references to the eight weight snapshots and the final embedding bank. The [full report](../../text/results-v2.md) describes the untrained and lexical controls, paired comparisons and uncertainty.

## Retrieval by run

[Tested] Each number is the percentage of 1,024 technical descriptions that retrieve the matching MantisV2 signal among the top ten. Chance is 0.98%. The encoder trained on text only. Each map used 2,000 fit pairs and a separate 1,024 pairs to select the ridge penalty. The third column includes smaller penalties in a post hoc sensitivity check. Both columns use the same held-out gallery.

| Run | Original grid | Extended grid | Extended penalty |
|---|---:|---:|---:|
| [`all-axes-adjacent-25pct-sph-log-sigreg-s42`](all-axes-adjacent-25pct-sph-log-sigreg-s42/run.json) | 1.95 | 2.73 | 0.0001 |
| [`all-axes-adjacent-25pct-sph-log-sigreg-s43`](all-axes-adjacent-25pct-sph-log-sigreg-s43/run.json) | 0.98 | 1.27 | 1e-06 |
| [`all-axes-adjacent-25pct-sph-log-swd-s42`](all-axes-adjacent-25pct-sph-log-swd-s42/run.json) | 30.66 | 35.94 | 0.0001 |
| [`all-axes-adjacent-25pct-sph-log-swd-s43`](all-axes-adjacent-25pct-sph-log-swd-s43/run.json) | 39.16 | 43.26 | 0.001 |
| [`all-axes-adjacent-50pct-sph-log-sigreg-s42`](all-axes-adjacent-50pct-sph-log-sigreg-s42/run.json) | 23.83 | 24.51 | 0.0001 |
| [`all-axes-adjacent-50pct-sph-log-sigreg-s43`](all-axes-adjacent-50pct-sph-log-sigreg-s43/run.json) | 18.55 | 19.14 | 0.001 |
| [`all-axes-adjacent-50pct-sph-log-swd-s42`](all-axes-adjacent-50pct-sph-log-swd-s42/run.json) | 35.74 | 39.26 | 0.001 |
| [`all-axes-adjacent-50pct-sph-log-swd-s43`](all-axes-adjacent-50pct-sph-log-swd-s43/run.json) | 32.13 | 34.28 | 0.001 |
| [`all-axes-samebatch-25pct-sph-log-sigreg-s42`](all-axes-samebatch-25pct-sph-log-sigreg-s42/run.json) | 19.04 | 22.07 | 0.0001 |
| [`all-axes-samebatch-25pct-sph-log-sigreg-s43`](all-axes-samebatch-25pct-sph-log-sigreg-s43/run.json) | 17.29 | 19.43 | 0.01 |
| [`all-axes-samebatch-25pct-sph-log-swd-s42`](all-axes-samebatch-25pct-sph-log-swd-s42/run.json) | 48.14 | 57.62 | 1e-05 |
| [`all-axes-samebatch-25pct-sph-log-swd-s43`](all-axes-samebatch-25pct-sph-log-swd-s43/run.json) | 39.84 | 44.34 | 0.001 |
| [`all-axes-samebatch-50pct-sph-log-sigreg-s42`](all-axes-samebatch-50pct-sph-log-sigreg-s42/run.json) | 25.59 | 27.25 | 0.0001 |
| [`all-axes-samebatch-50pct-sph-log-sigreg-s43`](all-axes-samebatch-50pct-sph-log-sigreg-s43/run.json) | 33.50 | 37.70 | 0.0001 |
| [`all-axes-samebatch-50pct-sph-log-swd-s42`](all-axes-samebatch-50pct-sph-log-swd-s42/run.json) | 35.35 | 40.14 | 0.0001 |
| [`all-axes-samebatch-50pct-sph-log-swd-s43`](all-axes-samebatch-50pct-sph-log-swd-s43/run.json) | 45.51 | 54.98 | 1e-05 |
| [`all-axes-singletons-25pct-sph-log-sigreg-s42`](all-axes-singletons-25pct-sph-log-sigreg-s42/run.json) | 20.90 | 29.00 | 1e-05 |
| [`all-axes-singletons-25pct-sph-log-sigreg-s43`](all-axes-singletons-25pct-sph-log-sigreg-s43/run.json) | 18.95 | 20.02 | 0.0001 |
| [`all-axes-singletons-25pct-sph-log-swd-s42`](all-axes-singletons-25pct-sph-log-swd-s42/run.json) | 50.88 | 58.59 | 0.001 |
| [`all-axes-singletons-25pct-sph-log-swd-s43`](all-axes-singletons-25pct-sph-log-swd-s43/run.json) | 36.43 | 40.33 | 0.0001 |
| [`all-axes-singletons-50pct-sph-log-sigreg-s42`](all-axes-singletons-50pct-sph-log-sigreg-s42/run.json) | 17.87 | 18.95 | 1e-05 |
| [`all-axes-singletons-50pct-sph-log-sigreg-s43`](all-axes-singletons-50pct-sph-log-sigreg-s43/run.json) | 23.05 | 25.98 | 0.0001 |
| [`all-axes-singletons-50pct-sph-log-swd-s42`](all-axes-singletons-50pct-sph-log-swd-s42/run.json) | 49.80 | 52.25 | 1e-05 |
| [`all-axes-singletons-50pct-sph-log-swd-s43`](all-axes-singletons-50pct-sph-log-swd-s43/run.json) | 44.53 | 49.71 | 0.001 |
| [`base-20k-sph-log-sigreg-s42`](base-20k-sph-log-sigreg-s42/run.json) | 24.51 | 25.59 | 0.01 |
| [`base-20k-sph-log-sigreg-s43`](base-20k-sph-log-sigreg-s43/run.json) | 19.82 | 19.04 | 0.001 |
| [`base-20k-sph-log-swd-s42`](base-20k-sph-log-swd-s42/run.json) | 46.58 | 52.93 | 0.0001 |
| [`base-20k-sph-log-swd-s43`](base-20k-sph-log-swd-s43/run.json) | 34.86 | 38.57 | 0.001 |
| [`base-plus-generic-25pct-sph-log-sigreg-s42`](base-plus-generic-25pct-sph-log-sigreg-s42/run.json) | 22.07 | 25.68 | 1e-05 |
| [`base-plus-generic-25pct-sph-log-sigreg-s43`](base-plus-generic-25pct-sph-log-sigreg-s43/run.json) | 16.41 | 17.58 | 1e-05 |
| [`base-plus-generic-25pct-sph-log-swd-s42`](base-plus-generic-25pct-sph-log-swd-s42/run.json) | 38.87 | 44.43 | 1e-06 |
| [`base-plus-generic-25pct-sph-log-swd-s43`](base-plus-generic-25pct-sph-log-swd-s43/run.json) | 42.97 | 50.88 | 0.0001 |
| [`seen-axes-samebatch-25pct-sph-log-sigreg-s42`](seen-axes-samebatch-25pct-sph-log-sigreg-s42/run.json) | 21.68 | 23.73 | 0.001 |
| [`seen-axes-samebatch-25pct-sph-log-sigreg-s43`](seen-axes-samebatch-25pct-sph-log-sigreg-s43/run.json) | 21.00 | 21.00 | 0.01 |
| [`seen-axes-samebatch-25pct-sph-log-swd-s42`](seen-axes-samebatch-25pct-sph-log-swd-s42/run.json) | 35.74 | 39.55 | 1e-06 |
| [`seen-axes-samebatch-25pct-sph-log-swd-s43`](seen-axes-samebatch-25pct-sph-log-swd-s43/run.json) | 48.24 | 52.44 | 0.001 |

The original grid bottoms out at 0.1 and the extended grid at 0.000001. Estimates at a boundary remain sensitive to the grid. Compare matched settings and seeds. Scores reflect the fitted map and encoder together. The population and scoring changed from the [archived study](https://github.com/langotime/stable-ssl-losses/tree/776ff801804fd5f3159a0956c924f293eb5ca9ad/benchmarks/experiments/text-scratch-20k-ln).

[Split and replay instructions](../../text/dataset-v2.md) · [All retrieval routes](../../reference/text_v2_runs.csv) · [Validation curves](../../reference/text_v2_sensitivity.csv)
