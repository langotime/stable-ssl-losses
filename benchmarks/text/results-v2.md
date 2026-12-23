# Text benchmarks on Dataset v2.0

**Completed training and CPU replay · 175 of 175 active runs** · [Base release and split contract](dataset-v2.md) · [Resolved training configurations](../configs/text_v2.json) · [Scores per run](../reference/text_v2_runs.csv) · [Paired comparisons](../reference/text_v2_paired.csv)

[Tested] We retrained all 139 short runs across eight studies and all 36 long runs in the ninth. Six extra step-zero controls are listed separately. The 16 superseded runs stay retired. The [v1 archive](https://github.com/langotime/stable-ssl-losses/tree/776ff80/benchmarks) remains available. The [current catalog](../README.md) uses Dataset v2.

[Checkpoints](https://huggingface.co/langotime/stable-ssl-losses-text-checkpoints-v2/tree/e6c7df3386ec51da812ad7c10278af65491cc11c) · [Embedding banks](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings-v2/tree/df05720b6c4566dd4017dd84ce23968828929237) · [All 181 records](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings-v2/blob/df05720b6c4566dd4017dd84ce23968828929237/manifest.json)

[Tested] Spherical log-SWD scored above spherical log-SIGReg for both seeds in every long scratch recipe under both penalty grids. This ordering held even when the base model trained with SWD failed to separate clearly from an untrained encoder or a lexical control. The effect of placing similar examples in the same batch varied across seeds. The short pretrained comparison remained inconclusive.

## A wider validation grid changes the interpretation

[Tested] Spherical log-SWD consistently outscored spherical log-SIGReg in the long base experiment. That comparison alone does not show a benefit from training. With a wider penalty grid, the untrained small encoder and a bag-of-words baseline both scored above trained SWD on average. The paired differences between SWD and these two controls were unresolved. Both trained models scored below the controls on this grid. Intervals below condition on the observed gallery, fitted maps and seeds. The two warm losses both improved over untouched pretrained BERT.

| Technical description to MantisV2 | Original grid | Extended grid | Extended SWD minus row, points [95% interval] |
|---|---:|---:|---:|
| Scratch, spherical log-SWD | 40.72% | 45.75% | — |
| Scratch, spherical log-SIGReg | 22.17% | 22.31% | +23.44 [20.70, 26.17] |
| Untrained small backbone | 25.00% | 47.51% | −1.76 [−5.18, 1.76] |
| TF-IDF, compared with scratch | 46.78% | 46.78% | −1.03 [−4.64, 2.78] |
| Warm, spherical log-SWD | 68.75% | 68.75% | — |
| Warm, spherical log-SIGReg | 68.16% | 69.58% | −0.83 [−2.44, 0.88] |
| Untouched pretrained BERT | 37.11% | 44.43% | +24.32 [21.24, 27.54] |

[Tested] Against TF-IDF, scratch SWD gained 8.11 points [3.52, 12.70] on familiar combinations and lost 10.16 [−15.04, −5.08] on novel ones under the extended grid. The latter comparison varied substantially by seed (−1.37 and −18.95). The untrained small control selected 0.001 for both seeds. The original grid stopped at 0.1 and understated how well a fitted map could use those features. A score here describes a representation **with its fitted map**.

The extended grid is a post hoc sensitivity check, added after the interim test scores were available, for technical descriptions to MantisV2 only. It was added after seeing 140 of 143 trained runs choose the original lower boundary. The CPU check recovered the same validation maximum, penalty and test score for all 181 encoder records on the original grid. It then allowed five more powers of ten from 0.01 through 0.000001, using the same validation rule and preserving earlier choices on ties. In the complete matrix, 171 of 175 trainings selected the original lower boundary. On the extended grid 136 selected a smaller penalty and nine had a tie at the validation maximum. The median within-run change in test recall was +2.54 percentage points. Five trained runs still selected the lowest available penalty. Their optima remain unresolved. These were the 256-wide BatchNorm CC-PR run at batch size 32, short scratch SWD with p = 0.50, long SWD with 25% generic examples or three-axis twins (all seed 42) and long SIGReg with 25% adjacent twins (seed 43). Seven of 50 mean differences changed sign, including the warm loss comparison, scratch SWD versus initialization and the short scratch SIGReg exponent comparison. The other four compare a mixture with its base (50% same-batch SWD, 25% and 50% singleton SIGReg and 25% three-axis SIGReg). Treat all seven as unresolved. The validation and test galleries are disjoint. The two grids were applied to all controls and trained models for this route.

- [Validation curves and test scores](../reference/text_v2_sensitivity.csv) use dense float64 ridge with an intercept and a Cholesky solve. One shared permutation of fit targets (seed 421) for the six controls, eight models in the two loss comparisons and TF-IDF gave 0.49% to 1.76% recall against 0.98% chance on the extended grid. This checks for gross alignment errors. A single permutation does not define a null distribution.
- [Extended contrasts](../reference/text_v2_sensitivity_paired.csv) include both seeds where available. [TF-IDF comparisons](../reference/text_v2_lexical.csv) reuse the same mapping procedure and splits with up to 4,096 word features fit on the SSL texts. Independently solving the centered TF-IDF map by SVD reproduced the selected penalty and test score.
- The base and exponent tables use the **original grid**. The corpus and placement tables show both grids. All intervals are unadjusted estimates of query uncertainty. All scores are exploratory. Keep both grids visible when using these results.

## Retrieval from a technical description

[Tested] Each number below is the percentage of queries whose matching signal is among the first ten of 1,024 candidates, using frozen MantisV2 features. For every comparison subtract the second method from the first. The two rightmost columns show percentage points. The 95% intervals describe query variation with the gallery, neighbors, fitted maps and seeds fixed.

| Matched methods | First | Second | Difference [95% interval] | Seeds 42, 43 |
|---|---:|---:|---:|---:|
| Small BERT from scratch, 20,000 steps, spherical log-SWD vs spherical log-SIGReg | 40.72 | 22.17 | +18.55 [16.02, 21.24] | +22.07, +15.04 |
| Same SWD vs untrained small backbone | 40.72 | 25.00 | +15.72 [12.79, 18.55] | +22.95, +8.50 |
| Same SIGReg vs untrained small backbone | 22.17 | 25.00 | −2.83 [−5.81, 0.05] | +0.88, −6.54 |
| Pretrained BERT-base, 1,000 steps, spherical log-SWD vs spherical log-SIGReg | 68.75 | 68.16 | +0.59 [−0.63, 1.81] | +0.59, +0.59 |

[Tested] For the long base comparison, SWD led on novel combinations (35.84% vs 19.43%, +16.41 points [13.28, 19.73]) and familiar ones (45.61% vs 24.90%, +20.70 [17.38, 24.02]). Familiar combinations occur in both SSL and map fitting. Distinct texts and waveforms are used throughout. The pooled direction also held with plain descriptions (+19.14 points), cosine scoring without neighborhood correction (+14.16) and the FFT anchor (+5.13). Mean backbone effective rank was 85.0 vs 54.3. This reproduces the direction of the historical base comparison.

[Tested] The warm comparison is inconclusive. Untouched pretrained BERT scored 37.11% and randomly initialized BERT-base averaged 37.89%. The long and warm comparisons both used batch size 128 but differ in width, normalization, duration and optimization. They cannot isolate the effect of pretraining. A single small-batch run from scratch showed a failure mode worth retaining in the record. Without shrinkage MMSE reached 0.98% (chance) with backbone effective rank 1.13. With shrinkage it reached 65.72% (+64.75 points [61.33, 68.16], seed 42).

## How do the long comparisons change with the training corpus?

[Tested] Each row compares the same two spherical losses after 20,000 steps from scratch with LayerNorm and batch size 128. Percentages in the first column give the share of [supplemental training examples](dataset-v2.md#rebuilding-the-text-matrix) per batch. The two scores are mean recall at ten in percent for SWD and SIGReg, in that order. Differences are SWD minus SIGReg in percentage points with 95% intervals. Calculations use unrounded scores.

| Training mixture | Original SWD / SIGReg | Difference | Extended SWD / SIGReg | Difference | Extended differences by seed |
|---|---:|---:|---:|---:|---:|
| Base only | 40.72 / 22.17 | +18.55 [16.02, 21.24] | 45.75 / 22.31 | +23.44 [20.70, 26.17] | +27.34, +19.53 |
| Generic, 25% | 40.92 / 19.24 | +21.68 [19.43, 24.07] | 47.66 / 21.63 | +26.03 [23.49, 28.71] | +18.75, +33.30 |
| Single examples, 25% | 43.65 / 19.92 | +23.73 [21.00, 26.27] | 49.46 / 24.51 | +24.95 [22.17, 27.64] | +29.59, +20.31 |
| Single examples, 50% | 47.17 / 20.46 | +26.71 [24.17, 29.49] | 50.98 / 22.46 | +28.52 [25.49, 31.30] | +33.30, +23.73 |
| Three axes, together, 25% | 41.99 / 21.34 | +20.65 [18.50, 22.95] | 46.00 / 22.36 | +23.63 [21.24, 26.03] | +15.82, +31.45 |
| All axes, together, 25% | 43.99 / 18.16 | +25.83 [23.19, 28.52] | 50.98 / 20.75 | +30.22 [27.34, 33.06] | +35.55, +24.90 |
| All axes, adjacent, 25% | 34.91 / 1.46 | +33.45 [30.66, 36.18] | 39.60 / 2.00 | +37.60 [34.81, 40.14] | +33.20, +41.99 |
| All axes, together, 50% | 40.43 / 29.54 | +10.89 [8.15, 13.53] | 47.56 / 32.47 | +15.09 [12.30, 17.68] | +12.89, +17.29 |
| All axes, adjacent, 50% | 33.94 / 21.19 | +12.74 [10.60, 14.99] | 36.77 / 21.83 | +14.94 [12.50, 17.38] | +14.75, +15.14 |

[Tested] The largest gap occurred when twins filled 25% of each batch and their members occupied adjacent steps. Here SIGReg scored 1.95% and 0.98% on the original grid against 0.98% chance. The corresponding effective ranks were 2.36 and 1.11, versus 48.37 and 43.92 for same-batch SIGReg. The extended grid gave 2.73% and 1.27%, with seed 43 at the new lower boundary. These results show severe concentration and poor final-layer retrieval. Layer four still reached 15.53% and 19.24% for technical-to-plain text retrieval. The observations establish neither complete collapse nor its cause. This large gap partly reflects a weak comparator. SWD in that adjacent condition also trailed base SWD on average by 6.15 points on the extended grid (95% interval −8.45 to −3.71, seeds −16.99 and +4.69).

### Where should the two members of a pair go?

[Tested] Each comparison below uses the same all-axis twin pool. Each twin changes one factor. Over the two-step window both variants see the same members, caption choices and masks. The updates, within-batch composition and possibly dropout differ. Subtract the result with members in adjacent batches from the result with members together. Units are percentage points.

| Loss and twin share | Original difference [95% interval] | Seeds 42, 43 | Extended difference [95% interval] | Seeds 42, 43 |
|---|---:|---:|---:|---:|
| SWD, 25% | +9.08 [7.18, 11.18] | +17.48, +0.68 | +11.38 [9.18, 13.57] | +21.68, +1.07 |
| SIGReg, 25% | +16.70 [14.50, 18.95] | +17.09, +16.31 | +18.75 [16.55, 21.24] | +19.34, +18.16 |
| SWD, 50% | +6.49 [4.30, 8.64] | −0.39, +13.38 | +10.79 [8.20, 13.28] | +0.88, +20.70 |
| SIGReg, 50% | +8.35 [6.40, 10.25] | +1.76, +14.94 | +10.64 [8.59, 12.65] | +2.73, +18.55 |

[Tested] All four means favored putting the pair together. The size varied widely, and for SWD at 50% one seed changed sign with the grid. The comparison to the base is a separate question. For example, SWD with 25% same-batch twins gained 5.22 points over base on the extended grid [3.08, 7.57]. The 50% singleton mixture also gained 5.22 [2.54, 7.86]. Changes in base exposure, style diversity, class and background frequencies prevent attributing these gains to twins alone. The lexical baseline used the base corpus only. Treat comparisons across mixtures as exploratory.

### Comparison with training-free controls

[Tested] The [72 control comparisons](../reference/text_v2_controls.csv) cover both grids, both losses and all nine recipes against the same two references. The initial backbone is matched by seed. Among 36 comparisons per grid, the original intervals lay above zero in 10 and below zero in 22. Extended intervals lay above zero in four and below zero in 22. These pointwise counts have no adjustment for selecting examples or making multiple comparisons. The TF-IDF vocabulary is fixed to the base training split even for supplemental mixtures. These are exploratory comparisons on a shared gallery with overlapping training exposures. The nine recipes do not give nine independent replications.

[Tested] With 50% single examples, SWD scored 50.98% on the extended grid, up 3.47 points [0.20, 6.79] from initialization (seeds +4.30, +2.64) and 4.20 [0.44, 7.86] from base-only TF-IDF (+5.47, +2.93). On the original grid the corresponding differences were +22.17 [18.80, 25.44] and +0.39 [−2.88, 3.81]. The latter comparison split by seed (+3.03, −2.25). SWD with 25% same-batch all-axis twins also scored 50.98% on the extended grid, but the two seeds disagreed against both controls. The tied mean alone gives little guidance for choosing a recipe.

## Does the preferred exponent depend on the training recipe?

[Tested] In the separate short BatchNorm sweep at batch size 128, changing the exponent from 0.25 to 0.50 improved technical-to-Mantis recall for the warm recipe and reduced it for the scratch recipe. Both seeds agreed within each comparison. Under this grid the result retains the direction of the [historical comparison](https://github.com/langotime/stable-ssl-losses/blob/776ff801804fd5f3159a0956c924f293eb5ca9ad/benchmarks/experiments/text-spherical-p-flip/summary.md) for this task. It does not establish the same rule for other schedules, modalities or longer runs.

| Spherical loss and recipe | p = 0.50 | p = 0.25 | Difference in points [95% interval] | Seeds 42, 43 |
|---|---:|---:|---:|---:|
| log-SWD, warm, 1,000 steps | 68.99 | 64.16 | +4.83 [3.08, 6.59] | +6.64, +3.03 |
| log-SWD, scratch, 1,500 steps | 55.57 | 63.57 | −8.01 [−10.25, −5.91] | −10.74, −5.27 |
| log-SIGReg, warm, 1,000 steps | 69.24 | 63.96 | +5.27 [3.56, 7.03] | +6.35, +4.20 |
| log-SIGReg, scratch, 1,500 steps | 61.18 | 63.82 | −2.64 [−4.39, −0.83] | −2.93, −2.34 |

[Tested] With the extended grid the warm differences remained positive for SWD (+3.32 [1.32, 5.32]) and SIGReg (+2.69 [0.73, 4.59]). The scratch differences became uncertain for both SWD (−1.76 [−3.86, 0.34]) and SIGReg (+0.10 [−1.81, 1.90]). The two scratch seeds disagreed on the direction for each loss. Treat 0.25 as a candidate for short scratch BatchNorm training and compare it with 0.50 on validation. The apparent reversal depends on how the map is fit.

## What the scores measure

[Tested] Technical-to-plain retrieval is often near its ceiling. Among 175 trained runs, 109 reached at least 99% recall at ten. Long base SWD and SIGReg averaged 99.90% and 73.93%. Both warm variants averaged 99.66%. An untrained small backbone reached 85.50% and a 4,096-feature TF-IDF baseline fit on SSL alone reached 63.77%. Almost all test descriptions share eight-word spans with training or fit descriptions. Exact deduplication therefore leaves substantial lexical overlap. These results cannot establish language understanding, global isometry or the size or direction of historical bias.

## Reproduction and uncertainty

- [Training](https://github.com/langotime/stable-ssl-losses/tree/0cb4df0a152f25c32b0fa3db0197ab57938ba735/benchmarks/text) used text only with zero paired neural examples. [CPU replay](https://github.com/langotime/stable-ssl-losses/blob/46a227211c547c4cb11414bd667d0c9cf5ba4d6a/benchmarks/text/replay.py) and the [supplemental replay](https://github.com/langotime/stable-ssl-losses/blob/4b9782f37932ea178bab5035a2034aac8b078a72/benchmarks/text/replay.py) used final layer CLS features (384 or 768 dimensions). Each ridge map fit 2,000 pairs with an intercept on row-normalized features. Select the first best penalty in 0.1, 1, 10, 100, 1000 by validation recall at ten on 1,024 pairs. No calibration pairs. The same 1,024 test IDs are reused across methods. CSLS uses ten neighbors on each side and fractional credit at exact boundary ties. Score the full gallery before restricting queries to either 512-row scope.
- All 18 long models per seed had the same step-zero weight digest. The two warm spherical losses also shared their initial weights within seed. Within each seed all 197 step-zero backbone tensors matched the small control by name, shape, dtype and byte digest. The projector differs. Both use the same layer-12 CLS readout and row normalization. Warm pretrained control rows duplicate the same backbone scores and do not give two independent pretrained models.
- The run table includes controls, final weights and bank hashes, validation choices, recall at one and ten by scope, raw cosine checks, intermediate-layer checks and effective ranks. Percent columns end in `_pct`. Each selected comparison in the paired table uses identical seed IDs and test rows. The 50 exploratory comparisons cover the archived study questions and initialization checks across six retrieval routes and three query scopes. Some cells use only seed 42.
- For each metric, average within-seed query differences over available seeds and resample the 256 matched four-query blocks together 2,000 times with seed 42. Report 2.5th and 97.5th percentiles. These are pointwise descriptive intervals. They omit variation from retraining, refitting, model selection and replacing the gallery. No family-wide significance or winner claim follows.
- [Tested] The 175 trainings covered 886,500 optimizer steps. Offline CPU verification rehashed all 181 embedding banks and 1,406 weight snapshots, strictly loaded each state and checked configurations, tensor names, shapes, dtypes and finite values. The updated score table retains the previous 149 rows without numerical changes.
- [Tested] Seventeen H100 Spot jobs took 19 attempts. Two interrupted jobs resumed from saved state. Observed GPU runtime was 11.05 hours including interruption detection. At the USD 2.25 hourly cap this corresponds to approximately USD 24.86 for GPU time, excluding CPU, storage and transfer. This is a runtime estimate.
