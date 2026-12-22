# Text benchmarks on Dataset v2.0

**Interim rebuild · 143 of 175 active runs** · [Base release and split contract](dataset-v2.md) · [Resolved training configurations](../configs/text_v2.json) · [Scores per run](../reference/text_v2_runs.csv) · [Paired comparisons](../reference/text_v2_paired.csv)

[Tested] All 139 short runs across eight studies and four base-corpus runs in the ninth study were trained anew. Six additional step-zero controls are listed separately. The [other 32 long runs](../configs/text_v2.json) (all non-base entries in `text-scratch-20k-ln`) require four supplemental training pools that are still incomplete. They have no v2 scores. The 16 superseded runs stay retired. The public v1 archive at [776ff80](https://github.com/langotime/stable-ssl-losses/tree/776ff80/benchmarks) remains available. The v2 checkpoints and embedding banks await release. The [published catalog](../README.md) still describes v1 for text.

## A wider validation grid changes the interpretation

[Tested] Spherical log-SWD consistently outscored spherical log-SIGReg in the long base experiment. That comparison alone does not show a benefit from training. With a wider penalty grid, the untrained small encoder and a bag-of-words baseline both scored above trained SWD on average. Their paired differences from SWD were unresolved. The two warm losses both improved over untouched pretrained BERT.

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

The extended grid is an exploratory sensitivity check for technical descriptions to MantisV2 only. It was added after seeing 140 of 143 trained runs choose the original lower boundary. The CPU check recovered the same validation maximum, penalty and test score for all 149 encoder records on the original grid. It then allowed five more powers of ten from 0.01 through 0.000001, using the same validation rule and preserving earlier choices on ties. Of the 143 trained models, 104 selected a smaller penalty, two reached the new lower boundary and six tied at the validation maximum. The median change was +2.44 points. The two remaining boundary cases are the 256-wide BatchNorm CC-PR run at batch size 32 and short scratch SWD with p = 0.50, both seed 42. Their penalties remain unresolved. Three of 22 paired differences changed sign, including the warm loss comparison, scratch SWD versus initialization and the short scratch SIGReg exponent comparison.

- [Validation curves and test scores](../reference/text_v2_sensitivity.csv) use dense float64 ridge with an intercept and a Cholesky solve. One shared permutation of fit targets (seed 421) for the six controls, eight models in the two loss comparisons and TF-IDF gave 0.49% to 1.76% recall against 0.98% chance on the extended grid. This checks for gross alignment errors. A single permutation does not define a null distribution.
- [Extended contrasts](../reference/text_v2_sensitivity_paired.csv) include both seeds where available. [TF-IDF comparisons](../reference/text_v2_lexical.csv) reuse the same mapping procedure and splits with up to 4,096 word features fit on the SSL texts. Independently solving the centered TF-IDF map by SVD reproduced the selected penalty and test score.
- Both tables below use the **original grid**. All intervals are unadjusted estimates of query uncertainty. All scores are exploratory. Keep both grids visible when using these results.

## Retrieval from a technical description

[Tested] Each number below is the percentage of queries whose matching signal is among the first ten of 1,024 candidates, using frozen MantisV2 features. For every comparison subtract the second method from the first. The two rightmost columns show percentage points. The 95% intervals describe query variation with the gallery, neighbors, fitted maps and seeds fixed.

| Matched methods | First | Second | Difference [95% interval] | Seeds 42, 43 |
|---|---:|---:|---:|---:|
| Small BERT from scratch, 20,000 steps, spherical log-SWD vs spherical log-SIGReg | 40.72 | 22.17 | +18.55 [16.02, 21.24] | +22.07, +15.04 |
| Same SWD vs untrained small backbone | 40.72 | 25.00 | +15.72 [12.79, 18.55] | +22.95, +8.50 |
| Same SIGReg vs untrained small backbone | 22.17 | 25.00 | −2.83 [−5.81, 0.05] | +0.88, −6.54 |
| Pretrained BERT-base, 1,000 steps, spherical log-SWD vs spherical log-SIGReg | 68.75 | 68.16 | +0.59 [−0.63, 1.81] | +0.59, +0.59 |

[Tested] For the long comparison, SWD led on novel combinations (35.84% vs 19.43%, +16.41 points [13.28, 19.73]) and familiar ones (45.61% vs 24.90%, +20.70 [17.38, 24.02]). Familiar combinations occur in both SSL and map fitting. Distinct texts and waveforms are used throughout. The pooled direction also held with plain descriptions (+19.14 points), cosine scoring without neighborhood correction (+14.16) and the FFT anchor (+5.13). Mean backbone effective rank was 85.0 vs 54.3. This reproduces the direction of the historical base comparison. The other eight long corpus and placement variants remain open.

[Tested] The warm comparison is inconclusive. Untouched pretrained BERT scored 37.11% and randomly initialized BERT-base averaged 37.89%. The long and warm comparisons both used batch size 128 but differ in width, normalization, duration and optimization. They cannot isolate the effect of pretraining. A single small-batch run from scratch showed a failure mode worth retaining in the record. Without shrinkage MMSE reached 0.98% (chance) with backbone effective rank 1.13. With shrinkage it reached 65.72% (+64.75 points [61.33, 68.16], seed 42).

## Does the preferred exponent depend on the training recipe?

[Tested] In the separate short BatchNorm sweep at batch size 128, changing the exponent from 0.25 to 0.50 improved technical-to-Mantis recall for the warm recipe and reduced it for the scratch recipe. Both seeds agreed within each comparison. Under this grid the result retains the direction of the [historical comparison](../experiments/text-spherical-p-flip/summary.md) for this task. It does not establish the same rule for other schedules, modalities or longer runs.

| Spherical loss and recipe | p = 0.50 | p = 0.25 | Difference in points [95% interval] | Seeds 42, 43 |
|---|---:|---:|---:|---:|
| log-SWD, warm, 1,000 steps | 68.99 | 64.16 | +4.83 [3.08, 6.59] | +6.64, +3.03 |
| log-SWD, scratch, 1,500 steps | 55.57 | 63.57 | −8.01 [−10.25, −5.91] | −10.74, −5.27 |
| log-SIGReg, warm, 1,000 steps | 69.24 | 63.96 | +5.27 [3.56, 7.03] | +6.35, +4.20 |
| log-SIGReg, scratch, 1,500 steps | 61.18 | 63.82 | −2.64 [−4.39, −0.83] | −2.93, −2.34 |

[Tested] With the extended grid the warm differences remained positive for SWD (+3.32 [1.32, 5.32]) and SIGReg (+2.69 [0.73, 4.59]). The scratch differences became uncertain for both SWD (−1.76 [−3.86, 0.34]) and SIGReg (+0.10 [−1.81, 1.90]). The two scratch seeds disagreed on the direction for each loss. Treat 0.25 as a candidate for short scratch BatchNorm training and compare it with 0.50 on validation. The apparent reversal depends on how the map is fit.

## What the scores measure

[Tested] Technical-to-plain retrieval is often near its ceiling. Among 143 trained runs, 97 reached at least 99% recall at ten. Long SWD and SIGReg averaged 99.90% and 73.93%. Both warm variants averaged 99.66%. An untrained small backbone reached 85.50% and a 4,096-feature TF-IDF baseline fit on SSL alone reached 63.77%. Almost all test descriptions share eight-word spans with training or fit descriptions. Exact deduplication therefore leaves substantial lexical overlap. These results cannot establish language understanding, global isometry or the size or direction of historical bias.

## Reproduction and uncertainty

- [Training](https://github.com/langotime/stable-ssl-losses/tree/0cb4df0a152f25c32b0fa3db0197ab57938ba735/benchmarks/text) used text only with zero paired neural examples. [CPU replay](https://github.com/langotime/stable-ssl-losses/blob/46a227211c547c4cb11414bd667d0c9cf5ba4d6a/benchmarks/text/replay.py) used final layer CLS features (384 or 768 dimensions). Each ridge map fit 2,000 pairs with an intercept on row-normalized features. Select the first best penalty in 0.1, 1, 10, 100, 1000 by validation recall at ten on 1,024 pairs. No calibration pairs. The same 1,024 test IDs are reused across methods. CSLS uses ten neighbors on each side and fractional credit at exact boundary ties. Score the full gallery before restricting queries to either 512-row scope.
- The two spherical losses shared identical initial model digests within seed and recipe. Step-zero small controls match the backbone architecture and seed. Their projector differs from the long runs. Warm pretrained control rows duplicate the same backbone scores and do not give two independent pretrained models.
- The run table includes controls, final weights and bank hashes, validation choices, recall at one and ten by scope, raw cosine checks, intermediate-layer checks and effective ranks. Percent columns end in `_pct`. Each selected comparison in the paired table uses identical seed IDs and test rows. The 22 exploratory comparisons cover the archived study questions and initialization checks across six retrieval routes and three query scopes. Some cells use only seed 42.
- For each metric, average within-seed query differences over available seeds and resample the 256 matched four-query blocks together 2,000 times with seed 42. Report 2.5th and 97.5th percentiles. These are pointwise descriptive intervals. They omit variation from retraining, refitting, model selection and replacing the gallery. No family-wide significance or winner claim follows.
- [Tested] The 143 trainings cover 246,500 optimizer steps. Independent CPU verification rehashed 149 final embedding banks and 1,150 snapshots including initial states, checked tensor names, shapes and dtypes, strictly reloaded every final encoder and checked finite final tensors. The trained runs used about 5.12 H100 hours including interruption detection across eleven Spot attempts for nine jobs. At the USD 2.25 hourly cap this is approximately USD 11.52 for GPU runtime. This estimate excludes CPU, storage and transfer.
