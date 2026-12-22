# Text bank audit and replay

**[Tested]** Use [v2](README.md) for semantic comparison. Keep v1 for the question “did the designated row rank in the first K?” The two questions have different positives and different chance levels. No global correction factor follows from these data.

## Scope and checks

At c9c3a9e, the 102 extraction records have identical per-pool hashes across 13 ordered pools. The v1 hashes cover positional IDs and zero labels. Stronger checks used the pinned dataset bytes, both test exports and source regeneration. All 102 checkpoint sizes and SHA-256 values matched the indexed LFS objects at the revisions in run.json. All 86 active core files passed byte checks. As a separate spot check, re-encoding first, middle and last rows per pool with the downloaded warm MMSE-LW LN and base 20k SWD seed-42 weights gave a maximum relative L2 error of 0.00000327 against the final CLS vectors. This checks 78 vectors across two models. It cannot certify every embedding.

The active records are [28 warm](../experiments/text-warm-bn-ln/summary.md), [10 parameter-free](../experiments/text-paramfree-sweep/summary.md), [6 Angular](../experiments/text-angular-mmd-vs-wristband/summary.md), [6 floors](../experiments/text-ccpr-floor/summary.md) and [36 long scratch](../experiments/text-scratch-20k-ln/summary.md). The other 6, 4 and 6 short scratch records in the middle three series remain retracted. The replacement series named in their summaries is absent from this snapshot. The archived tables print 37 active rows. All 111 printed retrieval percentages match at displayed precision. Use [the per-run CSV](replay.csv) for the complete comparison in percent. Only forward A, forward B and generic-to-lexical A have historical reference scores. Other v1 columns apply the row rule to new directions.

## Where overlap occurs

Each test pool has 1,024 rows. All 29,096 reconstructed process IDs and canonical active keys were distinct under the generator's rounding and inactive-parameter rules. No identical evaluation signals or frozen anchors among 9,096 rows. The public artifacts alone lack the IDs and signals to repeat that part of the check. Repeated frequencies, signs and other coarse labels are expected when continuous parameters are discretized.

| Canonical test | A structured | B generated prose |
| --- | ---: | ---: |
| Distinct verbatim strings / largest multiplicity | 824 / 12 | 1,016 / 4 |
| Fit overlap, distinct strings / test rows | 0 / 0 | 5 / 9 |
| Validation overlap, distinct strings / test rows | 176 / 298 | 3 / 7 |
| One token edit from fit / validation / another test sequence | 0 / 298 / 283 | 15 / 7 / 14 |
| Source classes / largest multiplicity | 742 / 21 | 720 / 19 |
| Classes in fit / affected test rows | 297 / 552 | 281 / 545 |
| Classes in validation / affected test rows | 201 / 419 | 203 / 437 |
| Shared-ranking row ceiling at 1 / 10, percent | 80.47 / 99.80 | 99.22 / 100 |

Case and whitespace normalization leave exact counts unchanged. Removing frames and sorting clauses raises A validation overlap to 201 forms covering 419 test queries. Fit uses a different vocabulary. B prose retains its order. The near check uses one token insertion, deletion or substitution against a distinct word sequence. A row can have both exact and near matches. A template prefix tracks process parity. Test index parity predicts process parity on 27/1,024 A rows and 1,024/1,024 B rows. This makes index-based tie resolution suspect even without explicit IDs. The two-frame control alone gets 0.98% paired hit@10. Its A fit inputs are constant so this does not rule out parity shortcuts.

The evaluation exposes identical wording during tuning, and in B also during fitting. This violates a claim of wholly unseen wording. No test row was used to fit the historical map. Shared classes are appropriate for an in-distribution test, but prevent treating that test as purely compositional. In A pure text, 812 distinct generic queries and 824 lexical targets further limit instance matching. The generic query ceiling is 79.30% at one and 98.24% at ten.

## Strict and corpus diagnostics

The strict split keeps 938 fit and 640 validation pairs on A, 1,010 and 611 on B. Test size, gallery and queries stay fixed. Mean active bits in fit rise from 4.52 to 5.54 on A and 4.53 to 5.51 on B. Maximum marginal shifts reach 8.01 and 7.23 percentage points (pp). The three matched draws preserve the retained class counts (809 and 854 fit classes), with means of 5.46–5.47 and 5.24–5.28 bits. Matching is imperfect. Strict differences include lost coverage and novelty. They do not identify causal leakage inflation.

Of the 20,000 groups, 5,550 distinct source classes occur. The complete corpus contains 691 A and 690 B generic test strings by row. Taking the public training prefix gives 686 and 689. Neither lexical A targets nor prose B targets match verbatim. Of 2,000 generic A fit rows, 1,335 match the full corpus. A structured test has 318 matches after clause normalization alone. Every individual atom occurs in the prefix. There are 141 A and 135 B test rows with new combinations (138 and 135 against all groups). The test cannot assess novel individual attributes.

For warm MMSE-LW LN, pure semantic micro hit@10 on generic queries seen verbatim / reworded within known classes / new combinations is **70.70 / 71.07 / 74.47%** on A (686 / 197 / 141 rows) and **52.39 / 45.00 / 40.00%** on B (689 / 200 / 135). The corresponding all-unseen-wording scores are 72.49 and 42.99%. With base scratch SWD seed 42, A gives 24.78 / 34.01 / 42.55%. These are conditional query strata with all distractors present. Novel queries tend to be more distinctive. Membership is a proxy for possible exposure, especially for pre-release mixtures. These differences cannot estimate a retraining effect.

## Controls

Fractional paired / semantic macro hit@10 in percent, using the [same pools](../examples/text_controls.py). The strict column reports semantic macro. TF-IDF fits on fit texts for cross-modal search and the training prefix for pure search. Character features use 3–4 grams. The label oracle uses source codes on both sides for pure search or as inputs to Ridge for cross-modal search.

| Input | A forward | A strict | A pure | B forward | B strict | B pure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Word TF-IDF | 22.36 / 25.20 | 17.12 | 8.95 / 10.81 | 73.44 / 76.86 | 69.20 | 2.93 / 4.03 |
| Character TF-IDF | 23.24 / 24.87 | 23.73 | 30.03 / 34.70 | 67.68 / 71.90 | 63.62 | 6.84 / 9.31 |
| Random small BERT, seed 42 | 11.91 / 11.81 | 7.68 | 17.77 / 19.07 | 28.12 / 31.19 | 15.89 | 1.37 / 1.60 |
| Source attributes | 96.00 / 97.98 | 97.30 | 98.24 / 100 | 95.70 / 97.78 | 96.81 | 98.14 / 100 |

On B, simple word counts with IDF and Ridge surpass warm MMSE-LW LN (71.21% macro, 60.44% strict). The latter reaches 41.67% on B pure, versus 4.03% for words. A strong cross-modal score can reflect lexical decoding of a familiar register. Check random features and lexical controls before attributing a difference to learning.

## What changes when scoring changes

The v2 replay matched the historical evaluator exactly on all 86 active records at both cutoffs and for both forward alpha choices. Each row below gives **medians of scores** in percent. The records are a fixed collection spanning architectures and studies with a common test set. No training-population inference follows from the median.

| Direction | K | Row | Semantic micro | Semantic macro | Macro above chance, normalized | Strict macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A text → signal | 1 | 11.96 | 20.17 | 16.34 | 16.23 | 12.04 |
| A text → signal | 10 | 50.29 | 58.84 | 52.93 | 52.29 | 44.26 |
| B text → signal | 1 | 14.31 | 30.22 | 21.08 | 20.97 | 14.75 |
| B text → signal | 10 | 56.30 | 65.28 | 58.07 | 57.49 | 47.72 |
| A signal → text | 10 | 73.58 | 79.54 | 79.84 | 79.56 | 73.68 |
| B signal → text | 10 | 41.50 | 56.88 | 45.81 | 45.05 | 37.81 |
| A generic → lexical | 10 | 31.79 | 33.45 | 35.38 | 34.50 | — |
| B generic → prose | 10 | 14.84 | 26.46 | 19.02 | 17.89 | — |
| B structured → prose | 10 | 13.67 | 23.19 | 16.92 | 15.76 | — |

For hit@10, random paired chance is 0.98%. Semantic micro chance rises to 2.46% on A and 2.64% on B, macro to 1.34% and 1.38%. With warm MMSE-LW LN, singleton versus repeated class queries give 67.57% versus 89.20% semantic micro on B. For the repeated group alone, the paired score is 72.64%. A's 298 validation-seen queries give 94.97% semantic micro against 97.25% on the other 726. These groups differ in complexity and multiplicity.

The following are **medians of within-run changes** in pp, forward hit@10. Subtractions use the original-gallery semantic macro baseline unless specified. For sampling, average draws 42–44 per run first. The rows are separate contrasts and do not add up.

| Change | A | B |
| --- | ---: | ---: |
| Fractional ties minus historical paired micro | 0.00 | 0.00 |
| Accept class positives, keeping micro | +4.30 | +7.32 |
| Equal class weighting minus semantic micro | −2.02 | −5.68 |
| One gallery representative per class, keep all queries | +0.93 | +2.12 |
| One query per class, keep all candidates | −0.01 | −0.29 |
| One representative on both sides | +1.07 | +2.09 |
| Random subset of class-count size on both sides, recompute CSLS | +2.62 | +4.43 |
| Random 512 per side, keep original densities | +5.99 | +9.40 |
| Recompute densities on those same 512 vs frozen | +0.01 | +0.08 |
| Remove validation rows with exact test wording | 0.00 | 0.00 |
| Remove fit rows with exact test wording | 0.00 | −0.01 |
| Remove cross-pool framing-normalized clause matches | 0.00 | −0.02 |
| Remove validation rows with test classes | 0.00 | 0.00 |
| Remove fit rows with test classes | −1.39 | −5.52 |
| Strict using original alpha (inherits full selection) | −2.47 | −8.97 |
| Strict with retuning | −2.06 | −8.77 |
| Matched shrinkage with retuning | −1.40 | −6.37 |
| Strict minus matched, both retuned | −0.71 | −1.67 |
| Tune on semantic micro instead of paired hit | 0.00 | 0.00 |
| Cosine at the same alpha | −2.29 | −4.29 |
| Tune for semantic cosine vs cosine at original alpha | 0.00 | 0.00 |

Changing positives adds 7.86 and 15.04 pp at one. Switching to semantic macro at ten raises scores over v1 for 81/86 A and 68/86 B checkpoints, with median changes +2.29 and +1.32 pp. Tie handling alone leaves both forward endpoints unchanged and moves A pure at ten by −0.22 to +0.20 pp. The one-per-class comparison changes both multiplicity and size. Even a random subset can help. Restricting queries to the corpus strata above keeps gallery size fixed.

Removing 284 validation rows on A changes alpha in 13 runs and moves macro by −3.95 to +2.08 pp. On B, dropping four such rows changes alpha twice. Deleting eight fit rows on B gives −2.22 to +1.78 pp. All 86 B strict scores fall, but strict minus matched ranges from −5.19 to +1.26 pp. Three matched draws provide a sensitivity check only. Semantic tuning changes the full alpha in 21 A and five B runs. Strict retuning alone can add up to 9.56 pp on A. The B paired optimum reaches the lower bound 0.1 in 81 full and 70 strict runs. The ablation table retains the historical grid.

## A lower Ridge floor changes one major comparison

A retrospective [grid sensitivity](../examples/text_grid.py) used forward B only, with the same paired validation objective and the same held-out rows. It repeated all five original validation scores before adding three smaller positive penalties. There were three original ties for best validation score on full and none on strict. In the extended grid two ties per split retained 0.1. A descending tie preference would give the same extended choices.

The selected penalty changed in 40/86 full and 15/86 strict runs. Of those, 23 and 10 improved on semantic macro test hit@10. Only one full and no strict runs reached the new minimum. Median changes were zero. Pooled Kendall correlations were 0.897 and 0.956. Pooling mixes studies, so inspect the individual cases.

* **The historical grid overstates one gap.** With warm BN at batch 128, the truncated Wristband checkpoint selects 0.001. Its full score rises from 38.94% to 62.00% (+23.06 pp [19.31, 26.81]), overtaking its LN counterpart at 59.03%. The strict score rises by 24.83 pp [21.04, 28.84]. The Angular advantage shrinks from 33.36 to **10.30 pp [6.40, 14.16]** on full and from 33.80 to **8.97 pp [4.94, 12.85]** on strict. This is the largest observed change among 86 checkpoints at one seed. Changing readout regularization alone explains the shift. The mechanism remains uncertain even with unit-length features, as centered variance can differ.
* **Other comparisons persist.** Warm MMSE-LW and Log-Det retain their selections. The 20k scratch SWD advantage over spherical SIGReg moves from 6.07 to 5.91 pp [5.13, 6.69] on full and from 4.06 to 4.30 pp [3.59, 5.06] on strict. All 18 forward B differences remain positive on both grids. One SWD checkpoint selects 0.0001 and loses test performance despite higher paired validation recall. The objectives differ. This exercise cannot establish an optimal grid for future data.

For new comparisons include smaller penalties and publish the validation curves. Preserve the original grid for comparisons to the following table. All intervals condition on the fitted models and selected penalties.

## Which comparisons survive

Below, effects are hit@10 differences in pp. Brackets are exploratory paired 95% class-bootstrap intervals conditional on checkpoints, maps, galleries and sampled training seeds. The [report script](../examples/text_report.py) gives both weights, directions and individual scratch comparisons. Unless specified, warm contrasts use seed 42, 1,000 steps, batch 128 and a 256-wide projector. Main v2 columns use the historical paired validation objective.

| Subtraction | A v1 | A semantic macro [95%] | A strict macro [95%] | B semantic macro [95%] |
| --- | ---: | ---: | ---: | ---: |
| MMSE-LW − Log-Det, LN | 0.00 | +0.03 [−0.82, 0.84] | +0.08 [−0.92, 1.05] | −0.87 [−2.78, 1.07] |
| MMSE-LW − CC-PR, LN | +0.78 | +0.03 [−1.08, 1.10] | +1.81 [0.36, 3.23] | +6.42 [3.13, 9.49] |
| MMSE-LW BN − LN | +0.78 | +0.46 [−0.08, 1.14] | −0.13 [−1.21, 0.94] | −0.21 [−2.81, 2.24] |
| Shared Gaussianization BN − LN | +44.82 | +48.60 [44.59, 52.35] | +41.88 [38.06, 45.82] | +13.46 [9.59, 17.53] |
| Angular Log-MMD BN − LN | +24.22 | +21.65 [18.77, 24.59] | +28.37 [25.04, 31.70] | +13.54 [9.94, 17.23] |
| Angular − truncated Wristband, BN | +71.97 | +70.29 [67.06, 73.42] | +72.74 [69.55, 75.86] | +33.36 [29.61, 37.24] |
| CC-PR 1/31 − 1/256, LN batch 32 | +56.93 | +57.24 [53.68, 60.66] | +61.15 [57.52, 64.76] | +26.26 [22.33, 30.36] |
| CC-PR 1/31 − 1/32, LN batch 32 | +2.93 | +3.16 [1.16, 5.33] | +7.65 [5.42, 9.96] | +2.35 [−0.33, 5.26] |
| Spherical log-SWD − log-SIGReg, scratch LN | +4.36 | +4.75 [4.05, 5.49] | +4.23 [3.58, 4.91] | +6.07 [5.24, 6.92] |

* **Warm defaults retained with limits.** MMSE-LW remains a strong starting point across norms. Its apparent edge over Log-Det is unresolved. On B strict LN the point estimate favors Log-Det by 1.85 [0.01, 3.84] in a single seed among many comparisons. On A pure MMSE-LW minus Log-Det is +5.05 with LN and −2.92 with BN. The short scratch small-batch claim cannot be re-established from this bank. An unadapted pretrained baseline is needed to attribute gains to warm adaptation.
* **Normalization matters selectively.** Shared Gaussianization's LN deficit persists, as does the poor showing of the historical SIGReg coefficient. Angular's BN advantage holds for forward batch 128. On pure A at batch 32, BN trails LN by 9.92 [6.73, 13.30]. On B forward with LN, Angular minus the truncated Wristband control is −0.28 [−4.34, 3.57]. These are comparisons against this implementation only.
* **Batch-aware floors retained.** Evidence favors scaling above 1/D at warm batch 32. The exact formula is not uniquely preferred. A pure favors 1/32 over 1/31 by 2.77 [0.04, 5.67]. In the earlier two-seed warm study, 0.01 also beats 1/D on A semantic by 33.82 and 29.35. Long scratch CC-PR stability and wide-projector advice concern other experiments.
* **Long scratch preference retained on average.** At 20k steps across nine mixtures, two training seeds and batch 128, SWD leads on 16/18 A and 18/18 B forward comparisons. A seed means are +6.00 and +3.51, B +6.09 and +6.05. B strict gives +4.06 [3.33, 4.79]. Reverse A and B give +4.55 and +6.32. Pure A gives +13.93 [12.79, 15.07] with 17/18 positive, B generic to prose gives +4.37 [3.45, 5.24]. Two A losses already occur in v1 (adjacent 50% seed 42 and base plus generic 25% seed 43). The archived seed-42 examples do not bound all runs. Mean SWD forward macro is only 11.28% on A and 17.14% on B. Even the best scratch B result, 20.36%, trails random features at 31.19%. Relative preference does not show learning beyond random features. Warm BN A changes sign across seeds at batch 128 (+7.14, −4.09) and favors SIGReg at batch 32 (−3.76, −5.70).
* **Rankings are exploratory.** Within-study Spearman correlations from v1 to semantic macro range from 0.98 to 1.00 on A and 0.77 to 0.99 on B. For strict they range from 0.79 to 1.00 and 0.81 to 0.99. In the parameter-free sweep A's top recipe shifts from Log-Det BN to MMSE-LW LN under strict scoring, with just 0.08 pp over Log-Det LN. Among Angular runs B's top batch size goes 128 → 32 → 128 from row to semantic to strict. Repeated runs share tests, and six-record ranks are particularly unstable.

This retrospective comparison preserves the historical archive. It supplies no reason to retract its measured row scores. Correct interpretations that assume unseen generic wording, independent class novelty, universal wins or unique loss mechanisms. A fresh prospective evaluation should sample disjoint classes before tuning, preserve pair counts and complexity, verify generated descriptions and vary training seeds. Counterfactual decisions, collapse rates, image results and generative decoding are separate endpoints.
