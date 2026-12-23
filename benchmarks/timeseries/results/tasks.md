# What the frozen encoder retains

[Tested] Scores are given in seed order 42, 43. See the [test counts](test.csv),
[per-recipe tables](summary.md#recipe-pages) and [data preparation guide](https://github.com/langotime/lenepa-milets-2026/blob/cafefdb/lenepa_pilot/p0/README.md).
All supervised fitting happens after freezing the encoder. There are no
time-series and text training pairs. Classification uses standardized
features and L2 logistic regression, regression uses standardized ridge.
Selection among features and penalties uses only development labels.
We use no test labels for fitting, selection or changing the data proportions.

## Distribution and views

[The training-only audit](https://github.com/langotime/lenepa-milets-2026/issues/2#issuecomment-7966268470)
used 12 equal-size draws of 2,048 per source. Shape repetition above 0.999
correlation was 1.87% for CauKer, 7.51% for two-component Aionoscope,
0.24% for four components and 3.57% for the pooled generator. The choice
of 62.5% CauKer inside synthetic data favored wider coverage and retained
the two Aionoscope densities equally. Other criteria favored 50% or 37.5%
CauKer. The synthetic-only proportion used BOOM training statistics.
These data do not measure whether that proportion improves learning.
Repeated exposure also differs across the pools of 65,536 CauKer,
65,536 Aionoscope and 25,053 BOOM windows.

Mean visible fraction on the development mask audit was 45.3%. Local views
overlapped on 21.5% of the full grid, with mean Jaccard 0.299. A spike
position was visible in either local view 68.7% of the time and in both
20.9%. On frequency examples, zero-filling missing values gave spectral
cosine 0.809 and mean peak shift 7.72 bins. At random initialization,
global-local cosine there was 0.829 and 0.816 against shuffled 0.235
and 0.211. Local-local was 0.705 and 0.685 against 0.210 and 0.186.
A mask can hide the event itself. We held the mask rule fixed across
losses and make no causal claim that alignment removed event information.

## Generalization and readout

- **UCR.** Official training rows were stratified for development before any
  selection. All 12 official test sets retained every row. No row matched
  the pretraining or historical reference bank at correlation 0.9999.
  For the separate within-archive repeats see the [SwedishLeaf check](summary.md#mixed-vs-real-on-ucr). Linear interpolation
  to 512 points can smooth or amplify acquisition-specific structure, especially
  for ItalyPowerDemand (24 samples). The bootstrap unit is a dataset. On mixed
  MMSE-LW, cosine five-neighbor accuracy was 81.08% and 79.95%. Fit-only
  z-scoring gave 83.49% and 81.80%, and regularized whitening of local-view
  differences gave 85.51% and 85.33%. The primary logistic probe exceeded all
  three. The per-dataset tables show sensitivity to small datasets.
- **Sine membership and frequency.** The three-component evaluation count is
  absent from training. The component vocabulary overlaps. Detection can use
  other components as cues. On 510 clean series, mixed MMSE-LW scored 96.08%
  and 96.47% vs 89.41% for catch22, changes of 6.67 [3.92, 9.41] and 7.06
  [4.31, 9.80] pp. In the separate extrapolation probe fitted at up to 170 Hz
  and tested above 170 Hz, errors rose to 73.70 and 87.69 Hz on 256 series.
  These exceeded catch22 by 7.06 [2.66, 11.52] and 21.05 [16.56, 25.58] Hz.
  This shift applies to the probe, not necessarily the pretraining generator.
- **Trend and timing.** Mixed InfoNCE reduced raw slope error vs catch22 by
  0.094 [0.054, 0.135] and 0.082 [0.044, 0.122] on 494 series. Relative slope
  error fell by 0.257 [0.166, 0.351] and 0.253 [0.161, 0.347]. Absolute slopes
  can be ambiguous after scaling. For spike localization, mixed InfoNCE error increases vs context
  mean and scale features were +0.0020 [−0.0052, 0.0092] and +0.0057
  [−0.0024, 0.0135] of a window on 512 cases. Good detection did not ensure
  timing accuracy. Across 60 native runs median event-time error moved from
  0.186 with ridge to 0.183 with the auxiliary radial kernel.
- **Noise.** The same 510 sine detection cases and clean fitting rows are reused
  with six noise types at 0 and 10 dB. A given noise realization is rescaled
  for both levels. At 0 dB, correlated noise changed mixed MMSE-LW accuracy
  by −30.98 [−35.29, −26.47] and −37.84 [−42.55, −33.14] pp relative to
  clean signals, down to 65.10% and 58.63%, vs 86.86% for catch22. Impulsive
  noise at the same level changed it by +0.20 [−0.98, 1.37] and −0.78
  [−1.96, 0.20] pp. The corruption model standardizes signals and noise
  separately. Under Gaussian noise at 0 dB, accuracy was 54.51% and
  60.39% vs 61.57% and 63.14% at random initialization. For uniform noise
  it was 54.31% and 58.82% vs 62.35% and 61.37%. The same negative point-estimate comparison
  held for Student t and correlated noise at 0 dB. No inference to unseen
  sensor noise is established.
- **Anchors.** Switching to all three anchors on unchanged mixed batches
  reduced CC-PR frequency errors by 0.74 [0.15, 1.33] and 1.02 [0.50, 1.56]
  Hz. VISReg gained 12.94 [9.61, 16.47] and 13.53 [10.20, 17.06] pp under
  correlated noise at 0 dB but lost 7.06 [4.31, 9.80] and 3.73 [0.98, 6.47]
  pp under heteroscedastic noise. These are exploratory examples. Controls
  only on mixed batches cannot identify an anchor-by-regime interaction.

## Forecasting and independence limits

**CauKer.** No graph IDs or process targets were available. The first 448
samples were resampled to 512 before predicting the held-out last 64.
Mean absolute error is row weighted on 757 retained examples, with 463
contiguous source-row blocks for the bootstrap. Block membership only
approximates dependence. Mixed Shared Gaussianization changed error by
−0.0048 [−0.0212, 0.0113] and −0.0024 [−0.0176, 0.0125] context standard
deviations vs catch22 (1.021). Development selection for mixed MMSE-LW
gave 0.979 and 0.977. Selected random features already gave 0.981 and 0.983.
This weakens the case that training explains the selected forecast skill.

**BOOM.** This internal task predicts the next 64 values from 512 observed
ones, using only context scale and location. Mean absolute error is averaged
over horizon, within query, then across 64 queries (1,252 windows). Last-value
persistence scored 13.13 and context mean 13.21. One query contributed
62.3% of the sum of persistence query errors. The median per-window
persistence error was 0.562. Fixed mixed MMSE-LW gave 15.22 and 15.39
(medians 2.22 and 2.39). Paired excess error vs persistence was
2.09 [1.81, 2.41] and 2.26 [1.96, 2.61]. Its absolute score intervals
are much wider because both methods face the same outlier query.
Even the best of the 60 native point estimates was 14.92. Query splits
exclude the old evaluation identities, with whole-series and window
checks. Shared hosts, entities or incidents across queries cannot be ruled out.

The **historical BOOM** diagnostic deliberately reuses 834 old test windows
from 33 queries. For the signed-log future mean, mixed MMSE-LW error was
0.453 and 0.421 vs 0.329 for persistence. It uses the historical prefix
transform and is excluded from fresh generalization claims.

All modern non-UCR tasks screen shape matches at correlation 0.9999 against
training, historical contexts and earlier evaluation splits, with within-task
screening. Noise inherits the parent mask. UCR preserves official rows and
was checked against training and historical windows. The Aionoscope bootstrap
resamples individual latent draws within each task, conditional on this
generator family. Noise contrasts are paired on identical latent IDs. Raw and
relative slope share cases. These results are dependent across tasks.

## Before full training

[Tested] On development rows, fixed random encoders scored 88.14% and
81.09% on UCR and 90.44% and 90.04% on sine membership. The latter is
a high-baseline diagnostic. Rare-event macro-F1 of 49.64 and 51.04
left room for improvement. The last observed value gave BOOM error
0.666 vs 3.585 and 3.231 for the random encoders. These figures concern
development data only. We kept the same hyperparameters for all 72 runs.
