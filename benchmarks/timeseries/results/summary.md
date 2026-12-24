# Which loss changes the answer about mixing time series?

[Tested] **The answer reversed on UCR at equal optimizer steps.** Replacing half the real windows
with synthetic ones improved MMSE-LW accuracy and reduced Angular Log-MMD
accuracy at both seeds. When matching real exposure instead, the Angular
intervals included zero. This is a comparison of the fixed recipes in
[native LeJEPA](../P0.md). It does not establish a universally best mixture
or loss. The practical choice depends on whether the task needs a frequency,
a short event, or a forecast.

## Mixed vs real on UCR

[Tested] Accuracy is an equal-weight mean over 12 official test sets. Values
below are percentage points. Brackets are paired 95% intervals over datasets.

| Change after replacing half of BOOM | Seed 42 | Seed 43 |
|---|---:|---:|
| MMSE-LW | +4.36 [0.19, 9.24] | +3.11 [0.88, 5.87] |
| Angular Log-MMD | −2.38 [−4.58, −0.18] | −1.77 [−3.81, −0.12] |
| Difference of changes | +6.74 [1.70, 12.65] | +4.88 [1.61, 8.48] |

**Duplicate sensitivity.** Official SwedishLeaf test rows 243 and 407
repeat training rows 5 and 339, both in probe fitting. Row 219 repeats
test row 111. These are zero-based, exact repeats including class. We
kept the official results above. [Removing those three test rows](ucr-sensitivity.json)
without refitting gave differences of changes +6.74 [1.70, 12.65] and
+4.88 [1.61, 8.48] pp. Removing SwedishLeaf entirely gave +7.30
[1.85, 13.68] and +4.94 [1.39, 8.96] pp. The Angular interval at seed 42
then included zero (−2.35 [−4.85, 0.11]). This sensitivity check was
added after inspecting results.

Dropping any one dataset kept both signs for both seeds. The largest gains
at seed 42 included small test sets such as Coffee (28 cases). With only
12 datasets, the bootstrap has limited resolution. The contrast is exploratory
among many related comparisons.

MMSE-LW on mixed inputs scored 91.11% and 90.16% against 84.46% and 81.74%
for its random encoder. The gains were 6.65 [3.34, 10.23] and 8.42
[4.68, 12.15] pp. Against a linear classifier on raw samples (88.01%),
the changes were 3.10 [−0.60, 7.32] and 2.15 [−3.17, 7.28] pp. The latter
comparison remains uncertain. Mixed vs synthetic for MMSE-LW was also
uncertain at +2.09 [−0.76, 6.04] and +0.20 [−2.04, 2.68] pp.

**Exposure matters.** Compared with 2,500 real-only steps, mixed MMSE-LW
gained 5.63 [0.13, 12.24] and 3.08 [0.82, 5.49] pp. The Angular changes
shrank to −1.28 [−4.38, 1.60] and −0.33 [−2.62, 1.49] pp. These shorter
controls are midway checkpoints of constant-rate 5,000-step runs. They
match the real examples seen. They also halve the update count.
Neither comparison isolates diversity from exposure and optimization.

## Frequency and rare events favor different recipes

[Tested] On 512 held-out sine frequencies, mixed MMSE-LW had mean absolute
errors of **5.81 and 4.63 Hz**, vs 14.16 and 13.52 for random initialization
and 26.52 for catch22. Changes against random were −8.35 [−9.86, −6.94]
and −8.89 [−10.26, −7.65] Hz. Mixed InfoNCE had errors of 8.50 and
8.36 Hz. The paired MMSE-LW minus InfoNCE changes were −2.68 [−3.40,
−1.99] and −3.73 [−4.52, −2.98] Hz. MMSE-LW itself changed sign against
synthetic-only training, with mixed-minus-synthetic differences of +0.62
[0.15, 1.12] and −0.72 [−1.22, −0.25] Hz. On this task the mixture effect vs real was 3.06 [1.98, 4.20]
and 3.02 [1.90, 4.17] Hz more favorable with Log-Det SNR than with
InfoNCE. Against synthetic alone, mixing increased Log-Det SNR error
by 0.82 [0.20, 1.50] and 0.76 [0.21, 1.34] Hz.

For detecting a rare spike (64 positives in 1,006 rows), mixed InfoNCE
scored **67.70 and 68.17 macro-F1** on a 0–100 scale. Catch22 scored
53.48. Paired gains over catch22 were 14.22 [9.64, 18.61] and 14.69
[10.14, 19.13] pp. Against pure synthetic inputs the gains were
8.11 [3.69, 12.40] and 12.12 [7.41, 16.87] pp. With Log-Det SNR those
changes were −0.75 [−3.88, 2.35] and −2.53 [−5.71, 0.68] pp. The
InfoNCE gain exceeded the Log-Det gain by 8.87 [3.72, 13.85] and
14.65 [8.88, 20.36] pp. Against real-only InfoNCE the differences were
−1.79 [−6.29, 2.66] and −1.46 [−6.16, 3.14] pp. Real-only point
estimates exceeded mixed for all ten recipes at both seeds on this task.

**Where the information is read matters.** Mixed MMSE-LW scored 57.93 and
57.28 with the fixed final mean, trailing InfoNCE by 9.77 [5.46, 13.82]
and 10.90 [6.30, 15.43] pp. Development selection chose a per-coordinate
maximum absolute patch deviation with logistic C=10 at both seeds. Scores
rose to 78.31 and 75.21, changes of +20.38 [14.68, 25.82] and +17.94
[12.32, 23.41] pp. Even at the original C=1, that pooling gave 76.73 and
75.75, vs 52.81 and 54.51 on matched random features. A short excursion
can contribute little to a temporal mean. This is a plausible explanation,
not proof of a mechanism. Selected InfoNCE gave 66.88 and 76.66.
Average precision for selected MMSE-LW was 0.652 and 0.631 vs 0.468
and 0.648 for selected InfoNCE.
The fixed-mean ordering cannot be generalized to all readouts. Event pooling
also has costs. Across 60 native arms, median frequency error rose from
8.25 to 18.59 Hz and BOOM error from 15.61 to 17.66 when replacing the
mean with the event feature at fixed penalty.

## Recommendations at this scale

- [Tested] For the same 512-sample protocol, include **MMSE-LW** and **Log-Det SNR** for
  frequency and **InfoNCE** for mean-pooled rare events. On UCR, contrast
  MMSE-LW with Angular Log-MMD and keep a raw linear model.
- [Tested] Check an event-sensitive readout before changing the objective.
  Separately [monitor the projector](compute.md), especially for Log-Det SNR trained on BOOM.
- [Tested] Keep **last-value persistence** for BOOM forecasting. All 60
  fixed final probes had larger errors. Heavy tails limit interpretation.
- [Extrapolated] Retest the view contract when the label depends on a brief
  local event. Batch size, normalization, loss tuning, longer runs, other
  synthetic proportions and either generator alone remain open questions.

## Evidence and scope

[Task details, noise and limitations](tasks.md) · [Cost and trajectories](compute.md) ·
[Vision and text comparison](prior.md) · [Files and reproduction](artifacts.md)

Results use the final layer-8 mean at step 5,000 unless explicitly labeled.
Intervals use 10,000 paired percentile resamples within each seed. They
condition on the trained checkpoints and fitted probes. They do not include
retraining, probe refitting or selection uncertainty. There is no adjustment
for searching across tasks and recipes. Two seeds show sensitivity and
cannot establish the distribution of training outcomes. No combined
cross-task score was used.

## Recipe pages

- [MMSE-LW](recipes/mmse_lw.md)
- [Log-Det SNR](recipes/logdet_snr.md)
- [CC-PR](recipes/cc_pr.md)
- [Spherical log-SWD](recipes/spherical_log_swd.md)
- [Spherical log-SIGReg](recipes/spherical_log_sigreg.md)
- [Angular Log-MMD](recipes/angular_log_mmd.md)
- [Shared Gaussianization](recipes/shared_gaussianization.md)
- [SIGReg](recipes/sigreg.md)
- [VISReg](recipes/visreg.md)
- [InfoNCE](recipes/infonce.md)
