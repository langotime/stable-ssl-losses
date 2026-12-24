# Cross-modality evidence and timing

[Tested] We checked the original 136 run manifests across seven families. Of these,
16 scratch runs were retracted and excluded (six in the parameter-free sweep,
six in the floor study and four in the angular comparison). The 120 remaining
runs are related measurements with shared datasets and configurations. Their
count gives the size of the audit, not a sample size for statistical inference.

## Where the recipes came from

Numbers below are examples from the linked archives. "Published" denotes the
original reported endpoint. "Replay" denotes the published CPU readout of a
stored bank. Of these seven, four families used private pre-release training code. The three
public-code families pin `76f7781d`. No historical weights entered P0.

| Archive and usable runs | [Tested] Endpoint | [Extrapolated] Transfer to P0 |
|---|---|---|
| [ImageNette](../../experiments/imagenette-400ep/summary.md) · 20 historical | Two-seed published last-four linear accuracy was 91.02% for SIGReg and 90.75% for Shared Gaussianization. | Include both. Preserve the separate neighbor and linear evaluations. The old projector used BatchNorm. |
| [Galaxy10](../../experiments/galaxy10-400ep/summary.md) · 14 historical | Two-seed published last-four macro-F1 was 79.11% for spherical log-SWD and 78.94% for shape-heavy VISReg. | Check rare-event macro-F1 and online drawdowns. P0 uses equal scale, shape and center weights within the regularizer. |
| [Warm text](../../experiments/text-warm-bn-ln/summary.md) · 28 historical | Seed 42 replay at batch 128 gave CC-PR with the dimension floor 94.63% split-A recall at 10 with either hidden normalization. | Audit projector and encoder separately. The P0 floor is 1/(256−1). |
| [Parameter-free text](../../experiments/text-paramfree-sweep/summary.md) · 10 public | Warm LayerNorm replay gave 93.95% split-A recall at 10 for both MMSE-LW and Log-Det SNR. | Transfer native shrinkage. Check clipping anew at scratch initialization. |
| [CC-PR floors](../../experiments/text-ccpr-floor/summary.md) · 6 public | Warm LayerNorm replay at batch 32 and width 256 gave 89.65% split-A recall at 10 with the exact batch floor. | Use the shipped floor. P0 reverses the batch-to-width relationship and cannot settle floor choice. |
| [Angular text](../../experiments/text-angular-mmd-vs-wristband/summary.md) · 6 public | Warm batch-128 Angular Log-MMD replay gave 94.73% with BatchNorm and 70.51% with LayerNorm on the same retrieval endpoint. | Include angular with a fixed LayerNorm head. No Wristband arm or normalization sweep. |
| [Long scratch text](../../experiments/text-scratch-20k-ln/summary.md) · 36 historical | Base corpus, seed 42 replay at 20k steps gave 9.67% vs 5.96% split-A recall at 10 for spherical log-SWD vs spherical log-SIGReg. | Compare the two recipes at 5k steps. P0 has one quarter the slices and a different readout. |

Use these observations within their original modality, corpus, training code
and endpoint. For example, half-range historical SIGReg differs from the
symmetric quadrature used here. A text retrieval score and waveform
classification accuracy have different denominators and baselines.

The archived text examples use recall among 1,024 candidates with the
paraphrase setup specific to each family. The warm examples use batch 128
unless stated otherwise. Long scratch text uses batch 128 and the base corpus.
The floor and angular examples use seed 42. Compare within a row because the
corpora, split construction and pretraining tasks can differ.

## Presets and measured comparisons

[Extrapolated] The [configuration file](../../configs/presets.yaml) also describes
experiments outside the seven archives. Vision global-anchors and two-anchors
hold four full crops fixed and vary which anchor the loss. Text already uses
two full and six local views, so those two presets are aliases. In P0 one full
and two local views stay fixed when switching from one to three anchors.
The retracted scratch arms do not support conclusions about batch size.

## Newly published text results

[Tested] Library revision `ac72049` added 89 manifests during P0 training.
These additional results were unavailable when the P0 design was fixed at
library revision `74b3a25`. We checked all 225 across 11 families and retained 209 after the same
16 exclusions. The first three additions below used public code `f6256087`.
The fourth used historical weights. These are published CPU replays, all
reporting split-A recall at 10 on the text benchmark.

| Additional archive | [Tested] Evidence | Scope limit for time series |
|---|---|---|
| [Small-batch scratch](../../experiments/text-scratch-b32-singularity/summary.md) · 19 | At batch 32 and width 256, MMSE-LW with shrinkage scored 90.23% vs 0.98% without, seed 42. | P0 keeps shrinkage on. |
| [Width and floor](../../experiments/text-ccpr-width-batch-scaling/summary.md) · 16 | At batch 32 and width 1,024 under LayerNorm, CC-PR scored 93.85% with the batch floor vs 33.98% with the dimension floor, seed 42. | P0 uses batch 256 and width 64. |
| [Spherical exponent](../../experiments/text-spherical-p-flip/summary.md) · 24 | At exponents 0.25 and 0.5 respectively, spherical log-SWD scored 85.31% and 89.84% on warm text, 84.13% and 54.89% from scratch, two-seed means. | Backbone, training length and initialization differ. The fixed 0.5 may disadvantage these recipes. No inference about other exponents. |
| [Warm controls](../../experiments/text-warm-controls-and-sweeps/summary.md) · 30 | Batch-128 VISReg gave 75.64% at weight 0.7 and 72.03% at 0.5, two-seed means. | P0 uses the transferred overall regularizer coefficient 0.6 without a weight sweep. |

[Tested] The [historical waveform pilot](https://github.com/langotime/lenepa-milets-2026/issues/2#issuecomment-7961368797)
contains four LeJEPA recipes across three regimes at seed 42 and 5,000
steps. The six other configurations use a different model. The pilot used
different masking and normalization. We preserve its transformed future-mean
task as an internal diagnostic and make no paired comparison to pilot scores.

## Cross-modality readout comparison

[Tested] These are illustrations of the different endpoints in the archives
above and the [current P0 result](summary.md). Values cannot be pooled or
ranked across rows.

| Modality | Views and representation | Readout | Example observation |
|---|---|---|---|
| Images | Four crops, ViT-S/8, last four layers | ImageNette linear accuracy | SIGReg 91.02%, Shared Gaussianization 90.75%, two-seed means |
| Text | Eight views, warm BERT-base, CLS | Parameter-free sweep, LayerNorm, split-A recall at 10 | MMSE-LW and Log-Det SNR both 93.95%, seed 42 |
| Time series | One full and two masked views, ViT-XS, layer-8 patch mean | UCR linear accuracy, mixed | MMSE-LW 91.11% and 90.16%, InfoNCE 91.20% and 90.75%, seeds 42 and 43 |

[Extrapolated] Carry over matched inputs, held-out linear probes and
separate diagnostics for heads and encoders. Temporal positions, masking,
forecast cutoffs and split units require modality-specific treatment.
Transferring a ranking, optimal exponent or preferred normalization across
these protocols needs a separate comparison.
