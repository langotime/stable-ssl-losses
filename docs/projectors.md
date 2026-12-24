# Choosing a projection head for self-supervised learning

See [projector theory](projector-theory.md) for transfer guarantees and counterexamples.

A training projector maps encoder features `h` to the coordinates `z` used by the loss. Start with the features you plan to deploy. If you will deploy the encoder, evaluate **frozen encoder features** while choosing the projector.

```text
views → encoder → h → projector → z → SSL loss
                  ↓               ↓
            encoder probe    projector probe
```

Both probes use the same checkpoint. **Training without the head requires a separate run.** A predictor, when present, estimates a target representation. [BYOL](https://arxiv.org/abs/2006.07733) uses both components. The random one-dimensional slices in SIGReg are a third operation inside the loss.

## Start with a reproducible configuration

Count linear layers when reporting depth. In `d → H → H → D`, the encoder supplies `d` features, the two hidden layers each have width `H`, and the loss receives `D` coordinates per view. Pass the raw final linear output to the loss in shape `(V, B, D)`. See the [notation and metrics](glossary.md).

| Use case | Starting head | Decision |
| --- | --- | --- |
| Pretrained text, [MMSE-LW](losses/mmse-lw.md), **in-modality** | `d → 2048 → 256`, `BatchNorm1d` + GELU (or `none` + GELU to avoid head-level batch mixing; `2`-hidden `LayerNorm` + GELU for peak) | `[Tested]` In 3-seed warm-start BERT-base factorizations (`#53`, `#54`), `BN + GELU` (`96.71%` val novel R@1) and unnormalized `none + GELU` (`96.39%`) both beat 1-hidden `LN + GELU` (`95.70%`), with `0%` gradient clipping; 2-hidden `LN + GELU` reached `97.30%` on `H` (`98.50%` on `Z`). In 2-seed generalization checks (`#55`), `BN + GELU` and `none + GELU` stayed collapse-free and beat `identity` on `BGE-large` (`+7.91 / +8.11 pp` val novel R@1) and hard 1-factor foils on from-scratch `384d` BERT (`+1.84 / +1.76 pp`, while `val novel` was ceiling-compressed near `98.2–98.8%`). |
| Pretrained text, [MMSE-LW](losses/mmse-lw.md), **cross-modal PRH** | `wide_linear` (`d → H → D_out`, no norm/act, deploy `H`) for unwhitened `H` Procrustes / high `EncRM`; `1`-hidden `BN/none + GELU` (deploy `Z`) for pretrained Procrustes or `text→TS` Ridge | `[Tested]` On BERT-base (`#53`), nonlinear heads matched linear heads on `MantisV2` Ridge (`74.8–75.0%` vs `75.3%`), dropped unwhitened `H` Procrustes (`−3.0` to `−4.0 pp`), and lifted `Z` Procrustes (`71.3–71.4%`). In 2-seed generalization checks (`#55`), `wide_linear` again protected `H` Procrustes (`+5.66 pp` `BGE-large`, `+10.16 pp` from-scratch `384d`) and boosted scratch `TS→text` Ridge (`+3.33 pp`), **but** trailed nonlinear MLPs on `text→TS` Ridge (`−1.03 pp` `BGE`, `−2.83 pp` scratch) and beat `MLP head_Z` on from-scratch Procrustes (`70.90%` vs `68.21%`). |
| Text, [SIGReg](losses/sigreg.md) | `d → H → D_out` (`D_out ≤ d/2`), `BatchNorm1d` + GELU, deploy `H` | `[Tested]` Matched all-view pooling (`n_global=None`, `#54`, `#55`): `BN` beat `LN` by `+10.45 pp` on MLM BERT-base (3 seeds) and `+37.79 pp` on from-scratch `384d` BERT (2 seeds; `DiD = +38.13 pp` vs `MMSE-LW`). On contrastively pretrained `BGE-large` (`#55`), `LN` still raised clipping `14×` (`3.0% → 42.0%`), but accuracy was mixed (`+1.37 pp` val novel, `−2.56 pp` fresh foils) and `MLP+LN` beat frozen `rand_orth` (`d=256`). Deploy `H` (`+4.59 / +4.93 pp` over `Z` on `MantisV2` Ridge across `BGE`/`scr384`). |
| Balanced images, [SIGReg](losses/sigreg.md), [MMSE-LW](losses/mmse-lw.md), or [Shared Gaussianization](losses/shared-gaussianization.md) | `384 → 2048 → 2048 → 256`, BatchNorm1d + ReLU (reference) or compact `384 → 768 → 192`, BatchNorm1d + GELU | `[Tested]` On 100-epoch `ViT-S/8` `ImageNette` (2 seeds, `#55`, prior `BN` vs `LN` exposure disclosed), compact `BN+GELU` beat `identity` (`+2.66 pp` linear) and avoided full-width `SIGReg` collapse (`82.22%` vs collapsed `30.24%`), while the 4-factor wider/deeper 3-layer reference head (`2048→2048→256 BN+ReLU`) beat the compact head by `+1.35 pp` on `H` linear probe (`84.06%` vs `82.71%`). |
| Time series with next-latent prediction | [LeNEPA](https://arxiv.org/pdf/2607.00958#page=4) uses BatchNorm, ReLU and a 64-dimensional output | `[Paper result]` This is a temporal prediction recipe. Check whether the views preserve timing and amplitude before borrowing an image recipe. |

### Programmatic label-free starting heuristic (`design_projector`)

Use `losses.design_projector` and `losses.build_projector` to construct a starting head directly from `(loss, d_encoder, batch_size, n_views, deployment_target, aligner, allow_batch_mixing)` without downstream oracle labels:

```python
from losses import build_projector, design_projector

spec = design_projector(
    "mmse_lw",
    d_encoder=1024,
    batch_size=128,
    n_views=8,
    deployment_target="cross_modal_prh",
    aligner="ridge",
)
head = build_projector(spec)  # raw linear final output, no final LN/L2
```

`evidence_tier="tested"` is emitted **only** for the exact 3-seed warm-start BERT-base calibration tuple (`loss in {"mmse_lw", "sigreg"}`, `d_encoder=768`, `batch_size in {64, 128}`, `n_views=8`, default hidden width, no rank/energy cap override); all other widths (including `d_encoder=1024` above), overrides, from-scratch/vision regimes, and other losses in `LOSS_REGISTRY` are flagged `evidence_tier="extrapolated"`. See [Section 8 of projector theory](projector-theory.md#8-closed-loop-constructor-laws-and-ood-boundaries) and the [projector-constructor experiment archive](../benchmarks/experiments/projector-constructor/summary.md) for the proved constraints and 2-seed generalization boundaries.

The [text model](../benchmarks/text/model.py) supports two or three linear layers and either hidden norm. Its `has_projector=False` option supports feature extraction through `encode_backbone()` and `extract_layers()`. The training forward pass requires a head. The [vision model](../benchmarks/vision/model.py) supports `proj_norm="batch"` and `proj_norm="layer"`. BatchNorm pools views and objects together in training. LayerNorm operates across hidden features of one view. Record the reduction axes and train/eval mode.

## Which change is worth testing?

| Question | Comparison | What to hold fixed |
| --- | --- | --- |
| Does training with a head help? | Identity, fixed linear map, learned linear map, nonlinear head | Encoder, views, optimizer schedule and evaluation layer. Identity gives `D = d`. Include a width-matched head if the loss depends on dimension. |
| Does hidden width matter? | Change `H` for both hidden layers | `D`, depth, activation and norm |
| Does the loss need more coordinates? | Change only the final layer, for example `D = 64, 128, 256` | `H`, views, number of distinct objects and loss settings |
| Does depth help? | Compare `d → H → D` with `d → H → H → D` | Same hidden width and output, with parameter counts reported. The text implementations also differ in hidden bias. |
| Which features should be kept? | Probe encoder blocks, encoder output, hidden head layers and final projection | One frozen checkpoint, same validation split and readout. Run BatchNorm in evaluation mode. |

These comparisons are diagnostic suggestions `[Extrapolated]`. Choose on validation data, retain a held-out test set and report variation across seeds. If a smaller head ties a larger one within the observed variation, prefer the cheaper configuration.

### Choose the simplest head that preserves the required information

[Extrapolated] Write down two contrasts before choosing an architecture. Which view difference should disappear at the output? Which attribute must stay separable at the output or available before the head?

1. **Try identity** when both requirements already hold at the encoder. Include a separate no-head training run if training utility is the question.
2. **Try a fixed map** when the unwanted directions are known. Measure [signal loss and noise amplification](projector-theory.md#3-how-wide-and-how-stable) before widening. If the subspaces are nearly parallel, revisit the views.
3. **Fit a linear map** when the directions depend on the data. For covariance objectives compare with the [fixed-pair spectral solution](projector-theory.md#mmse-with-fixed-covariances). Estimate it on training data only. Recheck the actual loss after refitting its noise model.
4. **Add a hidden activation** if no single linear map can meet the [contrast constraints](projector-theory.md#2-when-is-a-separate-training-head-necessary). Check inactive ReLU channels or small GELU slopes. Compare a second hidden layer at fixed output size.
5. **Check both sides** of the head. Record rank, the [gradient direction](projector-theory.md#which-gradients-reach-the-encoder) and held-out task performance at the layer to be deployed. When testing platonic convergence, compare [centered Grams and signed distortions](projector-theory.md#1-does-agreement-survive-removing-the-heads) on corresponding states before fitting any alignment.

### Check what survives removing the head

For two frozen models in evaluation mode, compare the same held-out states in the same order, before fitting any alignment map. Use one row per state. When pooling views, apply the head to each view first, then average each layer separately. Center the encoder rows $H$ and projected rows $Z$ independently across states. Record their scales. Compute the signed distortion $R=HH^\top-ZZ^\top$ for each model.

- When output Grams agree, encoder Grams agree exactly if the two distortions match, and only then. For a reference model without a head, set $Z=H$ on that side. For a missing checkpoint head, the distortion is unknown.
- When output Grams differ, their Frobenius gap bounds the absolute difference between the encoder Gram gap $\|H_AH_A^\top-H_BH_B^\top\|_F$ and $\|R_A-R_B\|_F$. Compare all three quantities on the same rows. This measures geometry on those states. A task probe still has to check whether a specific attribute survives.

See [`transfer_iff` and `transfer`](../lean/StableSSL/Projectors/Transfer.lean) and the [numerical examples](../tests/test_projector_transfer.py).

### First separate training from extraction

- `[Paper result]` [DirectCLR, Table 1](https://arxiv.org/pdf/2110.09348#page=8) reports ImageNet linear accuracy of 51.5% for SimCLR on the full encoder output, 62.7% for a fixed subset of coordinates and 66.5% for a nonlinear head. A fixed subset changes which features receive the loss, even with zero learned head parameters.
- `[Paper result]` [SimCSE, Table 6](https://arxiv.org/pdf/2104.08821#page=8) separates all three choices for unsupervised BERT-base. STS-B development Spearman correlation × 100 was 80.9 without an MLP, 81.7 with the MLP retained and 82.5 with it used only in training.
- `[Paper result]` [Bordes et al., Fig. 6](https://arxiv.org/pdf/2206.13378#page=9) show why the readout depends on the task. Changing from augmented image pairs to supervised same-class pairs reversed the encoder advantage on ImageNet.

### Change hidden capacity and loss dimension independently

`[Paper result]` [Garrido et al., Table S5](https://arxiv.org/pdf/2206.02574#page=26) held the VICReg output at 256. ImageNet online linear accuracy rose from 61.36% to 64.16% to 65.01% as both hidden widths went from 256 to 2048 to 8192. The original [VICReg, Table 12](https://arxiv.org/pdf/2105.04906#page=21) varied hidden and output widths together.

`[Paper result]` [LeJEPA, Tables 1d and 4](https://arxiv.org/pdf/2511.08544#page=13) illustrates why these choices can move independently. The 64-dimensional projection led all four columns of the ViT-L/14 output sweep. In a [separate ImageNet-100 comparison](https://arxiv.org/pdf/2511.08544#page=42) without a predictor or weight averaging, three layers beat one on all three backbones. [LeNEPA, Table 5](https://arxiv.org/pdf/2607.00958#page=7) reports improvements in 22 of 24 probe comparisons from adding a head, with no further gain from larger or deeper heads.

**If the covariance loss barely moves**, count distinct objects before widening the output. At `B = 32, D = 256`, the [MMSE rank bound](losses/mmse-lw.md#what-shrinkage-cannot-fix) leaves only the interval [0.879, 1] to three decimals. More views can improve noise estimates while the number of independent centroid directions stays bounded by 31. Try a smaller output or more objects. Compare validation scores across widths, since each width has a different loss floor. For very wide outputs the dense solver also gets expensive. See [CC-PR](losses/cc-pr.md) for a cheaper alternative.

**When widening a directional head**, also check the loss floor. [Tested] In the [v2 width sweep](../benchmarks/experiments/text-ccpr-width-batch-scaling/summary.md) with hidden LayerNorm at $D=1024$, $B=32$, seed 42, the batch-aware floor $1/(B-1)$ gave 64.16% technical-to-Mantis recall at ten versus 47.46% for $1/D$ and 60.35% for 0.01. The extended grid gave 66.41%, 49.71% and 60.84%. The comparison does not isolate the role of clipping.

In this single-seed [replay](../benchmarks/examples/cpu_analysis.py), each split used 2,000 pairs for ridge fitting, 1,024 for regularization selection, no separate calibration pairs and 1,024 test pairs. Neural training used zero cross-modal pairs. Varying the floor at fixed width cannot establish an optimal width or a universal effect size.

### Put normalization in the right place

[Tested] The [v2 sweep](../benchmarks/experiments/text-paramfree-sweep/summary.md) used pretrained BERT-base, 128 objects, eight views and 256 output coordinates. Values show technical-to-Mantis recall at ten on the original grid for seed 42. Each linear map used 2,000 fit pairs. Neural training used zero paired examples.

| Objective | Hidden BatchNorm | Hidden LayerNorm |
| --- | ---: | ---: |
| [MMSE-LW](losses/mmse-lw.md) | 73.83% | 73.24% |
| [SIGReg](losses/sigreg.md), historical [0, 3] interval and weight 0.5 | 61.33% | 37.89% |

Compare within rows. MMSE-LW uses all eight views uniformly, while SIGReg uses two global anchors for agreement. The small MMSE-LW difference does not establish a winning norm. The SIGReg result concerns this warm-start recipe.

- **Hidden normalization** changes training dynamics. BatchNorm uses batch statistics during training. LayerNorm centers each example across features. [Richemond et al., Table 1](https://arxiv.org/pdf/2010.10241#page=3) isolate the locations of normalization in BYOL and SimCLR.
- **Final normalization** constrains what the loss can see. Final LayerNorm restricts centered features to a subspace of dimension at most `D − 1`. Unit normalization removes radial variation above the norm floor. Both constraints interfere with matching a full-dimensional standard Gaussian.
- **Loss-side normalization** belongs to the objective. Leave the internal normalization of spherical losses intact. `[Paper result]` In [Barlow Twins, Table 1](https://arxiv.org/pdf/2103.03230#page=5), removing hidden BatchNorm changed top-1 from 71.4% to 71.2%. Removing embedding standardization as well reduced it to 53.4%.

## When the head looks healthy but the encoder does not

Log centered effective rank, feature spread and validation performance on both sides of the head. If agreement improves only after projection, inspect the encoder gradients and probe a task-relevant attribute, such as the timing of a transient. A low loss alone cannot establish that the deployed representation preserved that attribute.

`[Paper result]` [Xue et al., Theorem 3.8](https://arxiv.org/pdf/2403.11391#page=6) give a restricted nonlinear example in which a feature survives only before projection. [Chaudhry, Table 6](https://arxiv.org/html/2605.17180v1) reports a depth sweep in which backbone accuracy improved while head accuracy fell. The opposite diagnostic risk also matters. [λ-JEPA](https://arxiv.org/abs/2609.35288) reports that regularizing projections can leave the backbone with low effective rank. Check both representations before changing the loss.

## Further reading by design question

- **What does the loss suppress?** [SimCLR](https://arxiv.org/pdf/2002.05709#page=6) probes augmentation information before and after projection. [Gui et al.](https://arxiv.org/abs/2306.03335) analyze signal expansion and shrinkage in a mixture model. [Ouyang et al.](https://arxiv.org/abs/2503.00507) derive information bounds and [Song et al.](https://arxiv.org/abs/2307.08913) study sparse projection. A small output dimension is only one way to restrict what the head transmits.
- **Which rank matters?** [Manna et al.](https://arxiv.org/abs/2609.26334) track last-layer rank. [Daneshmand et al.](https://arxiv.org/abs/2003.01652) and [Joudaki et al.](https://arxiv.org/abs/2305.18399) study normalization at initialization. These analyses do not identify a universally optimal hidden norm after training.
- **Which subspace is selected?** [Wang et al.](https://mmlab.ie.cuhk.edu.hk/archive/2007/CVPR07_reduction.pdf) distinguish two trace objectives in linear dimension reduction. The fixed-covariance comparison changes if the [shrinkage estimator](losses/mmse-lw.md#saturation-and-symmetry) is recomputed after projection. For cross-modal readouts, [Balestriero and LeCun, Table 5](https://arxiv.org/pdf/2610.39302#page=24) measure alignment at the projector separately.

[Return to the practitioner guide](../README.md#choosing-a-training-projector)
