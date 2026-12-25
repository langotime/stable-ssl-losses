# Choosing a projection head for self-supervised learning

**The training projector — including its hidden normalization (`BatchNorm1d`, `LayerNorm`, or `norm="none"`) — is part of the SSL loss harness, chosen together with the loss via [`losses.design_projector`](../losses/projector_design.py), not an exogenous constraint of your backbone.**

See [projector theory](projector-theory.md) for formal transfer bounds, Lean 4 proofs, and counterexamples, and the [projector-constructor archive](../benchmarks/experiments/projector-constructor/summary.md) for full per-seed results, unfavorable controls, and generalization boundaries. All first-hand empirical numbers below come from **single-GPU (`1× GPU`)** setups across a limited set of models, datasets, and tasks; multi-GPU / distributed behavior is `[Extrapolated]` (contributions, extensions, and compute/token support are welcome — see [Contributing](../CONTRIBUTING.md)).

## Why a training projector exists (the shock-absorber model)

An SSL objective does not simply reward useful features — it enforces a specific **geometric normal form** on its input `z` (for example, [`SIGReg`](losses/sigreg.md) penalizes deviations from standard normal marginals along random 1D slices; [`MMSE-LW`](losses/mmse-lw.md) optimizes the spectral trace ratio $\mathrm{tr}((N + S_B)^{-1} N)/D$).

```text
views → encoder → h → projector → z → SSL loss
                  ↓               ↓
            encoder probe    projector probe
```

The projector acts as a **sacrificial shock absorber** between the encoder representation `h` and the loss input `z`:
- `[Tested]` **Without a projector** (`identity`), the encoder must satisfy the loss geometry directly. That cost `−7.9` to `−8.1 pp` on `BGE-large` validation novel R@1 and `−2.66 pp` on `ViT-S/8` `ImageNette` linear probe (`−0.2` to `−0.5 pp` on ceiling-compressed from-scratch `384d` text, `−1.84 pp` on hard 1-factor foils) — though `identity` preserved higher encoder effective rank (`EncRM`) and beat MLPs on unwhitened `H` Procrustes (`+4.1 pp` `BGE-large`, `+8.5 pp` from-scratch `384d`).
- `[Tested]` **With a nonlinear projector**, downstream retrieval and probe accuracy on `h` improve even though encoder effective rank `EncRM` drops roughly `2×` compared to `identity` — higher task accuracy and higher raw rank are separate properties.

Both probes use the same checkpoint, but **training without a head requires a separate run**. Always evaluate the features you actually plan to deploy.

> **Pretraining only (drop anti-collapse during supervised fine-tuning):** `[Paper result]` In robot manipulation with `LeWorldModel` ([Tang et al., arXiv:2612.39328](https://arxiv.org/abs/2612.39328)), retaining `SIGReg` during downstream fine-tuning improved Gaussian matching (`2.448 → 1.121`) yet lowered closed-loop task success in all three training runs (`86.82% → 81.38%`), while adapting only the projector vs. the full encoder governed distinct downstream phases (target contact vs. post-contact completion). Keep anti-collapse losses on the discarded pretraining head rather than carrying them into task fine-tuning.

---

## One starting default, and the only two switches you need

### The starting default

> **Start with `[Extrapolated]` (calibrated `[Tested]` at warm-start `BERT-base` `d=768, H=2048, D=256, B=128, V=8`):**
> `d_enc → H → D_out` with hidden **`BatchNorm1d` + `GELU`** (for [`MMSE-LW`](losses/mmse-lw.md), [`Log-Det SNR`](losses/logdet-snr.md), [`SIGReg`](losses/sigreg.md), [`VISReg`](losses/visreg.md), and [`Shared Gaussianization`](losses/shared-gaussianization.md); losses that normalize views internally such as [`CC-PR`](losses/cc-pr.md), [`InfoNCE`](losses/infonce.md), and spherical losses default to `norm="none"`), a **raw linear final layer** (no final `LayerNorm` or `L2` normalization), **`D_out ≤ min(256, d_enc // 2)`** (scaling down with `2*(B - 1)` for `MMSE-LW` at small `B`), **`H = max(2048, 2 * d_enc)`**, and **deploy `encoder_H`** (remove the head after pretraining).
>
> *(For from-scratch `ViT-S/8` with `MMSE-LW` on `ImageNette` (`B=256`, 4 global crops, 100 epochs, `[Tested]` on 2 seeds, `#61`), widening `H: 768 → 2048` at `n_hidden=1` did not close the `encoder_H` linear-probe gap (`−0.06 pp`), whereas passing `n_hidden=2` at `H=2048` (`384 → 2048 → 2048 → 192 BN+GELU`, keeping `BatchNorm1d` rather than legacy `prefer_depth_2=True` which selects `LayerNorm`) added `+1.15 pp` on `H_lin` (`83.80%` vs `82.65%`) and matched the hand-tuned 2-hidden `ReLU` reference (`84.06%` `H_lin`, `84.47%` vs `83.92%` `Z_lin`, `84.22%` vs `83.91%` `H_knn`); broader vision setups and other losses remain `[Extrapolated]`, and at `n_hidden=1` `head_Z` linear probe (`84.00%`) still beat `encoder_H` (`82.65%`), so check `Z` on validation too.)*

**Why each piece of this starting point is there:**
- **`D_out ≤ min(256, d_enc // 2)`:** caps output dimensionality well below `d_enc` (an exact linear nullspace for linear heads; a low-dimensional output bottleneck for MLPs), keeps `MMSE-LW` Cholesky cost manageable (and bounds `D` relative to `2(B - 1)` — at `B=128, D=256`, the fixed-noise slope ceiling `min(D, B-1)/(2D)` is `0.248`, scaling down to `D=64` at `B=32`), and guards against the `SIGReg` full-width cliff on unscaled fixed-norm / frozen semi-orthogonal heads (`[Tested]` on 2-seed `ViT-S/8` `#60`, halving frozen `rand_orth` `384 → 192` lifted `H_lin` by `+25.53 pp`, `30.24% → 55.77%`, consistent with norm-budget pressure and nullspace shielding, whereas trainable `BN+MLP` showed no cliff at `D=384`, `82.42%` vs `82.22%`; on `BGE-large` text, frozen `D=1024` vs `D=256` was near-null `+0.54 pp`, so the cliff is not universal across frozen heads). `D_out ≤ min(256, d_enc // 2)` remains a safe, compact default that avoids waste without hurting trainable `BN+MLP`.
- **Hidden `BatchNorm1d`:** keeps hidden-channel batch statistics well-conditioned feeding the raw linear output layer — empirically critical for `SIGReg` from scratch and on MLM warm-starts `[Tested]` and safe for `MMSE-LW` `[Tested]`.
- **Raw final linear output:** lets the loss see true scale and direction without a final `LayerNorm` fighting the objective.
- **Deploy `encoder_H`:** safe baseline across all tested losses (`[Tested]` under `SIGReg`, `H` beats `Z` by `+4.59` to `+4.93 pp` on `MantisV2` Ridge across `BGE`/`scr384`; under compact `MMSE-LW` on `ViT-S/8`, `Z` edged `H` on linear probe `83.73%` vs `82.71%` while `H` led k-NN `83.46%` vs `82.76%`, so verify `H` vs `Z` on validation when in doubt).

### The two physical switches

| Question | Scale-invariant covariance losses ([`MMSE-LW`](losses/mmse-lw.md), [`Log-Det SNR`](losses/logdet-snr.md)) | Fixed-target Gaussianizers ([`SIGReg`](losses/sigreg.md), [`VISReg`](losses/visreg.md)) |
| --- | --- | --- |
| **Switch 1: Can the head use `BatchNorm1d`?** *(see section below)* | **Yes:** keep `BatchNorm1d + GELU`.<br>**No:** set **`norm="none"`** (`Linear → GELU → Linear`). `[Tested]` Trains with `0.0–0.5%` clipping across all 4 regimes because `MMSE-LW` is invariant to global Euclidean similarities `z ↦ aQz + b`. | **Yes:** keep **`BatchNorm1d + GELU`** (`[Tested]` `+10.45 pp` over `LN` on MLM `BERT-base`, `+37.79 pp` on from-scratch `384d` BERT; on contrastively pretrained `BGE-large`, `LN` still raised clipping `14×` `3%→42%` though accuracy was mixed: `BN` `+1.37 pp` val novel, `LN` `+2.56 pp` fresh foils / `+1.42 pp` `M_TS2T`).<br>**No:** **switch the loss to `MMSE-LW` + `norm="none"`** instead of pairing `SIGReg` with `LayerNorm` or a frozen head. |
| **Switch 2: Do you need rigid `encoder_H` angles or prototype/alignment geometry?** | **No (in-modality retrieval, linear probes, Ridge):** keep the **nonlinear MLP** (deploy `H`) — the head acts as a spectral shock absorber so the encoder does not spend capacity flattening its spectrum.<br>**Yes, and post-hoc linear whitening is allowed *(recommended universal default)*:** keep `MMSE-LW + BN+MLP` and apply train-fit **mild Tikhonov-damped ZCA** (`η ≈ 0.5–0.7`) on `encoder_H` from a small unlabeled subsample (one forward pass, zero pairs). Across text and vision ([text-P0](../benchmarks/experiments/unified-p0-spectral-audit/summary.md), [vision-P0](../benchmarks/experiments/unified-vision-p0-spectral-audit/summary.md)), this preserves linear probes, improves prototype scoring and cross-model `Procrustes` alignment, and avoids the finite-anchor instability of empirical `LW-ZCA`. Use one-sided ZCA for well-spread fixed targets, or `Ridge` / two-sided mild ZCA when targets are severely anisotropic.<br>**Yes, strictly unwhitened `H`:** set `preserve_encoder_geometry=True` → **`wide_linear`** (`d_enc → H → D_out`, `norm="none"`, `activation="none"`, deploy `H`), or test [`ShieldedResidualIsometricHead`](../losses/projector_design.py) ([P1b archive](../benchmarks/experiments/unified-p1b-residual-iso/summary.md)); do **not** orthogonalize only the output layer (`SemiOrthogonalOutMLP`). | Switch 2 applies only to covariance losses; under `SIGReg`, keep `BatchNorm1d + GELU` and deploy `encoder_H`. |

---

## What batch mixing inside the head actually means (when it helps and when it hurts)

Suppose a training step feeds `B` distinct objects × `V` views (`B·V` encoder vectors of width `d_enc`) through a projector with hidden width `H`:

- **No mixing in the head (`norm="none"` or `LayerNorm`):** every vector passes through the head **independently**. Output `z_i` depends **only** on input `h_i` (`LayerNorm` normalizes *horizontally* across the `H` hidden features of one vector). Other objects in the minibatch never touch `z_i` inside the head's forward pass.
- **Batch mixing in the head (`BatchNorm1d`):** for each hidden channel `j`, `BatchNorm1d` computes the mean `μ_j` and standard deviation `σ_j` **vertically across all `B·V` examples in the current minibatch**:
  - **Forward pass:** example `i`'s hidden activation depends directly on *which other examples landed in the same batch*.
  - **Backward pass:** because `μ_j` and `σ_j` depend on every example, the gradient at the `BatchNorm1d` input is coupled across the batch (in the zero-epsilon limit, projected to zero batch-mean and zero correlation with the normalized activations along each channel).

> **Important misconception:** removing `BatchNorm1d` from the head does **not** make SSL training sample-independent or differentially private — almost every multi-view SSL loss (`MMSE-LW`, `SIGReg`, `InfoNCE`, `VICReg`, `CC-PR`) still computes batch-level covariances, slices, or negatives inside the loss itself. Turning off batch mixing in the head is about **head stability, distributed systems, and `train()` vs. `eval()` consistency of the head**.

### When `BatchNorm1d` inside the head helps
1. **Gaussianizer losses (`SIGReg`, `VISReg`, and empirically `Shared Gaussianization`):**
   - `SIGReg` matches random 1D slices to $\mathcal{N}(0, 1)$, `VISReg` explicitly penalizes per-column mean and variance, and `Shared Gaussianization` L2-normalizes views before applying an independent $\chi_D$ radius (so it does not penalize raw column moments directly, yet empirically also degrades sharply under `LayerNorm`, `−19.2 pp` on vision).
   - `[Tested]` Hidden `BatchNorm1d` (applied before learned affine `γ, β`, `GELU`, and the raw linear output layer) empirically stabilized `SIGReg` across MLM `BERT-base` (`+10.45 pp`), from-scratch `384d` BERT (`+37.79 pp`), and `ViT-S/8` (`82.22%`). `[Extrapolated]` Why hidden `BN` helps so strongly is not isolated by a single proof; [`ConstructorLaws.lean`](../lean/StableSSL/Projectors/ConstructorLaws.lean) formalizes the *output-level* separation where idealized row-wise `LayerNorm` has non-collapsed fixed points with wrong column moments while `BatchNorm` restores `mean = 0, var = 1`.
2. **Large, i.i.d. shuffled, balanced batches (`B·V ≥ 64–256`, especially vision from scratch):** `[Tested]` batch moments `μ_j, σ_j` are low-variance and give a modest boost even with `MMSE-LW` (`+1.73 pp` on `ViT-S/8` `ImageNette`).

### When `BatchNorm1d` inside the head hurts `[Extrapolated systems guidance]`
1. **Small per-GPU effective batches (`B·V < 32`, or small `B` such as `B ≤ 16–32`), gradient accumulation, or multi-GPU without `SyncBatchNorm`:** noisy micro-batch variances can destabilize `BN` (e.g., `E067` from-scratch `B=32` `BN` collapse); gradient accumulation leaves micro-batch `BN` statistics smaller than the accumulated step (note: gradient accumulation and ungathered multi-GPU batches *also* leave the SSL loss itself seeing only the micro-batch size `B`); multi-GPU training works with local per-GPU `BN`, while matching global batch statistics requires `SyncBatchNorm`.
2. **Grouped, imbalanced, streaming, or multi-domain batches (medical patients, long-tail classes, time series):** `BatchNorm1d` mixes statistics across the minibatch, which can allow views in the same batch to leak shared batch-statistics shortcuts (classic MoCo batch-BN shortcut) or absorb domain shifts when batches are non-i.i.d.
3. **`train()` vs. `eval()` mismatch in the head when probing or deploying `Z`:** `BatchNorm1d` switches from live minibatch statistics to EMA running statistics in `eval()`, which can drift under domain shift; `norm="none"` and `LayerNorm` compute the exact same head mapping in `train()` and `eval()` (encoder dropout/norm behavior still follows encoder mode).
4. **Per-example forward/gradient workflows (`vmap`, influence diagnostics):** stateless per-example forward passes work natively with `norm="none"` or `LayerNorm`, whereas stateful `BatchNorm1d` requires special handling.

**Practical takeaway:** if head-level `BatchNorm1d` conflicts with your setup, keep the default [**`MMSE-LW`**](losses/mmse-lw.md) and switch only the head to `norm="none"` (`allow_batch_mixing=False`), rather than pairing [`SIGReg`](losses/sigreg.md) or default uncentered [`Shared Gaussianization`](losses/shared-gaussianization.md) with `LayerNorm`. For long-horizon balanced vision (`B ≥ 256`) without head-level `BatchNorm1d`, [**`Shared Gaussianization`**](losses/shared-gaussianization.md) with **`center_views=True`** is now a directly supported alternative (`88.93%` `LN`, `88.08%` `norm="none"` at 400-ep `ImageNette`, leading `MMSE-LW LN` `87.91%` after trailing at ep 100, while still `1.17–2.03 pp` below hidden `BN` `90.10%` and using local-rank batch mean inside the loss). Keep `MMSE-LW` as the default for text, small batches, and short horizons.

---

## Programmatic starting heuristic (`losses.design_projector`)

```python
from losses import build_projector, design_projector

# 1. Starting default (tested cell at d=768, B=128, V=8; extrapolated elsewhere)
spec = design_projector("mmse_lw", d_encoder=768, batch_size=128, n_views=8)
head = build_projector(spec)  # 768 -> 2048 (BN+GELU) -> 256 (raw linear), deploy H

# 2. Switch 1: no batch mixing in the head (small B, grouped batches, no SyncBN)
spec_nobn = design_projector("mmse_lw", d_encoder=768, batch_size=32, allow_batch_mixing=False)
# -> 768 -> 2048 (none+GELU) -> 64, deploy H (extrapolated)

# 3. Switch 2: preserve rigid unwhitened encoder_H geometry (e.g. unwhitened Procrustes)
spec_geom = design_projector("mmse_lw", d_encoder=1024, batch_size=128, preserve_encoder_geometry=True)
# -> wide_linear 1024 -> 2048 -> 256 (none, none), deploy H (extrapolated)

# 4. Two-hidden-layer BN+GELU MLP (2-seed tested on ViT-S/8 ImageNette MMSE-LW: +1.15 pp H_lin over n_hidden=1;
#    note: explicit n_hidden=2 keeps BatchNorm1d, whereas legacy prefer_depth_2=True selects LayerNorm)
spec_vis = design_projector("mmse_lw", d_encoder=384, batch_size=256, n_views=4, n_hidden=2)
# -> 384 -> 2048 -> 2048 -> 192 (BN+GELU), deploy H (spec.evidence_tier="extrapolated" outside 3-seed BERT grid)
```

- `evidence_tier="tested"` is emitted **only** when the resolved head matches one of the exact 3-seed warm-start BERT-base factorial cells (`d_encoder=768`, `hidden_dim=2048`, `d_out=256`, `batch_size=128`, `n_views=8`, `deploy_layer="encoder_H"`). All other resolved recipes (including `B=64`, `d=384`, `d=1024`, `n_hidden=2` BN, and other losses) are flagged `evidence_tier="extrapolated"`.
- Passing `allow_batch_mixing=False` with `sigreg`, `visreg`, or `shared_gaussianization` sets `spec.recommended_loss="mmse_lw"` as an advisory pointer (re-call `design_projector("mmse_lw", ...)` if you switch losses).
- See [Section 8 of projector theory](projector-theory.md#8-closed-loop-constructor-laws-and-ood-boundaries) for the 15 Lean 4 theorems and the [experiment archive](../benchmarks/experiments/projector-constructor/summary.md) for all per-seed tables, unfavorable controls, and 2-seed generalization boundaries.

The [text model](../benchmarks/text/model.py) supports two or three linear layers and either hidden norm (`has_projector=False` supports feature extraction through `encode_backbone()` and `extract_layers()`). The [vision model](../benchmarks/vision/model.py) supports `proj_norm="batch"`, `proj_norm="layer"`, or a custom `proj_module` (such as `build_projector(spec)`).

---

## Diagnostic checklist (when tuning beyond the starting default) `[Extrapolated]`

| Question | Comparison | What to hold fixed |
| --- | --- | --- |
| Does training with a head help? | Identity, fixed linear map, learned linear map, nonlinear head | Encoder, views, optimizer schedule and evaluation layer. Identity gives `D = d`. |
| Does hidden capacity matter? | `capacity="compact"` (`2*d`) vs `"standard"` (`max(2048, 2*d)`), and `n_hidden=1` vs `2` | `D`, activation and norm; report head parameter counts. |
| Does the loss need more coordinates? | Sweep only the final layer, e.g. `D = 64, 128, 256` | `H`, views, batch size `B` and loss settings. |
| Which layer should be deployed? | Probe encoder blocks, `encoder_H`, hidden layers, and `head_Z` | One frozen checkpoint, same validation split and readout (`BN` in `eval()`). |

### Check what survives removing the head

For two frozen models in evaluation mode, compare the same held-out states in the same order before fitting any alignment map. Center encoder rows $H$ and projected rows $Z$ independently across states and compute the signed distortion $R=HH^\top-ZZ^\top$:
- When output Grams agree, encoder Grams agree exactly if the two distortions match, and only then.
- When output Grams differ, their Frobenius gap bounds the difference between $\|H_AH_A^\top-H_BH_B^\top\|_F$ and $\|R_A-R_B\|_F$.

See [`transfer_iff` and `transfer`](../lean/StableSSL/Projectors/Transfer.lean) and the [numerical checks](../tests/test_projector_transfer.py).

### Prior literature context

- `[Paper result]` [DirectCLR, Table 1](https://arxiv.org/pdf/2110.09348#page=8): ImageNet linear accuracy rose from `51.5%` (no head) to `62.7%` (fixed coordinate subset) to `66.5%` (nonlinear head).
- `[Paper result]` [SimCSE, Table 6](https://arxiv.org/pdf/2104.08821#page=8): unsupervised BERT-base STS-B Spearman × 100 was `80.9` without an MLP, `81.7` with the MLP retained (`Z`), and `82.5` with it removed after training (`H`).
- `[Paper result]` [Bordes et al., Fig. 6](https://arxiv.org/pdf/2206.13378#page=9): changing how positive pairs are constructed can reverse whether `H` or `Z` leads downstream.
- `[Paper result]` [Garrido et al., Table S5](https://arxiv.org/pdf/2206.02574#page=26): widening VICReg's hidden layers (`256 → 2048 → 8192`) improved ImageNet probe accuracy even at fixed `D = 256`.
- `[Paper result]` [LeNEPA, Table 5](https://arxiv.org/pdf/2607.00958#page=7): adding a BatchNorm+ReLU head (`D=64`) helped in 22 of 24 time-series probe comparisons, with no further gain from increasing its capacity.
- `[Paper result]` [Barlow Twins, Table 1](https://arxiv.org/pdf/2103.03230#page=5) and [Richemond et al., Table 1](https://arxiv.org/pdf/2010.10241#page=3): hidden normalization vs. embedding standardization act differently across objectives.

## When the head looks healthy but the encoder does not

Log centered effective rank, feature spread and validation performance on both sides of the head. If agreement improves only after projection, inspect the encoder gradients and probe a task-relevant attribute, such as the timing of a transient. A low loss alone cannot establish that the deployed representation preserved that attribute.

`[Paper result]` [Xue et al., Theorem 3.8](https://arxiv.org/pdf/2403.11391#page=6) give a restricted nonlinear example in which a feature survives only before projection. [Chaudhry, Table 6](https://arxiv.org/html/2605.17180v1) reports a depth sweep in which backbone accuracy improved while head accuracy fell. The opposite diagnostic risk also matters. [λ-JEPA](https://arxiv.org/abs/2609.35288) reports that regularizing projections can leave the backbone with low effective rank. Check both representations before changing the loss.

## Further reading by design question

- **What does the loss suppress?** [SimCLR](https://arxiv.org/pdf/2002.05709#page=6) probes augmentation information before and after projection. [Gui et al.](https://arxiv.org/abs/2306.03335) analyze signal expansion and shrinkage in a mixture model. [Ouyang et al.](https://arxiv.org/abs/2503.00507) derive information bounds and [Song et al.](https://arxiv.org/abs/2307.08913) study sparse projection. A small output dimension is only one way to restrict what the head transmits.
- **Which rank matters?** [Manna et al.](https://arxiv.org/abs/2609.26334) track last-layer rank. [Daneshmand et al.](https://arxiv.org/abs/2003.01652) and [Joudaki et al.](https://arxiv.org/abs/2305.18399) study normalization at initialization. These analyses do not identify a universally optimal hidden norm after training.
- **Which subspace is selected?** [Wang et al.](https://mmlab.ie.cuhk.edu.hk/archive/2007/CVPR07_reduction.pdf) distinguish two trace objectives in linear dimension reduction. The fixed-covariance comparison changes if the [shrinkage estimator](losses/mmse-lw.md#saturation-and-symmetry) is recomputed after projection. For cross-modal readouts, [Balestriero and LeCun, Table 5](https://arxiv.org/pdf/2610.39302#page=24) measure alignment at the projector separately.

[Return to the practitioner guide](../README.md#choosing-a-training-projector)
