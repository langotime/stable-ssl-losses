[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `Shared Gaussianization`

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px images, `BERT-base`/`BERT-small` text, 6L event transformer; not validated on long-tail images, ImageNet-1K, or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.

| Property | Value |
| :--- | :--- |
| **Family** | Gaussian Matching (single-term, zero-`λ`, unclamped U-statistic) |
| **Provenance** | `[Adapted]` from Zhao, Chen, Zhang, Zou & Che (Oct 2026), *Shared Gaussianization* |
| **Implementation** | [`losses/gaussian.py`](../../losses/gaussian.py) · `SharedGaussianizationLoss` · `build_loss("shared_gaussianization")` |
| **Upstream / Related** | Paper: [arXiv:2610.10299](https://arxiv.org/abs/2610.10299) *(no official repository published yet)* |
| **Precision & Cost** | **`fp64`** (`@compiler_disable`, AMP disabled) · $O(V B D + B D M + B M K)$ · linear in width $D$ (`1.6–3.6 ms/step` at $D=256$) |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** **Balanced from-scratch image pretraining (`ViT` / CNN, `BatchNorm`, large batch $B \ge 256$)** when you want **`SIGReg`-grade accuracy (`90.75%` L2, `90.88%` SGD, `89.27%` raw `last4` k-NN, `0` pre-LN patch spikes) with zero `λ` tuning** and fast linear-$D$ scaling.
- **Avoid when:**
  - **Text / discrete tokens or small batches ($B \le 32$):** Dropped sharply on warm-start text (`24.7%` `BN`, `17.7%` `LN`) and suffered **complete backbone collapse** (`RankMe = 6.0`, projector `RankMe = 1.1`) on small-batch scratch text.
  - **`LayerNorm` projectors** (fails on both warm and scratch text).

---

## 2. Exact Mathematics & Symmetry

For projected views $Z \in \mathbb{R}^{V \times B \times D}$ in `float64`:
1. L2-normalize each view: $u_{v,b} = z_{v,b} / \max(\|z_{v,b}\|_2, 10^{-8}) \in S^{D-1}$.
2. Average across all $V$ views of each object: $\bar{u}_b = \frac{1}{V}\sum_{v=1}^{V} u_{v,b}$. Notice $\|\bar{u}_b\|_2 = 1$ **iff** all views agree; view disagreement shrinks $\|\bar{u}_b\|_2 < 1$.
3. Multiply each centroid by an independent $\chi_D$-distributed random radius $r_b = \|\eta_b\|_2$ ($\eta_b \sim \mathcal{N}(0, I_D)$): $y_b = r_b \bar{u}_b$.
4. Apply a single **unclamped** off-diagonal U-statistic 1D-sliced Epps–Pulley normality test against $\mathcal{N}(0, I_D)$ integrated symmetrically over $[-3, 3]$ ($M = 1024$ unit slices, $K = 17$ nonnegative knots on $[0, 3]$ representing the symmetric $33$-knot grid on $[-3, 3]$ via even symmetry, `batch_scale = 1.0`):

$$\hat{\varphi}_m(t) = \frac{1}{B}\sum_{b=1}^{B} e^{i t \langle y_b, w_m\rangle}, \qquad U_2 = \frac{B|\hat{\varphi}_m(t)|^2 - 1}{B - 1}, \qquad \phi(t) = e^{-t^2/2}$$

$$\mathcal{L}_{\text{SG}} = \frac{1}{M}\sum_{m=1}^{M}\int_{-3}^{3}\!\Big(U_2 - 2\operatorname{Re}\hat{\varphi}_m(t)\phi(t) + \phi(t)^2\Big)\phi(t)\,dt.$$

### Population Theorem & Radial Gradient Behavior
- **Single-term coupling:** At the population optimum, $y \sim \mathcal{N}(0, I_D)$ **if and only if** views agree almost surely ($\|\bar{u}\| = 1$) **and** the shared direction is uniform on $S^{D-1}$. Thus one normality test enforces both invariance and all-order spread with **zero balance weight `λ`**.
- **Per-sample spherical invariance:** Because $z_{v,b}$ is L2-normalized before averaging, both `global_rad_frac` and `per_sample_rad_frac` vanish (`~2.5e-18`), while the *centroid length* $\|\bar{u}_b\|$ carries the view-alignment gradient into the Gaussianity test.
- **Why the U-statistic stays unclamped:** Negative finite-sample batch estimates are valid, unbiased realizations of the discretized integral under independent samples. On Event streams, `20.45%` of batches had `neg_batch_flag == 1` with zero instability (`0.28%` clipping), and on Images and Text `0.0%` of batches were negative.

### What We Changed vs. Original Formulations (Hyperparameters Removed)
- Extended Zhao et al. (`arXiv:2610.10299`) from `V = 2` to **arbitrary `V ≥ 2` views**.
- Used **deterministic symmetric trapezoidal quadrature** on `[-3, 3]` (`17` nonnegative knots = `33`-knot symmetric grid, `fp64`), **unclamped** off-diagonal U-statistic, fixed `batch_scale = 1.0`, and isolated RNG streams for radii and slices — eliminating frequency-sampling and `λ` tuning while matching `SIGReg` (`λ = 0.02`, official minimal-example default) on `ImageNette` untuned.

---

## 3. Mechanistic & Layer-by-Layer Behavior

### Why It Matches `SIGReg (λ=0.02)` on Balanced Images (`ViT-S/8`, 400 ep)
- **Epoch trajectory (`last4` L2):** Starts slightly slower than `MMSE-LW` (`ep 100: 83.71%` vs `86.76%`), then climbs steadily (`ep 200: 88.64% → ep 300: 90.59% → ep 400: 90.75%`, `+7.05 pp` over ep 100→400) to statistically tie `SIGReg (λ=0.02)` (`91.02%`, diff `-0.27 pp [-0.80, +0.27]`), post the highest observed SGD mean (`90.88%` vs `90.55%`, within `< 2 pp`), and tie `VISReg 1:1:1` on raw `last4` k-NN (`89.27%` vs `89.22%`; `L12` raw k-NN `89.58%` vs `VISReg 1:1:1` `90.14%` and `SIGReg` `89.55–89.66%`).
- **4-depth layer sweep (`[CLS]` L2 / `patch_mean` L2 / `PR_c`):**
  - `L3`: `75.45% / 77.40%` (`PR_c 15.9`)
  - `L6`: `83.45% / 84.22%` (`PR_c 26.5`)
  - `L9`: `88.79% / 87.26%` (`PR_c 48.2`)
  - `L12`: **`90.45% / 88.84%`** (`PR_c 60.9`, `L9 → L12 +1.66 pp`, `BB RankMe = 234.9 / 384`, `Proj RankMe = 100.5`).
- **Clean readouts & zero outlier spikes:** `last4 MLP = 91.18%`, `L12 CLS+PM = 91.17%`, $C_w$-whitened k-NN reaches `90.80%` (`90.38%` val-selected). Pre-LN (`norm=False`) `L12` patch-norm `max/p50` averaged `1.432` with **`0 / 3,925` images `>3×`** on both seeds, `0.06%` gradient clipping, and fast `3.55 ms/step` loss compute (`8.37 s/ep`).

### Why It Fails on Text (Nuisance-Preference Mechanism & Local-Crop Variance)
Theorem 3 of Zhao et al. (`arXiv:2610.10299`) shows that away from the global optimum, **injecting view-specific nuisance noise can decrease the Shared Gaussianization loss to first order** — "Gaussianizing" the centroid using augmentation noise rather than semantic alignment (an optimization gap that led the authors to also study an explicit alignment-weighted variant `SG_α`).

Our Text benchmarks are consistent with this vulnerability:
- **Warm-start Text (`B=128, V=8`):** Drops to **`24.67%`** (`BN`, `proj RankMe = 36.6`) and **`17.66%`** (`LN`, `proj RankMe = 29.7`), with **`5.5×` higher local-crop within-view variance** (`2.335` vs `0.428` global, compared to `0.055 / 0.037` for `MMSE-LW`).
- **Small-batch scratch Text (`B=32, V=8, D=256`):** Complete backbone and projector collapse (`BB RankMe = 6.0`, `Proj RankMe = 1.1`, retrieval `6.35%`).
- **Rules out negative-loss runaway:** The fraction of batches with `neg_batch_flag == 1` was **`0.0%`** across every text run — ruling out negative U-statistic runaway (whether the failure stems primarily from nuisance preference, `V = 8` multi-view pooling, or normalization remains unresolved without further ablations).

### Event Streams (`L6` Lead vs. `L2` Reversal)
On 5k Event streams (`V = 6`, symmetric protocol), `Shared Gaussianization` was the **highest-scoring trained SSL loss at final layer `L6`** (`90.18%` compositional F1, retaining `78.9%` on the rare factor vs `42.3%` `MMSE-LW` and `17.2%` `SIGReg`, despite `20.45%` negative U-stat batches). However, on the **intermediate layer sweep**, it stayed nearly flat (`L2 92.90% → L4 92.60% → L6 90.18%`) and was overtaken at `L2` by `CC-PR` (`95.48%`) and `MMSE-LW` (`95.31%`; note layer-matched `L2` `random_init` was not archived).

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Balanced Images (`ImageNette`)** | `ViT-S/8`, `400 ep`, `BN`, `B=256` | **`90.75%`** L2 · **`90.88%`** SGD · **`89.27%`** raw `last4` k-NN · `91.18%` MLP | Statistically ties `SIGReg (λ=0.02)` (`-0.27 pp`) with **zero `λ`**; ties `VISReg 1:1:1` on `last4` raw k-NN; `0/3,925` spikes; `0.06%` clip. |
| **Event Streams (`5k` steps, symmetric `V=6`)** | `B=128, V=6, D=256` | `99.04%` coarse · **`L6: 90.18%`** · `L2: 92.90%` comp. | Highest trained SSL at `L6` (`+18.5 pp` vs `SIGReg`); overtaken at `L2` by `CC-PR`/`MMSE-LW`. |
| **Warm-Start Text (`BN` / `LN`)** | `B=128, V=8, D=256` | `24.67%` (`BN`) / `17.66%` (`LN`) | **Fails** (`-14.6` to `-21.7 pp` vs `MMSE-LW`; `proj RankMe 30–37`). |
| **Scratch Text (`LN`, `B=32`)** | `B=32, V=8, D=256` | `6.35%` canonical (`BB RankMe = 6.0`, `Proj = 1.1`) | **Full collapse** (even with `0%` negative batches). |

---

## 5. Known Failure Modes & Limitations

1. **Do not use on text, small batches, or `LayerNorm`:** Collapses completely at `B = 32` scratch text and underperforms badly on warm text (consistent with Zhao et al.'s nuisance-preference theorem).
2. **Early epochs lag `MMSE-LW`:** At epoch 100 on `ImageNette`, trails `MMSE-LW` by `-3.05 pp` (`83.7%` vs `86.8%`) before overtaking by epoch 200–400.
3. **Untested regimes:** Long-tail images (`Galaxy10` / `ImageNet-LT`), `10k+` horizons, and `V = 2` vs `V = 8` text ablations remain `[Extrapolated]`.

---

## 6. Quick Usage

```python
import torch
from losses import SharedGaussianizationLoss

views = torch.randn(4, 256, 256, requires_grad=True)   # (V, B, D), balanced images, BN, large B
criterion = SharedGaussianizationLoss(num_slices=1024) # zero lambda
radius_gen = torch.Generator().manual_seed(0)
slice_gen = torch.Generator().manual_seed(1)
loss, metrics = criterion(
    views,
    return_metrics=True,
    radius_generator=radius_gen,
    slice_generator=slice_gen,
)  # metrics: centroid_norm_mean, neg_batch_flag
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Run strictly in **`fp64`** with **`@torch.compiler.disable`** and AMP autocast disabled internally; regenerate exact `fp64` quadrature knots/weights if the module is cast to `bf16`/`fp16`.
  - Chunk slices (e.g., `slice_chunk_size = 256`) to cap peak VRAM.
  - **Never zero-clamp** $U_2$ or the final loss (`batch_scale = 1.0`); negative batch values are valid unbiased U-statistic realizations.
  - Use symmetric trapezoidal weights on `[-3, 3]` (`17` nonnegative knots on `[0, 3]` = `33`-knot symmetric grid with doubled interior weights `2*dt`).
  - Pass independent `radius_generator` and `slice_generator` for deterministic reproducibility and checkpoint resumption.
- **Minimal regression check:** Verify finite loss/grad on `(4, 64, 128)`, per-sample scale invariance, exact reproducibility with fixed generators, and that `.bfloat16()` casting preserves exact `fp64` quadrature.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `centroid_norm_mean`, `neg_batch_flag`.
  - *External diagnostics to compute in trainer:* backbone & projector `RankMe`, and within-view global vs. local variance when `V > 2`.
- **Conditional symptom → action triage:**
  - Sharp projector `RankMe` collapse or low `centroid_norm_mean` on text / `LN` / small `B` → switch to `MMSELWLoss` or `CCPRLoss` (do not clamp `SharedGaussianizationLoss`).
  - `neg_batch_flag == 1` on `5–25%` of batches with stable accuracy and low clipping → expected U-statistic noise, not a bug.

</details>
