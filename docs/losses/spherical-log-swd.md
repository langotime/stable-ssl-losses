[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `Spherical log-SWD`

> [Tested] [Native time-series LeJEPA](../../benchmarks/timeseries/results/recipes/spherical_log_swd.md) · Three anchors reduced error on frequency extrapolation at both seeds. The exponent was fixed at 0.5. [Protocol and limits](../../benchmarks/timeseries/results/summary.md)

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px images, `BERT-base`/`BERT-small` text, `Qwen3-4B-Base` soft-prefix decoding; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.

| Property | Value |
| :--- | :--- |
| **Family** | Spherical (higher-order 1D Sliced Wasserstein, log-coupled) |
| **Provenance** | `[Our formulation]` combining spherical positive coherence with 1D `SWD²` from **VISReg** in log space |
| **Implementation** | [`losses/spherical.py`](../../losses/spherical.py) · `SphericalLogSWDLoss` · `build_loss("spherical_log_swd")` |
| **Upstream / Related** | Uses 1D `SWD²` Algorithm 1 from [altoslabs/visreg](https://github.com/altoslabs/visreg) ([arXiv:2606.02572](https://arxiv.org/abs/2606.02572)) |
| **Precision & Cost** | `fp32` (AMP disabled internally) · $O(V B M (D + \log B))$ · linear in projector width $D$ |

---

**Single-group spread.** `criterion.spread(samples)` takes one `(N, D)`
tensor and returns the differentiable scalar `R` before weighting, logarithm
or view agreement. The [LeNEPA example](../../benchmarks/timeseries/README.md)
computes it separately over the tokens of each series and layer.

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** **Imbalanced / long-tail images** when you want zero-`λ`, crash-free training (`0/4` image crashes; `0/16` across all spherical image runs; highest observed `Galaxy10` Macro-F1 and k-NN), and **long-horizon stability** (`10k` warm-start `BN` and `20k` from-scratch `LN` runs where `Spherical log-SIGReg` loses steam from zero-clamping).
- **Avoid when:**
  - You want peak linear top-1 & raw cosine k-NN on **balanced** from-scratch images (trails `SIGReg` / `Shared Gaussianization` by `~2 pp`).
  - You train from scratch with **`BatchNorm`** on text at default `p = 0.5` (requires `p = 0.25` in that regime — see the initialization flip below), or on **warm-start `LayerNorm`** text (where `MMSE-LW` and `CC-PR` are stronger).

---

## 2. Exact Mathematics & Symmetry

See [shared log coupling](../glossary.md#spherical-log-coupling) for the floors, effective weights and scale conditions.

Use $\sqrt{D}$-scaled normalized rows $x_{v,b} = \sqrt{D}\,z_{v,b}/\max(\|z_{v,b}\|_2, 10^{-6})$, draw $M$ unit random directions $W \in \mathbb{R}^{D \times M}$, sort projected coordinates along the batch dimension, and compare against standard normal quantiles $q_i = \Phi^{-1}\!\big(\frac{i}{B+1}\big)$ for $i = 1,\dots,B$:

$$\mathrm{SWD}^2(x_v) = \frac{1}{B M}\sum_{m=1}^{M}\sum_{i=1}^{B}\Big(\mathrm{sort}_i\big((x_v W)_{:,m}\big) - q_i\Big)^2$$

$$\mathcal{L}_{\text{sph-log-SWD}} = -\log\max(I_{\text{inv}}, 10^{-6}) + \frac{p}{V}\sum_{v=1}^{V}\log\!\big(\mathrm{SWD}^2(x_v) + \varepsilon_{\log}\big), \qquad p = 0.5,\;\varepsilon_{\log} = 0.01.$$

### Why sorting works

For one slice, sort the projected batch into $x_1\le\dots\le x_B$. Matching in the same order as the quantiles minimizes the squared cost over every permutation $\sigma$, including when values coincide.

$$0\le C(x,q)=\frac1B\sum_i(x_i-q_i)^2\le C(x,q\circ\sigma).$$

> **Lean** · [`StableSSL.SWD.sorted_optimal`, `StableSSL.SWD.cost_nonneg` and `StableSSL.SWD.cost_zero_iff`](../../lean/StableSSL/SWD.lean) prove optimality for two nondecreasing sequences and zero cost exactly for identical sequences for the mathematical cost when $B>0$. Both losses require $B\ge2$. The [Python helper](../../losses/_common.py) uses a finite, equally weighted Gaussian quantile grid. This approximates matching to a continuous Gaussian.

For a spherical unit direction $W$ and a fixed row $u$,

$$\mathbb E_W\langle\sqrt D\,u,W\rangle^2=\|u\|^2.$$

This gives one for a unit row, less for a short row. A finite set of sampled directions need not attain that average. Each empirical slice uses its own optimal assignment. VISReg shares directions across views, whereas log-SWD draws a new set per view.

> **Lean** · [`StableSSL.Angular.scaled_projection`, `StableSSL.Angular.surface_spherical`](../../lean/StableSSL/Angular.lean) establish this for the uniform sphere. [`StableSSL.SWD.sliced_optimal`](../../lean/StableSSL/SWD.lean) proves the finite average is minimal over per-slice permutations.

### Near-zero escape vs SIGReg

Because positive scaling preserves sort order, for any $a \ge 0$ the sliced cost is an exact quadratic polynomial in $a$:

$$\mathrm{SWD}^2(a X) = \frac{1}{B}\sum_{i=1}^{B} q_i^2 - 2 a\, c_1 + a^2 c_2, \qquad c_1 = \frac{1}{B M}\sum_{m=1}^{M}\sum_{i=1}^{B} q_i\, y_{m,i}, \qquad c_2 = \frac{1}{B M}\sum_{m=1}^{M}\sum_{i=1}^{B} y_{m,i}^2,$$

where $y_m = \mathrm{sort}(X w_m)$. For centered strictly increasing quantiles ($\sum_i q_i = 0$), Chebyshev's rearrangement identity gives $c_1 > 0$ whenever at least one slice is non-constant, so the right-hand derivative at $a = 0^+$ is **strictly negative** ($-2 c_1 < 0$). Consequently:
- **Against Euclidean MSE invariance:** For any $\lambda > 0$ and any batch size $B \ge 2$, the linear outward pull $-2\lambda c_1 a$ beats quadratic invariance $(1-\lambda)c_{\rm inv} a^2$ near $a = 0^+$, so $Z = 0$ is **never** a local minimum — in sharp contrast to [`SIGReg`](sigreg.md#near-zero-collapse-basin).
- **Inside `Spherical log-SWD`:** Above the $\delta = 10^{-6}$ normalization floor, projection onto $\sqrt{D}\,S^{D-1}$ already removes radial MSE shrinkage ([`StableSSL.LogCoupling.radial`](../../lean/StableSSL/Gradients.lean)). Even strictly below $\delta$, normalization becomes linear ($u = z/\delta$, [`StableSSL.LogCoupling.short_slope`](../../lean/StableSSL/Gradients.lean)), so $\mathrm{SWD}^2(\sqrt{D}\,u)$ still exerts a non-vanishing linear outward pull away from $0$.

> **Lean** · [`StableSSL.SWD.sliced_quad`, `StableSSL.SWD.right_slope_zero`, `StableSSL.SWD.sorted_corr_nonneg`, `StableSSL.SWD.sorted_corr_pos`, `StableSSL.SWD.no_zero_local_min`](../../lean/StableSSL/SWD.lean).

### Why It Has No Zero-Clamping Step (Finite-Sample Null Expectation)
- Because $\mathrm{SWD}^2$ is a squared $L_2$ distance between empirical order statistics and exact Gaussian quantiles, it is **nonnegative** (zero only if every sorted projection matches the Gaussian quantiles identically) and **has no zero-clamping step**.
- Note a mathematical nuance: 1D marginals of $\sqrt{D}\,S^{D-1}$ are only *approximately* $\mathcal{N}(0, 1)$ (4th moment $3D/(D+2)$), making this ordinary 1D projected `SWD²` rather than intrinsic spherical Wasserstein distance.
- Across 16 draws of $\mathcal{N}(0, I_{256})$ at **`B = 256`**, `D = 256, M = 4096`, the empirical finite-sample null expectation is **`0.01160`** — the same order as $\varepsilon_{\log} = 0.01$ (compared with clamped Epps–Pulley at `4.08e-5`; note that this null expectation grows as batch size $B$ shrinks). Because `0.01160` is an expectation rather than a hard floor, epoch-400 geometric-mean training `SWD²` reaches `0.0107` (`ImageNette`) and `0.0098` (`Galaxy10`), and full-test offline `SWD²` drops to `0.0057` / `0.0047`.

### What We Changed vs. Original Formulations (Hyperparameters Removed)
- Official `VISReg` operates in Euclidean space with **4 weights** (`λ`, `scale_weight`, `shape_weight`, `center_weight`).
- Projecting onto $\sqrt{D}\,S^{D-1}$ **eliminates `scale_weight` and `center_weight`** while guaranteeing zero per-sample radial regularizer gradient (`reg_rad_frac = 0.000`).
- Coupling alignment and `SWD²` in log space **eliminates additive `λ`**, collapsing 4 coupled weights into fixed `p = 0.5, log_eps = 0.01` that transferred from text to `ImageNette` and `Galaxy10` with zero retuning and zero crashes.

---

## 3. Mechanistic & Layer-by-Layer Behavior

### High Tangential Pressure Driven by Raw `SWD²` Gradient Magnitude
On 400-epoch images, `Spherical log-SWD` actually had the **lowest implied log-ratio weight** (`implied_lamb = 22.0` on `ImageNette`, `23.0` on `Galaxy10`, vs `46.8` for `Spherical log-SIGReg` and `64.1` for `CC-PR`), yet the **highest tangential gradient ratio** (`tan_r = 3.42` `ImageNette`, `3.83` `Galaxy10` — **`5.8×` `SIGReg`** and **`7.6×` `VISReg`**). Its strong spreading force comes directly from the raw `SWD²` gradient norm, keeping backbone rank high (`ImageNette` `BB RankMe = 233.0`, `PR_c = 64.3`; `Galaxy10` `BB RankMe = 143.5`, `PR_c = 30.4` vs `7.8–7.9` for `SIGReg` / `VISReg 1:1:1`) and preserving minority-class geometry.

### Why It Outperforms `Spherical log-SIGReg` on Long `20k` Scratch `LN` Runs
Across 9 corpus/batching families at `20,000` steps (`BERT-small`, `LayerNorm`, `p = 0.5`), `Spherical log-SWD` outperformed `Spherical log-SIGReg` on every register and stage (**`+4.24 pp`** decoder-free counterfactual accuracy, **`+5.63 pp`** Macro-F1; **`+4.71 pp`** soft-prefix generative CF accuracy, **`+5.52 pp`** F1, reaching `97.7–98.7%` of external contrastive `bge-large` with zero paired neural training of the encoder/decoder — downstream linear alignment uses paired calibration examples):
- **~60% higher backbone effective rank at step 20k:** `BB RankMe = 62.4–70.0` vs `38.0–44.1` (`Spherical log-SIGReg`).
- **`3–4×` stronger single-view push-apart gradient** (`+0.071..+0.087` vs `+0.021..+0.029`) and stronger uniformity (`-3.17..-3.20` vs `-2.76..-2.97`), consistent with `SWD²` having no per-view zero-clamping step.

### Projector Norm Drift & Effective Step-Size Scaling
Even with zero radial regularizer gradient, $\frac{\partial \hat{z}}{\partial z} = \frac{I - \hat{z}\hat{z}^\top}{\|z\|}$ means angular step size under plain SGD scales as $\approx \eta / \|z\|^2$. On `ImageNette`, `Spherical log-SWD` drifted to projector norm **`30.31`** (`35.84` on `Galaxy10`) vs `5.51` for `CC-PR (f=0.01)` — a **`5.5×`** norm ratio (**`~30×`** idealized SGD angular step-size difference at identical nominal LR).

### `LayerNorm` Amplification, Clipping & Open-Loop Schedules
- Under `LayerNorm` on warm-start text, `Spherical log-SWD` transmits high raw Layer-12 reg/inv gradient ratios (**`4.8–9.1×`**) through the projector Jacobian; **gradient clipping (`1.0`) is essential** (relaxing clip to `100.0` cost **`-6.15 pp`**).
- Increasing random slices $M: 1024 \to 4096$ cut Monte Carlo gradient noise-to-signal ratio from `1.10–1.29` down to `0.28–0.32` and lifted unguided warm `LN` retrieval from `26.24% → 29.15%`.
- In closed-loop vs. open-loop weight-controller ablations, replaying another seed's recorded decaying weight trajectory **open-loop** captured **`93–95%`** of the controller's gain (`+0.18 pp` from live per-batch feedback), indicating that a decaying schedule matters far more than online gradient-ratio feedback.

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Long-Tail Images (`Galaxy10`)** | `ViT-S/8`, `400 ep`, `p=0.5` | **`79.11%` Macro-F1** · **`73.51%` k-NN** · `80.36%` L2 | Highest observed Macro-F1 & k-NN (`+1.18 pp` k-NN vs `VISReg 1:1:1`, within `< 2 pp` on L2); **`0/4` crashes** (`0/16` across spherical runs); highest at early layer `L3` (`68.66%`). |
| **Balanced Images (`ImageNette`)** | `ViT-S/8`, `400 ep`, `p=0.5` | `88.83%` L2 · `86.57%` raw k-NN (`88.4%` z-std) | `-2.19 pp` L2 vs `SIGReg`; `M_2` eval/train `1.07×`; `0` crashes. |
| **Warm-Start Text (`10k`, `BN`)** | `B=128`, `p=0.5` | **`38.59%`** canonical R@10 (peak `39.89%` at 3k) | Highest observed at 10k (`+3.01 pp` vs `SIGReg`, tight stability vs `VISReg`). |
| **From-Scratch Text (`20k`, `LN`)** | `B=128`, `p=0.5` | **`+4.24` to `+4.71 pp`** CF over `Spherical log-SIGReg` | `97.7–98.7%` of `bge-large` on generative counterfactual decoding (zero paired encoder/decoder training; paired linear alignment). |
| **From-Scratch Text (`BN`, `B=128`)** | `p=0.5 → 0.25` | `7.05% → 13.64%` (`1k`) · `8.72% → 12.29%` (`10k`) | **`+6.59 pp`** rescue at `p=0.25` (matches tuned `SIGReg`/`VISReg` at 10k). |

---

## 5. Known Failure Modes & Limitations

1. **Initialization-dependent `p` flip on `BatchNorm` text:**
   - **From-scratch `BN`:** `p = 0.5` over-regularizes (`7.05%`, `tan_r = 3.50`); lowering `p → 0.25` lifts it `+6.59 pp` to `13.64%` (`RankMe 47 → 112`). Dropping further to `p = 0.15` under-regularizes (`10.94%`).
   - **Warm-start `BN`:** The opposite sign — lowering `p: 0.5 → 0.25 → 0.15` degrades retrieval monotonically (`37.34% → 33.92% → 30.05%`, `-3.42` / `-7.29 pp`).
2. **Weak on warm-start `LayerNorm` text:** Unguided warm `LN` retrieval stayed at `26.24%` (`M=1024`) to `29.15%` (`M=4096`) — roughly `10 pp` behind `MMSE-LW` (`39.36%`) and `CC-PR` (`36.67%`).
3. **Trails `SIGReg` / `Shared Gaussianization` on balanced images:** `-2.19 pp` L2 and `-2.30 pp` raw k-NN on `ImageNette` at `p = 0.5` (coincides with high `tan_r = 3.42` and projector norm drift).
4. **Slice count matters under `LN`:** Using too few projections (`M < 1024`) raises gradient variance; use `M = 1024–4096`.

---

## 6. Quick Usage

```python
import torch
from losses import SphericalLogSWDLoss

views = torch.randn(4, 256, 256, requires_grad=True)         # (V, B, D)
criterion = SphericalLogSWDLoss(p=0.5, log_eps=0.01, num_slices=1024)
loss, metrics = criterion(views, return_metrics=True)        # metrics: i_inv, swd2_mean
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Run in **`fp32`** with AMP disabled internally (sorting in `bf16` introduces quantization ties and noisy quantile gradients).
  - Multiply unit vectors by **`sqrt(D)`** before 1D projection (`z_hat * math.sqrt(D)`) so the second moment over uniform directions equals one.
  - Cache standard normal quantiles `Phi^{-1}(i / (B + 1))` per `(B, device)`.
  - Keep gradient clipping enabled (`max_norm = 1.0`), especially under `LayerNorm`, and use `num_slices >= 1024` (`4096` under `LayerNorm` if budget permits).
- **Minimal regression check:** Verify finite loss/grad on `(4, 64, 128)`, invariance to positive row rescaling above the norm floor with fixed directions, and `swd2_mean >= 0`.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `i_inv`, `swd2_mean`.
  - *External diagnostics to compute in trainer:* `tan_r`, backbone/projector `RankMe` & `PR_c`, projector norm `‖z‖`, and online Macro-F1 on imbalanced datasets.
- **Conditional symptom → action triage:**
  - From-scratch `BatchNorm` text stalls at `p = 0.5` → switch to `p = 0.25` (do not lower `p` on warm-start `BN` or `LN`).
  - Warm-start `LayerNorm` text underperforms (`< 30%`) → switch to `MMSELWLoss` or `CCPRLoss`.
  - High MC gradient variance under `LayerNorm` → raise `num_slices` from `1024` to `4096`.

</details>
