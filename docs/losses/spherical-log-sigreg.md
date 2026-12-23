[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `Spherical log-SIGReg`

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px images, `BERT-base`/`BERT-small` text, `ViT-XS` 1D time series; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.
>
> **Text benchmark.** [Synthetic text benchmark](../../benchmarks/text/results.md) scores below measure technical-to-Mantis recall at ten on the original grid, seed 42 unless noted. Check the [wider grid](../../benchmarks/reference/text_sensitivity.csv) before comparing losses.

> **[Tested] Synthetic text benchmark results.** For short scratch BatchNorm runs, compare `p = 0.25` and `0.50` on validation. Their ordering depends on the ridge penalty grid. Include an untrained encoder and TF-IDF under the same grid. Spherical log-SWD led spherical log-SIGReg in all nine long scratch recipes. On the base corpus its gain over training-free controls remained unclear on the wider grid. [Results, uncertainty and coverage](../../benchmarks/text/results.md)

| Property | Value |
| :--- | :--- |
| **Family** | Spherical (higher-order 1D Epps–Pulley CF test, log-coupled) |
| **Provenance** | `[Our formulation]` combining spherical positive coherence with an off-diagonal U-statistic Epps–Pulley test in log space |
| **Implementation** | [`losses/spherical.py`](../../losses/spherical.py) · `SphericalLogSIGRegLoss` · `build_loss("spherical_log_sigreg")` |
| **Upstream / Related** | Epps–Pulley CF test from [galilai-group/lejepa](https://github.com/galilai-group/lejepa) ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)) · closely related to **SPHERE-JEPA / SUSReg** ([arXiv:2605.26900](https://arxiv.org/abs/2605.26900)) & **PolarReg** ([arXiv:2611.31216](https://arxiv.org/abs/2611.31216)) |
| **Precision & Cost** | `fp32` (AMP disabled internally) · $O(V B D M + V B M K)$ · linear in projector width $D$ |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** **Imbalanced or balanced images** where you want zero-`λ` stability (`0/4` online probe drawdowns above 10 pp across both image datasets; `0/16` across spherical runs) **plus stronger raw cosine k-NN** than `Spherical log-SWD` (`88.20%` vs `86.57%` on `ImageNette`).
- **Avoid when:**
  - In the long scratch LN text series, SWD scored above SIGReg across both seeds and all nine recipes.
  - **Lowering `p` aggressively (`p = 0.15`) on scratch runs** (weakens anti-collapse).

---

## 2. Exact Mathematics & Symmetry

See [shared log coupling](../glossary.md#spherical-log-coupling) for the floors, effective weights and scale conditions.

On $\sqrt{D}$-scaled normalized rows $x_{v,b} = \sqrt{D}\,u_{v,b}$ with $M$ random unit slices $W \in \mathbb{R}^{D \times M}$ and $K = 17$ half-range trapezoidal knots $t_k \in [0, 3]$ with Gaussian weight $\phi(t_k) = e^{-t_k^2/2}$ *(note: `[0, 3]` half-range integration is `0.5×` the symmetric `[-3, 3]` scale used by `SIGRegLoss` and `SharedGaussianizationLoss`)*:

$$\hat{\varphi}_{v,m}(t) = \frac{1}{B}\sum_{b=1}^{B} e^{i t \langle x_{v,b}, w_m\rangle}, \qquad U_2 = \frac{B|\hat{\varphi}_{v,m}(t)|^2 - 1}{B - 1}$$

$$\mathrm{EP}_{\text{unb}}(x_v) = \frac{1}{M}\sum_{m=1}^{M}T_{\rm half}\!\left[t\mapsto \Big(U_2 - 2\,\mathrm{Re}\,\hat{\varphi}_{v,m}(t)\phi(t) + \phi(t)^2\Big)\phi(t)\right]$$

$$\mathcal{L}_{\text{sph-log-SIGReg}} = -\log\max(I_{\text{inv}}, 10^{-6}) + \frac{p}{V}\sum_{v=1}^{V}\log\!\big(\max(\mathrm{EP}_{\text{unb}}(x_v),\, 0) + \varepsilon_{\log}\big), \qquad p = 0.5,\;\varepsilon_{\log} = 0.01.$$

The [off-diagonal identity](shared-gaussianization.md#removing-self-pairs) applies separately to each view with $B\ge2$. Here the [implementation](../../losses/spherical.py) uses the [half trapezoid sum](sigreg.md#what-the-implementation-computes) $T_{\rm half}$ with $K\ge2$ and finite $t_{\max}>0$, averages across slices, then clamps once per view. Clamping individual knots would discard legitimate negative contributions and change the loss.

> **Lean** · [`StableSSL.SIGReg.u2_pairs`, `StableSSL.SIGReg.raw_negative` and `StableSSL.SIGReg.fold_trapezoid`](../../lean/StableSSL/SIGReg.lean) cover the ordered pairs, a negative knot and the factor of two for the same even integrand.

### Positioning vs. `SIGReg`, `SPHERE-JEPA` (`SUSReg`) & `PolarReg`
- **vs. Official `SIGReg` (`arXiv:2511.08544`):** Above the normalization floor, removes per-sample radial gradients via $\sqrt{D}\,u$, removes the batch-size multiplier $B$ and $O(1/B)$ diagonal bias via the off-diagonal U-statistic $U_2$, and replaces additive `λ` with log-ratio coupling.
- **vs. `SPHERE-JEPA / SUSReg` (`arXiv:2605.26900`):** `SUSReg` also normalizes to $S^{D-1}$ and approximates the spherical marginal with $\mathcal{N}(0, 1/D)$ for $D > 256$ (equivalent to $\sqrt{D}\,u$), but retains an additive `λ` weight without U-statistic debiasing or log coupling.
- **vs. `PolarReg` (`arXiv:2611.31216`):** Eliminates radial–angular conflict purely by spherical projection (`reg_rad_frac = 0`) without Hessian decoupling.

### Finite-Sample Null Expectation, Effectively Linear Regime & Zero-Clamping
For fixed directions and iid objects the [raw statistic](sigreg.md#estimator-bias-and-finite-slices) $T$ is unbiased for the half-grid target. Clipping raises the mean exactly when $T$ can be negative with positive probability.

$$\mathbb E\max(T,0)=\mathbb E T+\mathbb E\max(-T,0).$$

> **Lean** · [`StableSSL.SIGReg.clipping`](../../lean/StableSSL/Estimators.lean) assumes integrability. Unbiasedness also does not carry through a nonlinear log in general.

The $\sqrt D$ scaling [sets the directional second moment](spherical-log-swd.md#why-sorting-works).
- **Effectively linear regime near isotropy:** Across 16 draws of $\mathcal{N}(0, I_{256})$ (`B=256, D=256, M=4096`), clamped $\mathrm{EP}_{\text{unb}}$ has empirical expectation **`4.08e-5`** — **$245\times$ smaller** than `log_eps = 0.01`. Because $\log(x + 0.01) \approx \log(0.01) + 100 x$ for $x \ll 0.01$, log-coupling is **not scale-invariant** in this regime: `log_eps` pins the local implied weight at `implied_lamb ≈ 46.2–46.8` on images.
- **Measured per-view zero-clamp rates:** Individual views with negative $\mathrm{EP}_{\text{unb}}$ clamp to `0.0` and emit **zero regularizer gradient** for that view: `33.7%` on `ImageNette` (ep 400) and `58.3%` on `Galaxy10` (ep 400).

### What We Changed vs. Original Formulations (Hyperparameters Removed)
- Dropping the batch-size multiplier $B$ and debiasing the $O(1/B)$ diagonal **eliminated batch-size `λ` drift**.
- Projection onto the sphere and log coupling remove the additive trade-off coefficient.

---

## 3. Mechanistic & Layer-by-Layer Behavior

### Backbone Layer-12 gradient diagnostics (synthetic text benchmark)
`[Tested]` In our [two-seed `BERT-base` diagnostic](../../benchmarks/reference/text_diagnostics.csv) ([script](../../benchmarks/examples/text_diagnostics.py); seeds `42/43`, `B = 128`, `V = 8`, `n_global = 2`, step 500, 8-batch mean; `ep_clamp_rate = 0.00` throughout; validation `R@10` selects Ridge `α` on the same split and test was not scored):
- **Higher Layer-12 reg/inv ratio (`~2.6×`) at matched projector `tan_r`:** Projector `tan_r` barely moved between norms (`2.97–2.98` `BN` vs. `2.99–3.01` `LN`), yet Layer-12 reg/inv gradient ratio `L12_rho` jumped from **`1.52–1.54`** (`BN`) to **`3.92–4.05`** (`LN`) — consistent with stronger regularizer transmission through the `LN` projector Jacobian — raising gradient clipping from `11–12%` to `78–81%` and dropping extended-grid validation `R@10` from `66.5–67.0%` to `48.3–51.9%`.
- **Gradient conflict flips sign:** Layer-12 invariance descent $S_{\text{inv}} = 1 + \rho c$ stayed clearly positive under `BN` (**`+0.52 / +0.61`**) but flipped **negative under `LN` (`-0.39 / -0.37`)**, meaning combined raw gradients locally *worsened* view agreement at Layer 12.
- **Debiased variance NSR (`R = 64` redraws on one frozen step-500 batch, pooled across `BN` and `LN`):** Raising slices $M: 256 \to 1024 \to 4096$ cut projector regularizer-gradient variance NSR cleanly as $1/M$: **`7.7–8.3 → 1.9–2.1 → 0.48–0.52`**.

### Why It Edges `Spherical log-SWD` on Raw Image k-NN
On 400-epoch `ImageNette`, `Spherical log-SIGReg` ran at roughly half the tangential pressure of `Spherical log-SWD` (`tan_r = 1.89` vs `3.42`, `L12 rho = 2.08` vs `3.82`, `adamw_cos = +0.195` vs `+0.118`), yielding higher `L2` (`89.67%` vs `88.83%`), higher `SGD` (`90.00%` vs `88.79%`), and **`+1.63 pp` higher raw cosine k-NN** (`88.20%` vs `86.57%`; `L12` `88.27% → 89.27%` after z-scoring, `M_2` eval/train `1.08×`). Projector norm still drifted to **`31.71`** (`42.11` on `Galaxy10`) — a `5.75×` ratio (`33.1×` idealized SGD angular step-size difference vs `CC-PR 0.01`).

### Long scratch runs with LayerNorm
On the [base corpus](../../benchmarks/experiments/text-scratch-20k-ln/summary.md), spherical log-SWD averaged 40.72% over two seeds versus 22.17% for spherical log-SIGReg. The wider grid gave 45.75% versus 22.31%. The untrained small encoder reached 47.51% and TF-IDF reached 46.78% on the wider grid. Differences from those two controls were unresolved.

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Warm text** | BN, B=128, p=0.50 | 68.16% across two seeds | 69.58% on the extended grid. |
| **Warm text** | BN, B=32, 1,000 steps | 64.26% | The Euclidean log variant reached 61.52%. |
| **Balanced Images (`ImageNette`)** | `ViT-S/8`, `400 ep`, `p=0.5` | `89.67%` L2 · **`88.20%`** raw k-NN · `90.00%` SGD | `-1.35 pp` L2 vs `SIGReg`; `+1.63 pp` raw k-NN vs `Spherical log-SWD`; `0/2` online probe drawdowns > 10 pp. |
| **Long-Tail Images (`Galaxy10`)** | `ViT-S/8`, `400 ep`, `p=0.5` | **`80.55%`** L2 · `78.93%` Macro-F1 · `73.25%` k-NN | Matches `SIGReg` / `VISReg` within CI; highest observed online probe (`79.14%`); `0/2` online probe drawdowns > 10 pp. |
| **Time Series (`LN`, mixed)** | `ViT-XS`, `D=64, B=256, V=3`, 5k steps, seeds `42/43` | UCR `87.50 / 87.75%` · Freq MAE `8.81 / 9.53 Hz` · Spikes `51.95 / 51.57` | Trails `MMSE-LW` (`91.11 / 90.16%`, `5.81 / 4.63 Hz`) on UCR and in-range frequency regression; below `catch22` (`53.48`) on mean-pooled spikes; `100%` 6-arm clip. |
| **Scratch text** | LN, 20,000 steps, base | 22.17% across two seeds | 22.31% on the extended grid. |

---

## 5. Known Failure Modes & Limitations

1. **Clamping.** Zero-clamping can silence the regularizer. The text benchmark scores do not isolate the contribution of this mechanism.
2. **Normalization.** Check gradient alignment and clipping when switching projectors.
3. **Exponent selection.** The short scratch difference between p=0.50 and p=0.25 changed sign on the wider validation grid.
4. **Sensitivity to `log_eps`.** In the two-seed warm `BN` sweep at `B = 128` ([run table](../../benchmarks/reference/text_runs.csv)), `0.01` and `0.004` split by seed (`68.55%` vs. `69.43%` on seed 42, reversing on seed 43), leaving the difference unresolved.

---

## 6. Quick Usage

```python
import torch
from losses import SphericalLogSIGRegLoss

views = torch.randn(4, 256, 256, requires_grad=True)  # (V, B, D)
criterion = SphericalLogSIGRegLoss(p=0.5, log_eps=0.01, num_slices=1024)
loss, metrics = criterion(views, return_metrics=True)  # metrics: i_inv, ep_mean, ep_clamp_rate
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Run in **`fp32`** with AMP disabled internally; regenerate exact `fp32` quadrature knots/weights if the module is cast to `bf16`/`fp16`.
  - Integrates over half-range `[0, 3.0]` (`K = 17` trapezoidal knots; `0.5×` `SIGRegLoss`'s symmetric `[-3, 3]` scale) on `sqrt(D) * z_hat`.
  - Leave per-`(slice, knot)` U-statistic terms unclamped and clamp **only** the slice-averaged per-view estimate at `0.0` before adding `log_eps = 0.01`.
- **Minimal regression check:** Verify finite loss/grad on `(4, 64, 128)`, invariance to positive row rescaling above the norm floor with fixed directions, `ep_clamp_rate ∈ [0, 1]`, and that casting `.bfloat16()` preserves exact `fp32` quadrature.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `i_inv`, `ep_mean`, `ep_clamp_rate`.
  - *External diagnostics to compute in trainer:* `tan_r`, backbone `RankMe`, and Layer-12 invariance descent $S_{\text{inv}} = 1 + \rho c$ under `LayerNorm`.
- **Conditional symptom → action triage:**
  - `ep_clamp_rate > 0.5` accompanied by falling downstream accuracy → switch to `SphericalLogSWDLoss` (no zero-clamping step).
  - Large `BN → LN` drop or negative Layer-12 $S_{\text{inv}}$ → switch to `MMSELWLoss` or `CCPRLoss`.
  - Compare p=0.25 with p=0.50 using the same validation grid for both.

</details>
