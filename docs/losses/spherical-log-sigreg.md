[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `Spherical log-SIGReg`

> [Tested] [Native time-series LeJEPA](../../benchmarks/timeseries/results/recipes/spherical_log_sigreg.md) · Three anchors improved sine detection under correlated noise at 0 dB at both seeds. Other noise conditions differed. [Protocol and limits](../../benchmarks/timeseries/results/summary.md)

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px images, `BERT-base`/`BERT-small` text; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.

| Property | Value |
| :--- | :--- |
| **Family** | Spherical (higher-order 1D Epps–Pulley CF test, log-coupled) |
| **Provenance** | `[Our formulation]` combining spherical positive coherence with an off-diagonal U-statistic Epps–Pulley test in log space |
| **Implementation** | [`losses/spherical.py`](../../losses/spherical.py) · `SphericalLogSIGRegLoss` · `build_loss("spherical_log_sigreg")` |
| **Upstream / Related** | Epps–Pulley CF test from [galilai-group/lejepa](https://github.com/galilai-group/lejepa) ([arXiv:2511.08544](https://arxiv.org/abs/2511.08544)) · closely related to **SPHERE-JEPA / SUSReg** ([arXiv:2605.26900](https://arxiv.org/abs/2605.26900)) & **PolarReg** ([arXiv:2611.31216](https://arxiv.org/abs/2611.31216)) |
| **Precision & Cost** | `fp32` (AMP disabled internally) · $O(V B D M + V B M K)$ · linear in projector width $D$ |

---

**Single-group spread.** `criterion.spread(samples)` takes one `(N, D)`
tensor and returns the differentiable scalar `R` before weighting, logarithm
or view agreement. The [LeNEPA example](../../benchmarks/timeseries/README.md)
computes it separately over the tokens of each series and layer.

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** **Long-horizon warm-start `BatchNorm` runs** (`10k` steps, tight seed stability `0.13 pp` spread) and **imbalanced or balanced images** where you want zero-`λ` stability (`0/4` crashes; `0/16` across spherical runs) **plus stronger raw cosine k-NN** than `Spherical log-SWD` (`88.20%` vs `86.57%` on `ImageNette`).
- **Avoid when:**
  - **Long from-scratch `LayerNorm` runs (`20k` steps)** — per-view zero-clamping (`34–58%` of views on images) weakens spread pressure (`-4.2` to `-4.7 pp` behind `Spherical log-SWD`).
  - **Small-batch from-scratch `BatchNorm` (`B = 32`)** — high clamp rate (`18.5%`) coincides with rank collapse (`RankMe = 10.0`).
  - **Lowering `p` on `LayerNorm` scratch runs** (`p = 0.15` collapses completely with `tan_r = 20–29`).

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
- **Measured per-view zero-clamp rates:** Individual views with negative $\mathrm{EP}_{\text{unb}}$ clamp to `0.0` and emit **zero regularizer gradient** for that view: `33.7%` on `ImageNette` (ep 400), `58.3%` on `Galaxy10` (ep 400), `0.00%` on `B = 128` text, and `16.5–18.5%` on `B = 32` `BN` text.

### What We Changed vs. Original Formulations (Hyperparameters Removed)
- Dropping the batch-size multiplier $B$ and debiasing the $O(1/B)$ diagonal **eliminated batch-size `λ` drift**.
- **Projecting onto $\sqrt{D}\,S^{D-1}$ + log-coupling eliminated additive `λ` and radial collapse**, gaining **`+16.81 pp`** (`B=128`) and **`+18.21 pp`** (`B=32`) over Euclidean `log-SIGReg` on warm-start `BN` text as a pure 1-factor ablation. Above the $\delta = 10^{-6}$ normalization floor, fixing $\|x\| = \sqrt{D}$ keeps batches out of [Euclidean `SIGReg`'s quadratic zero-norm basin](sigreg.md#near-zero-collapse-basin); however, the underlying Epps–Pulley integrand still has vanishing first derivative at zero ([`StableSSL.SIGReg.zero_slope`](../../lean/StableSSL/Gradients.lean)) below $\delta$ and $O(|x_i - x_j|)$ repulsion on close pairs (compounded late in training by per-view zero-clamping).

---

## 3. Mechanistic & Layer-by-Layer Behavior

### The ~8 pp `BN` vs. `LN` Backbone Layer-12 Conflict
At matched projector-output `tan_r` (`3.01` `BN` vs `3.21` `LN`) on warm-start `BERT-base` (`B=128`), `Spherical log-SIGReg` scored **`38.93%`** under `BatchNorm` (above `bge-large 38.35%`) versus **`30.84–31.61%`** under `LayerNorm`. Inspecting backbone **Layer 12** exposed the mechanism:
- **Jacobian amplification (`~2.6×` matched-`tan_r` / `~3.5×` unguided):** Raw Layer-12 reg/inv gradient ratios stayed healthy under `BN` (**`1.35–1.57`**) but jumped to **`3.29–4.40`** (matched `tan_r`) and **`4.56–5.73`** (unguided) under `LayerNorm`.
- **Gradient conflict flips sign:** Define the Layer-12 invariance descent indicator $S_{\text{inv}} = 1 + \rho c$, where $\rho = \|\nabla_{\text{reg}}\|/\|\nabla_{\text{inv}}\|$ and $c = \cos(\nabla_{\text{reg}}, \nabla_{\text{inv}})$. Under `BN`, $S_{\text{inv}}$ was cleanly positive (**`+0.34 to +0.55`**), meaning the combined raw gradient locally *decreased* invariance loss — but turned **negative under `LN` (`-1.54 to -0.14`)**, meaning combined raw updates locally *worsened* view agreement at Layer 12.
- **MC slice variance is only part of the story:** Raising slices $M: 256 \to 1024 \to 4096$ cut gradient NSR from `6.86–7.42 → 1.69–1.87 → 0.42–0.47` and lifted unguided `LN` `26.66% → 30.84% → 31.38%`, without closing the gap to `BN` (`38.93%`). Removing gradient clipping (`1.0 → 100.0`) hurt `LN` by **`-5.66 pp`**.

### Why It Edges `Spherical log-SWD` on Raw Image k-NN
On 400-epoch `ImageNette`, `Spherical log-SIGReg` ran at roughly half the tangential pressure of `Spherical log-SWD` (`tan_r = 1.89` vs `3.42`, `L12 rho = 2.08` vs `3.82`, `adamw_cos = +0.195` vs `+0.118`), yielding higher `L2` (`89.67%` vs `88.83%`), higher `SGD` (`90.00%` vs `88.79%`), and **`+1.63 pp` higher raw cosine k-NN** (`88.20%` vs `86.57%`; `L12` `88.27% → 89.27%` after z-scoring, `M_2` eval/train `1.08×`). Projector norm still drifted to **`31.71`** (`42.11` on `Galaxy10`) — a `5.75×` ratio (`33.1×` idealized SGD angular step-size difference vs `CC-PR 0.01`).

### Why It Lags `Spherical log-SWD` on `20k` Scratch `LN` Text
On `20k`-step scratch `LN` runs, `Spherical log-SIGReg` compressed backbone rank (`BB RankMe = 38.0–44.1` vs `62.4–70.0` for `SWD`) and delivered `3–4×` weaker single-view separation gradients (`+0.021..+0.029` vs `+0.071..+0.087`), trailing `Spherical log-SWD` by **`-4.24` to `-4.71 pp`** on counterfactual accuracy across all 9 corpus families.

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Warm-Start Text (`10k`, `BN`)** | `B=128`, `p=0.5` | **`38.51%`** (peak **`40.22%`** at 2k) | **`0.13 pp`** seed spread (vs `6.35 pp` `VISReg`); `+2.93 pp` vs `SIGReg`. |
| **Warm-Start Text (`1k`, `BN`, `B=32`)** | `p=0.5`, `log_eps=0.01` | **`35.58%`** canonical R@10 | **`+18.21 pp`** over Euclidean `log-SIGReg`; `16.5%` clamp rate. |
| **Balanced Images (`ImageNette`)** | `ViT-S/8`, `400 ep`, `p=0.5` | `89.67%` L2 · **`88.20%`** raw k-NN · `90.00%` SGD | `-1.35 pp` L2 vs `SIGReg`; `+1.63 pp` raw k-NN vs `Spherical log-SWD`; `0/4` crashes. |
| **Long-Tail Images (`Galaxy10`)** | `ViT-S/8`, `400 ep`, `p=0.5` | **`80.55%`** L2 · `78.93%` Macro-F1 · `73.25%` k-NN | Matches `SIGReg` / `VISReg` within CI; highest observed online probe (`79.14%`); `0/4` crashes. |
| **From-Scratch Text (`BN`, `B=128`)** | `p=0.5 → 0.25` | `8.61% → 14.26%` (`1k`) · `8.43% → 10.76%` (`10k`) | **`+5.65 pp`** rescue at `p=0.25` (matches `SIGReg` at 1k, drifts at 10k). |

---

## 5. Known Failure Modes & Limitations

1. **Per-view zero-clamping silences spread late in training:** On images (`33.7–58.3%` clamped) and `20k` scratch `LN` text, clamping cuts off regularizer gradients; switch to `Spherical log-SWD` when clamp rate climbs persistently.
2. **Severe `BN` vs. `LN` gap (`-8 pp`) on text:** Coincides with `~2.6–3.5×` Layer-12 Jacobian amplification and negative $S_{\text{inv}}$ under `LN`. Use `MMSE-LW` or `CC-PR` under `LayerNorm`.
3. **Initialization-dependent `p` flip:** `p = 0.25` rescues scratch `BN` text (`+5.65 pp`) but hurts warm-start `BN` (`-4.05 pp`; `p = 0.15` hurts `-11.30 pp`). On scratch `LN`, `p = 0.15` triggers collapse (`tan_r = 20–29`, canonical R@10 `5.5%`).
4. **Small-batch scratch `BN` (`B = 32`) collapse:** `18.5%` clamp rate coincides with backbone `RankMe` collapse to `10.0` (`3.45%` retrieval).
5. **Sensitive to shrinking `log_eps`:** Because `EP_unb ≪ log_eps`, lowering `log_eps: 0.01 → 0.004` doubles `tan_r` (`3.18 → 6.51`) and drops warm `BN` retrieval `-4.62 pp` (`38.20% → 33.58%`).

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
  - Scratch `BN` text stalls at `p = 0.5` → test `p = 0.25` (do not lower `p` on warm-start or `LN`).

</details>
