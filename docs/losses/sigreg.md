[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `SIGReg` (LeJEPA — Sketched Isotropic Gaussian Regularizer)

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px images, `BERT-base`/`BERT-small` text, `ViT-XS` 1D time-series P0, `Qwen3-4B-Base` soft-prefix decoding; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.
>
> **Text benchmark.** [Synthetic text benchmark](../../benchmarks/text/results-v2.md) scores below measure technical-to-Mantis recall at ten on the original grid, seed 42 unless noted. Check the [wider grid](../../benchmarks/reference/text_v2_sensitivity.csv) before comparing losses. Separate historical studies cover gradient diagnostics and decoding.

| Property | Value |
| :--- | :--- |
| **Family** | Gaussian Matching (additive `λ`, batch-scaled plug-in Epps–Pulley) |
| **Provenance** | `[Paper]` Balestriero & LeCun (2025), *LeJEPA* |
| **Implementation** | [`losses/gaussian.py`](../../losses/gaussian.py) · `SIGRegLoss` · `build_loss("sigreg")` |
| **Official Repositories** | [galilai-group/lejepa](https://github.com/galilai-group/lejepa) · [galilai-group/stable-pretraining](https://github.com/galilai-group/stable-pretraining) · Paper: [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) |
| **Precision & Cost** | `fp32` (AMP disabled internally) · $O(V B D M + V B M K)$ · linear in width $D$ (`< 2 ms/step` at $D=256$) |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** **Peak accuracy on balanced from-scratch images** (`ViT` / CNN, `BatchNorm`, large batch $B \ge 256$) — highest observed frozen linear (`91.02%`), MLP (`91.63%`), and $C_w$-whitened k-NN (`90.82%` val-selected / `91.08%` hindsight-best), and `0 / 3,925` pre-LN patch-norm spikes at the official minimal-example default `λ = 0.02`.
- **Avoid when:**
  - **LayerNorm projectors.** Check clipping and compare against a BN run under the same recipe.
  - **Varying batch sizes without retuning `λ`** (the `B` multiplier shifts effective `λ` linearly with batch size and triggers zero-norm collapse at small `B`).
  - **Fast zero-sweep iteration across domains** (start with [`MMSE-LW`](mmse-lw.md), [`CC-PR`](cc-pr.md), or [`Shared Gaussianization`](shared-gaussianization.md) first).

---

## 2. Exact Mathematics & Key Implementation Traps

Combining Euclidean view invariance (anchored to the mean $\bar{z}_b^{(g)} = \frac{1}{V_g}\sum_{v=1}^{V_g} z_{v,b}$ of the first $V_g$ global views) with the 1D-sliced Epps–Pulley characteristic-function test integrated symmetrically over $[-t_{\max}, t_{\max}]$ (`K = 17` nonnegative knots on `[0, 3]` representing the symmetric `33`-knot grid on `[-3, 3]` via even symmetry, with empirical CF $\hat{\varphi}_{v,m}(t) = \frac{1}{B}\sum_{b=1}^{B} e^{i t \langle z_{v,b}, w_m\rangle}$ and standard-normal CF $\phi(t) = e^{-t^2/2}$):

$$\mathcal{L}_{\text{inv}}^{\text{MSE}} = \frac{1}{V B D}\sum_{v,b}\|z_{v,b} - \bar{z}^{(g)}_b\|_2^2, \qquad \mathrm{SIGReg}(z_v) = \frac{B}{M}\sum_{m=1}^{M}T_{\rm full}\!\left[t\mapsto \Big|\hat{\varphi}_{v,m}(t) - \phi(t)\Big|^2 \phi(t)\right]$$

$$\mathcal{L}_{\text{LeJEPA}} = (1 - \lambda)\mathcal{L}_{\text{inv}}^{\text{MSE}} + \frac{\lambda}{V}\sum_{v=1}^{V}\mathrm{SIGReg}(z_v).$$

### What the implementation computes

By default `n_global=None` uses every view. Setting `n_global=2` uses the first two views as anchors and changes the invariance term when their mean differs from the full mean. For one object and coordinate, with anchor $a$ and all-view mean $\bar x$,

$$\frac1V\sum_v(x_v-a)^2=\frac1V\sum_v(x_v-\bar x)^2+(\bar x-a)^2.$$

> **Lean** · [`StableSSL.mse_anchor`](../../lean/StableSSL/Common.lean) proves this for $V>0$ and any anchor. The same [helper](../../losses/_common.py) serves VISReg.

For a fixed slice, let $F(t)=B[(\mathrm{Re}\,\hat\varphi(t)-\phi(t))^2+(\mathrm{Im}\,\hat\varphi(t))^2]\phi(t)$. Cosine is even and sine is odd, so $F(-t)=F(t)\ge0$. The [quadrature code](../../losses/_common.py) uses $T_{\rm full}[F]$ to approximate $\int_{-t_{\max}}^{t_{\max}} F(t)\,dt$. For finite $t_{\max}>0$ and $K\ge2$ nonnegative knots, $n=K-1$ and $h=t_{\max}/n$, the full trapezoid sum is

$$T_{\rm full}[F]=h\left[F(0)+2\sum_{k=1}^{n-1}F(kh)+F(nh)\right]=2T_{\rm half}[F].$$

> **Lean** · [`StableSSL.SIGReg.plugin_nonneg`, `StableSSL.SIGReg.plugin_even` and `StableSSL.SIGReg.fold_trapezoid`](../../lean/StableSSL/SIGReg.lean) justify folding $2K-1$ knots into $K$ evaluations, including 33 into 17. This equality compares two discrete sums. It gives no bound on integration error.

**Precision.** All three Epps–Pulley losses rebuild the grid when the buffers have a different dtype. A round trip such as `.bfloat16().float()` on SIGReg restores the dtype but retains rounded weights. Keep the loss module in its native precision or construct a fresh one after such a round trip. Autocast on the inputs is safe.

### Estimator bias and finite slices

Fix a direction $w$ and frequency $t$. Write $X=\langle z,w\rangle$, $c=\mathbb E\cos(tX)$, $s=\mathbb E\sin(tX)$ and $d=((c-\phi)^2+s^2)\phi$. For $B\ge2$ pairwise independent projections across objects with these common trigonometric means, the expected **weighted integrands** are

$$\mathbb E F_{\rm raw}=d,\qquad
\mathbb E F_{\rm SIGReg}=B\,d+(1-c^2-s^2)\phi.$$

The raw estimator removes self-pairs. The plug-in estimate used by SIGReg includes them and multiplies by $B$. Even at a standard normal target, its expected contribution is $(1-\phi^2)\phi$ at each knot. Batch-dependent preprocessing may violate independence.

> **Lean** · [`StableSSL.SIGReg.ecf`, `StableSSL.SIGReg.expectations`](../../lean/StableSSL/Estimators.lean) relate the complex exponential to the real implementation and derive both expectations on a probability space.

On the half grid each term gets step $h$ with half weight at both endpoints. The code includes $\phi$ in the weight exactly once. Averaging the resulting trapezoids over $M>0$ fixed slices commutes with expectation for integrable terms, even when slices share the same rows. This estimates a finite directional average. Resampling directions introduces another expectation.

> **Lean** · [`StableSSL.SIGReg.weights`, `StableSSL.SIGReg.estimate_mean`](../../lean/StableSSL/Estimators.lean). Shared Gaussianization uses the doubled half grid with the raw integrand. Spherical log-SIGReg uses the half grid and clips after averaging.

### Near-zero collapse basin

Along any scaling ray $a \mapsto a Z$, both the plug-in and U-statistic Epps–Pulley integrands are **stationary at $a = 0$** (gradient $O(a) \to 0$). Even at a nonzero constant collapse $x_i \equiv c$, every centered dispersion perturbation ($\sum_i \delta_i = 0$) has zero first-order Epps–Pulley derivative, leaving only a mean-centering force that pulls $c \to 0$.

At second order, for one slice $x = Z_v w_m$ with mean $\mu = \frac{1}{B}\sum_i x_i$ and variance $v = \frac{1}{B}\sum_i (x_i - \mu)^2$, the exact second derivatives at $a = 0$ are

$$\left.\frac{d^2}{da^2}F_{\rm SIGReg}(a x, t)\right|_{a=0} = 2 B t^2 \phi(t)\Big(\phi(t)\mu^2 - (1 - \phi(t)) v\Big),$$

$$\left.\frac{d^2}{da^2}F_{\rm raw}(a x, t)\right|_{a=0} = 2 t^2 \phi(t)\left(\phi(t)\mu^2 - \left(\frac{B}{B-1} - \phi(t)\right) v\right).$$

Because $\mathcal{L}_{\text{inv}}^{\text{MSE}}(a Z) = a^2 \mathcal{L}_{\text{inv}}^{\text{MSE}}(Z)$ is also quadratic in $a$, invariance and Epps–Pulley compete at the **same order $O(a^2)$**. Writing $C_{\rm var} = T_{\rm full}[t \mapsto t^2(1-\phi(t))\phi(t)] \approx 1.546$ and $C_{\rm mean} = T_{\rm full}[t \mapsto t^2\phi(t)^2] \approx 0.886$ on the 17-knot `[-3, 3]` grid (and half those values on `[0, 3]`), the second derivative of $\mathcal{L}_{\text{LeJEPA}}(a Z)$ at $a = 0$ is strictly positive — making **$a = 0$ a strict local minimum** along the ray — whenever

$$(1 - \lambda)\mathcal{L}_{\text{inv}}^{\text{MSE}}(Z) + \lambda B\, C_{\rm mean}\,\overline{\mu^2} \;>\; \lambda B\, C_{\rm var}\,\overline{v}.$$

> **Lean** · [`StableSSL.SIGReg.zero_slope`, `StableSSL.SIGReg.const_dispersion_slope`, `StableSSL.SIGReg.plugin_second_deriv`, `StableSSL.SIGReg.raw_second_deriv`, `StableSSL.SIGReg.zero_local_min`](../../lean/StableSSL/Gradients.lean).

**Practical consequences (and contrast with `SWD²` and `Wristband`):**
- **Matches the observed `B = 32` / small-`λ` collapse:** For zero-mean unaligned views ($\overline{v} \approx \mathcal{L}_{\text{inv}}^{\text{MSE}}$) at $\lambda = 0.02$, the threshold is $B_{\rm crit} \approx 31.7$ on `[-3, 3]` and $\approx 63.4$ on `[0, 3]`. Subset anchoring (`n_global < V`, [`StableSSL.mse_anchor`](../../lean/StableSSL/Common.lean)), nonzero batch mean $\overline{\mu^2} > 0$, and weight decay all raise the left-hand side and widen the attracting basin around $Z = 0$.
- **Same quadratic flatness on close pairs:** Expanding $\cos(t(x_i - x_j)) \approx 1 - \frac{1}{2}t^2(x_i - x_j)^2$ gives $O(|x_i - x_j|)$ repulsion, matching the minimal-pair dead zone below.
- **Contrast:** Euclidean [`SWD²`](spherical-log-swd.md#near-zero-escape-vs-sigreg) has a strictly negative $O(1)$ right-hand slope at $a = 0^+$, so $Z = 0$ is **never** a local minimum against MSE for any $\lambda > 0$. By contrast, a pure radial [`Wristband`](angular-log-mmd.md#radial-wristband-jacobian-on-and-off-the-shell) CDF coordinate $t = F_{\chi^2_D}(\|z\|^2)$ has derivative $\propto r^{D-1} e^{-r^2/2}$, going flat far faster than `SIGReg` whenever $\|z\| \ll \sqrt{D}$. See the [near-zero comparison](../glossary.md#near-zero-and-collapse-behavior).

### Exact Configuration & Porting Matrix (Important for Comparing `λ`)
Because small differences in quadrature range, slice count, and view anchoring shift the effective regularization scale, keep these configurations distinct:

| Configuration | Quadrature Range | Slices `M` | Anchor `n_global` | Notes / Equivalent `λ` on `[-3, 3]` |
| :--- | :---: | :---: | :---: | :--- |
| **Upstream `lejepa/MINIMAL.md`** | `[-3, 3]` (`33`-knot equiv.) | `256` | All-view mean (`V`) | Official minimal reference (`λ = 0.02`). |
| **This package (`SIGRegLoss`)** | `[-3, 3]` (`33`-knot equiv.) | `1024` | All views (`None`) | Default `lamb=0.02` on `[-3, 3]`. |
| **Original vision training and new `global-anchors` preset** | `[-3, 3]` (`33`-knot equiv.) | `4096` | `4` | All four global crops, `ViT-S/8`, `λ = 0.02`, `B = 256`. |
| **Published vision presets and `two-anchors` ablation** | `[-3, 3]` (`33`-knot equiv.) | `4096` | `2` | First two of four global crops. See [training provenance](../../benchmarks/README.md#crop-generation-and-loss-anchors). |
| **Half-range text recipe (earlier studies and current warm/scratch runs)** | **`[0, 3]` half-range** | `1024` | `2` | **`0.5×` regularizer scale** vs. `[-3, 3]`: reported `λ = 0.50` / `0.25` correspond to `λ = 0.333` / `0.143` on `[-3, 3]`. |

### Three Critical Implementation & Scaling Pitfalls
1. **The hidden factor-of-2 quadrature trap (`[-3, 3]` vs. `[0, 3]`):** Integrating symmetrically over `[-3, 3]` (`2*dt` interior weights, `dt` endpoints) is **exactly `2×`** integrating only `[0, 3]` (`dt` interior, `0.5*dt` endpoints). For identical anchors and slices, set $\lambda_{\rm sym}=\lambda_{\rm half}/(2-\lambda_{\rm half})$ to preserve relative weights. The whole loss then scales by $2/(2-\lambda_{\rm half})$, which also scales gradients. See [`StableSSL.SIGReg.weight_conversion`](../../lean/StableSSL/SIGReg.lean) for $0\le\lambda_{\rm half}\le1$.
2. **Batch-size `B`-scaling shifts optimal `λ` (`16×` batch shift):** Because `SIGReg` multiplies the biased V-statistic $|\hat{\varphi} - \phi|^2$ by `B`, changing `B = 32 → 128 → 512` sweeps effective regularization along a sharp non-monotonic curve:
   - With 32 objects and LN the scratch text run clipped every step. The historical gradient diagnostics used different settings.
   - Removing `B`-scaling + debiasing (`Fixed-Scale SIGReg`, `B_ref = 128` + U-stat) stabilized `16×` batch swings (`2.5 pp` spread vs zero-norm collapse) in historical diagnostics; in the current text benchmark, warm `BN` runs (`B=32/128`) reached two-seed extended-grid means of `66.1–67.1%` (`λ = 0.1–0.25`), **but** still required tuning `λ` and trailed warm `MMSE-LW` (`73.8%`).
3. **Active radial pull (`reg_rad_frac`):** `SIGReg` puts `61%–74%` of regularizer gradient into radial length at epoch 1 (`15.3%–23.7%` at epoch 400). This helps from-scratch `BatchNorm` image encoders lock into a clean Gaussian shell, while coinciding with strong conflict under `LayerNorm` and pretrained warm-starts.

---

## 3. Mechanistic & Layer-by-Layer Behavior

### Compact Top-Layer Spectrum & Clean Residual Stream on Images (`ViT-S/8`, 400 ep)
- **Epoch trajectory (`last4` L2):** `ep 100: 84.26% → ep 200: 89.38% → ep 300: 90.73% → ep 400: 91.08%` (`2`-seed mean `91.02%`, `+6.83 pp` over ep 100→400).
- **4-depth `ImageNette` layer sweep (`[CLS]` L2 / `patch_mean` / `PR_c` / `k-NN` / `RankMe`):**
  - `L3`: `74.69% / 77.40%` (`PR_c 15.6`, k-NN `64.5%`, `RM 132.2 / 384`)
  - `L6`: `82.78% / 83.76%` (`PR_c 23.5`, k-NN `75.5%`, `RM 174.7 / 384`)
  - `L9`: `88.43% / 86.36%` (`PR_c 32.6`, k-NN `85.9%`, `RM 193.7 / 384`)
  - **`L12`: `90.93% / 87.85%`** (`PR_c 35.6`, k-NN `89.6%`, `RM 193.3 / 384`, `L9 → L12 +2.50 pp` — steepest late-layer gain of the tested losses).
- **Why coarse object probes favor `SIGReg`:** Keeps a compact, clean top-layer spectrum (`L12 PR_c = 35.6`, `proj RankMe = 64.3`, `tan_r = 0.592`, `M_2` eval/train `1.02×`, `clip = 0.24%`) and **`0 / 3,925` pre-LN (`norm=False`) patch-norm spikes `>3×`** (`max/p50 = 1.350`).
- **2-crop $C_w$ whitening lifts k-NN to match the linear probe:** `last4` k-NN rises from `88.87%` raw → **`90.82%`** val-selected (`cw_whiten_pca_256`, `+1.95 pp`) → **`91.08%`** hindsight-best (`cw_whiten_full`); `L12` reaches `91.10%`.

### Normalization in the text sweep
The [warm normalization comparison](../../benchmarks/experiments/text-paramfree-sweep/summary.md) used BERT-base, 128 objects and the historical half-range rule. Recall fell from 61.33% with BN to 37.89% with LN. Every LN step clipped gradients. The comparison does not isolate the mechanism.

### Small-$\Delta$ Dead Zone on Minimal-Pair Text Twins
- On **minimal-pair text twins** at `λ = 0.02`, near-identical twins sat in Epps–Pulley's small-$\Delta$ dead zone (`twin_sigreg_grad_share = 0.6%` vs `5.3%` unrelated batchmate); raising `λ` to `0.10` widened separation, though seed-to-seed twin stability remained fragile.

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Balanced Images (`ImageNette`, `BN`)** | `ViT-S/8`, `400 ep`, `λ=0.02`, `BN` | **`91.02%`** L2 · **`91.63%`** MLP · **`90.82%`** whitened k-NN | Highest observed balanced images (within 0.3 pp of `Shared Gaussianization` and `VISReg 1:1:1`); 1/2 runs had an [online drawdown above 10 pp](visreg.md#online-probe-history) and `0/3,925` images had spikes. |
| **Vision `LayerNorm` & Small Batch (`ImageNette`)** | `LN B=256` (`400 ep`) / `LN B=32` (`seed 42, 200 ep, lr=3.5e-4`), `λ=0.02, n_global=4` | `83.07%` L2 / `81.21%` raw k-NN (`B=256`) · `80.43%` L2 / `75.80%` raw k-NN (`B=32`, `PR_c = 7.1`) | **`-7.95 pp`** L2 drop vs `BN` at `B=256` (`-2.5 pp` L2 / `-5.2 pp` raw k-NN vs `MMSE-LW LN`); trails `MMSE-LW` by `-5.7 pp` L2 / `-11.3 pp` raw k-NN at `LN B=32`. |
| **Long-Tail Images (`Galaxy10`)** | `ViT-S/8`, `400 ep`, `λ=0.02`, `BN` | `80.33%` L2 · `78.56%` Macro-F1 · `72.80%` k-NN | Both runs had [online drawdowns above 10 pp](visreg.md#online-probe-history) before recovering. Final `PR_c = 7.8`. |
| **Warm text** | B=128, half-range | 61.33% BN / 37.89% LN | MMSE-LW reached 73.83% / 73.24%. |
| **Scratch text** | B=32, LN, half-range | 38.28% | MMSE-LW reached 65.72%. |
| **Time Series (P0, `LN`, mixed)** | `ViT-XS`, `D=64, B=256, V=3`, 5k steps, seeds `42/43` | UCR `86.45 / 87.43%` · Freq MAE `6.79 / 6.43 Hz` · Spikes `57.81 / 58.93` | Competitive on in-range frequency regression (behind `MMSE-LW` `5.81 / 4.63 Hz` and `Log-Det SNR` `5.78 / 5.74 Hz`), but trails on UCR (`MMSE-LW` `91.11 / 90.16%`); `28.3%` 6-arm clip. |

---

## 5. Known Failure Modes & Limitations

1. **Must retune `λ` across batch sizes, domains, and quadrature ranges (`[-3, 3]` vs `[0, 3]`).**
2. **Gradient clipping.** The half-range text runs with LN clipped at every step in the warm normalization and scratch small-batch comparisons.
3. **Compact spectrum on imbalanced domains:** Low `PR_c` (`35.6` `ImageNette`, `7.8` `Galaxy10`) aligns strongly with coarse balanced object classes, but trails `Spherical log-SWD` on `Galaxy10` Macro-F1 and k-NN.
4. **Trails `CC-PR LN` on soft-prefix generative decoding** (`40.81%` vs `44.64%` unseen-style F1; `17.0%` vs `26.7%` CF).

---

## 6. Quick Usage

```python
import torch
from losses import SIGRegLoss

views = torch.randn(4, 256, 256, requires_grad=True)  # (V, B, D), balanced images, BN, large B
criterion = SIGRegLoss(lamb=0.02, num_slices=1024)    # n_global=None uses all 4 global views
loss, metrics = criterion(views, return_metrics=True)  # metrics: inv_mse, sigreg
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Match [galilai-group/lejepa](https://github.com/galilai-group/lejepa) (`MINIMAL.md`): **`fp32`** with AMP disabled, `17` nonnegative knots on `[0, 3]` representing the symmetric `33`-knot `[-3, 3]` grid (doubled interior weights `2*dt`), shared projection matrix `dirs` across views, multiplied by batch size `B`.
  - Regenerate exact `fp32` quadrature knots/weights if the module is cast to `bf16`/`fp16`.
  - Convert `λ` via $\lambda_{\text{sym}} = \lambda_{\text{half}} / (2 - \lambda_{\text{half}})$ whenever porting between `[0, 3]` and `[-3, 3]` codebases.
- **Minimal regression check:** Verify `SIGRegLoss` matches an explicit 33-knot trapezoid integral on `[-3, 3]` to `< 1e-5`, verify finite gradients on `(4, 64, 128)`, and verify `.bfloat16()` casting preserves `fp32` quadrature.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `inv_mse`, `sigreg`.
  - *External diagnostics to compute in trainer:* projector norm `‖z‖` (watch for `‖z‖ -> 0` collapse at small `B`), gradient clipping rate, and Layer-12 invariance cosine under `LayerNorm`.
- **Conditional symptom → action triage:**
  - `BN → LN` causes `> 50%` clipping or large accuracy drop, or `B <= 64` → switch to `MMSELWLoss` or `CCPRLoss`.
  - Want `SIGReg`-grade balanced-image accuracy without tuning `λ` → switch to `SharedGaussianizationLoss`.

</details>
