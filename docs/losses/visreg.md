[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `VISReg` (Variance–Invariance–Sketching Regularization)

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px `ImageNette`/`Galaxy10`, `BERT-base`/`BERT-small` text; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.

| Property | Value |
| :--- | :--- |
| **Family** | Gaussian Matching (additive `λ`, 3 decoupled terms + 1D `SWD²`) |
| **Provenance** | `[Paper]` Wu, Balestriero & Levine (June 2026), *VISReg* |
| **Implementation** | [`losses/gaussian.py`](../../losses/gaussian.py) · `VISRegLoss` · `build_loss("visreg")` |
| **Official Repository** | [altoslabs/visreg](https://github.com/altoslabs/visreg) (`visreg/losses/visreg.py`) · Paper: [arXiv:2606.02572](https://arxiv.org/abs/2606.02572) |
| **Precision & Cost** | `fp32` (AMP disabled internally) · $O(V B M (D + \log B))$ · `~13.7%` less VRAM than 17-knot `SIGReg` (`[Paper result]`, Wu et al. 2026) |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** **Long-tail / imbalanced image pretraining** (`Galaxy10`, `ImageNet-LT`, medical/wild imagery) where clustering methods like `DINO` collapse (`5.1%` vs `35.1%` for `VISReg` on `ImageNet-LT`, `[Paper result]`), when you want peak linear probe accuracy (`80.92%` on `Galaxy10`, single-seed `82.58%`) and can monitor/tune `λ` and `(scale, shape, center)` weights.
- **Avoid when:**
  - You need **crash-free zero-sweep stability** across seeds — **3 of 8 `VISReg` image runs suffered severe temporary mid-training accuracy dips**, and warm-start text had wide seed variance (`6.35 pp` spread vs `0.13 pp` for `Spherical log-SIGReg`). Prefer [`Spherical log-SWD`](spherical-log-swd.md) for crash-free long-tail stability without `λ` sweeps.
  - **Small-batch from-scratch text (`B = 32`)** — suffered `tan_r` explosion (`71,379`) at `λ = 0.5`.

---

## 2. Exact Mathematics & Mandatory `stop_grad(σ)` Mechanism

Given projected views $Z \in \mathbb{R}^{V \times B \times D}$ in `float32`, let $\bar{z}_b^{(g)} = \frac{1}{V_g}\sum_{v=1}^{V_g} z_{v,b}$ be the anchor centroid of the first $V_g$ global views, $\mathcal{L}_{\text{inv}}^{\text{MSE}} = \frac{1}{V B D}\sum_{v,b}\|z_{v,b} - \bar{z}_b^{(g)}\|_2^2$, $\mu_v = \frac{1}{B}\sum_b z_{v,b}$, centered features $\hat{z}_{v,b} = z_{v,b} - \mu_v$, per-dimension standard deviation $\sigma_{v,j} = \max\!\big(\sqrt{\frac{1}{B}\sum_b \hat{z}_{v,b,j}^2},\; 10^{-6}\big)$, and $W \in \mathbb{R}^{D \times M}$ be $M$ unit-norm random slice directions:

$$\mathcal{L}_{\text{center}} = \frac{1}{V D}\sum_{v,j}\mu_{v,j}^2, \qquad \mathcal{L}_{\text{scale}} = \frac{1}{V D}\sum_{v,j}(1 - \sigma_{v,j})^2$$

$$\tilde{z}_{v,b,j} = \frac{\hat{z}_{v,b,j}}{\mathrm{sg}(\sigma_{v,j})}, \qquad \mathcal{L}_{\text{shape}} = \mathrm{SWD}^2(\tilde{z}) = \frac{1}{V B M}\sum_{v,i,m}\Big(\mathrm{sort}_i\big((\tilde{z}_v W)_{:,m}\big) - \Phi^{-1}\!\Big(\tfrac{i}{B+1}\Big)\Big)^2$$

$$\mathcal{L}_{\text{VISReg}} = (1 - \lambda)\mathcal{L}_{\text{inv}}^{\text{MSE}} + \lambda\Big(w_{\text{scale}}\mathcal{L}_{\text{scale}} + w_{\text{shape}}\mathcal{L}_{\text{shape}} + w_{\text{center}}\mathcal{L}_{\text{center}}\Big).$$

For each column, write $s^2=B^{-1}\sum_b (z_b-\mu)^2$ and $\sigma=\max(s,\delta)$ with $\delta=10^{-6}$. Centering removes the mean and splits the second moment as $B^{-1}\sum_b z_b^2=\mu^2+s^2$. The standardized column has zero mean and variance $s^2/\sigma^2$, equal to one only when $s\ge\delta$. If all rows and views equal a vector $c$, invariance vanishes. The center, scale and shape terms are $\|c\|^2/D$, $(1-\delta)^2$ and $B^{-1}\sum_i q_i^2$ respectively, where $q_i$ are the Gaussian grid points.

> **Lean** · [`StableSSL.VISReg.centered`, `StableSSL.VISReg.energy`, `StableSSL.VISReg.covariance`, `StableSSL.VISReg.standardized`, `StableSSL.VISReg.unit_variance`, `StableSSL.VISReg.collapse`](../../lean/StableSSL/VISReg.lean) and [`StableSSL.SWD.sliced_optimal`](../../lean/StableSSL/SWD.lean). The latter minimizes the mean cost over independent assignments for each finite projection.

### Exact Configuration Matrix Across Upstream & Our Benchmarks

| Configuration | Slices `M` | Variance Stabilization | Notes |
| :--- | :---: | :--- | :--- |
| **Upstream `altoslabs/visreg`** | `256` | `std.clamp_min(1e-6)` | Official repository (`visreg/losses/visreg.py`). |
| **This package (`VISRegLoss`)** | `1024` | `std.clamp_min(1e-6)` | Matches official clamping & `stop_grad(σ)`. |
| **Our image benchmark** | `4096` | `std.clamp_min(1e-6)` | `ViT-S/8`, `λ = 0.6`, presets `1:1:1` and `0.5:2:0.5`. |
| **Our historical text benchmark** | `1024` | `sqrt(var + 1e-8)` with `(Z - μ)/(sg(σ) + 1e-5)` | Slightly smoothed denominator near zero variance; `λ ∈ [0.5, 0.85]`. |

### Why `stop_grad(σ)` Inside `SWD²` Is Mandatory
Above the floor, the scale penalty has slope $2(s-1)$ with respect to $s$. Strictly below it the penalty is constant. This term alone cannot push a collapsed column off the floor.

For fixed directions and a common positive rescaling $a$ with all standard deviations above the floor both before and after rescaling, recomputing $\sigma$ cancels $a$ in the shape term. Holding $\sigma$ fixed during backward gives the same forward value at $a=1$ and a different derivative in general. For a sorted standardized projection $y$ it gives

$$\left.\frac{d}{da}\frac1B\sum_i(a y_i-q_i)^2\right|_{a=1}=\frac2B\sum_i(y_i-q_i)y_i.$$

This is a single-slice derivative. Its sign depends on the projected values. The shape term averages these slopes over the sampled directions. The [CPU regression](../../tests/test_losses.py) uses $y=(-1,1)$, giving $2(1-\Phi^{-1}(2/3))$ instead of zero.

> **Lean** · [`StableSSL.VISReg.rescale`, `StableSSL.VISReg.ordinary_slope`, `StableSSL.VISReg.scale_flat`](../../lean/StableSSL/VISReg.lean) and [`StableSSL.SWD.frozen_slope`, `StableSSL.SWD.sliced_slope`](../../lean/StableSSL/SWD.lean).

- **Near-zero behavior vs. `SIGReg`:** Above the $\delta = 10^{-6}$ floor, both $\mathcal{L}_{\text{scale}}$ (slope $2(s - 1) \to -2$) and Euclidean $\mathrm{SWD}^2$ (strictly negative $O(1)$ right-hand slope at $a = 0^+$, [`StableSSL.SWD.right_slope_zero`, `StableSSL.SWD.no_zero_local_min`](../../lean/StableSSL/SWD.lean)) exert a **linear** outward pull that beats quadratic MSE invariance for any $\lambda > 0$ — avoiding [`SIGReg`'s quadratic zero-norm basin](sigreg.md#near-zero-collapse-basin). Strictly below $\delta$, `scale` flattens (`scale_flat`), while `stop_grad(σ)` amplifies `shape` gradients by $1/\max(s, \delta)$ (up to $10^6\times$), the opposite extreme of `SIGReg`'s vanishing gradient and a plausible contributor to small-batch `tan_r` spikes.
- **Role of each term vs. `stop_grad(σ)` (`[Paper result]`):** In Wu et al.'s component-removal ablations on `ImageNette`, removing $\mathcal{L}_{\text{scale}}$ collapsed accuracy `91.8% → 20.8%` and removing $\mathcal{L}_{\text{shape}}$ dropped it `91.8% → 33.4%`. These ablations do not imply that shape and scale gradients always agree.
- **No hidden `B` multiplier:** Unlike `SIGReg`, `VISReg` is batch-size normalized, shifting the operating regime to **`λ ∈ [0.6, 0.9]`** (`0.6` small datasets, `0.7–0.9` ImageNet-1K/22K).
- **Two paper weight presets:** Balanced **`1:1:1`** (`scale=1, shape=1, center=1`) vs. long-tail / shape-heavy **`0.5:2:0.5`** (`shape 4:1`, achieving `35.14%` on `ImageNet-LT` vs `32.11%` `1:1:1` and `5.13%` `DINO` in the paper).

---

## 3. Mechanistic & Layer-by-Layer Behavior

### Balanced Images (`ImageNette`) vs. Long-Tail Images (`Galaxy10`)
- **`ImageNette` (`1:1:1`, `λ=0.6`, 400 ep):** Matches `SIGReg` closely: `90.89 ± 0.05%` L2, `90.79%` SGD, `89.22%` raw `last4` k-NN, **`90.14%` raw `L12` k-NN** (`90.94%` z-std), compact spectrum (`BB RankMe = 174.6 / 384`, `PR_c = 31.9`, `Proj RankMe = 49.8`, `tan_r = 0.450`, `reg_rad_frac = 0.304`), and steep layer progression (`L3 74.47% → L6 83.15% → L9 88.98% → L12 91.12%`).
- **`Galaxy10 DECaLS` (`shape 4:1` `0.5:2:0.5`, `λ=0.6`, 400 ep):** Posts the highest linear top-1 mean (**`80.92 ± 2.35%`**, single-seed peak **`82.58%`**, within `< 2 pp` of `Spherical log-SIGReg 80.55%` and `Spherical log-SWD 80.36%`) and lifts `PR_c` (`12.1` vs `7.9` for `1:1:1` and `7.8` for `SIGReg`), **but** with `3.33 pp` seed spread and slightly lower k-NN (`72.38%`) than `Spherical log-SWD` (`73.51%`).

### Exact Mid-Training Online Accuracy Dips (3 of 8 Image Runs)
Across 8 image runs (`4` on `ImageNette`, `4` on `Galaxy10`), **3 `VISReg` runs suffered severe temporary mid-training collapses** before partially recovering (versus **0/16** crashes in spherical log-losses and **0/4** in `SIGReg`, where every dip stayed `≤ 0.73 pp`):
1. `ImageNette` `shape 4:1` (seed A): **`71.52%` (ep 50) → `9.89%` (ep 60) → `22.85%` (ep 100) → `86.29%` (ep 400)** (final offline L2 `86.93%` vs healthy seed `90.85%`).
2. `Galaxy10` `1:1:1` (seed A): **`56.9%` (ep 25) → `40.7%` (ep 50) → `76.32%` (ep 400)** (final L2 `79.31%` vs `80.61%`).
3. `Galaxy10` `shape 4:1` (seed B): dipped to **`22.60%` (ep 20) / `25.8%` (ep 25) → `76.78%` (ep 400)** (final L2 `79.26%` vs `82.58%`).

*Causal caveat:* Because `SIGReg` also had substantial `reg_rad_frac` (`0.61–0.74` ep 1) with `0` crashes, whether `VISReg`'s mid-run dips are driven by `stop_grad(σ)`, `λ = 0.6`, or `shape 4:1` remains an open hypothesis.

### Text Regimes
- **Warm-start Text (`10k`, `BN`, `λ=0.85`):** Starts slowly (`34.07%` at 1k, `36.78%` at 5k), climbs to `38.30%` at 10k, **but with `6.35 pp` seed spread (`35.12%`–`41.47%`)** vs `0.13 pp` for `Spherical log-SIGReg`, and carries `49–58%` radial regularizer gradient.
- **From-Scratch Text (`10k`, `BN`, `B=128`):** Reaches `12.71%` canonical R@10 (note: this run used **`BatchNorm`**, not `LayerNorm`), slightly ahead of `SIGReg BN` (`12.43%`) and behind `CC-PR LN` (`13.64%`). At `B = 32` with `λ = 0.5`, one seed suffered severe explosion (`tan_r = 71,379`).

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Long-Tail Images (`Galaxy10`)** | `ViT-S/8`, `400 ep`, `4:1`, `λ=0.6` | **`80.92 ± 2.35%`** L2 (`82.58%` peak) · `78.94%` F1 | Highest observed linear top-1 mean (within `< 2 pp` of spherical losses); **`3/8` image runs dipped**; trails `Spherical log-SWD` on k-NN (`72.4%` vs `73.5%`). |
| **Long-Tail (`ImageNet-LT`)** | `ViT-S/8`, `400 ep`, `4:1` `[Paper result]` | **`35.14%`** (`32.11%` `1:1:1`) | Above `SIGReg` (`32.0%`), `VICReg` (`33.1%`), and `DINO` (`5.1%` collapse). |
| **Balanced Images (`ImageNette`)** | `ViT-S/8`, `400 ep`, `1:1:1`, `λ=0.6` | **`90.89 ± 0.05%`** L2 · **`90.14%`** raw `L12` k-NN | Matches `SIGReg` (`91.02%`); `4:1` dropped to `88.89 ± 2.77%` due to ep-60 dip. |
| **Warm-Start Text (`10k`, `BN`)** | `B=128`, `λ=0.85` | `38.30%` (`35.12%–41.47%` spread) | High seed variance (`6.35 pp`) and weak soft-prefix generative decoding (`38.80%` F1 vs `44.64%` `CC-PR`). |
| **From-Scratch Text (`10k`, `BN`)** | `B=128`, dev-tuned `λ` | `12.71%` canonical R@10 | Slightly above `SIGReg BN` (`12.43%`), below `CC-PR LN` (`13.64%`). |

---

## 5. Known Failure Modes & Limitations

1. **Mid-training accuracy dips (3/8 image runs):** Always log frequent online probe curves and save best-val checkpoints; expect higher seed dispersion on `shape 4:1`.
2. **Four coupled hyperparameters (`λ`, `scale`, `shape`, `center`):** Requires retuning across domains (`0.6` images vs `0.7–0.85` text).
3. **Small-batch instability on from-scratch text:** `tan_r` blow-up (`71,379`) on from-scratch text at `B = 32`, `λ = 0.5`.
4. **Weak soft-prefix generative decoding:** Trailed `CC-PR LN` by `-5.84 pp` unseen-style F1 and `-14.33 pp` counterfactual accuracy.

---

## 6. Quick Usage

```python
import torch
from losses import VISRegLoss

views = torch.randn(4, 256, 256, requires_grad=True)  # (V, B, D)
# Balanced preset: (1.0, 1.0, 1.0); long-tail preset: (0.5, 2.0, 0.5)
criterion = VISRegLoss(lamb=0.6, scale_weight=0.5, shape_weight=2.0, center_weight=0.5)
loss, metrics = criterion(views, return_metrics=True)  # metrics: inv_mse, visreg_scale/shape/center
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Match [altoslabs/visreg](https://github.com/altoslabs/visreg) (`visreg/losses/visreg.py`): **`fp32`** with AMP disabled, `unbiased=False` std (`z_centered.norm(dim=1) / sqrt(B)` clamped at `1e-6`), and **mandatory `std.detach()`** inside `z_centered / std.detach()` before `SWD²` to freeze the denominator only in the shape term.
  - Cache standard normal quantiles `Phi^{-1}(i / (B + 1))` per `(B, device)`.
- **Minimal regression check:** Check the frozen slope on two opposite scalar samples and the flat scale penalty below the floor.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `inv_mse`, `visreg_scale`, `visreg_shape`, `visreg_center`.
  - *External diagnostics to compute in trainer:* online probe accuracy every 10–25 epochs (to catch mid-run dips early), and `PR` / top-eigenvalue anisotropy on small batches (`B <= 32`).
- **Conditional symptom → action triage:**
  - Mid-run online accuracy dip (`> 10 pp`) or wide seed spread on long-tail images → switch to `SphericalLogSWDLoss(p=0.5)` (zero `λ`, `0/4` crashes, stronger Macro-F1 & k-NN).
  - Rank-1 collapse or `tan_r` blow-up at `B <= 32` → switch to `MMSELWLoss` or `CCPRLoss`.

</details>
