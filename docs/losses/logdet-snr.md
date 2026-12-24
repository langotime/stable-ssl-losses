[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `Log-Det SNR` (Wilks' $\Lambda$ + Cluster Ledoit–Wolf Shrinkage)

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px images, `BERT-base`/`BERT-small` text, `ViT-XS` 1D time series; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.
>
> **Text benchmark.** [Synthetic text benchmark](../../benchmarks/text/results.md) scores below measure technical-to-Mantis recall at ten on the original grid, seed 42 unless noted. Check the [wider grid](../../benchmarks/reference/text_sensitivity.csv) before comparing losses.

| Property | Value |
| :--- | :--- |
| **Family** | Covariance SNR (unbounded log-det, scale-free, single-term) |
| **Provenance** | `[Our formulation]` combining classical MANOVA **Wilks' $\Lambda$** (Wilks 1932; W-MSE / CorInfoMax lineage) with object-clustered **Ledoit–Wolf (2004)** shrinkage on $\Sigma_W$ |
| **Implementation** | [`losses/covariance_snr.py`](../../losses/covariance_snr.py) · `LogDetSNRLoss` · `build_loss("logdet_snr")` |
| **Upstream / Related** | Classical Wilks' $\Lambda$ (1932) · W-MSE ([arXiv:2007.06346](https://arxiv.org/abs/2007.06346)) · CorInfoMax ([arXiv:2209.07999](https://arxiv.org/abs/2209.07999)) |
| **Precision & Cost** | **`fp64`** (`@compiler_disable`, AMP disabled) · $O(B V D^2 + B V^2 D + D^3)$ · skips triangular solve (`~4.4–4.7 ms/step` at $D=256$ on Text; `8.27 s/ep` on `ViT-S/8`; supports `sync_dist=True` for DDP) |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** Zero-sweep covariance-SNR training when you want **stronger pressure on already-high-SNR directions**, or when your downstream pipeline applies **train-fitted feature standardization / 2-crop $C_w$ whitening** for frozen k-NN (`+5.30 pp` lift on images, overtaking `MMSE-LW`).
- **Avoid when:**
  - You want the lowest-clipping general default (`MMSE-LW` had `0.005%` image clipping vs `11.17%` here, lower seed variance, and fewer extreme pre-LN patch spikes).
  - You use **unstandardized raw cosine k-NN** on frozen images without post-processing (`83.11%` raw vs `88.41–88.88%` whitened).
  - Projector width **`D ≥ 1024`** ($O(D^3)$ Cholesky).

---

## 2. Exact Mathematics & Symmetry

Use the [same regularized noise $N$, total $T$ and spectrum](mmse-lw.md#shared-spectrum) as MMSE-LW, with $D>0$. For Cholesky factors $L_W,L_T$ with positive diagonals, the real-valued objective is

$$\mathcal{L}_{\text{LogDet-SNR}} = -\frac{1}{2D}\log\frac{\det T}{\det N} = \frac{1}{D}\sum_i \left(\log (L_W)_{ii}-\log (L_T)_{ii}\right) = -\frac{1}{2D}\sum_i\log(1 + \gamma_i) \le 0.$$

> **Lean** · [`StableSSL.Covariance.logDet_cholesky`](../../lean/StableSSL/Covariance.lean) proves the diagonal identity. [`StableSSL.Covariance.spectrum`, `StableSSL.Covariance.bounds`](../../lean/StableSSL/Covariance.lean) use invertible $L_W$ and positive semidefinite $S_B$.

Python replaces each diagonal entry $x$ by $\max(x,10^{-30})$ before taking logs. The formula above applies unchanged when the clamp is inactive. For example, with custom floors, $D=1$, $L_W=10^{-31}$ and $L_T=\sqrt{5}\,10^{-31}$, the code returns $0$ while the determinant formula gives $-\frac12\log 5$.

> **Lean** · [`StableSSL.Covariance.log_floor`](../../lean/StableSSL/Covariance.lean) proves the discrepancy whenever $0<L_W<L_T\le c$ in one dimension.

- **Classical ancestor:** Algebraically $\frac{1}{2D}\log\Lambda_{\text{Wilks}}$ (Wilks 1932), with a *Gaussian-model interpretation* as negative mutual information rate per dimension. *(Avoid calling it "FIM" publicly — collides with the Fisher Information Matrix.)*
- **Why it behaves differently from `MMSE-LW` (unbounded loss & slower derivative decay):**
  - `MMSE-LW` loss is bounded in $(0, 1]$ with derivative $-\frac{1}{D(1 + \gamma_i)^2}$ (decays as $O(1/\gamma_i^2)$).
  - `Log-Det SNR` **loss is unbounded below** as $\gamma_i \to \infty$, and its derivative $-\frac{1}{2D(1 + \gamma_i)} \to 0$ decays only as $O(1/\gamma_i)$ — retaining much stronger gradient weight on already-large generalized eigenvalues $\gamma_i$.
  - Consistently, on images `Log-Det SNR` compressed raw within-view variance $\mu_W$ `2×` (`0.102 → 0.047–0.053`, vs `MMSE-LW` rising `0.102 → 0.136–0.145`), cut raw `inv_mse` `3×` *(note: both $\mu_W$ and `inv_mse` are scale-dependent norm quantities)*, and compressed projector `PR_c` nearly `2×` (`98.2` vs `183.5`), **at the cost of `3.8×` larger gradient norms, `11.17%` image gradient clipping, and a `3.4×` higher [squared radial fraction](../glossary.md#representation--gradient-diagnostics)** (`per_sample_rad_frac = 0.19` vs `0.056` in `MMSE-LW`, while keeping `global_rad_frac ≈ 0`).
- **Symmetry.** The [same symmetry conditions](mmse-lw.md#saturation-and-symmetry) apply while the diagonal clamp is inactive.

The [matrix derivatives and frozen shrinkage convention](mmse-lw.md#gradients-through-the-covariance-ratios) apply even at repeated eigenvalues. [`StableSSL.Covariance.mode_slopes`](../../lean/StableSSL/Gradients.lean) gives the two scalar slopes.

With `shrink=True`, check [what shrinkage cannot fix](mmse-lw.md#what-shrinkage-cannot-fix). A positive $\alpha_{\mathrm{LW}}\mu_W$ gives a finite zero-jitter limit at fixed signal and noise estimates. If the product vanishes, the rank rule below still applies. In particular, duplicate views within every object give $k=\mathrm{rank}(S_B)$ even at $\alpha_{\mathrm{LW}}=1$. Coincident centroids instead give zero loss and zero first derivatives on the smooth branch.

### Rank gain and divergence

For `shrink=False`, use the [raw covariances](mmse-lw.md#woodbury-and-rank-boundaries) $W$ and $T_0=W+S_B$. Let $k=\mathrm{rank}\,T_0-\mathrm{rank}\,W$ count the new directions supplied by the centroids. Write $\ell_+(A)$ for the sum of logs of the positive eigenvalues of $A$ (zero for an empty sum). Each zero eigenvalue contributes $\log\varepsilon$ to the regularized log determinant. Hence as $\varepsilon\downarrow0$,

$$\mathcal L_{\mathrm{LogDet}}(\varepsilon)=\frac{k}{2D}\log\varepsilon+\frac{\ell_+(W)-\ell_+(T_0)}{2D}+o(1).$$

The ideal loss tends to $-\infty$ exactly when $k>0$. With full row rank of $R$, $k=B-1$. Even singular $W$ gives a finite limit if the centroids add no new directions. Actual jitter, retries and log clamps can keep the implementation away from this limit.

> **Lean** · [`StableSSL.Covariance.logDet_asymptotic`, `StableSSL.Covariance.logDet_diverges`](../../lean/StableSSL/Woodbury.lean) cover positive semidefinite matrices with the same positive jitter and $D>0$.

**Example.** Fix $V=2$, $B=3$, $D=5$ and $W=\mathrm{diag}(2/3,2/3,2/3,0,0)$. Place the two nonzero diagonal entries of $S_B$, $2/3$ and $2$, on the axes below (numbered from one). Only the signal directions change.

| Signal axes | Rank gain $k$ | MMSE limit | Coefficient of $\log\varepsilon$ in Log-Det |
|---|---:|---:|---:|
| 1, 2 | 0 | 0.75 | 0 |
| 1, 4 | 1 | 0.70 | 0.1 |
| 4, 5 | 2 | 0.60 | 0.2 |

These values follow by taking the ratios of corresponding regularized diagonal entries. [`test_unshrunk_rank_gain`](../../tests/test_losses.py) checks both losses on the original views at two positive jitter levels.

### What We Changed vs. Original Formulations (Hyperparameters Removed)
- Replaced CorInfoMax / W-MSE additive invariance + log-det weights and a tuned statistical ridge with a **dimensionless log-ratio and cluster Ledoit–Wolf shrinkage on $\Sigma_W$**. Numerical Cholesky safeguards remain.

---

## 3. Mechanistic & Layer-by-Layer Behavior

### `+5.30 pp` Frozen Image k-NN Lift via Standardization / $C_w$ Whitening
Because unbounded log-det SNR rewards strong directions logarithmically without constraining per-channel variance, frozen `ViT-S/8` embeddings exhibit strong **per-dimension scale anisotropy**:
- **Raw `last4` cosine k-NN** scored **`83.11%`** (`-5.76 pp` below `SIGReg`, `-2.24 pp` below `MMSE-LW`), and stayed flat/declining after epoch 200 (`82.78% → 83.38% → 83.34% → 83.11%`).
- **Simple train-fitted `z_std` alone** gained **`+5.50 pp`** to **`88.61%`**.
- **Strict inner-val-selected spectral / 2-crop $C_w$ whitening** lifted `last4` k-NN by **`+5.30 pp [+4.57, +6.03]`** to **`88.41%`** (hindsight-best `cw_whiten_pca_128`: **`88.88%`**) and `L12` k-NN by **`+5.08 pp`** (`83.59% → 88.68%`), **overtaking `MMSE-LW`** (`86.80%` val-selected; DiD **`+3.85 pp`** `last4` / **`+4.10 pp`** `L12`).

### Layer-by-Layer Image Dynamics & Comparison With `MMSE-LW`
- **4-depth sweep (`[CLS]` L2 / centered `PR_c`):**
  - `L3`: `75.99%` (`PR_c 19.6`) → `L6`: `83.18%` (`PR_c 34.1`) → `L9`: `87.83%` (`PR_c 48.5`) → **`L12`: `88.87%`** (`PR_c 58.7`, `RankMe 257.0 / 384`).
- **Diagnostic implication:** `Log-Det SNR` achieved a larger `L9 → L12` gain (`+1.04 pp` vs `+0.27 pp` for `MMSE-LW`) and compressed `L12 PR_c` (`58.7`) down to `Shared Gaussianization` (`60.9`) — **yet final `last4` linear accuracy (`89.12%`, `-1.90 pp` vs `SIGReg 91.02%`) and `last4` MLP accuracy (`89.58%`, `-2.05 pp` vs `SIGReg 91.63%`) still trailed `SIGReg`**, which is evidence against `MMSE-LW`'s quadratic saturation being the sole cause of the balanced-image gap.
- **Heaviest pre-LN patch-norm outlier tail:** At `L12` pre-LN (`norm=False`), `Log-Det SNR` produced `6` and **`206 / 3,925`** (`5.25%`) images with `>3×` spikes and **`19` images `>5×`** (max `6.45×`, vs `0 / 3,925` in `SIGReg`, `Shared Gaussianization`, and `CC-PR`). Post-LN (`norm=True`) masked and reversed this (`1.040` vs `SIGReg` `1.078`). Unlike `MMSE-LW`, trimming the top-5% spiked patches gave a small positive gain on post-LN patch-mean (`+0.29 pp` over random 5% trimming).

### Text Regimes
- In the [warm comparison](../../benchmarks/experiments/text-paramfree-sweep/summary.md) switching from BN to LN moved recall from 71.78% to 72.95%.
- With [32 objects and eight views](../../benchmarks/experiments/text-scratch-b32-singularity/summary.md), both covariance losses avoided clipping. The difference of 1.08 points uses one seed.

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Warm text** | B=128, D=256 | 71.78% BN / 72.95% LN | MMSE-LW reached 73.83% / 73.24%. |
| **Scratch text** | LN, B=32, D=256 | 66.80% | MMSE-LW reached 65.72%. |
| **Balanced Images (`ImageNette`)** | `ViT-S/8`, `400 ep`, `BN` | `89.12%` L2 · `89.58%` MLP · **`83.11% → 88.41%` val-sel k-NN** | **`+5.30 pp`** k-NN lift via whitening (overtakes `MMSE-LW`); `11.17%` clip; `8.27 s/ep`. |
| **Long-Tail Images (`Galaxy10`)** | `ViT-S/8`, `400 ep`, `BN` | **`79.80%`** L2 (`79.71 / 79.88`) · **`77.75%`** Macro-F1 · `73.11% → 75.00%` $C_w$ k-NN | `0/2` pre-LN spikes, `0/2` drawdowns `> 10 pp` on 50-ep telemetry (`maxDD ≤ 0.79 pp`); `12.04%` / `2.58%` clip; within `~0.6 pp` L2 of `Spherical log-SWD`. |
| **Time Series (`LN`, mixed)** | `ViT-XS`, `D=64, B=256, V=3`, 5k steps, seeds `42/43` | UCR `89.53 / 93.06%` (real `85.46 / 88.92%`) · In-range Freq MAE **`5.78 / 5.74 Hz`** (synth `4.96 / 4.98 Hz`) · Spikes `56.20 / 56.48` | Top UCR group & co-leader on in-range frequency regression (`100%` 6-arm clip); on the real-only OOD 256-sine diagnostic slice, projector variance concentrated almost entirely in one direction (`99.45% / 99.52%` top-eig share, `Proj RankMe 3.51 / 3.50` vs `BB 49.5 / 50.8`) while 1-NN stayed `93.0% / 91.4%` (real-input geometry not measured separately; healthy `Proj RankMe 34.4 / 33.1` on mixed). |

---

## 5. Known Failure Modes & Limitations

1. **Higher gradient volatility than `MMSE-LW`:** Unbounded log-det coincided with `11.17%` gradient clipping on `ImageNette` (`12.04%` on `Galaxy10` s42), `100%` 6-arm clipping under our 1D time-series benchmark's fixed optimizer/clip threshold, and a `3.4×` higher [squared radial fraction](../glossary.md#representation--gradient-diagnostics) (`0.19`).
2. **Severe raw k-NN anisotropy:** Requires train-fitted z-scoring or $C_w$ whitening on frozen image features (`+5.30` to `+5.50 pp` on `ImageNette`; `+1.89 pp` on `Galaxy10`).
3. **Heaviest pre-LN patch spikes on balanced images:** Up to `206 / 3,925` images `>3×` and `19` `>5×` (max `6.45×`) on `ImageNette` `L12` (note: `0 / 1,774` on `Galaxy10`).
4. **OOD projector directional concentration:** On real-only 1D time-series pretraining evaluated on an OOD 256-sine slice, projector variance concentrated almost entirely in one direction (`~99.5%` top-eigenvalue share, `Proj RankMe ≈ 3.5`) while backbone `RankMe` stayed `≈ 50` and 1-NN stayed `91–93%` (real-input geometry was not measured separately) — see [Silent Failure #7](../../README.md#5-silent-failures-that-can-invalidate-an-experiment-and-how-to-catch-them).
5. **`O(D³)` Cholesky scaling:** Fast at $D \le 512$ (`4.4–4.7 ms/step` on Text at $D=256$); for wide $D \ge 1024$, `LogDetSNRLoss` still factors both $\widetilde{\Sigma}_W$ and $\widetilde{\Sigma}_T$ (see [`MMSE-LW` H100 timings](mmse-lw.md#5-known-failure-modes--limitations) and [`sync_dist=True` DDP support](mmse-lw.md#multi-gpu--ddp-synchronization-sync_disttrue)).
6. **Untested regimes:** Long-horizon (`10k+`) text, wide $D \ge 1024$, and `BN` / `B ≤ 32` / `D > 64` time series remain `[Extrapolated]`.

---

## 6. Quick Usage

```python
import torch
from losses import LogDetSNRLoss

views = torch.randn(4, 128, 256, requires_grad=True)   # (V, B, D), D <= 512
criterion = LogDetSNRLoss()                            # zero tunable weights (sync_dist=True for DDP)
loss, metrics = criterion(views, return_metrics=True)  # metrics: mu_w, alpha_lw, chol_retry_count
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Run strictly in **`fp64`** with **`@torch.compiler.disable`** and AMP autocast disabled internally; return an `fp32` scalar.
  - Keep projector width `D <= 512` and `shrink=True`. `LogDetSNRLoss` has no Woodbury branch.
  - Use `torch.log(torch.diagonal(L).clamp_min(1e-30)).mean()` for each factor, then subtract the total from the noise.
  - Detach `alpha_lw`, keep `mu_w` differentiable, and never shrink `S_B`.
- **Minimal regression check:** Away from absolute floors, verify `loss <= 0`, agreement with `0.5 * (slogdet(Sigma_W)[1] - slogdet(Sigma_T)[1]) / D` to `< 1e-6`, global scale invariance, and `chol_retry_count == 0`.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `mu_w`, `alpha_lw`, `chol_retry_count`.
  - *External diagnostics to compute in trainer:* gradient clipping rate, pre-LN (`norm=False`) ViT patch `max/p50`, and **both raw and train-fitted z-scored / $C_w$-whitened k-NN** on frozen features.
- **Conditional symptom → action triage:**
  - High clipping (`> 10%`) or high seed variance → switch to `MMSELWLoss` (bounded saturation).
  - Frozen raw k-NN trails linear probe by `> 4 pp` → test train-fitted `z_std` / 2-crop $C_w$ whitening before changing the encoder.
  - `D >= 1024` step-time bottleneck → switch to `CCPRLoss` or a sliced loss.

</details>
