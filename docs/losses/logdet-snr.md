[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `Log-Det SNR` (Wilks' $\Lambda$ + Cluster Ledoit–Wolf Shrinkage)

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px images, `BERT-base`/`BERT-small` text, 6L event transformer; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.

| Property | Value |
| :--- | :--- |
| **Family** | Covariance SNR (unbounded log-det, scale-free, single-term) |
| **Provenance** | `[Our formulation]` combining classical MANOVA **Wilks' $\Lambda$** (Wilks 1932; W-MSE / CorInfoMax lineage) with object-clustered **Ledoit–Wolf (2004)** shrinkage on $\Sigma_W$ |
| **Implementation** | [`losses/covariance_snr.py`](../../losses/covariance_snr.py) · `LogDetSNRLoss` · `build_loss("logdet_snr")` |
| **Upstream / Related** | Classical Wilks' $\Lambda$ (1932) · W-MSE ([arXiv:2007.06346](https://arxiv.org/abs/2007.06346)) · CorInfoMax ([arXiv:2209.07999](https://arxiv.org/abs/2209.07999)) |
| **Precision & Cost** | **`fp64`** (`@compiler_disable`, AMP disabled) · $O(B V D^2 + B V^2 D + D^3)$ · skips triangular solve (`~4.4–4.7 ms/step` at $D=256$ on Text/Event; `8.27 s/ep` on `ViT-S/8`) |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** Zero-sweep covariance-SNR training when you want **stronger pressure on already-high-SNR directions** (highest observed mean on warm-start `BN` canonical text retrieval `39.99%` and warm `LN` multi-style retrieval `54.17%`), or when your downstream pipeline applies **train-fitted feature standardization / 2-crop $C_w$ whitening** for frozen k-NN (`+5.30 pp` lift on images, overtaking `MMSE-LW`).
- **Avoid when:**
  - You want the lowest-clipping general default (`MMSE-LW` had `0.005%` image clipping vs `11.17%` here, lower seed variance, and fewer extreme pre-LN patch spikes).
  - You use **unstandardized raw cosine k-NN** on frozen images without post-processing (`83.11%` raw vs `88.41–88.88%` whitened).
  - Projector width **`D ≥ 1024`** ($O(D^3)$ Cholesky).

---

## 2. Exact Mathematics & Symmetry

Using the exact same object-clustered Ledoit–Wolf within-view covariance $\widetilde{\Sigma}_W$ and total covariance $\widetilde{\Sigma}_T = \widetilde{\Sigma}_W + S_B$ (formed from shrunk $\widetilde{\Sigma}_W$ plus unshrunk $S_B$, with Cholesky factors $L_W, L_T$ in `float64`) as [`MMSE-LW`](mmse-lw.md):

$$\mathcal{L}_{\text{LogDet-SNR}} = -\frac{1}{2D}\log\frac{\det\widetilde{\Sigma}_T}{\det\widetilde{\Sigma}_W} = -\frac{1}{D}\sum_{i=1}^{D}\log\frac{\max((L_T)_{ii},\, 10^{-30})}{\max((L_W)_{ii},\, 10^{-30})} = -\frac{1}{2D}\sum_{i=1}^{D}\log(1 + \gamma_i) \le 0.$$

- **Classical ancestor:** Algebraically $\frac{1}{2D}\log\Lambda_{\text{Wilks}}$ (Wilks 1932), with a *Gaussian-model interpretation* as negative mutual information rate per dimension. *(Avoid calling it "FIM" publicly — collides with the Fisher Information Matrix.)*
- **Why it behaves differently from `MMSE-LW` (unbounded loss & slower derivative decay):**
  - `MMSE-LW` loss is bounded in $(0, 1]$ with derivative $-\frac{1}{D(1 + \gamma_i)^2}$ (decays as $O(1/\gamma_i^2)$).
  - `Log-Det SNR` **loss is unbounded below** as $\gamma_i \to \infty$, and its derivative $-\frac{1}{2D(1 + \gamma_i)} \to 0$ decays only as $O(1/\gamma_i)$ — retaining much stronger gradient weight on already-large generalized eigenvalues $\gamma_i$.
  - Consistently, on images `Log-Det SNR` compressed raw within-view variance $\mu_W$ `2×` (`0.102 → 0.047–0.053`, vs `MMSE-LW` rising `0.102 → 0.136–0.145`), cut raw `inv_mse` `3×` *(note: both $\mu_W$ and `inv_mse` are scale-dependent norm quantities)*, and compressed projector `PR_c` nearly `2×` (`98.2` vs `183.5`), **at the cost of `3.8×` larger gradient norms, `11.17%` image gradient clipping, and `3.4×` larger per-sample radial gradients** (`per_sample_rad_frac = 0.19` vs `0.056` in `MMSE-LW`, while keeping `global_rad_frac ≈ 0`).
- **Symmetry & rank boundaries:** Exact translation + $O(D) \times \mathbb{R}_{>0}$ symmetry away from numerical floors under cluster LW shrinkage (`alpha_lw > 0`). Crucially, at the $BV - 1 \le D$ boundary, **unshrunk** `Log-Det SNR` behaves very differently from unshrunk `MMSE`: rather than saturating at the constant $1 - (B-1)/D$, unshrunk `Log-Det SNR` **diverges** as $O(\log(1/\varepsilon))$ as $\varepsilon \to 0$ (and `LogDetSNRLoss` intentionally has no Woodbury fallback — keep `shrink=True`).

### What We Changed vs. Original Formulations (Hyperparameters Removed)
- Replaced CorInfoMax / W-MSE additive invariance + log-det weights and fixed covariance jitter `ε` with a **single scale-invariant log-ratio + analytical cluster Ledoit–Wolf shrinkage on $\Sigma_W$** — **removing both `λ` and manual jitter `ε`**.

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

### Text & Event Streams
- **Warm-start Text (`B=128`):** **`0.00%` clipping** and positive L12 invariance alignment (`raw +0.10 to +0.38`). Achieved the **highest observed mean on canonical `BN` retrieval (`39.99%`, within `< 2 pp` of `MMSE-LW 39.27%`)** and **warm `LN` multi-style retrieval (`54.17%`)**, though with a slightly larger `BN → LN` shift (`-1.86 pp` canonical, `+3.40 pp` multi-style) and wider `BN` seed spread (`4.19 pp` on multi-style) than `MMSE-LW`.
- **Small-batch singularity (`B=32, V=8, D=256`):** Survives cleanly (`14.13%` canonical, `0.00%` clip, `0` Cholesky retries), trailing `MMSE-LW` (`16.37%`) by `-2.25 pp`.
- **Event streams (`5k` steps):** Unbounded log-det pushes harder on the easy timing factor (`97.7%`), eroding the rare compositional factor faster than `MMSE-LW` (`L6 rare factor = 33.9%` vs `42.3%`, `L2 → L6 = 91.7% → 77.2%`) and driving `raw_cond_w` to `10k–15k` (`30×` worse than `MMSE-LW`).

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Warm-Start Text (`BN` / `LN`)** | `B=128, V=8, D=256` | **`39.99%` (`BN`)** / `38.13%` (`LN`) canonical · **`54.17%` (`LN`)** multi-style | Highest observed warm `BN` canonical (within `< 2 pp` of `MMSE-LW`) & warm `LN` multi-style; `0.00%` clip. |
| **Scratch Text Singularity (`LN`)** | `B=32, V=8, D=256` | `14.13%` canonical (`0.00%` clip) | `+8.77 pp` vs `SIGReg`; `-2.25 pp` vs `MMSE-LW`. |
| **Balanced Images (`ImageNette`)** | `ViT-S/8`, `400 ep` | `89.12%` L2 · `89.58%` MLP · **`83.11% → 88.41%` val-sel k-NN** | **`+5.30 pp`** k-NN lift via whitening (overtakes `MMSE-LW`); `11.17%` clip; `8.27 s/ep`. |
| **Event Streams (`5k` steps)** | `B=128, V=6, D=256` | `98.77%` coarse · `L6: 77.2%` · `L2: 91.7%` comp. | Steeper rare-factor erosion (`33.9%`) than `MMSE-LW` (`42.3%`). |

---

## 5. Known Failure Modes & Limitations

1. **Higher gradient volatility than `MMSE-LW`:** Unbounded log-det coincided with `11.17%` gradient clipping on images, `raw_cond_w ≈ 10k–15k` on events, and `3.4×` larger per-sample radial gradients (`0.19`).
2. **Severe raw k-NN anisotropy:** Requires train-fitted z-scoring or $C_w$ whitening on frozen image features (`+5.30` to `+5.50 pp`).
3. **Heaviest pre-LN patch spikes:** Up to `206 / 3,925` images `>3×` and `19` `>5×` (max `6.45×`) on `ViT-S/8` `L12`.
4. **`O(D³)` Cholesky scaling:** Fast at $D \le 512$ (`4.4–4.7 ms/step` on Text/Event at $D=256$), prohibitive at $D \ge 1024$.
5. **Untested regimes:** Long-horizon (`10k+`) text, long-tail images, soft-prefix decoding, and wide $D \ge 1024$ remain `[Extrapolated]`.

---

## 6. Quick Usage

```python
import torch
from losses import LogDetSNRLoss

views = torch.randn(4, 128, 256, requires_grad=True)   # (V, B, D), D <= 512
criterion = LogDetSNRLoss()                            # zero tunable weights
loss, metrics = criterion(views, return_metrics=True)  # metrics: mu_w, alpha_lw, chol_retry_count
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Run strictly in **`fp64`** with **`@torch.compiler.disable`** and AMP autocast disabled internally; return an `fp32` scalar.
  - Keep projector width `D <= 512` and `shrink=True` (`LogDetSNRLoss` has no Woodbury fallback branch; unshrunk `Log-Det SNR` diverges as `O(log(1/eps))` when `B * V - 1 <= D`).
  - Compute `log_det_w - log_det_t` via Cholesky diagonals `torch.log(torch.diagonal(L).clamp_min(1e-30)).mean()` (matches `0.5 * (slogdet(Sigma_W) - slogdet(Sigma_T)) / D`).
  - Detach `alpha_lw`, keep `mu_w` differentiable, and never shrink `S_B`.
- **Minimal regression check:** Verify `loss <= 0`, agreement with `0.5 * (slogdet(Sigma_W)[1] - slogdet(Sigma_T)[1]) / D` to `< 1e-6`, global scale invariance, and `chol_retry_count == 0`.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `mu_w`, `alpha_lw`, `chol_retry_count`.
  - *External diagnostics to compute in trainer:* gradient clipping rate, pre-LN (`norm=False`) ViT patch `max/p50`, and **both raw and train-fitted z-scored / $C_w$-whitened k-NN** on frozen features.
- **Conditional symptom → action triage:**
  - High clipping (`> 10%`) or high seed variance → switch to `MMSELWLoss` (bounded saturation).
  - Frozen raw k-NN trails linear probe by `> 4 pp` → test train-fitted `z_std` / 2-crop $C_w$ whitening before changing the encoder.
  - `D >= 1024` step-time bottleneck → switch to `CCPRLoss` or a sliced loss.

</details>
