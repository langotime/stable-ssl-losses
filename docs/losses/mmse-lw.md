[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `MMSE-LW` (Pillai-Trace SNR + Cluster Ledoit–Wolf Shrinkage)

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px images, `BERT-base`/`BERT-small` text, 6L event transformer; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.

| Property | Value |
| :--- | :--- |
| **Family** | Covariance SNR (bounded, scale-free, single-term) |
| **Provenance** | `[Our formulation]` combining classical MANOVA **Pillai's trace** (Pillai 1955; DeepLDA, ICLR 2016) with object-clustered **Ledoit–Wolf (2004)** shrinkage on $\Sigma_W$ |
| **Implementation** | [`losses/covariance_snr.py`](../../losses/covariance_snr.py) · `MMSELWLoss` · `build_loss("mmse_lw")` |
| **Upstream / Related** | Classical MANOVA / DeepLDA (Dorfer et al. ICLR 2016) · W-MSE ([arXiv:2007.06346](https://arxiv.org/abs/2007.06346)) · CorInfoMax ([arXiv:2209.07999](https://arxiv.org/abs/2209.07999)) |
| **Precision & Cost** | **`fp64`** (`@compiler_disable`, AMP disabled) · $O(B V D^2 + B V^2 D + D^3)$ · keep projector $D \le 512$ |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** A **single zero-sweep default** when iterating fast across architectures, normalizations (`BatchNorm` or `LayerNorm`), pretrained warm-starts, tokenized text, or small batches ($B \le 32$, even when $B \cdot V \le D$) — with zero `λ` tuning and `0.00%` gradient clipping on text/events.
- **Avoid when:**
  - Projector width **`D ≥ 1024`** ($O(D^3)$ `fp64` Cholesky becomes expensive — use [`CC-PR`](cc-pr.md) or sliced losses).
  - You are optimizing **peak final accuracy on balanced from-scratch images** (`400`-epoch `ViT-S/8` trails `SIGReg` by `-2.00 pp` linear / `-3.52 pp` raw k-NN and develops pre-LN patch-norm outlier tails).

---

## 2. Exact Mathematics & Symmetry

Given projected views $Z \in \mathbb{R}^{V \times B \times D}$ ($V \ge 2$, $B \ge 2$) in `float64`, define object centroids $\bar{z}_b = \frac{1}{V}\sum_v z_{v,b}$, grand mean $\bar{z} = \frac{1}{B}\sum_b \bar{z}_b$, within-object residuals $E_{v,b} = z_{v,b} - \bar{z}_b$, within-view covariance $\Sigma_W$, and between-object covariance $S_B$:

$$\Sigma_W = \frac{1}{B(V-1)}\sum_{b=1}^{B}\sum_{v=1}^{V} E_{v,b} E_{v,b}^\top, \qquad S_B = \frac{1}{B}\sum_{b=1}^{B}(\bar{z}_b - \bar{z})(\bar{z}_b - \bar{z})^\top, \qquad \mu_W = \frac{1}{D}\operatorname{tr}(\Sigma_W).$$

### Object-Clustered Ledoit–Wolf Shrinkage (Only on $\Sigma_W$; $S_B$ Never Shrunk)
Each object plus its $V$ views forms one statistical cluster with per-object scatter $W_b = \frac{1}{V-1}E_b^\top E_b$. Using the exact $O(B V^2 D)$ Gram identity $\|W_b\|_F^2 = \|E_b E_b^\top\|_F^2 / (V-1)^2$:

$$\hat{\pi}_{\text{cluster}} = \frac{\max\!\big(\frac{1}{B}\sum_b \|W_b\|_F^2 - \|\Sigma_W\|_F^2,\, 0\big)}{B - 1}, \qquad \delta^2 = \max\!\big(\|\Sigma_W\|_F^2 - D\mu_W^2,\, 0\big)$$

$$\alpha_{\text{LW}} = \operatorname{clip}\!\left(\operatorname{sg}\!\left(\frac{\hat{\pi}_{\text{cluster}}}{\delta^2}\right),\, 0,\, 1\right), \qquad \widetilde{\Sigma}_W = (1-\alpha_{\text{LW}})\Sigma_W + \alpha_{\text{LW}}\mu_W I + \varepsilon I, \qquad \widetilde{\Sigma}_T = \widetilde{\Sigma}_W + S_B,$$

with scale-equivariant floor $\varepsilon = 10^{-12}\max(\mu_W, 10^{-30})$ ($\alpha_{\text{LW}}$ detached; $\mu_W$ kept **differentiable**; `cholesky_ex` retry ladder up to $8\times$). The loss is computed via Cholesky factors $L_W, L_T$ and triangular solve:

$$\mathcal{L}_{\text{MMSE-LW}} = \frac{1}{D}\operatorname{tr}(\widetilde{\Sigma}_T^{-1}\widetilde{\Sigma}_W) = \frac{1}{D}\|L_T^{-1} L_W\|_F^2 = \frac{1}{D}\sum_{i=1}^{D}\frac{1}{1 + \gamma_i} \in (0, 1],$$

where $\gamma_i \ge 0$ are the generalized eigenvalues of $(S_B, \widetilde{\Sigma}_W)$ — algebraically $1 - \frac{1}{D}V_{\text{Pillai}}$ (**Pillai's trace**, Pillai 1955).

### Bounded Saturation, Symmetry & Two Distinct Rank Boundaries
- **Quadratic saturation:** $\frac{\partial \mathcal{L}}{\partial \gamma_i} = -\frac{1}{D(1 + \gamma_i)^2}$. High-SNR directions saturate gracefully instead of dominating gradients, shifting budget to weaker dimensions (consistent with both its zero-clipping stability and its flat, high-rank spectrum).
- **Exact symmetry ($O(D) \times \mathbb{R}_{>0}$ + translation invariance, NOT full $\mathrm{GL}(D)$):** Only the idealized unshrunk ($\alpha_{\text{LW}} = 0$), zero-jitter ($\varepsilon = 0$) loss is $\mathrm{GL}(D)$-invariant. Adding isotropic shrinkage $\alpha_{\text{LW}}\mu_W I$ preserves exact **translation invariance, orthogonal invariance, and global scale invariance** away from the numerical safeguards (`1e-30` on $\mu_W$, `1e-60` on $\delta^2$, and `1e-6` in the unshrunk Woodbury fallback), giving `global_rad_frac ≈ 0` (measured `0.0` to `1.8e-21`), while retaining small nonzero **per-sample radial gradients** (`per_sample_rad_frac ≈ 0.01–0.04` on text/events, `0.052–0.060` on images). Note also that `BatchNorm` introduces cross-object coupling, violating strict i.i.d. cluster assumptions.
- **Two distinct finite-sample rank boundaries** ($\operatorname{rank}(\Sigma_W) \le B(V-1)$, $\operatorname{rank}(S_B) \le B - 1$ regardless of $V$, $\operatorname{rank}(\Sigma_{T,\text{raw}}) \le BV - 1$):
  1. **$B(V - 1) < D$:** $\Sigma_W$ is guaranteed singular ($\ge D - B(V-1)$ zero eigenvalues).
  2. **$B \cdot V - 1 \le D$ (Woodbury constant trap for unshrunk MMSE):** $\Sigma_{T,\text{raw}}$ is guaranteed singular when $BV - 1 < D$ and may be full-rank at the boundary $BV - 1 = D$; in either case, stacking the $B(V-1)$ within-object and $B-1$ between-object orthonormal Helmert contrast rows $R = [U_W; U_B] \in \mathbb{R}^{(BV-1)\times D}$ gives the exact Woodbury identity whenever $R$ has full row rank (for degenerate all-zero inputs, the loss stays `1.0`):
     $$\mathcal{L}_{\text{MMSE,unshrunk}} = 1 - \frac{B-1}{D} + \frac{\varepsilon}{D}\operatorname{tr}\!\Big([(RR^\top + \varepsilon I)^{-1}]_{BB}\Big) \xrightarrow{\varepsilon \to 0} 1 - \frac{B-1}{D}.$$
     At $B = 32, V = 8, D = 256$ ($BV - 1 = 255 < D$), unshrunk MMSE sits on the exact dead constant $225/256 = 0.878906$ with vanishing gradient (`raw_cond_w = 3.78e29`, `grad_norm ≈ 0`, retrieval `3.17%`), whereas cluster LW shrinkage brings `shrunk_cond_w` down to `4.2` (`0` Cholesky retries) and raises retrieval to **`16.37%` (`+13.20 pp`)**.

### What We Changed vs. Original Formulations (Hyperparameters Removed)
- Replaced additive invariance + covariance penalties (`VICReg` / `Barlow Twins` / `CorInfoMax`) with a **single bounded dimensionless SNR ratio** — **removing balance weight `λ`**.
- Added **analytical object-clustered Ledoit–Wolf shrinkage** on $\Sigma_W$ — **removing manual ridge/jitter `ε` tuning** and automatically adapting across batch sizes and `BN`/`LN`.

---

## 3. Mechanistic & Layer-by-Layer Behavior

### Nearly Normalization-Agnostic on Pretrained Text (`BN ≈ LN`)
On warm-start `BERT-base` (`B=128, V=8, D=256`), `MMSE-LW` scored **`39.27%`** (`BN`) vs. **`39.36%`** (`LN`) — a **`+0.08 pp`** gap, while `SIGReg` (`λ=0.5`) plunged **`-15.61 pp`** under `LN` with `100%` clipping *(disclosed caveat: `MMSE-LW` pools all 8 views uniformly, whereas `SIGReg` anchored to 2 global views)*. At backbone Layer 12 (step 1,000, warm `LN`), `MMSE-LW` maintained **positive invariance alignment** (`raw cos = +0.05 to +0.11`, `AdamW cos = +0.003 to +0.034`) versus negative conflict in `SIGReg` (`raw -0.20 to -0.30`, `AdamW -0.025`), with **`0.00%` gradient clipping across all text and event runs**.

### Why It Leads Early on Images, Then Plateaus at `L9 → L12`
On 400-epoch `ImageNette` (`ViT-S/8`, backbone width `384`, projector `D = 256`, `B = 256, V = 4`), `MMSE-LW` shows an early-vs-late convergence reversal and spectrum expansion:
- **Epoch trajectory (`last4` L2):** **`ep 100: 86.76%`** (ahead of `SIGReg` `84.26%` and `Shared Gaussianization` `83.71%` by `+2.5–3.1 pp`) → `ep 200: 88.15%` → `ep 300: 88.64%` → **`ep 400: 89.02%`** (finishing `-2.00 pp` behind `SIGReg` `91.02%` and `-1.73 pp` behind `Shared Gaussianization` `90.75%`).
- **4-depth layer sweep (`[CLS]` L2 / centered `PR_c`):**
  - `L3`: **`77.44%`** (`PR_c 19.4`) — **`+2.75 pp` ahead of `SIGReg` (`74.69%`)**
  - `L6`: **`83.64%`** (`PR_c 48.9`) — **`+0.87 pp` ahead of `SIGReg` (`82.78%`)**
  - `L9`: `87.99%` (`PR_c 79.3`) — `-0.44 pp` vs `SIGReg` (`88.43%`)
  - `L12`: `88.25%` (`PR_c 92.4`, `RankMe 286.8 / 384`) — `L9 → L12` gains only **`+0.27 pp`** vs `SIGReg` **`+2.50 pp`** (`90.93%`, `PR_c 35.6`) and `Shared Gaussianization` `+1.66 pp` (`90.45%`, `PR_c 60.9`).
- **Projector spectrum & LW saturation:** Projector `RankMe` hits **`246.0 / 256`** (`96.1%`, `PR_c = 183.5` — **`4.7×` `SIGReg`**), while `alpha_lw` saturates near **`0.998–0.9996`** by epoch 400 (pushing $\widetilde{\Sigma}_W$ toward isotropic $\mu_W I$ with `shrunk_cond_w = 1.12–1.24` despite `raw_cond_w = 188–206`). *Causal caveat:* whether capping `alpha_lw` closes the `-2 pp` gap is untested; moreover, `Log-Det SNR` cut `L12 PR_c` to `58.7` yet still trailed by `-1.90 pp`, which is evidence against MMSE's quadratic saturation being the sole cause.

### Readout & Pre-LN Patch-Outlier Forensics (Does Not Close the `-2 pp` Image Gap)
- **Richer supervised probes do not close the gap:** `last4 MLP` reaches `89.50%` (vs `SIGReg` `91.63%`; inner-val-selected DiD **`-0.11 pp [-0.68, +0.47]`**).
- **Spectral / $C_w$ k-NN filters help modestly but do not close the gap:** `last4` k-NN moves `85.35%` raw → `86.80%` val-selected (`pca_top_32`) / `88.19%` hindsight-best (`z_std`), vs `SIGReg` `88.87% → 90.82%` val-selected / `91.08%` hindsight-best (val-selected DiD **`-0.50 pp [-1.25, +0.23]`**).
- **Pre-LN (`norm=False`) patch-norm spikes at `L9–L12`:** At `L12` pre-LN, `MMSE-LW` developed `>3×` patch-norm spikes (`4` and `159 / 3,925` images across two seeds, max `5.55×`, vs **`0 / 3,925`** in `SIGReg`, `Shared Gaussianization`, and `CC-PR`; `[CLS]` itself stayed normal at `1.07×`). Reading post-LN (`norm=True`) hid and reversed the sign (`1.045` vs `SIGReg` `1.078`). Trimming the top-5% spiked patches did not improve post-LN patch-mean accuracy (`-0.28 pp`).

### Event Streams (`L2` vs. `L6` Compositional Reversal) & Text Layer Sweep
- **Text (`BERT-base` / `BERT-small`):** Monotonic rise to final layer (`warm LN` `L4 13.0% → L8 16.6% → L12 39.4%`; `small LN B=32` `L2 9.3% → L4 11.0% → final 16.4%`).
- **Event streams (`5k` steps):** Final layer `L6` hits `99.93%` view retrieval and `99.23%` coarse F1, while compositional accuracy drops `0.895 → 0.798` as the rare factor falls to `42.3%` (from `99.0%` for `random_init` at `L6`). Probing **`L2` recovers `95.31%`** (`L2 95.3% → L4 82.7% → L6 79.8%`), above `Shared Gaussianization` (`92.9%`) and tied with `CC-PR` (`95.5%`; note layer-matched `L2` `random_init` was not archived).

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Warm-Start Text (`BN` / `LN`)** | `B=128, V=8, D=256` | **`39.27%` (`BN`) / `39.36%` (`LN`)** (`0.00%` clip) | `+0.08 pp` BN–LN gap (vs `-15.61 pp` `SIGReg`); edges `bge-large` (`38.35%`) on canonical retrieval. |
| **Scratch Text Singularity (`LN`)** | `B=32, V=8, D=256` | **`16.37%`** canonical (`0.00%` clip, `0` retries) | **`+13.20 pp`** over unshrunk MMSE (`3.17%`), above `CC-PR exact_b1` (`14.06%`) & `SIGReg` (`5.36%`). |
| **Balanced Images (`ImageNette`)** | `ViT-S/8`, `400 ep`, `D=256` | `89.02%` L2 · `89.50%` MLP · `85.35% → 86.80%` val-sel k-NN (`88.19%` hindsight) | Ahead at ep 100 (`+2.5 pp`) & `L3/L6`; trails `SIGReg` `-2.00 pp` at ep 400; `8.36 s/ep` (matches `SIGReg` `8.46 s/ep`). |
| **Event Streams (`5k` steps)** | `B=128, V=6, D=256` | `99.23%` coarse · `L6: 79.8%` · **`L2: 95.3%`** comp. | `+8.07 pp` over `SIGReg` at `L6`; tied for highest observed at `L2`. |

---

## 5. Known Failure Modes & Limitations

1. **`O(D³)` Cholesky scaling:** Practical at $D = 256$ (live 400-ep `ViT-S/8` wall-clock `8.36 s/ep` matches `SIGReg` `8.46 s/ep`; text/event loss step overhead `~4.5 ms/step`, though an unamortized single-step image pilot measured `39 ms/step` at `B=256, V=4`), but prohibitive for wide projectors $D \ge 1024$.
2. **Late image plateau & pre-LN patch spikes:** Plateaus from `L9 → L12` on 400-epoch balanced images (`-2.00 pp` behind `SIGReg`) and develops `>3×` pre-LN patch-norm tails (`4–159 / 3,925` images).
3. **Late `alpha_lw` saturation on images:** Shrinkage climbs to `~0.999` by epoch 400 on `ImageNette`, turning $\widetilde{\Sigma}_W$ nearly isotropic.
4. **Same-style text lexical trap:** On `small LN B=32` same-style retrieval, untrained `BERT-small` (`27.4%`) exceeds all short scratch runs (`MMSE-LW` `18.8%`); always evaluate cross-style/canonical (`MMSE-LW` `16.4%` vs `random_init` `5.8%`).
5. **Untested regimes:** Long-horizon (`10k+`) text, long-tail images (`Galaxy10` / `ImageNet-LT`), soft-prefix generative decoding, and wide $D \ge 1024$ remain `[Extrapolated]`.

---

## 6. Quick Usage

```python
import torch
from losses import MMSELWLoss

views = torch.randn(4, 64, 256, requires_grad=True)    # (V, B, D), D <= 512
criterion = MMSELWLoss()                               # zero tunable weights
loss, metrics = criterion(views, return_metrics=True)  # metrics: mu_w, alpha_lw, chol_retry_count
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Run strictly in **`fp64`** with **`@torch.compiler.disable`** and AMP autocast disabled internally; return an `fp32` scalar.
  - Compute $\hat{\pi}_{\text{cluster}}$ in $O(B V^2 D)$ via `torch.bmm(e_bvd, e_bvd.transpose(1, 2))` (never materialize $B$ separate $D \times D$ matrices).
  - **Detach `alpha_lw`**, keep **`mu_w = diag(Sigma_W).mean()` differentiable**, and **never shrink `S_B`**.
  - Set `alpha_lw = 1.0` whenever `delta_sq <= 1e-24 * D * mu_w^2` (or `<= 1e-60`) or `mu_w <= 1e-30`.
  - Use `torch.linalg.cholesky_ex` with a `10×` relative jitter retry ladder (`chol_floor_rel = 1e-12`, up to 8 retries) + `torch.linalg.solve_triangular(L_T, L_W, upper=False)`.
  - Keep `shrink=True` in real training (`shrink=False` uses the reduced-row Helmert Woodbury branch when `B * V - 1 <= D` for singularity ablations only).
- **Minimal regression check:** Verify finite loss/grad at `B=32, V=8, D=256` (`shrink=True`), global scale invariance `loss(c * views) == loss(views)` for `c = 10.0`, and `loss ∈ (0, 1]` with `chol_retry_count == 0`.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `mu_w`, `alpha_lw`, `chol_retry_count`.
  - *External diagnostics to compute in trainer:* backbone/projector `RankMe` & `PR_c`, intermediate-layer dev probes, and pre-LN (`norm=False`) ViT patch-norm `max/p50`.
- **Conditional symptom → action triage:**
  - `chol_retry_count > 0` repeatedly → check for NaN/Inf inputs, extreme projector norm collapse (`mu_w -> 0`), or accidental `shrink=False`.
  - `D >= 1024` step-time bottleneck → switch to `CCPRLoss` or a sliced loss (`O(D)`).
  - Late-epoch balanced-image plateau vs. early lead → compare against `SharedGaussianizationLoss` or `SIGRegLoss` (`BN`, large batch).

</details>
