[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `CC-PR` (Coherence Capital with Batch-Aware Floor)

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px images, `BERT-base`/`BERT-small` text, `Qwen3-4B-Base` soft-prefix decoding; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.

| Property | Value |
| :--- | :--- |
| **Family** | Spherical (2nd-order, log-coupled) |
| **Provenance** | `[Adapted]` from Sharpe (Dec 2026, non-peer-reviewed) · algebraically linked to **FroSSL** / 2nd-order Rényi entropy |
| **Implementation** | [`losses/spherical.py`](../../losses/spherical.py) · `CCPRLoss` · `build_loss("cc_pr")` |
| **Upstream / Related** | [The Platonic Manifold (Sharpe 2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf) · [project-89/platonic-manifolds](https://github.com/project-89/platonic-manifolds) · Official FroSSL repo: [OFSkean/frossl](https://github.com/OFSkean/frossl) ([arXiv:2310.02903](https://arxiv.org/abs/2310.02903)) |
| **Precision & Cost** | `fp32` (AMP disabled internally) · deterministic · $O(V B D \min(B, D))$ — zero SVD, zero random slices |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** Wide projectors ($D \ge 1024$ where $O(D^3)$ covariance solves are slow), unfamiliar domains where you want one deterministic 10-line baseline, long-horizon from-scratch `LayerNorm` text (`10k+` steps), and soft-prefix generative decoding.
- **Avoid when:**
  - From-scratch small-batch **`BatchNorm`** (`B = 32`) — switches to directional collapse; use `LayerNorm` (or [`MMSE-LW`](mmse-lw.md)) instead.
  - You rely on **unstandardized raw cosine k-NN** on frozen images without fitting a cheap feature transform (z-scoring or $C_w$ whitening recovers `+6.6` to `+8.9 pp`).
- **Golden rule:** Never lower the exponent `p` below `0.5` to calm small-batch noise — lowering `p` disables anti-collapse globally and triggers rank-1 collapse. Raise the **floor `f`** instead.

---

## 2. Exact Mathematics & Symmetry

See [shared log coupling](../glossary.md#spherical-log-coupling) for the floors, effective weights and scale conditions.

Given projected views $Z \in \mathbb{R}^{V \times B \times D}$ ($V$ views, $B$ distinct objects, $D$ width) and L2-normalized vectors $u_{v,b} = z_{v,b} / \max(\|z_{v,b}\|_2, 10^{-6})$:

$$I_{\text{inv}} = \frac{1}{2}\!\left(1 + \frac{1}{B V_g (V - 1)}\sum_{b=1}^{B}\sum_{u < V_g}\sum_{v \neq u}\langle u_{v,b}, u_{u,b}\rangle\right) \in [0, 1]$$

For one object, let $x_v = u_{v,b}$ and let $G$ contain the global view indices. The [shared Python helper](../../losses/_common.py) avoids enumerating all ordered pairs by computing

$$\sum_{u\in G}\sum_{v\ne u}\langle x_v,x_u\rangle = \left\langle\sum_v x_v,\sum_{u\in G}x_u\right\rangle - \sum_{u\in G}\|x_u\|^2.$$

> **Lean** · [`StableSSL.coherence_sum` and `StableSSL.coherence_bounds`](../../lean/StableSSL/Common.lean). The identity holds for any anchor set. The raw batch bound requires $B > 0$, $V \ge 2$, at least one global view and row norms at most one.

Two opposite unit views give $I_{\text{inv}} = 0$ ([`StableSSL.coherence_antipodal`](../../lean/StableSSL/Common.lean)). The helper returns both the raw value and $\max(I_{\text{inv}}, 10^{-6})$ for the logarithm.

$$M_{2,\text{unb}}(u_v) = \frac{1}{B(B-1)}\sum_{i \neq j}\langle u_{v,i}, u_{v,j}\rangle^2 \in [0, 1]$$

> **Lean** · [`StableSSL.CCPR.offdiag_eq`](../../lean/StableSSL/Spherical.lean). For any real matrix $U$ of rows $u_i$, the numerator equals $\|U^\top U\|_F^2 - \sum_i \|u_i\|^4$. This explains why the Gram and feature-space implementations agree in exact arithmetic, even for zero rows. [`StableSSL.CCPR.m2_bounds`](../../lean/StableSSL/Spherical.lean) proves the bounds for $B \ge 2$ and row norms at most one.

For measurable rows of norm at most one, [`StableSSL.CCPR.expected_m2`](../../lean/StableSSL/Estimators.lean) gives $\mathbb E M_2=m$ if every distinct pair has expected squared dot product $m$. For iid rows this targets two independent draws. A batch-dependent encoder can change that target.

$$\mathcal{L}_{\text{CC-PR}} = -\log\max(I_{\text{inv}}, 10^{-6}) + \frac{p}{V}\sum_{v=1}^{V}\log\!\big(M_{2,\text{unb}}(u_v) + f\big), \qquad p = 0.5.$$

Using the [pair differential](../glossary.md#normalization-and-pair-gradients) for $s_{ij}=u_i^\top u_j$ in one view,

$$dM_2=\frac{2}{B(B-1)}\sum_{i\ne j}s_{ij}\,ds_{ij}.$$

> **Lean** · [`StableSSL.CCPR.m2_slope`](../../lean/StableSSL/Gradients.lean) differentiates the ordered-pair expression. Its weight in the loss is $p/[V(M_2+f)]$.

### Symmetry & Radial Gradients
- **Per-sample scale invariance:** Positive rescaling preserves normalized rows when both original and rescaled norms are at least $10^{-6}$. Below this floor the normalized row can have length less than one. Strictly above the floor, where differentiable, per-sample radial regularizer gradients vanish in exact arithmetic (measured $7 \times 10^{-17}$ to $1.4 \times 10^{-14}$).
- **2nd-order nematic invariance:** $M_2$ depends only on $\langle u_i, u_j\rangle^2$, so it is sign-flip invariant ($u_i \leftrightarrow -u_i$) and sees only second moments. Note a fundamental 2nd-order limit: an isotropic sphere $\mathrm{Unif}(S^{D-1})$ and the discrete coordinate-axis distribution $\{\pm e_k\}$ share the same population value $\mathbb E M_2 = 1/D$ under iid sampling, yet differ by **$86\times$** in fourth moment along a coordinate axis at $D = 256$.

### Why the `1/D` Heuristic Floor Breaks & How Batch-Aware Floors Fix It
When $I_{\text{inv}}>10^{-6}$, compare the spread weight with the magnitude of the alignment weight. For the mean over views (each individual view gets a factor $1/V$), the relative coefficient is

$$\lambda_{\text{eff}} = \frac{p\,I_{\text{inv}}}{M_{2,\text{unb}} + f}.$$

*(Note on log-coupling scale invariance: multiplying $M_2$ by a constant shifts the loss by an approximately constant amount in the $M_2 \gg f$ regime; near isotropy where $M_2 \lesssim f$, the floor $f$ fixes the local per-view implied weight $\lambda_{\text{eff}}$.)*

Using a dimension-only heuristic floor $f = 1/D$, near isotropy ($M_2 \approx 1/D$) $\lambda_{\text{eff}} \approx p\,I_{\text{inv}}\,D/2$ **grows linearly with projector width $D$**. On from-scratch text (`B = 128`), increasing $D = 64 \to 256 \to 1024$ drove $\lambda_{\text{eff}}$ from `11.8 → 39.5 → 126.8`, stalling view agreement (`0.749 → 0.506`) and collapsing retrieval (`17.8% → 15.8% → 3.5%`). In our runs the tangential gradient ratio `tan_r` rose from `0.48` at `(D=64, B=512)` to **`4.89`** at `(D=1024, B=32)`.

For $B \ge 2$ and **unit rows**, let $\hat C = U^\top U/B$ be the uncentered second moment, distinct from the centered covariance in [`PR_c`](../glossary.md). Adding the diagonal of the Gram matrix yields

$$M_{2,\text{unb}} + \frac{1}{B - 1} = \frac{B}{B - 1}\|\hat{C}\|_F^2 = \frac{B}{B - 1}\cdot\frac{1}{\widehat{\mathrm{PR}}_{\text{batch}}},$$

Here $\widehat{\mathrm{PR}}_{\text{batch}}=(\mathrm{tr}\hat C)^2/\|\hat C\|_F^2$. Unit rows give $\mathrm{tr}\hat C=1$.

> **Lean** · [`StableSSL.CCPR.exact_batch_pr`, `StableSSL.CCPR.participation_ratio`](../../lean/StableSSL/Spherical.lean) prove both equalities and positivity of the ratio. [`StableSSL.CCPR.zero_rows`](../../lean/StableSSL/Spherical.lean) gives a counterexample when normalization hits its floor.

**What happens near zero?** A row with norm below $10^{-6}$ stays shorter than one after normalization. The [Python implementation](../../losses/spherical.py) still adds the configured $1/(B-1)$. The actual diagonal contribution is

$$f_{\mathrm{diag}} = \frac{\sum_i \|u_i\|^4}{B(B-1)}.$$

For two zero rows, $M_2 + 1/(B-1) = 1$ while $2\|\hat C\|_F^2 = 0$. Both computational branches still agree on $M_2 = 0$. Only the interpretation of the fixed floor as the diagonal fails. The [CPU tests](../../tests/test_losses.py) cover zero, short and unit rows.

For unit rows this matches Sharpe's (2026) full participation-ratio objective up to an additive constant and connects `CC-PR` at `floor = "exact_b1"` directly to **2nd-order matrix Rényi entropy / FroSSL** ([arXiv:2310.02903](https://arxiv.org/abs/2310.02903)). Raising `f` selectively damps near-isotropy gradient amplification ($M_2 \approx 1/D$) while preserving the full $1/(M_2 + f) \approx 1/M_2$ restoring force near $M_2 = 1$ if $f \ll M_2$ (unlike lowering `p`, which weakens anti-collapse globally).

| Floor Mode (`floor=`) | Formula | Best Regime | Measured Trade-off |
| :--- | :--- | :--- | :--- |
| **`"exact_b1"`** *(default)* | $1/(B-1)$ | Cleanest parameter-free batch-PR / FroSSL form (matches Sharpe's full PR up to constant) | Cuts small-batch `LN` clipping `100% → 38.5%`; slightly trails `1/D` on scratch `LN B=32` (`14.06%` vs `14.96%`). |
| **`"inv_min_bd"`** | $1/\min(B, D)$ | Warm-start `LN` & `BN` at small batch (`B < D`) | Holds `tan_r ∈ [0.86, 1.02]`; **`+22.50 pp`** over `1/D` on warm `LN B=32` (`14.06% → 36.56%`) and `37.92%` on warm `BN B=32`. |
| **`"inv_sqrt_bd"`** | $1/\sqrt{BD}$ | Scratch `LN` (`D/B ≤ 8`) & warm `BN` | Strongest single scratch `LN` cell `(D=256, B=32)` (`16.15%`) and warm `BN B=128` (`39.01%`); under-damps extreme `D/B = 32` (`-3.66 pp`). |
| **`"const_tan_bd"`** | $\max\!\big(\tfrac{1}{D}, \tfrac{2}{\sqrt{BD}} - \tfrac{1}{D}\big)$ | Conservative drop-in upgrade over `1/D` | Holds `tan_r ∈ [0.98, 1.49]` across `16×` `B < D` shifts; worst-case delta `-0.16 pp` across 16 non-collapsed cells. |
| **`0.01`** *(constant)* | $0.01$ | Long `10k` scratch `LN` (`B=128`) & wide `D=1024` | Rescues `(1024, 32)` (`+8.01 pp`), but **under-regularizes at `B = 512`** (`-1.17 pp` vs `1/D`). |
| **`"inv_d"`** | $1/D$ | Large batch (`B ≥ D`) only *(dimension-only heuristic)* | Over-regularizes severely whenever `B < D`. |

### What We Changed vs. Original Formulations (Hyperparameters Removed)
- Adapted Sharpe (2026) to multi-view SSL using self-excluded `I_inv` and unbiased `M_2` inside logarithms — **eliminating unit-dependent additive `λ` sweeps** in the high-$M_2$ regime while letting the batch-aware floor govern near-isotropy damping.
- Benchmarked and parameterized analytical batch-aware floors (`exact_b1`, `inv_min_bd`, `inv_sqrt_bd`, `const_tan_bd`) against the `1/D` heuristic — **avoiding per-batch-size and per-width retuning** while keeping `p = 0.5` fixed.

---

## 3. Mechanistic & Layer-by-Layer Behavior

### Backbone Layer-12 Gradient Health (`LayerNorm` Friendly)
Under `LayerNorm`, sliced Gaussian/spherical losses amplify regularizer gradients `3.3–9.0×` through the MLP projector Jacobian and flip the Layer-12 invariance descent indicator $S_{\text{inv}} = 1 + \rho c$ negative. By contrast, `CC-PR` under `LayerNorm` keeps raw Layer-12 regularizer-to-invariance ratios around **`1.36–1.53`** with positive local invariance descent (**`S_inv = +0.06 to +0.18`**) and minimal `BN` vs. `LN` gap (`37.34%` vs `36.67%` warm text at `floor="exact_b1"`).

### Why Raw Image k-NN Lags — and Why Whitening Fixes It
On 400-epoch `ImageNette` (`ViT-S/8`, `B=D=256`), `CC-PR` finished close on linear probes (`89.68%` `1/D`, `89.04%` `0.01` vs `91.02%` `SIGReg`) yet looked much worse on raw cosine k-NN (`82.47%` / `80.64%` vs `88.87%` `SIGReg`), accompanied by stronger backbone directional uniformity (`-0.697` / `-0.982` vs `-0.52` `SIGReg`), higher backbone `RankMe` (`224.5` / `257.8` vs `175–193`), and smaller L12 mean-cone concentration (`0.78–0.88` vs `0.92` `SIGReg`).

Three forensic findings explain this behavior:
1. **No catastrophic `BatchNorm` shortcut:** The `M_2` eval-to-train ratio on archived checkpoints was only **`1.14×–1.23×`** (`0.0039 / 0.0031–0.0034`, vs `1.02×` `SIGReg`).
2. **~75% of the raw k-NN gap is an uncentered/anisotropic readout artifact:** Fitting simple unsupervised centering / z-scoring / 2-crop augmentation-noise whitening $C_w$ on frozen training embeddings lifted `L12` k-NN by **`+6.9 pp`** (`81.89% → 88.79%`, `1/D`) and **`+8.9 pp`** (`79.58% → 88.47%`, `0.01`), and lifted `last4` k-NN on `CC-PR` (`1/D`) by **`+6.64 pp`** (`82.47% → 89.11%` val-selected; `89.21%` full $C_w$ whitening), overtaking `MMSE-LW` (`86.80%`).
3. **Lowest residual-stream outlier ratios across tested losses:** Pre-LayerNorm (`norm=False`) `L12` patch-norm `max/p50` ratio averaged **`1.306`** with **`0 / 3,925` (`0.00%`)** images above `3×` across seeds (lowest observed across the 7 tested loss families).

### Soft-Prefix Generative Decoding (`BN` vs. `LN` Flip)
At `floor="inv_d"` (`1/D`), `BatchNorm` slightly edged `LayerNorm` on embedding retrieval (`38.72%` vs `35.64%`), yet `CC-PR` with **`LayerNorm`** produced the strongest text-only soft-prefix generative decoding on frozen `Qwen3-4B-Base` (**`44.64%`** unseen-style Macro-F1, `26.67%` counterfactual accuracy), outperforming tuned `SIGReg` (`+3.82 pp` F1 / `+9.67 pp` CF), tuned `VISReg` (`+5.84 pp` F1 / `+14.33 pp` CF), `CC-PR BN` (`+2.91 pp` F1), and external contrastive `bge-large` on unseen-style F1 (`+7.39 pp`; note `bge-large` retained higher strict CF at `30.53%`).

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup & Exact Floor | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Warm-start Text (`LN`, `B=32`)** | `floor="inv_min_bd"` | **`36.56%`** canonical R@10 | **`+22.50 pp`** over `1/D` (`14.06%`), `+5.62 pp` over `0.01`. |
| **Warm-start Text (`BN`, `B=128`)** | `floor="inv_sqrt_bd"` / `"exact_b1"` | **`39.01%`** / `37.34%` | Competitive with `MMSE-LW` (`39.27%`); `BN ≈ LN` at `exact_b1` (`0.67 pp` gap). |
| **From-Scratch Text (`LN`, `10k` steps)** | `B=128`, `floor=0.01` | **`13.64%`** canonical R@10 | Highest observed mean (within `< 2 pp` of dev-tuned **`BN`** comparators `SIGReg 12.43%` & `VISReg 12.71%`). |
| **Soft-Prefix Decoding** | Warm `LN`, `floor="inv_d"`, `Qwen3-4B-Base` | **`44.64%`** unseen-style F1 · `26.67%` CF | `+3.82 pp` F1 vs `SIGReg`, `+7.39 pp` F1 vs `bge-large` (`bge-large` higher CF `30.53%`). |
| **Balanced Images (`ImageNette`, `BN`)** | `ViT-S/8`, `400 ep`, `floor="inv_d"` | `89.68%` L2 · `90.19%` MLP · `82.47% → 89.11%` val-sel k-NN | `-1.34 pp` L2 vs `SIGReg`; `+6.64 pp` k-NN lift via whitening; `0/3,925` spikes. |
| **Vision `LayerNorm` & Small Batch (`ImageNette`)** | `LN B=256` (`exact_b1`, 400 ep) · `LN B=32` (`exact_b1` vs `inv_d`, 200 ep) | `80.55%` L2 (`B=256`) · **`84.41%`** (`exact_b1`, `4.2%` clip) vs **`23.95%`** (`inv_d`, `100%` clip) at `B=32` | **`+60.46 pp` small-batch rescue on real images** (`inv_d` collapses far below `random_init` `50.25%`); #2 behind `MMSE-LW` (`86.11%`) at `LN B=32`. |
| **Long-Tail Images (`Galaxy10`)** | `ViT-S/8`, `400 ep`, `floor="inv_d"` / `0.01` | `79.48%` (`1/D`) / `79.93%` (`0.01`) L2 | Trails `VISReg 4:1` (`-0.99` to `-1.44 pp`) and `Spherical log-SWD` Macro-F1. |

---

## 5. Known Failure Modes & Limitations

1. **Lowering `p` destroys the collapse barrier:** Matching small-batch `tan_r` by shrinking `p` (`0.177` at `D=256, B=32` or `0.088` at `D=1024, B=32`) causes total **rank-1 projector collapse** (projector participation ratio `1.0`, `M_2 · D ≈ D`, canonical retrieval `5.1%`). Always adjust `floor`, keep `p = 0.5`.
2. **Intrinsic small-batch scratch `BatchNorm` collapse:** At from-scratch `B = 32, D = 256`, `BatchNorm` collapses directionally even in `proj.train()` mode (train-mode batch participation ratio `9.0–9.8`, canonical retrieval `3.9–8.9%` across all floor modes). Switch to **`LayerNorm`** for small scratch batches.
3. **2nd-order ceiling on fine geometry:** Because `M_2` constrains only 2nd moments, it trails higher-order Gaussian/spherical objectives on raw image k-NN (`-6.4 pp` before whitening) and long-tail Macro-F1 (`-1.5 pp` vs `Spherical log-SWD`).
4. **Trajectory sensitivity at extreme `D/B`:** Near `(D=1024, B=32)`, a `0.7%` floor difference (`0.01000` vs `0.01007`) with identical `tan_r` (`1.45`) still produced a `4.17 pp` trajectory divergence on warm `LN`.
5. **Untested / extrapolated regimes:** Wide `D ≥ 1024` images remain `[Extrapolated]`.

---

## 6. Quick Usage

```python
import torch
from losses import CCPRLoss

views = torch.randn(4, 128, 1024, requires_grad=True)  # (V, B, D)
criterion = CCPRLoss(p=0.5, floor="exact_b1")          # or "inv_min_bd" / "const_tan_bd"
loss, metrics = criterion(views, return_metrics=True)  # metrics: i_inv, m2_mean, floor
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Run in **`fp32`** with AMP disabled internally (`@torch.compiler.disable` not required).
  - Branch automatically between the `O(B^2 D)` Gram matrix (`B <= D`) and `O(D^2 B)` covariance matrix (`B > D`) so cost stays `O(V B D min(B, D))`.
  - Exclude self-pairs (`v == u`) from `I_inv` and diagonal terms (`i == j`) from `M_2` before adding `floor`.
  - Keep `p = 0.5` fixed; choose `floor` from `{"exact_b1", "inv_min_bd", "inv_sqrt_bd", "const_tan_bd"}` rather than `"inv_d"` when `B < D`.
  - Omit final normalization on the projector output layer.
- **Minimal regression check:** Verify Gram (`B <= D`) and covariance (`B > D`) branches agree with explicit pairwise `M_2` to `< 1e-5`, and for unit rows verify `M_2 + 1/(B-1) == (B/(B-1)) * ||C_hat||_F^2`.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `i_inv`, `m2_mean`, `floor`.
  - *External diagnostics to compute in trainer:* backbone/projector `RankMe` & `PR_c`, `tan_r`, gradient clipping rate, and **both raw and train-fitted z-scored / $C_w$-whitened k-NN** on frozen image embeddings.
- **Conditional symptom → action triage:**
  - Projector `PR -> 1.0` & `i_inv -> 1.0` → restore `p = 0.5` if lowered, or switch projector norm from `BatchNorm` to `LayerNorm` on small-batch scratch runs (`B <= 32`).
  - `i_inv` stalls near `0.5` with heavy clipping when `B < D` → switch `floor` from `"inv_d"` to `"exact_b1"` or `"inv_min_bd"`.
  - Frozen raw image k-NN lags linear probe by `> 5 pp` → check train-fitted z-scoring / $C_w$ whitening before changing the loss.

</details>
