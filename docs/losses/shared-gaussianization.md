[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `Shared Gaussianization`

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px `ImageNette` & `Galaxy10 DECaLS`, `BERT-base`/`BERT-small` text, `ViT-XS` 1D time series; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.
>
> **Text benchmark.** [Synthetic text benchmark](../../benchmarks/text/results.md) scores below measure technical-to-Mantis recall at ten on the original grid, seed 42 unless noted. Check the [wider grid](../../benchmarks/reference/text_sensitivity.csv) before comparing losses.

| Property | Value |
| :--- | :--- |
| **Family** | Gaussian Matching (single-term, zero-`λ`, unclamped U-statistic) |
| **Provenance** | `[Adapted]` from Zhao, Chen, Zhang, Zou & Che (Oct 2026), *Shared Gaussianization* |
| **Implementation** | [`losses/gaussian.py`](../../losses/gaussian.py) · `SharedGaussianizationLoss` · `build_loss("shared_gaussianization")` |
| **Upstream / Related** | Paper: [arXiv:2610.10299](https://arxiv.org/abs/2610.10299) *(no official repository published yet)* |
| **Precision & Cost** | **`fp64`** (`@compiler_disable`, AMP disabled) · $O(V B D + B D M + B M K)$ · linear in width $D$ (`1.6–3.6 ms/step` at $D=256$) |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** **Balanced from-scratch image pretraining (`ViT` / CNN, large batch $B \ge 256$)** when you want **`SIGReg`-grade accuracy (`90.8%` archived legacy L2 / `90.10–90.19%` Frontier-v3 extended `last4`, zero pre-LN patch spikes) with zero `λ` tuning** and fast linear-$D$ scaling. Use a `BatchNorm1d` projector head (raw or `center_views=True`) for peak accuracy, or pass **`center_views=True`** with `LayerNorm` (`88.93%`) or unnormalized (`norm="none"`, `88.08%`) heads — leading `MMSE-LW (LN)` (`87.91%`) at 400 epochs on `ImageNette` (`B=256`, 2 reused seeds `91, 92`) after trailing at epoch 100.
- **Avoid when:**
  - Using **`LayerNorm`** or unnormalized (`norm="none"`) projector heads **without** `center_views=True` — default uncentered `SharedGaussianizationLoss(center_views=False)` drops `19.2 pp` L2 on 400-ep `ImageNette` (`B=256`), trails `MMSE-LW` by `26.5 pp` at Vision `LN B=32`, and collapses on scratch text `LN B=32`.
  - Training on **small-batch scratch text (`B=32`)**, **short-horizon vision (`100 ep`)**, or **unvalidated regimes** (`B ≤ 32` vision, long-tail vision, DDP, long-horizon text): `MMSE-LW` remains the conservative general default (on `B=32` scratch text, `center_views=True` rescues collapse `3.4% → 35.2%` but still trails untrained `initial` `37.2%` and `MMSE-LW LN` `95.9%`). *(Nuance: it did not collapse on 1D time-series `LN`, though it still trailed `MMSE-LW` on UCR and in-range frequency regression.)*

---

## 2. Exact Mathematics & Symmetry

For projected views $Z \in \mathbb{R}^{V \times B \times D}$ in `float64`:
1. L2-normalize each view: $u_{v,b} = z_{v,b} / \max(\|z_{v,b}\|_2, 10^{-8})$. Rows below the floor stay shorter than one.
2. Average across all $V$ views of each object: $\bar{u}_b = \frac{1}{V}\sum_{v=1}^{V} u_{v,b}$. Notice $\|\bar{u}_b\|_2 = 1$ **iff** all views agree on a unit vector; view disagreement shrinks $\|\bar{u}_b\|_2 < 1$.
3. Multiply each centroid by an independent $\chi_D$-distributed random radius $r_b = \|\eta_b\|_2$ ($\eta_b \sim \mathcal{N}(0, I_D)$): $y_b = r_b \bar{u}_b$.
4. Apply a single **unclamped** off-diagonal U-statistic 1D-sliced Epps–Pulley normality test against $\mathcal{N}(0, I_D)$ integrated symmetrically over $[-3, 3]$ ($M = 1024$ unit slices, $K = 17$ nonnegative knots on $[0, 3]$ representing the symmetric $33$-knot grid on $[-3, 3]$ via even symmetry, `batch_scale = 1.0`):

$$\hat{\varphi}_m(t) = \frac{1}{B}\sum_{b=1}^{B} e^{i t \langle y_b, w_m\rangle}, \qquad U_2 = \frac{B|\hat{\varphi}_m(t)|^2 - 1}{B - 1}, \qquad \phi(t) = e^{-t^2/2}$$

$$\mathcal{L}_{\text{SG}} = \frac{1}{M}\sum_{m=1}^{M}T_{\rm full}\!\left[t\mapsto \Big(U_2 - 2\,\mathrm{Re}\,\hat{\varphi}_m(t)\phi(t) + \phi(t)^2\Big)\phi(t)\right].$$

### Removing self-pairs

For a fixed slice write $x_i=\langle y_i,w_m\rangle$. The [shared implementation](../../losses/_common.py) subtracts the diagonal in linear time. Each of the $B$ omitted self-pairs contributes $\cos(0)=1$.

$$U_2(t)=\frac{\sum_{i\ne j}\cos(t x_i-t x_j)}{B(B-1)}.$$

> **Lean** · [`StableSSL.SIGReg.u2_pairs`](../../lean/StableSSL/SIGReg.lean) proves this for $B\ge2$. [`StableSSL.SIGReg.expectations`](../../lean/StableSSL/Estimators.lean) gives $\mathbb E U_2=c^2+s^2$ for pairwise independent projections with common means $c=\mathbb E\cos(tX)$ and $s=\mathbb E\sin(tX)$.

At $t=1$ with $x=(0,\pi)$ the real and imaginary means vanish, so $U_2=-1$ and the weighted contribution $(\phi(1)^2-1)\phi(1)$ is negative. Shared Gaussianization retains the signed estimate. The code uses the [full trapezoid sum](sigreg.md#what-the-implementation-computes) $T_{\rm full}$ with a finite positive upper limit and at least two nonnegative knots.

> **Lean** · [`StableSSL.SIGReg.raw_negative` and `StableSSL.SIGReg.raw_even`](../../lean/StableSSL/SIGReg.lean) cover the counterexample at one knot and evenness before any clipping.

The [general expectation formulas](sigreg.md#estimator-bias-and-finite-slices) also cover continuous projected distributions and averaging over the fixed slices.

### Population Theorem & Radial Gradient Behavior

For one object, the missing squared length splits into short rows and view disagreement.

$$1-\|\bar u\|^2=\frac1V\sum_v(1-\|u_v\|^2+\|u_v-\bar u\|^2).$$

Since $\|u_v\|\le1$, both terms are nonnegative. Thus $\|\bar u\|\le1$ with equality exactly when all views are identical unit vectors. For unit rows with **all** views as anchors, the per-object [coherence](cc-pr.md#2-exact-mathematics--symmetry) satisfies $2I-1=(V\|\bar u\|^2-1)/(V-1)$. Two opposite views give $\bar u=0$ and $y=0$ for every radius. Identical unit views pointing in a fixed direction preserve the radius but fail angular uniformity.

> **Lean** · [`StableSSL.Shared.deficit`, `StableSSL.Shared.agreement`, `StableSSL.Shared.pairs`](../../lean/StableSSL/Shared.lean). With short rows the ordered-pair sum is $V^2\|\bar u\|^2-\sum_v\|u_v\|^2$.

**Full distribution.** For an independent $R\sim\chi_D$ and $D\ge1$,

$$R\bar u\sim\mathcal N(0,I_D)\quad\Longleftrightarrow\quad
\|\bar u\|=1\ \text{almost surely and the common direction is uniform}.$$

In Euclidean polar coordinates the normalized Gaussian density $c\exp(-\|y\|^2/2)$ factors into normalized surface measure and a radial density proportional to $r^{D-1}e^{-r^2/2}$ on $r>0$. This proves sufficiency. Conversely, $\|R\bar u\|\le R$. Equality in law forces equality almost surely, since any strict shrinkage on a set of positive probability would raise the mean of $e^{-\|R\bar u\|}$ above that of $e^{-R}$. Dividing by the positive radius then recovers the uniform direction.

> **Lean** · [`StableSSL.Shared.polar`, `StableSSL.Shared.no_shrink`, `StableSSL.Shared.gaussian_iff`](../../lean/StableSSL/Shared.lean) use the centroid law on the closed ball and a product measure for independence. The density constant is assumed to normalize the distribution. The proof also identifies the law of the Gaussian norm.

**Finite test.** The equally spaced grid used here cannot certify Gaussianity. In one projection, shifting every observation by $2\pi/h$ leaves the U-statistic and plug-in integrands unchanged at every knot $kh$. Even a shifted standard normal then matches the target characteristic function there. This illustrates a limitation of the test on general inputs, without assuming every such shift can arise from the centroid construction.

> **Lean** · [`StableSSL.SIGReg.grid_shift`](../../lean/StableSSL/SIGReg.lean) proves the finite-grid identity for $h>0$. Evenness covers negative knots.

### Diagnosing view disagreement and collapse

For fixed views, the independent radius satisfies $\mathbb E R^2=D$. For $V\ge 2$ unit rows let $\rho$ be the mean cosine over distinct view pairs of the same object. The pair identity above gives

$$\frac{\mathbb E_R\|R\bar u\|^2}{D}=\|\bar u\|^2=\frac{1+(V-1)\rho}{V}.$$

Two orthogonal unit views retain half the target mean squared radius. Independent zero-mean unit views retain $1/V$ in expectation. For a toy version of the [text sampler](../../benchmarks/text/train_and_eval.py), fix two identical unit global views and draw six independent zero-mean unit local views. The expected fraction is $(2^2+6)/8^2=10/64$ because the cross terms with locals average to zero. This illustrates dilution even with perfect global agreement. Renormalizing a nonzero centroid would erase this length signal.

Compute $Q=\frac1B\sum_b\|\bar u_b\|^2$ before drawing radii. The returned `centroid_norm_mean` averages lengths. Squaring it misses their variance.

- **Low $Q$** — Check for raw norms below $10^{-8}$ first. With unit rows, compare global–global, global–local and local–local cosines to locate disagreement.
- **High $Q$** — Check backbone and projector `RankMe` across objects. Even if every object maps to the same unit vector, $Q=1$.

**Which gradient vanishes?** Positive rescaling of one raw view leaves the loss unchanged while its norm stays above the floor. Separately, if the **whole batch** of slice projections scales as $a x$, the raw Epps–Pulley derivative in $a$ vanishes at zero. A single zero centroid can still receive gradients through other samples. For $B\ge 2$ at nonzero frequency the curvature is negative for centered, nonconstant $x$, so stationarity alone does not establish a collapse basin.

> **Lean** · [`StableSSL.SIGReg.zero_slope`, `StableSSL.SIGReg.raw_second_deriv`](../../lean/StableSSL/Gradients.lean) · [Near-zero comparison](../glossary.md#near-zero-and-collapse-behavior).

**Keep the U-statistic unclamped.** For fixed projection directions and independent, identically distributed observations, the raw estimator is unbiased for the discretized target. Clamping negative batches would bias it upward.

### Loss-Side All-View Batch Centering (`center_views=True`) & Experimental Standardization (`standardize_views=True`)

Default `center_views=False, standardize_views=False` preserves the published `arXiv:2610.10299` formulation and archived `BatchNorm` baselines. When pairing `SharedGaussianizationLoss` with a `LayerNorm` or unnormalized (`norm="none"`) projector head, setting **`center_views=True`** subtracts the shared all-view local batch mean before L2 normalization (after pre-shifting by a detached reference view $z_{0,0}$ for catastrophic-cancellation safety):

$$\tilde{z}_{v,b} = (z_{v,b} - \mathrm{sg}(z_{0,0})) - \frac{1}{VB}\sum_{v'=1}^{V}\sum_{b'=1}^{B}(z_{v',b'} - \mathrm{sg}(z_{0,0})), \qquad u_{v,b} = \frac{\tilde{z}_{v,b}}{\max(\|\tilde{z}_{v,b}\|_2, 10^{-8})}.$$

An experimental opt-in **`standardize_views=True`** (implies centering and silently overrides `center_views=False`; default `std_eps_rel = 1e-4`) further scales each coordinate by an attached scale-relative variance floor in `fp64` before L2 normalization:

$$\hat{z}_{v,b,j} = \frac{\tilde{z}_{v,b,j}}{\sqrt{v_j + \varepsilon_{\text{rel}}\bar{v} + 10^{-16}}}, \qquad v_j = \frac{1}{VB}\sum_{v',b'}\tilde{z}_{v',b',j}^2, \qquad \bar{v} = \frac{1}{D}\sum_{j=1}^{D} v_j.$$

> **Lean** · [`StableSSL.Shared.centered_shift_invariant`](../../lean/StableSSL/Shared.lean) and [`StableSSL.Shared.centered_preserves_agreement`](../../lean/StableSSL/Shared.lean) prove exact shift invariance under $z_{v,b} \mapsto z_{v,b} + c$ and preservation of identical views after centering. [`StableSSL.Shared.standardized_affine_invariant`](../../lean/StableSSL/Shared.lean) and [`StableSSL.Shared.standardized_preserves_agreement`](../../lean/StableSSL/Shared.lean) prove exact per-channel positive affine invariance and preservation of identical views for the **idealized zero-epsilon** standardization formula. In PyTorch, the `std_eps_rel * var.mean() + 1e-16` floor makes global positive scaling approximately invariant when $\bar{v} \gg 10^{-16}$, alters the shared floor under independent per-channel scaling, and bounds (without removing) weak-channel gradient amplification.

- **100-epoch `2×2` deconfounding (`#82`, seeds `91, 92`, [`frontier-v2/summary.md`](../../benchmarks/experiments/frontier-v2/summary.md)):**
  - **Vision (`ImageNette`, `B=256`, 100 ep):** `center_views=True` lifts `LN` from `56.59% → 75.50%` (`+18.92 pp` `last4` L2; raw k-NN `+25.60 pp`) and `norm="none"` from `56.04% → 75.21%` (`+19.17 pp`; raw k-NN `+24.47 pp`), while `MMSE-LW LN` leads at `82.66%` early in training.
  - **Text (scratch `384d`, `B=32, V=8`, `512` novel queries):** `center_views=True` prevents collapse on both `LN` (`3.44% → 35.21%`, `+31.76 pp [+28.42, +35.03]`) and `none` (`3.56% → 36.13%`, `+32.57 pp [+29.35, +35.69]`) with `0.00%` clipping and `EncRM 34.5–35.0`. **Honest caveat:** on `B=32` scratch text, no `SharedGaussianizationLoss` arm (including `raw + BN` at `40.04%`) reliably beats untrained `initial` (`37.21%` raw / `68.55%` Ridge), whereas `MMSE-LW LN` reaches `95.85%`.
- **400-epoch `ImageNette` suite (`#91`–`#93`, `ViT-S/8`, `B=256, V=4, D=256`, 2 reused seeds `91, 92`, [`frontier-v3/summary.md`](../../benchmarks/experiments/frontier-v3/summary.md)):**
  - **`center_views=True` without `BN` (`#91`, supported):** Continues climbing from ep 100→400 (`+10.18 pp` / `+8.88 pp` online `L12`), reaching **`88.93%` (`LN`)** and **`88.08%` (`norm="none"`)** on extended `last4` L2 (`88.50%` / `87.50%` on legacy `last4` vs. historical unpaired `71.51%` `raw+LN` on seeds `42/43`). `LN` leads matched-seed **`MMSE-LW (LN)`** (`87.91%` ext `last4`) on all 5 reported readouts in both seeds (`+1.02 pp [+0.41, +1.62]` ext `last4`; `+1.43 pp` `L12`; `+1.48 pp` raw k-NN; note `MMSE-LW + BN` was not run in this suite). Still trails `raw + BN` (`90.10%`) by `1.17–2.03 pp`.
  - **`center_views=True` / `standardize_views=True` with `BN` (`#92`, supported):** `ctr + BN` (`90.19%`) and `std + BN` (`90.14%`) match `raw + BN` (`90.10%`) within `±0.24 pp` across all 5 readouts with `0` pre-LN spikes `>3×` and comparable step time (`254–257 ms/step`).
  - **`standardize_views=True` vs. `center_views=True` (`#93`, inconclusive):** Accelerates early ramp (`~+1.5 pp` online `L12` at ep 100 across 4/4 pairs), but gives no reliable 400-ep gain across readouts (`LN` ext `last4 +0.17 pp [-0.39, +0.71]` with opposite seed signs `-0.46 / +0.79`; `none` ext `last4 +0.76 pp [+0.19, +1.31]` driven by seed 92 and offset by `-0.41 pp` raw k-NN) and does **not** close the remaining `1.01–1.26 pp` gap to hidden `BatchNorm1d`. Prefer `center_views=True` first; keep `standardize_views=True` as an experimental opt-in only.
- **Operational & scope limits:** Both options use **local-rank** batch statistics (coupling samples within the local batch and not synchronized across DDP ranks). `[Tested]` applies only to 1-GPU `ViT-S/8` 128px `ImageNette` (`B=256, V=4, D=256`, 2 reused seeds `91, 92`); small-batch vision, long-tail vision, DDP, and long-horizon text remain untested.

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

### What the text runs establish

In the [warm sweep](../../benchmarks/experiments/text-paramfree-sweep/summary.md), Shared Gaussianization trailed MMSE-LW under both normalizations (`54.0% BN / 43.4% LN`), and in [warm `LN` text](../../benchmarks/reference/text_runs.csv) the projector decoupled sharply from the backbone (`BB RankMe = 220` vs `Proj RankMe = 11`; see [projector concentration diagnostics](../diagnostics.md#projector-concentration-behind-a-healthy-backbone)). In the [scratch text comparison](../../benchmarks/experiments/text-scratch-b32-singularity/summary.md) (`LN`, `B = 32`), recall stayed near chance (`1.2%`).

- **Two-seed view-count diagnostic (`scratch LN B = 32`, 1,000 steps):** `[Tested]` In our [synthetic text diagnostics](../../benchmarks/reference/text_diagnostics.csv) ([script](../../benchmarks/examples/text_diagnostics.py); seeds `42/43`; validation `R@10` selects Ridge `α` on the same split, test not scored), with `2 global + 6 local` views (`V = 8`), projector `RankMe` collapsed from `29.6–39.1` (step 50) to **`1.9–2.0`** (step 1,000; `BB RankMe = 3.0–3.5`, `val R@10 = 2.1–2.6%`, `ext 2.7–4.3%`) even as all-view `Q` rose from `0.20–0.24` (step 50) to `0.52–0.62` (step 500; `0.47 / 0.29` at step 1,000, mean pairwise cosine `ρ = 0.39 / 0.19`) and per-row encoder gradient norm dropped `~50–250×` between steps 50 and 1,000. Switching to `8 global` views (`V = 8`, no local crops) did **not** prevent the collapse (`Proj RankMe = 2.1–2.5`, `val R@10 = 1.9–3.2%`, `ext 6.1–15.3%`, seed 43 hitting the `1e-6` floor), whereas `2 global` views (`V = 2`) retained much higher rank (`Proj RankMe = 13.5–14.7`, `BB RankMe = 26.2–27.7`, `val R@10 = 10.5–11.7%`, `ext 28.9–33.3%`, though still well behind `V = 8` `CC-PR exact_b1` at `58.3–58.7%` / `ext 62.6–63.8%`).

**[Extrapolated]** Radial-gradient attenuation near low-rank or short-centroid regimes, local-crop disagreement, or view-specific noise exploitation (as discussed by Zhao et al.) remain candidate mechanisms; neither the population theorem nor these diagnostics establish a single universal cause across modalities.

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Balanced Images (`ImageNette`, `BN`)** | `ViT-S/8`, `400 ep`, `BN`, `B=256` | **`90.75%`** L2 · **`90.88%`** SGD · **`89.27%`** raw `last4` k-NN · `91.18%` MLP | Statistically ties `SIGReg (λ=0.02)` (`-0.27 pp`) with **zero `λ`**; ties `VISReg 1:1:1` on `last4` raw k-NN; `0/3,925` spikes; `0.06%` clip. |
| **Long-Tail Images (`Galaxy10`, `BN`)** | `ViT-S/8`, `400 ep`, `BN`, `B=256` | `79.09%` L2 (`78.35 / 79.82`) · `76.38%` Macro-F1 · `71.57%` raw k-NN (`72.75%` $C_w$) | `0/2` pre-LN spikes, `0.04%` clip, `0/2` drawdowns on 50-ep telemetry; trails `Spherical log-SWD` by `~1.3 pp` L2 / `2.7 pp` Macro-F1. |
| **Vision `LayerNorm` & Small Batch (`ImageNette`)** | `LN B=256` (`400 ep`) / `LN B=32` (`seed 42, 200 ep, lr=3.5e-4`) | **`71.51%`** L2 / `65.75%` k-NN (`B=256`) · **`59.59%`** L2 / `51.46%` k-NN (`B=32`) | **`-19.24 pp` L2 / `-23.52 pp` k-NN drop** vs `BN` at `B=256`; **`-26.52 pp`** behind `MMSE-LW` at `LN B=32`. |
| **Text** | Warm B=128 / scratch LN B=32 | Warm 54.00% BN / 43.36% LN (`Proj RankMe 11.26` vs `BB 219.98`), scratch 1.17% | Warm MMSE-LW scored 73.83% and 73.24%, respectively. |
| **Time Series (`LN`, mixed)** | `ViT-XS`, `D=64, B=256, V=3`, 5k steps, seeds `42/43` | UCR `86.73 / 85.60%` (real `83.74 / 84.70%`) · Freq MAE `9.39 / 9.10 Hz` · Spikes `50.88 / 50.63` | Did **not** collapse on time-series `LN` (`Proj RankMe 44.3/64`, `1.6%` 6-arm clip), but trailed `MMSE-LW` (`91.11 / 90.16%`, `5.81 / 4.63 Hz`) on UCR and in-range frequency regression. |

---

## 5. Known Failure Modes & Limitations

1. **Normalization sensitivity.** Switching `BN → LN` dropped `ImageNette` (`B=256`) by **`-19.24 pp` L2 (`90.75% → 71.51%`)**. Warm text recall also fell with LN at B=128.
2. **Early epochs lag `MMSE-LW`:** At epoch 100 on `ImageNette` (`BN`), trails `MMSE-LW` by `-3.05 pp` (`83.7%` vs `86.8%`) before overtaking by epoch 200–400; similarly ramps slower on `Galaxy10` (`70.5%` vs `75.0%` at ep 50).
3. **Evidence gaps:** `10k+`-step text horizons remain `[Extrapolated]`.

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
  - **Never zero-clamp** $U_2$ or the final loss (`batch_scale = 1.0`); negative batch values are valid.
  - Use symmetric trapezoidal weights on `[-3, 3]` (`17` nonnegative knots on `[0, 3]` = `33`-knot symmetric grid with doubled interior weights `2*dt`).
  - Pass independent `radius_generator` and `slice_generator` for deterministic reproducibility and checkpoint resumption.
- **Minimal regression check:** Verify finite loss/grad on `(4, 64, 128)`, per-sample scale invariance, exact reproducibility with fixed generators, and that `.bfloat16()` casting preserves exact `fp64` quadrature.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `centroid_norm_mean`, `neg_batch_flag`.
  - *External diagnostics to compute in trainer:* [mean squared centroid length, pair cosines and rank](#diagnosing-view-disagreement-and-collapse).
- **Conditional symptom → action triage:**
  - If retrieval degrades, check agreement and rank separately and compare with `MMSELWLoss` or `CCPRLoss` under the same protocol. A negative batch alone is no reason to clamp the loss.

</details>
