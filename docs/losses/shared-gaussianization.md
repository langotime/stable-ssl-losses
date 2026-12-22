[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `Shared Gaussianization`

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px images, `BERT-base`/`BERT-small` text; not validated on long-tail images, ImageNet-1K, or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.

| Property | Value |
| :--- | :--- |
| **Family** | Gaussian Matching (single-term, zero-`λ`, unclamped U-statistic) |
| **Provenance** | `[Adapted]` from Zhao, Chen, Zhang, Zou & Che (Oct 2026), *Shared Gaussianization* |
| **Implementation** | [`losses/gaussian.py`](../../losses/gaussian.py) · `SharedGaussianizationLoss` · `build_loss("shared_gaussianization")` |
| **Upstream / Related** | Paper: [arXiv:2610.10299](https://arxiv.org/abs/2610.10299) *(no official repository published yet)* |
| **Precision & Cost** | **`fp64`** (`@compiler_disable`, AMP disabled) · $O(V B D + B D M + B M K)$ · linear in width $D$ (`1.6–3.6 ms/step` at $D=256$) |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** **Balanced from-scratch image pretraining (`ViT` / CNN, `BatchNorm`, large batch $B \ge 256$)** when you want **`SIGReg`-grade accuracy (`90.75%` L2, `90.88%` SGD, `89.27%` raw `last4` k-NN, `0` pre-LN patch spikes) with zero `λ` tuning** and fast linear-$D$ scaling.
- **Text** — Prefer `MMSE-LW` or `CC-PR` as a starting point. With `LayerNorm`, Shared Gaussianization trailed `MMSE-LW` on all three [warm-start readouts](#what-the-text-runs-establish) in one seed. The original small-batch scratch run was retracted. A [new two-seed comparison](../../benchmarks/experiments/text-shared-edges/summary.md) found low rank under SG even with a lower learning rate and longer warmup.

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

### PairSG, Shared SWD and Pair Shared SWD

**[Our formulation]** Use the same normalized views and independent $R_b$ as above. The two choices are which views enter each centroid and how to compare its rescaled distribution with a Gaussian. None uses a balance weight or a second alignment penalty.

| Centroid | Signed EP, fp64 | Squared SWD, fp32 |
| --- | --- | --- |
| All views | `shared_gaussianization` | `shared_swd` |
| One uniform pair per batch | `pair_sg` | `pair_shared_swd` |

For edges $E$ and test $T$, the pair objective is

$$L=\frac1{|E|}\sum_{(i,j)\in E} T\left(\left(R_{ij,b}\frac{u_{i,b}+u_{j,b}}{2}\right)_{b=1}^B\right).$$

Test each centroid **before** averaging costs. Do not renormalize. On the complete graph, averaging the centroids first would simply recover the original centroid. Two opposite pairs can cancel globally while each pair has unit length.

One random permutation's first two indices give either orientation of each edge with equal probability. Use one edge across the batch. This estimates the complete-graph mean without bias conditional on the views, including when BatchNorm couples them. The separate EP unbiasedness argument for a population discrepancy requires independent observations. With two globals and six locals, the complete graph has 1 global–global, 12 mixed and 15 local–local edges. Keeping only edges incident to globals gives a connected 13-edge graph with a different weighting. We use all 28 in expectation to preserve permutation symmetry. A finite sequence of draws can miss edges.

```python
import torch
from losses import build_loss

criterion = build_loss("pair_shared_swd")
rng = {k + "_generator": torch.Generator().manual_seed(i)
       for i, k in enumerate(("edge", "radius", "slice"))}
views = torch.randn(8, 32, 256, requires_grad=True)
loss, metrics = criterion(views, return_metrics=True, **rng)
loss.backward()
```

Keep generators on the views' device and save their states for resumption. For $V=2$ no edge draw is needed. Pair metrics describe the selected centroid. Unselected projector outputs get zero direct gradient. Earlier features can receive indirect gradients through BatchNorm. For an explicit edge list, call the corresponding all-view criterion on each `views[[i, j]]` and average the **scalars**. Reuse advancing random streams.

**Exact law.** Let all views live on the same probability space, with norms at most one. For every edge use a radius independent of its endpoints. With the normalizing constant and Euclidean volume of the [population theorem](#population-theorem--radial-gradient-behavior), exact Gaussianity on each edge of a connected graph with at least one edge is equivalent to almost sure agreement of every view with a common uniform unit direction. Each edge forces its endpoints equal by the unit-mean equality case. Equality propagates along paths and a finite or countable intersection preserves probability one. The converse follows by polar factorization. Disjoint components could instead use different uniform directions. This characterization gives no convergence guarantee.

**Energy.** Conditional on any centroid $x$ and $\mathbb E R^2=D>0$, the radial energy fraction is $\|x\|^2$. For short rows the pair fraction is $(\|u_i\|^2+2\langle u_i,u_j\rangle+\|u_j\|^2)/4$. For unit rows, with mean distinct-pair cosine $\rho$,

$$Q_{\rm pair}=\frac{1+\rho}{2},\qquad Q_{\rm all}=\frac{1+(V-1)\rho}{V},\qquad Q_{\rm pair}-Q_{\rm all}=\frac{(V-2)(1-\rho)}{2V}.$$

These are per-object quantities averaged over all edges where applicable. Independent centered directions give $1/2$ versus $1/V$ in expectation. With two equal globals and six independent centered locals independent of the globals, $\mathbb E\rho=1/28$, giving $29/56$ versus $10/64$. Higher pair energy follows algebraically even without better representations.

**Gradients and finite batches.** PairSG keeps the original quadrature and signed estimate. Both SWD variants use [sorted matching](spherical-log-swd.md#why-sorting-works) on $Y_b=R_b x_b$ with $q_i=\Phi^{-1}(i/(B+1))$. For sorted projections $y_{mi}$ and a common scale $a\ge0$, write averages over slices and ranks with an overbar.

$$L(a)=\overline{q^2}-2a\,\overline{q y}+a^2\overline{y^2}.$$

At zero the EP derivative vanishes for any weighted finite sum. The SWD right derivative is strictly negative if one projection varies and the grid is centered and strictly increasing. At a tie the sort backward uses one assignment. A single gradient cannot encode all one-sided descent directions. Even identical nonzero centroids can give varying projections through the radii. Positive rescaling of raw above-floor rows leaves every variant unchanged.

Even for independent Gaussian draws, the expected finite-grid risk along this ray is minimized at $t=\mathbb E\overline{q y}$ since $\mathbb E\overline{y^2}=1$. The loss prefers contraction for this grid. To see why, let $U_{(i)}$ be the order statistics of independent uniforms. They have means $i/(B+1)$. With $z=\Phi^{-1}(u)$ and standard normal density $\phi$, the second derivative of $z^2$ is $2(1+z^2)/\phi(z)^2>0$. Strict Jensen on each order statistic gives $p=\overline{q^2}<\mathbb E\overline{y^2}=1$. Sorted correlation gives $t>0$ and nonnegative risk at one gives $2t\le p+1<2$. Thus the minimizing scale is strictly between zero and one. For example, the sorted slice $(-1,1)$ has unit mean square but strictly improves at scale $\Phi^{-1}(2/3)$. This example concerns the projected cost. It does not imply that every scale path is feasible for normalized views or that training shrinks a representation.

> **Lean** · [`StableSSL.Shared`](../../lean/StableSSL/PairShared.lean) proves `edge_iff`, `graph_iff`, `radial_energy` conditional on the second moment, `half_energy`, `energy`, `ep_flat`, `swd_descent`, `finite_shrink` for a symmetric two-point grid inside the unit interval and `scale_bias` conditional on grid power below one, positive correlation and nonnegative risk. The Gaussian quantiles, floating-point ties and training outcomes are outside those proofs.

**Where a gradient can disappear.** Consider one example and a loss depending on its rows only through a single mean of distinct indexed rows $c=\frac{1}{n}\sum_i u_i$. Let $g=\nabla_c L$ at the unscaled mean, after backpropagating through the radius multiplication. Above the clamping floor, the [normalization Jacobian](../../lean/StableSSL/Gradients.lean) (`LogCoupling.normalize_slope`) is symmetric. Its transpose projects onto the same tangent plane and divides by the raw norm. For each pooled row this gives

$$\|\nabla_{z_i} L\|^2=\frac{\|g\|^2-\langle g,u_i\rangle^2}{n^2\|z_i\|^2}.$$

[Lean](../../lean/StableSSL/PairShared.lean) proves the forward derivative and the squared projection identity (`Shared.pullback_energy`) separately. The chain rule connecting them is applied here by hand. Even when all rows point in the same unit direction, a nonzero gradient parallel to it transmits zero through normalization. Reducing $n$ lowers the denominator for fixed norms, but $g$ can also change. For several edges, sum their weighted gradient vectors before squaring. This identity stops at the projector outputs.

One pair costs one distribution test plus sampling and indexing. SWD costs $O(BM(D+\log B))$ after pooling, with $O(BM)$ projected values and sort indices. Full edge enumeration repeats the test $|E|$ times. Sampling after the encoder retains the full forward cost.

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

The public warm-start sweep used one seed and eight views. With `BN`, Shared Gaussianization trailed `MMSE-LW` on both cross-modal splits (`split_a`, `split_b`) but led on pure-text retrieval. With `LN`, it trailed on all three. The [small-batch from-scratch run](../../benchmarks/experiments/text-paramfree-sweep/scratch-shared-gauss-ln-b32-s42/run.json) was retracted for under-convergence (`lr=1e-3`, 5% warmup). It cannot establish that this loss causes collapse.

**[Tested]** A [separate two-seed comparison](../../benchmarks/experiments/text-shared-edges/summary.md) uses filtered 256-item galleries and the corrected scratch schedule. With scratch LayerNorm, eight global views still gave near-unit projector rank. Two globals raised backbone rank. Shared SWD raised retrieval over mixed-crop SG, yet both scratch runs remained below random initialization on split B. Pair pooling did not reliably add to SWD. For warm-start BatchNorm, two globals were competitive with the new variants at lower cost.

**[Extrapolated]** Local crops could disagree with global views, or the model could exploit view-specific noise as discussed by Zhao et al. Neither the population theorem nor retrieval scores identify the cause.

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Balanced Images (`ImageNette`)** | `ViT-S/8`, `400 ep`, `BN`, `B=256` | **`90.75%`** L2 · **`90.88%`** SGD · **`89.27%`** raw `last4` k-NN · `91.18%` MLP | Statistically ties `SIGReg (λ=0.02)` (`-0.27 pp`) with **zero `λ`**; ties `VISReg 1:1:1` on `last4` raw k-NN; `0/3,925` spikes; `0.06%` clip. |
| **Warm-start text** | `BERT-base`, `B=128, V=8`, 1,000 steps | With `BN`, pure-text R@10 reached **77.05%** vs **68.95%** for `MMSE-LW`. With `LN`, it fell to **26.66%** vs **69.14%**. | [All three readouts and projector ranks](../../benchmarks/experiments/text-paramfree-sweep/summary.md) |

---

## 5. Known Failure Modes & Limitations

1. **Projector normalization** — On warm-start text, switching from `BN` to `LN` coincided with a drop in `split_a` R@10 from **58.40% to 13.57%**. The runs do not isolate the effect of local crops or batch size.
2. **Early epochs lag `MMSE-LW`:** At epoch 100 on `ImageNette`, trails `MMSE-LW` by `-3.05 pp` (`83.7%` vs `86.8%`) before overtaking by epoch 200–400.
3. **Evidence gaps** — Longer training (`10k+` steps), larger text galleries for the new variants, and long-tail images remain `[Extrapolated]`.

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
