[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `MMSE-LW` (Pillai-Trace SNR + Cluster Ledoit–Wolf Shrinkage)

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px images, `BERT-base`/`BERT-small` text, `ViT-XS` 1D time series; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.
>
> **Text benchmark.** [Synthetic text benchmark](../../benchmarks/text/results.md) scores below measure technical-to-Mantis recall at ten on the original grid, seed 42 unless noted. Check the [wider grid](../../benchmarks/reference/text_sensitivity.csv) before comparing losses.

| Property | Value |
| :--- | :--- |
| **Family** | Covariance SNR (bounded, scale-free, single-term) |
| **Provenance** | `[Our formulation]` combining classical MANOVA **Pillai's trace** (Pillai 1955; DeepLDA, ICLR 2016) with object-clustered **Ledoit–Wolf (2004)** shrinkage on $\Sigma_W$ |
| **Implementation** | [`losses/covariance_snr.py`](../../losses/covariance_snr.py) · `MMSELWLoss` · `build_loss("mmse_lw")` |
| **Upstream / Related** | Classical MANOVA / DeepLDA (Dorfer et al. ICLR 2016) · W-MSE ([arXiv:2007.06346](https://arxiv.org/abs/2007.06346)) · CorInfoMax ([arXiv:2209.07999](https://arxiv.org/abs/2209.07999)) · Fisher Contrastive Learning ([arXiv:2610.40162](https://arxiv.org/abs/2610.40162)) |
| **Precision & Cost** | **`fp64`** (`@compiler_disable`, AMP disabled) · Dense $O(B V D^2 + B V^2 D + D^3)$ or exact **Row-Space Shrunk Woodbury** (`solver="auto"`, zero $D \times D$ matrix when $V B - 1 \le D/2$) $O(B V D \cdot B V + (B V)^3)$ · `[Tested]` 1× H100 80GB (`B \in \{32, 128\}, V \in \{2, 4\}`, fwd+bwd): **`2.00–3.20 ms` flat across $D = 256\text{–}8192$** (`3.8×–16.4×` over dense `fp64` at $D = 4096\text{–}8192$; `1.1×–391×` on CPU). Keep `fp64`: IEEE `fp32` (TF32 off) is slower on H100 for $D \ge 2048$ (`0.44×` at $D = 8192$). |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** A **single zero-sweep default** when iterating fast across architectures, normalizations (`BatchNorm` or `LayerNorm`), pretrained warm-starts, tokenized text, 1D time series (UCR classification and in-range sine-frequency regression; tested at `D = 64`), or small batches ($B \le 32$, even when $B \cdot V \le D$) — with zero `λ` tuning and `0.00%` gradient clipping on text.
- **Avoid when:**
  - Projector width `D ≥ 1024` **and** effective batch `V·B − 1 > D/2` simultaneously (especially on consumer GPUs with 1/64 `fp64` rate `[Extrapolated]`), where `solver="auto"` falls back from Row-Space Shrunk Woodbury to dense $O(D^3)$ Cholesky and emits a one-time `RuntimeWarning` (`warn_dense_fallback=True`). Whenever `ema_w_decay == 0` and $V\cdot B - 1 \le D/2$, `solver="auto"` automatically runs in Row-Space Shrunk Woodbury (`2.00–3.20 ms` across $D = 256\text{–}8192$ on 1× H100 for tested $V\cdot B - 1 \le 511$, zero $D\times D$ allocation). Note that Woodbury removes the $O(D^3)$ compute bottleneck, **not** the statistical rank floor $1 - (B - 1)/D$ when $B \ll D$ (scale $B_{\text{glob}}$ with $D$ via `sync_dist=True` or keep $D$ proportional to $B$). For $O(D)$ compute when both $D$ and $V\cdot B$ are large, use [`CC-PR`](cc-pr.md) or sliced losses.
  - You are optimizing **peak final accuracy on balanced from-scratch images** (`400`-epoch `ViT-S/8` `BN` trails `SIGReg` by `-2.00 pp` linear / `-3.52 pp` raw k-NN and develops pre-LN patch-norm outlier tails; under `LN` at 400 ep `ImageNette B=256`, `MMSE-LW LN` `87.91%` also trails `Shared Gaussianization (center_views=True)` `88.93%`, though `MMSE-LW` leads at ep 100, at `B=32`, and on text).

---

## 2. Exact Mathematics & Symmetry

Given projected views $Z \in \mathbb{R}^{V \times B \times D}$ ($V \ge 2$, $B \ge 2$, $D \ge 1$) in `float64`, define object centroids $\bar{z}_b = \frac{1}{V}\sum_v z_{v,b}$, grand mean $\bar{z} = \frac{1}{B}\sum_b \bar{z}_b$, within-object residuals $E_{v,b} = z_{v,b} - \bar{z}_b$ (stacked as rows of $E_b$), within-view covariance $\Sigma_W$, and between-object covariance $S_B$:

$$\Sigma_W = \frac{1}{B(V-1)}\sum_{b=1}^{B}\sum_{v=1}^{V} E_{v,b} E_{v,b}^\top, \qquad S_B = \frac{1}{B}\sum_{b=1}^{B}(\bar{z}_b - \bar{z})(\bar{z}_b - \bar{z})^\top, \qquad \mu_W = \frac{1}{D}\mathrm{tr}(\Sigma_W).$$

### Object-clustered Ledoit–Wolf shrinkage on within-view noise only
Each object plus its $V$ views forms one statistical cluster with per-object scatter $W_b = \frac{1}{V-1}E_b^\top E_b$. Using the exact $O(B V^2 D)$ Gram identity $\|W_b\|_F^2 = \|E_b E_b^\top\|_F^2 / (V-1)^2$:

$$\hat{\pi}_{\text{cluster}} = \frac{\max\!\big(\frac{1}{B}\sum_b \|W_b\|_F^2 - \|\Sigma_W\|_F^2,\, 0\big)}{B - 1}, \qquad \delta^2 = \max\!\big(\|\Sigma_W\|_F^2 - D\mu_W^2,\, 0\big)$$

Since $\Sigma_W = \frac{1}{B}\sum_b W_b$, the same quantities in exact arithmetic are

$$\hat{\pi}_{\text{cluster}} = \frac{\sum_b \|W_b-\Sigma_W\|_F^2}{B(B-1)}, \qquad \delta^2 = \|\Sigma_W-\mu_W I\|_F^2.$$

The first measures variation between objects' noise estimates. The second measures departure from isotropy. The clamps protect against roundoff when subtracting nearly equal terms.

> **Lean** · [`StableSSL.Covariance.scatter_gram`, `StableSSL.Covariance.lw_dispersion`, `StableSSL.Covariance.lw_delta`](../../lean/StableSSL/Covariance.lean) justify the small Gram computation and both centered formulas.

On the regular branch we use

$$\alpha_{\text{LW}} = \mathrm{clip}\left(\mathrm{sg}\left(\frac{\hat{\pi}_{\text{cluster}}}{\delta^2}\right),\, 0,\, 1\right), \qquad \widetilde{\Sigma}_W = (1-\alpha_{\text{LW}})\Sigma_W + \alpha_{\text{LW}}\mu_W I + \varepsilon I, \qquad \widetilde{\Sigma}_T = \widetilde{\Sigma}_W + S_B,$$

with $\alpha_{\text{LW}}$ detached and $\mu_W$ **differentiable**. Set $\alpha_{\text{LW}}=1$ if $\delta^2 \le \max(10^{-24}D\mu_W^2,10^{-60})$ or $\mu_W \le a$, where $a=$ `chol_floor_abs` (default $10^{-30}$). Disabling shrinkage overrides both rules with $\alpha_{\text{LW}}=0$.

The shared Cholesky path starts with $\varepsilon = r\max(\mu_W,a)$, where $r=$ `chol_floor_rel` (default $10^{-12}$). `MMSE-LW` factors only $\widetilde{\Sigma}_T$, while `Log-Det SNR` factors both matrices. If a required factorization fails, multiply $r$ by ten and retry, up to eight retries by default. The last fallback uses $\varepsilon=10^{-4}\max(\mu_W,a)+10^{-6}$. The unshrunk MMSE Woodbury branch uses the same schedule for one reduced Gram factorization.

> **Lean** · [`StableSSL.Covariance.scatter_psd`, `StableSSL.Covariance.regularized_posDef`](../../lean/StableSSL/Covariance.lean) prove that normalized scatters with positive divisors are positive semidefinite and both regularized matrices are positive definite for $0\le\alpha_{\text{LW}}\le1$ and $\varepsilon>0$. Rounding and retries are numerical concerns.

### Shared spectrum

Write $N=\widetilde{\Sigma}_W=L_W L_W^\top$ and $T=\widetilde{\Sigma}_T=L_T L_T^\top$. Both losses use the eigenvalues $\gamma_i$ of $L_W^{-1} S_B L_W^{-\top}$. `MMSE-LW` factors only $T$, forms the whitened centroid factor $Y = L_T^{-1} C^\top$ ($S_B = C^\top C / B$), and evaluates $1 - \|Y\|_F^2 / (BD)$ (falling back to the symmetric PSD trace $\mathrm{tr}(L_T^{-1} N L_T^{-\top})/D$ only when the rank floor $1 - (B-1)/D$ allows values below $2\times10^{-3}$ and the Pillai estimate dips below $10^{-3}$, avoiding high-SNR cancellation).

$$\mathcal{L}_{\text{MMSE-LW}} = \frac{1}{D}\mathrm{tr}(\widetilde{\Sigma}_T^{-1}\widetilde{\Sigma}_W) = \frac{1}{D}\|L_T^{-1} L_W\|_F^2 = 1 - \frac{1}{BD}\|L_T^{-1} C^\top\|_F^2 = \frac{1}{D}\sum_{i=1}^{D}\frac{1}{1 + \gamma_i} \in (0, 1],$$

Equivalently, the loss is $1 - \mathrm{tr}(T^{-1} S_B)/D$ by **Pillai's trace** (Pillai 1955). When all object centroids coincide, $S_B=0$. Then MMSE-LW is exactly $1$ and [Log-Det SNR](logdet-snr.md#2-exact-mathematics--symmetry) is $0$, even with nonzero within-object noise.

> **Lean** · [`StableSSL.Covariance.mmse_cholesky`, `StableSSL.Covariance.pillai`, `StableSSL.Covariance.pillai_factor`](../../lean/StableSSL/Covariance.lean) connect the solve, trace, and low-rank centroid factor formulas. [`StableSSL.Covariance.spectrum`, `StableSSL.Covariance.bounds`, `StableSSL.Covariance.no_signal`](../../lean/StableSSL/Covariance.lean) cover both objectives over the reals for invertible $L_W$, positive semidefinite $S_B$ and $D>0$. The [Woodbury proof](#woodbury-and-rank-boundaries) below covers the reduced trace and its triangular solve.

### Selecting a linear subspace

With a fixed positive definite noise covariance and a fixed positive semidefinite signal covariance, selecting the largest generalized signal-to-noise eigenvalues minimizes MMSE at each output width. Recomputing isotropic shrinkage or relative jitter after the projection can change the loss even within the same subspace. See the [derivation and counterexample](../projector-theory.md#mmse-with-fixed-covariances), [Lean proofs of `sorted_minimum`, `extra_mode` and `refit`](../../lean/StableSSL/Projectors/RatioTrace.lean) and [CPU checks](../../tests/test_projector_ratio.py).

### Saturation and symmetry
- **Quadratic saturation:** $\frac{\partial \mathcal{L}}{\partial \gamma_i} = -\frac{1}{D(1 + \gamma_i)^2}$. High-SNR directions saturate gracefully instead of dominating gradients, shifting budget to weaker dimensions (consistent with both its zero-clipping stability and its flat, high-rank spectrum).
- **Symmetry.** [`StableSSL.Covariance.congruence`](../../lean/StableSSL/Covariance.lean) proves invariance under $(N,T)\mapsto(PNP^\top,PTP^\top)$ for invertible $P$. Recomputing isotropic shrinkage after transforming the inputs need not produce that pair. The idealized unshrunk ($\alpha_{\text{LW}} = 0$), zero-jitter ($\varepsilon = 0$) loss is $\mathrm{GL}(D)$-invariant wherever defined. Adding isotropic shrinkage $\alpha_{\text{LW}}\mu_W I$ preserves exact **translation invariance, orthogonal invariance, and global scale invariance** when absolute floors are inactive and the relative jitter stays fixed, giving `global_rad_frac ≈ 0` (measured `0.0` to `1.8e-21`), while retaining small nonzero **per-sample radial gradients** (`per_sample_rad_frac ≈ 0.01–0.04` on text, `0.052–0.060` on images). Note also that `BatchNorm` introduces cross-object coupling, violating strict i.i.d. cluster assumptions.

### Gradients through the covariance ratios

Along a smooth path of regularized noise $N$ and total $T=N+S_B$, let $P=dN$, $Q=dT$ and $X=T^{-1}N$. Differentiating the linear solve and the log determinants gives

$$dL_{\rm MMSE}=\frac{\mathrm{tr}(T^{-1}(P-QX))}{D},\qquad
dL_{\rm LogDet}=\frac{\mathrm{tr}(N^{-1}P)-\mathrm{tr}(T^{-1}Q)}{2D}.$$

For MMSE, substitute $Q=P+dS_B$ and $I-X=T^{-1}S_B$ to separate the two covariances (and with $S_B = C^\top C / B$, $U = T^{-1} C^\top$):

$$\frac{\partial L_{\rm MMSE}}{\partial N}=\frac{T^{-1}S_BT^{-1}}{D}=\frac{UU^\top}{BD},\qquad
\frac{\partial L_{\rm MMSE}}{\partial S_B}=-\frac{T^{-1}NT^{-1}}{D},\qquad
\frac{\partial L_{\rm MMSE}}{\partial C}=-\frac{2}{BD}\left(T^{-1}NU\right)^\top.$$

The backward pass evaluates these closed-form expressions directly instead of differentiating through Cholesky factors. `_NoiseFraction` computes $U = L_T^{-\top} Y$ from the saved forward solve $Y = L_T^{-1} C^\top$ and forms $\partial L/\partial N = U U^\top / (BD)$ directly from the un-squared centroid factor; for $\partial L/\partial C$, it uses $-(2/(BD))(T^{-1} N U)^\top$ when $B \le D$ ($O(BD^2)$, with no extra $D \times D$ factorization in first-order backward) and $(2/B)\,C(-L_T^{-\top}(L_T^{-1} N L_T^{-\top})L_T^{-1}/D)$ when $B > D$. Avoiding explicit $T^{-1}$, `cholesky_inverse`, squared-$S_B$ solves for $\partial L/\partial N$, and subtractive `I - F` or `grad_n - T^{-1}` expressions eliminates those specific cancellation and roundoff-amplification paths, though numerical accuracy still depends on $\mathrm{cond}(T)$ (including at extreme rank-deficient SNR). Under `create_graph=True`, $L_T$ is refactored differentiably from the symmetrized total covariance. Measure step time on your hardware with the [timing script](../../benchmarks/examples/mmse_timing.py).

These formulas allow repeated eigenvalues. The abstract MMSE solve needs invertible $T$. The Cholesky paths use positive definite $N,T$, and the log-ratio formula assumes inactive diagonal clamps. Lean's real log also extends to negative arguments via absolute value. On a fixed numerical branch PyTorch freezes $\alpha$ while differentiating the trace target and jitter $\varepsilon$.

$$P=(1-\alpha)dW+\left(\alpha\mathrm{tr}(dW)/D+d\varepsilon\right)I,\qquad W=\Sigma_W.$$

For relative jitter $j\max(\mu_W,a)$, $d\varepsilon=j\,d\mu_W$ above the floor and zero below it. Finite differences that recompute $\alpha$ can disagree with backward. If all centroids coincide, $S_B=dS_B=0$ because the centered scatter is quadratic. Then $T=N$, $Q=P$ and both slopes vanish.

> **Lean** · [`StableSSL.Covariance.det_slope`, `StableSSL.Covariance.mmse_slope`, `StableSSL.Covariance.mmse_split_slope`, `StableSSL.Covariance.snr_slope`, `StableSSL.Covariance.noise_slope`, `StableSSL.Covariance.mode_slopes`, `StableSSL.Covariance.zero_scatter_slope`, `StableSSL.Covariance.no_signal_slope`](../../lean/StableSSL/Gradients.lean) ($\partial L/\partial C$ follows from `mmse_split_slope` via the chain rule on $S_B = C^\top C / B$). The [CPU tests](../../tests/test_losses.py) check value and first derivatives across normal, high-SNR, near-collapse, ill-conditioned, and linearly dependent cases, plus `gradgradcheck` and Hessian-vector products on both $B \le D$ and $B > D$.

### What shrinkage cannot fix

**A high MMSE can be forced by batch geometry.** Write $q=\mathrm{rank}(S_B)$. Whitening by invertible $L_W$ preserves this rank, so $D-q$ terms of the MMSE sum equal one. Centering $B$ centroids leaves at most $B-1$ independent directions. For any positive definite $N$, including with shrinkage,

$$1-\frac{\min(D,B-1)}{D}\le 1-\frac{q}{D}\le\mathcal L_{\mathrm{MMSE}}\le 1.$$

At $B=32,D=256$ the entire range fits in $[0.87890625,1]$. More views can improve the noise estimate but cannot widen this interval. To widen it, increase the number of distinct objects or reduce the projector width.

> **Lean** · [`StableSSL.Covariance.centroid_rank`, `StableSSL.Covariance.mmse_rank_floor`](../../lean/StableSSL/Shrinkage.lean).

**Reading logs relative to the pure-noise baseline ($V/(V+1)$ in population).** Under full-rank pure i.i.d. noise (zero object signal, $z_{v,b} \stackrel{\text{i.i.d.}}{\sim} (0, \Sigma)$), averaging $V$ views leaves $\mathbb{E}[S_B] = \frac{B-1}{B}\frac{\Sigma}{V}$ of noise leakage inside $S_B$. In the idealized zero-jitter population limit ($B \gg D$) where $S_B \to \Sigma/V$ and $\widetilde{\Sigma}_W \to \Sigma$, every generalized eigenvalue is $\gamma_i = 1/V$, giving

$$\mathcal{L}_{\mathrm{MMSE}}^{\text{pure noise, } B\gg D} = \frac{V}{V + 1}$$

(with relative jitter $r$ on isotropic noise, the exact population value is $V(1+r)/(V(1+r)+1)$, e.g. `0.800` at $V=4$, `0.889` at $V=8$) — **not `1.0`**, which occurs only when all centroids coincide ($S_B = 0$). **Finite-batch caveat:** under the default shrunk (`shrink=True`) configuration on isotropic Gaussian noise at finite $B \sim D$ or $B < D$, eigenvalue dispersion in $S_B$ and rank truncation $\mathrm{rank}(S_B) \le B-1$ lift the empirical pure-noise baseline **above** $V/(V+1)$: we measure `~0.829` at $(V=4, B=256, D=256)$, `~0.908` at $(V=8, B=128, D=256)$, and `~0.942` at $(V=8, B=32, D=256)$. *(This upward shift is specific to near-isotropic shrunk noise; with `shrink=False` and small $B \approx D$, sampling noise in $\Sigma_W$ can push the mean below $V/(V+1)$, e.g. `~0.594` vs `0.667` at $V=2, B=32, D=32$.)* Read training loss curves relative to the matched finite-batch pure-noise baseline rather than `1.0`.

> **Lean** · [`StableSSL.Covariance.pure_noise_baseline`](../../lean/StableSSL/Covariance.lean) proves the exact idealized identity $\mathrm{mmse}(N, N + V^{-1} N) = V/(V+1)$ for invertible $N$ and $V > 0$. [`test_mmse_pure_noise_baseline`](../../tests/test_losses.py) checks both the $B \gg D$ limit and the shrunk finite-$B/D$ upward shift.

**Check the product $\alpha_{\mathrm{LW}}\mu_W$.** A positive product makes $N$ invertible even at zero jitter. With `shrink=True` it can still vanish in two ways.

- On the regular branch $\alpha_{\mathrm{LW}}=0$ exactly when all $W_b$ coincide (in exact arithmetic). For example, two views $\bar z_b\pm u$ with the same nonzero offset $u$ give $W_b=2uu^\top$. For $D>1$ and offsets above the fallback thresholds, the [unshrunk rank analysis](#woodbury-and-rank-boundaries) applies. The code still uses direct Cholesky.
- If every object's views are identical, $\mu_W=0$. The fallback sets $\alpha_{\mathrm{LW}}=1$ but $N=\varepsilon I$. For fixed $S_B$ as $\varepsilon\downarrow0$, MMSE tends to $1-q/D$ and the ideal [Log-Det loss](logdet-snr.md#rank-gain-and-divergence) tends to $-\infty$ for $q>0$. The implementation uses finite jitter and clamps the log inputs.

> **Lean** · [`StableSSL.Covariance.lw_zero_iff`, `StableSSL.Covariance.zero_noise_limits`](../../lean/StableSSL/Shrinkage.lean). [`test_shrunk_centroid_expansion`](../../tests/test_losses.py) checks both cases and a positive shrinkage contribution with distinct centroids.

**Stationarity versus saturation.** Treat the embeddings as free variables on a smooth branch with fixed retry count, positive definite noise and inactive log clamps. Move all views of each object together by setting $z_{v,b}(s)=z_{v,b}+(s-1)(\bar z_b-\bar z)$. This preserves the residuals and $N$ while replacing $S_B$ by $s^2 S_B$. Differentiating at $s=1$ gives

$$\mathcal L'_{\mathrm{MMSE}}(1)=-\frac{2}{D}\sum_i\frac{\gamma_i}{(1+\gamma_i)^2},\qquad \mathcal L'_{\mathrm{LogDet}}(1)=-\frac{1}{D}\sum_i\frac{\gamma_i}{1+\gamma_i}=\mathcal L_{\mathrm{MMSE}}(1)-1.$$

Both slopes are strictly negative if any centroids differ. Together with the [zero first variation](#gradients-through-the-covariance-ratios) this makes coincident centroids the only stationary case for either loss in free embedding space. Constraints and the network Jacobian can remove this direction in parameter space.

For $\gamma_i\to\infty$ that mode's contribution to the **expansion slope** tends to zero for MMSE and to $-1/D$ for Log-Det. A small MMSE slope can therefore reflect strong signal. Compare centroid spread $\mathrm{tr}(S_B)/D$ with `mu_w` and check `alpha_lw` and `chol_retry_count` before diagnosing collapse. In floating point, rounding can obscure even the sign of a nearly zero slope.

> **Lean** · [`StableSSL.Covariance.scale_centroids`, `StableSSL.Covariance.centroid_slopes`, `StableSSL.Covariance.centroid_descent`, `StableSSL.Covariance.scatter_zero_iff`, `StableSSL.Covariance.coincident_slopes`, `StableSSL.Covariance.high_snr`](../../lean/StableSSL/Shrinkage.lean), with the expansion slopes derived from [`StableSSL.Covariance.scaled_spectrum`](../../lean/StableSSL/Covariance.lean).

### Helmert contrasts and direct centering

Given $N\ge1$ rows of features $Z$, the Helmert matrix $Q_N$ has $N$ rows and $N-1$ orthonormal columns. Column $k$ compares the first $k$ rows with the next row. Using **one-based** indices, for $1\le k<N$,

$$Q_N[i,k]=\frac{1}{\sqrt{k(k+1)}}\begin{cases}1 & i\le k,\\-k & i=k+1,\\0 & i>k+1.\end{cases}$$

The entries sum to zero. Every later column is constant on the support of this column, so their inner product is zero. The denominator makes the squared norm one. Together these $N-1$ columns span the space perpendicular to the constant vector.

$$Q_N^\top\mathbf 1=0,\quad Q_N^\top Q_N=I_{N-1},\quad Q_NQ_N^\top=I_N-\frac{\mathbf 1\mathbf 1^\top}{N}.$$

> **Lean** · [`StableSSL.Covariance.helmert_dot`, `StableSSL.Covariance.helmert_zero_sum`, `StableSSL.Covariance.helmert_orthonormal`, `StableSSL.Covariance.helmert_projector`](../../lean/StableSSL/Helmert.lean). Lean's `helmert n` takes the column count $n=N-1$. Python's `_build_helmert_matrix(N)` takes the row count. Both store column $k$ at index $k-1$.

Write $H=Q_N^\top Z$ and let $C$ be $Z$ with the mean feature vector subtracted from each row. Multiplying by $Q_N$ reconstructs $C$. The shorter matrix $H$ preserves every feature cross-product, including off-diagonal entries.

$$Q_N H=C,\qquad H^\top H=C^\top C.$$

> **Lean** · [`StableSSL.Covariance.helmert_center`, `StableSSL.Covariance.helmert_gram`, `StableSSL.Covariance.contrast_scatter`](../../lean/StableSSL/Helmert.lean) hold for arbitrary real features, including repeated or constant rows. Dividing $H$ by $\sqrt d$ gives the directly centered scatter $C^\top C/d$ for $d>0$.

### Woodbury and rank boundaries

MMSE uses the reduced Woodbury solve when `shrink=False` and $BV-1\le D$. All other MMSE calls and all Log-Det SNR calls center directly. The reduced solve uses the Helmert identity twice. For each object $i$, let $Z_i$ contain its $V$ views. Let $M$ contain the $B$ object centroids. Stack the contrast rows object by object with $w=B(V-1)$ and $b=B-1$.

$$X=\frac{1}{\sqrt{w}}\begin{bmatrix}Q_V^\top Z_1\\\vdots\\Q_V^\top Z_B\end{bmatrix},\qquad Y=\frac{Q_B^\top M}{\sqrt B},\qquad R=\begin{bmatrix}X\\Y\end{bmatrix}.$$

$$W=\Sigma_W=X^\top X,\quad S_B=Y^\top Y,\quad T_0=W+S_B=R^\top R.$$

> **Lean** · [`StableSSL.Covariance.helmert_anova`](../../lean/StableSSL/Helmert.lean) proves both covariance equalities from the views. $X$ has $w$ rows and $Y$ has $b$ rows. The divisor for $S_B$ is still $B$, even though the transform removes one row.

- If $w<D$, $W$ is singular. The signal has rank at most $b$, regardless of the number of views.
- If $w+b=BV-1<D$, even $T_0$ is singular. At equality it can be invertible.

> **Lean** · [`StableSSL.Covariance.rank_bounds`, `StableSSL.Covariance.full_rank_gain`](../../lean/StableSSL/Woodbury.lean) give $0\le k=\mathrm{rank}\,T_0-\mathrm{rank}\,W\le b$, with $k=b$ when $R$ has full row rank.

For any $\varepsilon>0$, put $G=RR^\top+\varepsilon I$. Woodbury gives

$$R(T_0+\varepsilon I)^{-1}R^\top=I-\varepsilon G^{-1}.$$

Taking the trace of the last $b$ rows and columns gives the exact loss

$$\mathcal L_{\mathrm{MMSE}}=1-\frac bD+\frac{\varepsilon}{D}\mathrm{tr}([G^{-1}]_{BB})>1-\frac bD.$$

If $G=LL^\top$, the trace is $\|L^{-1}E_B\|_F^2$, where $E_B$ selects the last $b$ columns of the identity. This is the triangular solve in `_unshrunk_mmse_woodbury`. The strict inequality holds before rounding.

> **Lean** · [`StableSSL.Covariance.woodbury`, `StableSSL.Covariance.mmse_woodbury`, `StableSSL.Covariance.block_solve`, `StableSSL.Covariance.mmse_floor`](../../lean/StableSSL/Woodbury.lean) require no rank assumption for positive jitter, $D>0$ and $b>0$.

If $R$ has full row rank, $G^{-1}$ stays bounded as $\varepsilon\downarrow0$, so the correction vanishes and $\mathcal L_{\mathrm{MMSE}}\to1-b/D$. The shape condition $BV-1\le D$ alone does not determine the limit. At $V=2,B=3,D=5$, changing only the signal directions gives limits $0.75$, $0.70$ and $0.60$. Dependent rows can leave a nonzero correction. See the [same-size examples for both losses](logdet-snr.md#rank-gain-and-divergence).

> **Lean** · [`StableSSL.Covariance.mmse_limit`](../../lean/StableSSL/Woodbury.lean) proves the full-row-rank limit. With shrinkage, [`StableSSL.Covariance.noise_posDef`](../../lean/StableSSL/Covariance.lean) proves that $\alpha_{\mathrm{LW}}\mu_W>0$ keeps the noise positive definite even at zero jitter. If $\mu_W=0$, full shrinkage alone cannot do this.

At $B = 32, V = 8, D = 256$ ($BV - 1 = 255 < D$), unshrunk MMSE is numerically close to the limiting constant $225/256 = 0.878906$. In the [small-batch text comparison](../../benchmarks/experiments/text-scratch-b32-singularity/summary.md) with LN, recall was 0.98% without shrinkage and 65.72% with cluster shrinkage.

### Row-Space Shrunk Woodbury (`solver="auto" | "dense" | "row"`)

When $V B - 1 \le D$ and `ema_w_decay == 0`, the entire cluster Ledoit–Wolf shrinkage statistic and Pillai-trace solve can be evaluated in row space with **zero $D \times D$ matrices**. Using cached orthonormal Helmert contrast bases $Q_V \in \mathbb{R}^{V \times (V-1)}$ and $Q_B \in \mathbb{R}^{B \times (B-1)}$, form $U_W \in \mathbb{R}^{B(V-1) \times D}$ ($\Sigma_W = U_W^\top U_W$) and $U_B \in \mathbb{R}^{(B-1) \times D}$ ($S_B = U_B^\top U_B$). By Frobenius Gram invariance, $\|\Sigma_W\|_F^2 = \|U_W U_W^\top\|_F^2$ without forming $\Sigma_W$. Writing $\beta = \alpha_{\mathrm{LW}}\mu_W + \varepsilon$ and stacking $R = [\sqrt{1 - \alpha_{\mathrm{LW}}}\, U_W;\, U_B]$ with Gram matrix $G = R R^\top$ (reducing to the $(B-1)\times(B-1)$ Gram matrix $U_B U_B^\top$ when $\alpha_{\mathrm{LW}} = 1$), the exact shrunk loss is

$$\mathcal{L}_{\mathrm{MMSE\text{-}LW}} = 1 - \frac{B - 1}{D} + \frac{\beta}{D}\,\mathrm{tr}\!\big((G + \beta I)^{-1}_{BB}\big).$$

> **Lean** · [`StableSSL.Covariance.shrunk_woodbury_gram`, `StableSSL.Covariance.shrunk_woodbury_trace`, `StableSSL.Covariance.shrunk_woodbury_full_shrink`](../../lean/StableSSL/Woodbury.lean) prove exact identity with dense $\widetilde{\Sigma}_W, \widetilde{\Sigma}_T$ for $0 \le \alpha_{\mathrm{LW}} \le 1$ and $\beta > 0$ (reusing `gram_frobSq` and `mmse_woodbury`).

- **Dispatch, fallback warning & H100/CPU measurements (`#78`, `#79`):** `solver="auto"` dispatches automatically to Row-Space Shrunk Woodbury whenever `ema_w_decay == 0` and $(V B - 1) \le D/2$ (or $\le D$ for `shrink=False`). When `solver="auto"` falls back to dense $O(D^3)$ Cholesky at $D \ge 1024$ and `warn_dense_fallback=True` (default), it emits a once-per-instance `RuntimeWarning` on rank 0 naming the exact fallback reason (`ema_w_decay > 0`, $(V B - 1) > D/2$, $(V B - 1) > D$, or DDP gather bandwidth). On 1× NVIDIA H100 80GB (`repeats=20`, tested up to $V B - 1 \le 511$), Row-Space Woodbury runs in **`2.00–3.20 ms` across $D = 256\text{–}8192$**, achieving **`3.8×–5.4×`** speedup at $D = 4096$ and **`13.7×–16.4×`** at $D = 8192$ (`2.10–2.52 ms` vs. `32.6–34.5 ms` dense `fp64`), while adding at most `~0.38 ms` under `auto` at H100 $D = 256\text{–}512$ (and winning `1.1×–391×` on CPU across $D = 256\text{–}4096$). Pass `solver="dense"` or `solver="row"` to override. Dense IEEE `fp32` (TF32 disabled) was **refuted** (`#79`): it is slower than `fp64` on H100 for $D \ge 2048$ (`0.92×` at `2048`, `0.70×` at `4096`, `0.44×` at `8192`) and diverges by up to `28.4%` in unshrunk gradients at $\kappa = 10^7$ with `0` Cholesky retries. See [`frontier-v2/summary.md`](../../benchmarks/experiments/frontier-v2/summary.md).

### Multi-GPU / DDP Synchronization (`sync_dist=True`)

Both `MMSELWLoss(sync_dist=True, process_group=None)` and `LogDetSNRLoss(sync_dist=True, process_group=None)` support exact cross-rank covariance and cluster Ledoit–Wolf synchronization when `torch.distributed` is initialized with `world_size > 1` (if uninitialized or `world_size == 1`, `sync_dist=True` falls back cleanly to single-process execution; passing a `process_group` to which the current rank does not belong raises `ValueError`).

- **Contract:** All $V$ views of each object reside on the same rank; local batches may be unequal ($B_r \ge 1$, global $B_{\text{glob}} = \sum_r B_r \ge 2$); every rank evaluates the same global loss with equal weight under standard DDP (`1/W` parameter gradient averaging). First-order autograd only — calling `backward` with `create_graph=True` raises `RuntimeError` explicitly when `sync_dist=True` is active.
- **Per-step metadata check + zero backward collectives:** Each synchronized step first exchanges a tiny 5-int metadata tensor `(ndim, V, B_r, D, shrink)` via `all_gather_into_tensor` (with one host `.tolist()` read) so invalid local inputs or mismatched `(V, D, shrink)` raise simultaneously on every rank without stranding peers. Both non-Woodbury paths also broadcast a detached `D`-element reference view from group rank 0 to shift views before any mean reduction, preserving exact `S_B = 0` on constant nonzero inputs across ranks and SIMD widths. Data collectives use custom forward-only `autograd.Function` wrappers around `dist.all_reduce(..., op=SUM)` and `dist.all_gather_into_tensor`, whose backward scales local gradients by `W` without a second network collective (canceled by DDP's `1/W` average, exact even for unequal $B_r$, and avoiding deprecated `torch.distributed.nn.functional` APIs).
- **Communication paths:**
  1. *Unshrunk Woodbury (`MMSELWLoss(shrink=False)` with $V B_{\text{glob}} - 1 \le D$):* casts local views to `float64` and gathers global `(V, B_glob, D)` views directly into `_unshrunk_mmse_woodbury` (for unequal local batches, padded to `W * V * max(B_r) * D` elements during transfer, `V * B_glob * D` retained).
  2. *Hybrid (`MMSELWLoss`, all non-Woodbury $B_{\text{glob}}$):* one fused forward-only SUM `all_reduce` of packed upper-triangle $\sum E_b^\top E_b$ plus detached $\sum \|W_b\|_F^2$ ($D(D+1)/2 + 1$ `fp64` scalars) and one `all_gather` of centroids $\bar{z}$ ($B_{\text{glob}} D$ retained `fp64` scalars; padded to $W \max_r B_r D$ during transfer for unequal $B_r$), preserving the exact single-Cholesky `_NoiseFraction` path (and $T$-only `chol_retry_count` semantics) for both $B_{\text{glob}} \le D$ and $B_{\text{glob}} > D$.
  3. *Packed Chan (`LogDetSNRLoss`, all shapes):* one fused forward-only SUM `all_reduce` of packed $\sum E_b^\top E_b$, packed locally centered $M_r$, and detached $\sum \|W_b\|_F^2$ ($D(D+1) + 1$ `fp64` scalars) plus fixed-size `all_gather` of shifted rank means $\mu_r$ ($W D$ `fp64` scalars, no padding), forming $S_B = \frac{1}{B_{\text{glob}}}(\sum_r M_r + \sum_r B_r (\mu_r - \bar{z})(\mu_r - \bar{z})^\top)$ (PSD up to rounding).
- **Verification scope:** Multi-rank numerical parity (including unequal $B_r$, $B_r = 1$, constant nonzero collapse, ill-conditioned `B_glob > D`, subgroups via `process_group`, `inference_mode()` followed by training, Woodbury, and `DistributedDataParallel` parameter gradients) is `[Tested]` on CPU Gloo in [`tests/test_distributed_covariance.py`](../../tests/test_distributed_covariance.py); multi-GPU NCCL throughput and training quality remain `[Extrapolated]`.

### What We Changed vs. Original Formulations (Hyperparameters Removed)
- Replaced additive invariance + covariance penalties (`VICReg` / `Barlow Twins` / `CorInfoMax`) with a **single bounded, globally scale-invariant Pillai-trace SNR ratio** — **removing balance weight `λ`**.
- Added **analytical object-clustered Ledoit–Wolf shrinkage** on $\Sigma_W$ — replacing a tuned statistical ridge while retaining numerical Cholesky safeguards.
- **Closely related concurrent work — Fisher Contrastive Learning (FCL, Wu et al., [arXiv:2610.40162](https://arxiv.org/abs/2610.40162)):** minimizes $-\log\mathrm{tr}((\Sigma_W + \lambda_{\mathrm{F}} I_d)^{-1}\Sigma_B)$ (a negative-log Hotelling–Lawley trace with a grid-searched ridge $\lambda_{\mathrm{F}} > 0$, whose scale depends on $\lambda_{\mathrm{F}}$; note also for two views FCL divides within-scatter by $2B$, so $\Sigma_W^{\text{repo}} = 2\Sigma_W^{\text{FCL}}$). `MMSE-LW` instead uses the bounded Pillai trace in $(0, 1]$ with analytical cluster shrinkage on $\Sigma_W$ and no ridge grid search.

---

## 3. Mechanistic & Layer-by-Layer Behavior

### Normalization on pretrained text
In the [warm sweep](../../benchmarks/experiments/text-paramfree-sweep/summary.md) with 128 objects and eight views, MMSE-LW scored 73.83% with BN and 73.24% with LN. The half-range SIGReg comparison gave 61.33% and 37.89%. This single seed cannot establish normalization invariance.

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

### Text retrieval across styles
For warm LN, 99.41% of technical descriptions retrieved the matching plain description at layer four and 98.05% at layer eight. The final layer reached 100%. This [text-only readout](../../benchmarks/reference/text_runs.csv) can exploit common phrases.

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Warm text** | B=128, D=256 | 73.83% BN / 73.24% LN | Neither run clipped gradients. |
| **Scratch text** | LN, B=32, D=256 | 65.72% | The [unshrunk comparison](../../benchmarks/experiments/text-scratch-b32-singularity/summary.md) reached 0.98%. |
| **Balanced Images (`ImageNette`, `BN`)** | `ViT-S/8`, `400 ep`, `D=256` | `89.02%` L2 · `89.50%` MLP · `85.35% → 86.80%` val-sel k-NN (`88.19%` hindsight) | Ahead at ep 100 (`+2.5 pp`) & `L3/L6`; trails `SIGReg` `-2.00 pp` at ep 400; `8.36 s/ep` (matches `SIGReg` `8.46 s/ep`). |
| **Long-Tail Images (`Galaxy10`, `BN`)** | `ViT-S/8`, `400 ep`, `B=256` | **`79.48%`** L2 (`80.27 / 78.69`) · `77.04%` Macro-F1 · **`73.79%`** raw k-NN (`74.63%` $C_w$) | `0/2` pre-LN spikes, `0/2` drawdowns `> 10 pp` on 50-ep telemetry (`maxDD ≤ 1.07 pp`), `0.45%` clip; within `~1 pp` L2 of `Spherical log-SWD`. |
| **Vision `LayerNorm` & Small Batch (`ImageNette`)** | `LN B=256` (`400 ep`) / `LN B=32` (`seed 42, 200 ep, lr=3.5e-4`) | **`85.56%`** legacy L2 / **`86.37%`** raw k-NN (`B=256`, seeds 42/43; `87.91%` ext `last4` on seeds 91/92) · **`86.11%`** L2 / **`87.13%`** raw k-NN (`B=32`, `0.00%` clip) | Clear #1 under `B=32` and vs. uncentered `LN` baselines (`+2.5 pp` vs `SIGReg`, `+5.0 pp` vs `CC-PR`, `+14.1 pp` vs uncentered `Shared Gauss`; **`+36.33 pp`** over unshrunk MMSE at `B=32`); at 400 ep `B=256` `LN`, centered `Shared Gaussianization` (`88.93%`) now leads `MMSE-LW LN` (`87.91%`, after trailing at ep 100). |
| **Time Series (`LN`, mixed)** | `ViT-XS`, `D=64, B=256, V=3`, 5k steps, seeds `42/43` | UCR **`91.11 / 90.16%`** (real `86.74 / 87.05%`) · In-range Freq MAE **`5.81 / 4.63 Hz`** · Dev-selected spikes **`78.31 / 75.21`** (mean `57.93 / 57.28`; fixed `C=1` `max-abs` `76.73 / 75.75`) | Top UCR group (alongside `InfoNCE`, `Log-Det SNR`, `CC-PR`; gains over raw linear `88.01%` uncertain) & lowest 2-seed mean in-range frequency MAE (vs `random_init` `14.16 / 13.52 Hz`, `catch22` `26.52 Hz`); `+20.38 / +17.94 pp` spike lift via dev-selected `max-abs` + `C=10` (`+18.80 / +18.47 pp` at fixed `C=1`; `16.4%` 6-arm clip). |

---

## 5. Known Failure Modes & Limitations

1. **`O(D³)` Cholesky scaling & hardware/batch limits:**
   - **Measured on 1× NVIDIA H100 80GB HBM3 (`torch 2.10.0+cu128`, `git_sha=b036d33`, `sync_dist=False`, `mmse_timing.py` `[Tested]`; JSONs in [`benchmarks/reference/mmse_h100_timing/`](../../benchmarks/reference/mmse_h100_timing/), superseding an earlier unamortized `39 ms/step` single-step pilot):** With `B=128, V=2` (256 images, 30 repeats; isolated `bf16` backbone fwd+bwd `103.3 ms` for `ViT-B/16` and `288.2 ms` for `ViT-L/16`), single-Cholesky `MMSE-LW` runs in **`1.90 ms`** at $D=256$ (`1.8%` / `0.7%` of backbone, `1.13×` vs two-Cholesky), **`2.20 ms`** at $D=512$ (`2.1%` / `0.8%`, `1.22×`), **`2.93 ms`** at $D=1024$ (`2.8%` / `1.0%`, `1.55×`), **`4.96 ms`** at $D=2048$ (`4.8%` / `1.7%`, `2.14×`), **`11.74 ms`** at $D=4096$ (`11.4%` / `4.1%`, `3.04×`), and **`34.70 ms`** at $D=8192$ (10 repeats; `5.30×` vs `184.03 ms` two-Cholesky). At `B=256, V=4` (30 repeats), times are `1.69 ms` ($D=64$), `1.87 ms` ($D=256$), `2.30 ms` ($D=512$), `2.96 ms` ($D=1024$), `5.43 ms` ($D=2048$), and `13.50 ms` ($D=4096$).
   - **Where wide $D$ still hurts:** Consumer GPUs with `1/64` `fp64` throughput (e.g. RTX 4090) become compute-bound much earlier (`[Extrapolated]`), and statistically the rank floor $1 - (B-1)/D$ requires scaling global batch size $B_{\text{glob}}$ with $D$ (e.g. via `sync_dist=True` in DDP). Live 400-ep `ViT-S/8` wall-clock at $D=256$ (`8.36 s/ep`) matched `SIGReg` (`8.46 s/ep`).
2. **Late image plateau & pre-LN patch spikes:** Plateaus from `L9 → L12` on 400-epoch balanced `BN` images (`-2.00 pp` behind `SIGReg`) and develops `>3×` pre-LN patch-norm tails (`4–159 / 3,925` images on `ImageNette` `BN`; `0/2` on `Galaxy10` `BN` and `ImageNette` `LN B=256`).
3. **Late `alpha_lw` saturation on images:** Shrinkage climbs toward `~1.0` by mid-to-late training on `ImageNette`, turning $\widetilde{\Sigma}_W$ nearly isotropic. However, `#73` (`H8c`, 200 ep, 2 seeds) showed that preventing this saturation via scale-equivariant `ema_w_decay=0.95` or clamping `max_alpha_lw=0.5` actually **lowered** `L12` (`encoder_H`) linear probe (`84.55%` / `84.22%` vs. standard `85.34%`, `−0.79` / `−1.12 pp`), even while `ema_w_decay=0.95` improved intermediate layers (`L3/L6/L9`) and `L12` k-NN (`86.82%` vs. `86.62%`). Keep default `ema_w_decay=0.0, max_alpha_lw=1.0` unless explicitly probing intermediate layers.
4. **Lexical overlap.** Even an untrained small encoder averaged 85.50% for technical-to-plain retrieval over two seeds. Include a lexical control.
5. **Time-series negative slices:** Strong in-range sine-frequency regression does not generalize to all regression/noise tasks — `MMSE-LW` trailed `InfoNCE` on raw trend slope (`0.6245 / 0.6367` vs. `0.5815 / 0.5930`), rose to `73.70 / 87.69 Hz` on `>170 Hz` frequency extrapolation (worse than `catch22` by `+7.06 / +21.05 Hz`), and scored `54.51 / 60.39%` on 0 dB Gaussian-noise sine detection (below `random_init` `61.57 / 63.14%`).
6. **Untested regimes:** Long-horizon (`10k+`) text, wide $D \ge 1024$, and `BN` / `B ≤ 32` / `D > 64` time series remain `[Extrapolated]`.

---

## Nested MMSE-LW & EMA Shrinkage Variants

- **`NestedMMSELWLoss` (`build_loss("nested_mmse_lw")`):** Applies the prefix Cholesky identity — for any SPD matrix $T = L L^\top$, the leading $d_k \times d_k$ principal submatrix satisfies $T_{1:d_k,1:d_k} = L_{1:d_k,1:d_k} L_{1:d_k,1:d_k}^\top$ — so all prefix Pillai-trace objectives $1 - \|L_{1:d_k,1:d_k}^{-1} C_{:,1:d_k}^\top\|_F^2 / (B d_k)$ are computed from **one** differentiable `fp64` Cholesky factorization (`+0.70%` step-time overhead on `ViT-S/8`). Per-block standardized cluster shrinkage (`T_{\mathrm{blk}}`) preserves exact independent per-block scale invariance and block-orthogonal symmetry while breaking cross-block rotations.
  - **Lean 4:** [`StableSSL.NestedMMSE`](../../lean/StableSSL/NestedMMSE.lean) (`cholesky_prefix_block`, `cholesky_prefix_solve`, `cholesky_prefix_pillai`, `nested_block_orth_invariant`, `nested_cross_block_breaks`; zero `sorry`, standard axioms only).
  - **Empirical boundary (`#71`, `#72`, 100 ep `ViT-S/8` `ImageNette`, 2 seeds):** Native coordinate slicing (`head_Z[:32]` `83.40%` lin / `82.88%` k-NN vs. raw unordered `B0[:32]` `56.65%` / `81.40%`) matches post-hoc PCA (`B4_pca_Z` `83.49%` lin) while trailing k-NN (`83.72%`) and full `encoder_H` (`−0.88 pp`). Pairing with `BlockTriangularMLP` genuinely transfers prefix ordering into raw `encoder_H[:64]` (`+2.47 pp` over random 64-coord subsets), but still trails post-hoc `B4_pca_H` (`84.73%` vs. `85.20%` lin; `83.08%` vs. `85.06%` k-NN) and full `H[:384]` (`−1.35 pp`). Use when zero-projection coordinate slicing is needed at inference; otherwise use standard `MMSE-LW` + post-hoc PCA.
- **`MMSELWLoss(ema_w_decay, max_alpha_lw)`:** Scale-equivariant shape-normalized EMA of $\Sigma_W$ (`ema_w_decay > 0`, updating post-forward with finite-step factor $r_{\mathrm{ema}}(t)$) and optional `max_alpha_lw < 1.0` clamp. Not recommended as default (`#73` refuted on `L12` linear probe at 200 ep; see [experiment archive](../../benchmarks/experiments/unified-p1a-nested-ema/summary.md)).
- **`RandBlockMMSELWLoss` (`build_loss("randblock_mmse_lw")`, `[Experimental]`):** Applies per-step random orthogonal mixing (Rademacher signs, normalized Walsh–Hadamard transform, random permutation) and averages exact cluster-shrunk `MMSE-LW` across $G = D / d_g$ disjoint blocks (`lean/StableSSL/RandBlock.lean`). **Empirical boundary (`#81`, refuted as a general replacement):** substantially worse than exact full-width `MMSELWLoss` on from-scratch `B = 32` text (`-6.45` to `-33.01 pp` novel R@1), reduces global backbone and projector `RankMe` in both modalities, and is slower than exact Row-Space Woodbury `MMSE-LW` on H100 (`3.6–4.5 ms` vs. `2.0–3.2 ms`), though `d_g = 32` showed a narrow two-seed linear-probe gain on 100-ep `ImageNette` `B = 32` (`+1.08 pp` `last4`, `+1.32 pp` `L12`; probe hit `C = 0.1` lower bound). For wide-$D$ efficiency, prefer exact `MMSELWLoss(solver="auto")`. See [`frontier-v2/summary.md`](../../benchmarks/experiments/frontier-v2/summary.md).

---

## 6. Quick Usage

```python
import torch
from losses import MMSELWLoss

views = torch.randn(4, 64, 256, requires_grad=True)    # (V, B, D); auto Row-Space Woodbury for wide D (V*B-1 <= D/2)
criterion = MMSELWLoss()                               # zero tunable weights (solver="auto", sync_dist=True for DDP)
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
  - Use the degeneracy checks in section 2 before dividing by `delta_sq`.
  - Use `torch.linalg.cholesky_ex` with a `10×` relative jitter retry ladder (`chol_floor_rel = 1e-12`, up to 8 retries) on $\widetilde{\Sigma}_T$ only. Keep the closed-form backward in `_NoiseFraction` (un-squared centroid factor $U = T^{-1} C^\top$ for $\partial L/\partial N$; avoid explicit $T^{-1}$, `cholesky_inverse`, and `I - F` / `grad_n - T^{-1}` subtractions).
  - Keep `shrink=True` in real training (`shrink=False` uses the reduced-row Helmert Woodbury branch when `B * V - 1 <= D` for singularity ablations only).
- **Minimal regression check:** Verify finite loss/grad at `B=32, V=8, D=256` (`shrink=True`), global scale invariance `loss(c * views) == loss(views)` for `c = 10.0`, and `loss ∈ (0, 1]` with `chol_retry_count == 0`.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `mu_w`, `alpha_lw`, `chol_retry_count`.
  - *External diagnostics to compute in trainer:* backbone/projector `RankMe` & `PR_c`, intermediate-layer dev probes, and pre-LN (`norm=False`) ViT patch-norm `max/p50`.
- **Conditional symptom → action triage:**
  - `chol_retry_count > 0` repeatedly → check for NaN/Inf inputs, extreme projector norm collapse (`mu_w -> 0`), or accidental `shrink=False` *(note: for `MMSE-LW`, retries reflect factoring $\widetilde{\Sigma}_T$ only, whereas `Log-Det SNR` factors both $\widetilde{\Sigma}_W$ and $\widetilde{\Sigma}_T$)*.
  - `D >= 1024` step-time bottleneck (especially on consumer GPUs) or small $B_{\text{glob}} \ll D$ → enable `sync_dist=True` across DDP ranks if $B_{\text{glob}}$ is the bottleneck, or switch to `CCPRLoss` / a sliced loss (`O(D)`).
  - Late-epoch balanced-image plateau vs. early lead → compare against `SharedGaussianizationLoss` or `SIGRegLoss` (`BN`, large batch).

</details>
