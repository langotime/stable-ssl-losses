# Glossary & Benchmark Definitions

[Tested] In [time-series P0](../benchmarks/timeseries/results/summary.md), the sample axis is the batch of windows. The fixed readout averages visible, non-CLS patch tokens at the last encoder layer. A mixture effect subtracts a pure-regime score from a mixed score within a training seed. Differences of these effects compare objectives on the same evaluation groups.

The [time-series pilot](../benchmarks/timeseries/README.md) uses `T` for patches per series. Temporal spread uses those patches as the sample axis within each series.

Shared definitions for metrics, probes, notation, and evaluation setups referenced across [`README.md`](../README.md), [`SKILL.md`](../SKILL.md), and [`docs/losses/`](losses/).

## Notation
- **[`d, H, D` in a projector](projectors.md)** — encoder width, hidden width and output width. A head with widths `d → H → H → D` has three linear layers. A predictor estimates a target from an input representation and may coexist with the projector.
- **`V, B, D`**: Number of augmented views per example (`V >= 2`), distinct objects per batch (`B >= 2`), and projector output width (`D >= 1`, or `D >= 2` for Angular Log-MMD). Use positive slice counts, finite positive temperatures and log floors, and finite nonnegative exponents. These are caller assumptions unless explicitly checked.
- **`M` vs. `K`**: `M` = number of random 1D projection slices; `K` = number of quadrature knots (for symmetric Epps–Pulley on `[-3, 3]`, `17` nonnegative knots on `[0, 3]` are algebraically equivalent to a `33`-knot symmetric grid).
- **`BN` / `LN`**: Normalization layer inside the **hidden layers** of the MLP projector (`BatchNorm1d` vs. `LayerNorm`). The final linear output of the projector has no normalization layer.

## Spherical log coupling

CC-PR, Angular Log-MMD, Spherical log-SIGReg and Spherical log-SWD normalize each row to $u=x/\max(\|x\|,\delta)$ with $\delta=10^{-6}$. This puts it in the closed unit ball. Positive per-row rescaling preserves the result when both norms are at least $\delta$, with the same random directions and fixed hyperparameters. Below the threshold, doubling a row of norm $\delta/4$ doubles its normalized length from $1/4$ to $1/2$.

> **Lean** · [`StableSSL.LogCoupling.normalized`, `StableSSL.LogCoupling.rescale`](../lean/StableSSL/LogCoupling.lean).

Let $A=\max(I,\epsilon)$ for [positive coherence](losses/cc-pr.md#2-exact-mathematics--symmetry) $I\in[0,1]$ and $0<\epsilon\le1$ (default $10^{-6}$). For $V\ge2$, $p\ge0$, additive floor $f>0$ and nonnegative per-view penalty $R_v$,

$$L=-\log A+\frac pV\sum_v\log(R_v+f)\ \ge\ p\log f.$$

CC-PR uses $M_2$ and its configured floor. Angular Log-MMD and log-SIGReg clamp the raw per-view estimate at zero. Log-SWD uses a squared cost directly. These three use $f=$ `log_eps` (default $0.01$). Increasing coherence can only reduce the loss or leave it unchanged. Increasing a penalty or its floor can only raise it or leave it unchanged.

> **Lean** · [`StableSSL.LogCoupling.mono`, `StableSSL.LogCoupling.lower_bound`, `StableSSL.LogCoupling.ccpr_bound`](../lean/StableSSL/LogCoupling.lean) and [`StableSSL.Angular.loss_floor`](../lean/StableSSL/Angular.lean).

Along a differentiable path with fixed $p,f$ the post-clamp inputs have effective weights

$$dL=-\frac{dA}{A}+\frac{p}{V}\sum_v\frac{dR_v}{R_v+f}.$$

Thus the floor caps each penalty weight at $p/(Vf)$. Clipping instead gives zero derivative strictly below the threshold. At equality the classical derivative may fail to exist.

> **Lean** · [`StableSSL.LogCoupling.derivative`, `StableSSL.LogCoupling.clipped`](../lean/StableSSL/LogCoupling.lean).

### Normalization and pair gradients

For $r=\|x\|>\delta$ and an input perturbation $h$, normalization has derivative

$$du=\frac h r-\frac{x(x^\top h)}{r^3}.$$

It vanishes along $h=x$. For $r<\delta$ the map is linear with derivative $h/\delta$. At the threshold the rules differ for perturbations with $x^\top h\ne0$. The scalar clamp itself has no classical derivative at equality.

**[Tested]** On CPU with PyTorch 2.15.0, scalar `clamp_min` and `clamp(min=...)` passed zero gradient at exact equality in both float32 and float64. For `F.normalize` at $(10^{-6},0)$ with that same floor, the first output's radial derivative was $10^6$. These are observed backward conventions. Check the installed version before relying on equality behavior.

For a pair $s_{ij}=u_i^\top u_j$, $ds_{ij}=du_i^\top u_j+u_i^\top du_j$. The differential of coherence is half the average of these differentials over exactly the same ordered non-self pairs. At coincident unit directions both tangent contributions vanish. Thus identical above-floor embeddings can be stationary for objectives built from smooth pair similarities, including CC-PR and InfoNCE, even when a lower loss is attainable.

> **Lean** · [`StableSSL.LogCoupling.clamp_kink`, `StableSSL.LogCoupling.normalize_slope`, `StableSSL.LogCoupling.short_slope`, `StableSSL.LogCoupling.radial`, `StableSSL.dot_slope`, `StableSSL.coherence_slope`, `StableSSL.LogCoupling.aligned`](../lean/StableSSL/Gradients.lean) give directional derivatives along scalar paths.

### Near-zero and collapse behavior

Losses in this repository behave very differently as embeddings shrink toward $Z = 0$ (or collapse to a constant vector $c$):

- **Epps–Pulley (`SIGReg`, `Shared Gaussianization`, `Spherical log-SIGReg`):** The first derivative of the test vanishes when all its inputs are zero and along centered dispersion from a constant. For [Shared Gaussianization](losses/shared-gaussianization.md#diagnosing-view-disagreement-and-collapse) the inputs are projections of randomly rescaled centroids. Among these three losses, [Euclidean `SIGReg`](losses/sigreg.md#near-zero-collapse-basin) alone adds an MSE alignment term whose curvature can dominate the test along a given direction.
- **Sliced Wasserstein (`SWD²`, `VISReg`, `Spherical log-SWD`):** On $a \ge 0$, $\mathrm{SWD}^2(a X)$ is an exact quadratic with strictly negative linear slope at $a = 0^+$ whenever any slice is non-constant. This $O(1)$ linear outward pull beats quadratic MSE invariance for any $\lambda > 0$ ([`spherical-log-swd.md`](losses/spherical-log-swd.md#near-zero-escape-vs-sigreg)); in `VISReg`, `scale` flattens strictly below $\delta = 10^{-6}$ while `stop_grad(σ)` amplifies `shape` by $1/\max(s, \delta)$ ([`visreg.md`](losses/visreg.md)).
- **Wristband radial CDF vs. `Angular Log-MMD`:** The radial map $t = F_{\chi^2_D}(\|z\|^2)$ has Jacobian $\propto r^{D-1} e^{-r^2/2}$, which takes over on the $\sqrt{D}$ shell ($O(1)$ vs. angular $O(1/\sqrt{D})$) yet vanishes to numerical zero well before $r = 0$ (requiring auxiliary radial penalties). `Angular Log-MMD` drops the radial branch so it is scale-invariant above $\delta = 10^{-6}$, while clamping `raw < 0` to $0$ in a neighborhood of $Z = 0$ ([`angular-log-mmd.md`](losses/angular-log-mmd.md#radial-wristband-jacobian-on-and-off-the-shell)).
- **Spherical (`CC-PR`, `InfoNCE`) and Covariance-SNR (`MMSE-LW`, `Log-Det SNR`):** Scale-invariant above their numerical floors (preventing Euclidean zero-norm drift), though identical above-floor unit directions remain stationary for smooth pair-dot losses (`LogCoupling.aligned`) and identical centroids give zero first-order slope for covariance ratios (see [stationarity and saturation](losses/mmse-lw.md#what-shrinkage-cannot-fix)).

> **Lean** · [`StableSSL.SIGReg.zero_slope`, `StableSSL.SIGReg.const_dispersion_slope`, `StableSSL.SIGReg.plugin_second_deriv`, `StableSSL.SIGReg.zero_local_min`](../lean/StableSSL/Gradients.lean), [`StableSSL.SWD.sliced_quad`, `StableSSL.SWD.right_slope_zero`, `StableSSL.SWD.no_zero_local_min`](../lean/StableSSL/SWD.lean), [`StableSSL.VISReg.scale_flat`](../lean/StableSSL/VISReg.lean), [`StableSSL.Angular.zero_rows`](../lean/StableSSL/Angular.lean).

## Representation & Gradient Diagnostics
- **`RankMe`**: Effective rank $\exp(-\sum_i p_i \log p_i)$ of the singular-value spectrum of centered/uncentered embeddings (Garrido et al., ICML 2023). Note backbone widths: `384` for `ViT-S/8` (`1536` for `last4`), `256` for default projectors.
- **`PR_c` (Centered Participation Ratio)**: $(\sum_i \lambda_i)^2 / \sum_i \lambda_i^2$ of eigenvalues $\lambda_i$ of the centered feature covariance matrix. Measures linear spectral spread (`1` = rank-1 collapse, `D` = isotropic).
- **`BB` / `proj`** — Backbone features and projector outputs. Compare both on the same states. [Signed Gram distortion](projector-theory.md#1-does-agreement-survive-removing-the-heads) is $HH^\top-ZZ^\top$ for feature matrices centered across states separately before and after the head. A general head can increase some distances and decrease others. This matrix need not be positive semidefinite.
- **`tan_r` (`tan_grad_ratio`)**: Ratio of tangential regularizer gradient norm to tangential invariance gradient norm at the projector output, with [last-batch and seed aggregation for Angular text runs](losses/angular-log-mmd.md#what-the-historical-text-ratios-measured-tested) detailed separately. The batch ratio is $\|g_{\text{reg}}^{\perp}\|_2 / \|g_{\text{inv}}^{\perp}\|_2$. Undefined for single-term losses (`MMSE-LW`, `Log-Det SNR`, `Shared Gaussianization`) that have no unique alignment-vs-spread split.
- **`reg_rad_frac` / `per_sample_rad_frac` / `global_rad_frac`**:
  - Unless stated otherwise, radial fractions in `tests/test_losses.py` and covariance-SNR diagnostics use the **squared-norm** convention $\|P_{\text{rad}}(g)\|_2^2 / \|g\|_2^2$ (for global scale: $\langle Z, g\rangle^2 / (\|Z\|_2^2 \|g\|_2^2)$).
  - Historical Wristband radial-takeover diagnostics (`99.2%–99.9%`) used the **L2-norm** ratio $\|g_{\text{reg}}^{\parallel}\|_2 / \|g_{\text{reg}}\|_2$.
- **`S_inv` (invariance descent indicator)** — At the layer or parameter block being measured, let $g$ be the weighted invariance gradient and $h$ the sum of the other weighted gradients. For $g\ne0$, $S_{\mathrm{inv}}=1+g^\top h/\|g\|^2$, equivalently $1+\rho c$ when $h\ne0$, with $\rho=\|h\|/\|g\|$ and $c$ their cosine. The directional derivative of the weighted invariance term along $-(g+h)$ is $-\|g\|^2 S_{\mathrm{inv}}$. A positive score means first-order descent for this direction. Scores can change sign across the head. For an actual parameter step $\Delta\theta$, the first-order descent test is $g^\top\Delta\theta<0$. See [the derivation](projector-theory.md#which-gradients-reach-the-encoder) and [`agreement_sign` and `sign_flip`](../lean/StableSSL/Projectors/Losses.lean).
- **`norm=False` vs. `norm=True` (Pre-LN vs. Post-LN)**: Extracting ViT token representations **before** (`norm=False`, residual stream) vs. **after** (`norm=True`) the final `LayerNorm`. Post-LN rescales every token to near-constant norm and masks residual-stream outlier spikes.
- **`NSR`**: Monte Carlo gradient noise-to-signal ratio across independent random-slice redraws on a frozen batch.
- **Backbone directional uniformity**: Wang–Isola pairwise Gaussian uniformity $\log\mathbb{E}[e^{-2\|u_i - u_j\|^2}]$ on normalized backbone features (more negative = more uniform/dispersed).

## Readouts & Evaluation Metrics
- **`L2` probe vs. transformer depth**: We write **`L2` linear probe** (or `L2_last4`) for L2-regularized multinomial logistic regression on frozen features, and **Layer `L3` / `L4` / `L6` / `L8` / `L9` / `L12`** for transformer depth.
- **`last4`**: Concatenation of the `[CLS]` token outputs from the final four transformer blocks (`4 × 384 = 1536` dims on `ViT-S/8`).
- **`CLS+PM` / `PM`**: Concatenated `[CLS]` + mean-pooled patch tokens (`CLS+PM`) vs. mean-pooled patch tokens alone (`PM`).
- **`C_w` Whitening**: Train-fitted unsupervised whitening using the 2-crop augmentation-noise covariance $C_w = \frac{1}{2N}\sum_i (h_{i1} - h_{i2})(h_{i1} - h_{i2})^\top$ (with analytical Ledoit–Wolf shrinkage), applied to frozen features before cosine k-NN.
- **`z_std` / `mean_ctr`**: Per-channel z-score standardization / mean centering fitted on frozen training embeddings.
- **`R@10`**: Recall@10 retrieval accuracy (using CSLS / cosine similarity after fitting a linear cross-modal map on ~300–782 held-out alignment pairs with separate validation and test splits).
- **`Canonical` vs. `Multi-Style` Text Retrieval**: Cross-style retrieval across unseen paraphrasing registers (`canonical`) vs. retrieval including same-style lexical paraphrases (`multi-style`, where untrained encoders can beat short scratch runs due to lexical overlap).
- **`CF`**: Counterfactual accuracy (distinguishing minimal semantic edits) in evaluation tables; **characteristic function** in Epps–Pulley equations (written out whenever ambiguous).
- **`DiD` (Difference-in-Differences)**: Change in gap between two encoders when switching readouts or normalizations (e.g., `(Method A filtered − raw) − (Method B filtered − raw)`).
- **`random_init`**: Untrained randomly initialized encoder baseline evaluated with the exact same frozen readout.
- **Image Training Dip / Crash**: A mid-training drop of `> 10 pp` in online linear probe accuracy during 400-epoch `ViT-S/8` training.

## Evidence & Uncertainty Convention
- **`[Tested]`**: Directly benchmarked in our small/medium-scale runs (typically `2` training seeds, `3` for adapter comparisons; bootstrap CIs condition on the trained checkpoints). Treat `< 2 pp` gaps as unresolved.
- **`[Extrapolated]`**: Not directly tested in that regime here.
- **`[Paper result]`**: Reported by the original paper's authors.
- **`[Classical]`**: Classical statistical formulation predating modern SSL (e.g., Pillai 1955, Wilks 1932).
