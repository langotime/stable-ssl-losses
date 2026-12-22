# Glossary & Benchmark Definitions

Shared definitions for metrics, probes, notation, and evaluation setups referenced across [`README.md`](../README.md), [`SKILL.md`](../SKILL.md), and [`docs/losses/`](losses/).

## Notation
- **`V, B, D`**: Number of augmented views per example (`V >= 2`), distinct objects per batch (`B >= 2`), and projector output width (`D`).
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

## Representation & Gradient Diagnostics
- **`RankMe`**: Effective rank $\exp(-\sum_i p_i \log p_i)$ of the singular-value spectrum of centered/uncentered embeddings (Garrido et al., ICML 2023). Note backbone widths: `384` for `ViT-S/8` (`1536` for `last4`), `256` for default projectors.
- **`PR_c` (Centered Participation Ratio)**: $(\sum_i \lambda_i)^2 / \sum_i \lambda_i^2$ of eigenvalues $\lambda_i$ of the centered feature covariance matrix. Measures linear spectral spread (`1` = rank-1 collapse, `D` = isotropic).
- **`BB` / `proj`**: Backbone encoder features vs. MLP projector output features.
- **`tan_r` (`tan_grad_ratio`)**: Ratio of tangential regularizer gradient norm to tangential invariance gradient norm at the projector output: $\|g_{\text{reg}}^{\perp}\|_2 / \|g_{\text{inv}}^{\perp}\|_2$. Undefined for single-term losses (`MMSE-LW`, `Log-Det SNR`, `Shared Gaussianization`) that have no unique alignment-vs-spread split.
- **`reg_rad_frac` / `per_sample_rad_frac` / `global_rad_frac`**:
  - Unless stated otherwise, radial fractions in `tests/test_losses.py` and covariance-SNR diagnostics use the **squared-norm** convention $\|P_{\text{rad}}(g)\|_2^2 / \|g\|_2^2$ (for global scale: $\langle Z, g\rangle^2 / (\|Z\|_2^2 \|g\|_2^2)$).
  - Historical Wristband radial-takeover diagnostics (`99.2%–99.9%`) used the **L2-norm** ratio $\|g_{\text{reg}}^{\parallel}\|_2 / \|g_{\text{reg}}\|_2$.
- **`S_inv = 1 + ρ c` (Layer-12 Invariance Descent Indicator)**: At backbone Layer 12, let $\rho = \|g_{\text{reg}}\|_2 / \|g_{\text{inv}}\|_2$ and $c = \cos(g_{\text{reg}}, g_{\text{inv}})$. The directional derivative of invariance loss along the combined gradient $g_{\text{inv}} + g_{\text{reg}}$ is proportional to $S_{\text{inv}} = 1 + \rho c$: positive means combined updates locally decrease invariance loss; negative (`S_inv < 0`) means regularizer conflict locally *increases* invariance loss.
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
