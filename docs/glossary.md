# Glossary & Benchmark Definitions

The [time-series pilot](../benchmarks/timeseries/README.md) uses `T` for patches per series. Temporal spread uses those patches as the sample axis within each series.

Shared definitions for metrics, probes, notation, and evaluation setups referenced across [`README.md`](../README.md), [`SKILL.md`](../SKILL.md), and [`docs/losses/`](losses/).

## Notation
- **`V, B, D`**: Number of augmented views per example (`V >= 2`), distinct objects per batch (`B >= 2`), and projector output width (`D`).
- **`M` vs. `K`**: `M` = number of random 1D projection slices; `K` = number of quadrature knots (for symmetric Epps–Pulley on `[-3, 3]`, `17` nonnegative knots on `[0, 3]` are algebraically equivalent to a `33`-knot symmetric grid).
- **`BN` / `LN`**: Normalization layer inside the **hidden layers** of the MLP projector (`BatchNorm1d` vs. `LayerNorm`). The final linear output of the projector has no normalization layer.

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
