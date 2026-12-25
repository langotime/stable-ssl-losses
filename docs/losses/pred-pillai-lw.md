# `Pred-Pillai-LW`: Within-Trajectory Predictive Pillai SNR

> **Provenance:** `[Our formulation]` / `[Tested]` · Module: [`losses/predictive.py`](../../losses/predictive.py) (`PredPillaiLWLoss`, `build_predictive_loss`, `PREDICTIVE_LOSS_REGISTRY` — kept separate from the 1-arg multi-view `LOSS_REGISTRY`) · Formal Lean 4 proofs: [`lean/StableSSL/PredPillai.lean`](../../lean/StableSSL/PredPillai.lean) · Benchmark archive: [`benchmarks/experiments/pred-pillai-boom/summary.md`](../../benchmarks/experiments/pred-pillai-boom/summary.md) (Issues [`#83`](https://github.com/langotime/stable-ssl-losses/issues/83), [`#86`–`#88`](https://github.com/langotime/stable-ssl-losses/issues/86)).

**Experimental status:** `Pred-Pillai-LW` is an exploratory predictive objective for sequential / 1D time-series pretraining — **not** a replacement for multi-view [`MMSE-LW`](mmse-lw.md). On 64-step BOOM telemetry forecasting (`ViT-XS`, 2 seeds), frozen global linear/Huber residual-from-last probes selected `alpha = inf` (exact persistence) across all models and raw baselines (`#86`–`#88` all `inconclusive`; no improvement over persistence was demonstrated), while `Pred-Pillai-LW` degraded `UCR` classification, `sine_frequency_hz`, and `rare_event` transfer relative to multi-view `MMSE-LW` (and led point estimates on synthetic `CauKer` forecasting).

---

## 1. Formulation & Contrast with Multi-View `MMSE-LW`

Given $N_T$ trajectories and $M \ge 2$ strictly non-overlapping `(context, future)` pairs per trajectory (with context $x_{\le t}$ and future block $x_{t+1:t+H}$ separated so the target receptive field never overlaps context), let $\hat{y}_{i,m} \in \mathbb{R}^D$ be the predicted future representation and $y_{i,m} \in \mathbb{R}^D$ be the target future representation, forming tensors of shape `(M, N_T, D)`.

Let $e_{i,m} = \hat{y}_{i,m} - y_{i,m}$ be the prediction residuals and $\bar{y}_i = \frac{1}{M}\sum_{m=1}^M y_{i,m}$ be the per-trajectory target mean. With sample uncentered residual second moment $S_{\mathrm{pred}} = \frac{1}{M N_T}\sum_{i,m} e_{i,m} e_{i,m}^\top$, Ledoit–Wolf shrunk residual covariance $\widetilde{\Sigma}_{\mathrm{pred}} = (1 - \alpha_{\mathrm{LW}}) S_{\mathrm{pred}} + \alpha_{\mathrm{LW}} \mu_{\mathrm{pred}} I_D$ (detached $\alpha_{\mathrm{LW}}$, differentiable $\mu_{\mathrm{pred}} = \mathrm{tr}(S_{\mathrm{pred}})/D$), and unbiased within-trajectory target covariance

$$
S_{\mathrm{within}} = \frac{1}{N_T (M - 1)} \sum_{i=1}^{N_T} \sum_{m=1}^{M} (y_{i,m} - \bar{y}_i)(y_{i,m} - \bar{y}_i)^\top,
$$

the objective is the bounded Pillai trace noise fraction:

$$
\mathcal{L}_{\mathrm{Pred\text{-}Pillai}} = \frac{1}{D} \mathrm{tr}\!\Big((\widetilde{\Sigma}_{\mathrm{pred}} + S_{\mathrm{within}})^{-1} \widetilde{\Sigma}_{\mathrm{pred}}\Big) \in (0, 1].
$$

- **Why within-trajectory variance?** Replacing global covariance with $S_{\mathrm{within}}$ removes trajectory-static identity ($y_{i,m} \equiv c_i \implies S_{\mathrm{within}} = 0 \implies \mathcal{L} = 1.0$, zero reward for static ID shortcuts) while avoiding the killed increment-SNR collapse mode ($\Delta z = z_{t+\Delta} - z_t$).
- **Why live target (`detach_target=False`) by default?** Differentiating through $y_{i,m}$ provides an anti-collapse spread gradient via $S_{\mathrm{within}}$ (optional `detach_target=True` supports EMA-target comparators).
- **Shrinkage modes:** `shrink_mode="iid"` (default, i.i.d. Ledoit–Wolf 2004 on uncentered residuals) and `shrink_mode="cluster"` (trajectory-clustered LW across $N_T$ trajectories). Both $\alpha_{\mathrm{LW}}$ estimates are logged.
- **Target covariance modes:** `target_cov_mode="within"` (default, divisor $N_T(M-1)$) and `target_cov_mode="between"` (ablation comparator using trajectory means $\bar{y}_i - \bar{y}$, divisor $N_T - 1$, $N_T \ge 2$).

---

## 2. Exact Mathematics & Lean 4 Proofs

Machine-checked over the reals in [`lean/StableSSL/PredPillai.lean`](../../lean/StableSSL/PredPillai.lean) (zero `sorry`, zero project axioms):

- **Boundedness & rank floor (`pred_pillai_bounds`, `pred_pillai_rank_floor`, `pillai_factor_div`):** For $\widetilde{\Sigma}_{\mathrm{pred}} \succ 0$ and $S_{\mathrm{within}} \succeq 0$, $\mathcal{L} \in (0, 1]$ with rank-limited floor $\mathcal{L} \ge 1 - \mathrm{rank}(S_{\mathrm{within}})/D$.
- **Static trajectory ceiling (`static_trajectory_ceiling`):** If $y_{i,m} \equiv c_i$ is constant within each trajectory, $S_{\mathrm{within}} = 0$ and $\mathcal{L} = 1.0$ (exact ceiling).
- **Proportional noise law (`proportional_noise_value`, `white_noise_half`, `permuted_ge_half`):** When $\widetilde{\Sigma}_{\mathrm{pred}} = c \, S_{\mathrm{within}}$ ($c > 0$), $\mathcal{L} = c / (1 + c)$. Independent zero-mean white noise ($c = 1$) gives population baseline $\mathcal{L} = 1/2$ (not `1.0`; finite-batch Jensen/MP shift raises `(N_T=64, M=4, D=64)` to `~0.542`), and permuted/mismatched targets ($c \ge 1$) satisfy $\mathcal{L} \ge 1/2$.
- **Smooth predictable dynamics (`smooth_ar_population`, `smooth_ar_strict_decreasing`):** For well-separated pairs with predictability $|\rho| \in (0, 1)$ ($c = 1 - \rho^2$), $\mathcal{L} = (1 - \rho^2)/(2 - \rho^2) < 1/2$, strictly decreasing in $\rho^2$.
- **Finite-$M$ caution (`alternating_target_counterexample`):** Subtracting the within-trajectory mean across *consecutive* strongly autocorrelated windows attenuates $S_{\mathrm{within}}$ (for consecutive AR(1) steps at $M = 4$, $\lim_{\rho \to 1^-} \mathcal{L} = 6/(M+7) > 0.5$); **sample the $M$ non-overlapping windows spread across the full trajectory** rather than contiguously. Conversely, anti-correlated alternating targets at $M = 2$ can inflate $S_{\mathrm{within}}$ to $2\Sigma$ and give $\mathcal{L} = 1/3$ even for a zero predictor.
- **Joint orthogonal + scale invariance (`pred_pillai_orth_scale_invariant`):** Applying $y \mapsto s Q y$ and $\hat{y} \mapsto s Q \hat{y}$ ($s \ne 0$, $Q^\top Q = I_D$) leaves $\mathcal{L}$ invariant (under inactive numerical clamps).

---

## 3. Empirical Summary & Known Failure Modes `[Tested]`

Full 2-seed (`81, 82`) BOOM + transfer results live in [`benchmarks/experiments/pred-pillai-boom/summary.md`](../../benchmarks/experiments/pred-pillai-boom/summary.md):

- **BOOM 64-step forecasting (`#86`–`#88`):** Every residual-from-last readout (`L8` Ridge, Huber, asinh-Ridge, `dev`-selected pooling, predictive `aux_pred_head`) — including `raw_residual_ridge` and `catch22_residual_ridge` — selected `alpha = inf` (exact persistence) on `boom.dev`, giving `0.00000 [0.00000, 0.00000]` on `boom.test`. All `L8_direct_ridge` readouts hit the upper finite grid boundary `alpha = 1e5` and scored worse than trivial `context_mean` (`+0.935` vs. `+1.218` to `+1.298`).
- **Shrinkage saturation:** On BOOM live arms (`N_T = 64, M = 4, D = 64`), `alpha_lw_iid` stayed interior (`0.69–0.88`) across steps `250–3750` on seed 81 before saturating at `1.000` at step 5,000 (`0.772` on seed 82), reducing $\widetilde{\Sigma}_{\mathrm{pred}}$ to isotropic $\mu_{\mathrm{pred}} I_D$.
- **Forecasting vs. static transfer trade-off:** `pred_pillai_live` ranked #1 on synthetic `CauKer` direct MAE (`0.9300 / 0.9327` vs. `1.0272 / 1.0257` for `multiview_mmse_lw`, point estimates without CIs) and beat `random_init` on secondary BOOM direct Ridge, but dropped substantially on `UCR` 12-set accuracy (`82.99% / 83.46%` vs. `89.70% / 90.74%`), `sine_frequency_hz` (`14.92 / 14.38 Hz` vs. `7.90 / 8.22 Hz`), and `rare_event` Macro-F1 (`53.99% / 51.25%` vs. `64.15% / 65.62%`).

<details>
<summary><strong>Agent Implementation &amp; Debugging Notes</strong></summary>

1. **Precision & compiler policy:** `PredPillaiLWLoss` runs covariance estimation and Cholesky solves in **`fp64`** with **`@torch.compiler.disable`**, disables AMP autocast internally, and returns an `fp32` scalar.
2. **Separate registry:** Instantiate via `losses.build_predictive_loss("pred_pillai_lw", ...)` or `losses.PredPillaiLWLoss(...)` — do not pass `(y_hat, y_target)` to the 1-arg multi-view `build_loss`.
3. **Window geometry:** Always enforce non-overlapping raw indices between context and future windows ($\Delta t \ge L$) and spread the $M \ge 2$ windows across each trajectory to avoid finite-$M$ AR mean-subtraction attenuation.
4. **Diagnostics to log:** Always log `alpha_lw_iid`, `alpha_lw_cluster`, matched finite-batch permutation baselines (before and after context normalization), `H` and `Y` `RankMe`/`PR_c` separately, and avoid unclipped high-degree polynomial shortcut probes on heavy-tailed series.

</details>
