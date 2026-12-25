# Track B: Future-Exclusive Within-Trajectory Predictive Pillai SNR (`Pred-Pillai-LW`) on 1D Time-Series Forecasting (BOOM)

> **Provenance:** `[Our formulation]` / `[Tested]` · Parent plan [`#83`](https://github.com/langotime/stable-ssl-losses/issues/83) · Hypotheses [`#86`](https://github.com/langotime/stable-ssl-losses/issues/86) (`H11a`: **`inconclusive`**), [`#87`](https://github.com/langotime/stable-ssl-losses/issues/87) (`H11b`: **`inconclusive`**), [`#88`](https://github.com/langotime/stable-ssl-losses/issues/88) (`H11c`: **`inconclusive`**) · Code commit `f049350` · Formal Lean 4 proofs: [`lean/StableSSL/PredPillai.lean`](../../../lean/StableSSL/PredPillai.lean) · Reusable PyTorch module: [`losses/predictive.py`](../../../losses/predictive.py) · Sanitized metrics: [`boom_metrics.json`](boom_metrics.json).

## Goal and Main Outcomes

Multi-view invariance SSL encoders (`0 / 60` fixed final-layer probes in the P0 1D time-series benchmark) failed to beat last-value persistence on 64-step BOOM telemetry forecasting. We tested whether replacing multi-view invariance with a strictly non-overlapping future-block predictive objective — **Context-Normalized Within-Trajectory Predictive Pillai SNR (`Pred-Pillai-LW`)**, measuring Ledoit–Wolf shrunk prediction-error covariance $\widetilde{\Sigma}_{\mathrm{pred}}$ against **within-trajectory** future target covariance $S_{\mathrm{within\text{-}traj}}$ across $M = 4$ spread non-overlapping `(512 ctx, 64 fut)` windows per trajectory — enables frozen `ViT-XS` `L8`-mean features with a `boom.dev`-selected residual-from-last (`y - x_last`) Ridge readout to beat last-value persistence, `pred_between_live`, and `random_init`.

1. **Primary BOOM 64-step residual-from-last endpoint (`H11a`, `H11b`, `H11c` — all three `inconclusive`, substantive negative result against persistence):**
   - On `boom.dev`, **all 64 archived residual-readout configurations** — across every learned model (`pred_pillai_live`, `pred_pillai_live_cluster`, `pred_between_live`, `pred_pillai_ema`, `pred_mse_ema`, `multiview_mmse_lw`, `random_init` on `L8` Ridge/Huber/asinh-Ridge, `dev`-selected pooling, and predictive-arm `aux_pred_head`) as well as the classical residual baselines (`raw_residual_ridge`, `raw_residual_asinh_ridge`, `catch22_residual_ridge`) — selected **`alpha = inf` (exact zero residual correction = last-value persistence)**, yielding `mean_log_mae_ratio = 0.00000`, `median_win_mae = 0.5621`, and `query_mean_mae = 13.1315` (`lwo_query_mean_mae = 5.0316`) identically on `boom.test` on both seeds (`81, 82`).
   - Because `alpha = inf` makes every selected residual predictor identical to persistence, all primary paired contrasts (`H11a`, `H11b`, `H11c`) tie identically at **`0.00000 [0.00000, 0.00000]`**. No improvement over persistence was demonstrated (`H11b`), and the primary readout could not discriminate between representations (`H11a`, `H11c`). Note also a protocol confound: finite-alpha Ridge retains an unpenalized intercept, so even `alpha = 1e5` does not shrink the global intercept to zero on `boom.dev`.
2. **Pre-GPU unit verification, training-pool diagnostics & diagnostic anomalies (full disclosure):**
   - **All 6 pre-GPU CPU negative controls passed in `pytest`** (static trajectory ID $\mathcal{L} = 1.0, \nabla = 0$; i.i.d. white noise population `0.500` and finite-batch `~0.542`; before- and after-normalization permutations $\ge 0.5$; strict receptive-field separation; smooth predictable AR($\rho$) dynamics $\ll 0.5$ with spread sampling; heavy-tailed Student-$t$ stability).
   - **Final training-pool diagnostic batch (64 trajectories drawn from the 900-trajectory / 213-query leakage-screened training pool; `61` shape-correlation excluded, `3` flat excluded — NOT a held-out validation split):**
     - `pred_pillai_live` reached `diag_loss_real = 0.3385 / 0.3393` vs. `perm_before_norm = 0.7220 / 0.7240`, `perm_after_norm = 0.6987 / 0.7112`, and half-batch `persist_only_pred = 0.6856 / 0.6914` (`H_RankMe = 67.5 / 70.2`, `h_ctx_pr_c = 11.0 / 11.1` of `256`; `Y_RankMe = 51.3 / 49.9`).
     - **Important counter-evidence on the shared diagnostic:** `diag_loss_real` evaluates the *within-trajectory* criterion on every arm, and `pred_between_live` actually scored lower on it (`0.2935 / 0.2673`) than `pred_pillai_live` (`0.3385 / 0.3393`).
     - **Shrinkage saturation:** `diag_alpha_lw_iid` and `diag_alpha_lw_cluster` stayed interior during most of training (`0.69–0.88` and `0.72–0.95` across steps `250–3750` on s81), but **saturated at `1.0000` by step 5,000** on all three live arms on s81 (`0.772 / 0.782` for `pred_pillai_live` and `0.911 / 0.944` for `pred_between_live` on s82). At $\alpha_{\mathrm{LW}} = 1.0$, $\widetilde{\Sigma}_{\mathrm{pred}} = \mu_{\mathrm{pred}} I$ discards off-diagonal error covariance.
     - **Broken cubic future-summary diagnostic on seed 82:** `fut_summary_poly3_r2_on_y` exploded numerically to `-17,953` through `-50,381` across all four seed-82 predictive arms (unclipped degree-3 polynomial extrapolation on heavy-tailed future summaries in a 32-trajectory split), rendering that check unusable on seed 82. Negative `ctx_only_poly3_r2_on_y` (`-0.110 / -0.209`) shows only that the 32-trajectory cubic probe failed to generalize, not "zero shortcut."
     - **Variance ratio caveat:** `pred_pillai_live` showed higher `var_within / var_between` (`2.02× / 2.17×`) than `pred_between_live` (`1.29× / 0.73×`) and `multiview_mmse_lw` (`0.69× / 0.96×`), but `random_init` (`2.23× / 2.91×`) and `pred_mse_ema` (`2.03× / 2.16×`) are as high or higher — so that ratio alone does not prove learned dynamics (which instead separates from `random_init` / EMA via `Y_RankMe` and `diag_loss_real`).
3. **Exploratory secondary forecasting readouts and negative static-transfer trade-off:**
   - **BOOM `L8_direct_ridge` (secondary finite-alpha direct forecast — all models worse than trivial `context_mean` `+0.935` and all hitting the upper finite grid boundary `alpha = 1e5`):** Every learned direct probe (`+1.218` to `+1.298`) trails both persistence (`0.000`) and `context_mean` (`+0.935`). Within this "less bad" secondary tier, `pred_pillai_live` beat `random_init` on both seeds (`-0.0535 [-0.0776, -0.0314]` s81; `-0.0641 [-0.0852, -0.0423]` s82), beat `multiview_mmse_lw` on query-mean MAE on both seeds (`-0.0300` / `-0.0328`) while crossing zero on s81 LogR (`-0.0225 [-0.0432, +0.0007]`, s82 `-0.0270 [-0.0425, -0.0110]`), and trailed `pred_between_live` (`+1.2429`) and `pred_pillai_live_cluster` (`+1.2175`, s81 sensitivity) on s81 (`+1.2448`).
   - **Synthetic forecasting (`CauKer` direct MAE, point estimates without CIs or trivial baseline):** `pred_pillai_live` ranked #1 of all arms on both seeds (`0.9300 / 0.9327`), ahead of `pred_pillai_ema` (`0.9427 / 0.9465`), `pred_mse_ema` (`0.9493 / 0.9482`), `pred_between_live` (`0.9558 / 0.9564`), `random_init` (`0.9686 / 0.9687`), and `multiview_mmse_lw` (`1.0272 / 1.0257`).
   - **Substantial degradation on non-forecasting transfer tasks:** Relative to `multiview_mmse_lw`, `pred_pillai_live` lost heavily on both seeds on `UCR` 12-set accuracy (`82.99% / 83.46%` vs. `89.70% / 90.74%`, also below `random_init` `91.55% / 89.21%`), `sine_frequency_hz` MAE (`14.92 / 14.38 Hz` vs. `7.90 / 8.22 Hz`), and `rare_event` Macro-F1 (`53.99% / 51.25%` vs. `64.15% / 65.62%`, also slightly below `random_init` `54.39% / 54.31%`).

## What the Findings Mean

1. **Switching the SSL objective from multi-view invariance to `Pred-Pillai-LW` did NOT break the BOOM 64-step persistence barrier under a frozen global linear readout:** Every residual readout — including `raw_residual_ridge` and `catch22_residual_ridge` — fell back to `alpha = inf` (exact persistence) on `boom.dev`. Whether the bottleneck is cross-query unpredictability under log-MAE-ratio, the unpenalized Ridge intercept, or the lack of a query-adaptive/nonlinear forecasting decoder remains a hypothesis for future work.
2. **Clear transfer trade-off:** `Pred-Pillai-LW` should remain in its separate `PREDICTIVE_LOSS_REGISTRY` as an experimental predictive objective rather than replacing `MMSE-LW` for general 1D TS tasks (`UCR`, frequency, rare events), where multi-view `MMSE-LW` remains substantially stronger.

## Key Limitations

- **Frozen global linear/Huber readouts only:** Evaluated strictly via frozen `ViT-XS` probes (not end-to-end finetuned or per-series adaptive decoders), with finite-alpha Ridge retaining an unpenalized intercept and all direct Ridge probes hitting the upper finite grid boundary `alpha = 1e5`.
- **Single-architecture, 2-seed scope (`ViT-XS`, 5,000 steps):** `pred_pillai_live_cluster` was run on seed 81 only as an exploratory sensitivity arm; its `-0.0273` direct-BOOM LogR reduction vs. `pred_pillai_live` occurs despite both arms reaching `alpha_lw = 1.0` by step 5,000 (reflecting earlier-step shrinkage differences or seed variance).
- **Diagnostic caveats:** `final_diag` is measured on a fresh 64-trajectory batch from the training pool (`persist_only_pred` on half-batch 32 trajectories; before-norm permutation uses a `1e-6` std floor vs. `1e-12` in sampling), `fut_summary_poly3_r2_on_y` is numerically broken on seed 82, and `CauKer` lacks bootstrap CIs and a persistence baseline.

---

## Results Tables (`s81` / `s82`)

### Classical Baselines (BOOM `test`, 64 queries)

| Baseline | `best_alpha` | Mean Log MAE Ratio vs. Persist | Median Window MAE | Query-Mean MAE | Leave-Worst-Query-Out MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `persistence` (last value) | — | `0.00000` | `0.5621` | `13.1315` | `5.0316` |
| `raw_residual_ridge` | `inf` | `0.00000` | `0.5621` | `13.1315` | `5.0316` |
| `raw_residual_asinh_ridge` | `inf` | `0.00000` | `0.5621` | `13.1315` | `5.0316` |
| `catch22_residual_ridge` | `inf` | `0.00000` | `0.5621` | `13.1315` | `5.0316` |
| `context_mean` | — | `+0.93495` | `0.6770` | `13.2136` | `5.1140` |
| `raw_direct_ridge` *(boundary)* | `1e5` | `+1.24610` | `0.9132` | `13.4569` | `5.3555` |
| `catch22_direct_ridge` *(boundary)* | `1e5` | `+1.26125` | `0.9226` | `13.4753` | `5.3739` |

### Learned Models: BOOM Forecasting, Transfer Tasks & Training-Pool Diagnostics (`s81` / `s82`)

All learned arms selected `best_alpha = "inf"` (`0.00000`, `median_win_mae = 0.5621`) on `L8_residual_ridge`, `L8_residual_asinh_ridge`, `L8_residual_huber`, and `dev_selected_pool_residual_ridge` (and all predictive arms also selected `"inf"` on `aux_pred_head_residual_ridge`). All `L8_direct_ridge` arms hit the upper finite grid boundary `alpha = 1e5` and scored worse than `context_mean` (`+0.935`).

| Arm | `L8` Residual LogR (Primary) | `L8` Direct LogR (`α=1e5`, Secondary) | `L8` Direct Med MAE | `CauKer` MAE ↓ | `Sine` Freq MAE (Hz) ↓ | `Rare` Event F1 ↑ | `UCR` 12-set Acc ↑ | Train-Pool `Pillai` Real / `permBef` / `persistOnly` (`α_iid`) | `H_RM` / `Y_RM` | `var_within / var_between` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pred_pillai_live` | `0.000 / 0.000` | `+1.2448 / +1.2333` | `0.9295 / 0.9279` | **`0.9300 / 0.9327`** | `14.92 / 14.38` | `53.99% / 51.25%` | `82.99% / 83.46%` | `0.3385 / 0.7220 / 0.6856 (1.00)` (s81)<br>`0.3393 / 0.7240 / 0.6914 (0.77)` (s82) | `67.5 / 51.3`<br>`70.2 / 49.9` | `2.02×`<br>`2.17×` |
| `pred_pillai_live_cluster` *(s81)* | `0.000` | `+1.2175` | `0.9254` | `0.9347` | `14.53` | `52.61%` | `82.69%` | `0.3575 / 0.7183 / 0.6797 (1.00)` | `68.0 / 51.2` | `2.09×` |
| `pred_between_live` | `0.000 / 0.000` | `+1.2429 / +1.2456` | `0.9330 / 0.9397` | `0.9558 / 0.9564` | `10.83 / 9.27` | `58.99% / 58.18%` | `85.26% / 83.88%` | `0.2935 / 0.8067 / 0.7741 (1.00)`<br>`0.2673 / 0.7997 / 0.7746 (0.91)` | `74.1 / 47.1`<br>`75.3 / 47.6` | `1.29×`<br>`0.73×` |
| `pred_pillai_ema` | `0.000 / 0.000` | `+1.2679 / +1.2434` | `0.9340 / 0.9021` | `0.9427 / 0.9465` | `16.64 / 17.16` | `55.04% / 52.65%` | `84.87% / 86.88%` | `0.5833 / 0.7395 / 0.7166 (0.10)`<br>`0.5843 / 0.7431 / 0.7469 (0.15)` | `118.4 / 25.2`<br>`116.0 / 25.8` | `1.80×`<br>`1.83×` |
| `pred_mse_ema` | `0.000 / 0.000` | `+1.2534 / +1.2723` | `0.9049 / 0.9561` | `0.9493 / 0.9482` | `19.58 / 21.14` | `50.73% / 49.93%` | `86.20% / 85.49%` | `0.6145 / 0.7418 / 0.7030 (0.02)`<br>`0.6471 / 0.7392 / 0.7376 (0.04)` | `117.6 / 26.0`<br>`107.7 / 22.0` | `2.03×`<br>`2.16×` |
| `multiview_mmse_lw` | `0.000 / 0.000` | `+1.2673 / +1.2603` | `0.9486 / 0.9454` | `1.0272 / 1.0257` | **`7.90 / 8.22`** | **`64.15% / 65.62%`** | `89.70% / 90.74%` | `0.7376 / 0.7656 / 0.8108 (0.01)`<br>`0.7257 / 0.7879 / 0.7623 (0.01)` | `49.9 / 43.6`<br>`53.1 / 45.5` | `0.69×`<br>`0.96×` |
| `random_init` | `0.000 / 0.000` | `+1.2982 / +1.2974` | `0.9391 / 0.9372` | `0.9686 / 0.9687` | `23.89 / 22.00` | `54.39% / 54.31%` | **`91.55%`** / `89.21%` | `0.6981 / 0.7286 / 0.7518 (0.002)`<br>`0.6956 / 0.7094 / 0.7774 (0.002)` | `14.0 / 17.2`<br>`12.7 / 16.2` | `2.23×`<br>`2.91×` |

### Query-Clustered Paired Bootstrap 95% CIs (64 BOOM queries, 2,000 resamples; `< 0` favors A)

| Contrast (`A − B`) | Seed | Primary `L8` Residual LogR | Secondary `L8` Direct LogR (`α=1e5`) | Secondary `L8` Direct Query-Mean MAE |
| :--- | :---: | :---: | :---: | :---: |
| **`pred_pillai_live − pred_between_live` (`H11a`)** | `s81` / `s82` | `0.00000 [0.00000, 0.00000]` (both) | `+0.0019 [-0.0278, +0.0406]` / `-0.0124 [-0.0272, +0.0020]` | `-0.0059 [-0.0265, +0.0177]` / **`-0.0171 [-0.0318, -0.0030]`** |
| **`pred_pillai_live − persistence` (`H11b`)** | `s81` / `s82` | `0.00000 [0.00000, 0.00000]` (both) | — | — |
| **`pred_pillai_live − random_init` (`H11c`)** | `s81` / `s82` | `0.00000 [0.00000, 0.00000]` (both) | **`-0.0535 [-0.0776, -0.0314]`** / **`-0.0641 [-0.0852, -0.0423]`** | **`-0.0520 [-0.0745, -0.0309]`** / **`-0.0599 [-0.0803, -0.0386]`** |
| `pred_pillai_live − multiview_mmse_lw` | `s81` / `s82` | `0.00000 [0.00000, 0.00000]` (both) | `-0.0225 [-0.0432, +0.0007]` / **`-0.0270 [-0.0425, -0.0110]`** | **`-0.0300 [-0.0486, -0.0114]`** / **`-0.0328 [-0.0485, -0.0179]`** |
| `pred_pillai_live − pred_mse_ema` | `s81` / `s82` | `0.00000 [0.00000, 0.00000]` (both) | `-0.0086 [-0.0312, +0.0132]` / **`-0.0390 [-0.0706, -0.0104]`** | `-0.0053 [-0.0234, +0.0131]` / **`-0.0285 [-0.0547, -0.0025]`** |
| `pred_pillai_live_cluster − pred_pillai_live` | `s81` | `0.00000 [0.00000, 0.00000]` | **`-0.0273 [-0.0577, -0.0040]`** | **`-0.0181 [-0.0335, -0.0052]`** |

---

## Final Verdicts (Reviewed 3/3 by Independent Post-Run Panel)

- **Panel provenance (3/3 unanimous):** `Codex Astra High` (`gpt-6.3-astra`, high, read-only CLI), `Claude Opus High` (`claude-opus-5-6`, high, read-only CLI), `agy Neon High` (`Gemini Neon (High)`, independent native subagent).
- **[`#86`](https://github.com/langotime/stable-ssl-losses/issues/86) (`H11a` — `pred_pillai_live` vs. `pred_between_live`, BOOM residual-from-last Ridge):** **`inconclusive`** (non-discriminating primary endpoint) — `boom.dev` selection chose exact zero correction (`alpha = inf`) for every residual readout, so all primary test contrasts tied identically at `0.00000 [0.00000, 0.00000]`.
- **[`#87`](https://github.com/langotime/stable-ssl-losses/issues/87) (`H11b` — `pred_pillai_live` vs. persistence, BOOM residual-from-last Ridge):** **`inconclusive`** (substantively negative: no improvement over persistence was demonstrated) — `boom.dev` rejected every finite correction across all models and raw baselines, yielding exact `0.00000 [0.00000, 0.00000]` on `boom.test`. Formal verdict remains `inconclusive` to strictly honor the pre-registered CI rule (`< 0` supported, `> 0` refuted, else inconclusive) rather than relabeling post hoc.
- **[`#88`](https://github.com/langotime/stable-ssl-losses/issues/88) (`H11c` — `pred_pillai_live` vs. `random_init`, BOOM residual-from-last Ridge):** **`inconclusive`** (non-discriminating primary endpoint) — exact `0.00000 [0.00000, 0.00000]` tie at `alpha = inf` on the primary readout; secondary `L8_direct_ridge` (`-0.0535` / `-0.0641`, both CIs `< 0`, though still worse than `context_mean`) and `CauKer` point estimates favor `pred_pillai_live`, while `UCR` and `rare_event` favor `random_init`.
