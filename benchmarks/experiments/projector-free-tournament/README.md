# Projector-Free & `d_1`-Free 3-Modality SSL Tournament

This experiment evaluates the **eight** projector-free multi-view SSL objectives in [`losses/projector_free.py`](../../../losses/projector_free.py) (Round 1: `split_camr`, `split_soft_nsr`, `dual_spectral_camr`, `xfit_reliability`, `split_ai_camr`; Round 2 unified `d_1`-free follow-up: `kb_lmi`, `kb_ifr`, `kb_erhd`) directly on encoder backbones (`proj = nn.Identity()`) across **Vision**, **Text**, and **Time Series (`1D P0` + `12-lead ECG PTB-XL`)** — `153` GPU training runs total (`112` Round 1 + `41` Round 2) — with Lean 4 formal proofs in [`lean/StableSSL/ProjectorFree.lean`](../../../lean/StableSSL/ProjectorFree.lean) and [`lean/StableSSL/Unified.lean`](../../../lean/StableSSL/Unified.lean) (see [`summary.md`](summary.md) for complete results, paired 95% CIs, and adaptive-reuse disclosures).

## Scope & Protocol Parity

| Modality | Benchmark | Backbone / Head | Arms (2 seeds: `42, 43`) | Key Diagnostics |
|---|---|---|---|---|
| **Vision** | Balanced ImageNette (`400` ep, `B=256`, `V=4`) | `ViT-S/8` (`D=384`), `proj_norm="identity"` + live `MMSE-LW + BN-MLP` anchor | `mmse_lw_bn_mlp`, `mmse_lw_direct`, `split_camr_half`, `split_camr_quarter`, `split_camr_xview`, `dual_spectral_camr`, `xfit_rel_sg`, `xfit_rel_rank` | `last4` L2 linear probe, raw k-NN, `L12` PR & pre-LN patch-norm outliers (`pre_ln_outliers_test`), trajectory checkpoints `[10, 25, 50, 100, 200, 300, 400]` |
| **Text** | Public pinned `langotime/stable-ssl-losses-text` (`1,000` steps, `B=128`, `V=8`, `G=2`) | `BERT-base` warm-start (`D=768`), `has_projector=False` + live `MMSE-LW + BN-MLP` anchor | `mmse_lw_bn_mlp`, `mmse_lw_direct`, `split_camr_{half,quarter,xview}`, `split_soft_nsr_{half,quarter}`, `dual_spectral_camr`, `xfit_rel_{sg,rank}` | `val` screening first (reserve `--text-dataset-test` for finalized selection): pure-text retrieval, familiar vs novel anchor recall@10, geometry, clip rate |
| **Time Series — 1D P0 (Steps 0–3)** | Native `LeJEPA` on `LeNEPA` (`cafefdb`, `D=256`, `B=256`, `V=3`, `5,000` steps) | `ViT-XS` (`D=256`), `model.proj = nn.Identity()` after bit-identical P0 backbone init | **Step 1 (`Mixed`, 11 arms × 2 seeds = 22 runs):** `mmse_lw_direct`, `sigreg_direct`, `split_camr_{half,quarter,unsplit,xview}`, `split_soft_nsr_quarter`, `split_ai_camr_radii`, `dual_spectral_camr`, `xfit_rel_{sg,rank}`<br>**Step 2 (`dev`):** `dev`-split finalist selection (`test` features extracted at train time, scored only after Step 3)<br>**Step 3 (`Synthetic` + `Real`):** `5` finalists (`mmse_lw_direct`, `split_camr_half`, `split_soft_nsr_quarter`, `xfit_rel_sg`, `xfit_rel_rank`) × 2 regimes × 2 seeds (`20` runs), followed by final `test` bank replay & paired cluster bootstrap vs published P0 | All 34 P0 tasks (`L8` mean primary + separate `dev`-tuned `h1_inv`/`h2_free` block readout), paired cluster bootstrap vs `classic`, `random`, and all 10 published projector P0 losses, `Mixed vs Real` sign without a projector |
| **Time Series — 12-Lead Clinical ECG (`PTB-XL`)** | PTB-XL v1.0.3 (`125 Hz`, `L=1,248`, `15,023` train / `1,942` Fold 9 `val` / `1,904` Fold 10 `test`, 1 record/patient) | `ViT-1D-Small` (`D=384, L=8, H=6`), `projector="identity"` vs `ln_mlp` (`5,000` steps, `B=256`, `V=4`) | **Fold 9 `val` (8 arms × 2 seeds = 16 runs):** `split_camr_{half,quarter}`, `xfit_rel_{sg,rank}`, `dual_spectral_camr`, `mmse_lw_direct`, `mmse_lw_ln_mlp`, `shared_gauss_ln_mlp`<br>**Fold 10 `test` (4 Fold-9 finalists × 2 seeds = 8 retrained runs):** `split_camr_quarter`, `xfit_rel_rank`, `mmse_lw_direct`, `mmse_lw_ln_mlp` | Multi-label `Super-5`, `Diag-44`, `AFIB` L2 & cosine k-NN AUROC (`L2/L4/L6/L8`), `L6`/`L8` pre-LN `>3×` spikes, `voltage_only`/`FFT`/`random_init` controls, paired patient bootstrap |

## Formal Verification Summary (`lean/StableSSL/ProjectorFree.lean`)

All theorems build cleanly under `lake build` (`warningAsError = true`, `0 sorry`, standard Lean axioms `[propext, Classical.choice, Quot.sound]`):

1. **Direct matrix-level cross-view diversity bounds (no SVD abstraction):**
   - `xview_zero_dxd_frob_identity`: `‖C_Aᵀ C_B‖_F² = tr((C_A C_Aᵀ)(C_B C_Bᵀ))` directly on `Matrix (Fin B) (Fin D) ℝ`.
   - `xview_matrix_cauchy_schwarz_min` & `xviewMatrixCosDiv_bounds`: `(tr(C_Aᵀ C_B))² ≤ min(D, B - 1) · ‖C_Aᵀ C_B‖_F²` and `0 ≤ xviewMatrixCosDiv ≤ 2` proved directly via `StableSSL.Covariance.helmert_center`.
2. **Exact cross-view debiasing:**
   - `unbiased_cross_view_scalar_identity`: all-distinct-pairs cross-view variance equals `‖c‖² − (1 / (V(V − 1))) ∑ ‖e_v‖²`.
3. **Complete per-mode scalar partial derivatives in BOTH signal `s_k` and noise `ω_k`:**
   - `original_reliability_suppresses_weak_mode`: constructive counterexample (`s₂ = 1, ω₂ = 3`, derivative `+3/32 > 0`) proving unweighted reliability-share loss actively suppresses weak informative modes when a stronger mode is present.
   - `sg_reliability_hasDerivAt_s` / `sg_reliability_nonpos_s_deriv` / `sg_reliability_zero_nuis_grad`: proves `CrossFitReliabilityLoss(weighting="sg")` has `∂L/∂s_k ≤ 0` everywhere and exact zero noise gradient at `s_k = 0`.
   - `rank_reliability_hasDerivAt_s` / `rank_reliability_nonpos_s_deriv` / `rank_reliability_hasDerivAt_omega` / `rank_reliability_zero_nuis_grad`: proves `CrossFitReliabilityLoss(weighting="rank")` has `∂L/∂s_k ≤ 0` everywhere and noise derivative `2 s_k² / (s_k + ω_k)³ ≥ 0` vanishing quadratically in `s_k` at `s_k = 0` (note: these are per-mode scalar derivatives of the reliability term; full-objective dynamics also depend on the paired Diff-KB diversity term and `V=3` noise fallback).
4. **Rank-normalized nuclear bound:**
   - `rank_normalized_nuclear_bound`: validates the `min(d_inv, B - 1)` denominator in `SplitSoftNSRLoss`.

## Theoretical Motivation & Preliminary CPU Findings

1. **Why fixed coordinate splits (`d_1`) trade off against `d_1`-free objectives:**
   - Endogenous online `d_1(t)` schedules can create a positive feedback loop (nuisance noise inflating `d_1` or starving `h_1`), while `t = 0` ANOVA rank estimates can diverge from the converged semantic subspace.
   - Centroid-only diversity (`J_AMR`) on an unconstrained `h_2` block can reward residual augmentation noise when `V` is finite because `1/V` of within-view noise leaks into the centroid `c_b`.
   - Replacing centroid diversity with debiased cross-view smooth cosine (`split_camr_xview`, `diversity="xview_cos"`) removes within-view noise bias from `tr(C_AB)`, though raw unbounded coordinates lack Diff-KB outlier saturation.
2. **How `CrossFitReliabilityLoss` and `DualSpectralCAMRLoss` eliminate `d_1`:**
   - `CrossFitReliabilityLoss` estimates an orthonormal basis `U_A` from view-half `A` via its `B × B` Gram matrix and evaluates persistent signal `s_k` on view-half `B` (when `V_B = 1` as in `V = 3`, within-view noise `ω_k` falls back to all views). Both `weighting="sg"` and `weighting="rank"` remove the winner-take-all suppression proved in `original_reliability_suppresses_weak_mode`.
   - `DualSpectralCAMRLoss` constructs soft cross-fitted spectral gates on `0.5 * Q_Aᵀ (C_AB + C_BA) Q_A`. Note that selecting eigenvectors and positive-clipping eigenvalues on the same `A–B` cross-moment reduces rather than eliminates pure-noise gate bias (unlike `CrossFitReliabilityLoss`, which keeps near-zero `d_eff` on pure isotropic noise).
   - `SplitAICAMRLoss(pair_radii=True)` uses 1-homogeneous `SO(2)` pair radii to keep phase/frequency subspaces invariant under planar rotations, making it a targeted candidate for periodic time-series tasks.

---

## Reproducible Launch Commands

```bash
# 1. CPU verification & smoke tests (all 3 modalities)
pytest -q tests/
ruff check losses tests benchmarks
cd lean && lake build && cd ..
python -m benchmarks.vision.projector_free_runner --smoke --arms xfit_rel_sg --seeds 42 --output /tmp/pf_vis_smoke
python -m benchmarks.text.projector_free_runner --smoke --arms xfit_rel_sg --seeds 42 --output /tmp/pf_txt_smoke
PYTHONPATH=.:../lenepa-milets-2026 python -m benchmarks.timeseries.p0_projector_free --mode smoke

# 2. GPU tournament (Vision + Text val screen + Time-Series P0 Steps 1–3)
python -m benchmarks.vision.projector_free_runner --seeds 42 43 --output "$OUT/vision"
python -m benchmarks.text.projector_free_runner --text-dataset "$TEXT_DS" --seeds 42 43 --output "$OUT/text"
PYTHONPATH=.:../lenepa-milets-2026 python -m benchmarks.timeseries.p0_projector_free --mode step1 --train "$P0_TRAIN" --tasks "$P0_TASKS" --out "$OUT/timeseries"
# Leak-free dev selection of Step 3 finalists (do NOT select on final test split):
PYTHONPATH=.:../lenepa-milets-2026 python -m benchmarks.timeseries.p0_projector_free --mode step2 --eval-split dev --tasks "$P0_TASKS" --controls "$P0_CONTROLS" --out "$OUT/timeseries"
# Step 3 Synthetic + Real on 5 dev-selected finalists, then final test bank replay:
PYTHONPATH=.:../lenepa-milets-2026 python -m benchmarks.timeseries.p0_projector_free --mode step3 --train "$P0_TRAIN" --tasks "$P0_TASKS" --out "$OUT/timeseries" --arms mmse_lw_direct split_camr_half split_soft_nsr_quarter xfit_rel_sg xfit_rel_rank
PYTHONPATH=.:../lenepa-milets-2026 python -m benchmarks.timeseries.p0_projector_free --mode step2 --eval-split final --tasks "$P0_TASKS" --controls "$P0_CONTROLS" --published-results "$P0_PUBLISHED_RESULTS" --out "$OUT/timeseries"

# 3. 12-Lead Clinical ECG (PTB-XL Fold 9 val, then one-time Fold 10 test unlock):
PYTHONPATH=.:../lenepa-milets-2026 python -m benchmarks.ecg.train_and_eval --ptbxl-dir "$PTBXL_DIR" --output "$OUT/ecg_val" --arms split_camr_half split_camr_quarter xfit_rel_sg xfit_rel_rank dual_spectral_camr mmse_lw_direct mmse_lw_ln_mlp shared_gauss_ln_mlp --seed 42 --steps 5000 --eval-split val --device cuda
PYTHONPATH=.:../lenepa-milets-2026 python -m benchmarks.ecg.train_and_eval --ptbxl-dir "$PTBXL_DIR" --output "$OUT/ecg_test" --arms split_camr_quarter xfit_rel_rank mmse_lw_direct mmse_lw_ln_mlp --seed 42 --steps 5000 --eval-split test --device cuda
```
