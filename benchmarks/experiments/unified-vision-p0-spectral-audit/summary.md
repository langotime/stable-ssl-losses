# Vision-P0 CPU Spectral Audit: Tikhonov-Damped ZCA Across Archived `ViT-S/8` Banks

**Scope & cost:** Zero GPU, zero PyTorch, zero new models. Audits train-fitted linear spectral transforms on **34 SHA-256-verified `fp32` `ViT-S/8` (`128×128`) embedding banks** from `langotime/stable-ssl-losses-embeddings` via [`benchmarks/vision/p0_spectral_audit.py`](../../vision/p0_spectral_audit.py) (unit tests in [`benchmarks/tests/test_vision_p0.py`](../../tests/test_vision_p0.py); raw JSON in [`vision_p0_metrics.json`](vision_p0_metrics.json)):

- **`imagenette-400ep`** (`N_train = 9,469`, `N_val = 3,925`, balanced 10-class, `400 ep`, `BN` projector): 7 arms × 2 seeds (`s42, s43`) = 14 runs (`mmse-lw`, `sigreg-l0p02`, `shared-gauss`, `infonce-t0p1`, `ccpr-0p01`, `sph-log-swd`, `random-init`).
- **`galaxy10-400ep`** (`N_train = 15,962`, `N_test = 1,774`, strongly imbalanced 10-class, minority class 4: `306` train / `28` test, `400 ep`, `BN` projector): 7 arms × 2 seeds (`s42, s43`) = 14 runs (`mmse-lw`, `sigreg-l0p02`, `shared-gauss`, `ccpr-0p01`, `sph-log-swd`, `visreg-111-l0p6`, `random-init`).
- **`imagenette-ln-and-small-batch`** (`N_train = 9,469`, `N_val = 3,925`, `LN` projector): 6 runs — `ln-b256-mmse-lw` and `ln-b256-sigreg-l0p02` (`400 ep`, `s42, s43`), plus `ln-b32-mmse-lw` and `ln-b32-ccpr-exact-b1` (`200 ep`, `s42` only).

**Protocol, split hygiene & provenance:** All means, scalers, Ledoit–Wolf shrinkages (`divisor = n`, exact `sklearn` parity), Tikhonov whiteners (`η ∈ {0.1, 0.3, 0.5, 0.7, 1.0}` as an exploratory sensitivity sweep around the text-P0 `η = 0.7` carry-over hypothesis), 2-crop `C_w` whiteners (applied with the **clean** `train` mean so clean embeddings stay zero-mean), `PCA-256` bases, `Procrustes` maps, and scale-invariant SVD-GCV `Ridge` models are fitted strictly on `train` rows. Cross-bank `split_name`, `ordered_samples_sha256`, labels, and row counts are verified identical fail-closed (for `imagenette-v2`, global train/val IDs are verified disjoint; for `galaxy10-decals`, IDs are split-relative `class_XX/{idx_in_split:05d}.png` from upstream Hugging Face `train`/`test` splits and verified unique within each split). Retrieval `R@1`/`R@10` uses `fp64` cosine similarity with expected uniform random tie-breaking (`tol = 1e-12`, `zero_norm = 0`, `max_tie_rate = 0.00433`, `alpha_at_boundary = 0` across all Part A/B Ridge fits). All 95% CIs below are conditional paired percentile bootstrap intervals over held-out evaluation examples for a fixed trained checkpoint (they do not capture training-seed variance; both seeds `s42` and `s43` are evaluated). *Resume note:* `imagenette-400ep` was checkpointed prior to relaxing the `galaxy10-decals` bare-ID check and resumed via `--resume` for `galaxy10-400ep` and `imagenette-ln-and-small-batch` (sum of suite elapsed times `2,239.05 s`; resumed run `total_elapsed_sec = 1,309.72 s`; `imagenette` retains the pre-edit `correspondence` key `train_eval_id_disjoint_verified: true` with identical underlying math).

---

## Executive Takeaways

1. **`[Tested]` Cosine nearest-centroid classification gains strongly on 30/30 trained runs (every conditional 95% CI strictly above zero for `LW-ZCA` and `η = 0.1–0.7`), with largest gains on `Galaxy10` (`+6` to `+21 pp`):**
   - `ImageNette` (`BN`): `η = 0.7` lifts nearest-centroid accuracy on `12/12` trained runs (`+1.35` to `+8.11 pp` across 2-seed arm means; `+1.22` to `+9.30 pp` per run — e.g., `mmse-lw 85.29% → 87.15%`, `sigreg 88.03% → 90.14%`, `ccpr 78.71% → 86.83%`); `LW-ZCA` is the highest centroid transform on `23/30` trained runs overall (`+1.45` to `+9.51 pp` on `ImageNette` arm means). `LN`/`B=32`: `6/6` trained runs gain (`+1.4` to `+3.5 pp` arm means / `+1.22` to `+3.92 pp` per run at `η = 0.7`).
   - `Galaxy10` (`BN`): `η = 0.7` lifts nearest-centroid accuracy by `+5.98` to `+17.76 pp` (`Macro-F1 +6.37` to `+17.44 pp`) and `LW-ZCA` by `+8.12` to `+21.40 pp` (`sigreg 54.73% → 76.13%`, `visreg 54.71% → 75.59%`, `mmse-lw 63.95% → 76.83%`), outperforming 2-crop `C_w` (`+1.24` to `+12.15 pp`).
   - `random-init` also gains `+9.29 pp` (`ImageNette`) and `+7.13 pp` (`Galaxy10`) at `η = 0.7` (`+22.47` / `+15.00 pp` at `LW-ZCA`), showing that centroid gains partly reflect generic spectral conditioning.
   - *Hypothesis:* In these full-train covariance regimes (`N/d ≈ 25–42`), regularized total-covariance whitening acts as an unsupervised regularized Mahalanobis-cosine reweighting that removes global nuisance variance beyond 2-crop augmentations; no `N/d` sweep was run on Part A to isolate a sample-ratio law, and `N/d` does not imply good conditioning (`PR_c ≈ 7.8` on `Galaxy10 sigreg`/`visreg`).

2. **`[Tested]` `20-NN` splits by dataset — slight negative on `ImageNette` (`BN` and stronger on `LN`/`B=32`), directional positive on imbalanced `Galaxy10` with wide minority-class CIs:**
   - `ImageNette` (`BN`): `LW-ZCA` lowers `20-NN` on `12/12` trained runs (`−0.47` to `−0.78 pp` arm means, e.g., `mmse-lw 86.97% → 86.19%`). Mild `η = 0.7` loses on `8/12` runs (`−0.21` to `−0.38 pp` arm means on `mmse-lw`/`sigreg`/`shared-gauss`/`sph-log-swd`) and improves `infonce` (`+0.33 pp`) and `ccpr` (`+0.37 pp`). Only 2-crop `C_w` improves `ImageNette` `BN` `20-NN` on all `8/8` available flagship runs (`+0.19` to `+1.28 pp` arm means; conditional 95% CI strictly positive on `4/8` runs).
   - `ImageNette` (`LN`/`B=32`): `η = 0.7` lowers `20-NN` on `6/6` runs (`−0.08` to `−1.17 pp` per run; `4/6` conditional 95% CIs strictly below zero — arm means `−0.87` to `−0.97 pp` on `ln-b256-mmse`, `ln-b256-sigreg`, `ln-b32-mmse`), and `C_w` does not replicate consistently there (mean falls on `ln-b256-sigreg` and `ln-b32-mmse`).
   - `Galaxy10` (`BN`): Tikhonov ZCA (`η = 0.1–0.7`) improves point-estimate `20-NN` accuracy (`+0.73` to `+2.06 pp` arm means across `η = 0.1–0.7`; at `η = 0.7`: `+0.85` to `+1.83 pp` arm means, `+0.68` to `+2.09 pp` per run) and `Macro-F1` (`+0.97` to `+3.19 pp` across `η = 0.1–0.7`; at `η = 0.7`: `+0.97` to `+2.82 pp`) on **12/12** trained runs, though conditional 95% CIs exclude zero on `8/12` runs at `η = 0.1` and `6/12` accuracy / `7/12` Macro-F1 at `η = 0.7`. `η = 0.1–0.3` outperform 2-crop `C_w` on all `4/4` flagship losses on both metrics (`8/8` runs), whereas `η = 0.7` beats `C_w` on `3/4` (trailing `mmse-lw C_w`: `74.89%` vs `74.97%` acc, `71.82%` vs `72.26%` Macro-F1). Unweighted `20-NN` gains `+1.10` to `+2.79 pp` under Tikhonov (`+3.30 pp` max at `LW-ZCA`), confirming the effect is not a `τ = 0.07` temperature artifact.
   - **Minority class-4 (`N_test = 28`, unresolved except `sph-log-swd`):** 2-seed arm-mean class-4 F1 improves on `6/6` arms at `η = 0.1–0.5` (`8–10/12` runs) and `5/6` at `η = 0.7` (`8/12` runs). However, individual-run CIs are very wide: only both `sph-log-swd` seeds have strictly positive CIs (`[+4.06, +24.39]` and `[+6.46, +33.82]` at `η = 0.7`), while `mmse-lw-s42` (`−7.35 pp [−19.46, +3.64]` at `η = 0.5–0.7`), `visreg-s43` (`−5.71 pp [−15.57, +1.50]` at `η = 0.7`), and `ccpr-s42` (`−1.33 pp`) decline in point estimate. Material minority-class harm cannot be ruled out on `N_test = 28`.
   - *Hypothesis on the dataset split:* Anisotropy alone does **not** predict the `20-NN` sign across datasets — `Galaxy10 ccpr` (`H_PR = 46.7`) gains `+0.85 pp` while `ImageNette ln-b256-sigreg` (`H_PR = 30.0`) drops `−0.87 pp` (within the 18 ImageNette-family runs, Spearman `ρ = −0.07` between `H_PR` and `Δ20-NN`; within the 12 Galaxy10 runs, Spearman `ρ = −0.69`). Dataset domain, class imbalance, and anisotropy co-vary.

3. **`[Tested]` `Ridge GCV` is comparatively stable (not strictly invariant), and `H_pca256` beats `Z_head` on `27/30` trained runs (`14/16` arms):**
   - Because standard Ridge (`α‖w‖²`) changes to generalized Ridge under non-orthogonal whitening, accuracy shifts slightly across transforms: on the 30 trained runs, `|Δ|` vs `H_centered` is `−0.17` to `+0.15 pp` at `η = 0.7`, `−0.43` to `+0.20 pp` at `η = 0.1`, `−0.46` to `+0.34 pp` at `LW-ZCA`, and `−0.34` to `+0.18 pp` at `C_w` (up to `−0.73` / `+0.71 pp` on `random-init`).
   - Matched-dimension `H_pca256_centered` (`256d`) beats `Z_head_centered` (`256d`) on **`14/16` trained arms (`27/30` runs)**: `5/6` `ImageNette BN` (`+0.25` to `+14.18 pp`), `6/6` `Galaxy10` (`+2.28` to `+4.31 pp`), and `3/4` `LN/B=32` (`+0.28` to `+1.68 pp`). The two small exceptions are `ImageNette infonce-t0p1` (`87.75%` vs `87.91%`, `−0.18` / `−0.15 pp`; note `infonce` `Z_c` also beats every `H` variant on `20-NN`, `88.70%` vs `87.67%` / `88.00%`) and `ln-b32-ccpr-exact-b1` (`82.95%` vs `83.06%`, `−0.10 pp`). Thus `H > Z` is not explained by width alone on most arms.

4. **`[Tested]` Intra-modal Vision PRH alignment (`Part B`, `N_paired = 1,024`, `N_unpaired_cov = N_train`):**
   - **One-sided (`source T → fixed target H_centered`, 19 trained pairs per suite):**
     - `ImageNette`: Tikhonov ZCA wins on **`19/19`** trained pairs at `η = 0.1–0.3` and **`18` wins + `1` tie (`0` losses)** at `η = 0.5–0.7` (`sigreg→mmse`: `88.79% → 98.60%` at `η = 0.1` / `97.55%` at `η = 0.7`, beating `Ridge(H_centered) = 90.29%`; `sigreg→ccpr`: `93.55% → 99.16% / 98.78%`; `mmse→infonce`: `94.29% → 98.90% / 98.27%`). Meanwhile 2-crop `C_w` hurts `18/19` trained pairs (`−0.82` to `−4.31 pp` across the 11 `mmse`-source pairs).
     - `Galaxy10`: Mixed overall — **`12` wins / `3` ties / `4` losses** at `η = 0.1`, and **`11` wins / `3` ties / `5` losses** at `η = 0.7`. Anisotropic `sigreg` sources gain strongly (`sigreg→ccpr`: `90.98% → 99.78% / 99.49%`; `sigreg→mmse`: `94.87% → 99.72% / 99.55%`), while two `η = 0.7` declines have CIs strictly below zero (`xseed sigreg`: `−0.45 pp [−0.85, −0.11]`; `mmse-s43→sigreg-s42`: `−0.68 pp [−1.18, −0.22]`). `LW-ZCA` drops further on `mmse→sigreg/visreg` (`−0.85` to `−1.01 pp`).
   - **2×2 factorial, shared-gallery back-projection (`W_target^{-1}`), and full-anchor recovery:**
     - *Galaxy10 (`N_paired = 1,024` vs `N_train`):* On the two low-`PR` targets (`sigreg` `PR = 7.8`, `visreg` `PR = 7.9`), two-sided `LW-ZCA` (`α_LW = 0.0005–0.0006`) + Procrustes drops sharply when back-projected into the shared `H_centered` gallery (`mmse→sigreg`: `97.86%` whitened → **`83.77%`** shared; `mmse→visreg`: `97.63%` → **`87.54%`**; target-only `LW-ZCA` shared: `85.63%`), whereas two-sided `η = 0.7` reaches **`99.55%`** (`η = 0.5`: `99.49%`) and **`99.21%`** in the shared gallery (beating both `H_centered` and one-sided `η = 0.7`). Crucially, the `LW-ZCA` breakdown **disappears with full-train anchors** (`99.78%` and `99.89%` shared gallery, matching or beating `η = 0.7` on all 10 trained pairs!) and is mostly absent with `Ridge` at `N_paired = 1,024` (`98.08%`, `98.20%`). *Hypothesis:* finite-anchor Procrustes rotation errors along weak target directions (including the `383/384` LayerNorm nullspace) are amplified when back-projected by ill-conditioned `W_target^{-1}` under small `α_LW`.
     - *ImageNette (`N_paired = 1,024` shared gallery):* Two-sided `η = 0.7` back-projected into the shared `H_centered` gallery actually **trails one-sided `η = 0.7` on `5/5` trained pairs** and **trails plain `H_centered` on `3/5`** (`mmse→mmse`: `98.14%` vs `98.27%`; `mmse→sigreg`: `95.06%` vs `95.77%`, vs one-sided `97.63%`; `mmse→ccpr`: `95.69%` vs `96.46%`), and on `mmse→infonce` `LW-ZCA` (`96.99%`) slightly beats `η = 0.7` (`96.89%`). Practical implication: **use one-sided Tikhonov ZCA when retrieving in a fixed `H_centered` gallery on well-spread targets (`ImageNette`)**, and two-sided Tikhonov ZCA only when targets are severely anisotropic (`Galaxy10` `sigreg`/`visreg`) or retrieval happens directly in whitened space.
   - **`encoder_H` vs `head_Z` (`38/38` one-sided & `10/10` symmetric wins):** Centered `H` (`88.79–99.95%` across both suites) and matched-width `H_pca256_centered` (`88.20–99.95%`) beat `Z_head_centered` on **`38/38`** trained one-sided pairs (`14.6–82.5%` on `ImageNette`; `59.8–94.9%` on `Galaxy10`) and **`10/10`** symmetric pairs (`ImageNette` `Z→Z`: `31.2–74.0%`; `Galaxy10` `Z→Z`: `85.8–99.2%`, `88.2–99.4%` at `η = 0.7`, still below `H→H` `98.9–99.9%`). *Descriptive note / hypothesis:* In contrast to text-P0 (where 1,000-step fine-tuning `head_Z` beat unwhitened `H` on cross-modal `MantisV2` Procrustes), 400-epoch multi-crop `ViT-S/8` `head_Z` shows weaker linear recoverability of instance-level intra-modal correspondence; modality, training length, augmentation strength, and task all co-vary.
   - **Negative controls & nulls (`mmse-s42 → sigreg-s43`, 1 permutation/dataset):** Global anchor shuffle drops to `0.00–0.11%` R@1 (`8–12%` xKNN); within-class shuffle (retaining `13` / `9` fixed points) drops instance R@1 to `0.43–4.51%` while preserving class `xKNN = 66.3–84.1%`; `mmse ↔ random-init` stays low (`0.53–3.10%` centered, `1.66–8.51%` whitened). Meanwhile `random-init-s42 → random-init-s43` achieves **`94.04%`** (`ImageNette`) and **`99.94%`** (`Galaxy10`) centered — drops sharply under one-sided `η = 0.7` (`62.52%` / `91.66%`), yet rises to **`99.98%` / `99.94%`** under two-sided `η = 0.7`! *Hypothesis:* Two untrained ViTs act as smooth random projections of shared pixel statistics, proving that high same-architecture R@1 alone is never sufficient evidence of learned semantic convergence without `trained ↔ random-init` and `within-class shuffle` controls.

5. **`[Tested]` Subsample preprocessing stability (`Part C`, 5 paired nested draws on `s42`, full train k-NN bank retained) & `anchor_only_cov`:**
   - At `n_sub = 2,048` (`21.6%` of `ImageNette`, `12.8%` of `Galaxy10`), `H_tikh_eta0p7` 5-draw mean `20-NN` stays within **`0.00–0.26 pp`** of full-train fitting (`SD = 0.09–0.23 pp` across draws). Fitting Tikhonov ZCA strictly on the `1,024` paired anchors (`anchor_only_cov_tikh_eta0p7`) matches full-train covariance on `mmse-s42→sigreg-s43` (`97.89%` vs `97.63%` `ImageNette`; `98.82%` vs `98.76%` `Galaxy10`). At `n_sub = 512`, `η = 0.7` is more stable than `LW-ZCA` on `Galaxy10 mmse` Procrustes (`97.91 ± 0.19%` vs `96.01 ± 0.46%`), while both have `0.18 pp` SD on `ImageNette`.

6. **`[Tested]` Intermediate layers & `patch_mean_l12` (`Part D`, single-seed `s42` / `s42→s43`, no CIs):**
   - At `η = 0.5–0.7`, `patch_mean_l12` `20-NN` gains **`+4.4` to `+4.5 pp`** (`ImageNette`) and **`+6.5` to `+7.2 pp`** (`Galaxy10`); `cls_l03` gains **`+3.0` to `+5.4 pp`** (`ImageNette`) and **`+3.4 pp`** (`Galaxy10 mmse-lw`), while `Galaxy10 sigreg cls_l03` gains `+0.2` to `+0.5 pp` on `20-NN` alongside a **`+23.8 pp`** cross-seed Procrustes R@1 jump (`65.8% → 89.6%` at `η = 0.7`, though `cls_l06..patch_mean_l12` dip `−0.17` to `−0.68 pp` on one-sided xseed R@1).

---

## Part A: Downstream Readouts (2-Seed Means, `H = cls_l12_post_ln`)

### `imagenette-400ep` (`N_train = 9,469`, `N_val = 3,925`, `400 ep`, `BN` projector)

| Arm | `H_PR` | `20-NN` (`cent / lwZCA / η0.1 / η0.7 / CwLW / Z_c`) | `Centroid` (`cent / lwZCA / η0.1 / η0.7 / CwLW / Z_c`) | `Ridge` (`cent / η0.7 / p256 / Z_c`) |
| --- | ---: | --- | --- | --- |
| `mmse-lw` | `92.4` | `86.97 / 86.19 / 86.46 / 86.76 / 87.38 / 86.25` | `85.29 / 87.07 / 87.33 / 87.15 / 85.91 / 86.66` | `87.76 / 87.63 / 87.62 / 87.20` |
| `sigreg-l0p02` | `35.6` | `90.43 / 89.78 / 90.36 / 90.05 / 90.84 / 89.55` | `88.03 / 90.93 / 90.48 / 90.14 / 89.06 / 89.35` | `91.02 / 91.03 / 90.64 / 90.38` |
| `shared-gauss` | `60.9` | `90.28 / 89.81 / 89.81 / 90.01 / — / 88.94` | `88.66 / 90.11 / 90.13 / 90.01 / — / 89.12` | `90.29 / 90.28 / 90.15 / 89.90` |
| `infonce-t0p1` | `38.4` | `87.67 / 86.99 / 87.34 / 88.00 / — / 88.70` | `82.90 / 87.53 / 86.50 / 85.81 / — / 85.02` | `88.00 / 88.00 / 87.75 / 87.91` |
| `ccpr-0p01` | `48.1` | `87.78 / 87.29 / 87.89 / 88.15 / 89.06 / 67.53` | `78.71 / 88.22 / 87.86 / 86.83 / 84.89 / 46.33` | `88.51 / 88.60 / 88.19 / 74.01` |
| `sph-log-swd` | `64.3` | `88.50 / 87.86 / 87.90 / 88.24 / 88.69 / 87.50` | `85.95 / 87.85 / 88.11 / 87.62 / 86.51 / 87.50` | `88.25 / 88.25 / 88.41 / 88.06` |
| `random-init` | `3.3` | `32.17 / 40.33 / 38.50 / 37.27 / 40.92 / 32.05` | `24.74 / 47.21 / 39.30 / 34.03 / 43.35 / 25.15` | `46.57 / 46.59 / 44.25 / 38.34` |

### `galaxy10-400ep` (`N_train = 15,962`, `N_test = 1,774`, imbalanced, `400 ep`, `BN` projector)

| Arm | `H_PR` | `20-NN Acc` (`cent / lwZCA / η0.1 / η0.7 / CwLW`) | `20-NN Macro-F1` (`cent / lwZCA / η0.1 / η0.7 / CwLW`) | `Centroid Acc` (`cent / lwZCA / η0.1 / η0.7 / CwLW`) | `Class-4 F1` (`cent / η0.1 / η0.5 / η0.7`) |
| --- | ---: | --- | --- | --- | --- |
| `mmse-lw` | `25.5` | `74.01 / 75.62 / 75.68 / 74.89 / 74.97` | `70.82 / 72.75 / 73.07 / 71.82 / 72.26` | `63.95 / 76.83 / 75.11 / 73.48 / 71.17` | `57.17 / 61.98 / 57.49 / 55.49` |
| `sigreg-l0p02` | `7.8` | `73.39 / 75.03 / 75.39 / 75.14 / 74.61` | `69.01 / 70.97 / 72.09 / 71.42 / 70.57` | `54.73 / 76.13 / 74.21 / 72.49 / 66.88` | `50.53 / 56.48 / 53.85 / 51.53` |
| `shared-gauss` | `21.1` | `71.87 / 73.22 / 73.22 / 73.31 / —` | `67.74 / 70.35 / 70.04 / 70.01 / —` | `62.06 / 75.76 / 72.72 / 71.05 / —` | `47.17 / 55.97 / 55.44 / 53.89` |
| `ccpr-0p01` | `46.7` | `74.18 / 75.25 / 75.23 / 75.03 / 74.30` | `71.66 / 72.72 / 73.00 / 72.63 / 71.82` | `68.57 / 76.69 / 75.62 / 74.55 / 69.81` | `63.79 / 67.33 / 68.03 / 66.67` |
| `sph-log-swd` | `30.4` | `73.08 / 73.99 / 74.07 / 74.10 / 73.37` | `69.11 / 71.47 / 71.67 / 71.93 / 70.32` | `65.50 / 75.73 / 74.83 / 73.28 / 68.57` | `47.83 / 61.08 / 63.77 / 63.77` |
| `visreg-111-l0p6` | `7.9` | `71.87 / 74.46 / 73.90 / 73.70 / —` | `67.31 / 70.69 / 70.14 / 70.09 / —` | `54.71 / 75.59 / 73.42 / 71.51 / —` | `47.58 / 51.82 / 51.30 / 50.63` |
| `random-init` | `1.9` | `32.86 / 35.82 / 35.91 / 36.19 / 36.70` | `27.23 / 30.74 / 30.50 / 30.62 / 29.93` | `21.98 / 36.98 / 32.02 / 29.12 / 30.10` | `0.00 / 0.00 / 0.00 / 0.00` |

### `imagenette-ln-and-small-batch` (`LN` projector; `B=256`: `400 ep`, `2` seeds; `B=32`: `200 ep`, `s42` only)

| Arm | `H_PR` | `20-NN` (`cent / lwZCA / η0.7 / CwLW`) | `Centroid` (`cent / lwZCA / η0.7 / CwLW`) | `Ridge` (`cent / η0.7 / p256 / Z_c`) |
| --- | ---: | --- | --- | --- |
| `ln-b256-mmse-lw` (2 seeds) | `81.3` | `86.88 / 85.80 / 85.97 / 87.19` | `84.42 / 85.89 / 85.83 / 84.82` | `86.62 / 86.59 / 86.74 / 85.06` |
| `ln-b256-sigreg-l0p02` (2 seeds) | `30.0` | `82.56 / 81.55 / 81.69 / 82.38` | `78.65 / 82.88 / 82.12 / 80.60` | `83.16 / 83.22 / 83.13 / 82.66` |
| `ln-b32-mmse-lw` (`s42`, 200 ep) | `48.1` | `87.82 / 86.60 / 86.85 / 87.57` | `84.81 / 87.08 / 86.73 / 85.25` | `87.47 / 87.47 / 87.24 / 86.95` |
| `ln-b32-ccpr-exact-b1` (`s42`, 200 ep) | `32.8` | `82.80 / 82.34 / 82.73 / —` | `78.95 / 83.21 / 81.10 / —` | `83.03 / 83.01 / 82.95 / 83.06` |

---

## Part B: Intra-Modal Vision PRH Alignment (`N_paired = 1,024`, `N_unpaired_cov = N_train`)

### Selected One-Sided (`source T → fixed target H_centered`) & 2×2 Shared-Gallery Highlights (`Procrustes R@1 %`)

| Suite & Pair | `H_cent` | 1-side `lwZCA` | 1-side `η=0.1` | 1-side `η=0.7` | 1-side `CwLW` | 1-side `Z_c` | Sym `lwZCA` (`shared` / `fullTr`) | Sym `η=0.7` (`shared` / `fullTr`) | `Ridge(cent)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `INet` `sigreg→mmse` | `88.79` | `98.17` | `98.60` | `97.55` | `90.80` | `14.60` | — | — | `90.29` |
| `INet` `sigreg→ccpr` | `93.55` | `99.19` | `99.16` | `98.78` | `93.25` | `14.98` | — | — | `93.10` |
| `INet` `mmse→infonce` (`s42→s43`) | `94.29` | `99.21` | `98.90` | `98.27` | `90.24` | `32.53` | `93.81` (`96.99` / `99.21`) | `98.01` (`96.89` / `98.88`) | `96.89` |
| `INet` `mmse→sigreg` (`s42→s43`) | `95.77` | `98.01` | `98.11` | `97.63` | `92.97` | `40.26` | `88.97` (`89.50` / `98.04`) | `97.05` (`95.06` / `98.78`) | `92.79` |
| `INet` `mmse→ccpr` (`s42→s43`) | `96.46` | `99.08` | `98.95` | `98.45` | `94.24` | `43.57` | `95.77` (`93.53` / `98.83`) | `97.40` (`95.69` / `98.57`) | `93.38` |
| `INet` `mmse→random` (`s42→s43`) | `1.38` | `1.73` | `2.01` | `1.68` | `1.20` | `0.87` | `2.24` (`0.92` / `6.80`) | `2.62` (`1.78` / `5.61`) | `1.32` |
| `INet` `random→random` (`s42→s43`) | `94.04` | `74.06` | `68.13` | `62.52` | `71.03` | `76.38` | `99.57` (`69.33` / `99.98`) | `99.98` (`99.98` / `100.00`) | `100.00` |
| `G10` `sigreg→ccpr` | `90.98` | `99.66` | `99.78` | `99.49` | `99.55` | `63.42` | — | — | `99.49` |
| `G10` `sigreg→mmse` | `94.87` | `99.72` | `99.72` | `99.55` | `99.83` | `59.81` | — | — | `99.55` |
| `G10` `mmse→sigreg` (`s42→s43`) | `98.98` | `98.08` | `98.70` | `98.76` | `98.87` | `71.08` | `97.86` (`83.77` / `99.78`) | `99.78` (`99.55` / `99.83`) | `99.55` |
| `G10` `mmse→visreg` (`s42→s43`) | `98.87` | `98.03` | `99.15` | `98.70` | `98.98` | `63.47` | `97.63` (`87.54` / `99.89`) | `99.44` (`99.21` / `99.78`) | `99.32` |
| `G10` `mmse→random` (`s42→s43`) | `2.93` | `4.06` | `5.02` | `5.52` | `4.90` | `1.47` | `5.86` (`2.37` / `13.58`) | `7.78` (`5.86` / `9.92`) | `7.44` |
| `G10` `random→random` (`s42→s43`) | `99.94` | `94.19` | `93.46` | `91.66` | `94.93` | `98.59` | `99.94` (`91.21` / `99.94`) | `99.94` (`99.94` / `99.94`) | `99.94` |

*(Note: `fullTr` columns show full-train-anchor shared-gallery R@1 for `INet mmse→sigreg` (`98.04%`), `G10 mmse→sigreg` (`99.78%`), and `G10 mmse→visreg` (`99.89%`), and full-train whitened-gallery R@1 for remaining pairs — see `vision_p0_metrics.json` for both values on every pair.)*

---

## Limitations & GPU Follow-Up Decision

- **Scope:** Single architecture (`ViT-S/8`, `128×128`), `1× GPU` pretraining (`400 ep`, except `LN B=32` at `200 ep`), `2` seeds per arm (`1` seed for `LN B=32` and Part D), and tall `N/d ≈ 25–42` full-train covariance regimes. Cross-architecture (`ViT ↔ CNN`), cross-modal (`Vision ↔ Text`), and narrow `N ≈ d` vision regimes remain untested here.
- **Exploratory `η` sweep:** Five `η` values were evaluated on `eval`; `η = 0.7` was the pre-specified carry-over hypothesis from text-P0. `η ∈ [0.3, 0.7]` is broadly flat on aggregate `20-NN` accuracy, though centroid accuracy generally improves toward smaller `η` / `LW-ZCA` and individual minority-class F1 varies across `η`.
- **Verdict on optional `ViT-S/8` GPU follow-up:**
  - `[Tested]` Across the archived `ViT-S/8` `BN` checkpoints, centered `encoder_H` (`88.79–99.95%` R@1) and matched-width `H_pca256_centered` (`88.20–99.95%`) outperformed centered `head_Z` on all **`38/38`** tested one-sided trained alignment pairs and **`10/10`** symmetric pairs (with post-hoc Tikhonov ZCA lifting `encoder_H` to `97.55–99.95%` one-sided on `ImageNette` and `97.91–99.89%` on `Galaxy10` with no additional neural training).
  - `[Extrapolated]` We therefore **defer/skip** additional `ViT-S/8` GPU runs motivated solely by repairing an `H`-vs-`Z` intra-vision Procrustes deficit. `Nested-MMSE` is also deprioritized given its text-P1a refutation (`#71`, `−0.88 pp` full `H` linear probe). Open non-blocking vision questions remain: (1) `wide_linear` vs `BN+MLP` on the `−2.66 pp` `identity` vs `ctor_bn` linear-probe penalty (`−4.01 pp` vs `base_ref_mlp2_bn256` in [`projector-constructor`](../projector-constructor/summary.md)), and (2) cross-architecture (`ViT ↔ CNN`) or cross-modal (`Vision ↔ Text`) projector geometry.

---

## Independent 3-Model Review Panel Disposition

- **Pre-run design & code review (`gpt-6.3-astra` High via `codex`, `claude-opus` High via `claude`, `Gemini Neon (High)` native subagent):** Caught optimistic retrieval tie-breaking, missing fail-closed cross-bank ID/label/hash checks, `H_cw_lw` augmented-crop mean offset, unscaled Ridge grid, missing `2×2` factorial / shared-gallery back-projection / `PCA-256` / `Z→Z` / `random→trained` / `random→random` / shuffled-anchor nulls, and peak RAM. All addressed and covered by 7 unit/regression tests before running.
- **Post-run analysis & verdict review (same 3 families, independent read-only audit against `vision_p0_metrics.json`):** Confirmed zero critical defects and exact parity across all summary table cells. Reconciled all major prose issues in this revision: corrected Ridge stability bounds (`±0.46 pp` trained, `±0.17 pp` at `η = 0.7`), `H_pca256 > Z` count (`27/30` runs / `14/16` arms with `infonce` & `ln-b32-ccpr` exceptions), one-sided alignment counts (`19/19` ImageNette, `11/3/5` Galaxy10), ImageNette shared-gallery `two-sided < one-sided` contrast, full-anchor `LW-ZCA` shared-gallery recovery, `Galaxy10` `20-NN` CI counts & unresolved class-4 uncertainty, dataset-vs-`PR` separation, `random→random` one-sided drop / two-sided rise, `200 ep` `LN B=32` provenance, and scoped GPU deferral.
