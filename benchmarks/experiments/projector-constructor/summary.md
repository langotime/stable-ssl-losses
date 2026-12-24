# Projector Constructor Study — Summary Archive (`#47`–`#61`)

This archive records the empirical results, controls, caveats, and Panel Reviews #1–#7 behind [`losses/projector_design.py`](../../../losses/projector_design.py) and [`lean/StableSSL/Projectors/ConstructorLaws.lean`](../../../lean/StableSSL/Projectors/ConstructorLaws.lean).

- **Local JSON archives:** [`stage1_metrics.json`](stage1_metrics.json), [`stage2_metrics.json`](stage2_metrics.json), [`stage4_metrics.json`](stage4_metrics.json), [`h6_vision_metrics.json`](h6_vision_metrics.json), and [`hf_manifest.json`](hf_manifest.json).
- **Open Hugging Face artifacts (`53502ab92bae5375090b689fc39a7a0243109328`):** [`langotime/stable-ssl-losses-text-embeddings/projector-study/`](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings/tree/53502ab92bae5375090b689fc39a7a0243109328/projector-study) ([SHA-256 `manifest.json`](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings/blob/53502ab92bae5375090b689fc39a7a0243109328/projector-study/manifest.json), `423` files / `5.33 GiB`: zero-PyTorch FP16 `.safetensors` text embeddings + `row_credits.npz` + `train_meta/*.json` for `Stage 1`, `Stage 2`, and `Stage 4` text, plus `stage4_vision_eval.json` and `vision_credits.npz` for `Stage 4.2b` and `H6a/H6b` vision; model weight checkpoints and Vision image embeddings were not retained).

## 1. Protocol & Split Hygiene

- **Zero-pair neural training:** Strictly `0` TS–text pairs were used during neural training in all runs.
- **Pair accounting (text / PRH):** `20,000` unlabeled SSL text groups (`8` views/group), `2,000` paired fit rows for frozen `MantisV2` / `catch22+FFT` / `random_init_ts` aligners (`GroupKFold` CV by `facts`, with column standardization strictly inside inner folds in Stage 4), and `1,024` validation rows (`512` familiar + `512` novel fact tuples). Dataset v2 `test` rows were skipped prior to JSON deserialization and never opened.
- **Scope disclosures:**
  - Stages 4.1 (`BAAI/bge-large-en-v1.5`) and 4.2a (from-scratch `384d` 12L BERT) test **new encoder regimes and untouched seeds `81, 82` on previously used evaluation sets** (`Dataset v2 val`, `fresh_stage2_gallery`, `MantisV2` anchors) — not new evaluation items.
  - Stage 4.2b (`ViT-S/8` from scratch on `ImageNette`, 100 epochs, `B=256`, 4 global crops with `n_local=0`, 4 `SIGReg` anchors on symmetric `[-3, 3]`, fixed `C=1` `LogisticRegression(max_iter=500)`, seeds `81, 82`) explicitly discloses prior `BN` vs `LN` reference exposure on `ImageNette`; runs were evaluated at epoch 100 without intermediate trajectory checkpoints, and one run (`s82-vit-mmse-base_identity`) resumed from its epoch-50 Spot checkpoint prior to RNG-state saving.
  - Follow-up Vision deconfounding (`H6a` `#60` and `H6b` `#61`, `h6_vision_metrics.json`, same protocol and seeds `81, 82`) used 25-epoch checkpoints restoring main-process `torch`/`cuda`/`python`/`numpy` RNGs, optimizer, step, and clip counters (persistent `DataLoader(num_workers=4)` worker RNG states reset on Spot preemption). Exact Spot resumption history: `s81` (4 attempts, 3 preemptions: `random_init`, `sigreg-bn_d384`, `sigreg-rand_orth_d192` uninterrupted; `bn_h2048_d1` resumed ep 25; `bn_h2048_d2` restarted before ep 25 and resumed ep 50); `s82` (3 attempts, 2 preemptions: `random_init`, `sigreg-bn_d384`, `bn_h2048_d2` uninterrupted; `sigreg-rand_orth_d192` resumed ep 50; `bn_h2048_d1` resumed ep 25). Paired bootstrap CIs in `h6_vision_metrics.json` use `10,000` image resamples (`np.random.default_rng(2026)`) conditional on the 2 evaluated seeds.
  - Text `SIGReg` runs used matched all-view pooling (`n_global=None`, departing from the repo's two-global-anchor historical text recipe so `SIGReg` and `MMSE-LW` shared identical view pooling).
  - All 95% CIs below are cluster-block (`256` validation blocks, `8` `freshFoil` blocks, `3,925` ImageNette validation images) paired bootstrap intervals **conditional on the trained seeds** — they do not capture seed-to-seed variance, so per-seed values are reported alongside every headline number.

## 2. Closed Atomic Verdicts (`#48`–`#61`)

| Issue | Claim / Phase | Verdict | Headline Outcome |
| --- | --- | --- | --- |
| `#48`–`#50` | Stage 1 audit (27 pretrained BERT runs) | `inconclusive` | Post-hoc whitening / probes narrowed part of the head gap without isolating a single mechanism. |
| `#51` (`H3a`) | `MMSE-LW` `D_out` scales purely as `D/(B-1)` | `inconclusive` | Confirmed `mmse_unshrunk` stall & matched-sample `DiD` `+1.27 pp`, but cross-batch `D=512` reversal (`−2.29 pp` @ `B=128` vs `−0.29 pp` @ `B=64`) refuted pure `D/(B-1)` scaling. |
| `#52` (`H3b`) | `SIGReg` is invariant to `D_out` up to `d_encoder` | `refuted` | `SIGReg` dropped `−6.64` to `−12.35 pp` at `D=768`. 3-arm causal follow-up showed 1 learned scalar recovers `+5.13 pp` `valNov` / `+8.69 pp` `M_TS2T` over `D=768`, while `D=512` non-monotonic dip (`69.78%`) remains open. |
| `#53` (`H4a`) | Nonlinear MLP gain comes solely from `GELU` | `inconclusive` | Gain split evenly between `GELU` and hidden width; 2nd hidden layer added `+1.60 pp`; `LN` lost `−0.44 pp`. Discovered `H` vs `Z` Procrustes split (`MMSE-LW` `Z` `70.5–71.4%` vs `H` `64.2–65.2%`; `SIGReg` `H > Z` `+8.1–13.4 pp`). |
| `#54` (`H4b`) | `Loss × Norm` (`SIGReg` needs `BN`, `MMSE-LW` is robust) | `supported` | 3-seed `DiD`: `SIGReg(BN−LN) − MMSE(BN−LN) = +9.44 pp [+7.58, +11.33]` (`+6.48 / +4.82 pp` `MantisV2` Ridge). |
| `#55` (`H5`) | Generalization of `design_projector` across 3 new encoder regimes | `inconclusive` | Core safety (`SIGReg` bundled `BN+D≤d/2`, `MMSE-LW` stability, `H_Proc` protection, `SIGReg H>Z` Ridge) held; two constructor branches (`no-BN SIGReg rand_orth` on BGE, `MLP head_Z` Procrustes on scratch) and `wide_linear` `text→TS` Ridge did not transfer uniformly, and the reference Vision head won by `+1.35 pp`. |
| `#60` (`H6a`) | Deconfound `BN+MLP` vs `D_out` (`192` vs `384`) under `SIGReg` on `ViT-S/8` | `supported` | Non-additive head-family-dependent width sensitivity (`DiD = −25.73 pp [−27.34, −24.15]`): halving frozen `rand_orth` rescued `+25.53 pp` (`30.24% → 55.77%`, vs matched 0-ep `random_init` `48.90%`), while trainable `BN+MLP` reached `~82%` at either width (`82.22%` vs `82.42%`). |
| `#61` (`H6b`) | Deconfound width (`768→2048`) vs depth (`1→2`) vs residual on `ViT-S/8` `MMSE-LW` | `supported` | Depth (`n_hidden=1→2` at `H=2048, D=192, BN+GELU`) drove `+1.15 pp [+0.41, +1.90]` on `H_lin` (`+1.15 pp` on both seeds), closing `~80%` (`1.08 / 1.35 pp`) of the gap to `base_ref_mlp2_bn256` (`83.80%` vs `84.06%`). Widening alone at `n_hidden=1` did not close `H_lin` (`−0.06 pp [−0.80, +0.69]`). |

## 3. Stage 4 Generalization Results (`stage4_metrics.json`, Seeds `81, 82`)

### 3.1 Stage 4.1 — `BAAI/bge-large-en-v1.5` (`1024d`, 24L, 335M, 20 runs)

| Arm | `valNov` (s81 / s82) | `Fresh` | `M_T_Rg` (s81 / s82) | `M_TS2T` | `H_Proc` | `Z_Proc` | `C22_Rg` | `RndTS` | `EncRM` | Clip |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Control: `initial`* | 64.65% | 53.71% | 66.11% | 82.32% | 58.11% | — | 65.82% | 30.57% | 163.6 | — |
| *Control: `random`* | 26.66% | 49.57% | 52.54% | 49.32% | 36.82% | — | 55.86% | 27.05% | 52.4 | — |
| `mmse-ctor_in_mod_priv` (`none+GELU`) | **99.37%** (99.32 / 99.41) | 59.79% | 75.24% (75.98 / 74.51) | **86.67%** | 64.26% | 72.80% | 72.31% | 39.65% | 189.6 | 0.2% |
| `mmse-ctor_in_mod_bn` (`BN+GELU`) | **99.17%** (99.22 / 99.12) | 59.02% | 74.61% (75.29 / 73.93) | 85.79% | 62.70% | **73.44%** | 72.07% | 41.46% | 181.7 | 0.1% |
| `mmse-base_ln` (`LN+GELU`) | 99.22% (99.32 / 99.12) | 59.98% | 75.29% (75.49 / 75.10) | 85.01% | 62.45% | 72.27% | 72.22% | 40.19% | 181.5 | 0.1% |
| `mmse-base_mlp2_ln` | 99.37% (99.51 / 99.22) | 60.20% | 75.83% (75.68 / 75.98) | 86.47% | 64.21% | 72.22% | 71.34% | 38.67% | 177.1 | 0.0% |
| `mmse-ctor_prh_ridge` (`wide_linear`) | 95.56% (95.31 / 95.80) | 57.03% | 73.58% (73.83 / 73.34) | 85.55% | **68.36%** | 66.85% | 70.56% | 38.96% | **397.4** | 0.0% |
| `mmse-base_identity` | 91.26% (90.82 / 91.70) | 55.76% | 71.53% (72.17 / 70.90) | 82.47% | 66.80% | 66.80% | 68.16% | 37.50% | 351.6 | 0.0% |
| `sigreg-ctor_bn` (`BN+GELU`, `D=256`) | **95.56%** (95.61 / 95.51) | 59.38% | 71.34% (71.88 / 70.80) | 82.23% | 56.79% | 52.05% | 66.36% | 34.47% | 176.2 | **3.0%** |
| `sigreg-base_ln` (`LN+GELU`, `D=256`) | 94.19% (94.04 / 94.34) | **61.93%** | 70.85% (69.82 / 71.88) | 83.64% | 57.52% | 50.44% | 66.99% | 33.59% | 220.6 | **42.0%** |
| `sigreg-ctor_orth256` | 93.65% (93.55 / 93.75) | 56.97% | 70.17% (69.63 / 70.70) | 80.76% | 51.76% | 48.63% | 63.96% | 34.08% | 177.4 | 19.8% |
| `sigreg-base_d1024` | 93.12% (92.97 / 93.26) | 55.33% | 70.12% (70.21 / 70.02) | 78.86% | 51.07% | 51.07% | 61.04% | 32.76% | 183.3 | 11.2% |

- **Unfavorable PRH controls & sensitivity:** Untrained `initial` BGE L24 intrinsic alignment (`uCKA=0.359, mNN10=0.161`) exceeded every trained arm (`uCKA <= 0.315, mNN10 <= 0.140`), and `catch22+FFT` gained `+6.3 pp` alongside `MantisV2`'s `+8.5 pp` — do not interpret BGE Ridge gains as intrinsic Platonic convergence. On novel-only validation queries, `SIGReg(BN−LN)` `M_T_Rg` flipped from `+0.49 pp` pooled (`s81 +2.06, s82 −1.08`) to `−0.98 pp` novel (`68.07%` vs `69.04%`). `SIGReg ctor_bn` `H − Z` Mantis Ridge was **`+4.59 pp [+2.54, +6.69]`** (`s81 +4.98, s82 +4.20`). Two `head_tech_to_ts` Ridge fits hit the lower `alpha=1e-6` grid bound (`s81` `ctor_in_mod_bn`, `base_mlp2_ln`).

### 3.2 Stage 4.2a — From-Scratch `384d` 12L BERT (16 runs, 2,000 steps)

| Arm | `valNov` (s81 / s82) | `Fresh` | `M_T_Rg` (s81 / s82) | `M_TS2T` | `H_Proc` | `Z_Proc` | `C22_Rg` | `RndTS` | `EncRM` | Clip |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Control: `initial` (= `random`)* | 37.21% | 51.64% | 54.49% | 62.11% | 39.65% | — | 58.59% | 29.00% | 7.8 | — |
| `mmse-ctor_in_mod_bn` | 98.44% (98.24 / 98.63) | 54.34% | **75.73%** (75.49 / 75.98) | 83.54% | 60.74% | 68.21% | 71.73% | 41.36% | 93.8 | 0.0% |
| `mmse-ctor_in_mod_priv` | **98.78%** (98.54 / 99.02) | 54.26% | 74.76% (75.20 / 74.32) | 83.74% | 60.55% | 69.73% | 71.04% | 38.62% | 99.0 | 0.0% |
| `mmse-ctor_prh_ridge` (`wide_linear`) | 98.58% (98.54 / 98.63) | 53.34% | 72.90% (72.27 / 73.54) | **86.87%** | **70.90%** | 68.31% | 70.36% | 38.38% | 218.4 | 0.0% |
| `mmse-base_ln` | **98.78%** (98.83 / 98.73) | 54.82% | 75.20% (76.46 / 73.93) | 82.96% | 61.67% | 69.63% | 71.34% | 39.55% | 102.1 | 0.0% |
| `mmse-base_identity` | 98.24% (98.34 / 98.14) | 52.50% | 74.46% (74.22 / 74.71) | 83.89% | 69.29% | 69.29% | 69.19% | 36.52% | 228.2 | 0.0% |
| `sigreg-ctor_bn` | **92.53%** (93.65 / 91.41) | 52.54% | 67.92% (68.16 / 67.68) | 79.39% | 51.86% | 50.93% | 61.87% | 31.98% | 71.3 | **4.8%** |
| `sigreg-base_ln` | 54.74% (53.61 / 55.86) | 52.64% | 59.52% (60.25 / 58.79) | 67.38% | 43.21% | 42.14% | 40.43% | 21.00% | 62.2 | **54.1%** |
| `sigreg-base_d384` | 71.19% (76.07 / 66.31) | 50.96% | 58.98% (54.49 / 63.48) | 72.66% | 44.24% | 44.24% | 46.04% | 23.39% | 45.7 | **64.2%** |

- **Key contrasts:** `2×2 DiD [valNov] SIGReg(BN−LN) − MMSE(BN−LN) = +38.13 pp [+34.52, +41.55]`; `SIGReg ctor_bn − base_d384` (bundled `BN+MLP+D=192` vs frozen `D=384`) `= +21.34 pp [+18.60, +24.17]` (`s81 +17.58, s82 +25.10`); `SIGReg H − Z` Mantis Ridge `= +4.93 pp [+2.93, +6.98]` (`s81 +4.88, s82 +4.98`). Collapsed `sigreg-base_ln` had higher L4/L8 intrinsic `uCKA` (`0.321/0.332`) than healthy arms despite failing retrieval. Three head-only Ridge fits hit the lower `alpha=1e-6` bound (`s81 ctor_in_mod_bn` `head_tech_to_ts`; `s82 ctor_in_mod_bn` & `ctor_in_mod_priv` `head_plain_to_ts`).

### 3.3 Stage 4.2b — Vision SSL (`ViT-S/8` from scratch on `ImageNette`, 100 ep, 12 runs)

| Arm | `H_lin` (s81 / s82) | `Z_lin` | `H_knn` | `Z_knn` | `H_RM` | `Z_RM` | Clip |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Archived ref: random-init ViT-S/8 (different probe protocol)* | *47.1% L12 / 50.25% last4* | — | *32.05%* | — | — | — | — |
| `vit-mmse-base_ref_mlp2_bn256` (`2048→2048→256 BN+ReLU`) | **84.06%** (84.69 / 83.44) | 83.92% | 83.91% | 83.26% | 185.8 | 248.1 | 0.0% |
| `vit-mmse-ctor_bn` (`768→192 BN+GELU`) | **82.71%** (82.73 / 82.70) | 83.73% | 83.46% | 82.76% | 212.9 | 187.5 | 0.0% |
| `vit-mmse-ctor_priv` (`768→192 none+GELU`) | 80.98% (81.22 / 80.74) | 81.89% | 82.04% | 80.41% | 205.1 | 187.4 | 0.5% |
| `vit-mmse-base_identity` | 80.05% (80.00 / 80.10) | 80.05% | 80.75% | 80.75% | 364.8 | 364.8 | 0.0% |
| `vit-sigreg-ctor_bn` (`768→192 BN+GELU`) | **82.22%** (82.17 / 82.27) | 81.55% | 80.04% | 79.17% | 114.1 | 53.5 | 1.2% |
| `vit-sigreg-base_d384` (collapsed frozen `D=384`) | 30.24% (32.66 / 27.82) | 30.32% | 17.45% | 17.43% | 68.3 | 68.4 | 68.4% |

- **Caveats:** `vit-sigreg-ctor_bn` vs `vit-sigreg-base_d384` (`+51.97 pp`) compares a healthy bundled constructor head against a collapsed baseline (below matched 0-epoch `vit-random_init` `48.90%` linear / `32.46%` k-NN; see Section 3.4 below) — report as collapse avoidance, not a pure width gain. `vit-mmse-base_ref_mlp2_bn256` (`+1.35 pp [+0.59, +2.06]` over `ctor_bn`) changes depth, hidden width, output width, activation, and hidden bias simultaneously (deconfounded in Section 3.4).

### 3.4 Follow-Up Vision Deconfounding (`#60` `H6a` & `#61` `H6b`, `h6_vision_metrics.json`, Seeds `81, 82`)

| Cohort | Arm | `H_lin` (s81 / s82) | `Z_lin` (s81 / s82) | `H_knn` (s81 / s82) | `H_knnz` | `H_RM` | `H_E2` | `Z_var` | Clip |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `H6` (new) | `vit-random_init` (matched 0-ep control) | **48.90%** (48.59 / 49.22) | 48.90% (48.59 / 49.22) | 32.46% (32.33 / 32.59) | 33.59% | 73.5 | 384.0 | 0.704 | — |
| Stage 4.2b | `vit-sigreg-base_d384` (frozen `rand_orth 384→384`) | **30.24%** (32.66 / 27.82) | 30.32% (32.84 / 27.80) | 17.45% (19.29 / 15.62) | 17.36% | 68.3 | — | — | 68.4% |
| `H6` (new) | `vit-sigreg-rand_orth_d192` (frozen `rand_orth 384→192`) | **55.77%** (56.31 / 55.24) | 54.06% (54.57 / 53.55) | 46.97% (47.54 / 46.39) | 47.48% | 65.2 | 324.9 | 0.875 | 6.9% |
| Stage 4.2b | `vit-sigreg-ctor_bn` (`768 BN+GELU → 192`) | **82.22%** (82.17 / 82.27) | 81.55% (81.53 / 81.58) | 80.04% (79.95 / 80.13) | 80.31% | 114.1 | — | — | 1.2% |
| `H6` (new) | `vit-sigreg-bn_d384` (`768 BN+GELU → 384`) | **82.42%** (81.30 / 83.54) | 82.10% (82.04 / 82.17) | 80.11% (79.64 / 80.59) | 80.43% | 108.2 | 395.4 | 1.023 | 1.3% |
| Stage 4.2b | `vit-mmse-ctor_bn` (`768 BN+GELU → 192`, `d=1`) | **82.71%** (82.73 / 82.70) | 83.73% (83.75 / 83.72) | 83.46% (83.29 / 83.64) | 83.66% | 212.9 | — | — | 0.0% |
| `H6` (new) | `vit-mmse-bn_h2048_d1` (`2048 BN+GELU → 192`, `d=1`) | **82.65%** (82.75 / 82.55) | 84.00% (84.18 / 83.82) | 83.96% (83.95 / 83.97) | 84.18% | 207.9 | 380.0 | 1.001 | 0.0% |
| `H6` (new) | `vit-mmse-bn_h2048_d2` (`2048→2048 BN+GELU → 192`, `d=2`) | **83.80%** (83.90 / 83.69) | **84.47%** (84.66 / 84.28) | **84.22%** (84.36 / 84.08) | **84.94%** | 179.3 | 386.8 | 1.079 | 0.0% |
| Stage 4.2b | `vit-mmse-base_ref_mlp2_bn256` (`2048→2048 BN+ReLU → 256`, `d=2`) | **84.06%** (84.69 / 83.44) | 83.92% (83.97 / 83.87) | 83.91% (83.85 / 83.97) | 84.62% | 185.8 | — | — | 0.0% |

- **`H6a` (`#60`) paired contrasts (`H_lin`, 10k image bootstrap conditional on seeds `81, 82`; all 2×2 contrasts cross-cohort):**
  - Simple width effect in frozen `rand_orth` (`D192 − D384`): **`+25.53 pp [+24.11, +26.97]`** (`s81 +23.64 [+21.86, +25.43]`, `s82 +27.41 [+25.61, +29.25]`), rescuing `rand_orth` from `−18.66 pp [−20.05, −17.22]` below `vit-random_init` to `+6.87 pp [+5.49, +8.19]` above `vit-random_init` (`clip 68.4% → 6.9%`, `Z_var=0.875`). Consistent with norm-budget pressure and adding a 192-D linear nullspace (mechanism not isolated; `H_E2` and `Z_var` were not logged for archived Stage 4.2b arms).
  - Simple width effect in trainable `BN+MLP` (`D192 − D384`): **`−0.20 pp [−0.96, +0.52]`** (`s81 +0.87 [−0.23, +1.94]`, `s82 −1.27 [−2.29, −0.28]`; `Z_lin −0.55 pp [−1.21, +0.11]`): no cliff at `D=384` (`Z_var=1.023`, `clip=1.28%`), while any `~1 pp` difference between `D=192` and `D=384` is unresolved on 2 seeds.
  - Simple head effect (`BN+MLP − rand_orth`, bundling hidden `BN`, `GELU`, and learned scale): **`+26.45 pp [+25.07, +27.81]`** at `D=192` (`s81 +25.86`, `s82 +27.03`) and **`+52.18 pp [+50.80, +53.57]`** at `D=384` (`s81 +48.64`, `s82 +55.72`); interaction `DiD (BN192 − BN384) − (RO192 − RO384) = −25.73 pp [−27.34, −24.15]` (`s81 −22.78`, `s82 −28.69`). Attribution is path-dependent (`width-first: +25.53, +26.45` vs `head-first: +52.18, −0.20`).
- **`H6b` (`#61`) paired contrasts (`H_lin` / `Z_lin`, 10k image bootstrap conditional on seeds `81, 82`):**
  - **Same-cohort, seed-paired, matched-init depth step (`bn_h2048_d2 − bn_h2048_d1`, differing Spot resume histories; `+4.2M` head params, `5.4M` vs `1.2M`):** **`H_lin +1.15 pp [+0.41, +1.90]`** (`s81 +1.15 [+0.08, +2.19]`, `s82 +1.15 [+0.05, +2.19]`; `+45` val images on each seed), `Z_lin +0.47 pp [−0.15, +1.10]` (`s81 +0.48`, `s82 +0.46`), `H_knn_raw +0.26 pp`, `H_knn_zstd +0.76 pp`, `H_RM 207.9 → 179.3`.
  - **Cross-cohort descriptive width step (`bn_h2048_d1 − ctor_bn`):** **`H_lin −0.06 pp [−0.80, +0.69]`** (`s81 +0.03 [−1.02, +1.10]`, `s82 −0.15 [−1.22, +0.92]`) — widening alone did not close the `H_lin` gap (descriptive point estimates on `H_knn_raw +0.50 pp` and `Z_lin +0.27 pp [−0.36, +0.89]` were mildly positive).
  - **Cross-cohort descriptive total & residual vs `base_ref_mlp2_bn256`:** `bn_h2048_d2 − ctor_bn` `H_lin = +1.08 pp [+0.32, +1.87]` (`s81 +1.17`, `s82 +0.99`, closing `1.083 / 1.350 ≈ 80%` of the mean gap; per-seed `~60%` / `~134%`), leaving a mixed-sign residual `base_ref − bn_h2048_d2 = +0.27 pp [−0.48, +1.01]` (`s81 +0.79`, `s82 −0.25`) that mixes `D=256`, `ReLU`, hidden `bias=True`, and run cohort. On `Z_lin` (`84.47%` vs `83.92%`, residual `−0.55 pp [−1.17, +0.09]`) and k-NN (`H_knn_raw 84.22%` vs `83.91%`, `H_knn_zstd 84.94%` vs `84.62%`), `bn_h2048_d2` is comparable to the reference.
  - **Readout & untested-cell caveats:** At `d=1`, `head_Z` linear probe (`84.00%`) beat `encoder_H` (`82.65%`) on both seeds and slightly exceeded `d2` `encoder_H` (`83.80%`), so the `+1.15 pp` depth gain applies specifically when deploying `encoder_H` with a linear probe (while `H` leads `Z` on k-NN). `(H=768, d=2)` was not run, leaving width×depth interaction untested.

## 4. Compute & Independent Review Provenance

- **Active Spot H100 compute:** Stage 1 + Stage 2 + SIGReg diagnostic (~`$21.6`); Stage 4 active training `12.05` GPU-h (`6.07` BGE + `2.73` scr384 + `3.25` Vision) + `~0.95` GPU-h eval (`~13.0` GPU-h active); `H6a`+`H6b` Vision deconfounding `7997.9s` (`2.22` GPU-h net, incl. `179.5s` eval; `~3.7` GPU-h / `~$6.5` billed including 5 Spot preemptions).
- **Mandatory 3-model Independent Panel Reviews (#1–#7):** All stages reviewed by **Codex Astra High** (`gpt-6.3-astra`), **Claude Opus High** (`opus` high effort), and **agy Neon High** (`Gemini Neon (High)`). Panel Review #5 voted 2–1 (`Opus`: `inconclusive`, `Neon`: `inconclusive`, `Astra`: `supported` with caveats) to close `#55` as `inconclusive` with named supported sub-claims. Panel Review #6 approved PR #59's unified mental-model refactor (`388f764`). Panel Review #7 (pre-launch + post-run for `#60` and `#61`) unanimously returned `GO WITH MINOR FIXES` (all tightening edits applied above before commit and issue closure).
