# Projector-Free & `d_1`-Free 3-Modality SSL Tournament — Unified Results & Analysis

**Branch:** `feat/projector-free-d1free-losses` (`stable-ssl-losses`)  
**Losses:** [`losses/projector_free.py`](../../../losses/projector_free.py) (`split_camr`, `split_soft_nsr`, `dual_spectral_camr`, `xfit_reliability`, `split_ai_camr`)  
**Formal Verification:** [`lean/StableSSL/ProjectorFree.lean`](../../../lean/StableSSL/ProjectorFree.lean) (`lake build`: `6,383` jobs, `0` errors, `0` warnings, `0 sorry`, axioms `[propext, Classical.choice, Quot.sound]`; per-mode scalar derivative & matrix diversity bounds)  
**Machine-Readable Artifacts:** [`metrics_summary.json`](metrics_summary.json) (all 2-seed aggregate metrics and controls) and [`paired_bootstrap_cis.json`](paired_bootstrap_cis.json) (all paired 95% evaluation-unit bootstrap CIs, exact RNG seeds and draw counts)  
**Total Compute:** **`112` GPU training runs** (`16` Vision + `30` Text `[20 val + 10 retrained test]` + `42` 1D Time-Series P0 `[22 Mixed + 20 Step 3 Synthetic/Real]` + `24` 12-lead ECG PTB-XL `[16 Fold-9 5k + 8 retrained Fold-10 5k]`, excluding the 6-run 2,500-step ECG pilot) on `1× H100 80GB`.

> **Uncertainty convention:** All `±` values report 2-seed sample standard deviation (`ddof = 1`, seeds `42, 43`). All paired 95% bootstrap CIs resample evaluation units (images, matched text blocks, time-series clusters, or unique patients) at fixed training seeds (`n = 2`), quantifying evaluation-unit uncertainty rather than training-seed variance. A 95% CI spanning zero indicates an inconclusive difference, not proof of equivalence.

---

## 1. Executive Summary & Core Scientific Findings

Across **3 modalities** (**Vision**, **Text**, and **Time Series** `[1D P0 + 12-lead clinical ECG PTB-XL]`), **at least one projector-free objective (`proj = nn.Identity()`) outperforms direct `MMSE-LW` (`mmse_lw_direct`) on primary metrics in every modality**, and specific projector-free losses match or beat strong MLP-projected baselines on Vision, 1D Time-Series `UCR-12`, and 12-lead ECG k-NN. However, **no single projector-free loss dominates all modalities or readouts**:

1. **Cross-Modal Split Between Fixed Coordinate Buffers (`Split-CAMR` / `Split-Soft-NSR`) and `d_1`-Free Cross-Fitted Reliability (`CrossFitReliabilityLoss`):**
   - **From-scratch Vision (`ViT-S/8`, ImageNette 400 ep):** `split_camr_half` achieves **`89.25 ± 0.04%` Last-4 L2 / `86.27 ± 0.36%` k-NN** — outperforming live `mmse_lw_bn_mlp` (`88.17% / 85.29%`) by **`+1.08 pp [+0.38, +1.75]`** (extended `C` grid; `+0.48 pp [-0.31, +1.27]` on legacy `C` grid), **`+0.98 pp [+0.23, +1.76]` k-NN**, and **`+1.66 pp [+0.93, +2.39]` `L12` L2**, and beating `mmse_lw_direct` (`85.10%`) by **`+4.15 pp [+3.35, +5.03]`**, with `0.00%` `L12` pre-LN `>3×` spikes. `split_camr_quarter` (`88.69% / 85.83%`) is `#2`. Both `xfit_rel_*` arms tie `mmse_lw_direct` on L2 (`84.96–84.98%`) but trail `split_camr_half` by `-4.27` to `-4.29 pp` L2 and `-5.44` to `-8.85 pp` k-NN.
   - **Warm-start Text (`BERT-base`, `langotime/stable-ssl-losses-text`):** All five fixed-split Diff-KB objectives collapse BERT's `RankMe` (`17.6–100.9` vs step-0 `141.0`) and degrade cross-modal `Mantis R@10` to `22.9–53.2%` on `val`. In contrast, **`d_1`-free `xfit_rel_rank`** expands `RankMe` to `388.0`, beats `mmse_lw_direct` on held-out `test` by **`+4.83 pp [+3.66, +6.15]` `T2P R@1`** (`95.80%` vs `90.97%`) and **`+2.39 pp [+0.95, +3.83]` `Mantis R@10`** (`70.90%` vs `68.51%`), and sits `-0.95 pp [-2.61, +0.59]` from `mmse_lw_bn_mlp` (`71.85%`) on pooled `Mantis R@10` (`Familiar 76.22 ± 3.11%` vs `75.44%`, `Novel 65.58 ± 0.07%` vs `68.26%`; `BN-MLP` still leads overall on `T2P R@1`, `Novel`, and `FFT`).
   - **Time Series — 1D P0 (34 tasks, `Mixed` final test):** Three projector-free arms top `UCR-12` (`split_ai_camr_radii 92.66%`, `split_soft_nsr_quarter 91.77%`, `split_camr_half 91.43%` vs `PUB:logdet_snr 91.30%` and `PUB:mmse_lw 90.63%`; note `split_camr_half` seeds span `90.25–92.60%` and `split_ai_camr_radii` was not a Step-3 finalist). On `Rare` F1 (`L8` mean), `split_soft_nsr_quarter` (`57.69%`) beats `mmse_lw_direct` (`51.42%`) by **`+6.27 pp [+3.51, +9.01]`** and matches `PUB:mmse_lw` (`57.60%`, `+0.09 pp [-2.39, +2.43]`), while still trailing the strongest published projected contrastive baseline **`PUB:infonce` (`67.94%`) by `-10.25 pp`** and `PUB:visreg` (`59.99%`).
   - **Time Series — 12-Lead Clinical ECG (`PTB-XL Fold 10` locked `test`, `N = 1,904` unique patients):** Both `split_camr_quarter` (`L8` k-NN `0.8864`, `+1.81 pp [+1.24, +2.45]` vs `mmse_lw_ln_mlp` `0.8683`) and `xfit_rel_rank` (`L8` k-NN `0.8838`, `+1.55 pp [+1.03, +2.08]`; `L6` k-NN `0.8879`, `+1.03 pp [+0.61, +1.47]`) significantly beat `mmse_lw_ln_mlp` on cosine k-NN. Crucially, widening the free buffer on Fold 9 (`50% -> 75%`, `split_camr_half -> split_camr_quarter`) cut `L8` pre-LN `>3×` spikes from `98.3%` to `10.7%` (`11.0%` on Fold 10 vs `98.7%` for `mmse_lw_direct`, a `9×` reduction vs direct `MMSE-LW`, though still well above `mmse_lw_ln_mlp`'s `0.1%`).
2. **Suggestive Empirical Evidence (and Confounds) for the Free Nuisance Buffer (`h_2_free`):**
   - In a separate `dev`-tuned `L8` block readout on P0 `Mixed` final test (Table 4b; distinct protocol from Table 4a's fixed primary `reg`), asymmetric `25%/75%` splits put substantially higher `Rare` F1 in `h_2_free` (`192d`) than in `h_1_inv` (`64d`): `split_soft_nsr_quarter` `58.13%` vs `47.30%` (`+10.83 pp`) and `split_camr_quarter` `55.40%` vs `48.87%` (`+6.53 pp`). However, the `3×` width asymmetry (`192d` vs `64d`) confounds block capacity, and symmetric `128d / 128d` splits are mixed (`split_ai_camr_radii +3.74 pp`, but **`split_camr_half -2.22 pp`** and **`split_camr_xview -1.53 pp`**).
   - Direct ablation `split_camr_half` vs `split_camr_unsplit` (`d_1 = 256`, no `h_2`) improves `Rare` F1 (`+2.88 pp`), `UCR-12` (`+1.90 pp`), and `Sine` MAE (`-2.32`), while worsening `BOOM` MAE (`14.50 -> 15.95`).
3. **Honest Limits & Failure Modes:**
   - **Below-random `L8` linear probes on 12-lead ECG without a projector:** On Fold 9 (`random_init` `L8` Super-5 = `0.8524`), `dual_spectral_camr` (`0.7575`), `xfit_rel_sg` (`0.8020`), and `split_camr_half` (`0.8277`) all fall **below random initialization** at `L8` (`PR_c = 293–304`). On Fold 10 (`random_init` `L8` Super-5 = `0.8454`, `L8` AFIB = `0.8670`), all projector-free arms still trail `mmse_lw_ln_mlp` on `L8` linear Super-5 (`-1.52` to `-4.43 pp`, narrowing to **`-0.56` to `-0.86 pp`** at `L6`), `xfit_rel_rank` `L8` AFIB (`0.8504`) is below `random_init` (`0.8670`) and `FFT` (`0.8681`), and `mmse_lw_direct` `L6` AFIB (`0.8680`) is below `random_init` (`0.8753`).
   - **Continuous forecasting (`BOOM` / `CauKer`) and `Sine` MAE on P0:** Projected `PUB:mmse_lw` retains a clear edge (`Sine 5.22` vs `6.55` for `split_soft_nsr_quarter`; `BOOM 15.30` vs `16.63`). On `BOOM`, `mmse_lw_direct` (`17.35`) is worse than `random` (`16.58`) and `split_soft_nsr_quarter` (`16.63`) does not beat `random`.

---

## 2. Modality 1 — Vision (`ImageNette` 400 Epochs, `ViT-S/8`, `D = 384`, 2 Seeds)

**Setup:** Balanced ImageNette (`9,469` train / `3,925` test; no separate validation split, so rankings below are exploratory), `ViT-S/8` from scratch, `B = 256`, `V = 4` global crops, `400` epochs, `lr = 1e-3`, seeds `[42, 43]`, `proj_norm = "identity"` (`D = 384`) for 7 projector-free arms + live `mmse_lw_bn_mlp` (`D = 256` BN-MLP) anchor (`16` runs).

| Arm | Head | Last-4 L2 Ext (%) | Last-4 L2 Legacy (%) | Raw k-NN Last-4 (%) | `L12` PR_c | `L12` RankMe | `L12` Pre-LN `>3×` | Clip % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`split_camr_half`** | `Identity` | **89.25 ± 0.04** | **88.90** | **86.27 ± 0.36** | 79.5 | 76.3 | **0.00%** | 0.03% |
| **`split_camr_quarter`** | `Identity` | **88.69 ± 0.04** | 88.43 | **85.83 ± 0.07** | 93.8 | 107.5 | **0.00%** | 0.04% |
| `mmse_lw_bn_mlp` (anchor) | `BN-MLP` | 88.17 ± 0.38 | 88.42 | 85.29 ± 0.31 | 93.5 | 245.5 | 0.05% | 0.00% |
| `split_camr_xview` | `Identity` | 86.55 ± 0.18 | 86.48 | 85.66 ± 0.36 | 176.1 | 144.6 | 0.03% | 0.01% |
| `dual_spectral_camr` (`d_1`-free) | `Identity` | 86.55 ± 0.79 | 86.29 | 83.81 ± 0.05 | 76.9 | 112.4 | 0.08% | 0.07% |
| `mmse_lw_direct` | `Identity` | 85.10 ± 0.29 | 85.21 | 82.45 ± 0.79 | 273.6 | 362.2 | 0.00% | 0.00% |
| `xfit_rel_sg` (`d_1`-free) | `Identity` | 84.98 ± 0.63 | 85.08 | 80.83 ± 0.70 | 200.6 | 271.3 | 0.03% | 0.19% |
| `xfit_rel_rank` (`d_1`-free) | `Identity` | 84.96 ± 0.77 | 84.96 | 77.41 ± 0.34 | 193.7 | 261.4 | 0.79% | 0.01% |

**Paired Image Bootstrap 95% CIs (`N = 3,925`, `B = 2,000`, `seed = 42`, 2-seed avg; archived in `paired_bootstrap_cis.json`):**
- `split_camr_half` vs `mmse_lw_bn_mlp`: Last-4 L2 ext **`+1.08 pp [+0.38, +1.75]`** (legacy `C` grid: `+0.48 pp [-0.31, +1.27]`), k-NN **`+0.98 pp [+0.23, +1.76]`**, `L12` L2 **`+1.66 pp [+0.93, +2.39]`**.
- `split_camr_half` vs `mmse_lw_direct`: Last-4 L2 ext **`+4.15 pp [+3.35, +5.03]`**, k-NN **`+3.82 pp [+2.93, +4.75]`**, `L12` L2 **`+6.23 pp [+5.32, +7.16]`**.
- `split_camr_quarter` vs `mmse_lw_bn_mlp`: Last-4 L2 ext `+0.52 pp [-0.17, +1.21]` (legacy: `+0.01 pp [-0.79, +0.83]`), k-NN `+0.55 pp [-0.20, +1.26]`, `L12` L2 **`+1.92 pp [+1.18, +2.69]`**.
- `dual_spectral_camr` vs `mmse_lw_direct`: Last-4 L2 ext **`+1.45 pp [+0.64, +2.31]`**, k-NN **`+1.36 pp [+0.45, +2.27]`**, `L12` L2 **`+3.94 pp [+3.07, +4.82]`**.
- `xfit_rel_sg` / `xfit_rel_rank` vs `mmse_lw_direct`: Last-4 L2 ext `-0.11 pp [-0.83, +0.66]` / `-0.14 pp [-0.80, +0.56]`, k-NN `-1.62 pp [-2.47, -0.75]` / `-5.03 pp [-5.92, -4.17]`.

---

## 3. Modality 2 — Text (`langotime/stable-ssl-losses-text`, Warm-Start `BERT-base`, `D = 768`, 2 Seeds)

**Setup:** Public pinned synthetic text release (`MANIFEST_SHA256 = dedd873ca...`; `20,000` SSL groups, `2,000` linear fit pairs, `1,024` `val`, `1,024` held-out `test` in `256` matched blocks; `0` paired neural training examples, `0` calibration pairs). `BERT-base` warm-start, `B = 128`, `V = 8` (`2` global + `6` local), `1,000` steps, `bb_lr = 3e-5`, seeds `[42, 43]`. `Mantis R@10`, `Fam R@10`, `Nov R@10`, and `FFT R@10` average `technical_to_*` and `plain_to_*` directions. All 10 arms screened on `val` (`20` runs); top 5 by `val` `Mantis R@10` retrained with identical seeds and evaluated on held-out `test` (`10` runs).
**Untrained / lexical controls (`test`):** step-0 `BERT-base` achieves `T2P R@1 = 11.33%`, `T2P R@10 = 38.87%`, `RankMe = 141.0`; training-only `TF-IDF` achieves `T2P R@10 = 63.77%`.

### 3a. Validation Screen (`val`, all 10 arms × 2 seeds)

| Arm | Head | `T2P R@1` (%) | `T2P R@10` (%) | `Mantis R@10` (%) | `Fam R@10` (%) | `Nov R@10` (%) | `FFT R@10` (%) | RankMe | Clip % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mmse_lw_bn_mlp` (anchor) | `BN-MLP` | **97.22 ± 0.07** | **99.95 ± 0.07** | **70.00 ± 0.17** | **71.68** | **68.31** | **20.34 ± 0.86** | 226.8 | 0.00% |
| **`xfit_rel_rank` (`d_1`-free)** | `Identity` | 95.07 ± 0.07 | 99.12 ± 0.28 | 67.87 ± 0.35 | 70.12 | 65.62 | 19.36 ± 0.66 | **395.2** | 0.00% |
| `mmse_lw_direct` | `Identity` | 87.89 ± 1.10 | 97.71 ± 0.07 | 66.36 ± 0.90 | 67.43 | 65.28 | 17.09 ± 0.76 | 280.0 | 0.00% |
| `xfit_rel_sg` (`d_1`-free) | `Identity` | 88.48 ± 0.00 | 99.22 ± 0.00 | 64.58 ± 0.03 | 67.14 | 62.01 | 19.92 ± 1.10 | 359.7 | 0.00% |
| `dual_spectral_camr` (`d_1`-free) | `Identity` | 81.59 ± 0.21 | 98.68 ± 0.07 | 59.45 ± 0.24 | 60.16 | 58.74 | 18.48 ± 0.03 | 204.3 | 0.00% |
| `split_camr_quarter` | `Identity` | 62.89 ± 2.49 | 99.71 ± 0.14 | 53.20 ± 3.42 | 53.08 | 53.32 | 13.75 ± 1.69 | 93.7 | 0.00% |
| `split_camr_xview` | `Identity` | 51.66 ± 4.01 | 97.80 ± 0.21 | 42.02 ± 1.90 | 42.48 | 41.55 | 8.67 ± 1.69 | 100.9 | 0.70% |
| `split_soft_nsr_quarter` | `Identity` | 87.79 ± 2.21 | 99.32 ± 0.55 | 36.77 ± 0.48 | 36.52 | 37.01 | 12.52 ± 0.03 | 21.9 | 0.00% |
| `split_soft_nsr_half` | `Identity` | 90.04 ± 0.83 | 99.56 ± 0.07 | 36.33 ± 0.07 | 36.67 | 35.99 | 12.60 ± 0.35 | 17.6 | 0.00% |
| `split_camr_half` | `Identity` | 42.58 ± 0.55 | 96.29 ± 0.41 | 22.85 ± 0.83 | 23.54 | 22.17 | 4.10 ± 0.21 | 18.1 | 0.00% |

### 3b. Held-Out `test` Unlock (5 `val`-selected finalists × 2 retrained seeds)

| Arm | Head | `T2P R@1` (%) | `T2P R@10` (%) | `Mantis R@10` (%) | `Fam R@10` (%) | `Nov R@10` (%) | `FFT R@10` (%) | RankMe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mmse_lw_bn_mlp` (anchor) | `BN-MLP` | **97.71 ± 0.07** | **100.00 ± 0.00** | **71.85 ± 0.45** | 75.44 ± 0.48 | **68.26 ± 0.41** | **20.07 ± 0.21** | 224.9 |
| **`xfit_rel_rank` (`d_1`-free)** | `Identity` | 95.80 ± 0.41 | 99.32 ± 0.00 | 70.90 ± 1.59 | **76.22 ± 3.11** | 65.58 ± 0.07 | 18.68 ± 0.17 | **388.0** |
| `xfit_rel_sg` (`d_1`-free) | `Identity` | 89.45 ± 0.00 | 99.02 ± 0.14 | 68.55 ± 0.76 | 74.95 ± 0.07 | 62.16 ± 1.59 | 18.07 ± 0.83 | 360.6 |
| `mmse_lw_direct` | `Identity` | 90.97 ± 1.73 | 98.05 ± 0.00 | 68.51 ± 0.07 | 72.61 ± 0.35 | 64.40 ± 0.21 | 17.29 ± 0.21 | 280.7 |
| `dual_spectral_camr` (`d_1`-free) | `Identity` | 86.28 ± 0.48 | 98.10 ± 0.21 | 63.28 ± 0.62 | 67.24 ± 0.35 | 59.33 ± 1.59 | 17.41 ± 0.10 | 208.6 |

**Paired Matched-Block Bootstrap 95% CIs (`256` blocks, `B = 2,000`, `seed = 42`, 2-seed avg; archived in `paired_bootstrap_cis.json`):**
- `xfit_rel_rank` vs `mmse_lw_direct`: **`T2P R@1 +4.83 pp [+3.66, +6.15]`**, **`Mantis R@10 +2.39 pp [+0.95, +3.83]`**, `FFT R@10 +1.39 pp [-0.24, +3.03]`.
- `xfit_rel_rank` vs `mmse_lw_bn_mlp`: `Mantis R@10 -0.95 pp [-2.61, +0.59]` (CI spans zero; `BN-MLP` remains ahead on `Novel` `68.26%` vs `65.58%` and `T2P R@1 -1.90 pp [-2.93, -0.93]`, while `FFT R@10 -1.39 pp [-2.95, +0.20]`).

---

## 4. Modality 3 — Time Series: Benchmark A (`1D Time-Series P0`, Steps 0–3, 34 Tasks)

**Setup:** Native `LeJEPA` on `LeNEPA` (`cafefdb`, `ViT-XS`, `D = 256`, `B = 256`, `V = 3`, `5,000` updates, `allow_tf32 = False`, seeds `[42, 43]`) with bit-identical P0 backbone init followed by `model.proj = nn.Identity()`. Step 1 trained `11` projector-free arms on `Mixed` (`22` runs; test features were extracted at train time alongside `dev` features, but only `dev` splits were scored for selection). Based on Step 1 `dev` mean rank across 7 task families (`#1 split_camr_half`, `#2 split_soft_nsr_quarter`, `#3 xfit_rel_sg`), plus cross-modal Text winner `xfit_rel_rank` (`#2` `dev` Sine/Balanced) and direct baseline `mmse_lw_direct`, Step 3 trained these `5` arms on `Synthetic` and `Real` (`20` runs). Final Step 2 scored all `42` arms + `20` `-2500` exposure controls on the frozen 34-task test bank alongside all `10` published projected P0 losses (`PUB:*`, `256 -> LN -> 64` projector).

### 4a. `Mixed` Regime Final Test Comparison — All 11 Projector-Free + All 10 Published P0 Losses (`L8` mean primary, fixed P0 `reg`, 2-seed avg)

| Arm (`Mixed`, `5,000` steps) | Head | `UCR-12` (%) | `Balanced` (%) | `Rare` F1 (%) | `Noise` (%) | `Sine` MAE ↓ | `BOOM` MAE ↓ | `CauKer` MAE ↓ | `SpikeT` MAE ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`split_ai_camr_radii`** | `Identity` | **92.66** | 96.37 | 52.14 | 79.51 | 8.547 | 15.668 | 1.062 | 0.188 |
| **`split_soft_nsr_quarter`** | `Identity` | 91.77 | 95.69 | 57.69 | 81.90 | 6.553 | 16.632 | 1.074 | 0.192 |
| **`split_camr_half`** | `Identity` | 91.43 | 95.10 | 52.52 | 79.00 | 7.173 | 15.948 | 1.093 | 0.197 |
| `PUB:logdet_snr` | `LN-64` | 91.30 | 96.27 | 56.34 | 80.63 | 5.758 | 15.419 | 1.043 | 0.188 |
| **`PUB:infonce`** | `LN-64` | 90.97 | **96.76** | **67.94** | 81.12 | 8.427 | 16.388 | 1.035 | **0.183** |
| `PUB:mmse_lw` | `LN-64` | 90.63 | 96.27 | 57.60 | 80.23 | **5.219** | 15.304 | 1.038 | 0.188 |
| `PUB:cc_pr` | `LN-64` | 90.29 | 96.27 | 58.27 | **84.35** | 7.803 | 15.826 | 1.031 | 0.186 |
| `mmse_lw_direct` | `Identity` | 89.64 | 96.37 | 51.42 | 81.83 | 5.435 | 17.353 | 1.108 | 0.201 |
| `split_camr_quarter` | `Identity` | 89.56 | 95.78 | 53.33 | 80.00 | 7.671 | 16.361 | 1.071 | 0.193 |
| `split_camr_unsplit` (`d_1=256`) | `Identity` | 89.53 | 96.18 | 49.64 | 77.79 | 9.498 | **14.496** | 1.081 | 0.193 |
| `dual_spectral_camr` (`d_1`-free) | `Identity` | 89.14 | 95.49 | 48.74 | 76.44 | 9.517 | 15.330 | 1.104 | 0.198 |
| `xfit_rel_rank` (`d_1`-free) | `Identity` | 89.05 | 96.27 | 51.11 | 81.32 | 5.771 | 17.454 | 1.099 | 0.199 |
| `xfit_rel_sg` (`d_1`-free) | `Identity` | 89.05 | 95.69 | 50.96 | 80.74 | 5.994 | 17.054 | 1.096 | 0.198 |
| `split_camr_xview` | `Identity` | 88.21 | 94.90 | 50.01 | 80.98 | 9.552 | 16.874 | 1.096 | 0.201 |
| `PUB:visreg` | `LN-64` | 87.84 | 96.18 | 59.99 | 84.16 | 6.119 | 15.451 | 1.025 | 0.186 |
| `PUB:spherical_log_sigreg` | `LN-64` | 87.62 | 94.41 | 51.76 | 81.17 | 9.170 | 15.592 | 1.033 | 0.188 |
| `PUB:spherical_log_swd` | `LN-64` | 87.37 | 94.51 | 50.53 | 81.92 | 9.671 | 15.790 | 1.036 | 0.187 |
| `PUB:sigreg` | `LN-64` | 86.94 | 95.98 | 58.37 | 82.92 | 6.610 | 15.080 | 1.027 | 0.187 |
| `PUB:shared_gaussianization` | `LN-64` | 86.16 | 94.80 | 50.76 | 83.13 | 9.248 | 15.689 | **1.017** | 0.186 |
| `PUB:angular_log_mmd` | `LN-64` | 85.25 | 95.20 | 52.11 | 83.68 | 8.599 | 15.870 | 1.028 | 0.189 |
| `sigreg_direct` | `Identity` | 83.27 | 96.18 | 50.63 | 83.59 | 7.504 | 14.512 | 1.023 | 0.187 |
| `random` (init control) | — | 83.11 | 89.12 | 50.94 | 76.92 | 13.837 | 16.581 | 1.083 | 0.191 |

**Paired Cluster-Bootstrap 95% CIs (`L8` mean, `B = 2,000`, `seed = 41825`, 2-seed avg; archived in `paired_bootstrap_cis.json`):**
- `split_soft_nsr_quarter` vs `mmse_lw_direct`: **`Rare` `+6.27 pp [+3.51, +9.01]`**, `BOOM -0.72 [-1.10, -0.41]` (both arms remain at/above `random`'s `16.58`), `Balanced -0.69 pp [-1.76, +0.29]`, `Sine +1.12 [+0.49, +1.77]`.
- `split_soft_nsr_quarter` vs `PUB:mmse_lw`: `Rare +0.09 pp [-2.39, +2.43]` (CI spans zero; still `-10.25 pp` behind `PUB:infonce` `67.94%`), `Balanced -0.59 pp [-1.67, +0.49]`, `Sine +1.33 [+0.83, +1.84]`, `BOOM +1.33 [+1.09, +1.58]`.
- `split_ai_camr_radii` vs `mmse_lw_direct`: `BOOM -1.69 [-2.07, -1.31]`, `UCR-12 +3.02 pp` (`92.66%` vs `89.64%`), `Rare +0.72 pp [-2.02, +3.42]`, `Sine +3.11 [+2.42, +3.75]`.
- `split_camr_half` vs `mmse_lw_direct`: `BOOM -1.41 [-1.82, -1.03]`, `UCR-12 +1.79 pp`, `Rare +1.10 pp [-1.31, +3.46]`, `Balanced -1.27 pp [-2.45, -0.29]`.

### 4b. Separate `dev`-Tuned `h_1_inv` vs `h_2_free` Block Readout (`L8` mean, `Mixed` final test, 2-seed avg)

> **Protocol note:** Unlike Table 4a (which uses P0's fixed primary regularization), Table 4b independently selects `reg ∈ {0.01, 0.1, 1, 10, 100}` on `dev` per block (`full`, `h_1_inv`, `h_2_free`). Do not compare `full` entries here directly against Table 4a `PUB:*` rows. Note also that `64/192` splits confound block width (`3×` wider `h_2`), whereas symmetric `128/128` splits are mixed.

| Split Arm (`d_1 / d_2`) | `UCR` (`full / h1 / h2`, %) | `Rare` F1 (`full / h1 / h2`, %) | `Sine` MAE (`full / h1 / h2` ↓) |
| --- | --- | --- | --- |
| `split_soft_nsr_quarter` (`64 / 192`) | `90.82 / 87.04 / 89.16` | `60.24 / 47.30 / 58.13` (`+10.83 pp` in `h_2`) | `6.55 / 8.35 / 10.14` |
| `split_camr_quarter` (`64 / 192`) | `88.79 / 85.80 / 88.96` | `57.33 / 48.87 / 55.40` (`+6.53 pp` in `h_2`) | `7.43 / 10.62 / 9.42` |
| `split_ai_camr_radii` (`128 / 128`) | `88.70 / 87.82 / 89.06` | `58.63 / 49.82 / 53.56` (`+3.74 pp` in `h_2`) | `7.32 / 8.59 / 10.51` |
| `split_camr_half` (`128 / 128`) | `88.19 / 87.48 / 88.49` | `58.21 / 50.45 / 48.23` (`-2.22 pp` in `h_2`) | `6.95 / 8.41 / 14.18` |
| `split_camr_xview` (`128 / 128`) | `87.99 / 87.76 / 87.42` | `53.73 / 48.48 / 46.95` (`-1.53 pp` in `h_2`) | `9.55 / 8.81 / 22.74` |

### 4c. Step 3 — `Mixed` vs `Real` vs `Synthetic` Without a Projector (2-seed avg)

| Arm | `UCR-12` (`Mixed / Real / Synth`, %) | `Rare` F1 (`Mixed / Real / Synth`, %) | `Sine` MAE (`Mixed / Real / Synth` ↓) | `Mixed − Real` (`UCR-12`) |
| --- | --- | --- | --- | ---: |
| `split_camr_half` | `91.43 / 88.05 / 92.54` | `52.52 / 58.39 / 52.95` | `7.17 / 7.58 / 7.47` | **+3.38 pp** |
| `split_soft_nsr_quarter` | `91.77 / 90.59 / 92.42` | `57.69 / 61.04 / 51.95` | `6.55 / 7.21 / 6.65` | **+1.17 pp** |
| `xfit_rel_rank` | `89.05 / 87.29 / 89.23` | `51.11 / 57.08 / 52.96` | `5.77 / 6.48 / 5.32` | **+1.76 pp** |
| `xfit_rel_sg` | `89.05 / 90.77 / 90.64` | `50.96 / 54.64 / 50.22` | `5.99 / 7.07 / 5.40` | `-1.72 pp` |
| `mmse_lw_direct` | `89.64 / 88.50 / 90.81` | `51.42 / 54.13 / 51.67` | `5.43 / 6.77 / 5.26` | **+1.14 pp** |
| `PUB:mmse_lw` (`LN-64`) | `90.63 / 86.90 / 89.49` | `57.60 / 62.96 / 56.09` | `5.22 / 7.55 / 5.27` | **+3.74 pp** |

Across all 6 arms, `Mixed > Real` holds on `UCR-12` (`5/6` arms; only `xfit_rel_sg` reverses) and `Sine` (`6/6`), whereas **`Real > Mixed` holds on `Rare` across all 6/6 rows** (matching the published projected P0 finding).

---

## 5. Modality 3 — Time Series: Benchmark B (`12-Lead Clinical ECG PTB-XL`, 5,000 Steps, 2 Seeds)

**Setup:** Public PTB-XL v1.0.3 (`125 Hz`, `L = 1,248`, `15,023` unique patients Folds 1–8 train; `1,942` unique patients Fold 9 `val`; `1,904` unique patients Fold 10 locked `test`, dropped before any I/O in `val` mode). `ViT-1D-Small` (`D = 384, L = 8, H = 6`), `B = 256`, `V = 4` contiguous crops (`32–48` patches), `5,000` steps, seeds `[42, 43]`. All 8 arms evaluated on Fold 9 (`16` runs); top 4 retrained with identical seeds and evaluated on Fold 10 (`8` runs).

### 5a. Fold 9 Validation Screen (`N = 1,942` unique patients, 5,000 steps, 2-seed avg, with controls)

| Arm / Control | Head | `L8` Sup5 | `L6` Sup5 | `L8` k-NN | `L6` k-NN | `L6` Diag-44 | `L8` AFIB | `L6` AFIB | `L8` PR_c | `L8` `>3×` | `L6` `>3×` | Clip % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Control: `voltage_only` (72d)* | — | 0.8031 | — | 0.7914 | — | 0.7425 | 0.8127 | — | — | — | — | — |
| *Control: `fft` (768d)* | — | 0.8420 | — | 0.8095 | — | 0.8223 | 0.8565 | — | — | — | — | — |
| *Control: `random_init` ViT-1D* | — | 0.8524 | 0.8586 | 0.7966 | 0.7847 | 0.8305 | 0.8783 | 0.8760 | 8.5 | 79.4% | 80.9% | — |
| `mmse_lw_ln_mlp` | `LN-MLP` | **0.9100** | **0.9141** | 0.8765 | 0.8865 | **0.8964** | **0.9541** | **0.9651** | 22.3 | **0.1%** | **0.1%** | 1.2% |
| **`split_camr_quarter`** | `Identity` | 0.8697 | 0.9081 | **0.8954** | **0.8963** | 0.8912 | 0.9462 | 0.9585 | 287.9 | 10.7% | 1.5% | **0.0%** |
| **`xfit_rel_rank`** (`d_1`-free) | `Identity` | 0.8890 | 0.9080 | 0.8901 | 0.8945 | 0.8835 | 0.8845 | 0.9276 | 293.8 | 97.7% | 0.1% | 0.1% |
| `xfit_rel_sg` (`d_1`-free) | `Identity` | 0.8020 | 0.9075 | 0.8894 | 0.8906 | 0.8864 | 0.8546 | 0.9423 | 304.2 | 79.3% | 0.4% | 0.0% |
| `dual_spectral_camr` | `Identity` | 0.7575 | 0.9062 | 0.8883 | 0.8914 | 0.8832 | 0.8269 | 0.9318 | 303.9 | 99.8% | 0.6% | 0.0% |
| `split_camr_half` | `Identity` | 0.8277 | 0.9060 | 0.8908 | 0.8929 | 0.8907 | 0.9128 | 0.9491 | 293.4 | 98.3% | 1.1% | 0.0% |
| `mmse_lw_direct` | `Identity` | 0.8965 | 0.9042 | 0.8871 | 0.8905 | 0.8838 | 0.8922 | 0.9101 | 258.0 | 98.7% | 0.2% | 0.0% |
| `shared_gauss_ln_mlp` | `LN-MLP` | 0.8892 | 0.8888 | 0.8605 | 0.8568 | 0.8412 | 0.8933 | 0.8934 | 24.8 | 0.7% | 1.2% | 0.0% |

### 5b. One-Time Locked Fold 10 Test (`N = 1,904` unique patients, 5,000 steps, 2 retrained seeds, with controls)

| Arm / Control | Head | `L8` Sup5 | `L6` Sup5 | `L8` k-NN | `L6` k-NN | `L6` Diag-44 | `L8` AFIB | `L6` AFIB | `L8` PR_c | `L8` `>3×` | `L6` `>3×` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Control: `voltage_only` (72d)* | — | 0.7907 | — | 0.7686 | — | 0.7474 | 0.7720 | — | — | — | — |
| *Control: `fft` (768d)* | — | 0.8353 | — | 0.7831 | — | 0.7934 | 0.8681 | — | — | — | — |
| *Control: `random_init` ViT-1D* | — | 0.8454 | 0.8456 | 0.7837 | 0.7781 | 0.8098 | 0.8670 | 0.8753 | 8.2 | 79.8% | 80.9% |
| `mmse_lw_ln_mlp` | `LN-MLP` | **0.9045** | **0.9081** | 0.8683 | 0.8776 | **0.9120** | **0.9325** | **0.9450** | 21.7 | **0.1%** | **0.2%** |
| **`split_camr_quarter`** | `Identity` | 0.8601 | 0.9025 | **0.8864** | 0.8874 | 0.9043 | 0.8988 | 0.9220 | 288.2 | 11.0% | 1.6% |
| **`xfit_rel_rank`** (`d_1`-free) | `Identity` | 0.8812 | 0.9021 | 0.8838 | **0.8879** | 0.8939 | 0.8504 | 0.9108 | 295.8 | 97.6% | 0.2% |
| `mmse_lw_direct` | `Identity` | 0.8893 | 0.8995 | 0.8785 | 0.8838 | 0.8844 | 0.8447 | 0.8680 | 260.4 | 98.7% | 0.3% |

**Paired Patient Bootstrap 95% CIs (`Fold 10`, `N = 1,904`, `B = 1,000`, `seed = 42`, 2-seed avg; archived in `paired_bootstrap_cis.json`):**
- `split_camr_quarter` vs `mmse_lw_ln_mlp`: **`L8` k-NN `+1.81 pp [+1.24, +2.45]`**, **`L6` k-NN `+0.98 pp [+0.52, +1.46]`**, `L6` Sup5 L2 `-0.56 pp [-0.92, -0.23]`, `L8` Sup5 L2 `-4.43 pp [-5.02, -3.84]`, `L6` AFIB `-2.30 pp [-3.88, -0.87]`.
- `split_camr_quarter` vs `mmse_lw_direct`: **`L6` AFIB `+5.40 pp [+3.21, +7.96]`** (note `mmse_lw_direct` `0.8680` is below `random_init` `0.8753`), **`L8` k-NN `+0.79 pp [+0.43, +1.17]`**, **`L6` k-NN `+0.36 pp [+0.03, +0.69]`**, `L6` Sup5 L2 `+0.30 pp [-0.03, +0.70]`, `L8` Sup5 L2 `-2.92 pp [-3.57, -2.28]`.
- `xfit_rel_rank` vs `mmse_lw_ln_mlp`: **`L8` k-NN `+1.55 pp [+1.03, +2.08]`**, **`L6` k-NN `+1.03 pp [+0.61, +1.47]`**, `L6` Sup5 L2 `-0.60 pp [-0.98, -0.26]`, `L8` Sup5 L2 `-2.33 pp [-2.86, -1.88]`.
- `xfit_rel_rank` vs `mmse_lw_direct`: **`L6` AFIB `+4.27 pp [+2.49, +6.17]`**, **`L8` k-NN `+0.52 pp [+0.24, +0.81]`**, **`L6` k-NN `+0.41 pp [+0.16, +0.66]`**, **`L6` Sup5 L2 `+0.26 pp [+0.03, +0.51]`**, `L8` Sup5 L2 `-0.81 pp [-1.25, -0.38]`.

---

## 6. Practical Recommendations & Next Directions

1. **Evidence-grounded projector-free defaults (noting exploratory vs val-selected status):**
   - **From-scratch Vision (`ViT`, exploratory — single eval split):** `SplitCAMRLoss(split_ratio=0.5)` (`split_camr_half`, `89.25%` Last-4 L2 / `86.27%` k-NN) or `SplitCAMRLoss(split_ratio=0.25)` (`88.69%` / `85.83%`).
   - **Warm-start Language / Pretrained High-Rank Backbones (`val -> test` validated, `d_1`-free):** `CrossFitReliabilityLoss(weighting="rank")` (`xfit_rel_rank`, `95.80%` `T2P R@1`, `70.90%` `Mantis R@10`, `RankMe = 388.0`; `MMSE-LW + BN-MLP` remains ahead when a projector is permitted).
   - **1D Time Series (mixed synthetic + real):** `SplitSoftNSRLoss(split_ratio=0.25, rank_normalize=True)` (`dev`-selected finalist; `91.77%` `UCR-12`, `57.69%` `Rare` F1 matching `PUB:mmse_lw`, though trailing projected `PUB:infonce` `67.94%`), or exploratory `SplitAICAMRLoss(split_ratio=0.5, pair_radii=True)` (`92.66%` `UCR-12` on Step 1 test, not in Step 3).
   - **12-Lead Clinical ECG (`Fold 9 -> Fold 10` validated):** `SplitCAMRLoss(split_ratio=0.25)` (`split_camr_quarter`, `+1.81 pp` `L8` k-NN over `LN-MLP`, `9×` fewer `L8` spikes than `mmse_lw_direct` at `11.0%` vs `98.7%`, deploy `L6` for linear probes) or `CrossFitReliabilityLoss(weighting="rank")` (`+1.55 pp` `L8` k-NN / `+1.03 pp` `L6` k-NN over `LN-MLP`). When `L8` linear AUROC or `<1%` `L8` spikes are required, `MMSE-LW + LN-MLP` remains stronger.
2. **Next research question:**
   - Why does `xfit_rel_rank` excel on warm-start Text and ECG k-NN while trailing `split_camr` on Vision k-NN, and why does `split_camr` collapse warm-start BERT's `RankMe`? Pairing `xfit_rel_rank`'s `d_1`-free spectral reliability with an angular diversity term tuned for from-scratch Vision (or taming Diff-KB's radial compression on warm-start Text) is the cleanest path toward a single cross-modal projector-free objective.

---

## 7. Independent 3-Seat Post-Run Review Reconciliation

All results, code, Lean proofs, and public hygiene were audited independently by three seats (Neon, Codex Astra 6.3 High, and Claude Opus 5.6 High `claude-opus-5-6`):
- **Verified across all 3 seats:** Table numerical accuracy, 2-seed SDs, Vision/Text/ECG paired bootstrap CIs, split hygiene (`val -> test`, `dev -> Step 3 -> final`, strict Fold-10 removal before I/O), and Lean 4 `0 sorry` / standard axioms.
- **Resolved blockers & major revisions applied in this version:** Removed un-sanitized raw `results/` (73 MB, cluster mount paths, patient IDs) and internal handoff notes from the public repo; archived clean path-free `metrics_summary.json` and `paired_bootstrap_cis.json` (including all Time-Series P0 paired cluster-bootstrap CIs); corrected run count (`104 -> 112`); added all 10 published P0 arms (`PUB:infonce`, `PUB:visreg`, etc.) and all ECG/Text controls (`voltage_only`, `fft`, `random_init`, `step-0 BERT`, `TF-IDF`); separated Table 4a fixed vs Table 4b `dev`-tuned block-readout protocols and reframed `h_2` evidence with explicit width/symmetry caveats; replaced CI-spanning-zero "parity" phrasing with exact deltas + CIs; clarified ECG `11.0%` vs `mmse_lw_direct` (`98.7%`) vs `LN-MLP` (`0.1%`), `Real > Mixed` on `Rare`, Vision legacy `C`-grid sensitivity, and Lean per-mode scalar derivative scope.
