# Projector-Free & `d_1`-Free 3-Modality SSL Tournament — Unified Results & Analysis

**Branch:** `feat/projector-free-d1free-losses` (`stable-ssl-losses`)  
**Losses:** [`losses/projector_free.py`](../../../losses/projector_free.py) (`split_camr`, `split_soft_nsr`, `dual_spectral_camr`, `xfit_reliability`, `split_ai_camr`, `kb_lmi`, `kb_ifr`, `kb_erhd`)  
**Formal Verification:** [`lean/StableSSL/ProjectorFree.lean`](../../../lean/StableSSL/ProjectorFree.lean) + [`lean/StableSSL/Unified.lean`](../../../lean/StableSSL/Unified.lean) (`lake build`: `6,385` jobs, `0` errors, `0` warnings, `0 sorry`, axioms `[propext, Classical.choice, Quot.sound]`; 26 additional impossibility, duality, gradient, noise-bound, and separatrix theorems in `Unified.lean`)  
**Machine-Readable Artifacts:** [`metrics_summary.json`](metrics_summary.json) (all 2-seed aggregate metrics and controls across Rounds 1–2) and [`paired_bootstrap_cis.json`](paired_bootstrap_cis.json) (all paired 95% evaluation-unit bootstrap CIs, exact RNG seeds and draw counts)  
**Total Compute:** **`153` GPU training runs** (`112` Round 1 + `41` Round 2 unified adaptive follow-up: `22` Vision + `45` Text `[29 val + 16 test]` + `48` 1D Time-Series P0 `[28 Mixed + 20 Step 3 Synthetic/Real]` + `38` 12-lead ECG PTB-XL `[24 Fold-9 5k + 14 Fold-10 5k]`, excluding the 6-run 2,500-step ECG pilot) on `1× H100 80GB`.

> **Uncertainty & split-hygiene convention:** All `±` values report 2-seed sample standard deviation (`ddof = 1`, seeds `42, 43`; P0 and ECG tables report 2-seed means without SD columns). All paired 95% bootstrap CIs resample evaluation units (images, matched text blocks, time-series clusters, or unique patients) at fixed training seeds (`n = 2`), quantifying evaluation-unit uncertainty rather than training-seed variance. A 95% CI spanning zero indicates an inconclusive difference, not proof of equivalence. Sections 1–7 summarize **Round 1** (`112` runs, where Text `test`, P0 `final`, and ECG `Fold 10` were one-time locked unlocks); **Section 8** summarizes **Round 2** (`41` runs), whose Text `test`, P0 `final`, and ECG `Fold 10` evaluations are **adaptive follow-up re-uses** of those splits.

---

## 1. Executive Summary & Core Scientific Findings

Across **3 modalities** (**Vision**, **Text**, and **Time Series** `[1D P0 + 12-lead clinical ECG PTB-XL]`), **at least one projector-free objective (`proj = nn.Identity()`) outperforms direct `MMSE-LW` (`mmse_lw_direct`) on primary metrics in every modality**, and specific projector-free losses match or beat strong MLP-projected baselines on Vision, 1D Time-Series `UCR-12`, and 12-lead ECG k-NN. However, **no single projector-free loss dominates all modalities or readouts**:

1. **Cross-Modal Split Between Fixed Coordinate Buffers (`Split-CAMR` / `Split-Soft-NSR`) and `d_1`-Free Cross-Fitted Reliability (`CrossFitReliabilityLoss`):**
   - **From-scratch Vision (`ViT-S/8`, ImageNette 400 ep):** `split_camr_half` achieves **`89.25 ± 0.04%` Last-4 L2 / `86.27 ± 0.36%` k-NN** — outperforming live `mmse_lw_bn_mlp` (`88.17% / 85.29%`) by **`+1.08 pp [+0.38, +1.75]`** (extended `C` grid; `+0.48 pp [-0.31, +1.30]` on legacy `C` grid), **`+0.98 pp [+0.23, +1.76]` k-NN**, and **`+1.66 pp [+0.93, +2.39]` `L12` L2**, and beating `mmse_lw_direct` (`85.10%`) by **`+4.15 pp [+3.35, +5.03]`**, with `0.00%` `L12` pre-LN `>3×` spikes. `split_camr_quarter` (`88.69% / 85.83%`) is `#2`. Both `xfit_rel_*` arms tie `mmse_lw_direct` on L2 (`84.96–84.98%`) but trail `split_camr_half` by `-4.27` to `-4.29 pp` L2 and `-5.44` to `-8.85 pp` k-NN.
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
| **`split_camr_half`** | `Identity` | **89.25 ± 0.04** | **87.25** | **86.27 ± 0.36** | 79.5 | 76.3 | **0.00%** | 0.03% |
| **`split_camr_quarter`** | `Identity` | **88.69 ± 0.04** | 87.01 | **85.83 ± 0.07** | 93.8 | 107.5 | **0.00%** | 0.04% |
| `mmse_lw_bn_mlp` (anchor) | `BN-MLP` | 88.17 ± 0.38 | 86.76 | 85.29 ± 0.31 | 93.5 | 245.5 | 0.05% | 0.00% |
| `split_camr_xview` | `Identity` | 86.55 ± 0.18 | 84.87 | 85.66 ± 0.36 | 176.1 | 144.6 | 0.03% | 0.01% |
| `dual_spectral_camr` (`d_1`-free) | `Identity` | 86.55 ± 0.79 | 85.83 | 83.81 ± 0.05 | 77.0 | 112.4 | 0.08% | 0.07% |
| `mmse_lw_direct` | `Identity` | 85.10 ± 0.29 | 83.52 | 82.45 ± 0.79 | 273.6 | 362.2 | 0.00% | 0.00% |
| `xfit_rel_sg` (`d_1`-free) | `Identity` | 84.98 ± 0.63 | 83.48 | 80.83 ± 0.70 | 200.7 | 271.3 | 0.03% | 0.19% |
| `xfit_rel_rank` (`d_1`-free) | `Identity` | 84.96 ± 0.77 | 84.06 | 77.41 ± 0.34 | 193.8 | 261.4 | 0.79% | 0.01% |

**Paired Image Bootstrap 95% CIs (`N = 3,925`, `B = 2,000`, `seed = 42`, 2-seed avg; archived in `paired_bootstrap_cis.json`):**
- `split_camr_half` vs `mmse_lw_bn_mlp`: Last-4 L2 ext **`+1.08 pp [+0.38, +1.75]`** (legacy `C` grid: `+0.48 pp [-0.31, +1.30]`), k-NN **`+0.98 pp [+0.23, +1.76]`**, `L12` L2 **`+1.66 pp [+0.93, +2.39]`**.
- `split_camr_half` vs `mmse_lw_direct`: Last-4 L2 ext **`+4.15 pp [+3.35, +5.03]`**, k-NN **`+3.82 pp [+2.93, +4.75]`**, `L12` L2 **`+6.23 pp [+5.32, +7.16]`**.
- `split_camr_quarter` vs `mmse_lw_bn_mlp`: Last-4 L2 ext `+0.52 pp [-0.17, +1.21]` (legacy: `+0.24 pp [-0.54, +1.02]`), k-NN `+0.55 pp [-0.20, +1.26]`, `L12` L2 **`+1.92 pp [+1.18, +2.69]`**.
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

### 3b. Held-Out `test` Unlock (Round 1: 5 `val`-selected finalists × 2 retrained seeds; see Section 8.2b for Round 2 adaptive follow-up)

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

### 5b. One-Time Locked Fold 10 Test (Round 1: `N = 1,904` unique patients, 5,000 steps, 2 retrained seeds; see Section 8.2d for Round 2 adaptive follow-up)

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

## 7. Round 1 Independent 3-Seat Post-Run Review Reconciliation

All Round 1 results, code, Lean proofs, and public hygiene were audited independently by three seats (Neon, Codex Astra 6.3 High, and Claude Opus 5.6 High `claude-opus-5-6`):
- **Verified across all 3 seats:** Table numerical accuracy, 2-seed SDs, Vision/Text/ECG paired bootstrap CIs, split hygiene (`val -> test`, `dev -> Step 3 -> final`, strict Fold-10 removal before I/O), and Lean 4 `0 sorry` / standard axioms.
- **Resolved blockers & major revisions applied in Round 1:** Removed un-sanitized raw `results/` (73 MB, cluster mount paths, patient IDs) and internal handoff notes from the public repo; archived clean path-free `metrics_summary.json` and `paired_bootstrap_cis.json` (including all Time-Series P0 paired cluster-bootstrap CIs); corrected Round 1 run count (`104 -> 112`); added all 10 published P0 arms (`PUB:infonce`, `PUB:visreg`, etc.) and all ECG/Text controls (`voltage_only`, `fft`, `random_init`, `step-0 BERT`, `TF-IDF`); separated Table 4a fixed vs Table 4b `dev`-tuned block-readout protocols and reframed `h_2` evidence with explicit width/symmetry caveats; replaced CI-spanning-zero "parity" phrasing with exact deltas + CIs; clarified ECG `11.0%` vs `mmse_lw_direct` (`98.7%`) vs `LN-MLP` (`0.1%`), `Real > Mixed` on `Rare`, Vision legacy `C`-grid sensitivity, and Lean per-mode scalar derivative scope. (The Round 1 `metrics_summary.json` `last4_l2_legacy_mean` duplication bug across all 8 Vision arms was identified and fixed in Round 2; see Section 8.4.)

---

## 8. Round 2 — Root-Cause Forensics, Unified `d_1`-Free Losses (`KB-LMI`, `KB-IFR`, `KB-ERHD`), and Graph–Clifford Synthesis

### 8.1 Forensic Diagnosis & Lean 4 Formalization (`lean/StableSSL/Unified.lean`)

Following Round 1, a 3-seat diagnosis panel (Neon, Codex Astra 6.3 High, Claude Opus 5.6 High) analyzed the mathematical failure modes of Round 1 and formalized **`26` theorems** in [`lean/StableSSL/Unified.lean`](../../../lean/StableSSL/Unified.lean) (`lake build`: `6,385` jobs, `0` errors, `0` warnings, `0 sorry`, strictly standard axioms `[propext, Classical.choice, Quot.sound]`).

> **Formal scope disclosure:** Matrix identities (`det_one_add_mul_comm_block`, `kb_lmi_sylvester_dual`, `ifr_woodbury_dual`) hold for general real matrices. All spectral bounds and `HasDerivAt` theorems hold on the commuting diagonalized eigenmode model (and, for `KB-ERHD`, on a fixed active support $|A| = n \ge 1$; for `KB-IFR`, `ifr_nonneg`, `ifr_hasDerivAt_w`, and `ifr_noise_deriv_bound` assume nonnegative signal modes $s_k \ge 0$, whereas empirical batches can exhibit negative debiased eigenvalues). The forensic lemmas prove algebraic/analytic properties of the objectives rather than isolating full training-dynamics causality.

1. **Mathematical diagnostics of Round-1 failure regimes:**
   - **Local scale-invariance singularity (`scale_free_local_singularity`):** Any differentiable degree-0 homogeneous local reliability term $f(cs, cw) = f(s, w)$ obeys $\partial_w f(s, \tau s) = \frac{1}{s}\partial_w f(1, \tau)$, implying $1/s$ gradient amplification on vanishing micro-modes unless coupled to a global energy floor. In Round 1, `CrossFitReliabilityLoss` paired a scale-free reliability term with a separate Diff-KB centroid AMR diversity term (`l_div`), producing severe Vision coordinate-scale distortion (`zLift = +5.16 pp`, raw k-NN `-8.85 pp` vs `split_camr_half`).
   - **Diff-KB trace-ratio properties (`camr_kernel_sandwich`, `trace_ratio_gain_sign`, `diffkb_trace_budget`):** Establishes the Diff-KB kernel sandwich $t^2/3 \le t^2/(2-t) \le t^2$, the exact trace-ratio gain sign $\mathrm{sgn}(\partial R / \partial a_k) = \mathrm{sgn}(r_k - R)$, and Diff-KB's Weiszfeld radial conservation law $\frac{1}{N}\sum r_i^2/(s^2 + r_i^2) = \frac{1}{2} = m\nu$ at $\nu = \frac{1}{2m}$.
2. **Three single-term, zero-`l_div`, global-energy-coupled `d_1`-free objectives (`losses/projector_free.py`):**
   - **`KBLMILoss` (`kb_lmi` — Diff-KB Log-Det Mutual Information):** Operates on Diff-KB bounded coordinates $X$ with constant macroscopic ridge $\nu = \frac{1}{2m}$ ($m = \min(D, B-1)$) fixed by `diffkb_trace_budget`, minimizing
     $$L_{\mathrm{KB\text{-}LMI}} = 1 - \frac{\log\det(I + T/\nu) - \log\det(I + \widehat{\Sigma}_W/\nu)}{m \log 2}.$$
     Automatically switches between primal $D\times D$ ($D \le VB$) and exact Sylvester dual $O((VB)^3)$ ($VB < D$, `det_one_add_mul_comm_block`, `kb_lmi_sylvester_dual`); **note that all Round-2 GPU runs satisfied $VB \ge D$ and therefore executed the primal $D\times D$ path (`used_dual = 0.0`)**. Lean verifies `kb_lmi_spectral_nonneg`, `kb_lmi_hasDerivAt_a`, `kb_lmi_hasDerivAt_w`, uniform noise-derivative bound `kb_lmi_noise_deriv_bound` ($\le 2/\log 2$), and non-vacuous zero-signal nuisance bypass `kb_lmi_zero_signal_nuisance_bypass` along $a(y) = y/V$.
   - **`KBIFRLoss` (`kb_ifr` — Diff-KB Isotropic-Floor Resolvent):** Operates on Diff-KB coordinates with global energy floor $\nu = \mathrm{Tr}(T)/m$ ($m = \min(D, B-1)$) and all-views symmetric debiased cross-covariance $S_{\mathrm{deb}} = A - W/V$, forming $K = (T + \nu I)^{-1/2} S_{\mathrm{deb}} (T + \nu I)^{-1/2}$ and minimizing the $C^1$-smooth signed-squared spectral objective
     $$L_{\mathrm{KB\text{-}IFR}} = 1 - \frac{4}{m}\sum_k \lambda_k(K)\,|\lambda_k(K)|.$$
     Automatically switches between primal $D\times D$ ($D \le VB$) and dual $K_{\mathrm{dual}} = M_G^{1/2} K_V M_G^{1/2}$ ($VB < D$, $O((VB)^3)$; distinct from the two-half Woodbury identity `ifr_woodbury_dual` in Lean; **Round-2 GPU runs used the primal path, `used_dual = 0.0`**). Lean verifies `ifr_mode_bound`, `ifr_signed_sq_anti_corr_penalty`, `ifr_nonneg`, `ifr_hasDerivAt_w`, `ifr_single_mode_cubic_bound`, `ifr_noise_deriv_bound` ($\le 64/(27T)$ on $s_k \ge 0$), and the clean-mode algebraic factorization `ifr_separatrix` comparing a noiseless tail mode against noiseless active modes (an algebraic identity, not a training-dynamics proof).
   - **`KBERHDLoss` (`kb_erhd` — Diff-KB Evidence-Restricted Harmonic Diversity):** Always zero-$D\times D$ ($O(B^3)$ row-space) on Diff-KB coordinates via interleaved cross-fitted orthonormal bases $U_A$ from the $B\times B$ Gram of view-half $A$ (symmetrized $A \leftrightarrow B$). Computes clamped cross-fit projections $s_k = \max(u_k^\top C_{AB} u_k, 0)$, selects an active support $A = \{k : s_k > \max(E_{\mathrm{ref}}, \sqrt{A_k B_k})/\sqrt{B-1}\}$ using a detached permutation-floor threshold (with Energy-Gated Reliability and smooth linear `s_raw` fallbacks when $|A| < 2$), pools active energy $h = \frac{1}{|A|}\sum_{k\in A}(s_k + w_k)$, and minimizes
     $$L_{\mathrm{KB\text{-}ERHD}} = 1 - \frac{2}{|A|}\sum_{k \in A}\frac{s_k}{s_k + h}.$$
     On a fixed active set $|A| = n \ge 1$, Lean verifies `erhd_bounds` ($0 \le L \le 1$), `erhd_zero_iff`, `erhd_hasDerivAt_s`, `erhd_hasDerivAt_w`, `erhd_P_bound`, `erhd_weak_signal_descent` ($0 \le s_k < h$), and the **uniform** active-set noise bound `erhd_noise_bound` ($0 \le \partial L / \partial w_k \le \frac{1}{2nh}$, equal across active modes $k \in A$; undetected modes $k \notin A$ receive zero gradient via the detached support mask).

### 8.2 41-Run Cross-Modal GPU Verification (`Vision`, `Text`, `Time Series [1D P0 + 12-Lead ECG]`)

> **Protocol & adaptive-reuse disclosure:** Round 2 ran `41` additional H100 training jobs (`6` Vision + `15` Text `[9 val incl. 1 parity check + 6 test]` + `6` 1D P0 `Mixed` + `14` 12-lead ECG `[8 Fold 9 + 6 Fold 10]`), bringing the tournament total to **`153` runs**. Because Round 2 objectives were designed after inspecting Round 1 results, **Round 2 scores on Text `test`, Time-Series P0 `final`, and ECG `Fold 10` are adaptive follow-up evaluations (not untouched locked test unlocks)**, and Vision remains exploratory (single eval split). A live single-seed Text `val` parity check (`mmse_lw_direct`, seed `42`: V1 `T2P 88.67% / Mantis 65.72% / RankMe 282.6` vs V2 `88.87% / 65.62% / 283.8`) shows close agreement on one seed and modality.

#### 8.2a Vision (`ImageNette 400 ep`, `ViT-S/8`, `Identity`, 2 seeds)

| Arm | Last-4 L2 Ext (%) | Last-4 L2 Legacy (%) | `L12` L2 (%) | Raw k-NN Last-4 (%) | Z-score Lift (pp) | `L12` PR_c | `L12` RankMe | `L12` `>3×` | `h1_dc_share` | Clip % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Ref: `split_camr_half` (R1)* | **89.25 ± 0.04** | **87.25** | **88.62** | **86.27 ± 0.36** | +1.38 | 79.5 | 76.3 | **0.00%** | — | 0.03% |
| *Ref: `mmse_lw_direct` (R1)* | 85.10 ± 0.29 | 83.52 | 82.39 | 82.45 ± 0.79 | 0.00 | 273.6 | 362.2 | 0.00% | — | 0.00% |
| *Ref: `xfit_rel_rank` (R1)* | 84.96 ± 0.77 | 84.06 | 81.01 | 77.41 ± 0.34 | +5.16 | 193.8 | 261.4 | 0.79% | — | 0.01% |
| **`kb_ifr`** (R2) | 83.36 ± 1.51 | 81.71 | 79.85 | 78.24 ± 0.68 | +1.66 | 231.2 | 301.8 | 20.71% | 0.390 | 0.02% |
| **`kb_lmi`** (R2) | 82.80 ± 0.32 | 80.25 | 78.74 | 77.94 ± 0.90 | +0.68 | 281.3 | 117.0 | 26.29% | 0.973 | 0.05% |
| **`kb_erhd`** (R2) | 82.78 ± 0.11 | 81.18 | 79.68 | 79.31 ± 0.04 | **+0.03** | 311.8 | 367.2 | **0.08%** | **0.059** | 0.88% |

- **Paired Image Bootstrap 95% CIs (`N = 3,925`, `B = 2,000`):** All 3 unified losses reduce `xfit_rel_rank`'s `+5.16 pp` Z-score distortion (`kb_erhd +0.03 pp`, `kb_lmi +0.68 pp`, `kb_ifr +1.66 pp`), and `kb_erhd` beats `xfit_rel_rank` on raw k-NN (**`+1.90 pp [+1.02, +2.75]`**) with `0.08%` `L12` pre-LN spikes (vs `kb_lmi 26.29%` / `kb_ifr 20.71%`). **However, all 3 Round-2 losses significantly lose to `xfit_rel_rank` on Last-4 L2** (`kb_ifr -1.59 pp [-2.34, -0.80]`, `kb_lmi -2.15 pp [-2.92, -1.40]`, `kb_erhd -2.18 pp [-2.92, -1.41]`), and trail both `mmse_lw_direct` (`L4 -1.73` to `-2.32 pp`; `k-NN -3.13` to `-4.51 pp`) and `split_camr_half` (`L4 -5.89` to `-6.47 pp`; `k-NN -6.96` to `-8.33 pp`). Note that `mmse_lw_direct` (`PR_c = 273.6`, `L4 = 85.10%`, `0.00%` spikes) and `kb_lmi`'s low `L12 RankMe = 117.0` with severe DC concentration (`h1_dc_share = 0.973`) show that high `PR_c` alone is not a sufficient explanation for the Vision L2 gap.

#### 8.2b Warm-Start Text (`BERT-base`, `Identity`, 2 seeds; `test` = adaptive follow-up)

| Arm (Split) | `T2P R@1` (%) | `T2P R@10` (%) | `Mantis R@10` (%) | `Fam / Nov R@10` (%) | `FFT R@10` (%) | RankMe | PR_c | Clip % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Diag: `split_camr_unsplit` (`val`)* | 52.54 ± 2.76 | 99.12 | 37.21 ± 1.59 | `38.04 / 36.38` | 7.84 ± 0.73 | **46.5** | 10.8 | 0.00% |
| *Ref: `mmse_lw_direct` (`val`, R1)* | 87.89 ± 1.10 | 97.71 | 66.36 ± 0.90 | `67.43 / 65.28` | 17.09 ± 0.76 | 280.0 | — | 0.00% |
| **`kb_lmi`** (`val`, R2) | 92.04 ± 0.21 | 99.61 | 64.72 ± 0.03 | `67.87 / 61.57` | 19.95 ± 1.28 | 283.3 | 67.7 | 0.00% |
| **`kb_ifr`** (`val`, R2) | 90.28 ± 0.21 | 99.27 | 64.16 ± 0.69 | `65.72 / 62.60` | 18.97 ± 0.24 | 266.7 | 47.4 | 0.00% |
| **`kb_erhd`** (`val`, R2) | 90.19 ± 0.07 | 99.22 | 64.58 ± 1.07 | `67.82 / 61.33` | 19.16 ± 0.10 | 339.1 | 66.9 | 2.25% |
| *Ref: `mmse_lw_bn_mlp` (`test`, R1)* | **97.71 ± 0.07** | **100.00** | **71.85 ± 0.45** | `75.44 / 68.26` | **20.07 ± 0.21** | 224.9 | — | 0.00% |
| *Ref: `xfit_rel_rank` (`test`, R1)* | 95.80 ± 0.41 | 99.32 | 70.90 ± 1.59 | `76.22 / 65.58` | 18.68 ± 0.17 | **388.0** | — | 0.00% |
| *Ref: `mmse_lw_direct` (`test`, R1)* | 90.97 ± 1.73 | 98.05 | 68.51 ± 0.07 | `72.61 / 64.40` | 17.29 ± 0.21 | 280.7 | — | 0.00% |
| **`kb_lmi`** (`test`, R2) | **92.63 ± 0.07** | 99.56 | **68.80 ± 0.07** | `74.22 / 63.38` | **19.92 ± 0.48** | 287.8 | 69.6 | **0.00%** |
| **`kb_ifr`** (`test`, R2) | 90.77 ± 0.07 | 99.22 | 67.92 ± 0.07 | `72.66 / 63.18` | 18.85 ± 0.90 | 269.6 | 47.4 | **0.00%** |
| **`kb_erhd`** (`test`, R2) | 90.53 ± 0.55 | 99.17 | 67.02 ± 0.86 | `73.00 / 61.04` | 18.73 ± 0.86 | 340.9 | 70.8 | 2.20% |

- **Ablation & paired block-bootstrap 95% CIs (`256` blocks, `B = 2,000`):** `split_camr_unsplit` (`val`) collapses BERT relative to step-0 `RankMe = 141.0` (`RankMe = 46.5`, `Mantis = 37.21%`; note step-0 BERT `PR_c` is already `12.9` on `test`, so `PR_c = 10.8` is weak evidence on its own). This shows that a fixed coordinate cut is **not necessary** for the observed BERT collapse, though it does not isolate trace-ratio invariance from `1/PR` water-filling, and the cut effect is non-monotonic (`split_camr_quarter` `RankMe 93.7 / Mantis 53.20%` > `unsplit` `46.5 / 37.21%` > `split_camr_half` `18.1 / 22.85%`). All 3 unified losses avoid BERT collapse (`RankMe = 270–341`); on `val`, all three trailed `mmse_lw_direct` on `Mantis R@10` (`64.16–64.72%` vs `66.36%`) while exceeding it on `T2P R@1` and `FFT R@10`. On adaptive follow-up `test`, **`kb_lmi`** leads Round 2 and beats `mmse_lw_direct` by **`+1.66 pp [+0.05, +3.42]` `T2P R@1`** and **`+2.64 pp [+1.00, +4.25]` `FFT R@10`** (`Mantis +0.29 pp [-1.34, +2.00]`, `FFT` within `-0.15 pp [-1.68, +1.37]` of `BN-MLP`), while still trailing `xfit_rel_rank` (`T2P -3.17 pp [-4.49, -1.90]`, `Mantis -2.10 pp [-3.59, -0.66]`).

#### 8.2c Time Series — 1D P0 (`Mixed`, 34 tasks, `L8` mean, 2 seeds; `final` = adaptive follow-up)

| Arm (`Mixed`, `5,000` steps) | `UCR-12` (%) | `Balanced` (%) | `Rare` F1 (%) | `Noise` (%) | `Sine` MAE ↓ | `BOOM` MAE ↓ | `CauKer` MAE ↓ | `SpikeT` MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Ref: `split_soft_nsr_quarter` (R1)* | **91.77** | 95.69 | **57.69** | 81.90 | 6.553 | 16.632 | 1.074 | 0.192 |
| *Ref: `mmse_lw_direct` (R1)* | 89.64 | **96.37** | 51.42 | 81.83 | **5.435** | 17.353 | 1.108 | 0.201 |
| *Ref: `random` (init control)* | 83.11 | 89.12 | 50.94 | 76.92 | 13.837 | 16.581 | 1.083 | 0.191 |
| **`kb_ifr`** (R2) | 89.76 | 94.90 | 51.80 | 80.64 | 8.062 | **16.264** | 1.097 | 0.200 |
| **`kb_erhd`** (R2) | 89.04 | 94.71 | 51.89 | 81.37 | 9.399 | 17.461 | 1.110 | 0.204 |
| **`kb_lmi`** (R2) | 88.59 | 94.71 | 51.11 | 80.14 | 7.538 | 17.242 | 1.099 | 0.200 |

- **Paired Cluster-Bootstrap 95% CIs (`B = 2,000`):** `kb_ifr` reduces `BOOM` MAE vs `mmse_lw_direct` (`-1.09 [-1.44, -0.73]`, marginally beating `random` `16.58`), but all 3 full-vector unified losses cluster near **`random` (`50.94%`)** on `Rare` F1 (`51.11–51.89%`, **`-0.31` to `+0.48 pp`** vs `mmse_lw_direct` with all CIs spanning zero: `kb_lmi -0.31 [-2.31, +1.79]`; **`-5.79` to `-6.58 pp`** below `split_soft_nsr_quarter` `57.69%`, `kb_lmi -6.58 [-9.24, -3.69]`, and `-16.0` to `-16.8 pp` below projected `PUB:infonce` `67.94%`), while worsening `Sine` MAE (`+2.10` to `+3.96`) and `Balanced` (`-1.47` to `-1.67 pp`).

#### 8.2d Time Series — 12-Lead Clinical ECG (`PTB-XL`, `5,000` steps, 2 seeds; `Fold 10` = adaptive follow-up)

| Arm (Split) | `L8` Sup5 | `L6` Sup5 | `L8` k-NN | `L6` k-NN | `L6` Diag-44 | `L8` AFIB | `L6` AFIB | `L8` PR_c | `L8` `>3×` | `L6` `>3×` | Clip % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Ref: `mmse_lw_ln_mlp` (F10, R1)* | **0.9045** | **0.9081** | 0.8683 | 0.8776 | **0.9120** | **0.9325** | **0.9450** | 21.7 | **0.1%** | 0.2% | 1.19% |
| *Ref: `split_camr_quarter` (F10, R1)* | 0.8601 | 0.9025 | **0.8864** | 0.8874 | 0.9043 | 0.8988 | 0.9220 | 288.2 | 11.0% | 1.6% | 0.00% |
| *Ref: `mmse_lw_direct` (F10, R1)* | 0.8893 | 0.8995 | 0.8785 | 0.8838 | 0.8844 | 0.8447 | 0.8680 | 260.4 | 98.7% | 0.3% | 0.00% |
| **`split_camr_unsplit`** (F9 / F10) | `0.8620 / 0.8543` | `0.9082 / 0.9017` | `0.8890 / 0.8827` | `0.8926 / 0.8848` | `0.8829 / 0.8948` | `0.8760 / 0.8105` | `0.9406 / 0.9044` | `303.1 / 303.6` | `99.6% / 99.8%` | `0.5% / 0.5%` | 0.00% |
| **`kb_lmi`** (F9 only) | 0.7613 | 0.8952 | 0.8744 | 0.8810 | 0.8793 | 0.8725 | 0.9457 | 299.9 | 97.6% | 1.4% | 1.38% |
| **`kb_ifr`** (F9 / F10) | `0.8061 / 0.7940` | `0.8902 / 0.8825` | `0.8630 / 0.8570` | `0.8728 / 0.8658` | `0.8719 / 0.8735` | `0.8529 / 0.8148` | `0.9150 / 0.8827` | `298.0 / 298.4` | `52.9% / 53.0%` | `1.9% / 2.1%` | 2.70% |
| **`kb_erhd`** (F9 / F10) | `0.7665 / 0.7723` | `0.8837 / 0.8797` | `0.8793 / 0.8712` | `0.8768 / 0.8681` | `0.8625 / 0.8580` | `0.8598 / 0.8158` | `0.9121 / 0.8819` | `304.2 / 304.3` | **`0.7% / 0.7%`** | `2.6% / 3.1%` | 2.47% |

- **Fold-10 selection & pre-LN spike observation (`kb_erhd`):** Fold-10 adaptive follow-up prioritized `split_camr_unsplit` (best Fold-9 `L8` linear/k-NN ablation) plus `kb_erhd` and `kb_ifr` (to verify their Fold-9 `L8` spike reductions; `kb_lmi` led Round-2 `L6` on Fold 9 but kept `97.6%` `L8` spikes). `kb_erhd` replicates **`0.7% / 0.7%`** `L8` `>3×` spikes on Fold 9 / Fold 10 at **`PR_c = 304.3`** (`140×` lower than `mmse_lw_direct` `98.7%`, `15×` lower than `split_camr_quarter` `11.0%`), alongside **`0.08%`** `L12` spikes at `PR_c = 311.8` on Vision — while showing the **highest `L6` spike rate among trained ECG arms** (`3.1%` Fold 10 vs `0.3%` `mmse_lw_direct`) and elevated gradient clipping (`2.47%` ECG, `0.88%` Vision). Together with Round 1 Vision `mmse_lw_direct` (`PR_c = 273.6`, `0.00%` spikes), this confirms that **high `PR_c` alone is insufficient to cause pre-LN spikes**. Whether `kb_erhd`'s `L8` spike suppression is driven specifically by detached support masking of undetected modes (vs cross-fitted basis structure or elevated clipping) remains an untested hypothesis; `erhd_noise_bound` (uniform active-set bound) and `ifr_separatrix` (clean-mode algebraic identity) do not establish spike-suppression dynamics.
- **Paired Patient Bootstrap 95% CIs (`Fold 10`, `N = 1,904`, `B = 1,000`):**
  - `split_camr_unsplit` (`d_1`-free) beats `mmse_lw_ln_mlp` on `L8` k-NN (**`+1.44 pp [+0.88, +2.00]`**) and `L6` k-NN (**`+0.72 pp [+0.28, +1.19]`**), beats `mmse_lw_direct` on `L6` AFIB (**`+3.64 pp [+1.72, +5.72]`**), and sits close to `split_camr_quarter` (`L6` Sup5 `-0.07 pp [-0.32, +0.15]`, `L8` k-NN `-0.37 pp [-0.66, -0.08]`, `L6` AFIB `-1.76 pp [-3.31, -0.55]`), while retaining `99.8%` `L8` spikes.
  - Conversely, both `kb_ifr` and `kb_erhd` degrade `L8` linear probes far below `random_init` (`0.8454`; `L8` Sup5 `-11.04 pp [-12.14, -9.99]` and `-13.22 pp [-14.26, -12.14]` vs `LN-MLP`; `L6` narrows to `-2.56` and `-2.84 pp`). Because `xfit_rel_rank` (`PR_c = 295.8`, `L8 Sup5 = 0.8812`) and `split_camr_unsplit` (`PR_c = 303.6`, `L8 Sup5 = 0.8543`) achieve `+6` to `+11 pp` higher `L8` linear AUROC at virtually identical `PR_c ≈ 300`, `PR_c` alone does not explain `kb_ifr`/`kb_erhd`'s `L8` linear degradation.

### 8.3 Conjectural Spectral-Graph & Exterior-Algebra Synthesis + Next-Round Blueprint

The empirical evidence across all `153` runs leaves three concrete cross-modal tensions unresolved. The following synthesis combines **Spectral Graph Theory for SSL** (Balestriero & LeCun, 2022 *Contrasting and Complementary Spectral Views*; 2026 spectral-graph / excess-risk analyses) with **Clifford / Exterior Algebra** as **conjectural motivation and testable hypotheses** for the next experimental round (none of the proposed geometric mechanisms below have been experimentally validated yet):

1. **Spectral Profile vs. Readout Geometry (distinguishing `PR_c`, `RankMe`, and theoretical graph $k_e$):** `PR_c`, `RankMe`, and spectral-graph effective dimension $k_e$ measure distinct spectral properties and cannot be compared interchangeably across modalities. Empirically, peak Vision `Last-4 L2` (`split_camr_half`) occurs at `L12 PR_c = 79.5` and peak ECG `L8` linear AUROC (`mmse_lw_ln_mlp`) occurs at `L8 PR_c = 21.7`, whereas peak ECG `L8` k-NN (`split_camr_quarter`, `xfit_rel_rank`) occurs at `L8 PR_c = 288–296`, and Round-2 KB losses on Text achieve `PR_c = 47–71` alongside `RankMe = 270–341`. Controlling readout-layer spectral concentration without collapsing pretrained high-`RankMe` backbones remains an open design problem.
2. **Conjectural Symmetric vs. Skew-Symmetric Graph–Clifford Decomposition:** Any directed augmentation or temporal-transition affinity graph decomposes as $G = G_{\mathrm{sym}} + G_{\mathrm{skew}}$:
   - The **symmetric part** ($L_G = D - G_{\mathrm{sym}}$) relates to Grade-1 variance and $O(D)$-invariant exterior volumes $\det(I + T/\nu) = 1 + \sum_{k=1}^{\mathrm{rank}(T)} \nu^{-k} \mathrm{Tr}(\Lambda^k(T))$ (noting `KB-LMI` optimizes a log-det *difference* $\log\det(I+T/\nu) - \log\det(I+\widehat{\Sigma}_W/\nu)$, not a single determinant).
   - The **skew-symmetric part** ($G_{\mathrm{skew}}$) corresponds to the Grade-2 bivector $\frac{1}{2}\sum_{u,v} (G_{\mathrm{skew}})_{uv}(z_u \wedge z_v)$; for sequential time-series or ECG patch embeddings $H = (h_1, \dots, h_T)$, this yields the discrete **Lévy area** $A(H) = \frac{1}{2}\sum_{t=1}^{T-1} h_t \wedge h_{t+1}$, computable zero-$D\times D$ via the Binet–Cauchy Gram identity, motivating a hypothesis that explicit arrow-of-time / phase-order invariants may help temporal tasks missed by mean-pooled symmetric losses.
3. **Conjectural $O(D)$-Covariant Nuisance Fiber (Grassmannian Patch Subspace):** Fixed coordinate splits (`split_camr`) preserve strong Vision/ECG/P0 performance via an explicit nuisance buffer, whereas full-vector `O(D)`-invariant losses avoided BERT collapse. Representing each multi-patch sample as a low-rank patch subspace on the Grassmannian $\mathrm{Gr}(k, D)$ (invariant to internal $O(k)$ rotors) is a candidate $O(D)$-covariant nuisance fiber that removes any fixed coordinate cut `d_1`.
4. **Minority-Event (`Rare`) Hypothesis — Projector vs. Local Row-Normalized Repulsion:** On 1D P0, all **full-vector** projector-free objectives (`mmse_lw_direct`, `xfit_rel_*`, `kb_lmi`, `kb_ifr`, `kb_erhd`) clustered near `random` (`50.94%`, range `51.1–51.9%`), whereas coordinate-split `split_soft_nsr_quarter` (`57.69%`) and projected `PUB:mmse_lw` (`57.60%`) rose `+6 pp` above random, and projected `PUB:infonce` reached `67.94%`. Whether the remaining `+10 pp` gap to `PUB:infonce` comes from local row-normalized repulsion (hypothesized to avoid $O(p_{\mathrm{rare}})$ covariance downweighting) or from its `LN-64` projector is currently confounded and must be tested directly.

**Four Targeted Next-Round Experiments (prioritized by information per GPU-hour):**
1. **Zero-GPU CPU Readout Check (ECG `L8` Mild Tikhonov ZCA):** Evaluate mild Tikhonov ZCA (`η ∈ {0.3, 0.5, 0.7}`) on already-saved frozen Fold-9/Fold-10 `L8` embeddings of `kb_erhd`, `kb_ifr`, `split_camr_quarter`, and `mmse_lw_direct` to separate readout geometry distortion from genuine representation loss at `L8`.
2. **Tempered Cross-Fit Reliability (`alpha ∈ [0, 1]` + Energy Floor):** Replace `xfit_rel_rank`'s uncoupled scale-free `L_div` with a single-scale tempered reliability functional and energy floor; test jointly on Vision `ImageNette`, Text `val`, and ECG `Fold 9` (noting empirically that Round 2 eliminated Vision `zLift` while Vision `L4` still dropped from `84.96%` to `82.78–83.36%`, so tempering `xfit_rel_rank` may require more than removing `L_div` distortion alone).
3. **1D P0 `Rare` De-Confounder (`infonce_direct` + Perplexity-Calibrated Soft-Graph Local Repulsion):** Run `infonce` directly with `proj = nn.Identity()` alongside a parameter-free perplexity-calibrated local graph repulsion objective on P0 `Mixed` to separate the `LN-64` projector effect from local row-normalized repulsion on minority events.
4. **Zero-$D\times D$ Exterior / Grassmannian Prototypes:** Prototype and Lean-verify (a) Grade-2 Binet–Cauchy Lévy-area alignment on patch sequences for 1D P0 & 12-lead ECG, and (b) Grassmannian $\mathrm{Gr}(k, D)$ patch-subspace alignment as an $O(D)$-covariant nuisance fiber for Vision & ECG.

### 8.4 Round 2 Independent 3-Seat Post-Run Review Reconciliation

All Round 2 results, `losses/projector_free.py`, `lean/StableSSL/Unified.lean`, `metrics_summary.json`, `paired_bootstrap_cis.json`, `summary.md`, and public hygiene were audited independently by three seats (Neon, Codex Astra 6.3 High, and Claude Opus 5.6 High `claude-opus-5-6`):
- **Verified across all 3 seats:** Exact agreement across all archived table entries (`0` discrepancies across `918–1,004` audited cells, including all 8 corrected Round-1 Vision `last4_l2_legacy_mean` values), exact `153` run accounting (`112 + 41`), `26` Lean theorems in `Unified.lean` with `0 sorry` and standard axioms, clear adaptive-reuse disclosure, and clean public hygiene (zero cluster mount paths, object-storage URLs, job identifiers, private paths, or patient IDs).
- **Blocking & major revisions applied before commit:** Rewrote Section 8.1 to match exact code/Lean names, formulas, constants, and primal/dual execution (`kb_lmi` $\nu = 1/(2m)$ & $1 - \Delta\log\det/(m\log 2)$; `kb_ifr` Isotropic-Floor Resolvent $1 - (4/m)\sum\lambda|\lambda|$ & $\nu = \mathrm{Tr}(T)/m$; `kb_erhd` Evidence-Restricted Harmonic Diversity cross-fitted support-masked formulation; explicit `used_dual = 0.0` primal disclosure and Lean commuting-scalar / fixed-support / $s_k \ge 0$ scope); fixed `Unified.lean:45` phantom `ifr_hasDerivAt_s` docstring; fixed all four prose CI/range discrepancies (Line 18 legacy CI `+1.30`, Vision k-NN `-6.96 to -8.33`, P0 Rare `-0.31 to +0.48` and `-5.79 to -6.58` including `kb_lmi`); added omitted unfavorable Round-2 results (Vision L4 L2 losses vs `xfit_rel_rank`, Text `val` Mantis, ECG `L6` spikes `3.1%`, P0 `random = 50.94%`, non-monotonic BERT cut ordering); removed unarchived synthetic forensic numbers; scoped Round 1 locked-test / Section 7 / single-seed parity wording; reframed spike suppression, `PR_c` vs `RankMe` vs $k_e$, and Graph–Clifford synthesis strictly as hypotheses/conjectures; fixed exterior-power sum bound to $\mathrm{rank}(T)$; updated the experiment `README.md`; staged `Unified.lean` and excluded untracked `uv.lock`. Note: adding top-level `README.md` / `SKILL.md` / `docs/losses/` entries for projector-free objectives is deferred until a PR to `main` is prepared.
