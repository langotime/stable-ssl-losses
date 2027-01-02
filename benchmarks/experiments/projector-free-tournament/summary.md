# Projector-Free & Frozen-Subspace SSL Study — Results & Takeaways

**Scope:** Evaluates projector-free (`proj = nn.Identity()`) and frozen-orthogonal subspace (`FrozenOrthogonalHeadLoss`) multi-view SSL objectives against paired trainable-projector baselines (`MMSE-LW + BN/LN-MLP`) across **Vision** (`ImageNette` 400 ep), **Text** (`BERT-base` warm-start), **1D Time Series** (`P0`, 34 tasks), and **12-Lead Clinical ECG** (`PTB-XL`).

**Code & Proofs:** [`losses/projector_free.py`](../../../losses/projector_free.py), [`losses/covariance_snr.py`](../../../losses/covariance_snr.py), [`lean/StableSSL/ProjectorFree.lean`](../../../lean/StableSSL/ProjectorFree.lean), [`lean/StableSSL/Unified.lean`](../../../lean/StableSSL/Unified.lean), and [`lean/StableSSL/CLPR.lean`](../../../lean/StableSSL/CLPR.lean) (`lake build`: 0 errors, 0 warnings, 0 `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`).

**Machine-Readable Archives:**
- Initial 153-run tournament: [`metrics_summary.json`](metrics_summary.json) and [`paired_bootstrap_cis.json`](paired_bootstrap_cis.json) (paired 95% evaluation-unit bootstrap CIs).
- Validation/dev follow-ups (frozen-`Q`, nested Matryoshka, unshrunk `MMSE`, `CLPR`): [`val_dev_followups.json`](val_dev_followups.json) (per-seed and 2-seed means; zero new holdout scoring).

> **Split hygiene & uncertainty:** All results are 2-seed means (`seeds 42, 43`; `±` denotes 2-seed sample SD). Paired 95% CIs resample evaluation units at fixed training seeds. Text `test`, P0 `final`, and ECG `Fold 10` were scored once after model selection for the initial tournament (Tables 2.1–2.4) and reused as adaptive follow-ups for subsequent bounded-coordinate spectral (`KB-*`) runs. All later frozen-subspace, Matryoshka, unshrunk-`MMSE`, and `CLPR` runs were evaluated strictly on `val` / `dev`. ImageNette has a single `3,925`-image evaluation split, so Vision rankings are exploratory.

**Notation & Abbreviations** *(see also [`docs/glossary.md`](../../../docs/glossary.md))*:
- **`Q_k`**: Frozen `D × k` Haar-orthonormal projection applied inside `FrozenOrthogonalHeadLoss` (`Y = H Q_k` in `fp64`); `_nb` denotes `nested_basis=True`.
- **`PR_c` / `>3×` Spikes**: Centered participation ratio of encoder features / fraction of samples whose pre-final-LayerNorm patch norm `max/p50` exceeds `3×`.
- **`T2P@1` / `Mantis@10`**: Text technical-to-plain paraphrase Recall@1 / two-direction average cross-modal Recall@10 against frozen `MantisV2`.
- **`Sup5` / `Diag-44` / `L6`, `L8`**: PTB-XL 5-superclass / 44-diagnostic-class macro-AUROC at transformer layers 6 and 8.
- **`P0` / `BOOM`**: 34-task 1D time-series benchmark (`UCR-12` classification, `Rare` spike F1, `Sine` frequency MAE, and `BOOM` observability-window MAE).
- **`Diff-KB` / `d_1`-free / `r_deb`**: Bounded geometric-median coordinate transform / methods needing no coordinate-split width `d_1` / debiased cross-view trace reliability ratio `tr(S_deb) / tr(T)`.

---

## 1. Practical Verdict

**Keep `MMSE-LW (shrink=True)` with its paired trainable projector (`design_projector`) as the default.** Across all four benchmarks, no single projector-free objective dominates every modality, and removing the discarded training MLP buys little practical benefit unless a real constraint forbids trainable heads.

When trainable projectors are disallowed, **`FrozenOrthogonalHeadLoss(base_loss="mmse_lw", base_kwargs={"shrink": True})`** is the strongest experimental cross-modal fallback: it stays within `0.0–1.3 pp` of trained `BN/LN-MLP` on Vision (`k = 64`), ECG Super-5 (`k = 64`), and Text `val` `Mantis@10` (`k = 127`), with zero collapse and `<0.7%` pre-LN spikes, though it trails by `2.20 pp` on Text `val` `T2P@1` and subspace width `k` remains a per-modality choice (`k = 64` on Vision/ECG, `k = 127` on Text, `k = 128` on P0 UCR). **`Split-CAMR` (`split_ratio=0.5`)** is a Vision-only specialist (`89.25%`, exploratory), not a cross-modal default.

| Modality & Metric | Trained Projector (`MMSE-LW`) | Best Frozen-Orthogonal `MMSE-LW` | Best Specialized Projector-Free | Gap (Trained minus Frozen `MMSE-LW`) |
| :--- | :--- | :--- | :--- | :--- |
| **Vision** (`ImageNette`, Last-4 / `L12` L2) | `BN-MLP`: `88.17% / 86.97%` | `Q_64`: `86.84% / 86.17%` | `Split-CAMR` (`0.5`): **`89.25% / 88.62%`** | `+1.33 / +0.80 pp` |
| **Text `val`** (`T2P@1` / avg `Mantis@10`) | `BN-MLP`: **`97.22% / 70.00%`** | `Q_127`: `95.02% / 68.95%` *(Nested: `95.51% / 69.04%`)* | `CrossFitReliability(rank)`: `95.07% / 67.87%` *(test: `95.80% / 70.90%`)* | `+2.20 / +1.05 pp` |
| **ECG Fold 9** (`L8` / `L6` Super-5 AUROC) | `LN-MLP`: `0.9100 / 0.9141` | `Q_64`: **`0.9102 / 0.9138`** | `Split-CAMR` (`0.25`): `L8 k-NN 0.8954` *(L8 L2 `0.870`)* | `-0.0002 / +0.0003` |
| **1D P0 `Mixed`** (`UCR-12` / `Rare` F1 / `Sine` ↓) | `LN-64` (`final`): `90.6% / 57.6% / 5.22` | `Q_64` (`dev` pooled): `92.3% / 59.7% / 5.85` | `Split-Soft-NSR` (`0.25`, `final`): `91.8% / 57.7% / 6.55` | Task-dependent *(separate splits; InfoNCE leads `Rare` `67.9%`)* |

---

## 2. Verified Cross-Modal Results

### 2.1 Vision (`ImageNette` 400 ep, `ViT-S/8`, `D = 384`, `B = 256`, `V = 4`)

| Method (CLI arm ID) | Head | Last-4 L2 (%) | `L12` L2 (%) | Raw k-NN Last-4 (%) | `L12` `PR_c` | `L12` `>3×` Spikes | Clip % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Split-CAMR `0.5`** (`split_camr_half`) | `Identity` | **89.25 ± 0.04** | **88.62** | **86.27 ± 0.36** | 79.5 | **0.00%** | 0.03% |
| Split-CAMR `0.25` (`split_camr_quarter`) | `Identity` | 88.69 ± 0.04 | 88.89 | 85.83 ± 0.07 | 93.8 | 0.00% | 0.04% |
| MMSE-LW BN-MLP *(anchor, `mmse_lw_bn_mlp`)* | `BN-MLP` | 88.17 ± 0.38 | 86.97 | 85.29 ± 0.31 | 93.5 | 0.05% | 0.00% |
| CLPR on `Q_192` (`clpr_q_auto`) | `Frozen Q_192` | 86.92 | 86.94 | 84.80 | 75.6 | 0.11% | 0.02% |
| **Frozen `Q_64` MMSE-LW** (`mmse_lw_q64`) | `Frozen Q_64` | 86.84 | 86.17 | 83.58 | 63.5 | 0.66% | 0.14% |
| CLPR full `H` (`clpr_full`) | `Identity` | 86.62 | 85.96* | 84.24 | 71.9 | 0.01% | 0.02% |
| Frozen `Q_64` unshrunk MMSE (`mmse_q64_unshrunk`) | `Frozen Q_64` | 86.52 | 86.42 | 84.46 | 53.3 | 0.11% | 0.04% |
| Nested MMSE-LW (`nested_mmse_q_auto`) | `Frozen Q_192` | 85.43 | 83.46 | 82.62 | 129.5 | 0.45% | 0.11% |
| Direct MMSE-LW (`mmse_lw_direct`) | `Identity` | 85.10 ± 0.29 | 82.39 | 82.45 ± 0.79 | 273.6 | 0.00% | 0.00% |
| Frozen `Q_192` MMSE-LW (`mmse_lw_q_auto`) | `Frozen Q_192` | 84.98 | 81.76 | 81.97 | 132.0 | 1.58% | 0.08% |
| CrossFitReliability rank (`xfit_rel_rank`) | `Identity` | 84.96 ± 0.77 | 81.01 | 77.41 ± 0.34 | 193.8 | 0.79% | 0.01% |
| KB-IFR (`kb_ifr`) | `Identity` | 83.36 ± 1.51 | 79.85 | 78.24 ± 0.68 | 231.2 | 20.71% | 0.02% |
| KB-LMI (`kb_lmi`) | `Identity` | 82.80 ± 0.32 | 78.74 | 77.94 ± 0.90 | 281.3 | 26.29% | 0.05% |
| KB-ERHD (`kb_erhd`) | `Identity` | 82.78 ± 0.11 | 79.68 | 79.31 ± 0.04 | 311.8 | 0.08% | 0.88% |

- \*`clpr_full` seed 42 `L12` selected the upper `C = 10` probe bound.
- **Basis confound:** `mmse_lw_q64` used the earlier non-nested Haar basis, whereas `mmse_q64_unshrunk` used `nested_basis=True`.
- **Paired image bootstrap 95% CIs (`N = 3,925`, `B = 2,000`):** `split_camr_half` vs. `mmse_lw_bn_mlp` Last-4 `+1.08 pp [+0.38, +1.75]` on the extended `C` grid (`+0.48 pp [-0.31, +1.30]` on the legacy `C` grid, overlapping zero), `L12 +1.66 pp [+0.93, +2.39]`; vs. `mmse_lw_direct` Last-4 `+4.15 pp [+3.35, +5.03]`.

### 2.2 Warm-Start Text (`langotime/stable-ssl-losses-text`, `BERT-base`, `D = 768`, `B = 128`, `V = 8`)

All `Mantis@10` values average `technical_to_mantis` and `plain_to_mantis` (`1,024` rows, `2,000` fit pairs; `0` neural pairs). Controls on `test`: step-0 `BERT-base` `T2P@1 = 11.33%`, `RankMe = 141.0`; `TF-IDF` `T2P@10 = 63.77%`.

| Method (CLI arm ID) | Split | Head | `T2P@1` (%) | `Mantis@10` avg (%) | `PR_c` | `RankMe` | Clip % |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| MMSE-LW BN-MLP *(anchor, `mmse_lw_bn_mlp`)* | `val` / `test` | `BN-MLP` | **97.22 / 97.71** | **70.00 / 71.85** | — | `226.8 / 224.9` | 0.00% |
| CrossFitReliability rank (`xfit_rel_rank`) | `val` / `test` | `Identity` | `95.07 / 95.80` | `67.87 / 70.90` | — | `395.2 / 388.0` | 0.00% |
| Nested MMSE-LW (`nested_mmse_q_auto`) | `val` | `Frozen Q_127` | 95.51 | 69.04 | 55.2 | 337.1 | 0.00% |
| **Frozen `Q_127` MMSE-LW** (`mmse_lw_q_auto`) | `val` | `Frozen Q_127` | 95.02 | 68.95 | 59.2 | 352.5 | 0.00% |
| Frozen `Q_127` unshrunk MMSE (`mmse_q_auto_unshrunk`) | `val` | `Frozen Q_127` | 93.75 | 67.46 | 48.7 | 328.7 | 0.00% |
| Frozen `Q_64` MMSE-LW (`mmse_lw_q64_nb`) | `val` | `Frozen Q_64` | 91.75 | 65.31 | 44.1 | 290.1 | 0.00% |
| Frozen `Q_64` unshrunk MMSE (`mmse_q64_unshrunk`) | `val` | `Frozen Q_64` | 89.70 | 63.48 | 39.4 | 267.6 | 0.00% |
| Direct MMSE-LW (`mmse_lw_direct`) | `val` / `test` | `Identity` | `87.89 / 90.97` | `66.36 / 68.51` | — | `280.0 / 280.7` | 0.00% |
| KB-LMI (`kb_lmi`) | `val` / `test` *(adapt.)* | `Identity` | `92.04 / 92.63` | `64.72 / 68.80` | `67.7 / 69.6` | `283.3 / 287.8` | 0.00% |
| KB-IFR (`kb_ifr`) | `val` / `test` *(adapt.)* | `Identity` | `90.28 / 90.77` | `64.16 / 67.92` | `47.4 / 47.4` | `266.7 / 269.6` | 0.00% |
| KB-ERHD (`kb_erhd`) | `val` / `test` *(adapt.)* | `Identity` | `90.19 / 90.53` | `64.58 / 67.02` | `71.0 / 70.8` | `337.9 / 340.9` | 2.20% |
| Split-CAMR `0.25` (`split_camr_quarter`) | `val` | `Identity` | 62.89 | 53.20 | — | 93.7 | 0.00% |
| Split-CAMR `0.5` (`split_camr_half`) | `val` | `Identity` | 42.58 | 22.85 | — | 18.1 | 0.00% |
| CLPR on `Q_127` (`clpr_q_auto`) | `val` | `Frozen Q_127` | **28.76** | **33.84** | **11.0** | **90.3** | 0.00% |
| CLPR full `H` (`clpr_full`) | `val` | `Identity` | **28.37** | **28.61** | **11.4** | **54.4** | 0.00% |

- **Paired 256-block bootstrap 95% CIs on `test`:** `xfit_rel_rank` vs. `mmse_lw_direct` `T2P@1 +4.83 pp [+3.66, +6.15]`, `Mantis@10 +2.39 pp [+0.95, +3.83]`; vs. `mmse_lw_bn_mlp` `Mantis@10 -0.95 pp [-2.61, +0.59]`, `T2P@1 -1.90 pp [-2.93, -0.93]`.
- **Probe grid note:** All new unshrunk-`MMSE` and `CLPR` Ridge probes selected the lower grid edge `α = 0.1`.

### 2.3 12-Lead Clinical ECG (`PTB-XL`, `ViT-1D-Small`, `D = 384`, `B = 256`, `V = 4`, 5k steps)

Unique-patient splits: `15,023` train (Folds 1–8), `1,942` Fold 9 `val`, `1,904` Fold 10 `test`. Fold-9 controls: `voltage_only` `L8` Sup5 `0.8031`; `FFT` `0.8420`; `random_init` `L8` `0.8524` (`L6` `0.8586`, `L8` AFIB `0.8783`).

| Method (CLI arm ID) | Split | Head | `L8` Sup5 | `L6` Sup5 | `L8` k-NN | `L6` Diag-44 | `L8` AFIB | `L6` AFIB | `L8` `PR_c` | `L8` `>3×` |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MMSE-LW LN-MLP *(anchor, `mmse_lw_ln_mlp`)* | `F9` / `F10` | `LN-MLP` | `0.9100 / 0.9045` | `0.9141 / 0.9081` | `0.8765 / 0.8683` | `0.8964 / 0.9120` | `0.9541` *(F9)* | `0.9651` *(F9)* | 22.3 | **0.05%** |
| **Frozen `Q_64` MMSE-LW** (`mmse_lw_q64_nb`) | `F9` | `Frozen Q_64` | **0.9102** | 0.9138 | 0.8774 | 0.8874 | 0.9493 | 0.9530 | 30.4 | **0.05%** |
| Frozen `Q_64` unshrunk MMSE (`mmse_q64_unshrunk`) | `F9` | `Frozen Q_64` | 0.9093 | **0.9143** | 0.8751 | 0.8901 | 0.9275* | 0.9532 | 22.8 | **0.05%** |
| Nested MMSE-LW (`nested_mmse_q_auto`) | `F9` | `Frozen Q_192` | 0.9056 | 0.9104 | 0.8866 | 0.8740 | 0.9226 | 0.9467 | 89.2 | 0.05% |
| Frozen `Q_192` MMSE-LW (`mmse_lw_q_auto`) | `F9` | `Frozen Q_192` | 0.9031 | 0.9078 | 0.8886 | 0.8780 | 0.9243 | 0.9451 | 95.3 | 0.05% |
| Direct MMSE-LW (`mmse_lw_direct`) | `F9` / `F10` | `Identity` | `0.8965 / 0.8893` | `0.9042 / 0.8995` | `0.8871 / 0.8785` | `0.8838 / 0.8844` | `0.8922` *(F9)* | `0.9101` *(F9)* | 258.0 | 98.7% |
| CLPR on `Q_192` (`clpr_q_auto`) | `F9` | `Frozen Q_192` | 0.8937 | 0.9000 | 0.8793 | 0.8785 | 0.9124 | 0.9183 | 158.7 | 0.08% |
| CrossFitReliability rank (`xfit_rel_rank`) | `F9` / `F10` | `Identity` | `0.8890 / 0.8812` | `0.9080 / 0.9021` | `0.8901 / 0.8838` | `0.8835 / 0.8939` | `0.8845` *(F9)* | `0.9276` *(F9)* | 293.8 | 97.7% |
| Split-CAMR `0.25` (`split_camr_quarter`) | `F9` / `F10` | `Identity` | `0.8697 / 0.8601` | `0.9081 / 0.9025` | **`0.8954 / 0.8864`** | `0.8912 / 0.9043` | `0.9462` *(F9)* | `0.9585` *(F9)* | 287.9 | 10.7% *(F9)* |
| Split-CAMR `0.5` (`split_camr_half`) | `F9` | `Identity` | **0.8277** | 0.9060 | 0.8908 | 0.8907 | 0.9128 | 0.9491 | 293.4 | 98.3% |
| KB-IFR (`kb_ifr`) | `F9` / `F10` *(adapt.)* | `Identity` | `0.8061 / 0.7940` | `0.8902 / 0.8825` | `0.8630 / 0.8570` | `0.8719 / 0.8735` | `0.8529` *(F9)* | `0.9150` *(F9)* | 298.0 | 52.9% *(F9)* |
| CLPR full `H` (`clpr_full`) | `F9` | `Identity` | **0.7753** | 0.8936 | 0.8737 | 0.8725 | 0.8655 | 0.9248 | **298.8** | 18.8% |
| KB-ERHD (`kb_erhd`) | `F9` / `F10` *(adapt.)* | `Identity` | `0.7665 / 0.7723` | `0.8837 / 0.8797` | `0.8793 / 0.8712` | `0.8625 / 0.8580` | `0.8598` *(F9)* | `0.9121` *(F9)* | 304.2 | 0.70% *(F9)* |
| KB-LMI (`kb_lmi`) | `F9` | `Identity` | **0.7613** | 0.8952 | 0.8744 | 0.8793 | 0.8725 | 0.9457 | 299.9 | 97.6% |

- \*`mmse_q64_unshrunk` `L8` AFIB splits `0.9556` (seed 42) vs. `0.8995` (seed 43).
- **Readout-depth effect:** On `mmse_q64_unshrunk`, intermediate layer `L4` (`pre-LN`) reaches `Sup5 0.9130`, `Diag-44 0.9076` (`+0.042` over `L8`), `Rhythm 0.8694` (`+0.080`), and `AFIB 0.9649` — readout depth outweighs most loss changes on ECG.
- **Fold-10 paired patient CIs (`N = 1,904`):** `split_camr_quarter` vs. `LN-MLP` `L8 k-NN +1.81 pp [+1.24, +2.45]`, `L6 Sup5 -0.56 pp [-0.92, -0.23]`, `L8 Sup5 -4.43 pp [-5.02, -3.84]`.

### 2.4 1D Time-Series P0 (`ViT-XS`, `D = 256`, `B = 256`, `V = 3`, 34 tasks, `Mixed`)

**`final` split (initial tournament & adaptive `KB-*` follow-ups):**

| Method (CLI arm ID) | Head | `UCR-12` (%) | `Rare` F1 (%) | `Sine` MAE ↓ | `BOOM` MAE ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Published InfoNCE (`PUB:infonce`) | `LN-64` | 90.97 | **67.94** | 8.43 | 16.39 |
| Published MMSE-LW (`PUB:mmse_lw`) | `LN-64` | 90.63 | 57.60 | **5.22** | **15.30** |
| Split-AI-CAMR radii (`split_ai_camr_radii`, Mixed only) | `Identity` | **92.66** | 52.14 | 8.55 | 15.67 |
| Split-Soft-NSR `0.25` (`split_soft_nsr_quarter`) | `Identity` | 91.77 | 57.69 | 6.55 | 16.63 |
| Split-CAMR `0.5` (`split_camr_half`) | `Identity` | 91.43 | 52.52 | 7.17 | 15.95 |
| KB-IFR (`kb_ifr`, adaptive `final`) | `Identity` | 89.76 | 51.80 | 8.06 | 16.26 |
| Direct MMSE-LW (`mmse_lw_direct`) | `Identity` | 89.64 | 51.42 | 5.43 | 17.35 |
| CrossFitReliability rank (`xfit_rel_rank`) | `Identity` | 89.05 | 51.11 | 5.77 | 17.45 |
| CrossFitReliability SG (`xfit_rel_sg`) | `Identity` | 89.05 | 50.96 | 5.99 | 17.05 |
| KB-ERHD (`kb_erhd`, adaptive `final`) | `Identity` | 89.04 | 51.89 | 9.40 | 17.46 |
| KB-LMI (`kb_lmi`, adaptive `final`) | `Identity` | 88.59 | 51.11 | 7.54 | 17.24 |
| Random init (`random`) | — | 83.11 | 50.94 | 13.84 | 16.58 |

**`dev` split only (frozen-`Q` & nested follow-ups; not directly comparable to `final` `BOOM` scale):**

| Method (CLI arm ID) | Head | `UCR-12` pooled (`n=596`) (%) | `Rare` F1 (%) | `Sine` MAE ↓ | `BOOM` `dev` MAE ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Frozen `Q_64` MMSE-LW (`mmse_lw_q64`) | `Frozen Q_64` | 92.28 | **59.67** | **5.85** | **1.64** |
| Frozen `Q_128` MMSE-LW (`mmse_lw_q_auto`) | `Frozen Q_128` | 92.11 | 58.22 | 5.98 | 2.22 |
| Nested MMSE-LW (`nested_mmse_q_auto`) | `Frozen Q_128` | **93.46** | 55.27 | 5.95 | 1.96 |

- On P0 `dev`, unweighted `UCR-12` is noisy on tiny splits (`BirdChicken` `n = 4`, `Coffee` `n = 6`), so the table reports pooled accuracy over all `596` dev examples (`val_dev_followups.json` stores both).
- Across pretraining-regime ablations (`Synthetic`, `Real`, `Mixed`), `Mixed > Real` holds on `UCR-12` (`5/6` arms) and `Sine` (`6/6`), while `Real > Mixed` holds on `Rare` (`6/6`).

---

## 3. Key Empirical Findings & Negative Results

1. **Frozen-subspace bypass & Matryoshka prefix audit (`val` / `dev` checkpoints):**
   - **Evaluating on a prefix `H Q_k` does not beat `Full H`** on linear or cross-modal probes in any modality (`Full H` wins everywhere except localized Vision `L12` k-NN `+0.59 pp` and P0 `BOOM` `dev` MAE `1.64 → 1.36`).
   - **Outer Matryoshka rings lost linear accuracy while preserving local neighborhoods:** Under `NestedMMSELWLoss` (`prefix_weighting="trace"`), linear semantics concentrated in `prefix_64`, while outer orthogonal rings collapsed linearly yet kept k-NN / paraphrase retrieval near intact. Widening `Q` from `64` to `192` still reduced Vision `L12` (`-2.7` to `-4.4 pp`) and ECG Rhythm/AFIB.

   | Nested Slice (`NestedMMSELWLoss`) | Vision `L12` L2 / k-NN (%) | ECG `L8` Sup5 L2 / k-NN | Text `val` Mantis@10 / T2P@1 (%) |
   | :--- | ---: | ---: | ---: |
   | Inner `prefix_64` | `82.3 / 81.9` | `0.883 / 0.885` | `46.2 / 95.2` |
   | Middle ring (`64..128` or `64..96`) | `34.2 / —` | `0.725 / —` | `9.2 / —` |
   | Outer ring (`128..192` or `96..127`) | `26.7 / 81.2` | `0.647 / 0.885` | `10.1 / 94.0` |

   - **Task-dependent role of the orthogonal complement (directions unseen by the loss):** On Vision, `H Q_64` concentrates class signal (`85.2%` vs. `77.5%` on random 64-d projections of the orthogonal complement). On ECG and 1D P0, the opposite holds: random 64-d projections of the complement beat `H Q_64` on ECG Rhythm (`+6.0 pp`) and AFIB (`+1.9 pp`), and the complement alone beats `Full H` on P0 `Rare` F1 (`0.630` vs. `0.597`).
2. **Removing Ledoit-Wolf shrinkage (`shrink=False`) is not a general fix:**
   - Ideal unshrunk `MMSE` is `GL(k)`-invariant (`CLPR.lean`), and `B(V-1) = 768–896 >> k` yielded zero Cholesky retries. Removing shrinkage reduced `PR` on all three tested modalities (`63.5 → 53.3` Vision, `30.4 → 22.8` ECG, `59.2 → 48.7` Text), but did **not** raise Vision linear accuracy (noting the nested vs. non-nested `Q_64` basis confound), increased seed variance on ECG `L8` AFIB, and consistently lowered Text `val` (`-1.3` to `-2.1 pp`).
3. **Opposite SNR failures of `CLPR` and `Split-CAMR` across modalities:**
   - **`CLPR` (`1 - r_deb · (1 + log PR) / (1 + log m)`):** Behavior is consistent with SNR-regime coupling. On low-SNR warm-start Text (`r_deb ≈ 0.014–0.020` at step 1), multiplying the `PR` factor by tiny `r_deb` weakens rank pressure, consistent with BERT collapse (`RankMe 280 → 54–90`, `Mantis 28.6–33.8%`). On saturated-SNR ECG (`r_deb → 0.999`), maximizing `log PR` flattens `L8` (`PR = 299`, `L8` Sup5 `0.775`, below `random_init`). Only mid-SNR Vision (`r_deb: 0.15 → 0.87`) avoids both extremes.
   - **`Split-CAMR` (separate additive angular invariance + diversity terms):** Reaches `89.25%` on Vision (`split_ratio=0.5`, exploratory; legacy-grid CI includes zero), but likewise collapses warm-start Text (`RankMe 18.1`, `Mantis 22.9%`) and degrades ECG `L8` (`0.828`), showing that fixed split-angular weights do not transfer across modalities.
4. **Endogenous adaptive `k` fails:**
   - Mean-normalized top-`k` (`1 - (1/k) ∑ r_i`) is minimized at `k = 1` (`CLPR.lean: adaptive_mean_top_k_collapse`), while fixed-denominator normalization admits a minimum at `k_max` (`fixed_denom_top_k_monotone`). Empirically, endogenous SNR also orders modalities backward: at `k = 64`, ECG loss is `~1e-4` (high SNR, where widening hurts) while Text loss is `~0.65` (low SNR, where widening helps).
5. **Unified bounded-coordinate spectral losses (`KB-LMI`, `KB-IFR`, `KB-ERHD`):**
   - Avoid BERT collapse (`RankMe 267–341`, `KB-LMI` `64.7%` `val` / `68.8%` `test` Mantis) and `KB-ERHD` cuts ECG `L8` spikes to `0.70%` at `PR = 304`, but all three trail `MMSE-LW` on Vision (`82.8–83.4%`), 1D P0 `Rare` (`51.1–51.9%`), and ECG `L8` linear probes (`0.76–0.81`).

---

## 4. Formal Verification Scope (`lean/StableSSL/`)

All three modules (`57` theorems total) build cleanly under `lake build` (`warningAsError = true`, `0 sorry`, axioms `[propext, Classical.choice, Quot.sound]`):
- [`ProjectorFree.lean`](../../../lean/StableSSL/ProjectorFree.lean) (`18` theorems): direct matrix-level cross-view diversity bounds, Helmert centering, unbiased cross-view scalar identity, rank-normalized nuclear bound, and per-mode scalar derivatives for `CrossFitReliabilityLoss`.
- [`Unified.lean`](../../../lean/StableSSL/Unified.lean) (`26` theorems): `scale_free_local_singularity`, `Diff-KB` trace conservation, Sylvester/Woodbury duals, and commuting-eigenmode bounds/derivatives for `KB-LMI`, `KB-IFR`, and `KB-ERHD`.
- [`CLPR.lean`](../../../lean/StableSSL/CLPR.lean) (`13` theorems): `mmse_gl_congruence_invariant` (at zero jitter), `shrunk_mmse_equal_allocation` (fixed isotropic noise target), `adaptive_mean_top_k_collapse` / `fixed_denom_top_k_monotone`, and scalar bounds, white-noise penalty (`R = 1, V = 2` and `P ≥ e`), and exact infinitesimal mode-entry `HasDerivAt` (`log P / (log P + 2) < 1 - 2 / P` for `log P + 2 < P`) for `CLPRLoss`.
