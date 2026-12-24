# Projector Constructor Study — Summary Archive (`#47`–`#55`)

This archive records the empirical results, controls, caveats, and Panel Reviews #1–#5 behind [`losses/projector_design.py`](../../../losses/projector_design.py) and [`lean/StableSSL/Projectors/ConstructorLaws.lean`](../../../lean/StableSSL/Projectors/ConstructorLaws.lean).

## 1. Protocol & Split Hygiene

- **Zero-pair neural training:** Strictly `0` TS–text pairs were used during neural training in all runs.
- **Pair accounting (text / PRH):** `20,000` unlabeled SSL text groups (`8` views/group), `2,000` paired fit rows for frozen `MantisV2` / `catch22+FFT` / `random_init_ts` aligners (`GroupKFold` CV by `facts`, with column standardization strictly inside inner folds in Stage 4), and `1,024` validation rows (`512` familiar + `512` novel fact tuples). Dataset v2 `test` rows were skipped prior to JSON deserialization and never opened.
- **Scope disclosures:**
  - Stages 4.1 (`BAAI/bge-large-en-v1.5`) and 4.2a (from-scratch `384d` 12L BERT) test **new encoder regimes and untouched seeds `81, 82` on previously used evaluation sets** (`Dataset v2 val`, `fresh_stage2_gallery`, `MantisV2` anchors) — not new evaluation items.
  - Stage 4.2b (`ViT-S/8` from scratch on `ImageNette`, 100 epochs, `B=256, V=4`, seeds `81, 82`) explicitly discloses prior `BN` vs `LN` reference exposure on `ImageNette`; runs were evaluated at epoch 100 without intermediate trajectory checkpoints, and one run (`s82-vit-mmse-base_identity`) resumed from its epoch-50 Spot checkpoint prior to RNG-state saving.
  - Text `SIGReg` runs used matched all-view pooling (`n_global=None`, departing from the repo's two-global-anchor historical text recipe so `SIGReg` and `MMSE-LW` shared identical view pooling).
  - All 95% CIs below are cluster-block (`256` validation blocks, `8` `freshFoil` blocks, `3,925` ImageNette validation images) paired bootstrap intervals **conditional on the trained seeds** — they do not capture seed-to-seed variance, so per-seed values are reported alongside every headline number.

## 2. Closed Atomic Verdicts (`#48`–`#55`)

| Issue | Claim / Phase | Verdict | Headline Outcome |
| --- | --- | --- | --- |
| `#48`–`#50` | Stage 1 audit (27 pretrained BERT runs) | `inconclusive` | Post-hoc whitening / probes narrowed part of the head gap without isolating a single mechanism. |
| `#51` (`H3a`) | `MMSE-LW` `D_out` scales purely as `D/(B-1)` | `inconclusive` | Confirmed `mmse_unshrunk` stall & matched-sample `DiD` `+1.27 pp`, but cross-batch `D=512` reversal (`−2.29 pp` @ `B=128` vs `−0.29 pp` @ `B=64`) refuted pure `D/(B-1)` scaling. |
| `#52` (`H3b`) | `SIGReg` is invariant to `D_out` up to `d_encoder` | `refuted` | `SIGReg` dropped `−6.64` to `−12.35 pp` at `D=768`. 3-arm causal follow-up showed 1 learned scalar recovers `+5.13 pp` `valNov` / `+8.69 pp` `M_TS2T` over `D=768`, while `D=512` non-monotonic dip (`69.78%`) remains open. |
| `#53` (`H4a`) | Nonlinear MLP gain comes solely from `GELU` | `inconclusive` | Gain split evenly between `GELU` and hidden width; 2nd hidden layer added `+1.60 pp`; `LN` lost `−0.44 pp`. Discovered `H` vs `Z` Procrustes split (`MMSE-LW` `Z` `70.5–71.4%` vs `H` `64.2–65.2%`; `SIGReg` `H > Z` `+8.1–13.4 pp`). |
| `#54` (`H4b`) | `Loss × Norm` (`SIGReg` needs `BN`, `MMSE-LW` is robust) | `supported` | 3-seed `DiD`: `SIGReg(BN−LN) − MMSE(BN−LN) = +9.44 pp [+7.58, +11.33]` (`+6.48 / +4.82 pp` `MantisV2` Ridge). |
| `#55` (`H5`) | Generalization of `design_projector` across 3 new encoder regimes | `inconclusive` | Core safety (`SIGReg` bundled `BN+D≤d/2`, `MMSE-LW` stability, `H_Proc` protection, `SIGReg H>Z` Ridge) held; two constructor branches (`no-BN SIGReg rand_orth` on BGE, `MLP head_Z` Procrustes on scratch) and `wide_linear` `text→TS` Ridge did not transfer uniformly, and the 4-factor Vision reference head won by `+1.35 pp`. |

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

- **Caveats:** `vit-sigreg-ctor_bn` vs `vit-sigreg-base_d384` (`+51.97 pp`) compares a healthy bundled constructor head against a collapsed baseline (below archived random-init `47.1%` L12 linear / `32.05%` k-NN) — report as collapse avoidance, not a pure width gain. `vit-mmse-base_ref_mlp2_bn256` (`+1.35 pp [+0.59, +2.06]` over `ctor_bn`) changes depth, hidden width, output width, and activation simultaneously.

## 4. Compute & Independent Review Provenance

- **Active Spot H100 compute:** Stage 1 + Stage 2 + SIGReg diagnostic (~`$21.6`); Stage 4 active training `12.05` GPU-h (`6.07` BGE + `2.73` scr384 + `3.25` Vision) + `~0.95` GPU-h eval (`~13.0` GPU-h active; preemption restart deltas recovered via checkpoints).
- **Mandatory 3-model Independent Panel Reviews (#1–#5):** All stages reviewed by **Codex Astra High** (`gpt-6.3-astra`), **Claude Opus High** (`opus` high effort), and **agy Neon High** (`Gemini Neon (High)`). Panel Review #5 voted 2–1 (`Opus`: `inconclusive`, `Neon`: `inconclusive`, `Astra`: `supported` with caveats) to close `#55` as `inconclusive` with named supported sub-claims, and all code/doc/reproducibility blockers identified by the panel were fixed prior to commit.
