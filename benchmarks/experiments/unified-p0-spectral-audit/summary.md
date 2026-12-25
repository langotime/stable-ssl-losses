# Unified Projector–Loss Study P0: Spectral Audit (`#68`), Gram Decomposition (`#69`), and Whitened-`H` Control (`#70`)

- **Plan:** `#67` · **Atomic Hypotheses:** `#68` (`H7a`, **`inconclusive`**), `#69` (`H7b`, **`inconclusive`**), `#70` (`H7c`, **`supported`**)
- **Code / Commit:** `benchmarks/text/p0_spectral_audit.py` on branch `feat/unified-projector-loss-p0-p1` (commit `3ad3501`)
- **Pinned Inputs:** [`langotime/stable-ssl-losses-text-embeddings`](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings/tree/53502ab92bae5375090b689fc39a7a0243109328/projector-study) rev `53502ab92bae5375090b689fc39a7a0243109328` (SHA-256 verified), local CPU (`16.8 min`), real `pycatch22` (`feature_dim: 54`, `pycatch22_installed: True`).
- **Metrics JSON & HF Manifest:** [`p0_metrics.json`](p0_metrics.json) · [`hf_manifest.json`](hf_manifest.json)
- **Open Hugging Face Artifacts (`764dc6dd95d5be23787169fcf49229500b348902`):** [`langotime/stable-ssl-losses-text-embeddings/unified-study/`](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings/tree/764dc6dd95d5be23787169fcf49229500b348902/unified-study) ([SHA-256 `manifest.json`](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings/blob/764dc6dd95d5be23787169fcf49229500b348902/unified-study/manifest.json), `97` files / `692.2 MiB`, SHA-256 `7b91c1466b00196bf84500c035eff2c805b5876d7f7fae8cbfdbde03f406f20e`).
- **Post-Run Review Panel:** Independently audited by 3 frontier model families (`Codex Astra High`, `Claude Opus High`, `agy Neon High`); all blocking and non-blocking review corrections are incorporated below.

## 1. Hygiene & Pair Accounting

- **Zero-pair neural training:** `0` TS–text pairs used in neural training or spectral/ZCA fitting.
- **Dataset v2 `test` isolation:** `load_dataset_no_test` skips `test` rows prior to JSON decoding and loads only `fit_*` / `val_*` anchor arrays (raw file read only for SHA-256 verification).
- **Pair budgets:** `2,048` SSL text–text pairs (spectral/ZCA readout fit bank; note archived neural encoders were pretrained on `20,000` SSL text groups, `6` source texts/group, `8` sampled views), `2,000` downstream TS–text alignment fit rows, `1,024` validation rows (`512` novel + `512` familiar across `256` blocks), and `256` independently worded Fresh Foil items (`8` blocks).
- **Uncertainty note:** All 95% CIs are block-paired bootstrap intervals conditional on the archived checkpoints; P0 readout-variant and `η` comparisons are exploratory on validation.

## 2. `#68` (`H7a`) — Frozen Generalized-MMSE Spectral Readouts — Verdict: `inconclusive`

**Provenance note:** `bert768_initial` is MLM-pretrained `google-bert/bert-base-uncased` (0 SSL fine-tuning, loaded via `from_pretrained`), whereas `bert768_random` (`stage2_h4a_mmse/features/random.safetensors`) and `scr384_initial` (`12L 384d` BERT) are truly randomly initialized.

| Checkpoint (provenance) | `train_centered` Nov / Foil / Mantis Proc / Ridge | `gen_mmse_d32` Nov (Δ vs cent, 95% CI) / Foil / Mantis Proc | `gen_mmse_d256` Nov / Foil / Mantis T→TS Proc / T→TS Ridge / TS→T Ridge | Permuted-View Null d32 Nov | `centroid_pca_d32` Nov (Δ vs cent) | Plain `lw_zca` Nov |
| --- | --- | --- | --- | ---: | --- | ---: |
| `bert768_random` (random init, 0 SSL) | `33.79%` / `48.52%` / `43.36%` / `53.61%` | `98.14%` (`+64.36`) / `50.00%` / `40.92%` | `91.11%` / `51.37%` / `58.59%` / `58.98%` / `84.67%` | `4.30%` | `47.95%` (`+14.16 pp`) | `7.62%` |
| `bert768_initial` (MLM pretrained, 0 SSL) | `10.94%` / `49.84%` / `22.36%` / `46.19%` | `78.52%` (`+67.58` `[+63.87,+71.39]`) / `49.96%` / `30.27%` | `49.51%` / `49.80%` / `48.93%` / `49.02%` / `65.92%` | `6.28%` | `9.96%` (`-0.98 pp`) | `12.21%` |
| `bert768_s74_mmse_bn` (SSL trained) | `97.27%` / `54.57%` / `63.87%` / `74.90%` | `99.71%` (`+2.44` `[+1.46,+3.61]`) / `51.48%` / `33.30%` | `99.32%` / `53.63%` / `69.34%` / `72.36%` / `85.16%` | `88.35%` | `98.14%` (`+0.88 pp`) | — |
| `scr384_initial` (random init, 0 SSL) | `37.50%` / `51.68%` / `39.65%` / `54.30%` | `97.46%` (`+59.96`) / `53.71%` / `41.89%` | `92.19%` / `53.16%` / `58.01%` / `57.52%` / `85.35%` | `4.82%` | `49.41%` (`+11.91 pp`) | `5.86%` |
| `scr384_s81_mmse_bn` (SSL trained) | `98.24%` / `54.02%` / `60.94%` / `75.68%` | `98.83%` / `51.37%` / `31.84%` | `99.02%` / `52.70%` / `69.73%` / `74.90%` / `84.77%` | `97.04%` | `98.24%` (`+0.00 pp`) | — |
| `bge_initial` (contrastive pretrained, 0 SSL) | `65.72%` / `54.41%` / `58.50%` / `66.50%` | `98.24%` (`+32.52` `[+29.00,+36.04]`) / `55.04%` / `43.55%` | `96.19%` / `54.14%` / `69.73%` / `71.48%` / `83.59%` | `19.47%` | `71.97%` (`+6.25 pp`) | — |
| `bge_s81_mmse_bn` (SSL trained) | `99.22%` / `58.44%` / `62.89%` / `76.07%` | `99.80%` (`+0.59` `[+0.20,+1.07]`) / `55.31%` / `38.09%` | `99.71%` / `57.19%` / `67.38%` / `75.49%` / `85.55%` | `85.19%` | `99.61%` (`+0.39 pp`) | — |

- **Why `inconclusive`:** The first clause holds cleanly on both true random-init BERTs (`bert768_random` `98.14%` vs `4.30%` null / `7.62%` `lw_zca`; `scr384_initial` `97.46%` vs `4.82%` null / `5.86%` `lw_zca`, proving positive text-pair structure — not whitening alone — drives the lift), and both trail trained encoders on Mantis `text→TS` (`bert768_random` `58.59%/58.98%` vs `69.34%/72.36%`; `scr384_initial` `58.01%/57.52%` vs `69.73%/74.90%`). However, at matched spectral readouts, Mantis `TS→text` Ridge on both random-init models (`84.67%` / `85.35%`) matches trained encoders (`85.16%` / `84.77%`), and `scr384_initial` Fresh Foils (`53.71%` d32 / `53.16%` d256) do **not** trail trained `scr384_s81_mmse_bn` (`51.37%` / `52.70%`; 8-block Fresh Foil has low statistical power).

## 3. `#69` (`H7b`) — Retained vs. Discarded Gram Distortion Decomposition — Verdict: `inconclusive`

- **Pooled across all 66 evaluated rows** (`stage2_h4a_mmse` `n=30`, `stage4_bge_s81` `n=10`, `stage4_bge_s82` `n=10`, `stage4_scr384` `n=16`): Spearman correlation with unwhitened `H` Procrustes is `-0.303` for `r_retained_energy_norm` vs `-0.399` for `r_discarded_over_kh` (Pearson `+0.034` vs `-0.068`). Within mixed-loss suites (`stage4_bge_s81`, `stage4_bge_s82`, `stage4_scr384`), cross-loss confounding (SIGReg identity/linear heads collapse `H_proc` despite low distortion) flips pooled signs (`+0.152`, `+0.115`, `-0.056`).
- **Within fixed-loss `MMSE-LW`:**
  - `stage2_h4a_mmse` (`n=30`): `r_retained_energy_norm` Pearson `-0.515` / Spearman `-0.568` vs `r_discarded_over_kh` Pearson `-0.437` / Spearman `-0.582`. The 3 `rand_orth` rows illustrate that high discarded distortion (`0.796`) with near-zero retained distortion (`0.002`) preserves `H_proc` (`68.07%`), but removing those 3 rows eliminates the Pearson edge (`-0.501` vs `-0.509`), `r_retained_over_khp` gives Pearson `-0.330`, and `r_retained_over_kh` has an inverted positive correlation (`+0.55..+0.57`) from `||K_H||_F` denominator confounding.
  - `stage4_bge_s81` & `stage4_bge_s82` (MMSE-only `n=6` each): `r_retained_energy_norm` Spearman `-0.771` / `-0.886` vs `r_discarded_over_kh` `-0.371` / `-0.429` (Pearson `-0.800 / -0.859` vs `-0.801 / -0.845`).
  - `stage4_scr384` (MMSE-only `n=10`, no `rand_orth` arm): strongly collinear (`r_retained_energy_norm` Spearman `-0.552` vs `r_discarded_over_kh` `-0.794`).
- **Why `inconclusive`:** Collinearity between retained and discarded distortion in standard head families, metric sensitivity, and cross-loss confounding prevent ranking retained distortion above discarded distortion across archived families.

## 4. `#70` (`H7c`) — Train-Fit Regularized ZCA Whitening of `encoder_H` vs. Nonlinear `head_Z` — Verdict: `supported`

MantisV2 `text→TS` CSLS@10 Procrustes (and Ridge in parens) across all 7 archived `MMSE-LW` BN+MLP checkpoints (ZCA fit strictly on SSL text bank; `0` extra TS–text pairs):

| Checkpoint | `H_raw` Proc (Ridge) | `H_centered` Proc | `Z_head` Proc (Ridge) | `H_lw_zca` Proc | `H_tikh0.1` Proc (Ridge) | `H_tikh0.3` Proc | `H_tikh0.7` Proc |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: |
| `bert768_s74_mmse_bn` | `64.16%` (`74.51%`) | `63.87%` | `71.00%` (`73.14%`) | `68.36%` | `73.63%` (`73.44%`) | `74.51%` | `74.41%` |
| `bert768_s75_mmse_bn` | `64.36%` (`75.00%`) | `64.26%` | `71.00%` (`74.22%`) | `69.14%` | `75.00%` (`74.51%`) | `74.51%` | `73.73%` |
| `bert768_s76_mmse_bn` | `64.06%` (`75.20%`) | `64.36%` | `71.78%` (`74.32%`) | `69.82%` | `73.63%` (`73.73%`) | `74.90%` | `73.63%` |
| `bge_s81_mmse_bn` | `63.18%` (`75.29%`) | `62.89%` | `73.83%` (`74.61%`) | `71.48%` | `74.22%` (`75.68%`) | `74.61%` | `74.71%` |
| `bge_s82_mmse_bn` | `62.21%` (`73.93%`) | `62.11%` | `73.05%` (`74.32%`) | `68.36%` | `73.63%` (`74.80%`) | `73.73%` | `73.44%` |
| `scr384_s81_mmse_bn` | `61.04%` (`75.49%`) | `60.94%` | `68.95%` (`72.17%`) | `75.39%` | `73.93%` (`75.20%`) | `73.24%` | `71.88%` |
| `scr384_s82_mmse_bn` | `60.45%` (`75.98%`) | `60.45%` | `67.48%` (`70.02%`) | `75.29%` | `72.17%` (`75.59%`) | `72.46%` | `71.29%` |

- **Why `supported` (with exact caveats):** At every fixed Tikhonov damping value `η ∈ {0.1, 0.3, 0.7}`, linear regularized ZCA whitening of `encoder_H` closes the `+7` to `+11 pp` unwhitened MantisV2 Procrustes gap to nonlinear `head_Z` on **7/7** checkpoints (and exceeds `Z_head` with 95% CIs excluding zero on 4/7 checkpoints at `η=0.1` — BERT-768 and scr384 — while BGE CIs cross zero `[-1.86, +3.22]`), while approximately preserving `H` Ridge (`73.44–75.68%` vs `Z_head` `70.02–74.61%`).
- **Important caveats & cross-anchor `η = 0.7` sweet spot (exploratory on validation):**
  1. Plain Ledoit–Wolf ZCA (`α_LW ≈ 0.006`) is under-damped on high-dimensional BERT/BGE and fails to close the gap on `bge_s82` (`−4.69 pp [−7.13, −2.25]`), though it is strongest on compact `scr384` (`75.29–75.39%`).
  2. **Anisotropic vs. isotropic anchor trade-off:** At `η = 0.1`, `catch22_fft` Procrustes drops sharply on BERT-768 (`53.68% → 37.50%`, range `35.16–53.81%` across all 7 checkpoints; `random_init_ts` `29.98–34.38%`) and BGE (`55.81% → 46.53%`), showing that aggressive whitening helps isotropic `MantisV2` while hurting anisotropic `catch22_fft`.
  3. **Mild spectral smoothing (`η = 0.7`) improves both poles on 7/7 checkpoints:** Across all 7 archived models, `H_tikh0.7` lifted `MantisV2` Procrustes by **`+9.28` to `+11.82 pp`** over `H_centered` (exceeding `Z_head` on 7/7: BERT-768 `64.16% → 73.93%` vs `Z=71.26%`; BGE-1024 `62.50% → 74.07%` vs `Z=73.44%`; scr384 `60.69% → 71.58%` vs `Z=68.21%`), preserved `MantisV2` Ridge (`74.97% / 75.20% / 75.49%`), **and** simultaneously improved anisotropic `catch22_fft` Procrustes on **7/7** checkpoints (BERT-768 `53.68% → 54.26%`, `+0.39` to `+0.78 pp`; BGE `55.81% → 57.23%`, `+1.37` to `+1.46 pp`; scr384 `54.00% → 57.52%`, `+3.12` to `+3.91 pp` — beating `Z_head`'s `39.06% / 44.38% / 42.82%` by `+12.9` to `+15.2 pp`). *(Hypothesis: mild damping attenuates extreme outlier anisotropy axes without flattening mid-spectrum semantic decay or amplifying tail noise.)*
