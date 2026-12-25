# Unified Projector–Loss Study P0: Spectral Audit (`#68`), Gram Decomposition (`#69`), and Whitened-`H` Control (`#70`)

- **Plan:** `#67` · **Atomic Hypotheses:** `#68` (`H7a`, **`inconclusive`**), `#69` (`H7b`, **`inconclusive`**), `#70` (`H7c`, **`supported`**)
- **Code / Commit:** `benchmarks/text/p0_spectral_audit.py` on branch `feat/unified-projector-loss-p0-p1` (commit `3ad3501`)
- **Pinned Inputs:** [`langotime/stable-ssl-losses-text-embeddings`](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings/tree/53502ab92bae5375090b689fc39a7a0243109328/projector-study) rev `53502ab92bae5375090b689fc39a7a0243109328` (SHA-256 verified), local CPU (`16.8 min`), real `pycatch22` (`feature_dim: 54`, `pycatch22_installed: True`).
- **Metrics JSON:** [`p0_metrics.json`](p0_metrics.json)
- **Post-Run Review Panel:** Independently audited by 3 frontier model families (`Codex Astra High`, `Claude Opus High`, `agy Neon High`); all blocking and non-blocking review corrections are incorporated below.

## 1. Hygiene & Pair Accounting

- **Zero-pair neural training:** `0` TS–text pairs used in neural training or spectral/ZCA fitting.
- **Dataset v2 `test` isolation:** `load_dataset_no_test` skips `test` rows prior to JSON decoding and loads only `fit_*` / `val_*` anchor arrays (raw file read only for SHA-256 verification).
- **Pair budgets:** `2,048` SSL text–text pairs (spectral/ZCA readout fit bank; note archived neural encoders were pretrained on `20,000` SSL text groups, `6` source texts/group, `8` sampled views), `2,000` downstream TS–text alignment fit rows, `1,024` validation rows (`512` novel + `512` familiar across `256` blocks), and `256` independently worded Fresh Foil items (`8` blocks).
- **Uncertainty note:** All 95% CIs are block-paired bootstrap intervals conditional on the archived checkpoints; P0 readout-variant and `η` comparisons are exploratory on validation.

## 2. `#68` (`H7a`) — Frozen Generalized-MMSE Spectral Readouts — Verdict: `inconclusive`

**Provenance correction:** `bert768_initial` is MLM-pretrained `google-bert/bert-base-uncased` (0 SSL fine-tuning, loaded via `from_pretrained`), **not** randomly initialized. Only `scr384_initial` is randomly initialized (`12L 384d` BERT).

| Checkpoint (provenance) | `train_centered` Nov / Foil / Mantis Proc / Ridge | `gen_mmse_d32` Nov (Δ vs cent, 95% CI) / Foil / Mantis Proc | `gen_mmse_d256` Nov / Foil / Mantis T→TS Proc / T→TS Ridge / TS→T Ridge | Permuted-View Null d32 Nov | `centroid_pca_d32` Nov (Δ vs cent) | Plain `lw_zca` Nov |
| --- | --- | --- | --- | ---: | --- | ---: |
| `bert768_initial` (MLM pretrained, 0 SSL) | `10.94%` / `49.84%` / `22.36%` / `46.19%` | `78.52%` (`+67.58` `[+63.87,+71.39]`) / `49.96%` / `30.27%` | `49.51%` / `49.80%` / `48.93%` / `49.02%` / `65.92%` | `6.28%` | `9.96%` (`-0.98 pp`) | `12.21%` |
| `bert768_s74_mmse_bn` (SSL trained) | `97.27%` / `54.57%` / `63.87%` / `74.90%` | `99.71%` (`+2.44` `[+1.46,+3.61]`) / `51.48%` / `33.30%` | `99.32%` / `53.63%` / `69.34%` / `72.36%` / `85.16%` | `88.35%` | `98.14%` (`+0.88 pp`) | — |
| `scr384_initial` (random init, 0 SSL) | `37.50%` / `51.68%` / `39.65%` / `54.30%` | `97.46%` (`+59.96`) / `53.71%` / `41.89%` | `92.19%` / `53.16%` / `58.01%` / `57.52%` / `85.35%` | `4.82%` | `49.41%` (`+11.91 pp`) | `5.86%` |
| `scr384_s81_mmse_bn` (SSL trained) | `98.24%` / `54.02%` / `60.94%` / `75.68%` | `98.83%` / `51.37%` / `31.84%` | `99.02%` / `52.70%` / `69.73%` / `74.90%` / `84.77%` | `97.04%` | `98.24%` (`+0.00 pp`) | — |
| `bge_initial` (contrastive pretrained, 0 SSL) | `65.72%` / `54.41%` / `58.50%` / `66.50%` | `98.24%` (`+32.52` `[+29.00,+36.04]`) / `55.04%` / `43.55%` | `96.19%` / `54.14%` / `69.73%` / `71.48%` / `83.59%` | `19.47%` | `71.97%` (`+6.25 pp`) | — |
| `bge_s81_mmse_bn` (SSL trained) | `99.22%` / `58.44%` / `62.89%` / `76.07%` | `99.80%` (`+0.59` `[+0.20,+1.07]`) / `55.31%` / `38.09%` | `99.71%` / `57.19%` / `67.38%` / `75.49%` / `85.55%` | `85.19%` | `99.61%` (`+0.39 pp`) | — |

- **Why `inconclusive`:** The first clause holds cleanly on true random-init `scr384_initial` (`gen_mmse_d32` Novel R@1 `97.46%` vs `4.82%` permuted-view null and `5.86%` plain `lw_zca`, proving positive text-pair structure — not whitening alone — drives the lift) and `scr384_initial` trails trained encoders on Mantis `text→TS` (`58.01%` vs `69.73%` Proc; `57.52%` vs `74.90%` Ridge). However, `bert768_initial` is MLM-pretrained rather than random-init (archived random-init BERT-768 was not evaluated), and at matched spectral readouts on `scr384_initial`, Fresh Foils (`53.71%` d32 / `53.16%` d256 vs trained `51.37%` / `52.70%`) and Mantis `TS→text` Ridge (`85.35%` vs `84.77%`) do **not** trail trained `scr384_s81_mmse_bn` (Fresh Foil has low power across `8` blocks).

## 3. `#69` (`H7b`) — Retained vs. Discarded Gram Distortion Decomposition — Verdict: `inconclusive`

- **Pooled across all 56 evaluated rows** (`stage2_h4a_mmse` `n=30`, `stage4_bge_s81` `n=10`, `stage4_scr384` `n=16`; `stage4_bge_s82` omitted from P0 archive): Spearman correlation with unwhitened `H` Procrustes is `-0.397` for `r_retained_energy_norm` vs `-0.465` for `r_discarded_over_kh`. Within mixed-loss suites (`stage4_bge_s81`, `stage4_scr384`), cross-loss confounding (SIGReg identity/linear heads collapse `H_proc` despite low distortion) flips pooled signs (`+0.152` / `-0.056`).
- **Within fixed-loss `MMSE-LW`:**
  - `stage2_h4a_mmse` (`n=30`): `r_retained_energy_norm` Pearson `-0.515` / Spearman `-0.568` vs `r_discarded_over_kh` Pearson `-0.437` / Spearman `-0.582`. The 3 `rand_orth` rows illustrate that high discarded distortion (`0.796`) with near-zero retained distortion (`0.002`) preserves `H_proc` (`68.07%`), but removing those 3 rows eliminates the Pearson edge (`-0.501` vs `-0.509`), `r_retained_over_khp` gives Pearson `-0.330`, and `r_retained_over_kh` has an inverted positive correlation (`+0.55..+0.57`) from `||K_H||_F` denominator confounding.
  - `stage4_bge_s81` (MMSE-only `n=6`): `r_retained_energy_norm` Spearman `-0.771` vs `r_discarded_over_kh` `-0.371` (Pearson `-0.800` vs `-0.801`).
  - `stage4_scr384` (MMSE-only `n=10`, no `rand_orth` arm): strongly collinear (`r_retained_energy_norm` Spearman `-0.552` vs `r_discarded_over_kh` `-0.794`).
- **Why `inconclusive`:** Collinearity between retained and discarded distortion in standard head families, metric sensitivity, omission of `stage4_bge_s82`, and cross-loss confounding prevent ranking retained distortion above discarded distortion across archived families.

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
- **Important caveats:** (1) Plain Ledoit–Wolf ZCA (`α_LW ≈ 0.006`) is under-damped on high-dimensional BERT/BGE and fails to close the gap on `bge_s82` (`−4.69 pp [−7.13, −2.25]`), though it is strongest on compact `scr384` (`75.29–75.39%`). (2) Controls at `η=0.1`: `catch22_fft` Procrustes is `35.16–53.81%` and `random_init_ts` is `29.98–34.38%`; whitening at `η=0.1` actually *lowers* `catch22_fft` Procrustes on BERT-768 (`54.10% → 35.16%`) and BGE (`~9 pp`), showing that the Procrustes gain is specific to the MantisV2 anchor rather than a generic feature-space boost.
