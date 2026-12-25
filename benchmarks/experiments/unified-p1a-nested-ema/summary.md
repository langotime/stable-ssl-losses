# Unified Projector–Loss Study P1a: Nested MMSE-LW (`#71`, `#72`) & EMA-`Σ_W` (`#73`) on `ViT-S/8` `ImageNette`

- **Plan:** `#67` · **Atomic Hypotheses:** `#71` (`H8a`, **`refuted`**), `#72` (`H8b`, **`refuted`**), `#73` (`H8c`, **`refuted`**)
- **Code / Formal Proofs:** `losses/covariance_snr.py` (`NestedMMSELWLoss`, `MMSELWLoss(ema_w_decay, max_alpha_lw)`), `losses/projector_design.py` (`BlockTriangularMLP`), `benchmarks/vision/stage4_vision_ctor.py`, and `lean/StableSSL/NestedMMSE.lean` (`0 sorry`, standard axioms only: `propext`, `Classical.choice`, `Quot.sound`).
- **Compute:** 4 parallel Nebius Capped Preemptible Spot H100 workers (`pricingpolicy-e00rbgufmv0rowjpveokr`, max `$2.25/hr`, zero on-demand fallback), `5.68` active GPU-h (`1.15 h × 2` for `p1a_nested`, `1.69 h × 2` for `p1a_ema`). Spot resumption disclosure: `b1_nested_indep` resumed cleanly from its epoch-75 atomic checkpoint in both seeds, and `mmse_cap_050` resumed cleanly from its epoch-50 atomic checkpoint in both seeds (with `criterion.state_dict()` and main-process RNG states restored).
- **Local JSON Archives:** [`nested_s81/stage4_vision_eval.json`](nested_s81/stage4_vision_eval.json), [`nested_s82/stage4_vision_eval.json`](nested_s82/stage4_vision_eval.json), [`ema_s81/stage4_vision_eval.json`](ema_s81/stage4_vision_eval.json), [`ema_s82/stage4_vision_eval.json`](ema_s82/stage4_vision_eval.json).
- **Open Hugging Face Artifacts (`764dc6dd95d5be23787169fcf49229500b348902`):** [`langotime/stable-ssl-losses-text-embeddings/unified-study/`](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings/tree/764dc6dd95d5be23787169fcf49229500b348902/unified-study) (`p1a_nested_s81/s82`, `p1a_ema_s81/s82` JSONs + `vision_credits.npz`; manifest [`hf_manifest.json`](../unified-p0-spectral-audit/hf_manifest.json)).
- **Post-Run Review Panel:** Independently audited by 3 frontier model families (`Codex Astra High`, `Claude Opus High`, `agy Neon High`); all review findings are incorporated below.

## 1. Protocol & Scope Disclosures

- **Model & Dataset:** `ViT-S/8` (`d_enc = 384`, 12 layers) from scratch on `ImageNette` (`128×128`, `B = 256`, `V = 4` global crops, `D_out = 192`, seeds `81, 82`), `100` epochs for `p1a_nested` and `200` epochs for `p1a_ema`. Validation `N = 3,925` images.
- **Baseline / Control note:** No same-cohort `0`-epoch `random_init` vision run was repeated here (refer to archived matched `ViT-S/8` `random_init` = `48.90%` in `#60`, [`projector-constructor/summary.md`](../projector-constructor/summary.md)). Post-hoc `B4_gen_mmse` (LW-shrunk) and `B4_pca` projections are fit strictly on `ImageNette` train features.
- **Uncertainty & probe caveats:** Paired bootstrap 95% CIs (`4,000` image resamples, conditional on 2 seeds) are available only for full-width `H` and `Z` (prefix-level binary credits were not saved). Additionally, `_score_subset_probe` applies `StandardScaler()` + fixed `C=1.0` `LogisticRegression` *after* orthogonal PCA/gen-MMSE rotation; on full-width rotated `H` (`d=384`), standardizing tail principal components acts as unregularized whitening and drops `B4_pca_H[:384]` linear accuracy from `84.55%` to `80.32%` while unstandardized `knn_raw` stays at `85.10%`. Report both linear probe and `knn_raw` for all prefix comparisons.

## 2. `#71` (`H8a`) — Single-Factorization `NestedMMSELWLoss` on `head_Z` — Verdict: `refuted`

2-seed mean (`s81 / s82`), `head_Z` prefix Linear Probe Top-1 (`[kNN_raw]`):

| Arm / Ordering | `d=32` | `d=64` | `d=128` | `d=192` | `ms/step` | Full `H[:384]` Lin (`Δ vs B0`, 95% CI) |
| --- | --- | --- | --- | --- | ---: | --- |
| `b0_mmse_full` (raw prefix) | `56.65%` (`58.52/54.78`) `[81.40]` | `76.78%` `[83.18]` | `83.77%` `[83.87]` | `84.46%` `[84.09]` | `272.0` | `84.55%` (ref) |
| `B4_gen_mmse_Z` (post-hoc on B0) | `82.85%` (`82.90/82.80`) `[82.89]` | `83.66%` `[83.25]` | `84.57%` `[83.71]` | `84.45%` `[84.09]` | — | `84.55%` |
| `B4_pca_Z` (post-hoc on B0) | `83.49%` (`83.64/83.34`) `[83.72]` | `84.00%` `[83.77]` | `84.43%` `[83.67]` | `84.47%` `[84.04]` | — | `84.55%` |
| `b1_nested_indep` (`shared_shrinkage=False`) | `83.76%` (`83.85/83.67`) `[82.88]` | `84.06%` `[83.17]` | `84.70%` `[83.80]` | `84.41%` `[83.72]` | `277.5` | `83.59%` (`−0.96 pp` `[−1.64, −0.28]`; s81 `+0.13`, s82 `−2.04`) |
| `b2_nested_blk` (single-Cholesky blk) | `83.40%` (`83.90/82.90`) `[82.88]` | `84.08%` `[83.04]` | `84.41%` `[83.48]` | `84.10%` `[83.50]` | `273.9` | `83.67%` (`−0.88 pp` `[−1.58, −0.15]`; s81 `−0.08`, s82 `−1.68`) |

- **Why `refuted`:** Single-Cholesky `b2_nested_blk` adds only `+0.70%` step-time overhead (`273.9` vs `272.0 ms/step`) and produces native coordinate-aligned prefixes (`+26.75 pp` linear / `+1.48 pp` k-NN over raw unordered `B0[:32]`, and `+0.55 pp` linear / `−0.01 pp` k-NN over `B4_gen_mmse_Z[:32]`). However, against post-hoc `B4_pca_Z`, `b2_nested_blk` is at linear parity (`−0.09, +0.08, −0.02, −0.37 pp`), trails `kNN_raw` across all widths (`−0.84 pp` at `d=32` in both seeds), and reduces full-width `encoder_H` by `−0.88 pp [−1.58, −0.15]`. Practical value is zero-projection coordinate slicing when post-hoc PCA rotation is unavailable, not higher accuracy than post-hoc PCA.

## 3. `#72` (`H8b`) — `BlockTriangularMLP` Prefix Transfer into `encoder_H` — Verdict: `refuted`

2-seed mean (`s81 / s82`), `encoder_H` prefix Linear Probe Top-1 (`[kNN_raw]`):

| Arm / Ordering | `H[:64]` | `H[:64]` vs `rand64` control | `H[:128]` | `H[:256]` | `H[:384]` (`Δ vs B0`, 95% CI) |
| --- | --- | --- | --- | --- | --- |
| `b0_mmse_full` (raw prefix) | `83.16%` `[82.23]` | `+0.17 pp` lin / `−0.07 pp` kNN (`rand64 = 82.99%`) | `85.12%` `[83.43]` | `85.10%` `[84.05]` | `84.55%` (ref) |
| `b2_nested_blk` (dense MLP) | `83.04%` `[81.99]` | `+0.17 pp` lin / `+0.29 pp` kNN (`rand64 = 82.88%`) | `84.56%` `[83.32]` | `84.13%` `[83.54]` | `83.67%` (`−0.88 pp` `[−1.58, −0.15]`) |
| `b2_blocktri` (`BlockTriangularMLP`) | `84.73%` (`84.51/84.94`) `[83.08]` | **`+2.47 pp` lin / `+2.28 pp` kNN** (`rand64 = 82.25%`) | `85.04%` `[83.48]` | `84.03%` `[83.87]` | `83.20%` (`−1.35 pp` `[−2.06, −0.57]`) |
| `B4_gen_mmse_H` (post-hoc on B0) | `84.66%` (`84.38/84.94`) `[83.92]` | — | `85.10%` `[84.76]` | `83.87%` `[85.13]` | `80.45%`* `[85.10]` |
| `B4_pca_H` (post-hoc on B0) | `85.20%` (`85.04/85.35`) `[85.06]` | — | `85.15%` `[85.26]` | `83.67%` `[85.12]` | `80.32%`* `[85.10]` |

*\*`StandardScaler()` + `C=1.0` basis-sensitivity artefact on rotated full-width PCs; unstandardized `knn_raw = 85.10%`.*

- **Why `refuted`:** The causal transfer mechanism into raw `H` coordinates is confirmed (`b2_blocktri` `H[:64]` beats its own random 64-coordinate subset by `+2.47 pp` lin / `+2.28 pp` kNN — partially reflecting weaker random coordinates `82.25%` vs `82.99%` — and beats raw `B0[:64]` by `+1.57 pp` on both seeds, whereas dense `b2_nested_blk` transfers `+0.17 pp`). However, the comparative claim over post-hoc `B4` ordering fails: `B4_pca_H` wins at `H[:64]` on both seeds (`85.20%` vs `84.73%` lin; `85.06%` vs `83.08%` kNN), beats `b2_blocktri` across all compressed widths on kNN, and preserves `+1.35 pp [+0.57, +2.06]` higher full-width `H[:384]` linear accuracy.

## 4. `#73` (`H8c`) — Scale-Equivariant `EMA-Σ_W` at 200 Epochs — Verdict: `refuted`

2-seed mean (`s81 / s82`), 200 epochs:

| Arm | `L12` (`H`) Lin (`Δ vs std`, 95% CI) | `Z` Lin (`Δ`, 95% CI) | `H` kNN (ep 200) | `L3 / L6 / L9 / L12` (ep 100) | `L3 / L6 / L9 / L12` (ep 200) | Ep-200 last-batch `α / raw_cond_w (s81, s82) / shrunk_cond_w (s81)` |
| --- | --- | --- | ---: | --- | --- | --- |
| `mmse_std_200` | `85.34%` (`85.48/85.20`) | `87.12%` | `86.62%` | `73.02 / 80.34 / 82.94 / 85.12` | `74.24 / 80.76 / 83.61 / 85.34` | `1.000 / (42.7, 36.7) / 1.0` |
| `mmse_ema_095` | `84.55%` (`84.76/84.33`; **`−0.79 pp` `[−1.54, −0.01]`**) | `86.85%` (`−0.27` `[−0.82,+0.25]`) | `86.82%` | `73.71 / 80.88 / 84.22 / 85.22` | `75.07 / 81.48 / 83.90 / 84.55` | `1.000 / (55.3, 38.5) / 1.7` |
| `mmse_cap_050` | `84.22%` (`83.87/84.56`; **`−1.12 pp` `[−1.85, −0.37]`**) | `87.30%` (`+0.18` `[−0.39,+0.74]`) | `86.42%` | `72.90 / 79.77 / 83.54 / 84.75` | `74.32 / 80.55 / 83.36 / 84.22` | `0.500 / (58.1, —) / 6.3` |

- **Why `refuted`:** `mmse_ema_095` underperforms `mmse_std_200` on `L12` (`encoder_H`) linear probe at 200 epochs by `−0.79 pp [−1.54, −0.01]` (negative in both seeds: `−0.71 / −0.87 pp`), and `mmse_cap_050` loses `−1.12 pp [−1.85, −0.37]`. While `mmse_ema_095` improved intermediate layers (`L3 +0.83 pp`, `L6 +0.72 pp`, `L9 +0.29 pp` at ep 200; `L9 +1.28 pp` at ep 100) and `L12` k-NN (`+0.20 pp`), it did not improve `L12` linear probe. *(Hypothesis only, not established causally: last-batch `alpha_lw` reached `1.000 / 0.936` by epoch 75 across seeds `81 / 82` in `mmse_std_200`, and late-stage isotropic shrinkage may act as a regularizer for `L12` linear separability, though the `raw_cond_w` jump at ep 200 was prominent mainly in seed 81.)*
