# Unified Projector–Loss Study P1b: Shielded Residual-Isometric Heads (`#74`) & Semi-Orthogonal Output Layer (`#75`)

- **Plan:** `#67` · **Atomic Hypotheses:** `#74` (`H9a`, **`inconclusive`**), `#75` (`H9b`, **`refuted`**)
- **Code / Formal Proofs:** `losses/projector_design.py` (`ShieldedResidualIsometricHead`, `SemiOrthogonalOutMLP`), `benchmarks/text/projector_factorization.py`, and `lean/StableSSL/NestedMMSE.lean` (`residual_isometric_gram_bound`, `0 sorry`, standard axioms only).
- **Compute:** 3 parallel Nebius Capped Preemptible Spot H100 workers (`pricingpolicy-e00rbgufmv0rowjpveokr`, max `$2.25/hr`, zero on-demand fallback), `5.99` active training GPU-h (`1.85 h` BGE s81, `1.97 h` BGE s82, `2.17 h` scr384 s81+s82). All Spot preemptions resumed cleanly via verified step checkpoints.
- **Local JSON Archives:** [`bge_s81/stage2_eval.json`](bge_s81/stage2_eval.json), [`bge_s82/stage2_eval.json`](bge_s82/stage2_eval.json), [`scr384/stage2_eval.json`](scr384/stage2_eval.json).
- **Open Hugging Face Artifacts (`764dc6dd95d5be23787169fcf49229500b348902`):** [`langotime/stable-ssl-losses-text-embeddings/unified-study/`](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings/tree/764dc6dd95d5be23787169fcf49229500b348902/unified-study) (`p1b_bge_s81/s82`, `p1b_scr384` zero-PyTorch FP16 `.safetensors` embeddings + `row_credits.npz` + `train_meta/*.json` + `stage2_eval.json`; manifest [`hf_manifest.json`](../unified-p0-spectral-audit/hf_manifest.json)).
- **Post-Run Review Panel:** Independently audited by 3 frontier model families (`Codex Astra High`, `Claude Opus High`, `agy Neon High`); all blocking and non-blocking review corrections are incorporated below.

## 1. Protocol, Pair Accounting & Controls

- **Zero-pair neural training:** `0` TS–text pairs used in neural training.
- **Pair accounting:** Neural SSL training uses `20,000` unlabeled SSL text groups (`6` source texts/group, `8` sampled views per group). The `2,048` text–text pairs are the sampled evaluation/ZCA bank. Downstream cross-modal alignment uses `2,000` fit rows (with inner-fold TS standardization) and `1,024` validation rows (`512` novel + `512` familiar across `256` blocks); Fresh Foil uses `256` items across `8` blocks. Dataset v2 `test` is never deserialized (`load_dataset_no_test`).
- **Backbone cohorts (seeds `81, 82`, `MMSE-LW`):**
  - **BGE (`p1b_bge`):** `BAAI/bge-large-en-v1.5` (`1024d`, 24L), `1,000` steps, `lr=3e-5`, `wd=1e-2` (`0.0` on Householder/orthogonal parametrization originals), `warmup=100`, `H=2048`, `D=256`.
  - **scr384 (`p1b_scr384`):** from-scratch `12L 384d` BERT, `2,000` steps, `lr=3e-4`, `wd=5e-2` (`0.0` on parametrization originals), `warmup=200`, `H=768`, `D=192`.
- **Mandatory PRH controls:** Real 54-dim `pycatch22` (`catch22_fft`), `random_init_ts`, `initial`/`random` text baselines, BGE layer sweep (`L8/L16/L24`), and permutation null intrinsic uCKA (`0.0006–0.0016` vs Mantis `0.280–0.320`).
- **Uncertainty & ZCA caveats:** All 95% CIs are block-paired bootstrap intervals (`256` val blocks, `8` Fresh Foil blocks) conditional on 2 seeds. Note that P1b's `ZCA(H)` column uses `fit_zca_ledoit_wolf` (plain LW-ZCA, `shrink ≈ 0.013`), **not** the damped Tikhonov ZCA (`η=0.1–0.3`) that closed the BGE gap in `#70 (H7c)`.

## 2. Full 2-Seed Results (`s81 / s82`, MantisV2 CSLS@10)

### 2.1 BGE (`p1b_bge`, `1024d`, `D=256`)

| Arm | Nov R@1 | Fresh Foil | `H` Proc | `HP` Proc | `Z` Proc | `LW-ZCA(H)` Proc | `H` Ridge | `TS→T` Ridge | `EncRM` / `uCKA` | Realized `ρ` / `R_ret_en` (`≤ 2ρ+ρ²`) |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| `ctrl_wide_linear` | `95.75%` | `57.79%` | `69.04%` (`68.6/69.5`) | — | `66.31%` | `66.55%` | `73.68%` | `86.04%` | `394.5 / 0.852` | — |
| `ctrl_bn_mlp` | `99.27%` | `59.08%` | `62.70%` (`62.8/62.6`) | — | `73.10%` | `70.95%` | `74.90%` | `85.89%` | `179.5 / 0.576` | — |
| `res_iso_rho0` | `93.85%` | `56.52%` | `68.12%` (`69.4/66.8`) | `64.65%` | `64.65%` | `64.31%` | `72.80%` | `84.96%` | `418.9 / 0.764` | `0.000 / 0.0000 (≤ 0.000)` |
| `res_iso_rho025` | `95.85%` | `57.89%` | `69.48%` (`68.9/70.0`) | `66.99%` | `66.85%` | `65.72%` | `74.32%` | `85.11%` | `406.3 / 0.803` | `0.253 / 0.0316 (≤ 0.570)` |
| `res_iso_rho05` | `95.90%` | `58.96%` | `70.61%` (`71.1/70.1`) | `68.07%` | `69.68%` | `67.68%` | `74.56%` | `87.01%` | `354.2 / 0.811` | `0.538 / 0.0830 (≤ 1.367)` |
| `semi_orth_w2` | `99.37%` | `58.83%` | `62.84%` (`63.2/62.5`) | — | `72.41%` | `70.65%` | `75.15%` | `85.50%` | `179.4 / 0.570` | — |

### 2.2 scr384 (`p1b_scr384`, `384d`, `D=192`)

| Arm | Nov R@1 | Fresh Foil | `H` Proc | `HP` Proc | `Z` Proc | `LW-ZCA(H)` Proc | `H` Ridge | `TS→T` Ridge | `EncRM` / `uCKA` | Realized `ρ` / `R_ret_en` (`≤ 2ρ+ρ²`) |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| `ctrl_wide_linear` | `98.58%` | `53.44%` | `71.73%` (`71.8/71.7`) | — | `68.46%` | `73.49%` | `74.27%` | `87.55%` | `218.7 / 0.900` | — |
| `ctrl_bn_mlp` | `98.78%` | `54.28%` | `59.96%` (`60.3/59.7`) | — | `69.04%` | `73.93%` | `74.51%` | `83.35%` | `94.4 / 0.583` | — |
| `res_iso_rho0` | `98.24%` | `54.43%` | `70.70%` (`71.4/70.0`) | `67.63%` | `67.63%` | `72.80%` | `73.78%` | `85.16%` | `225.4 / 0.950` | `0.000 / 0.0000 (≤ 0.000)` |
| `res_iso_rho025` | `98.58%` | `54.24%` | `71.68%` (`71.5/71.9`) | `70.41%` | `68.12%` | `72.90%` | `74.27%` | `87.30%` | `220.2 / 0.900` | `0.252 / 0.0329 (≤ 0.568)` |
| `res_iso_rho05` | `98.73%` | `53.20%` | `71.04%` (`70.2/71.9`) | `69.78%` | `68.55%` | `74.37%` | `74.71%` | `87.30%` | `202.4 / 0.780` | `0.519 / 0.0798 (≤ 1.307)` |
| `semi_orth_w2` | `98.88%` | `54.30%` | `58.84%` (`59.2/58.5`) | — | `68.07%` | `74.61%` | `75.44%` | `82.62%` | `94.9 / 0.579` | — |

- **Controls (`res_iso_rho05`):** BGE `catch22_fft` `H` Proc `54.79%`, Ridge `70.75%`, `random_init_ts` Proc `33.35%`, Mantis intrinsic uCKA `0.308` (perm null `0.0011`); scr384 `catch22_fft` `H` Proc `55.18%`, Ridge `70.95%`, `random_init_ts` Proc `33.69%`, Mantis intrinsic uCKA `0.320` (perm null `0.0010`).

## 3. `#74` (`H9a`) — Shielded Residual-Isometric Heads — Verdict: `inconclusive`

- **Clause 1 (unwhitened `H`/`HP` Procrustes vs `ctrl_bn_mlp`) — strongly supported:**
  - BGE `res_iso_rho05`: `H` **`+7.91 pp [+5.86, +10.06]`** (`s81 +8.30, s82 +7.52`), `HP` **`+5.37 pp [+3.47, +7.37]`**.
  - scr384 `res_iso_rho05`: `H` **`+11.08 pp [+8.94, +13.13]`** (`s81 +9.96, s82 +12.21`), `HP` **`+9.81 pp [+7.62, +11.91]`**, `TS→T Ridge` **`+3.96 pp [+2.54, +5.37]`** (`res_iso_rho025` `H` `+11.72 pp [+9.33, +14.01]`).
  - However, this gain over `BN+MLP` is not unique to the residual branch: `ctrl_wide_linear` (`+6.35 pp` BGE / `+11.77 pp` scr384) and `res_iso_rho0` (`+5.42 / +10.74 pp`) already capture most of it.
- **Clause 2 (higher retrieval/Ridge than `ctrl_wide_linear`) — unresolved:**
  - Every `Nov R@1` and `H_ridge` 95% CI vs `ctrl_wide_linear` crosses zero on both cohorts (BGE `Nov R@1 +0.15 pp [−0.59, +0.88]` with opposite seed signs `+1.76 / −1.46`, `H_ridge +0.88 pp [−0.59, +2.34]`, `TS→T Ridge +0.98 pp [−0.54, +2.44]`, `Fresh Foil +1.17 pp [−0.10, +2.40]`; scr384 `Nov R@1 +0.15 pp [−0.29, +0.59]`, `H_ridge +0.44 pp [−0.68, +1.61]`, `TS→T Ridge −0.24 pp [−1.27, +0.78]`, `Fresh Foil −0.23 pp [−1.48, +1.02]`).
  - `res_iso_rho05` *does* beat `wide_linear` on BGE `H_proc` (`+1.56 pp [+0.05, +3.08]`) and `Z_proc` (`+3.37 pp [+1.90, +4.84]`), while showing clear negatives elsewhere: BGE `Z_proc` vs `BN+MLP Z` (`−3.42 pp [−5.03, −1.86]`), BGE `H_proc` vs `BN+MLP Z` (`−2.49 pp [−4.69, −0.39]`), BGE `LW-ZCA(H)` vs `BN+MLP LW-ZCA(H)` (`−3.27 pp [−5.18, −1.42]`), BGE `Nov R@1` vs `BN+MLP` (`−3.37 pp [−4.54, −2.34]`), scr384 `HP` vs `wide_linear H` (`−1.95 pp [−3.32, −0.68]`), and scr384 `Fresh Foil` vs `BN+MLP` (`−1.07 pp [−1.91, −0.31]`). `EncRM` stays higher than `BN+MLP` (`2×`) but lower than `wide_linear` (`354 vs 395` BGE; `202 vs 219` scr384).
  - **Bound note:** Because `eval()` uses the detached EMA `running_scale` buffer, realized validation ratios (`0.538` BGE, `0.519` scr384) slightly exceed nominal `ρ = 0.50`; the conditional Lean bound `2ρ + ρ²` (`1.367 / 1.307`) holds using realized `ρ`, and is very loose relative to observed `R_ret_en` (`0.083 / 0.080`).

## 4. `#75` (`H9b`) — Semi-Orthogonal Output Layer Only (`SemiOrthogonalOutMLP`) — Verdict: `refuted`

- BGE: `H_proc = 62.84%` vs `ctrl_bn_mlp = 62.70%` (`+0.15 pp [−0.93, +1.27]`, `s81 +0.39 / s82 −0.10`); `EncRM 179.4 vs 179.5`, `uCKA 0.570 vs 0.576`.
- scr384: `H_proc = 58.84%` vs `ctrl_bn_mlp = 59.96%` (`−1.12 pp [−2.25, −0.05]`, negative on both seeds `−1.07 / −1.17`); `EncRM 94.9 vs 94.4`, `uCKA 0.579 vs 0.583`.
- **Why `refuted`:** No reproducible gain on either backbone (null on BGE, negative on scr384). This rules out the unconstrained output layer `W_2` as the primary driver of encoder anisotropy in `BN+GELU` MLPs (note that initialization, output bias, and orthogonal-generator weight decay also differ from unconstrained `ctrl_bn_mlp`).
