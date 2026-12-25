# Experiment: Frontier-v2 Coupled Projector–Loss Suite (`#77`–`#82`)

- **Plan & Hypotheses:** [`#77`](https://github.com/langotime/stable-ssl-losses/issues/77) (Plan), [`#78`](https://github.com/langotime/stable-ssl-losses/issues/78) (`H10a`), [`#79`](https://github.com/langotime/stable-ssl-losses/issues/79) (`H10b`), [`#80`](https://github.com/langotime/stable-ssl-losses/issues/80) (`H11a`), [`#81`](https://github.com/langotime/stable-ssl-losses/issues/81) (`H12a`), [`#82`](https://github.com/langotime/stable-ssl-losses/issues/82) (`H12b`).
- **Scope & Evidence Hygiene:** Exploratory follow-up to `#67` using fresh training seeds (`91, 92`) and isolated per-step loss RNG on previously used validation splits (`ImageNette` val `N = 3,925`; Text Dataset v2 `val` split `N = 1,024`, of which **`512` are novel queries across `256` novel blocks**, zero test-set touch on text; archived Track 2 patch diagnostics include Galaxy10 test / ImageNette val banks). All conclusions below were audited by a 3-model independent review panel (`Codex Astra High`, `Claude Opus High`, `agy Neon High`).
- **Formal Verification:** 10 new Lean 4 theorems in [`lean/StableSSL/Woodbury.lean`](../../../lean/StableSSL/Woodbury.lean), [`lean/StableSSL/Shared.lean`](../../../lean/StableSSL/Shared.lean), and [`lean/StableSSL/RandBlock.lean`](../../../lean/StableSSL/RandBlock.lean); `lake build` (`6381/6381`) and `axiom-audit` clean (`propext`, `Classical.choice`, `Quot.sound` only; zero `sorry`).

---

## Reconciled Verdicts

| Issue | Hypothesis | Verdict | Key Evidence & Scoped Boundaries |
| :--- | :--- | :---: | :--- |
| **`#78`** | `H10a`: Row-Space `Shrunk Woodbury` for `MMSE-LW` | **`supported`** | Exact Lean 4 proofs + `0.0` to `2.1e-10` `fp32`-rounded grad agreement (`κ_eff <= 3.4e3`) + zero `D×D` allocation; **`3.8×–16.4×` H100** speedup at `D = 4096–8192` (`2.10–3.20 ms` vs. `11.3–34.5 ms`) and **`1.1×–391×` CPU** speedup (`repeats=2`). Ties or trails slightly (`0.77×–1.00×`, `<= 0.38 ms` under `auto`) at H100 `D = 256–512` and `(128,4,1024)` (`0.995×`). |
| **`#79`** | `H10b`: Dense IEEE `fp32` Cholesky for `MMSE-LW` | **`refuted`** | On H100 (`allow_tf32=False`), IEEE `fp32` is **slower than `fp64` for `D >= 2048`** (`0.91×–0.92×` at `2048`, `0.70×–0.71×` at `4096`, `0.44×–0.45×` at `8192`: `75–77 ms` vs. `33–35 ms`), gains only `3–13%` (`~0.2 ms`) at `D <= 1024`, and the tested `fp32`-safe candidate (`chol_floor_rel=1e-6`) diverges by `28.4%` in unshrunk gradients at `κ = 1e7` with `0` retries (`~1e-5` under `shrink=True`). Keep `fp64`. |
| **`#80`** | `H11a`: Archived Vision checkpoint weight/BN/angular/spike audit (`$0` CPU, 62 runs) | **`inconclusive`** | Bundled sub-claims split cleanly: `W_out` stable rank separates families (`MMSE-LW` stays near `random-init` `142` while Gaussianizers compress it `2.6×–11.5×` at `B = 256`) and `BN β_rms` separates under `BN`, **but** `BN γ` does not separate `MMSE` from `SIGReg`, `||W_out||_F` ties `SharedGauss` at `LN B=32`, `MMSE` early angular ratio (`1.75–1.80`) sits *between* `SIGReg` (`1.34–1.49`) and `SharedGauss` (`2.22–2.90`) on `LN B=256`, `ImageNette BN` lacks `MMSE/SIGReg/SharedGauss` trajectories, and `L9 → L12` probe joins were not automated in `p0_weight_trajectory_audit.py`. |
| **`#81`** | `H12a`: `RandBlockMMSELWLoss` (`d_g ∈ {16, 32}`) vs. full-width & `D=32` `MMSE-LW` | **`refuted`** | **Text (`B=32`):** loses on both seeds at both widths (`-6.45` to `-33.01 pp` vs. full-width; no reliable gain vs. `D=32`, `-4.10 / +0.20 pp`) with steep rank loss (`EncRM 91.4 → 69.2/53.7`, `PrjRM 417.9 → 106.4/46.2`). **Vision (`B=32`, 100 ep):** unresolved narrow linear-probe upside at `d_g=32` (`+1.08 pp` `last4`, `+1.32 pp` `L12`, beating `MMSE` on 7/8 final readouts; probe hit lower bound `C=0.1`), **but** still drops `BB RankMe` (`151.3 → 118.8/95.3`) and `Proj RankMe` (`159.3 → 94.7/54.8`), adds early clipping (`1.16–1.98%` vs. `0.00%`), trails at `ep=12`, and is slower than exact Row-Space Woodbury on H100 (`3.6–4.5 ms` vs. `2.0–3.2 ms`). |
| **`#82`** | `H12b`: Shared all-view batch centering inside `SharedGaussianizationLoss(center_views=True)` | **`supported`** | Relative to `center_views=False`, rescues `LN` and `norm="none"` in both modalities: **Vision (`ImageNette B=256, 100 ep`)** `+18.92 / +19.17 pp` `last4` (`56.6/56.0% → 75.5/75.2%` vs. `50.25%` archived `random-init`), `+25.60 / +24.47 pp` raw k-NN, `BB RankMe 84.4–86.5 > BN 70.1`, `0.01%` clip; **Text (`B=32`)** prevents collapse (`3.4/3.6% → 35.2/36.1%`, `+31.76 / +32.57 pp`), `0.00%` clip. **Key text caveat:** no `Shared Gaussianization` arm (including `raw+BN` `40.04%`) beats untrained `initial` (`37.21%` raw / `68.55%` Ridge) on `B=32` scratch text; `MMSE-LW LN` remains far ahead (`95.85%` text, `82.66%` 100-ep vision). |

---

## 1. Track 1 — H100 & CPU Timing + Controlled-$\kappa$ Audit (`#78`, `#79`)

Benchmarked via `benchmarks/examples/mmse_timing.py --frontier` (`PyTorch 2.16.0+cu132`, NVIDIA H100 80GB HBM3, `repeats=20`, `allow_tf32=False` around fwd+bwd for IEEE `fp32`; CPU Apple Silicon `repeats=2`). The synthetic high-shrinkage sweep uses isotropic noise; 10/21 H100 isotropic cells entered the exact `α_LW == 1.0` `(B-1)×(B-1)` fast branch (e.g., `(128, 2, 8192)` entered `α_LW = 1.0`, while `(32, 2, 8192)` had `α_LW = 0.999863`).

| Regime | `(B, V, D)` | `dense fp64` (H100) | `woodbury fp64` (H100) | Speedup | `IEEE fp32` (H100) | `fp32` vs. `fp64` | `RandBlock-32` (H100) |
|---|---|---:|---:|---:|---:|---:|---:|
| Anisotropic | `(32, 2, 256)` | 2.00 ms | 2.29 ms | 0.87× | 1.85 ms | 1.08× | 3.63 ms |
| Anisotropic | `(32, 2, 512)` | 2.24 ms | 2.25 ms | 1.00× | 2.07 ms | 1.08× | 3.67 ms |
| Anisotropic | `(32, 2, 1024)` | 2.95 ms | 2.25 ms | **1.31×** | 2.74 ms | 1.07× | 3.81 ms |
| Anisotropic | `(32, 2, 2048)` | 4.86 ms | 2.28 ms | **2.13×** | 5.31 ms | 0.92× | 3.93 ms |
| Anisotropic | `(32, 2, 4096)` | 11.29 ms | 2.26 ms | **4.99×** | 16.02 ms | 0.70× | 4.14 ms |
| Anisotropic | `(32, 2, 8192)` | 32.75 ms | **2.31 ms** | **14.17×** | 75.04 ms | **0.44×** | 4.17 ms |
| Anisotropic | `(128, 4, 1024)` | 3.02 ms | 3.04 ms | 0.995× | 2.82 ms | 1.07× | 3.90 ms |
| Anisotropic | `(128, 4, 4096)` | 12.06 ms | 3.17 ms | **3.80×** | 16.94 ms | 0.71× | 4.35 ms |
| Anisotropic | `(128, 2, 8192)` | 34.53 ms | **2.52 ms** | **13.69×** | 77.06 ms | **0.45×** | 4.43 ms |
| Isotropic | `(32, 2, 8192)` (`α=0.9999`) | 32.61 ms | **2.27 ms** | **14.36×** | 74.91 ms | **0.44×** | 4.25 ms |
| Isotropic | `(128, 2, 8192)` (`α=1.00`) | 34.40 ms | **2.10 ms** | **16.42×** | 77.34 ms | **0.44×** | 4.54 ms |

**Controlled-$\kappa$ numerical audit (H100 CUDA, comparing `fp32`-stored gradients):**
- `shrink=True` (`B=32, D=256`, input $\kappa \in [10^1, 10^7]$, regularized $\kappa_{\mathrm{eff}}(T) \in [4.9\times10^2, 3.4\times10^3]$): Row-Space Woodbury matches dense `fp64` to **`0.0` – `2.06e-10`** (`0` retries); tested IEEE `fp32` (`chol_floor_rel=1e-6`) gives `1.16e-5 – 3.10e-5` (`0` retries).
- `shrink=False` (`B=64, D=128`, $\kappa_{\mathrm{eff}}(T) \in [1.5\times10^3, 3.1\times10^8]$): tested IEEE `fp32` candidate (`chol_floor_rel=1e-6`) diverges from default `fp64` (`chol_floor_rel=1e-12`) by `1.83e-5` ($\kappa=10^1$), `1.26e-4` ($10^3$), `6.35e-3` ($10^5$), and **`2.84e-1` (`28.4%`)** at $\kappa=10^7$ with `0` Cholesky retries (reflecting both `fp32` precision and the larger `1e-6` jitter floor required for `fp32` stability).
- **Near-collapse boundary fix:** Post-review testing identified that an initial `1e-13 * gram_max_diag` eigenvalue cutoff in the `full_shrink` guard over-truncated genuine `~1e-14` variance on duplicated-object inputs with `1e-7` view noise; tightening the guard to `beta <= 1e-15 * gram_max_diag` restores agreement with dense `fp64` (`tests/test_frontier_v2.py::test_shrunk_woodbury_near_collapse_duplicated_object_matches_dense`).

---

## 2. Track 2 — `$0` CPU Weight, Norm & Angular Audit (`#80`, 62 Archived Vision Checkpoints)

Audited 62/62 archived HF runs (`Galaxy10 BN` 22, `ImageNette BN` 26, `ImageNette LN B=256` 8, `ImageNette LN B=32` 6; 0 errors; 24/62 runs have multi-epoch trajectories; `ImageNette BN` has trajectories only for `ang-mmd` and `infonce-t0p1`).

- **`W_out` stable rank (`Wo_sr`, out of 256):** `random-init` starts at **`142.1`**. Covariance-SNR losses stay near initialization (`MMSE-LW` `125.7–157.5`, `Log-Det` `131.2–150.8`, `CC-PR` `102.2–137.1`), whereas Gaussianizers and `InfoNCE` compress `W_out` (`VISReg 1:1:1` `19.1–29.5`, `SIGReg` `5.5–34.8`, `Shared Gauss` `10.8–50.4`, `InfoNCE` `39.2`).
- **Pre-LN (`norm=False`) patch-norm spikes (`ImageNette BN ep400`, `12` trained losses × `2` seeds):**
  - Loss-level (`n = 12`) descriptive Spearman $\rho$ with `max max/p50`: `W_out` stable rank `ρ = +0.69` (drops to `+0.45`, `n = 10`, excluding `MMSE-LW` and `Log-Det`; only 6/24 individual runs had nonzero `>3×` spikes). `||W_out||_F` and `BN γ_rms` do not separate spiking from non-spiking losses (`InfoNCE BN` `||W_out||_F = 38.2` and `Galaxy10 BN` `MMSE-LW`/`Log-Det` `43.7–46.2` all have `0` spikes).
  - **Non-sufficiency & seed dependence:** Switching `ImageNette MMSE-LW` from `BN → LN` eliminates spikes (`83.5 → 0.0`) while `||W_out||_F` (`35.84 → 36.51`) and `Wo_sr` (`130.2 → 155.8`) remain high; within `ImageNette BN`, seeds `42` and `43` have nearly identical `W_out` norms (`35.81` vs. `35.87`) and `BN` scales (`γ = 0.74/0.74`, `β = 0.81/0.82`) yet strongly seed-dependent spike counts (`4` vs. `163` for `MMSE-LW`; `6` vs. `206` for `Log-Det`).
- **Matched-interval angular displacement (`W_out / L12` ratio):** `MMSE-LW` (`0.75–1.22` on `Galaxy10 BN`, `1.75–1.80` early `10→25` on `ImageNette LN B=256`) does not freeze `W_out`; at `LN B=256` (`ep 10→25`), `MMSE-LW` (`1.75–1.80`) sits between `SIGReg` (`1.34–1.49`) and `Shared Gaussianization` (`2.22–2.90`, where `L12` moves only `0.155–0.203 rad` while `W_out` rotates `0.449 rad`). Only `Ang-MMD` slows `W_out` substantially (`0.31–0.37` early).
- **Explicit omission:** Automated `L9 → L12` probe-gain correlation was not included in `p0_weight_trajectory_audit.py`.

---

## 3. Track 3 — From-Scratch Text (`B = 32`) & Vision (`ImageNette`, 100 ep) (`#81`, `#82`)

### 3.1 From-Scratch `384d` Text (`B = 32, V = 8`, Dataset v2 `val` split: `512` novel queries in `256` blocks, fresh seeds `91, 92`)

*Note: `initial`/`random` is the single seed-74 untrained baseline from the suite. `M_T` / `M_TS2T` report `MantisV2` Ridge CSLS R@10 (novel). Paired block-bootstrap 95% CIs below resample the `256` novel validation blocks conditional on the two trained seeds and fixed gallery (per-seed deltas shown alongside).*

| Arm | `valNovR1` (s91 / s92) | `headR1` | `ridgeNov` | `FreshFoil` | `M_T` | `M_TS2T` | `EncRM` | `PrjRM` | `clip%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `initial` *(untrained s74)* | 37.21% | — | 68.55% | 51.64% | 55.08% | 58.79% | 7.8 | — | — |
| **`mmse_d1024_ln`** | **95.85%** (96.29 / 95.41) | **96.34%** | **97.17%** | 53.79% | 69.92% | **80.47%** | **91.4** | **417.9** | 0.00% |
| `mmse_d256_ln` | 95.31% (95.02 / 95.61) | 95.56% | 96.73% | **54.08%** | **71.68%** | 79.00% | 79.6 | 188.7 | 0.00% |
| `mmse_d32_ln` | 89.40% (90.53 / 88.28) | 88.96% | 91.26% | 52.32% | 66.99% | 74.32% | 76.4 | 31.3 | 0.00% |
| `rb32_d256_ln` | 88.87% (88.87 / 88.87) | 87.21% | 90.33% | 52.34% | 65.82% | 73.14% | 70.9 | 79.9 | 0.00% |
| `rb32_d1024_ln` | 87.45% (86.43 / 88.48) | 86.38% | 87.40% | 52.79% | 67.09% | 73.54% | 69.2 | 106.4 | 0.00% |
| `rb16_d1024_ln` | 62.84% (69.04 / 56.64) | 61.18% | 61.91% | 50.76% | 62.30% | 66.21% | 53.7 | 46.2 | 0.03% |
| `sg_raw_bn` *(BN ref)* | 40.04% (44.04 / 36.04) | 38.62% | 40.53% | 52.29% | 50.78% | 43.07% | 30.4 | 17.5 | 1.00% |
| **`sg_ctr_none`** | **36.13%** (36.82 / 35.45) | 34.81% | 36.43% | 50.94% | 52.25% | 38.28% | **34.5** | 15.4 | **0.00%** |
| **`sg_ctr_ln`** | **35.21%** (38.48 / 31.93) | 34.38% | 34.52% | 51.35% | 48.34% | 39.65% | **35.0** | 16.5 | **0.00%** |
| `sg_raw_none` | 3.56% (2.34 / 4.79) | 2.36% | 0.59% | 49.65% | 13.96% | 3.91% | 4.5 | 2.7 | 19.45% |
| `sg_raw_ln` | 3.44% (4.39 / 2.49) | 2.18% | 0.39% | 50.57% | 11.52% | 2.64% | 3.6 | 2.4 | 17.65% |

- **Key paired contrasts (`valNovR1`, query-block 95% CI, per-seed `s91 / s92`):**
  - `sg_ctr_ln - sg_raw_ln`: **`+31.76 pp` `[+28.42, +35.03]`** (`+34.08 / +29.44 pp`)
  - `sg_ctr_none - sg_raw_none`: **`+32.57 pp` `[+29.35, +35.69]`** (`+34.47 / +30.66 pp`)
  - `sg_ctr_ln - sg_ctr_none`: `-0.93 pp [-3.17, +1.27]` (`+1.66 / -3.52 pp` — inconsistent across seeds)
  - `sg_ctr_none - sg_raw_bn`: `-3.91 pp [-6.30, -1.56]` (`-7.23 / -0.59 pp`); vs. `initial` (`37.21%`): `-1.07 pp [-4.83, +2.78]` (neither centered `Shared Gaussianization` nor `raw BN` `+2.83 [-1.27, +6.93]` reliably beats untrained `initial` on `B=32` scratch text).
  - `rb32_d1024_ln - mmse_d1024_ln`: **`-8.40 pp` `[-10.99, -5.96]`** (`-9.86 / -6.93 pp`); `rb16_d1024_ln - mmse_d1024_ln`: **`-33.01 pp` `[-36.47, -29.64]`** (`-27.25 / -38.77 pp`); `rb32_d256_ln - mmse_d256_ln`: **`-6.45 pp` `[-8.35, -4.54]`** (`-6.15 / -6.74 pp`); `rb32_d1024_ln - mmse_d32_ln`: `-1.95 pp [-3.61, -0.39]` (`-4.10 / +0.20 pp` — no reliable gain).

### 3.2 Vision `ViT-S/8` `ImageNette` (`100 ep`, locked val `N = 3,925`, fresh seeds `91, 92`)

*Note: Vision per-image bootstrap CIs were not computed (per-seed values reported explicitly). 17/20 runs (including all 8 `B=32` runs) selected the smallest tested logistic regularization `C = 0.1` on the inner training split. Archived `400-ep`-suite `random-init` reference: `50.25%` `last4` L2 / `32.05%` raw k-NN.*

**Block `B = 256` (`H12b` deconfounded 2×2 + references, `lr = 1e-3`):**

| Arm | `last4` L2 (s91 / s92) | `knn_raw` `last4` | `knn_cw` `last4` | `BB_RM` | `PrjRM` | Pre-LN `max/p50` (`>3×`) | `clip%` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b256_mmse_ln` | **82.66%** (82.01 / 83.31) | **81.15%** | **82.28%** | **185.0** | **147.4** | 1.356 (0.0) | 0.38% |
| `b256_sg_raw_bn` | 79.89% (79.67 / 80.10) | 75.53% | 80.06% | 70.1 | 52.3 | 1.420 (0.0) | 0.22% |
| **`b256_sg_ctr_ln`** | **75.50%** (74.93 / 76.08) | **69.82%** | **75.68%** | **86.5** | 37.1 | 1.461 (0.0) | **0.01%** |
| **`b256_sg_ctr_none`** | **75.21%** (74.98 / 75.44) | **68.56%** | **74.79%** | **84.4** | 24.3 | 1.489 (0.0) | **0.01%** |
| `b256_sg_raw_ln` | 56.59% (55.03 / 58.14) | 44.22% | 52.01% | 51.3 | 18.4 | 1.883 (0.0) | 1.07% |
| `b256_sg_raw_none` | 56.04% (56.84 / 55.24) | 44.09% | 53.54% | 47.2 | 33.0 | 1.905 (4.0) | 1.06% |

**Block `B = 32` (`H12a`, `LN`, `lr = 3.5e-4`, reporting both `last4` and `L12` final readouts + `ep=12` step-matched):**

| Arm | `last4` L2 (s91 / s92) | `L12` L2 | `knn_raw` `l4` / `L12` | `knn_cw` `l4` / `L12` | `ep12 L12` / `knn` | `BB_RM` | `PrjRM` | `clip%` | `ms/step` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`b32_rb32_d256_ln`** | **85.96%** (85.76 / 86.17) | **85.06%** | 83.94% / **84.84%** | **85.61%** / **85.21%** | 68.51% / 61.81% | 118.8 | 94.7 | 1.16% | 47.1 |
| `b32_rb16_d256_ln` | 85.25% (85.61 / 84.89) | 84.46% | 82.89% / 83.48% | 84.54% / 84.20% | 67.68% / 59.67% | 95.3 | 54.8 | 1.98% | 44.2 |
| `b32_mmse_d256_ln` | 84.88% (84.89 / 84.87) | 83.74% | **84.24%** / 84.42% | 85.13% / 84.90% | **69.21% / 64.19%** | **151.3** | **159.3** | **0.00%** | **44.2** |
| `b32_mmse_d32_ln` | 83.83% (83.90 / 83.77) | 83.17% | 81.75% / 82.22% | 83.66% / 83.12% | 67.58% / 60.71% | 101.7 | 30.8 | 1.62% | 43.1 |

---

## 4. Practical Takeaways

1. **Wide-`D` `MMSE-LW`:** Use exact `fp64` `MMSELWLoss(solver="auto")` (Row-Space Shrunk Woodbury). It keeps `D = 256..8192` at `2.0–3.2 ms` on H100 with zero `D×D` allocation and exact gradients — strictly dominating both IEEE `fp32` (slower at `D >= 2048` and unshrunk-fragile) and `RandBlockMMSELWLoss`.
2. **`SharedGaussianizationLoss` without `BatchNorm`:** Keep `center_views=False` as the backward-compatible default for `BN`, and pass `center_views=True` whenever pairing `SharedGaussianizationLoss` with `LayerNorm` or `norm="none"` (`+19 pp` Vision, collapse rescue on Text; note local-batch coupling and non-DDP sync, and `MMSE-LW` still leads in tested `LN` settings).
3. **`RandBlockMMSELWLoss`:** Retained in `losses/` as `[Experimental]` for reproducibility and the unresolved narrow Vision `B=32` linear-probe trade-off, excluded from default routing.
