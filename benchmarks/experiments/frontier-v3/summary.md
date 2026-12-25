# Frontier-v3: `MMSE-LW` Dense-Fallback Guard, `Shared Gaussianization` Standardization & 400-Epoch Vision Suite (`#90`–`#93`)

**Plan issue:** [`#90`](https://github.com/langotime/stable-ssl-losses/issues/90)
**Hypotheses:** [`#91` (`H13a`)](https://github.com/langotime/stable-ssl-losses/issues/91), [`#92` (`H13b`)](https://github.com/langotime/stable-ssl-losses/issues/92), [`#93` (`H13c`)](https://github.com/langotime/stable-ssl-losses/issues/93)
**Reproducibility artifacts:** [`benchmarks/vision/frontier_v3_runner.py`](../../vision/frontier_v3_runner.py), [`analyze_frontier_v3.py`](analyze_frontier_v3.py), [`metrics.json`](metrics.json)
**Review panel (3/3 quorum):** Codex Astra High, Claude Opus High, agy Neon High (both design and post-run verdict reviews)

> **Terminology note:** `Shared Gaussianization` (`SharedGauss`) is spelled out throughout prose and labels so it is never confused with `stop_grad`. Exact archived run arm keys (`sg_raw_bn`, `sg_ctr_bn`, `sg_std_bn`, `sg_ctr_ln`, `sg_std_ln`, `sg_ctr_none`, `sg_std_none`, `mmse_ln`) appear only in code spans.

---

## 1. Executive Summary & Verdicts

| Issue | Hypothesis | Reconciled Verdict | Core Evidence (`ViT-S/8`, `ImageNette`, 400 ep, `B=256`, 2 reused seeds `91, 92`) |
| :--- | :--- | :---: | :--- |
| **`#91` (`H13a`)** | `SharedGaussianizationLoss(center_views=True)` continues climbing from ep 100→400 with `LN` and `norm="none"` heads, narrowing its gap to `raw+BN` and `MMSE-LW (LN)` | **`supported`** | Online `L12` climbs `+10.18 pp` (`LN`) and `+8.88 pp` (`none`) from ep 100→400. Final extended `last4` reaches **`88.93%` (`LN`)** and **`88.08%` (`none`)** (vs. `90.10%` `raw+BN`, `-1.17` / `-2.03 pp`; historical unpaired `raw+LN` scored `71.51%` legacy on seeds `42/43`). `LN` leads matched-seed **`MMSE-LW (LN)`** (`87.91%`) on all 6 evaluated readouts in both seeds (`+1.02` to `+2.19 pp`). |
| **`#92` (`H13b`)** | Enabling `center_views=True` or `standardize_views=True` with hidden `BatchNorm1d` matches `raw+BN` at 400 ep without degradation | **`supported`** | `ctr+BN` (`90.19%`) and `std+BN` (`90.14%`) show no detectable degradation vs. `raw+BN` (`90.10%`): all 6 readout point diffs lie within `±0.28 pp` (all 95% image-bootstrap CIs straddle `0`), `0` pre-LN spikes `>3×`, and comparable step time (`254.4–256.5 ms/step`). |
| **`#93` (`H13c`)** | Loss-side per-channel standardization (`standardize_views=True, std_eps_rel=1e-4`) reduces the remaining 400-ep gap between `center_views=True` and hidden `BN` for both `LN` and `norm="none"` | **`inconclusive`** | Directionally unresolved across the conjunctive claim: extended `last4` is `+0.17 pp [-0.39, +0.71]` on `LN` (opposite seed signs `-0.46 / +0.79`) and `+0.76 pp [+0.19, +1.31]` on `none` (mostly seed 92 `+1.27`, offset by `-0.41 pp` `knn_raw4` and confounded by `C=0.001→0.01` probe selection). **Stronger claim contradicted:** output standardization is *not* a sufficient substitute for hidden `BatchNorm1d` — both heads still trail `raw+BN` in both seeds (`-1.01` and `-1.26 pp`). Early ep-100 ramp lift (`~+1.5 pp` online `L12` across 4/4 pairs) is transient. |

**Code & API deliverables:**
1. **`MMSELWLoss(solver="auto", warn_dense_fallback=True)`:** Automatically uses exact `fp64` Row-Space Shrunk Woodbury when `ema_w_decay == 0`, `V·B - 1 <= D/2`, and DDP bandwidth permits; emits a one-time rank-0 `RuntimeWarning` with reason-tailored advice whenever `solver="auto"` falls back to dense $O(D^3)$ Cholesky at `D >= 1024`. (`NestedMMSELWLoss` defaults `warn_dense_fallback=False` and supports both `shared_shrinkage=False` and `shared_shrinkage=True`.)
2. **`SharedGaussianizationLoss(standardize_views=False, std_eps_rel=1e-4)`:** Kept as a clearly subordinate experimental opt-in (default `False`; implies centering and silently overrides `center_views=False`). Idealized zero-epsilon theorems (`standardized_affine_invariant`, `standardized_preserves_agreement`) added in [`lean/StableSSL/Shared.lean`](../../../lean/StableSSL/Shared.lean). Prefer `center_views=True` first for `LN` / `norm="none"` heads.

---

## 2. Protocol & Integrity Audit (`16 / 16` Runs)

- **Setup:** `ViT-S/8` (`128×128`), `ImageNette`, `B = 256, V = 4, D = 256, lr = 1e-3`, 400 epochs, 8 arms × 2 **reused** seeds (`91, 92`; previously used at 100 epochs in Frontier-v2 `#82`), 2-hidden `2048→2048→256` ReLU projector (`BN`, `LN`, or `norm="none"`). Note that at `V·B = 1024, D = 256`, `MMSE-LW` uses dense $O(D^3)$ dispatch (Row-Space Woodbury applies when `V·B - 1 <= D/2`).
- **Completion & Order Integrity:** `16/16` JSONs + `16/16` `preds/*.npz`, `status = "ok"` on `16/16`, identical `val_image_order_sha256 = ebe90364dfb8ae821b93b645a92bbc27637ed07727f482c46cde8348e92f2bc4` (`N = 3,925`), `< 1e-9` exact match between `.npz` correctness means and JSON scalars on all 6 per-image readouts.
- **Dual C-Grid & Convergence Audit:**
  - **Legacy C-grid (`[0.1, 1.0, 10.0]`, `max_iter = 500`):** hit its lower boundary (`bound_hit = "low"`) on **`16 / 16` runs** (max `n_iter = 170`).
  - **Extended C-grid (`[1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]`, `max_iter = 1000`):** **`0 / 16` boundary hits on `last4`** and **`0 / 16` boundary hits on `L12`** (all interior `C ∈ {0.001, 0.01, 0.1}`, max `n_iter = 108`).
  - **Convergence:** **`48 / 48` final fits reported `converged = True`** (inner candidate fits did not record convergence flags).
- **Pre-LN Patch Stability:** **`0` images `> 3×`** across all 16 runs (`max pre_ln_patch_max_p50_max = 2.290`).

---

## 3. 400-Epoch Results & Online Trajectories

### 3.1 Two-Seed Arm Means (`ImageNette`, 400 Epochs, `B = 256`, Seeds `91, 92`)

| Arm (`run_id`) | `last4_ext` (`s91 / s92`) | `last4_leg` | `L12_ext` | `knn_raw4` | `knn_cw4` | `knn_raw12` | `BB_RM` | `PrjRM` *(uncentered)* | `PrjSt` *(centered+std)* | `vMin` | `vMax` | `clip%` | `ms/step` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SharedGauss raw + BN` (`sg_raw_bn`) | **90.10%** (`90.24 / 89.96`) | 89.46% | 90.33% | 88.27% | 90.17% | 88.78% | 106.3 | 75.8 | 76.2 | 0.382 | 1.67 | 0.06% | 256.1 |
| `SharedGauss ctr + BN` (`sg_ctr_bn`) | **90.19%** (`90.11 / 90.27`) | 89.43% | 90.09% | 88.36% | 90.24% | 88.87% | 132.6 | 91.1 | 92.0 | 0.624 | 1.48 | 0.00% | 254.4 |
| `SharedGauss std + BN` (`sg_std_bn`) | **90.14%** (`90.19 / 90.09`) | 89.55% | 90.18% | 88.38% | 90.31% | 89.06% | 137.8 | 91.7 | 92.6 | 0.754 | 1.29 | 0.00% | 256.5 |
| `SharedGauss ctr + LN` (`sg_ctr_ln`) | **88.93%** (`89.58 / 88.28`) | 88.50% | 89.07% | 87.78% | 88.73% | 88.23% | 173.3 | 87.2 | 90.2 | 0.611 | 1.57 | 0.00% | 255.0 |
| `SharedGauss std + LN` (`sg_std_ln`) | **89.10%** (`89.12 / 89.07`) | 87.92% | 88.97% | 88.18% | 88.70% | 88.56% | 182.9 | 89.9 | 92.9 | 0.741 | 1.39 | 0.00% | 254.7 |
| `SharedGauss ctr + none` (`sg_ctr_none`) | **88.08%** (`88.08 / 88.08`) | 87.50% | 88.68% | 87.63% | 88.00% | 87.96% | 185.5 | 115.0 | 115.1 | 0.608 | 1.48 | 0.00% | 254.9 |
| `SharedGauss std + none` (`sg_std_none`) | **88.84%** (`88.33 / 89.35`) | 87.75% | 88.89% | 87.22% | 87.83% | 88.06% | 192.9 | 122.6 | 122.5 | 0.770 | 1.36 | 0.00% | 256.4 |
| `MMSE-LW + LN` (`mmse_ln`) | **87.91%** (`88.25 / 87.57`) | 86.31% | 87.64% | 86.31% | 86.87% | 86.32% | 245.9 | 185.2 | 241.3 | 0.855 | 1.21 | 0.09% | 254.8 |

> **Geometry & historical caveats:**
> - **`PrjRM` vs. `PrjSt`:** `proj_geometry` computes **uncentered** SVD `RankMe`, whereas `proj_geometry_std` applies **both** centering and per-channel standardization on single-view validation embeddings in `eval()` mode. On `mmse_ln`, the `185.2 → 241.3` jump reflects removing `MMSE-LW`'s shift-invariant DC mean offset (centered `pr_c` barely changes, `158.6 → 159.9`, and `var_rel_min = 0.855`), **not** channel-variance anisotropy. Higher `RankMe` is also not itself a quality gain (`mmse_ln` has the highest `RankMe` and lowest accuracy).
> - **Historical unpaired context (seeds `42/43`, legacy C-grid):** archived 400-ep `SharedGauss raw + LN` scored `71.51%`, `SharedGauss raw + BN` scored `90.75%`, and `MMSE-LW + BN` (not run in Frontier-v3) scored `89.02%`. Note the `~1.3 pp` suite/seed offset on `raw + BN` (`89.46%` here vs. `90.75%` archived legacy), so cross-suite percentages (e.g., `~88%` recovery against archived BN vs. `~94%` against Frontier-v3 BN) are descriptive only.

### 3.2 Online Learning Trajectory (`ep 100 → ep 400`, 2-Seed Means)

| Arm | `ep 100` online `L12` *(fixed `C=1`)* | `ep 200` online `L12` | `ep 300` online `L12` | `ep 400` online `L12` | `Δ(100→400)` | `ep 100` `knn_raw12` | `ep 400` `knn_raw12` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sg_raw_bn` | 81.38% | 86.45% | 88.25% | 88.38% | +7.01 pp | 78.65% | 88.78% |
| `sg_ctr_bn` | 81.72% | 86.64% | 87.76% | 88.28% | +6.56 pp | 79.06% | 88.87% |
| `sg_std_bn` | 81.92% | 86.39% | 88.45% | 88.76% | +6.84 pp | 79.62% | 89.06% |
| `sg_ctr_ln` | 77.55% | 85.27% | 87.75% | 87.73% | **+10.18 pp** | 73.61% | 88.23% |
| `sg_std_ln` | 79.08% | 85.78% | 87.17% | 87.07% | +7.99 pp | 75.17% | 88.56% |
| `sg_ctr_none` | 77.48% | 84.36% | 86.15% | 86.36% | **+8.88 pp** | 72.24% | 87.96% |
| `sg_std_none` | 79.02% | 85.20% | 86.73% | 86.48% | +7.46 pp | 75.30% | 88.06% |
| `mmse_ln` | 83.17% | 83.85% | 83.97% | 84.11% | +0.94 pp* | 82.92% | 86.32% |

*\*Online-probe caveat:* `_run_online_telemetry` fits `LogisticRegression(C=1.0, max_iter=200)` with fixed `C = 1.0`. At ep 400, high-rank `mmse_ln` (`BB_RM = 245.9`) is severely under-regularized at `C = 1.0` (`84.11%` online vs. `87.64%` tuned `L12_ext` at `C = 0.01`, a `+3.53 pp` gap), whereas `knn_raw12` rose `+3.40 pp` (`82.92% → 86.32%`). Even after tuned `C` selection, `sg_ctr_ln` leads `mmse_ln` on every readout (`+1.02` to `+1.91 pp`).

---

## 4. Paired Image-Level Bootstrap 95% CIs

> **Bootstrap scope:** Jointly resamples the `N = 3,925` validation images (`4,000` resamples, seed `0`) across arms and seeds. These CIs quantify **validation-image sampling uncertainty conditional on the fitted models, selected probe regularization `C`, and 2 reused training seeds (`91, 92`)** — they do not capture out-of-sample seed variance or probe-selection variance.

| Contrast | `last4_ext` (`s91 / s92`) | `last4_leg` | `L12_ext` | `knn_raw4` | `knn_cw4` | `knn_raw12` |
|---|---|---|---|---|---|---|
| **`H13a`:** `sg_ctr_ln - sg_raw_bn` | `-1.17 pp [-1.69, -0.64]` (`-0.66 / -1.68`) | `-0.97 pp [-1.62, -0.31]` | `-1.26 pp [-1.82, -0.70]` | `-0.48 pp [-1.07, +0.09]` | `-1.44 pp [-1.97, -0.90]` | `-0.55 pp [-1.11, +0.01]` |
| **`H13a`:** `sg_ctr_none - sg_raw_bn` | `-2.03 pp [-2.59, -1.45]` (`-2.17 / -1.89`) | `-1.96 pp [-2.64, -1.29]` | `-1.66 pp [-2.24, -1.10]` | `-0.64 pp [-1.24, -0.03]` | `-2.17 pp [-2.70, -1.62]` | `-0.82 pp [-1.39, -0.23]` |
| **`H13a`:** `sg_ctr_ln - mmse_ln` | **`+1.02 pp [+0.41, +1.62]`** (`+1.32 / +0.71`) | **`+2.19 pp [+1.41, +2.94]`** | **`+1.43 pp [+0.74, +2.11]`** | **`+1.48 pp [+0.80, +2.19]`** | **`+1.86 pp [+1.20, +2.55]`** | **`+1.91 pp [+1.25, +2.62]`** |
| **`H13a`:** `sg_ctr_none - mmse_ln` *(cross-head)* | `+0.17 pp [-0.46, +0.80]` (`-0.18 / +0.51`) | `+1.20 pp [+0.48, +1.96]` | `+1.03 pp [+0.34, +1.69]` | `+1.32 pp [+0.62, +2.06]` | `+1.13 pp [+0.45, +1.82]` | `+1.64 pp [+0.92, +2.38]` |
| **`H13b`:** `sg_ctr_bn - sg_raw_bn` | `+0.09 pp [-0.43, +0.61]` (`-0.13 / +0.31`) | `-0.04 pp [-0.65, +0.55]` | `-0.24 pp [-0.75, +0.27]` | `+0.09 pp [-0.41, +0.57]` | `+0.08 pp [-0.37, +0.52]` | `+0.09 pp [-0.38, +0.56]` |
| **`H13b`:** `sg_std_bn - sg_raw_bn` | `+0.04 pp [-0.48, +0.55]` (`-0.05 / +0.13`) | `+0.09 pp [-0.51, +0.69]` | `-0.15 pp [-0.65, +0.36]` | `+0.11 pp [-0.34, +0.56]` | `+0.14 pp [-0.31, +0.57]` | `+0.28 pp [-0.18, +0.74]` |
| **`H13c`:** `sg_std_ln - sg_ctr_ln` | `+0.17 pp [-0.39, +0.71]` (`-0.46 / +0.79`) | `-0.57 pp [-1.24, +0.08]` | `-0.10 pp [-0.69, +0.48]` | `+0.39 pp [-0.06, +0.87]` | `-0.03 pp [-0.48, +0.45]` | `+0.33 pp [-0.13, +0.79]` |
| **`H13c`:** `sg_std_none - sg_ctr_none` | `+0.76 pp [+0.19, +1.31]` (`+0.25 / +1.27`) | `+0.24 pp [-0.41, +0.90]` | `+0.22 pp [-0.29, +0.73]` | `-0.41 pp [-0.89, +0.06]` | `-0.17 pp [-0.70, +0.34]` | `+0.10 pp [-0.39, +0.60]` |
| **`H13c`:** `sg_std_ln - sg_raw_bn` | `-1.01 pp [-1.57, -0.45]` (`-1.12 / -0.89`) | `-1.54 pp [-2.19, -0.88]` | `-1.36 pp [-1.92, -0.79]` | `-0.09 pp [-0.65, +0.43]` | `-1.46 pp [-1.96, -0.97]` | `-0.22 pp [-0.74, +0.31]` |
| **`H13c`:** `sg_std_none - sg_raw_bn` | `-1.26 pp [-1.83, -0.69]` (`-1.91 / -0.61`) | `-1.72 pp [-2.38, -1.06]` | `-1.44 pp [-2.03, -0.85]` | `-1.04 pp [-1.67, -0.46]` | `-2.33 pp [-2.89, -1.78]` | `-0.71 pp [-1.30, -0.11]` |
| **Ref:** `sg_raw_bn - mmse_ln` | `+2.19 pp [+1.53, +2.84]` (`+1.99 / +2.39`) | `+3.16 pp [+2.39, +3.92]` | `+2.69 pp [+1.97, +3.39]` | `+1.96 pp [+1.25, +2.68]` | `+3.30 pp [+2.62, +3.96]` | `+2.46 pp [+1.71, +3.21]` |

---

## 5. Practical Takeaways & Scope Boundaries

1. **Keep `MMSE-LW` as the conservative general default** across text, small batches (`B ≤ 32`), short training horizons (`100 ep`), and mixed modalities (with Row-Space Shrunk Woodbury automatically eliminating $O(D^3)$ when `ema_w_decay == 0` and `V·B - 1 <= D/2`, and warning once at `D >= 1024` otherwise).
2. **`Shared Gaussianization` is no longer `BatchNorm`-dependent on balanced long-horizon vision:** passing `center_views=True` achieves `88.93%` (`LN`) and `88.08%` (`norm="none"`) at 400 ep `ImageNette`, leading `MMSE-LW (LN)` (`87.91%`) across readouts while `BN` (`raw` or `center_views=True`, `90.10–90.19%`) remains the peak.
3. **Prefer `center_views=True` over experimental `standardize_views=True`:** channel variances under `center_views=True` are already well-behaved (`var_rel_min ≈ 0.61`, `var_rel_max ≈ 1.48–1.57`, `0.0%` near floor); `standardize_views=True` gives a transient ep-100 ramp boost (`~+1.5 pp`) without reliably closing the remaining `1.01–1.26 pp` hidden-BN gap at 400 ep.
4. **Scope limits:** Validated only on 1-GPU `ViT-S/8` 128px `ImageNette` (`B = 256, V = 4, D = 256`, two 2048-wide ReLU hidden layers, 2 reused seeds `91, 92`) using local-rank batch statistics (`center_views=True` is not synced across DDP ranks). Small-batch vision, long-tail vision, DDP, `MMSE-LW + none`, and long-horizon text remain untested.
