# Choosing an SSL Loss

This guide collects the full routing tree, capability matrices, loss-family geometry, and regime-specific trade-offs behind the concise summary in [`README.md`](../README.md).

> **Prerequisite:** Multi-view invariance assumes your augmentations or views preserve the information your downstream task needs. When augmentations distort target semantics *(forecasting, video, world models, or waveforms whose views drop the target signal)*, skip multi-view invariance and start with masked or future latent prediction (**`I-JEPA`**, **`V-JEPA`**, **`LeWorldModel`** [`arXiv:2603.19312`], or shifted-pair predictive JEPA) or **`MAE`** `[Paper | Extrapolated]` — in our 1D time-series benchmark, fixed final-layer probes on all 60 masked multi-view encoders failed to beat last-value persistence on 64-step forecasting `[Tested]` *(caveat: heavy-tailed test queries)*. *(If you have clean known negatives for instance retrieval, start with [**`InfoNCE`** / **`SimCLR`**](losses/infonce.md).)*

**Loss + projector harness:** `BN` and `LN` refer to the **hidden layers** of the MLP training projector (`BatchNorm1d` vs. `LayerNorm`; the final linear output is unnormalized). The training projector is **part of the SSL loss harness**, chosen together with the loss via [`losses.design_projector`](../losses/projector_design.py) — not a fixed property of your backbone (a `LayerNorm` Transformer can train with a `BatchNorm1d` projector). Only real systems or data constraints (tiny per-GPU batch, gradient accumulation, non-i.i.d. grouped batches, or multi-GPU without `SyncBatchNorm`) rule out `BatchNorm1d` inside the head. "Zero-sweep" means running a fixed `(loss, paired head)` configuration without tuning loss weights for each new experiment. See [`docs/glossary.md`](glossary.md) for metric definitions (`RankMe`, `PR_c`, `C_w` whitening, `last4`, `tan_r`, `S_inv`, etc.) and [`docs/proxies.md`](proxies.md) for zero-label/zero-pair unimodal pre-screening proxies.

**Provenance & evidence tags:**
- **Provenance:** `[Paper]` original published loss · `[Adapted]` published loss with our disclosed changes · `[Our formulation]` our combination of established mathematical components · `[Classical]` pre-SSL statistical baseline · `[Experimental]` ablation.
- **Evidence:** `[Tested]` directly benchmarked in this repository · `[Extrapolated]` not directly benchmarked here · `[Paper result]` reported by original authors.

---

## Decision Tree

![SSL Loss Decision Tree](../assets/ssl_loss_decision_tree.png)

*[Editable vector SVG](../assets/ssl_loss_decision_tree.svg) · [Generator script](../scripts/build_decision_tree.py)*

---

## Capability Matrices (Non-Contrastive Losses)

**Legend:** `✅` strong / reliable · `~` works with caveat (see numbered notes below & individual loss pages) · `❌` avoid / known failure · `?` no valid run here *(for the contrastive baseline, see [`InfoNCE`](losses/infonce.md))*.

### Training Constraints & Projector Head Compatibility

Columns `BN head` and `LN head` report **robustness when swapping the projector's hidden normalization** — not external backbone requirements. Use `Paired head` (`design_projector`) by default, and switch away from `BatchNorm1d` only when systems constraints forbid head-level batch mixing.

| Loss *(general → specialized)* | Zero-Sweep | Paired Head | `BN` Head | `LN` Head | `B ≤ 32` | `D ≥ 1024` (cost) [6] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [**`MMSE-LW`**](losses/mmse-lw.md) | ✅ | `BN+GELU` / `none` | ✅ | ✅ | ✅ | `~` [6] |
| [**`CC-PR`**](losses/cc-pr.md) | `~` [3] | `none` | `~` [2] | ✅ [2] | `~` [2] | ✅ |
| [**`Log-Det SNR`**](losses/logdet-snr.md) | ✅ | `BN+GELU` / `none` | ✅ | ✅ | ✅ | ❌ |
| [**`Spherical log-SWD`**](losses/spherical-log-swd.md) | `~` [4] | `none` *(`BN` tested)* | ✅ | `~` [4] | ✅ | ✅ |
| [**`Spherical log-SIGReg`**](losses/spherical-log-sigreg.md) | `~` [4] | `none` *(`BN` tested)* | ✅ | `~` | `~` [4] | ✅ |
| [**`Shared Gaussianization`**](losses/shared-gaussianization.md) | ✅ | `BN+GELU` | `~` | ❌ [7] | ❌ | ✅ |
| [**`SIGReg`**](losses/sigreg.md) | ❌ | `BN+GELU` | ✅ | ❌ | ❌ | ✅ |
| [**`VISReg`**](losses/visreg.md) | ❌ | `BN+GELU` | `~` [5] | `~` [5] | `~` [5] | ✅ |
| [**`Angular Log-MMD`**](losses/angular-log-mmd.md) | `~` | `BN+GELU` | ✅ | ❌ | `~` | `~` [6] |

### Domains, Tasks & Readouts

Text and image ratings apply to **both classification and centered / $C_w$-whitened retrieval** ([cross-task study](../benchmarks/task-vs-modality.md)); see the rightmost column for uncentered cosine retrieval.

| Loss *(general → specialized)* | Pretrained Text | From-Scratch Text | Balanced Images | Long-Tail Images | `10k+` Text | Time-Series (classification) [7] | Time-Series (regression) [7] | Raw Cosine [1] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [**`MMSE-LW`**](losses/mmse-lw.md) | ✅ | ✅ | `~` | ✅ | `?` | ✅ | ✅ | `~` [1] |
| [**`CC-PR`**](losses/cc-pr.md) | ✅ | `~` [2] | `~` | `~` | `?` | ✅ | `~` | ❌ [1] |
| [**`Log-Det SNR`**](losses/logdet-snr.md) | ✅ | ✅ | `~` | ✅ | `?` | ✅ [7] | ✅ [7] | ❌ [1] |
| [**`Spherical log-SWD`**](losses/spherical-log-swd.md) | ✅ | `~` [4] | `~` | ✅ [4] | `~` [4] | `~` | `~` | `~` |
| [**`Spherical log-SIGReg`**](losses/spherical-log-sigreg.md) | ✅ | `~` [4] | `~` | ✅ | ❌ [4] | `~` | `~` | ✅ |
| [**`Shared Gaussianization`**](losses/shared-gaussianization.md) | ❌ | ❌ | ✅ | `~` | `?` | `~` [7] | `~` | ✅ |
| [**`SIGReg`**](losses/sigreg.md) | `~` | ❌ | ✅ | `~` [5] | `?` | `~` | ✅ | ✅ |
| [**`VISReg`**](losses/visreg.md) | `~` | `?` | `~` [5] | ✅ [5] | `?` | `~` | ✅ | ✅ [5] |
| [**`Angular Log-MMD`**](losses/angular-log-mmd.md) | ✅ | ✅ | `~` | `?` | `?` | `~` [7] | `~` | `~` |

### Table Notes & Caveats

- **Cross-task scope ([full study](../benchmarks/task-vs-modality.md)):** Text ratings reflect 5-factor classification, cross-modal retrieval, and $C_w$-whitened paraphrase retrieval (on unimodal single-axis factor retrieval, untrained controls match or beat nearly all trained text banks). Image ratings reflect `BN` linear classification and centered / $C_w$ class retrieval; under Vision `LN`, `MMSE-LW` leads both tasks. Fine-grained train-split crop retrieval flips `BN` image order (`MMSE-LW` leads `ImageNette` crops; spherical losses lead `Galaxy10` crops).
- **[1] Raw Cosine (Balanced `BN` images):** `CC-PR` and `Log-Det SNR` lag on raw `ImageNette BN` cosine retrieval and k-NN largely due to mean offset; train-mean centering alone recovers most of their whitening gain, and full z-scoring / $C_w$ whitening delivers `+5.3` to `+6.6 pp` total k-NN gain without retraining. `MMSE-LW`'s `~` is specific to balanced `BN` images (it leads raw k-NN under Vision `LN` and ties `Spherical log-SWD` on `Galaxy10`).
- **[2] `CC-PR` (`BN`/`LN` & floor):** Strong on warm `BN`, warm/scratch `LN` (with `"exact_b1"`), and large-batch `BN` images, but failed on scratch `BN` text at `D/B = 8` (`B = 32, D = 256` and `B = 128, D = 1024`, seed 42) under `floor="inv_d"`; use `LN` or verify `"exact_b1"` there. On `ImageNette LN B=256`, `CC-PR exact_b1` trails `SIGReg` on linear/class retrieval while beating it on crops. Small-batch Vision `LN` was tested on one seed (`B = 32, D = 256`).
- **[3] `CC-PR` Zero-Sweep:** Fixed `p = 0.5` needs no `λ` sweep; shipped `"exact_b1"` (`1/(B−1)`) is the default across small-batch and wide `LN` regimes (`+13.7 pp` over `inv_d` on warm `LN B=32` text and `+60.5 pp` on Vision `LN B=32`, seed 42), though `const_tan_bd` and fixed `0.01` slightly edged it in individual scratch text cells (see [`docs/losses/cc-pr.md`](losses/cc-pr.md)).
- **[4] Spherical log-losses:** Zero additive `λ`. Start with `p = 0.5` on images, warm text, and `20k` scratch `LN`; validate `0.25` vs. `0.50` on short scratch `BN` text. In `20k`-step scratch `LN` text, `Spherical log-SWD` beat `Spherical log-SIGReg` in all `9/9` recipes, yet both trailed training-free controls (`TF-IDF` and step-0) on factor classification and $C_w$-whitened paraphrase retrieval (and only `4/36` paired extended-grid intervals lay above controls) — always benchmark against training-free controls. On `Galaxy10` $C_w$ class `mAP@10`, `MMSE-LW` and `Log-Det SNR` edge `Spherical log-SWD` by `~1.6–1.7 pp`, while `Spherical log-SWD` beats both on train-split crop `R@1` and ties `MMSE-LW` on Macro-F1.
- **[5] `VISReg` & `SIGReg`:** `VISReg` peaks strongly on balanced (`1:1:1`) and long-tail (`4:1`) images, with [every-epoch monitoring showing temporary online probe drawdowns of 14–70 pp in all eight runs](losses/visreg.md#online-probe-history). Text runs cover warm `BN` only (`LN` reflects 1D time series; scratch text was not run). `SIGReg` is competitive on `Galaxy10` but showed `2/2` raw online drawdowns (`33–54 pp`) and lower `[Paper result]` `ImageNet-LT` accuracy; its only scratch text run (1 seed, half-range `LN B=32`) trailed step-0 on factor classification and paraphrase retrieval (roughly tied on extended MantisV2).
- **[6] `D ≥ 1024 (cost)`:** `✅` reflects $O(D)$ scaling (empirical quality at `D = 1024` was tested on text `CC-PR`; `D ≥ 1024` images are `[Extrapolated]`). `MMSE-LW`'s `~` reflects fast `fp64` H100 timings (`2.9–5.0 ms` at `D = 1024–2048` and `11.7 ms` at `D = 4096`, `B = 128, V = 2`; see [`docs/losses/mmse-lw.md`](losses/mmse-lw.md#5-known-failure-modes--limitations)), while consumer GPUs remain slow `[Extrapolated]` and wide `D` requires scaling global `B` (e.g. `sync_dist=True`) to avoid the $1-(B-1)/D$ rank floor. `Angular Log-MMD` is linear in $D$ for $B \le 256$, but quadratic $O(V B^2 D)$ in batch size.
- **[7] Time-Series (classification & regression):** From our 72-run 1D time-series benchmark (`ViT-XS`, `LN`, `D = 64`, 2 seeds; `BN`, `B ≤ 32`, and `D > 64` remain open; see [`benchmarks/README.md`](../benchmarks/README.md#1d-time-series-benchmark)). On mixed UCR classification, `Log-Det SNR`, `InfoNCE`, `MMSE-LW`, and `CC-PR` form the top group (~90–91%, order unresolved on two seeds), and synthetic+real mixing lifted `MMSE-LW` and `Log-Det SNR` by `+3–4 pp` while hurting `Angular Log-MMD` at both seeds (no `BN` arm was run). On in-range frequency regression, `MMSE-LW` and `Log-Det SNR` lead (~5–6 Hz MAE vs. `~8.5 Hz` for `InfoNCE` and `~14 Hz` for `random_init`), though `MMSE-LW` trailed on trend slope, high-frequency extrapolation, and heavy noise. Rankings are conditional on a shared optimizer and clip threshold; see per-loss pages for full tables and [diagnostics](diagnostics.md#projector-concentration-behind-a-healthy-backbone) for `Log-Det SNR` projector concentration.

---

## Multi-View SSL Loss Families

Every multi-view SSL objective pulls augmented views together while blocking two collapse shortcuts: **shrinking vector norms toward zero** and **collapsing directions into a low-rank subspace**. These non-contrastive objectives differ on one core choice — **what they do with vector length (`‖z‖`) and feature scales**:

1. **Covariance SNR** (`MMSE-LW`, `Log-Det SNR`) — optimizes the ratio of between-example signal to within-view noise, with global scale invariance when the two covariances scale together and the log clamp is inactive.
2. **Spherical** (`CC-PR`, `Spherical log-SWD`, `Spherical log-SIGReg`, `Angular Log-MMD`) — divides out vector length (`‖u‖ = 1`) before the loss, then spreads directions with zero per-sample radial gradient (above the normalization epsilon).
3. **Gaussian Matching** (`SIGReg`, `VISReg`, and the hybrid `Shared Gaussianization`) — matches batch distributions toward an isotropic Gaussian $\mathcal{N}(0, I)$. `SIGReg` and `VISReg` directly pull on Euclidean vector lengths and directions, whereas **`Shared Gaussianization`** first L2-normalizes each raw view (zero radial gradient above the norm floor) and then tests randomly rescaled view centroids.

**Does radial pull explain the results?** Above the norm floor, `Shared Gaussianization` has zero per-sample radial gradient. It matched `SIGReg` on balanced images and trailed `MMSE-LW` on the [warm-start text task](losses/shared-gaussianization.md#what-the-text-runs-establish) with `LayerNorm`. Radial pull alone cannot explain that gap.

![Three Families of Multi-View SSL Objectives](../assets/ssl_three_geometries.png)

*[Editable vector SVG](../assets/ssl_three_geometries.svg) · [Generator script](../scripts/build_three_geometries.py)*

---

## Zero-Sweep Starting Profiles

### [`MMSE-LW`](losses/mmse-lw.md) `[Our formulation]` — General Starting Default (Text, Images, Small Batches, Time Series)

- **Use when:** Almost any multi-view SSL experiment where you want one zero-sweep starting recipe with **no `λ` to tune** — pretrained or from-scratch text, images, small batches (`B ≤ 32`), and 1D time-series classification / in-range frequency regression. Pair with `BN + GELU` by default, or `norm="none"` (`allow_batch_mixing=False`) when head-level `BatchNorm1d` conflicts with systems constraints. With `solver="auto"` (default), `MMSE-LW` automatically switches to exact `fp64` **Row-Space Shrunk Woodbury** (zero $D\times D$ allocation) whenever `ema_w_decay == 0` and $V\cdot B - 1 \le D/2$, running in **`2.0–3.2 ms` across `D = 256..8192`** on 1× H100 for tested $V\cdot B - 1 \le 511$ (`3.8×–16.4×` over dense `fp64` at `D = 4096–8192`; `1.1×–391×` on CPU). If `solver="auto"` falls back to dense $O(D^3)$ Cholesky at `D ≥ 1024` (e.g. when both $D$ and $V\cdot B$ are large, or `ema_w_decay > 0`), it emits a one-time `RuntimeWarning` on rank 0 (`warn_dense_fallback=True`).
- **How it works:** Estimates within-view (augmentation noise) and between-example (signal) batch covariances, applies object-clustered Ledoit–Wolf shrinkage to the within-view covariance only, and minimizes the average noise-to-total-variance fraction across embedding dimensions (normalized Pillai-type trace). Because each direction is bounded in `(0, 1]`, high-SNR directions saturate naturally and no balance weight `λ` is needed.
- **Reading the loss at small batches and pure noise:** With 32 objects and 256 features, MMSE has a lower bound of $1-31/256\approx0.879$ even with `shrink=True` (more crops leave this bound unchanged). On pure i.i.d. noise, centroid noise leakage ($\sim\Sigma_W/V$) puts the idealized population ($B \gg D$) baseline at $V/(V+1)$ (`0.80` for $V=4$), not `1.0`, and default shrunk isotropic Gaussian finite-$B/D$ configs sit higher still (`~0.83` at $V=4, B=256, D=256$; `~0.94` at $V=8, B=32, D=256$). Always [check centroid spread, `alpha_lw`, and `mu_w`](losses/mmse-lw.md#what-shrinkage-cannot-fix).
- **Key tested evidence:**
  - Flat across `BN`/`LN` on warm text (`73.8%` vs. `73.2%`, while half-range `SIGReg` dropped `23.4 pp`), leads 100-ep `ImageNette LN` and `B = 32` `ImageNette LN`, and led archived 400-ep `ImageNette LN` against uncentered `Shared Gaussianization`, `SIGReg`, and `CC-PR` (`85.6%` legacy / `87.3%` extended; note that centered `Shared Gaussianization` now leads `MMSE-LW LN` at 400 ep `B = 256`, `88.93%` vs. `87.91%`, see below).
  - Low gradient clipping (`0%` text, `<0.01%` `ImageNette`, `16%` 1D time series).
  - Cluster shrinkage prevents small-batch singularity (`65.7%` vs. `1.0%` unshrunk on scratch text `B=32`; `86.1%` vs. `49.8%` unshrunk on `ImageNette LN B=32`, seed 42).
  - Top mixed-UCR group (`~90–91%`, `+3–4 pp` from synthetic+real mixing) and lowest in-range frequency MAE (`~5 Hz` vs. `~8.5 Hz` `InfoNCE`, `~14 Hz` `random_init`); `max-abs` patch pooling lifted rare-spike detection by `+18–20 pp`. Trailed on trend slope, high-frequency extrapolation, and heavy noise.
  - On `Galaxy10 DECaLS` (`BN`), reaches `79.5%` L2 with zero pre-LN spikes and zero drawdowns above 10 pp on 50-ep checks.
- **Watch-out:** On 400-epoch balanced `BN` images (`ImageNette`), `MMSE-LW` leads early (ep 100 and `L3/L6`), then plateaus from `L9 → L12` to finish `-2.0 pp` behind `SIGReg` (`89.0%` vs. `91.0%` L2) and develops `>3×` pre-LN patch-norm spikes; long-horizon (`10k+`) text remains `[Extrapolated]`.

### [`CC-PR`](losses/cc-pr.md) (Coherence Capital) `[Adapted]` — Cheapest Deterministic `O(D)` Baseline

- **Use when:** You want a deterministic 10-line `O(VBD·min(B, D))` loss (zero SVD, zero random projections), or when projector width `D ≥ 1024` and effective batch `V·B − 1 > D/2` simultaneously (where `MMSE-LW` falls back to dense `O(D³)` Cholesky, especially on consumer GPUs).
- **How it works:** Normalizes embeddings onto the unit sphere above the norm floor and combines cross-view cosine alignment with average squared pairwise cosine between different examples inside logarithms (`-log(max(I_inv, 1e-6)) + 0.5 * mean_v log(M2_v + floor)`). Shipped `floor="exact_b1"` (`1/(B−1)`) reproduces the full uncentered batch-PR regularizer (2nd-order matrix Rényi entropy / FroSSL) up to constants and damps the spread coefficient at small `B` without lowering `p`.
- **Key tested evidence:** At `B = 32` under `LN`, `"exact_b1"` rescued performance over `floor="inv_d"` on [warm text](../benchmarks/experiments/text-ccpr-floor/summary.md) (`+13.7 pp`, `55.9% → 69.5%`) and `ImageNette` (`+60.5 pp`, `24.0% → 84.4%` L2, seed 42). At scratch `LN`, `D = 1024, B = 32`, `exact_b1` reached `64.16%` vs. `60.35%` (`0.01`) and `47.46%` (`inv_d`) ([width/batch scaling](../benchmarks/experiments/text-ccpr-width-batch-scaling/summary.md)).
- **Watch-outs:**
  - **Never lower `p` to calm small-batch noise:** in [small-batch `LN` text diagnostics](../benchmarks/reference/text_diagnostics.csv) (`B = 32, V = 8`, 2 seeds), `5/6` reduced-`p` `exact_b1` runs collapsed to `Proj RankMe ≈ 1.1–1.3` (`M_2·D = D`). Adjust the **floor**, not `p`.
  - **Avoid `BatchNorm` on scratch runs at `D/B = 8` under `floor="inv_d"`** (collapsed at `B = 32, D = 256` and degraded sharply at `B = 128, D = 1024`, seed 42; use `LN` or verify `"exact_b1"`).
  - **Check centered / whitened k-NN:** on `BN` images (`floor=1/D`), raw cosine k-NN lagged `SIGReg` (`82.5%` vs. `88.9%`), **but train-fitted $C_w$ whitening recovered `+6.6 pp` to `89.1%`** without retraining.

### [`Shared Gaussianization`](losses/shared-gaussianization.md) `[Adapted]` — Zero-Sweep Alternative for Balanced From-Scratch Images

- **Use when:** Training an image encoder (`ViT` / CNN) from scratch on balanced images with large batch (`B ≥ 256`), wanting `SIGReg`-grade accuracy with zero `λ` tuning. **Paired head:** `BatchNorm1d + GELU` (for peak accuracy; raw or `center_views=True`), or pass **`center_views=True`** when using `LayerNorm` or unnormalized (`norm="none"`) projector heads.
- **How it works:** L2-normalizes each augmented view (optionally subtracting the shared all-view local batch mean first via `center_views=True`) and averages the views per image without re-normalizing the centroid (length equals `1` iff all views agree), multiplies by an independent $\chi_D$ radius, and applies a 1D Epps–Pulley normality test via an unclamped off-diagonal U-statistic.
- **Key tested evidence:** Matches `SIGReg` (`λ = 0.02`) on 400-epoch `ImageNette` (`90.8%` vs. `91.0%` archived legacy L2; `89.3%` vs. `88.9%` raw k-NN) with near-zero clipping and zero pre-LN patch-norm spikes, and runs cleanly on `Galaxy10` (`79.1%` L2, `76.4%` Macro-F1). In our 400-epoch `ImageNette` (`B = 256`, 2 reused seeds `91, 92`) suite, **`center_views=True`** matches `raw + BN` when paired with `BN` (`90.19%` vs. `90.10%` extended `last4` L2), reaches **`88.93%` (`LN`)** and **`88.08%` (`norm="none"`)**, and leads matched-seed `MMSE-LW (LN)` (`87.91%`) across all 5 readouts (`+1.02` to `+2.19 pp` on `LN`; after trailing at ep 100). Experimental `standardize_views=True` accelerates early epochs (`~+1.5 pp` at ep 100) without a reliable 400-ep gain over `center_views=True` (`#93` inconclusive) and leaves a `~1.0–1.3 pp` gap to hidden `BN`. On `B = 32` scratch text, `center_views=True` prevents collapse (`3.4/3.6% → 35.2/36.1%`), but no `Shared Gaussianization` arm beats untrained `initial` (`37.2%`) or `MMSE-LW LN` (`95.9%`).
- **Watch-outs:** Default `center_views=False` requires `BatchNorm1d` (`−19.2 pp` under `LN`); `center_views=True` uses local-rank batch means (not synced across DDP ranks), remains untested on small-batch vision, long-tail vision, DDP, and long-horizon text, and still trails `MMSE-LW` on text and short-horizon (100-ep) `LN` images. [Check view agreement and rank separately](losses/shared-gaussianization.md#diagnosing-view-disagreement-and-collapse) and keep the U-statistic unclamped.

---

## When Specialized or Tuned Objectives Are Worth It

### Peak Balanced From-Scratch Images → [`SIGReg`](losses/sigreg.md) (LeJEPA, `λ = 0.02`) `[Paper | Tested]`
- **When to switch:** Balanced natural images, high batch (`B ≥ 256`), and you want peak frozen linear (`91.0%`), MLP (`91.6%`), and $C_w$-whitened k-NN (`90.8%`) with zero patch-norm outliers. **Paired head:** `BatchNorm1d + GELU`.
- **Why:** All-order 1D-sliced Gaussian regularization keeps the top-layer spectrum compact (`L12 PR ≈ 35` vs. `92` for `MMSE-LW`), aligning well with coarse object classes; `λ = 0.02` worked out-of-the-box on `ImageNette`.
- **Why not universal:** Scales its penalty by batch size `B` (shifting optimal `λ` across batch sizes and risking zero-norm collapse at small `B`), relies on a `BatchNorm1d` head, and watch integration range across codebases (`[-3, 3]` vs. `[0, 3]` differs by `2×`).

### Long-Tail Images (Tuned) → [`VISReg`](losses/visreg.md) (`λ = 0.6`) `[Paper | Tested]`
- **What it is:** A Euclidean Gaussian-matching objective (Wu et al., `arXiv:2606.02572`) splitting regularization into per-dimension centering, scale restoration, and 1D Sliced 2-Wasserstein shape matching with `stop_grad(σ)` (`scale : shape : center` = `1:1:1` or shape-heavy `0.5:2:0.5`).
- **When to pick it:** Skewed / long-tail image datasets (`Galaxy10`, `ImageNet-LT`, medical/wild imagery) where clustering methods like `DINO` collapse (`5.1%` vs. `35.1%` for `VISReg` on `ImageNet-LT`, `[Paper result]`), and you are willing to tune `λ` and component weights (`80.9%` L2 on `Galaxy10`, unresolved vs. `Spherical log-SIGReg` `80.6%`).
- **Watch-out:** [Every-epoch monitoring](losses/visreg.md#online-probe-history) found temporary online probe drawdowns above 10 pp in 8/8 `VISReg` and 3/4 `SIGReg` runs (all recovered; a 5-epoch rolling median reduced counts to 3/8 and 1/4). Differentiating through the shape denominator reduced the largest drop in a [two-seed pilot](losses/visreg.md#four-crop-ablation); keep `std.detach()` for paper fidelity.

### Long-Tail Images & Long Runs (Zero-`λ`) → [`Spherical log-SWD`](losses/spherical-log-swd.md) (`p = 0.5, f = 0.01`) `[Our formulation | Tested]`
- **What it is:** Projects embeddings onto $\sqrt{D}\,S^{D-1}$ and couples spherical coherence with sorted 1D Wasserstein-2 quantile matching in log space: $-\log\max(I_{\text{inv}},10^{-6}) + \frac pV\sum_v\log(\mathrm{SWD}_v^2 + 0.01)$. Avoids the zero-clamp gradient suppression of `Spherical log-SIGReg`.
- **When to pick it:** Transferred zero-retune from text to `Galaxy10` with **0/4 online drawdowns above 10 pp** across both image datasets, highest observed class-balanced **Macro-F1 (`79.1%`)**, strong raw **k-NN (`73.5%`, tying `MMSE-LW`)**, and `80.4%` L2. On `20k`-step scratch `LN` text, beat `Spherical log-SIGReg` (`40.7%` vs. `22.2%`; extended grid `45.8%` vs. `22.3%`, though step-0 reached `47.5%` — always check training-free controls).
- **Watch-out:** Validate `p` on the actual readout; on balanced images, raw cosine k-NN (`86.6%`) trails `Spherical log-SIGReg` (`88.2%`) and `SIGReg` (`88.9%`).

### Spherical Characteristic-Function Alternative → [`Spherical log-SIGReg`](losses/spherical-log-sigreg.md) (`p = 0.5, f = 0.01`) `[Our formulation | Tested]`
- **What it is:** Same spherical log-ratio skeleton as `Spherical log-SWD`, replacing `SWD²` with an off-diagonal 1D Epps–Pulley characteristic-function test (`EP_unb`, clamped $\ge 0$ per view) on $\sqrt{D}\,S^{D-1}$. Closely related to **SPHERE-JEPA / SUSReg** (`arXiv:2605.26900`) and **PolarReg** (`arXiv:2611.31216`), differing via log-ratio coupling rather than additive `λ`.
- **When to pick it:** Prefer over `Spherical log-SWD` for **raw cosine k-NN on balanced images** (`88.2%` vs. `86.6%` on `ImageNette`), while matching on `Galaxy10` (`80.6%` L2, `0/4` online drawdowns > 10 pp). Long scratch text favored `Spherical log-SWD` across grids; compare `p = 0.25` vs. `0.50` on short scratch `BN` text.

### Whitened / Spectral k-NN Readouts → [`Log-Det SNR`](losses/logdet-snr.md) (Wilks' $\Lambda$ + Cluster LW) `[Our formulation | Tested]`
- **When to switch:** When your downstream pipeline allows fitting a cheap unsupervised feature transform (z-scoring or 2-crop augmentation-noise whitening $C_w$) on frozen training embeddings.
- **Why:** Unlike bounded `MMSE-LW`, `Log-Det SNR` rewards high-SNR directions logarithmically. On `ImageNette`, train-fitted $C_w$ whitening lifted k-NN by **`+5.3 pp`** (`83.1% → 88.4%`), overtaking `MMSE-LW` (`86.8%`). Completed `Galaxy10` cleanly (`79.8%` L2, `75.0%` $C_w$ k-NN) and matched `MMSE-LW` on 1D time-series UCR and frequency regression (`5.8 / 5.7 Hz`), though real-only pretraining concentrated projector variance on an OOD sine diagnostic (see [diagnostics](diagnostics.md#projector-concentration-behind-a-healthy-backbone)). Watch higher gradient clipping (`11–12%` on images, `100%` under our time-series clip threshold) and `>3×` pre-LN patch outliers on `ImageNette`.

### Deterministic Higher-Order Spread (`BN`, `B ≤ 256`) → [`Angular Log-MMD`](losses/angular-log-mmd.md) (`t = 2/3`) `[Our formulation | Tested]`
- **When to switch:** Deterministic, slice-free higher-order angular uniformity on `BatchNorm` at `B ≤ 256` (`70.1%` warm `BN B=128` text; `87.7%` L2 / `86.7%` raw k-NN on `ImageNette BN`, stronger raw k-NN than `CC-PR`, `Log-Det SNR`, and `MMSE-LW`, though `-3.3 pp` L2 behind `SIGReg`). Uses the Wang & Isola (`2020`) Gaussian kernel (`t = 2/3`) with exact closed-form `${}_0F_1` uniform baseline subtraction (`log_eps = 0.01`). Avoid under `LN` on text or mixed 1D time series.

### Clean Negatives & Instance Retrieval → [`InfoNCE` / `SimCLR`](losses/infonce.md) `[Paper / Adapted | Tested]`
- **When to switch:** Clean known negatives, instance-level retrieval, or mean-pooled rare events on time series (or `SigLIP` when paired multimodal supervision is available).
- **Key tested evidence:** On 10-class `ImageNette` (`BN, B = 256`), `InfoNCE` trailed `SIGReg` and `Shared Gaussianization` by `~2.6–2.9 pp` L2 (`88.2%`), consistent with false-negative collisions on small class counts. On 1D time series (`LN, D = 64`), `InfoNCE` sat in the top UCR group (`~91%`), led **mean-pooled** rare-spike detection (`68` Macro-F1), and beat `MMSE-LW` on trend slope, while clearly trailing `MMSE-LW` and `Log-Det SNR` on in-range frequency regression (`8.5 / 8.4 Hz` vs. `5.8 / 4.6 Hz`).
