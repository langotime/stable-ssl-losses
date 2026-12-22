# Your SSL Loss Can Change the Answer to Your Research Question

*Practical anti-collapse defaults for fast research experiments across images, text, and event streams*

> **Before concluding that your research idea failed, check whether your SSL objective changed what the encoder was learning.**

I got tired of tuning self-supervised loss weights every time I changed the modality, batch size, normalization layer, or dataset while iterating fast on cross-modal Platonic reasoning.

In fast research, the real danger isn't leaving 1 percentage point of SoTA on the table. It is that a misbehaving anti-collapse term silently flips which **idea** looks better. A loss that worked cleanly when tuning a pretrained text encoder collapsed when training an encoder from scratch; swapping `BatchNorm` for `LayerNorm` cost over 15 points of retrieval; an event-stream model retrieved augmented views 99.9% of the time while losing a compositional factor that an untrained transformer preserved.

This guide is what I wish I had when I started: **untuned starting configurations so the loss stops confounding fast experiments, concrete failure modes that can invalidate a conclusion, and cheap diagnostics to catch them early.**

*(This is not a frontier pretraining leaderboard. If you are pretraining at ImageNet-1K/22K or billion-parameter scale, start from published large-scale recipes such as `LeJEPA` or `DINOv2` and use this guide as a debugging checklist.)*

---

## Scope: What Was Tested (and What Was Not)

> [!IMPORTANT]
> **Experimental regime:** All first-hand numbers below come from small- and medium-scale research benchmarks designed for rapid iteration — not frontier-scale pretraining.
>
> - **Images:** `ViT-S/8` trained from scratch on `128×128` `ImageNette` (10 classes, ~9.5k train) and imbalanced `Galaxy10 DECaLS` (~14k train), `B = 256`, `V = 4` crops, 400 epochs.
> - **Text:** Pretrained `BERT-base` (warm-start) and a 12-layer 384d `BERT-small` (from scratch) on ~20k domain-specific, synthetic paraphrased descriptions of time series, `B = 32–128`, `V = 8` views, up to `10k–20k` steps.
> - **Events:** 6-layer transformer trained on discrete, procedurally generated multi-observer event sequences (`V = 6`, up to 5k steps).
> - **Downstream decoding:** Text-only soft-prefix inversion on frozen `Qwen3-4B-Base` comparing `LoRA` vs. orthogonal `OFTv2` adapters.
> - **Uncertainty:** Treat small gaps (under ~2 pp) as unresolved; focus on large structural effects (collapses, normalization drops, and ±10 pp swings).
> - **Not tested here:** `ImageNet-1K/22K`, `ImageNet-LT` pretraining, billion-parameter LLM pretraining, multi-node DDP, or continuous raw-waveform loss tournaments.
> - **Zero paired neural training:** All cross-modal text encoders and decoders trained with **zero** cross-modal pairs; downstream alignment fits a linear map (`Procrustes` or `Ridge`) on ~300–782 paired examples with separate validation/test splits.
> - **"Zero-sweep"** means running a fixed objective configuration without tuning loss weights for the new experiment. View construction, architecture, normalization, optimizer recipe, and readout still matter.

**Tags used throughout:**
- **Provenance:** `[Paper]` original published loss · `[Adapted]` published loss with our disclosed changes · `[Our formulation]` our combination of established mathematical components · `[Experimental]` controller/ablation.
- **Evidence:** `[Tested]` · `[Extrapolated]` *(not directly benchmarked here)* · `[Paper result]` *(reported by original authors)*.

---

## 1. Three Questions Every SSL Run Must Answer Separately

Across modalities, three engineering problems regularly decouple and move in opposite directions:

1. **Did the loss prevent representation collapse?** *(Rank and variance stay healthy — necessary, never sufficient.)*
2. **Did the encoder preserve the information your task needs?** *(High view-agreement can coexist with erasing minority or compositional factors.)*
3. **Can your downstream readout actually extract that information?** *(Linear probes, raw cosine k-NN, whitened k-NN, cross-modal Procrustes, and generative decoders can rank the exact same encoders in opposite orders.)*

---

## 2. Quick-Start Decision Guide (General → Specialized)

> **Prerequisite:** Everything below assumes you have semantic-preserving augmentations/views. If augmentations distort your target signal *(common in video, world models, medical/raw time series, or fine-grained spatial tasks)*, skip multi-view invariance and start with masked/future latent prediction (**`I-JEPA`**, **`V-JEPA`**, **`LeWorldModel`**) or **`MAE`**. *(If you have clean known negatives for instance retrieval, start with **`InfoNCE`** / **`SimCLR`**.)*

### TL;DR: Zero-Sweep Defaults
- **One safe default across norms, warm-starts, and small batches (`D ≤ 512`):** start with **`MMSE-LW`**.
- **Wide projector (`D ≥ 1024`), unknown domain, or cheapest deterministic baseline:** start with **`CC-PR`**.
- **Balanced images from scratch (`BatchNorm`, large batch) with zero `λ` tuning:** start with **`Shared Gaussianization`** *(or tune **`SIGReg`** for peak accuracy; switch to **`Spherical log-SWD`** / **`VISReg`** on long-tail images)*.

### Decision Tree

![SSL Anti-Collapse Loss Decision Tree](assets/ssl_loss_decision_tree.png)

*[Editable vector SVG](assets/ssl_loss_decision_tree.svg) · [Generator script](scripts/build_decision_tree.py)*

### Capability Matrix

**Legend:** `✅` strong / reliable · `~` works with caveat (see footnotes/cards) · `❌` avoid / known failure · `?` not tested here

| Loss *(general → specialized)* | Zero-Sweep | `BN` | `LN` | `B ≤ 32` | `D ≥ 1024` | Pretrained Text | Scratch Text | Balanced Images | Long-Tail Images | `10k+` Steps | Raw k-NN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MMSE-LW`** | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | `~` | `?` | `?` | `~` |
| **`CC-PR`** | ✅ | `~`† | ✅ | `~`† | ✅ | ✅ | ✅ | `~` | `~` | ✅ | ❌* |
| **`Log-Det SNR`** | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | `~` | `?` | `?` | ❌* |
| **`Spherical log-SWD`** | `~`‡ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `~` | ✅ | ✅ | `~` |
| **`Spherical log-SIGReg`** | `~`‡ | ✅ | `~` | ✅ | ✅ | ✅ | `~` | `~` | ✅ | ✅ | ✅ |
| **`Shared Gaussianization`** | ✅ | `~` | ❌ | ❌ | ✅ | ❌ | ❌ | ✅ | `?` | `?` | ✅ |
| **`SIGReg`** | ❌ | ✅ | ❌ | ❌ | ✅ | `~` | `~` | ✅ | `~` | `~` | ✅ |
| **`VISReg`** | ❌ | `~`§ | `~` | `~` | ✅ | `~` | `~` | `~`§ | ✅§ | `~` | `~` |

*\* **Raw k-NN:** `CC-PR` and `Log-Det SNR` lag on raw image cosine k-NN, but train-fitted z-scoring / whitening recovers `+5.3` to `+6.6 pp` without retraining.  
† **`CC-PR` + `BN`:** Strong on warm-start `BN` and large-batch images, but collapses on small-batch (`B = 32`) from-scratch `BN` (use `LN` there). Small-batch column tested at `B = 32, D = 256`.  
‡ **Spherical log-losses:** No additive `λ`, but exponent `p` shifts between warm-start (`0.5`) and from-scratch (`0.25`).  
§ **`VISReg`:** Top peak linear accuracy on long-tail images, but 3 of 8 image runs had severe temporary mid-training accuracy dips.*

---

## 3. Part I — Zero-Sweep Defaults (Stop Letting the Loss Confound Experiments)

### Why Three Loss Families Exist

Every multi-view SSL objective pulls augmented views together while blocking two collapse shortcuts: **shrinking vector norms toward zero** and **collapsing directions into a low-rank subspace**. All anti-collapse objectives differ on one core choice — **what they do with vector length (`‖z‖`) and feature scales**:

1. **Covariance SNR** (`MMSE-LW`, `Log-Det SNR`) — optimizes the ratio of between-example signal to within-view noise, leaving feature scales free.
2. **Spherical** (`CC-PR`, `Spherical log-SWD`, `Spherical log-SIGReg`) — divides out vector length (`‖u‖ = 1`) before the loss, then spreads directions with zero radial gradient.
3. **Gaussian Matching** (`Shared Gaussianization`, `SIGReg`, `VISReg`) — actively pulls *both* length and direction toward an isotropic standard Gaussian cloud $\mathcal{N}(0, I)$.

In high dimensions, $\mathcal{N}(0, I)$ and a sphere have nearly the same static shape; the practical difference is **radial gradients during training**. Pulling on vector length stabilizes from-scratch `BatchNorm` image encoders, but fights `LayerNorm` and pretrained representations.

![Three Families of Anti-Collapse SSL Objectives](assets/ssl_three_geometries.png)

*[Editable vector SVG](assets/ssl_three_geometries.svg) · [Generator script](scripts/build_three_geometries.py)*

---

### Card 1: `MMSE-LW` `[Our formulation]` — Default for Text, Warm-Starts, `LayerNorm`, & Small Batches

- **Use when:** Tokenized text, adapting pretrained encoders (`warm-start`), `LayerNorm` projectors, small batches (`B ≤ 32`), or any setup where you frequently switch architecture/normalization and want zero balance-weight tuning.
- **How it works:** Estimates two batch covariances — variation *across views of the same example* (augmentation noise) versus variation *across different examples* (signal) — and minimizes the average noise-to-total-variance fraction across embedding dimensions. Because each direction's contribution is bounded in `(0, 1]`, easy high-SNR directions saturate naturally instead of dominating gradients, and no manual trade-off weight `λ` is needed. To survive small batches where sample count is near or below projector width, we apply object-clustered Ledoit–Wolf shrinkage to the within-view covariance only.
- **Why it helps fast iteration:**
  - **Nearly normalization-agnostic:** On warm-start `BERT-base`, `BN` (`39.27%`) and `LN` (`39.36%`) produced almost identical cross-modal retrieval (`+0.08 pp` gap), whereas fixed `SIGReg` dropped `-15.61 pp` under `LN` with `100%` gradient clipping *(disclosed caveat: `SIGReg` anchored views to 2 global views while `MMSE-LW` pooled all 8 views uniformly)*.
  - **Zero clipping across all 6 `MMSE-LW` text runs** (`0.01%` on images).
  - **Survives small-batch singularity:** At `B = 32, V = 8, D = 256`, unshrunk covariance collapses to a dead constant (`3.17%`); cluster shrinkage brings it to `16.37%` (ahead of `CC-PR 1/(B−1)` at `14.06%`). Note that at this extreme ratio shrinkage approaches `1.0`, effectively acting as isotropic-noise SNR.
- **Knobs & constraints:** Keep projector width **`D ≤ 512`** (`O(D³)` `fp64` Cholesky cost: `~4.5 ms/step` on text/event shapes, **`~39 ms/step`** on image batches `B=256, V=4` on H100).
- **Watch-outs:** On 400-epoch balanced images (`ImageNette`), `MMSE-LW` leads early (ep 100: `86.8%` vs. `84.3%` `SIGReg`) and at early layers (`L3/L6`), then plateaus at `L9→L12`, finishing `-2.00 pp` behind `SIGReg` on linear probe (`89.02%` vs. `91.02%`) and `-3.52 pp` on raw k-NN (`85.35%` vs. `88.87%`). Finalized readout forensics confirmed neither MLP/patch probes (`-0.11 pp` DiD) nor val-selected spectral filters (`-0.50 pp` DiD) close this gap, and pre-LayerNorm residual extraction exposed `>3×` patch-norm outlier spikes in `MMSE-LW` (absent in `SIGReg`/`Shared Gaussianization`/`CC-PR`). Long-horizon (`10k+`) text and generative decoding remain `[Extrapolated]`.
- **Evidence:** `[Tested]` across warm/scratch text, events, and ImageNette.

<details>
<summary>Math & Literature Provenance (Pillai's Trace + Object-Clustered Shrinkage)</summary>

- **Classical ancestor:** Algebraically $\mathcal{L}_{\text{MMSE}} = \frac{1}{D}\operatorname{tr}((\tilde{\Sigma}_W + S_B)^{-1}\tilde{\Sigma}_W) = 1 - \frac{1}{D}\operatorname{tr}((\tilde{\Sigma}_W + S_B)^{-1}S_B)$, which is one minus normalized **Pillai's trace** (Pillai 1955, classical MANOVA). Using generalized within/between eigenvalues as a neural loss also appears in **DeepLDA** (Dorfer, Kelz & Widmer, ICLR 2016) and connects to W-MSE (`arXiv:2007.06346`) and CorInfoMax (`arXiv:2209.07999`).
- **Our synthesis:** Treating each object + its $V$ views as one statistical cluster for Ledoit–Wolf (2004) shrinkage on $\Sigma_W$ only ($S_B$ never shrunk; $\alpha_{\text{LW}}$ detached; $\mu_w = \operatorname{tr}(\Sigma_W)/D$ kept differentiable; $O(BV^2D)$ Gram computation; `fp64` Cholesky retry ladder).
- **Symmetry:** The unshrunk zero-jitter idealization is $\mathrm{GL}(D)$-invariant; adding isotropic shrinkage $\mu_w I$ breaks full $\mathrm{GL}(D)$ while keeping global scale equivariance and $O(D)$ invariance (`global_rad_frac = 0`, `per_sample_rad_frac > 0`).
- **Two rank boundaries:** $\operatorname{rank}(\Sigma_W) \le B(V-1)$, $\operatorname{rank}(S_B) \le B-1$ (more views never raise between-object rank), and $\operatorname{rank}(\Sigma_{T,\text{raw}}) \le BV-1$ (when $BV-1 \le D$, generic zero-jitter unshrunk MMSE becomes the constant $1 - (B-1)/D$).
</details>

---

### Card 2: `CC-PR` (Coherence Capital) `[Adapted]` — Cheapest Cross-Domain Fallback & Wide Projectors

- **Use when:** You want one dead-simple, deterministic 10-line loss across an unknown domain, a very wide projector (`D ≥ 1024` where `O(D³)` matrix solves are slow), long-horizon from-scratch `LayerNorm` text (`10k` steps), or generative soft-prefix decoding.
- **How it works:** Normalizes embeddings onto the unit sphere and combines cross-view cosine alignment with average squared pairwise cosine between different examples inside logarithms (`-log(alignment) + 0.5 * log(pairwise_spread + floor)`). Log-coupling makes the trade-off scale-invariant (`p = 0.5` acts like an elasticity rather than a unit-dependent `λ`). Because small batches make pairwise spread noisy near isotropy, adding a batch-aware floor (~`1/(B−1)` or `1/B`) stops the loss from chasing batch noise while keeping full anti-collapse pressure if representations start collapsing.
- **Why it helps fast iteration:**
  - **Deterministic, zero SVD, zero random projections:** `O(VBD·min(B, D))`.
  - **Strongest 10k-step scratch text (`LN`)** (`13.64%` vs. `12.44–12.71%` tuned `SIGReg`/`VISReg`) and **directly verified for soft-prefix generative decoding** (`44.64%` Macro-F1, beating tuned `SIGReg` by `+3.82 pp` and `bge-large` by `+7.39 pp`).
  - **Batch-aware floor rescues small-batch `LN`:** Changing `1/D` to `1/B` lifted warm-start `LN B=32` by **`+22.50 pp`** (`14.06% → 36.56%`).
- **Watch-outs:**
  - **Never lower `p` to calm small-batch noise** — lowering `p` disables anti-collapse and triggers total rank-1 collapse (`5.1%`). Raise the **floor**, not `p`.
  - **Avoid `BatchNorm` on scratch small-batch `B=32`** (it collapses directionally; switch to `LayerNorm`).
  - **2nd-order only → check raw k-NN:** On images, `CC-PR` lags `SIGReg` on raw cosine k-NN (`82.47%` vs. `88.87%`), **but train-fitted z-scoring + $C_w$ whitening recovers `+6.64 pp` to `89.11%`** (closing most of the gap without retraining!).
- **Evidence:** `[Tested]` on text & events; images tested with `1/D` & `0.01` floors (`1/(B−1)` on images and wide-`D` images are `[Extrapolated]`).

<details>
<summary>Math & Literature Provenance (Sharpe 2026 + FroSSL / Rényi-2 Connection)</summary>

- **Original & connection:** Adapted from Sharpe (Dec 2026, non-peer-reviewed manuscript, [The Platonic Manifold](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf)) to multi-view SSL using self-excluded spherical positive coherence $I_{\text{inv}}$ and unbiased $M_2 = \frac{1}{B(B-1)}\sum_{i\neq j}\langle u_i, u_j\rangle^2$.
- **Algebraic link to FroSSL:** Adding the diagonal terms of the Gram matrix gives $M_2 + \frac{1}{B-1} = \frac{B}{B-1}\|\hat{C}\|_F^2$, so at `f = 1/(B-1)` the regularizer equals $-\log\widehat{\mathrm{PR}}_{\text{batch}} + \text{const}$ (2nd-order matrix Rényi entropy, **FroSSL** lineage, Skean et al., `arXiv:2310.02903`).
- **Heuristic floors tested:** `1/B` led warm `LN B=32` (`+22.5 pp`), `1/√(BD)` led scratch `LN` (`D/B ≤ 8`) and warm `BN`, while `max(1/D, 2/√(BD) − 1/D)` was the safest drop-in upgrade (worst-case `-0.16 pp` across 16 non-collapsed cells). Note that `1/(B-1)` trailed `1/D` slightly on scratch `LN B=32` (`14.06%` vs. `14.96%`) despite cutting gradient clipping from `100%` to `38.5%`.
</details>

---

### Card 3: `Shared Gaussianization` `[Adapted]` — Zero-Sweep Default for From-Scratch Images

- **Use when:** Training an image encoder (`ViT` / CNN) from scratch on balanced images with high batch size (`B ≥ 256`) and `BatchNorm`, and you want `SIGReg`-grade performance without tuning `λ`.
- **How it works:** L2-normalize each augmented view and average the views of each image. If views agree, the averaged vector keeps unit length; if they disagree, it shrinks. Multiplying each averaged vector by an independent random Gaussian radius and running a single 1D-sliced normality test enforces **both** view alignment (no shrinkage) and all-order angular spread at once — zero balance weight.
- **Why it helps fast iteration:**
  - **Practically matches `SIGReg` (`λ=0.02`) on 400-epoch `ImageNette` with zero `λ`:** `90.75%` vs. `91.02%` frozen L2 (`-0.27 pp`, 95% CI `[-0.80, +0.27]`), `90.88%` vs. `90.55%` SGD, `89.27%` vs. `88.87%` raw k-NN, and `91.18%` MLP probe.
  - **Fast and scales linearly in width `D`:** `~1.6–3.6 ms/step`, `0.06%` clipping, zero patch-norm outlier spikes (`0 / 3,925` images `>3×`).
- **Watch-outs:** **Do not use as a text or small-batch default.** In our multi-view implementation, it dropped to `24.67%` (`BN`) / `17.66%` (`LN`) on warm text and suffered full backbone collapse on small-batch scratch text (`RankMe = 6.0`) — even with `0%` negative batches. Consistent with a failure mode analyzed in Zhao et al. (`arXiv:2610.10299`), where view-specific nuisance can satisfy the Gaussian test more cheaply than semantic alignment. Also keep the U-statistic **unclamped** (negative finite-sample batch estimates are unbiased and valid; `20.5%` on events caused no instability).
- **Evidence:** `[Tested]` on ImageNette, warm/scratch text, and events.

<details>
<summary>Math & Literature Provenance (Zhao et al., arXiv:2610.10299)</summary>

- **Original paper:** Zhao, Chen, Zhang, Zou & Che (Oct 2026), *Shared Gaussianization*, `arXiv:2610.10299` (two-view construction, random $\chi_D$ radius on unit view centroid $\bar{u}_b$, unclamped off-diagonal U-statistic, and nuisance-preference analysis).
- **Our adaptation:** Extended to $V > 2$ views with symmetric trapezoidal Epps–Pulley quadrature on $[-3, 3]$ (`17` knots, `M=1024`, `batch_scale=1.0`, `fp64` internal, isolated RNGs). Note: the off-diagonal estimator is unbiased for this discretized quadrature objective under independence, rather than literally matching Zhao et al.'s Monte Carlo frequency sampling. Complexity: $O(VBD + BDM + BMK)$.
</details>

---

## 4. Part II — When Tuning or Specialized Objectives Are Worth It

### Peak Balanced From-Scratch Images → **`SIGReg` (LeJEPA, `λ = 0.02`)** `[Paper | Tested]`
- **When to switch:** Balanced natural images, `BatchNorm`, high batch (`B ≥ 256`), and you care about peak frozen linear (`91.02%`), MLP (`91.63%`), and $C_w$-whitened k-NN (`90.82%` val-selected / `91.08%` hindsight-best) with zero patch-norm outliers.
- **Why:** All-order 1D-sliced Gaussian regularization keeps the top-layer spectrum compact (`L12 PR ≈ 35` vs. `92` for `MMSE-LW`), aligning well with coarse object classes; `λ = 0.02` worked out-of-the-box on `ImageNette`.
- **Why not universal:** Scales its penalty by batch size `B` (shifting optimal `λ` across batch sizes and risking zero-norm collapse at small `B`), degrades `-15.6 pp` under `LayerNorm` on warm text (`100%` clipping), and watch integration range across codebases (`[-3, 3]` vs. `[0, 3]` differs by a factor of `2×`!).

### `VISReg` (`λ = 0.6`) — Tuned Gaussian Matching for Long-Tail Images `[Paper | Tested]`
- **What it is:** A Euclidean Gaussian-matching objective (Wu et al., `arXiv:2606.02572`) that splits regularization into three explicit terms — per-dimension centering, variance restoration (preventing vanishing gradients near zero), and 1D Sliced 2-Wasserstein shape matching with `stop_grad(σ)` (`scale : shape : center` = `1:1:1` or shape-heavy `0.5:2:0.5`).
- **When to pick it:** Skewed / long-tail image datasets (`Galaxy10`, `ImageNet-LT`, medical/wild imagery) where clustering methods like `DINO` collapse (`5.1%` vs. `35.1%` for `VISReg` on `ImageNet-LT`, `[Paper result]`), and you want peak linear probe accuracy (`80.92%` on `Galaxy10`, single-seed `82.58%`) and are willing to tune `λ` and component weights.
- **Watch-out:** **3 of 8 `VISReg` runs across `ImageNette` and `Galaxy10` suffered severe temporary mid-training online accuracy dips** (e.g., `71.5% → 9.9% → 86.3%`), and warm-start text showed wide seed spread (`35.1–41.5%`). If you want crash-free long-tail stability without tuning `λ`, use **`Spherical log-SWD`** below.

### `Spherical log-SWD` (`p = 0.5, f = 0.01`) — Zero-`λ` Stability for Long-Tail Images & Long Runs `[Our formulation | Tested]`
- **What it is:** Projects embeddings onto the rescaled unit sphere $\sqrt{D}\,S^{D-1}$ (zero radial gradient) and couples spherical view agreement with 1D Sliced 2-Wasserstein distance (`SWD²` — matching sorted 1D projections to $\mathcal{N}(0, 1)$ quantiles) in log space: $-\log I_{\text{inv}} + p\log(\mathrm{SWD}^2 + 0.01)$. Because `SWD²` is always strictly positive on finite batches, it **never hits a zero-clamp floor**.
- **When to pick it:**
  - **Long-tail images without tuning `λ`:** Transferred zero-retune from text to `Galaxy10` with **0/16 crashes across all image runs**, leading class-balanced **Macro-F1 (`79.11%`)** and **k-NN (`73.51%`)** (matching `VISReg` linear top-1 within CI at `80.36%`). *(Note: `MMSE-LW` is not yet tested on long-tail images.)*
  - **Long-horizon training (`10k–20k` steps):** Tight seed stability on `10k` warm-start `BN` text (`38.6%` vs. `CC-PR BN` `37.5%` and high-variance `VISReg` `35.1–41.5%`), and **beat `Spherical log-SIGReg` by `+4.2–4.7 pp` on `20k` scratch `LN` text**.
- **Watch-out:** Optimal exponent `p` flips on from-scratch `BatchNorm` text (`p = 0.5` for images & warm-start vs. `p = 0.25` for scratch `BN`); on balanced images, raw cosine k-NN (`86.57%`) trails `Spherical log-SIGReg` (`88.20%`) and `SIGReg` (`88.87%`).

### `Spherical log-SIGReg` (`p = 0.5, f = 0.01`) — Spherical Characteristic-Function Alternative `[Our formulation | Tested]`
- **What it is:** Same spherical log-ratio skeleton as `Spherical log-SWD`, but replaces sorted 1D quantile matching (`SWD²`) with an unbiased off-diagonal 1D **Epps–Pulley characteristic-function test** (`EP_unb`, clamped $\ge 0$ per view) on $\sqrt{D}\,S^{D-1}$. Closely related to **SPHERE-JEPA / SUSReg** (`arXiv:2605.26900`) and **PolarReg** (`arXiv:2611.31216`), differing via log-ratio coupling rather than additive `λ`.
- **How it differs from `Spherical log-SWD` (when to pick which):**
  - **Prefer `Spherical log-SIGReg`** when you care about **raw cosine k-NN on images** (`88.20%` vs. `86.57%` on `ImageNette`; `80.55%` L2 & `73.25%` k-NN on `Galaxy10`, `0` crashes) or `10k` warm-start `BN` stability (`38.5%`).
  - **Prefer `Spherical log-SWD`** on **long from-scratch `LayerNorm` runs** (`20k` steps), where `EP_unb` hits its per-view zero clamp (`34–58%` of views late in training) and weakens spread pressure (`-4.2` to `-4.7 pp` behind `Spherical log-SWD`).
- **Watch-out:** Same initialization sensitivity for `p`: lowering `p` from `0.5 → 0.25` lifts scratch `BN` text (`8.6% → 14.3%`) while hurting warm-start `BN` by `-4.0 pp`.

### Whitened / Spectral k-NN Readouts → **`Log-Det SNR` (Wilks' $\Lambda$ + Cluster LW)** `[Our formulation | Tested]`
- **When to switch:** When your downstream pipeline allows fitting a cheap unsupervised feature transform (z-scoring or 2-crop augmentation-noise whitening $C_w$) on frozen training embeddings.
- **Why:** Unlike bounded `MMSE-LW`, `Log-Det SNR` continues rewarding high-SNR directions logarithmically (edging `MMSE-LW` on warm `BN` text `39.99%` vs. `39.27%`). On images, its raw k-NN looked poor (`83.11%`), **yet train-fitted $C_w$ / PCA whitening lifted it by `+5.30 pp` to `88.41%`**, flipping it cleanly ahead of `MMSE-LW` (`86.80%`). Watch gradient clipping (`11.2%` on images) and `>3×` pre-LN patch outliers.

### Deterministic Higher-Order Spread (Moderate `BN` Batch `B ≤ 256`) → **`Angular Log-MMD` (`t = 2/3`)** `[Our formulation | Tested]`
- **When to switch:** You want deterministic, slice-free higher-order angular uniformity on `BatchNorm` at `B ≤ 256` (`38.64%` warm `BN B=128`, `35.76%` warm `BN B=32`, `99.15%` Event core F1). Uses the Wang & Isola (`2020`) Gaussian kernel with `t = 2/3` and exact closed-form uniform baseline subtraction (`log_eps = 0.01`). Avoid under `LayerNorm` (`-5.5` to `-11 pp` vs. `CC-PR LN`).

### Outside Multi-View Invariance (No Clean Augmentations or Clean Negatives Available)
- **Augmentations distort target semantics** *(common in video, world models, medical/raw time series, or fine-grained spatial tasks)*: Use **masked/future latent prediction (`I-JEPA`, `V-JEPA`, `LeWorldModel` [`arXiv:2603.19312`])** or **masked reconstruction (`MAE`)** instead of multi-view invariance. `[Paper | Extrapolated]`
- **Clean negatives available / instance-level retrieval:** Use **contrastive `InfoNCE` / `SimCLR`** (or pairwise sigmoid **`SigLIP`** when paired multimodal supervision is available). In our text benchmark, external pretrained `bge-large` led on instance-level retrieval (`56.2%` vs. `53.5%` `MMSE-LW`) while `MMSE-LW` edged it on canonical cross-modal retrieval (`39.4%` vs. `38.4%`, noting warm-start BERT and a small linear alignment map).

### Bonus Practical Note: Downstream Generative Decoding (`LoRA` vs. Orthogonal `OFTv2`) `[Tested]`
If your downstream pipeline decodes text from frozen SSL embeddings via a soft-prefix LLM adapter, **keep additive `LoRA` (`r=16`) as your default** over parameter-matched orthogonal rotations (`OFTv2`, `b=64`, Qiu et al. 2025):
- `OFTv2` gave **no task-quality gain** (`-0.6 pp` unseen-register, `-1.2 pp` cross-format leaning negative; adding output rescaling hurt `-2.9` to `-3.6 pp`), triggered Exact-Cayley fallbacks at higher LR (`1.55×` slower), and incurred worse general-language forgetting (`WikiText-103` PPL `55.7` vs. `18.9` at dev-selected `lr = 5e-4`).
- **Exception:** At **matched low LR (`5e-5`)**, `OFTv2` consistently preserved general-English NLL better than `LoRA` (`ΔNLL +0.102` vs. `+0.138`, 3/3 seeds) and preserved final post-RMSNorm geometry cleanly (`CKA 0.979` vs. `0.963`). Note also that nearest-neighbor retrieval still slightly outperformed both generative decoders.

---

## 5. Six Silent Failures That Can Invalidate an Experiment (and How to Catch Them)

1. **Eight views of one example are still one example (small-batch covariance degeneracy):** If `B = 32` distinct objects with `V = 8` crops enter a `D = 256` projector, an unshrunk covariance loss literally hits a constant and stops learning (`3.2%`) without throwing a single `NaN`. *Check:* compare `B × V` and `B` against `D`; use shrinkage (`MMSE-LW`), spherical `CC-PR`, or shrink `D`.
2. **A healthy projector can send conflicting gradients back into the encoder (`BN` vs. `LN`):** Under `LayerNorm`, `SIGReg` variants looked fine on projector metrics yet sent updates that locally *worsened* view agreement at backbone Layer 12 (costing `8–15.6 pp`). *Check:* always verify `BN` vs. `LN` explicitly, or log top-layer invariance gradient cosines.
3. **High effective rank (`RankMe`) and `99.9%` view retrieval can still hide semantic damage:** On 400-ep images, `MMSE-LW` hit `RankMe = 246/256` while trailing `SIGReg` (`64/256`) by `2 pp`. On 5k Event streams, `MMSE-LW` hit `99.93%` view retrieval while final-layer rare-factor F1 fell from `99.0%` (`random_init`) to `42.3%` — even though **Layer 2 still kept `95.3%` aggregate compositional F1**! *Check:* always log `random_init`, classical controls, and intermediate layers (`L2/L6`, `L3/L6/L9/L12`).
4. **Raw evaluation metrics can misrank healthy encoders:**
   - **Same-register lexical trap:** Untrained `BERT-small` scored **`27.4%`** on same-style text retrieval — beating healthy trained encoders (`18–20%`) and tricking naive dev selection into picking rank-1 collapsed checkpoints. Always validate cross-style/cross-register or gate dev selection by rank.
   - **k-NN & attention-sink traps:** Train-fitted z-scoring / 2-crop $C_w$ whitening lifted `CC-PR` image k-NN by **`+6.64 pp`** (`82.5% → 89.1%`) and `Log-Det SNR` by **`+5.30 pp`** (`83.1% → 88.4%`) without retraining. On two tested pre-RMSNorm causal `Qwen3` models, token-0 attention sinks took `94%–99.9%` of energy; dropping token 0 gained `+14.9–27.6 pp` over raw mean, and per-channel z-scoring of plain mean added another `+3.5–8.2 pp` while staying safe post-RMSNorm.
5. **Post-LayerNorm hides residual-stream outlier spikes:** On frozen `ViT-S/8`, `MMSE-LW` and `Log-Det SNR` developed `>3×` patch-norm spikes at `L9–L12` (`4–206 / 3,925` images vs. `0` in `SIGReg`/`Shared Gaussianization`/`CC-PR`), yet reading post-LayerNorm (`norm=True`) compressed all ratios near `1.0` and reversed the sign. The exact same masking appeared in LLM adapter diagnostics (`OFTv2` vs. `LoRA` middle-layer vs. post-RMSNorm `L36`). *Check:* inspect pre-normalization residual streams when debugging token/patch anomalies.
6. **Scale-invariant losses still drift in effective step size:** Even with zero radial gradient, angular step size scales inversely with squared norm under SGD (in our image runs, projector norms drifted `5.5×` across arms — a `33×` idealized factor). And an open-loop replay of another seed's recorded weight trajectory captured `93–95%` of a closed-loop gradient-ratio controller's gain (`+0.18 pp` from live feedback), suggesting weight schedules matter more than live per-batch control.

---

## 6. Minimal Diagnostic Checklist (Investigation Prompts, Not Rigid Cutoffs)

Before trusting a new SSL run, log:
1. **`random_init` + simple classical baseline** on the *actual* downstream task and readout.
2. **Intermediate layers** (`L3/L6/L9/L12` or `L2/L4/L6`) — not just the final layer.
3. **Effective rank (`RankMe` / centered `PR`) + projector norm `‖z‖`** (treat sudden collapse OR near-`D` saturation as a prompt to inspect downstream metrics).
4. **Train-fitted feature standardization (`z-score` / $C_w$ whitening)** alongside raw cosine k-NN.
5. **Loss-specific health telemetry:** `alpha_lw` & Cholesky retries (for covariance losses), per-view EP zero-clamp rate (for `Spherical log-SIGReg`), radial gradient fraction (when testing Euclidean/hybrid losses), and pre-LN patch/token norm max-to-median ratios.

---

## 7. Alternatives We Tested, Where They Struggled, and What Remains Unresolved

### 7.1 Tested Here & Replaced

| Objective / Variant | Reference | Where It Struggled (1–2 Sentences) |
| :--- | :--- | :--- |
| **Full Wristband (our 5-image impl.)** `[Adapted]` | Parakhin et al. (2026), [arXiv:2605.08749](https://arxiv.org/abs/2605.08749) | In our 5-image radial+angular re-implementation (with added radial W2 and diagonal KL), radial gradients took `99.2%–99.9%` of gradient norm, collapsing log-coupled scratch text below random-init and trailing our angular-only adaptation by `3.9–35.7 pp`. *(Specific to our re-implementation; does not refute the original paper's own recipe.)* |
| **Euclidean `log-SIGReg`** `[Our formulation]` | [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) + [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf) | Unnormalized radial gradients under log-coupling trailed spherical `log-SIGReg` by `-16.8` to `-18.2 pp` on warm-start text and collapsed directionally under `LayerNorm` and small `p ≤ 0.15`. |
| **Fixed-Scale `SIGReg` (`B_ref=128`)** `[Adapted]` | Debiased variant of [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) | Removed `16×` batch-size instability via fixed reference scaling and U-statistics, but did not restore competitive accuracy and still required tuning `λ`. |
| **Mixed Spherical-Invariance + Euclidean-`SIGReg`** `[Our formulation]` | Hybrid of $S^{D-1}$ alignment + [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) | Retained additive `λ` sensitivity without matching pure spherical log-coupled or covariance-SNR losses. *(The reverse mix — Euclidean MSE invariance + spherical spread — has a trivial zero-norm collapse path.)* |
| **Unshrunk `MMSE`** *(sanity check)* `[Classical]` | Pillai (1955); W-MSE / CorInfoMax ([arXiv:2007.06346](https://arxiv.org/abs/2007.06346), [arXiv:2209.07999](https://arxiv.org/abs/2209.07999)) | Collapses to a constant with near-zero learning signal whenever `B·V − 1 ≤ D` (`3.2%` vs. `16.4%` with cluster shrinkage) — demonstrates why shrinkage is mandatory in small-batch regimes. |
| **Default-Floor (`1/D`) & Reduced-`p` `CC-PR`** `[Adapted]` | [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf) | `1/D` over-regularizes when `B < D` (`-22.5 pp` on warm `LN B=32`), while lowering `p` removes anti-collapse protection and triggers rank-1 collapse (`5.1%`). Replaced by batch-aware floors. |
| **Closed-Loop `Gradient-Ratio Controller`** `[Experimental]` | Online EMA tangential-ratio controller | Replaying another seed's recorded weight trajectory reproduced `93%–95%` of the gain (`+0.18 pp` from live feedback), and matching projector ratios did not fix `LayerNorm` backbone conflict. *(Hand-designed parametric decay schedules remain future work.)* |
| **Hybrid `JEPA + MLM` Reconstruction** `[Experimental]` | Latent JEPA + MLM ([arXiv:1810.04805](https://arxiv.org/abs/1810.04805)) | Auxiliary token reconstruction pulled embeddings back toward surface wording, hurting cross-register generative decoding relative to pure zero-MLM Text-JEPA. |
| **Same-Batch Counterfactual Twin Sampling** `[Experimental]` | Hard minimal-pair batch co-location | Reversed sign by initialization, hurt held-out axes, and overfit in-register wording (`-14` to `-15 pp` cross-register drop); attribute-balanced diverse singletons matched or beat twins cleanly. |

### 7.2 Not Benchmarked Head-to-Head Here

- **Nash-MTL / MGDA** ([arXiv:2202.01017](https://arxiv.org/abs/2202.01017), [arXiv:1810.04650](https://arxiv.org/abs/1810.04650)) — late in SSL, alignment and spread gradients become nearly orthogonal, widening the Pareto-stationary weight corridor so local gradient geometry stops selecting a specific operating point.
- **MMCR / Centered Spherical MMCR** ([arXiv:2303.03307](https://arxiv.org/abs/2303.03307), [arXiv:2406.09366](https://arxiv.org/abs/2406.09366), [arXiv:2611.22158](https://arxiv.org/abs/2611.22158)) — relies on GPU SVD (slower and numerically trickier near repeated singular values than Cholesky) and hits a simplex false-negative regime when `B ≤ D + 1`.
- **SADL / SACReg** ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596), [arXiv:2609.35288](https://arxiv.org/abs/2609.35288)) — directly target backbone collapse behind `BatchNorm` projectors, at the cost of extra tuning weights and backbone covariance overhead.
- **DINO / DINOv2** ([arXiv:2104.14294](https://arxiv.org/abs/2104.14294), [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)) — strong large-scale vision standard, but relies on EMA/Sinkhorn/temperature schedules and is reported to collapse on severe long-tail data (`ImageNet-LT` in [arXiv:2606.02572](https://arxiv.org/abs/2606.02572)).
- **VICReg & Barlow Twins** ([arXiv:2105.04906](https://arxiv.org/abs/2105.04906), [arXiv:2103.03230](https://arxiv.org/abs/2103.03230)) — classic `O(BD²)` 2nd-order baselines with multiple sensitive loss weights; we did not run matched comparisons against them here.

---

## 8. Drop-In PyTorch Implementations

Every loss in this guide is implemented in [`losses/`](losses/) with **PyTorch as the only dependency** and a single unified contract: pass `views` of shape `(V, B, D)` (`V` augmented views, `B` examples, `D` projector width without final normalization) and get back a `float32` scalar loss (AMP autocast is disabled internally where needed):

```python
import torch
from losses import MMSELWLoss, build_loss

views = torch.randn(4, 128, 256, requires_grad=True)  # (V, B, D)

# Use directly or swap any loss by name in 1 line:
criterion = MMSELWLoss()                              # or build_loss("cc_pr", floor="exact_b1")
loss, metrics = criterion(views, return_metrics=True) # metrics: alpha_lw, chol_retry_count, etc.
loss.backward()
```

| Loss | Module & Class | Provenance | Precision | Official / Upstream Reference Repo |
| :--- | :--- | :--- | :---: | :--- |
| **`MMSE-LW`** | [`losses/covariance_snr.py`](losses/covariance_snr.py) · `MMSELWLoss` | `[Our formulation]` | `fp64` | Classical MANOVA Pillai's trace + cluster LW *(no single upstream repo)* |
| **`Log-Det SNR`** | [`losses/covariance_snr.py`](losses/covariance_snr.py) · `LogDetSNRLoss` | `[Our formulation]` | `fp64` | Classical Wilks' $\Lambda$ + cluster LW *(no single upstream repo)* |
| **`CC-PR`** | [`losses/spherical.py`](losses/spherical.py) · `CCPRLoss` | `[Adapted]` | `fp32` | [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf); FroSSL link: [OFSkean/frossl](https://github.com/OFSkean/frossl) |
| **`Spherical log-SWD`** | [`losses/spherical.py`](losses/spherical.py) · `SphericalLogSWDLoss` | `[Our formulation]` | `fp32` | Uses 1D SWD from [altoslabs/visreg](https://github.com/altoslabs/visreg) |
| **`Spherical log-SIGReg`** | [`losses/spherical.py`](losses/spherical.py) · `SphericalLogSIGRegLoss` | `[Our formulation]` | `fp32` | Uses Epps–Pulley CF test from [galilai-group/lejepa](https://github.com/galilai-group/lejepa) |
| **`Angular Log-MMD`** | [`losses/spherical.py`](losses/spherical.py) · `AngularLogMMDLoss` | `[Our formulation]` | `fp64` | Wang & Isola kernel (`t=2/3`): [SsnL/align_uniform](https://github.com/SsnL/align_uniform) |
| **`Shared Gaussianization`** | [`losses/gaussian.py`](losses/gaussian.py) · `SharedGaussianizationLoss` | `[Adapted]` | `fp64` | Paper: [arXiv:2610.10299](https://arxiv.org/abs/2610.10299) *(no official repo published yet)* |
| **`SIGReg`** | [`losses/gaussian.py`](losses/gaussian.py) · `SIGRegLoss` | `[Paper]` | `fp32` | Official: [galilai-group/lejepa](https://github.com/galilai-group/lejepa) · [stable-pretraining](https://github.com/galilai-group/stable-pretraining) |
| **`VISReg`** | [`losses/gaussian.py`](losses/gaussian.py) · `VISRegLoss` | `[Paper]` | `fp32` | Official: [altoslabs/visreg](https://github.com/altoslabs/visreg) |
| **`InfoNCE` / `SimCLR`** | [`losses/contrastive.py`](losses/contrastive.py) · `InfoNCELoss` | `[Paper]` | `fp32` | Official: [google-research/simclr](https://github.com/google-research/simclr) |

### What We Changed vs. Original Formulations (and How It Removed Hyperparameters)

`SIGRegLoss`, `VISRegLoss`, and `InfoNCELoss` are faithful paper implementations included as baselines (links above). For the seven `[Adapted]` and `[Our formulation]` objectives, every change was made for one reason: **removing loss-weight sweeps and batch-size / normalization fragility**:

| Loss | Starting Point | What We Changed / Added | Why & Which Hyperparameters Disappeared |
| :--- | :--- | :--- | :--- |
| **`MMSE-LW`** | Classical Pillai's trace (`DeepLDA`, `W-MSE`, `CorInfoMax`) & additive covariance losses (`VICReg` / `Barlow Twins`) | Single bounded noise-to-total ratio `(1/D) tr((Σ̃_W + S_B)⁻¹ Σ̃_W)` + **analytical object-clustered Ledoit–Wolf shrinkage** on `Σ_W` only (detached `α_LW`, differentiable `μ_w`, `fp64` Cholesky retry floor). | **Removed `λ` and manual ridge `ε`.** Putting signal and view-noise in one dimensionless ratio eliminates balance weights; analytical cluster shrinkage adapts automatically when `B·V ≤ D` (`3.2% → 16.4%` at `B=32`) and stays scale-equivariant across `BN` and `LN`. |
| **`Log-Det SNR`** | Classical Wilks' $\Lambda$ / `CorInfoMax` (additive weights + fixed log-det jitter) | Single scale-invariant log-ratio `-(1/D) log(det(Σ̃_W + S_B) / det(Σ̃_W))` via `fp64` Cholesky diagonals + same analytical cluster LW shrinkage on `Σ_W`. | **Removed `λ` and manual jitter `ε`.** Keeps zero tunable weights while continuing to reward high-SNR directions logarithmically (pairs well with feature whitening for k-NN). |
| **`CC-PR`** | Sharpe (2026) single-batch coherence with fixed `1/D` floor (related to `FroSSL`) | Adapted to multi-view SSL with self-excluded `I_inv` and unbiased `M_2` in **log-ratio form** (`p = 0.5`); replaced fixed `1/D` with a **batch-aware floor** (`1/(B−1)` exact batch-PR / FroSSL form, or `1/min(B,D)` / `1/√(BD)`). | **Removed unit-dependent `λ` and per-batch-size retuning.** Log-coupling makes the trade-off scale-invariant; setting the floor analytically from `(B, D)` stops small-batch `O(1/B)` noise chasing (`+22.5 pp` at warm `LN B=32`) without lowering `p` (which causes rank-1 collapse). |
| **`Spherical log-SWD`** | Official `VISReg` (`λ`, `scale`, `shape`, `center` weights in Euclidean space) | Projected embeddings onto `√D · S^{D−1}` (zero radial gradient) and coupled 1D `SWD²` with spherical `I_inv` in **log space** (`-log(I_inv) + p · log(SWD² + 0.01)`). | **Removed `λ`, `scale_weight`, and `center_weight` (4 weights → fixed `p = 0.5`).** Sphere projection blocks zero-norm collapse and `LN` radial conflict automatically; transferred from text to `ImageNette` and `Galaxy10` with zero retuning and 0/16 crashes *(caveat: `p = 0.25` helps scratch `BN` text)*. |
| **`Spherical log-SIGReg`** | Official `SIGReg` (Euclidean MSE + `B`-scaled plug-in Epps–Pulley + additive `λ`) | Projected onto `√D · S^{D−1}`, replaced `B`-scaled plug-in EP with an **unbiased off-diagonal U-statistic** (dropping the `B` multiplier), and coupled in **log space** (`p = 0.5, log_eps = 0.01`). | **Removed `λ` and batch-size `B`-scaling drift.** Debiasing and dropping the `B` factor stabilizes across batch sizes, while sphere projection eliminates `LN` radial conflict *(caveat: per-view zero-clamping lags `SWD` on 20k `LN` scratch runs)*. |
| **`Angular Log-MMD`** | Parakhin et al. (2026) full Wristband (`λ_rad`, `λ_mom`, MC calibration) & Wang–Isola (`t = 2`, additive weight) | **Dropped the radial branch** (which took `99.2–99.9%` of gradient norm in our 5-image impl.), kept the Wang–Isola kernel at `t = 2/3` with **exact closed-form `_0F_1` uniform baseline** in `fp64`, coupled in **log space**. | **Removed `λ`, `λ_rad`, `λ_mom`, slice count `M`, and MC calibration.** Eliminated radial takeover (`+3.9` to `+35.7 pp` over our full variant) and yields a deterministic, slice-free higher-order loss for `BN` batches (`B ≤ 256`). |
| **`Shared Gaussianization`** | Zhao et al. (2026) 2-view Shared Gaussianization (MC frequency sampling) | Extended to **arbitrary `V ≥ 2` views**, using deterministic symmetric trapezoidal quadrature on `[-3, 3]` (`17` knots, `fp64`), **unclamped** off-diagonal U-statistic, `batch_scale = 1.0`, and isolated RNG streams. | **Zero `λ` by construction + removed frequency-sampling tuning.** Centroid norm shrinkage couples alignment and spread inside one normality test; keeping the U-stat unclamped preserves unbiasedness and matches tuned `SIGReg` (`λ = 0.02`) on `ImageNette` untuned. |

Run the included CPU verification suite (shapes, `bf16` autocast safety, scale invariance, zero radial gradients, and small-batch singularity rescue):

```bash
pip install -e .
pytest tests/
```

---

*Using an AI research or coding agent? Load the companion **[Agent Technical Playbook](AGENT_PROMPT.md)** for exact equations, per-loss precision rules, numerical stability tricks, and diagnostic guardrails.*
