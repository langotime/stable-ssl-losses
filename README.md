# Your SSL Loss Can Change the Answer to Your Research Question

*Practical anti-collapse defaults for fast research experiments across images, text, and time series*

> **Before concluding that your research idea failed, check whether your SSL objective changed what the encoder was learning.**

I got tired of tuning self-supervised loss weights every time I changed the modality, batch size, normalization layer, or dataset while iterating fast on cross-modal Platonic reasoning.

**Absolute vs. relative goals:**
- **Large-scale SoTA pretraining** optimizes **absolute** downstream scores — every last 1–2 percentage points matters, and tuning a task-specific loss is worth the sweep budget.
- **Fast research iteration** optimizes **relative ranking** — you need reliable comparisons across architectures, data mixtures, views, and hypotheses. Leaving 2–3 pp on the table is fine because you can always reclaim it later by specializing the loss once the design is settled. What actually breaks research is an anti-collapse term that silently flips which **idea** looks better.

In our [warm text comparison](benchmarks/experiments/text-paramfree-sweep/summary.md), replacing BatchNorm with LayerNorm cost half-range SIGReg over 23 points of retrieval. For MMSE-LW the difference was under one point. On images, whitening changed some k-NN scores by over six points.

This guide is what I wish I had when I started: **untuned starting configurations so the loss stops confounding fast experiments, concrete failure modes that can invalidate a conclusion, and cheap diagnostics to catch them early.**

> [!NOTE]
> **Current scope, open artifacts & community extensions:** This release covers **single-GPU (`1× GPU`) setups** and a **limited set of models, datasets, and tasks** — it is not a frontier pretraining leaderboard. If you are pretraining across multiple GPUs/nodes or at `ImageNet-1K/22K` / billion-parameter scale, start from published large-scale recipes such as `LeJEPA` or `DINOv2` and use this guide as a debugging checklist. Published vision and text checkpoints, embedding banks, and our synthetic text dataset are openly hosted on Hugging Face for CPU-only replay without PyTorch — see [Section 9](#9-open-artifacts-reproducibility-and-verification). We welcome **contributions and extensions of this research** (new models, datasets, tasks, modalities, or multi-GPU/DDP studies), as well as **donations of token credits and GPU time** to run more experiments — see [Section 10](#10-contributing-extensions-and-compute-support).

---

## Scope: What Was Tested (and What Was Not)

> [!IMPORTANT]
> **Experimental regime:** All first-hand numbers below come from **single-GPU (`1× GPU`)** small- and medium-scale research benchmarks across a limited set of models, datasets, and tasks designed for rapid iteration — not multi-GPU/distributed or frontier-scale pretraining.
>
> - **Images:** `ViT-S/8` trained from scratch on `128×128` `ImageNette` and imbalanced `Galaxy10 DECaLS` (`B = 256`, `V = 4` crops, 400 epochs, `BatchNorm` across 10 losses on `ImageNette` and 8 non-contrastive losses on `Galaxy10`), plus `ImageNette` `LayerNorm` (`B = 256`, 2 seeds) and small-batch (`B = 32`, `B·V − 1 < D`, 200 ep, seed 42) stress tests.
> - **Text:** Our synthetic time-series–description benchmark (20,000 training groups, six captions per group each prompted in a different style, plus four supplemental pools). We trained `BERT-base` from pretrained weights and a 12-layer `BERT-small` from scratch, evaluating technical-description to frozen `MantisV2` `Recall@10` via a fitted ridge map ([run table](benchmarks/reference/text_runs.csv), [extended-grid sensitivity](benchmarks/reference/text_sensitivity.csv)).
> - **Time Series:** `ViT-XS` (`LayerNorm` projector `D = 64`, `B = 256`, `V = 3` masked views, 512-sample 1D waveforms, 5,000 updates across all 10 losses × 3 pretraining regimes × 2 seeds + 12 anchor controls = 72 runs; see [1D time-series benchmark](benchmarks/README.md#1d-time-series-benchmark)). Evaluated on 12 official UCR classification datasets, in-range sine-frequency regression, rare-spike detection, and 64-step forecasting.
> - **Uncertainty:** [Paired intervals](benchmarks/text/results.md) describe query variation conditional on the fitted maps, encoders and gallery. Check individual seeds and the validation grid before interpreting a difference.
> - **Not tested here:** Multi-GPU / multi-node DDP (including `all_gather` loss statistics and `SyncBatchNorm`), `ImageNet-1K/22K`, `ImageNet-LT` pretraining, billion-parameter LLM pretraining, `BatchNorm` or small-batch (`B ≤ 32`) time-series sweeps, or final test-split predictive/autoregressive JEPA rankings.
> - **Zero paired neural training.** Each text-benchmark ridge map uses 2,000 fit pairs, 1,024 validation pairs, zero calibration pairs and 1,024 separate test pairs.
> - **"Zero-sweep"** means running a fixed objective configuration without tuning loss weights for the new experiment. View construction, architecture, normalization, optimizer recipe, and readout still matter.

> - **Normalization convention:** `BN` and `LN` refer to the **hidden layers** of the MLP projector (`BatchNorm1d` vs. `LayerNorm`); the final linear output of the projector is unnormalized.
> - **Reference:** See [`docs/glossary.md`](docs/glossary.md) for metric definitions (`RankMe`, `PR_c`, `C_w` whitening, `last4`, `tan_r`, `S_inv`, etc.).

**Tags used throughout:**
- **Provenance:** `[Paper]` original published loss · `[Adapted]` published loss with our disclosed changes · `[Our formulation]` our combination of established mathematical components · `[Classical]` pre-SSL statistical baseline · `[Experimental]` ablation.
- **Evidence:** `[Tested]` · `[Extrapolated]` *(not directly benchmarked here)* · `[Paper result]` *(reported by original authors)*.

---

## 1. Three Questions Every SSL Run Must Answer Separately

Across modalities, three engineering problems regularly decouple and move in opposite directions:

1. **Did the loss prevent representation collapse?** *(Rank and variance stay healthy — necessary, never sufficient.)*
2. **Did the encoder preserve the information your task needs?** *(High view-agreement can coexist with erasing minority or fine-grained factors.)*
3. **Can your downstream readout actually extract that information?** *(Linear probes, raw cosine k-NN, whitened k-NN, and cross-modal Procrustes/Ridge maps can rank the exact same encoders in opposite orders.)*

### Choosing a training projector

Compute the SSL loss on the projector output and keep the encoder features available for evaluation. **Choose the head using the downstream performance of the features you will deploy.**

- **One starting default + two switches.** `[Extrapolated]` (calibrated `[Tested]` at warm-start `BERT-base` `d=768, H=2048, D=256, B=128, V=8`, and 2-seed from-scratch `ViT-S/8` `ImageNette` `MMSE-LW` where passing `n_hidden=2` at `H=2048, D=192` `BN+GELU` added `+1.15 pp` on `H` linear probe over `n_hidden=1` and matched `2048→2048→256 BN+ReLU`): treat the projector as a shock absorber between the encoder `H` and the loss input `Z` — start with `d → max(2048, 2*d) → D_out` (`D_out ≤ min(256, d // 2)`, hidden `BatchNorm1d + GELU` for covariance/Gaussianizer losses or `norm="none"` for internally-normalized spherical losses, raw linear final output, deploy `H`). Only two physical switches change this default: (1) if `BatchNorm1d` inside the head conflicts with your setup (`[Extrapolated]` systems guidance: small per-GPU batch, gradient accumulation, grouped/imbalanced batches, no `SyncBatchNorm`, or strict `train == eval` on `Z`), use **`MMSE-LW` with `norm="none"`** rather than pairing `SIGReg` with `LayerNorm`; (2) under covariance losses, if you need rigid unwhitened `H` angles (unwhitened Procrustes / higher `EncRM`), set `preserve_encoder_geometry=True` (`wide_linear`). Use [`losses.design_projector`](losses/projector_design.py) to build the starting head directly.
- **Vary one dimension at a time.** `[Paper result]` [Garrido et al., Table S5](https://arxiv.org/pdf/2206.02574#page=26) found that widening VICReg's hidden layers helped even at a fixed 256-dimensional output. [LeNEPA, Table 5](https://arxiv.org/pdf/2607.00958#page=7) found a benefit from adding a head to time-series models, with no further gain from increasing its capacity.
- **Select the readout separately.** `[Paper result]` [Bordes et al., Fig. 6](https://arxiv.org/pdf/2206.13378#page=9) found that changing how positive pairs were chosen could reverse the ranking of encoder and projector features. Both models trained with a projector.

See the [projector guide](docs/projectors.md) for loss-specific defaults, the programmatic label-free [`losses.design_projector`](losses/projector_design.py) constructor, evidence on width and depth, and checks for a collapsing encoder behind a healthy head. The [projector theory chapter](docs/projector-theory.md) gives the conditions for removing a head, a sharp width and stability bound, the fixed-covariance MMSE optimum, closed-loop constructor laws ([`ConstructorLaws.lean`](lean/StableSSL/Projectors/ConstructorLaws.lean)), and checks of the gradient through the head for every loss.

---

## 2. Quick-Start Decision Guide (General → Specialized)

> **Prerequisite:** Everything below assumes you have semantic-preserving augmentations/views. When augmentations distort target semantics *(forecasting, video, world models, or waveforms whose views drop the target signal)*, skip multi-view invariance and start with masked/future latent prediction (**`I-JEPA`**, **`V-JEPA`**, **`LeWorldModel`**, or shifted-pair predictive JEPA) or **`MAE`** `[Extrapolated]` — in our 1D time-series benchmark, fixed final-layer probes on all 60 masked multi-view encoders failed to beat last-value persistence on 64-step forecasting `[Tested]` *(caveat: heavy-tailed test queries)*. *(If you have clean known negatives for instance retrieval, start with **`InfoNCE`** / **`SimCLR`**.)*

### TL;DR: Zero-Sweep Defaults
- **One safe default across norms, warm-starts, small batches, Vision `LN`, and time-series classification / in-range frequency regression (`D ≤ 512`; time-series benchmark tested at `D = 64`, wider `[Extrapolated]`):** start with **`MMSE-LW`**.
- **Wide projector (`D ≥ 1024`), unknown domain, or cheapest deterministic baseline:** start with **`CC-PR`** (`floor="exact_b1"`).
- **Balanced images from scratch (`BatchNorm`, large batch) with zero `λ` tuning:** start with **`Shared Gaussianization`** *(or tune **`SIGReg`** for peak accuracy; switch to **`Spherical log-SWD`** / **`VISReg`** on long-tail images)*.
- **Classification vs. retrieval (`[Tested]`):** The same starting defaults work for **both** — no need for separate classification vs. retrieval loss families. Route by **training regime (`BN`/`LN`, batch size), class skew, and semantic granularity**, and **test train-mean centering first** before cosine retrieval *(on long-tail `Galaxy10` $C_w$ class `mAP@10`, prefer `MMSE-LW` / `Log-Det SNR` over `Spherical log-SWD`, `+1.6 pp`; [243-bank CPU study](benchmarks/task-vs-modality.md))*.

### Decision Tree

![SSL Anti-Collapse Loss Decision Tree](assets/ssl_loss_decision_tree.png)

*[Editable vector SVG](assets/ssl_loss_decision_tree.svg) · [Generator script](scripts/build_decision_tree.py)*

### Capability Matrix *(Nine Non-Contrastive Losses)*

**Legend:** `✅` strong / reliable · `~` works with caveat (see footnotes/cards) · `❌` avoid / known failure · `?` no valid run here *(for the contrastive baseline, see [`InfoNCE`](docs/losses/infonce.md) in Section 4)*

#### Part A: Training & Architecture Constraints

| Loss *(general → specialized)* | Zero-Sweep | `BN` | `LN` | `B ≤ 32` | `D ≥ 1024` (cost)‖ | `10k+` Text‡ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [**`MMSE-LW`**](docs/losses/mmse-lw.md) | ✅ | ✅ | ✅ | ✅ | ❌ | `?` |
| [**`CC-PR`**](docs/losses/cc-pr.md) | `~`¶ | `~`† | ✅† | `~`† | ✅ | `?` |
| [**`Log-Det SNR`**](docs/losses/logdet-snr.md) | ✅ | ✅ | ✅ | ✅ | ❌ | `?` |
| [**`Spherical log-SWD`**](docs/losses/spherical-log-swd.md) | `~`‡ | ✅ | `~`‡ | ✅ | ✅ | `~`‡ |
| [**`Spherical log-SIGReg`**](docs/losses/spherical-log-sigreg.md) | `~`‡ | ✅ | `~` | `~`‡ | ✅ | ❌‡ |
| [**`Shared Gaussianization`**](docs/losses/shared-gaussianization.md) | ✅ | `~` | ❌◊ | ❌ | ✅ | `?` |
| [**`SIGReg`**](docs/losses/sigreg.md) | ❌ | ✅ | ❌ | ❌ | ✅ | `?` |
| [**`VISReg`**](docs/losses/visreg.md) | ❌ | `~`§ | `~`§ | `~`§ | ✅ | `?` |
| [**`Angular Log-MMD`**](docs/losses/angular-log-mmd.md) | `~` | ✅ | ❌ | `~` | `~`‖ | `?` |

#### Part B: Text & Images — Classification vs. Retrieval (`[Tested]`)

Across trained arms in our [243-bank CPU study](benchmarks/task-vs-modality.md), major failure modes replicate across classification and retrieval in both modalities; within-regime rank agreement is moderate on `ImageNette BN` ($\rho = 0.68$–$0.76$), weaker on `Galaxy10` ($\rho = 0.45$–$0.62$ inside a narrow `1.6 pp` linear band), and mixed for unimodal text factor retrieval. The largest readout discrepancy on balanced `BN` images is **raw uncentered cosine retrieval** (rightmost column).

| Loss *(general → specialized)* | Text Clf *(Warm / Scratch)* | Text Retr *(Warm / Scratch)* | Balanced Img Clf (`BN`) | Balanced Img Retr ($C_w$) | Long-Tail Img Clf (`BN`) | Long-Tail Img Retr ($C_w$) | Raw Cosine *(Bal. Img `BN`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [**`MMSE-LW`**](docs/losses/mmse-lw.md) | ✅ / ✅ | ✅ / ✅ | `~` | `~` | ✅ | ✅ | `~`* |
| [**`CC-PR`**](docs/losses/cc-pr.md) | ✅ / `~`† | ✅ / `~`† | `~` | `~` | `~` | `~` | ❌* |
| [**`Log-Det SNR`**](docs/losses/logdet-snr.md) | ✅ / ✅ | ✅ / ✅ | `~` | `~` | ✅ | ✅ | ❌* |
| [**`Spherical log-SWD`**](docs/losses/spherical-log-swd.md) | ✅ / `~`‡ | ✅ / `~`‡ | `~` | `~` | ✅ | `~`‡ | `~` |
| [**`Spherical log-SIGReg`**](docs/losses/spherical-log-sigreg.md) | ✅ / `~`‡ | ✅ / `~`‡ | `~` | `~` | ✅ | ✅ | ✅ |
| [**`Shared Gaussianization`**](docs/losses/shared-gaussianization.md) | ❌ / ❌ | ❌ / ❌ | ✅ | ✅ | `~` | `~` | ✅ |
| [**`SIGReg`**](docs/losses/sigreg.md) | `~` / ❌ | `~` / ❌ | ✅ | ✅ | `~`§ | `~`§ | ✅ |
| [**`VISReg`**](docs/losses/visreg.md) | `~` / `?` | `~` / `?` | `~`§ | `~`§ | ✅§ | ✅§ | `~`§ |
| [**`Angular Log-MMD`**](docs/losses/angular-log-mmd.md) | ✅ / ✅ | ✅ / ✅ | `~` | `~` | `?` | `?` | `~` |

**How Part B is measured** ([full tables & 95% CIs](benchmarks/task-vs-modality.md)):
- **Text Clf / Retr:** 5-axis discrete factor linear probe (`Exact-5` & accuracy) vs. `Text → MantisV2` extended `R@10` + paraphrase $C_w$ `R@1` *(on unimodal single-axis factor $C_w$ `mAP@10`, untrained controls `58.3%–58.6%` match or beat `172/175` trained text banks; scratch `MMSE-LW` & `Log-Det SNR` rest on 1 `LN B=32` seed, scratch `SIGReg` rests on 1 historical half-range `LN B=32` run that trailed step-0, and `Angular Log-MMD` text `✅` applies to `BN` only)*.
- **Images Clf / Retr:** `last4` wide-`C` linear classification (accuracy / Macro-F1) vs. 2-crop $C_w$-whitened class `mAP@10` under `BN B=256`. Under **`LN` images (`ImageNette B=256/32`)**, **`MMSE-LW`** leads both classification and retrieval.
- **Fine-grained instance crops (separate diagnostic):** On `ImageNette` train-split crop-to-crop retrieval, high-rank `MMSE-LW` leads (`80.3%` $C_w$ `R@1`, `+13.9 pp` over `SIGReg`), whereas on `Galaxy10` train-split crops spherical losses (`CC-PR 0.01`, `Spherical log-SIGReg`/`SWD`) lead `MMSE-LW` (`+6.0 pp` for `SWD`).

#### Part C: 1D Time Series (`LN`, `D = 64`)◊

| Loss *(general → specialized)* | Time-Series Classification (UCR) | Time-Series Regression (In-Range Freq) |
| :--- | :---: | :---: |
| [**`MMSE-LW`**](docs/losses/mmse-lw.md) | ✅ | ✅ |
| [**`CC-PR`**](docs/losses/cc-pr.md) | ✅ | `~` |
| [**`Log-Det SNR`**](docs/losses/logdet-snr.md) | ✅◊ | ✅◊ |
| [**`Spherical log-SWD`**](docs/losses/spherical-log-swd.md) | `~` | `~` |
| [**`Spherical log-SIGReg`**](docs/losses/spherical-log-sigreg.md) | `~` | `~` |
| [**`Shared Gaussianization`**](docs/losses/shared-gaussianization.md) | `~`◊ | `~` |
| [**`SIGReg`**](docs/losses/sigreg.md) | `~` | ✅ |
| [**`VISReg`**](docs/losses/visreg.md) | `~` | ✅ |
| [**`Angular Log-MMD`**](docs/losses/angular-log-mmd.md) | `~`◊ | `~` |

- *\* **Raw Cosine (Balanced Img `BN`):** Scoped to `ImageNette BN`, where `CC-PR` (`64.8%–66.0%`) and `Log-Det SNR` (`71.2%`) lag on raw `mAP@10` largely due to mean offset: train-mean centering alone recovers `78%–87%` of their own $C_w$ `mAP@10` whitening gain (`+9.62 pp` on `CC-PR inv_d`, `+5.28 pp` on `Log-Det SNR`), and full z-scoring / $C_w$ delivers total raw-to-$C_w$ k-NN gains of `+5.3` to `+6.6 pp` without retraining. `MMSE-LW`'s `~` is specific to balanced `BN` images; it leads raw k-NN under Vision `LN` and ties `Spherical log-SWD` on `Galaxy10` (where centering accounts for `27%–50%` of `Log-Det SNR`/`CC-PR`'s whitening gain and `Log-Det SNR` ranks 3rd on raw `mAP@10`).*
- *† **`CC-PR` (`BN`/`LN` & floor):** Strong on warm-start `BN`, warm/scratch `LN` (with batch-aware floor `"exact_b1"`), and large-batch `BN` images, but failed on scratch `BN` text at `D/B = 8` (`B = 32, D = 256` and `B = 128, D = 1024`, seed 42) under `floor="inv_d"`; use `LN` or verify `"exact_b1"` there. On `ImageNette LN B=256`, `CC-PR exact_b1` trails `SIGReg` on linear/class `mAP@10` (`82.1%`/`61.6%` vs. `83.7%`/`67.0%`) while beating `SIGReg` on crops (`51.7%` vs. `43.8%`). Small-batch Vision `LN` was tested on one seed (`B = 32, D = 256`).*
- *¶ **`CC-PR` Zero-Sweep:** Fixed `p = 0.5` needs no `λ` sweep; shipped `"exact_b1"` (`1/(B−1)`) is the default across small-batch and wide `LN` regimes (`+13.7 pp` over `inv_d` on warm `LN B=32` text and `+60.5 pp` on Vision `LN B=32`, seed 42), though `const_tan_bd` and fixed `0.01` slightly edged it in individual scratch text cells (see [`docs/losses/cc-pr.md`](docs/losses/cc-pr.md)).*
- *‡ **Spherical log-losses** need no additive `λ`. Start with `p = 0.5` on images, warm text, and `20k` scratch `LN`; validate `0.25` vs. `0.50` on short scratch `BN` text. In `20k`-step scratch `LN` text, `Spherical log-SWD` beat `Spherical log-SIGReg` in all `9/9` recipes (where `log-SIGReg` degraded toward chance on hard twin mixtures), yet both trailed training-free controls (`TF-IDF` and step-0) on factor classification and $C_w$-whitened paraphrase `R@1`, and only `4/36` paired extended-grid 95% intervals lay above controls — always benchmark against training-free controls. On `Galaxy10` $C_w$ class `mAP@10`, `Spherical log-SWD` (`55.1%`) trails `MMSE-LW` (`56.7%`) and `Log-Det SNR` (`56.8%`) by `~1.6–1.7 pp` while leading stability and crop `R@1`.*
- *§ **`VISReg` & `SIGReg`:** `VISReg` peaks strongly on `Balanced Img` (`1:1:1`: `91.0%` L2 / `82.9%` $C_w$ `mAP@10` / `79.5%` raw `mAP@10`, whereas `4:1` gets `74.8%` raw) and `Long-Tail Img` (`4:1`: `80.7%` L2 / `56.8%` $C_w$ `mAP@10`), with [every-epoch monitoring showing temporary online probe drawdowns of 14–70 pp in all eight runs](docs/losses/visreg.md#online-probe-history). Text runs cover warm `BN` only (`LN` reflects 1D time series; scratch text was not run). `SIGReg` is competitive on `Galaxy10` (`80.6%` L2 / `56.6%` $C_w$ `mAP@10`) but stays `~` due to `2/2` raw online drawdowns (`33–54 pp`) and lower `[Paper result]` `ImageNet-LT` accuracy (`32.0%` vs. `VISReg` `35.1%`).*
- *‖ **`D ≥ 1024 (cost)`:** Reflects $O(D)$ scaling; empirical quality at `D = 1024` was tested on text `CC-PR` (`D ≥ 1024` images are `[Extrapolated]`). `Angular Log-MMD` is linear in $D$ for $B \le 256$, but quadratic $O(V B^2 D)$ in batch size.*
- *◊ **Time-Series (classification & regression):** From our 72-run 1D time-series benchmark (`ViT-XS`, `LN`, `D = 64`, 2 seeds; `BN`, `B ≤ 32`, and `D > 64` remain open; see [`benchmarks/README.md`](benchmarks/README.md#1d-time-series-benchmark)). On mixed UCR classification, `Log-Det SNR`, `InfoNCE`, `MMSE-LW`, and `CC-PR` form the top group (~90–91%, order unresolved on two seeds), and synthetic+real mixing lifted `MMSE-LW` and `Log-Det SNR` by `+3–4 pp` while hurting `Angular Log-MMD` at both seeds (no `BN` arm was run). On in-range frequency regression, `MMSE-LW` and `Log-Det SNR` lead (~5–6 Hz MAE vs. `~8.5 Hz` for `InfoNCE` and `~14 Hz` for `random_init`), though `MMSE-LW` trailed on trend slope, high-frequency extrapolation, and heavy noise. Rankings are conditional on a shared optimizer and clip threshold; see per-loss pages for full tables and Silent Failure #7 for `Log-Det SNR` projector concentration.*

---

## 3. Part I — Zero-Sweep Defaults (Stop Letting the Loss Confound Experiments)

### Why Three Loss Families Exist

Every multi-view SSL objective pulls augmented views together while blocking two collapse shortcuts: **shrinking vector norms toward zero** and **collapsing directions into a low-rank subspace**. All anti-collapse objectives differ on one core choice — **what they do with vector length (`‖z‖`) and feature scales**:

1. **Covariance SNR** (`MMSE-LW`, `Log-Det SNR`) — optimizes the ratio of between-example signal to within-view noise, with global scale invariance when the two covariances scale together and the log clamp is inactive.
2. **Spherical** (`CC-PR`, `Spherical log-SWD`, `Spherical log-SIGReg`) — divides out vector length (`‖u‖ = 1`) before the loss, then spreads directions with zero per-sample radial gradient (above the normalization epsilon).
3. **Gaussian Matching** (`SIGReg`, `VISReg`, and the hybrid `Shared Gaussianization`) — matches batch distributions toward an isotropic Gaussian $\mathcal{N}(0, I)$. `SIGReg` and `VISReg` directly pull on Euclidean vector lengths and directions, whereas **`Shared Gaussianization`** first L2-normalizes each raw view (zero radial gradient above the norm floor) and then tests randomly rescaled view centroids.

**Does radial pull explain the results?** Above the norm floor, `Shared Gaussianization` has zero per-sample radial gradient. It matched `SIGReg` on balanced images and trailed `MMSE-LW` on the [warm-start text task](docs/losses/shared-gaussianization.md#what-the-text-runs-establish) with `LayerNorm`. Radial pull alone cannot explain that gap.

![Three Families of Anti-Collapse SSL Objectives](assets/ssl_three_geometries.png)

*[Editable vector SVG](assets/ssl_three_geometries.svg) · [Generator script](scripts/build_three_geometries.py)*

---

### Card 1: [`MMSE-LW`](docs/losses/mmse-lw.md) `[Our formulation]` — Default for Text, Warm-Starts, `LayerNorm`, & Small Batches

- **Use when:** Tokenized text, adapting pretrained encoders (`warm-start`), `LayerNorm` projectors, small batches (`B ≤ 32`), or any setup where you frequently switch architecture/normalization and want zero balance-weight tuning.
- **How it works:** Estimates two batch covariances — variation *across views of the same example* (augmentation noise) versus variation *across different examples* (signal) — and minimizes the average noise-to-total-variance fraction across embedding dimensions. Because each direction's contribution is bounded in `(0, 1]`, easy high-SNR directions saturate naturally instead of dominating gradients, and no manual trade-off weight `λ` is needed. We apply object-clustered Ledoit–Wolf shrinkage to the within-view covariance only.
- **Reading the loss at small batches and pure noise.** With 32 objects and 256 features, MMSE has a lower bound of $1-31/256\approx0.879$, even with `shrink=True`. More crops leave this bound unchanged. Moreover, on pure i.i.d. noise (zero object signal), centroid noise leakage ($\sim\Sigma_W/V$) puts the idealized population ($B \gg D$) baseline at $V/(V+1)$ (`0.80` for $V=4$), not `1.0`; under default `shrink=True` on isotropic Gaussian noise, finite $B/D$ shifts it higher still (`~0.83` at $V=4, B=256, D=256$; `~0.94` at $V=8, B=32, D=256$). A loss near `0.8–0.9` alone tells you little about collapse; [check centroid spread, `alpha_lw` and `mu_w`](docs/losses/mmse-lw.md#what-shrinkage-cannot-fix).
- **Why it helps fast iteration:**
  - **Projector normalization.** [Tested] On warm text, `MMSE-LW` stayed flat across `BN` and `LN` (`73.8%` vs. `73.2%`), while half-range `SIGReg` dropped by `23.4 pp`. On `ImageNette` with a **`LayerNorm` projector (`B = 256`)**, `MMSE-LW` leads clearly (`85.6%` L2, `86.4%` raw k-NN — ahead of `SIGReg` by `+2.5 pp`, `CC-PR` by `+5.0 pp`, and `Shared Gaussianization` by `+14.1 pp`).
  - **Low gradient clipping:** `0%` on text, `<0.01%` on `ImageNette`, and `16%` on 1D time series (`LN`, `D = 64`).
  - **Small batches.** [Tested] When `B·V ≤ D` (`B = 32`), cluster shrinkage prevented total failure on both scratch text (`65.7%` vs. `1.0%` unshrunk) and `ImageNette LN` (`86.1%` vs. `49.8%` unshrunk, indistinguishable from `random_init` `50.3%`, seed 42).
  - **Time-series classification & in-range frequency regression (`LN`, `D = 64`):** Sits in the top mixed-UCR group (`~90–91%`, gaining `+3–4 pp` from synthetic+real mixing) with the lowest in-range frequency MAE (`~5 Hz` vs. `~8.5 Hz` for `InfoNCE` and `~14 Hz` for `random_init`). On rare spikes, switching from mean pooling to an event-sensitive (`max-abs`) readout lifted `MMSE-LW` by `+18–20 pp` (see Silent Failure #4). Still trailed on trend slope, high-frequency extrapolation, and heavy noise (full table in [`docs/losses/mmse-lw.md`](docs/losses/mmse-lw.md)).
  - **Solid long-tail images without drawdowns:** On `Galaxy10 DECaLS` (`BN`), reaches `79.5%` L2 with zero pre-LN spikes and zero drawdowns above 10 pp on 50-ep checks (within `~1–2 pp` of `Spherical log-SWD` and `VISReg`).
- **Knobs & constraints:** Keep projector width **`D ≤ 512`** (`O(D³)` `fp64` Cholesky cost; live 400-ep `ViT-S/8` wall-clock matched `SIGReg` at `D = 256`).
- **Watch-outs:** On 400-epoch balanced `BN` images (`ImageNette`), `MMSE-LW` leads early (ep 100 and `L3/L6`), then plateaus from `L9 → L12` to finish `-2.0 pp` behind `SIGReg` (`89.0%` vs. `91.0%` L2) and develops `>3×` pre-LN patch-norm spikes; neither MLP probes nor spectral filters close this gap. Long-horizon (`10k+`) text remains `[Extrapolated]`.
- **Evidence:** `[Tested]` across warm-start and from-scratch text, `ImageNette` (`BN`, `LN`, `B = 32`), `Galaxy10 DECaLS`, and 1D time series (`LN`, `D = 64`).

<details>
<summary>Math & Literature Provenance (Pillai's Trace + Object-Clustered Shrinkage)</summary>

- **Classical ancestor & related work:** Algebraically $\mathcal{L}_{\text{MMSE}} = \frac{1}{D}\mathrm{tr}((\tilde{\Sigma}_W + S_B)^{-1}\tilde{\Sigma}_W) = 1 - \frac{1}{D}\mathrm{tr}((\tilde{\Sigma}_W + S_B)^{-1}S_B)$, a normalized **Pillai-type trace** (Pillai 1955, classical MANOVA; note normalized covariances differ from raw scatter matrices by $V/(V-1)$, and $S_B$ retains $\sim \Sigma_W/V$ view-noise leakage). Using generalized within/between eigenvalues as a neural loss also appears in **DeepLDA** (Dorfer, Kelz & Widmer, ICLR 2016) and connects to W-MSE (`arXiv:2007.06346`), CorInfoMax (`arXiv:2209.07999`), and **Fisher Contrastive Learning** (Wu et al., [arXiv:2610.40162](https://arxiv.org/abs/2610.40162), which minimizes $-\log\mathrm{tr}((\Sigma_W + \lambda_{\mathrm{F}} I_d)^{-1}\Sigma_B)$ — a Hotelling–Lawley trace form with a grid-searched ridge $\lambda_{\mathrm{F}}$ and $2B$-normalized two-view within-scatter $\Sigma_W^{\text{repo}} = 2\Sigma_W^{\text{FCL}}$, rather than a bounded Pillai trace with analytical shrinkage).
- **Our synthesis:** Treating each object + its $V$ views as one statistical cluster for Ledoit–Wolf-style shrinkage on $\Sigma_W$ only ($S_B$ never shrunk; $\alpha_{\text{LW}}$ detached; $\mu_w = \mathrm{tr}(\Sigma_W)/D$ kept differentiable; $O(BV^2D)$ Gram computation; `fp64` Cholesky retry ladder).
- **Symmetry:** With invertible total covariance, the idealized unshrunk zero-jitter MMSE is $\mathrm{GL}(D)$-invariant (plus common translations); adding isotropic shrinkage $\mu_w I$ breaks full $\mathrm{GL}(D)$ while keeping translation, $O(D)$, and global scale invariance of the scalar loss (via scale-equivariant shrinkage, while absolute floors remain inactive; `global_rad_frac ≈ 0`, `per_sample_rad_frac > 0`).
- **Two rank boundaries:** $\mathrm{rank}(\Sigma_W) \le B(V-1)$, $\mathrm{rank}(S_B) \le B-1$ (this upper bound is independent of the number of views), and $\mathrm{rank}(\Sigma_{T,\text{raw}}) \le BV-1$ (singular for $BV-1 < D$). As jitter vanishes with shrinkage disabled, full row rank of the stacked contrasts gives the [MMSE limit](docs/losses/mmse-lw.md#woodbury-and-rank-boundaries) $1-(B-1)/D$. The [ideal Log-Det loss](docs/losses/logdet-snr.md#rank-gain-and-divergence) diverges exactly when adding $S_B$ increases rank.
</details>

---

### Card 2: [`CC-PR`](docs/losses/cc-pr.md) (Coherence Capital) `[Adapted]` — Cheapest Cross-Domain Fallback & Wide Projectors

- **Use when:** You want one deterministic 10-line loss across an unknown domain or a wide projector (`D ≥ 1024` where `O(D³)` matrix solves are slow).
- **How it works:** Normalizes embeddings onto the unit sphere above the norm floor and combines cross-view cosine alignment with average squared pairwise cosine between different examples inside logarithms (`-log(max(I_inv, 1e-6)) + 0.5 * mean_v log(M2_v + floor)`). Scaling spread alone gives an approximately constant loss shift when spread `≫ floor`. Near isotropy the floor controls the [gradient weights](docs/glossary.md#spherical-log-coupling). Using a batch-aware floor (`"exact_b1"` = `1/(B−1)` default, or `"inv_min_bd"` = `1/min(B, D)`) damps the spread coefficient at small `B` without lowering `p`.
- **Why it helps fast iteration:**
  - **Deterministic, zero SVD, zero random projections:** `O(VBD·min(B, D))`.
  - **Batch-aware floor.** [Tested] At `B = 32` under `LN`, shipped `"exact_b1"` (`1/(B−1)`) rescued small-batch performance over `floor="inv_d"` on both [warm text](benchmarks/experiments/text-ccpr-floor/summary.md) (`+13.7 pp`, `55.9% → 69.5%`) and `ImageNette` (`+60.5 pp`, `24.0% → 84.4%` L2, seed 42, avoiding `100%` clipping and collapse below `random_init` `50.3%`).
- **Watch-outs:**
  - **Never lower `p` to calm small-batch noise** — lowering `p` weakens anti-collapse globally: in our [small-batch `LN` text diagnostics](benchmarks/reference/text_diagnostics.csv) (`B = 32`, `V = 8`, 2 seeds), `5/6` reduced-`p` `exact_b1` runs collapsed to `Proj RankMe ≈ 1.1–1.3` and `M_2·D = D` (the remaining `warm D = 256` seed still degraded to `Proj RankMe = 5.7`). Adjust the **floor**, not `p`.
  - **Avoid `BatchNorm` on scratch runs at `D/B = 8` under `floor="inv_d"`** (collapsed at `B = 32, D = 256` and degraded sharply at `B = 128, D = 1024`, seed 42; use `LayerNorm` or verify `"exact_b1"` before running `BN`).
  - **2nd-order only → check raw k-NN:** On `BN` images (`floor=1/D`), `CC-PR` lags `SIGReg` on raw cosine k-NN (`82.5%` vs. `88.9%`), **but train-fitted whitening (`C_w`) recovers `+6.6 pp` to `89.1%`** without retraining. Under `LN B=256` on `ImageNette`, `CC-PR (exact_b1)` trailed `MMSE-LW` by `-5.0 pp` L2.
- **Evidence:** `[Tested]` on text, images (`BN`, `LN`, and `B = 32` `exact_b1` vs. `inv_d`; wide-`D ≥ 1024` images remain `[Extrapolated]`), and 1D time series (`LN`, `D = 64`).

<details>
<summary>Math & Literature Provenance (Sharpe 2026 + FroSSL / Rényi-2 Connection)</summary>

- **Original & connection:** Adapted from Sharpe (Dec 2026, non-peer-reviewed manuscript, [The Platonic Manifold](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf); repo [project-89/platonic-manifolds](https://github.com/project-89/platonic-manifolds)) to multi-view SSL using self-excluded spherical positive coherence $I_{\text{inv}} \in [0, 1]$ and (for iid rows) unbiased $M_2 = \frac{1}{B(B-1)}\sum_{i\neq j}\langle u_i, u_j\rangle^2$.
- **Algebraic link to FroSSL & Sharpe's full PR:** Sharpe's Coherence Capital uses the full batch participation ratio (including diagonal terms). For unit-length rows, adding the diagonal gives $M_2 + \frac{1}{B-1} = \frac{B}{B-1}\|\hat{C}\|_F^2$, so `floor="exact_b1"` (`1/(B-1)`) reproduces the full uncentered batch-PR regularizer up to constants (2nd-order matrix Rényi entropy, **FroSSL**, [OFSkean/frossl](https://github.com/OFSkean/frossl), `arXiv:2310.02903`). `1/D` and the other floors are alternative finite-batch heuristics evaluated here.
- **Floor comparisons.** [Tested] With scratch LN, 1,024 dimensions and batch size 32, `exact_b1` reached 64.16%, `0.01` reached 60.35% and `inv_d` reached 47.46%. Compare the [other widths and batch sizes](benchmarks/experiments/text-ccpr-width-batch-scaling/summary.md) before transferring that choice.
</details>

---

### Card 3: [`Shared Gaussianization`](docs/losses/shared-gaussianization.md) `[Adapted]` — Zero-Sweep Default for From-Scratch Images

- **Use when:** Training an image encoder (`ViT` / CNN) from scratch on balanced images with high batch size (`B ≥ 256`) and `BatchNorm`, and you want `SIGReg`-grade performance without tuning `λ`.
- **How it works:** L2-normalize each augmented view and average the views of each image (without re-normalizing the centroid). The mean has unit length exactly when all views agree on a unit vector. Multiply it by an independent Gaussian norm and test its projections. This targets alignment and angular spread without a balance weight. The [population characterization](docs/losses/shared-gaussianization.md#population-theorem--radial-gradient-behavior) requires the full distribution.
- **Why it helps fast iteration:**
  - **Matches `SIGReg` (`λ = 0.02`) on 400-epoch `ImageNette` with zero `λ`:** `90.8%` vs. `91.0%` frozen L2 (within 95% CI) and `89.3%` vs. `88.9%` raw k-NN.
  - **Fast and scales linearly in width `D`:** Near-zero clipping and zero pre-LN patch-norm spikes.
- **Watch-outs:**
  - **Requires `BatchNorm` + large batch even on images:** Switching the projector from `BN` to `LN` on `ImageNette` drops linear accuracy by **`19.2 pp`** (`90.8% → 71.5%`) and raw k-NN by `23.5 pp`, falling further at small batch (`59.6%` L2 at `B = 32`).
  - **Long-tail images (`Galaxy10`, `BN`):** Runs cleanly without spikes or drawdowns, finishing slightly behind `Spherical log-SWD` (`79.1%` vs. `80.4%` L2; `76.4%` vs. `79.1%` Macro-F1).
  - [Check view agreement and rank separately](docs/losses/shared-gaussianization.md#diagnosing-view-disagreement-and-collapse). Crops can cancel within one example, and perfectly aligned crops can still point in the same direction across all examples. Keep the U-statistic unclamped.
- **Evidence:** `[Tested]` on `ImageNette` (`BN`, `LN`, `B = 32`), `Galaxy10 DECaLS` (`BN`), [warm text](benchmarks/experiments/text-paramfree-sweep/summary.md) and [scratch text](benchmarks/experiments/text-scratch-b32-singularity/summary.md), and 1D time series (`LN`, `D = 64`).

<details>
<summary>Math & Literature Provenance (Zhao et al., arXiv:2610.10299)</summary>

- **Original paper:** Zhao, Chen, Zhang, Zou & Che (Oct 2026), *Shared Gaussianization*, `arXiv:2610.10299` (two-view construction, random $\chi_D$ radius on the unnormalized mean of unit-normalized views $\bar{u}_b$, unclamped off-diagonal U-statistic, and nuisance-preference analysis).
- **Our adaptation:** Extended to $V > 2$ views with symmetric trapezoidal Epps–Pulley quadrature on `[-3, 3]` (`17` nonnegative knots on `[0, 3]`, equivalent to a `33`-knot symmetric grid, `M=1024`, `batch_scale=1.0`, `fp64` internal, optional independent RNG generators). Note: the raw off-diagonal estimator is unbiased for this discretized quadrature objective for iid observations (not literally matching Zhao et al.'s Monte Carlo frequency sampling; `BatchNorm` can couple samples). Complexity: $O(VBD + BDM + BMK)$.
</details>

---

## 4. Part II — When Tuning or Specialized Objectives Are Worth It

### Peak Balanced From-Scratch Images → [**`SIGReg`**](docs/losses/sigreg.md) (LeJEPA, `λ = 0.02`) `[Paper | Tested]`
- **When to switch:** Balanced natural images, `BatchNorm`, high batch (`B ≥ 256`), and you care about peak frozen linear (`91.0%`), MLP (`91.6%`), and $C_w$-whitened k-NN (`90.8%`) with zero patch-norm outliers.
- **Why:** All-order 1D-sliced Gaussian regularization keeps the top-layer spectrum compact (`L12 PR ≈ 35` vs. `92` for `MMSE-LW`), aligning well with coarse object classes; `λ = 0.02` worked out-of-the-box on `ImageNette`.
- **Why not universal:** Scales its penalty by batch size `B` (shifting optimal `λ` across batch sizes and risking zero-norm collapse at small `B`), drops **`8.0 pp` under `LayerNorm` on `ImageNette`** (`91.0% → 83.1%`, and `80.4%` at `B = 32`), and watch integration range across codebases (`[-3, 3]` vs. `[0, 3]` differs by `2×`!).

### [`VISReg`](docs/losses/visreg.md) (`λ = 0.6`) — Tuned Gaussian Matching for Long-Tail Images `[Paper | Tested]`
- **What it is:** A Euclidean Gaussian-matching objective (Wu et al., `arXiv:2606.02572`) that splits regularization into three explicit terms — per-dimension centering, scale restoration (flat below the standard deviation floor), and 1D Sliced 2-Wasserstein shape matching with `stop_grad(σ)` (`scale : shape : center` = `1:1:1` or shape-heavy `0.5:2:0.5`).
- **When to pick it:** Skewed / long-tail image datasets (`Galaxy10`, `ImageNet-LT`, medical/wild imagery) where clustering methods like `DINO` collapse (`5.1%` vs. `35.1%` for `VISReg` on `ImageNet-LT`, `[Paper result]`), and you want strong linear probe accuracy (`80.9%` on `Galaxy10`, unresolved vs. `Spherical log-SIGReg` `80.6%`) and are willing to tune `λ` and component weights.
- **Watch-out:** [Every-epoch monitoring](docs/losses/visreg.md#online-probe-history) found online probe drawdowns above 10 pp in 8/8 `VISReg` and 3/4 `SIGReg` runs. All regained their previous peak. A post hoc five-epoch rolling median reduced the counts to 3/8 and 1/4. In a [separate two-seed ImageNette pilot](docs/losses/visreg.md#four-crop-ablation), differentiating through the shape denominator reduced the largest drop in both pairs. Keep `std.detach()` for paper fidelity.

### [`Spherical log-SWD`](docs/losses/spherical-log-swd.md) (`p = 0.5, f = 0.01`) — Zero-`λ` Stability for Long-Tail Images & Long Runs `[Our formulation | Tested]`
- **What it is:** Above the norm floor, projects each embedding onto $\sqrt{D}\,S^{D-1}$. Each view matches sorted 1D projections to standard normal quantiles. The loss is $-\log\max(I_{\text{inv}},10^{-6}) + \frac pV\sum_v\log(\mathrm{SWD}_v^2 + 0.01)$. Because `SWD²` has no zero-clamping step, it avoids the clamp-induced gradient suppression of `Spherical log-SIGReg`.
- **When to pick it:**
  - **Long-tail images without tuning `λ`:** Transferred zero-retune from text to `Galaxy10` with **0/4 online drawdowns above 10 pp** across both image datasets, posting the highest observed class-balanced **Macro-F1 (`79.1%`)** and strong raw **k-NN (`73.5%`, tying `MMSE-LW`)**, within `1.5 pp` of `VISReg` on linear top-1 (`80.4%` vs. `80.9%`).
  - **Long scratch runs.** [Tested] At 20,000 steps on our base text corpus, spherical log-SWD reached 40.7% versus 22.2% for spherical log-SIGReg across two seeds. The [wider grid](benchmarks/text/results.md) gave 45.8% and 22.3%, with an untrained backbone at 47.5%.
- **Watch-out.** Validate the exponent on the actual readout. On balanced images, raw cosine k-NN (`86.6%`) trails `Spherical log-SIGReg` (`88.2%`) and `SIGReg` (`88.9%`).

### [`Spherical log-SIGReg`](docs/losses/spherical-log-sigreg.md) (`p = 0.5, f = 0.01`) — Spherical Characteristic-Function Alternative `[Our formulation | Tested]`
- **What it is:** Same spherical log-ratio skeleton as `Spherical log-SWD`, but replaces sorted 1D quantile matching (`SWD²`) with an off-diagonal 1D **Epps–Pulley characteristic-function test** (`EP_unb`, clamped $\ge 0$ per view) on $\sqrt{D}\,S^{D-1}$. Closely related to **SPHERE-JEPA / SUSReg** (`arXiv:2605.26900`) and **PolarReg** (`arXiv:2611.31216`), differing via log-ratio coupling rather than additive `λ`.
- **How it differs from `Spherical log-SWD` (when to pick which):**
  - **Prefer `Spherical log-SIGReg`** when you care about **raw cosine k-NN on balanced images** (`88.2%` vs. `86.6%` on `ImageNette`), while matching `Spherical log-SWD` on `Galaxy10` (`80.6%` L2) with `0/4` online drawdowns above 10 pp across both image datasets.
  - **Compare both losses** for text. [Tested] The short pretrained comparison remained inconclusive. [Long scratch comparisons](benchmarks/text/results.md) favored SWD under both evaluation grids.
- **Watch-out.** The short scratch result for the exponent depends on the penalty grid. Compare 0.25 and 0.50 on validation.

### Whitened / Spectral k-NN Readouts → [**`Log-Det SNR`**](docs/losses/logdet-snr.md) (Wilks' $\Lambda$ + Cluster LW) `[Our formulation | Tested]`
- **When to switch:** When your downstream pipeline allows fitting a cheap unsupervised feature transform (z-scoring or 2-crop augmentation-noise whitening $C_w$) on frozen training embeddings.
- **Why:** Unlike bounded `MMSE-LW`, `Log-Det SNR` continues rewarding high-SNR directions logarithmically. On balanced images, its raw k-NN looked weak (`83.1%`), **yet train-fitted $C_w$ whitening lifted it by `+5.3 pp` to `88.4%`**, overtaking `MMSE-LW` (`86.8%`). It also completed `Galaxy10` cleanly (`79.8%` L2, `75.0%` $C_w$ k-NN, zero spikes/drawdowns on 50-ep checks) and matched `MMSE-LW` on 1D time-series UCR and frequency regression (`5.8 / 5.7 Hz`), though real-only pretraining concentrated projector variance on an OOD sine diagnostic (see Silent Failure #7). Watch higher gradient clipping (`11–12%` on images, `100%` under our time-series clip threshold) and `>3×` pre-LN patch outliers on `ImageNette`.

### Deterministic Higher-Order Spread (Moderate `BN` Batch `B ≤ 256`) → [**`Angular Log-MMD`**](docs/losses/angular-log-mmd.md) (`t = 2/3`) `[Our formulation | Tested]`
- **When to switch:** You want deterministic, slice-free higher-order angular uniformity on `BatchNorm` at `B ≤ 256` (`70.1%` warm `BN B=128` text; `87.7%` L2 / `86.7%` raw k-NN on `ImageNette` `BN`, stronger raw k-NN than `CC-PR`, `Log-Det SNR`, and `MMSE-LW`, though `-3.3 pp` L2 behind `SIGReg`). Uses the Wang & Isola (`2020`) Gaussian kernel (`t = 2/3`) with exact closed-form uniform baseline subtraction (`log_eps = 0.01`).

### Outside Multi-View Invariance (No Clean Augmentations or Clean Negatives Available)
- **Augmentations distort target semantics** *(forecasting, video, world models, or waveforms whose views distort the target label)*: Use **masked/future latent prediction (`I-JEPA`, `V-JEPA`, `LeWorldModel` [`arXiv:2603.19312`])** or **masked reconstruction (`MAE`)** instead of multi-view invariance. `[Paper | Extrapolated]`
- **Clean negatives available / instance-level retrieval (and mean-pooled rare events on time series):** Use **contrastive [`InfoNCE` / `SimCLR`](docs/losses/infonce.md)** (or pairwise sigmoid **`SigLIP`** when paired multimodal supervision is available). On 10-class `ImageNette` (`BN`, `B = 256`), `InfoNCE` trailed `SIGReg` and `Shared Gaussianization` by `~2.6–2.9 pp` L2 (`88.2%`), consistent with false-negative collisions on small class counts. On 1D time series (`LN`, `D = 64`), `InfoNCE` sat in the top UCR group (~91%), led **mean-pooled** rare-spike detection (`68` Macro-F1), and beat `MMSE-LW` on trend slope, while clearly trailing `MMSE-LW` and `Log-Det SNR` on in-range frequency regression (`8.5 / 8.4 Hz` vs. `5.8 / 4.6 Hz`).

---

## 5. Silent Failures That Can Invalidate an Experiment (and How to Catch Them)

1. **Eight views of one example are still one example (small-batch covariance degeneracy):** With `B = 32` distinct objects, `V = 8` views, and a `D = 256` projector, unshrunk **MMSE/Pillai** covariance loss approached a near-constant (`1.0%` retrieval — chance — reproduced on Vision `LN B=32`, seed 42, alongside `CC-PR inv_d`) without throwing a `NaN`. With full row rank of the stacked contrasts, the ideal unshrunk log ratio diverges as jitter vanishes. *Check:* compare `B × V` and `B` against `D`; use cluster shrinkage (`MMSE-LW`), spherical `CC-PR` (`floor="exact_b1"`), or shrink `D`.
2. **A healthy projector can send conflicting gradients back into the encoder (`BN` vs. `LN`):** In our [warm-start `BERT-base` gradient diagnostics](benchmarks/reference/text_diagnostics.csv) ([script](benchmarks/examples/text_diagnostics.py); `B = 128`, `V = 8`, `n_global = 2`, step 500, 8-batch mean across seeds `42/43`), `Spherical log-SIGReg` and `Spherical log-SWD` kept nearly unchanged projector `tan_r` (`~3.0–3.2`) yet flipped Layer-12 invariance descent $S_{\text{inv}} = 1 + \rho c$ from positive under `BN` (`+0.51` to `+0.61`) to **negative** under `LN` (`-0.74` to `-0.37`); half-range `SIGReg` also flipped (`+0.17–0.20` → `-0.70` to `-0.46`, with `tan_r` rising `4.35–4.39 → 5.90–6.10`), while symmetric `SIGReg` (`λ = 0.02`) stayed near zero (`BN +0.05/+0.08`, `LN -0.01/+0.03`). `CC-PR (exact_b1)` ran at lower `tan_r` (`0.97`) and—after a negative `LN` start at step 100 (`-0.63/-0.61`)—reached positive `S_inv` at step 500 under both norms (`+0.41–+0.42` `BN`, `+0.21–+0.26` `LN`). *Check:* always verify `BN` vs. `LN` explicitly, or log top-layer invariance descent $S_{\text{inv}}$.
3. **High effective rank (`RankMe`) and early-layer leads do not guarantee final-layer superiority:** On 400-ep images, `MMSE-LW` reached much higher backbone rank than `SIGReg` (`287` vs. `193` out of `384`) and led at `L3/L6`, yet plateaued late and finished `2.0 pp` behind `SIGReg`. *Check:* always log `random_init`, classical controls, and intermediate layers (`L3/L6/L9/L12`, `L4/L8/L12`).
4. **Raw evaluation metrics can misrank healthy encoders:**
   - **Lexical overlap & intra-modal ceiling saturation:** `[Tested]` On our synthetic text benchmark, `109/175` trained runs reached `≥ 99%` technical-to-plain `Recall@10`, and the untrained small encoder alone scored `85.5%`. Always include an untrained encoder and a training-only word baseline (`TF-IDF`) on the same gallery.
   - **k-NN, retrieval centering, event-pooling & attention-sink traps:** On `ImageNette BN`, train-fitted centering alone recovers `78%–87%` of `CC-PR` and `Log-Det SNR`'s own $C_w$ `mAP@10` whitening gain (`+9.62` of `+11.09 pp` on `CC-PR inv_d`; `+5.28` of `+6.80 pp` on `Log-Det SNR`), and full 2-crop $C_w$ whitening delivers total raw-to-$C_w$ k-NN gains of `+6.6 pp` on `CC-PR` and `+5.3 pp` on `Log-Det SNR` without retraining. Test train-mean centering first before diagnosing cosine retrieval collapse. On time-series rare spikes, a brief excursion contributes little to a temporal mean: switching to an event-sensitive `max-abs` patch readout lifted `MMSE-LW` by `+18–20 pp` while roughly doubling median frequency error — check task-matched pooling before changing the loss. On two pre-RMSNorm causal `Qwen3` models, token-0 attention sinks absorbed `>94%` of energy; dropping token 0 gained `+15–28 pp` over raw mean, and per-channel z-scoring added another `+3.5–8.2 pp` while staying safe post-RMSNorm.
   - **Coarse class vs. fine-grained instance geometry:** In our [243-bank cross-task CPU study](benchmarks/task-vs-modality.md), major `LN`, `B=32`, and `20k` scratch stress-test failure modes replicated across classification and retrieval (though unimodal factor $C_w$ retrieval on scratch `B=32` text dropped to $\rho = 0.62$, and `20k SWD` lost by `-32` to `-34 pp` to $C_w$-whitened `TF-IDF` and step-0 on paraphrase `R@1`). On balanced `ImageNette BN`, coarse 10-class linear probes and class `mAP@10` agreed closely ($\rho = 0.76$ after `z_std`), whereas instance crop-to-crop retrieval (train-split crops) decoupled completely ($\rho = 0.08$ `last4` / `-0.30` `L12`), flipping high-rank `MMSE-LW` (`80.27%`) `+13.87 pp` ahead of `SIGReg` (`66.40%`) — while on `Galaxy10` train-split crops, spherical losses (`CC-PR 0.01`, `Spherical log-SIGReg`/`SWD`) led `MMSE-LW` instead.
   - **Linear-readout / Ridge grid-truncation & heavy-tail trap:** Every probe or Ridge score evaluates **representation and fitted map together**. In our [synthetic text benchmark](benchmarks/text/results.md), `171/175` trained models hit the lower boundary of the original Ridge grid (`α = 0.1`); extending to `1e-6` changed `136/175` selections and flipped `7/50` paired comparisons (5 still hit the floor). Similarly, on `ImageNette BN` `last4` linear probes, all `24/24` trained runs selected `C ∈ {0.001, 0.01}` below a narrow `{0.1, 1.0, 10.0}` floor ([task-vs-modality audit](benchmarks/task-vs-modality.md)), and in a separate heavy-tailed time-series forecasting screening (artifacts not published here), pairing a fixed Ridge penalty with extreme target outliers inverted the `RankMe`–MAE correlation so a collapsed encoder looked best, whereas 5-fold GroupKFold CV-tuned regularization restored the expected negative correlation. *Check:* expand the probe/Ridge grid until validation optima are interior (flagging remaining boundary hits), inspect target tails, run step-0 and lexical controls on the **same** grid, and verify fitted maps with a target-permutation check. On warm-start text, `MMSE-LW` and `Log-Det SNR` kept interior optima at `α = 0.1` on the extended grid and led on both grids.
5. **Post-LayerNorm hides residual-stream outlier spikes:** On frozen `ViT-S/8`, `MMSE-LW` and `Log-Det SNR` developed `>3×` patch-norm spikes at `L9–L12` (up to `5%` of `ImageNette` images vs. `0%` in `SIGReg`/`Shared Gaussianization`/`CC-PR`), yet reading post-LayerNorm (`norm=True`) compressed all ratios near `1.0` and reversed the sign. *Check:* inspect pre-normalization residual streams (`norm=False`) when debugging token/patch anomalies.
6. **Scale-invariant losses still drift in effective step size:** Even with zero radial gradient, angular step size scales as `~η/‖z‖²` under SGD (closer to `1/‖z‖` under AdamW). In our image runs, projector norms drifted `~5.5×` across arms — a `~30×` idealized SGD factor. *Check:* log projector norm `‖z‖` alongside learning rate and weight decay when comparing spherical objectives.
7. **A 1D-concentrated or low-rank projector can hide behind a healthy backbone AND high 1-NN accuracy:** In our 1D time-series benchmark (`LN`, `D = 64`), `Log-Det SNR` trained on real-world windows alone concentrated **`~99.5%`** of centered projector variance into its first eigenvector (`Proj RankMe ≈ 3.5` vs. healthy backbone `≈ 50`) on an OOD 256-sine diagnostic — yet projected 1-NN still classified **`91–93%`** correctly (mixed training kept `Proj RankMe ≈ 34`; real-input geometry was not measured separately). Similarly, on warm `LN` `Shared Gaussianization` in our text benchmark, backbone `RankMe` stayed `220` while projector `RankMe` fell to `11`. *Check:* log `RankMe` and top-eigenvector variance share **separately** for backbone and projector on both in-domain and OOD slices — never infer projector isotropy from 1-NN accuracy, or backbone collapse from projector rank alone.

---

## 6. Minimal Diagnostic Checklist (Investigation Prompts, Not Rigid Cutoffs)

Before trusting a new SSL run, log:
1. **`random_init` + simple classical/lexical baseline** on the *actual* downstream task and readout, using the **same** unclipped probe/Ridge regularization grid (expand whenever validation optima hit a grid boundary, flag remaining boundary hits, and run a target-permutation check for fitted linear maps).
2. **Layer choice.** Probe intermediate and final backbone layers (`L3/L6/L9/L12` on ViT, `L4/L8/L12` on BERT). If you saved the training head, include its hidden layers and output in the [comparison](https://arxiv.org/abs/2206.13378). Use the same readout and validation split to select the layer.
3. **Effective rank (`RankMe` / centered `PR`) + projector norm `‖z‖`** (treat sudden collapse OR near-`D` saturation as a prompt to inspect downstream metrics).
4. **Train-fitted centering, standardization (`z-score`), and $C_w$ whitening** alongside raw cosine retrieval / k-NN (on `ImageNette BN`, centering alone recovers `78%–87%` of `CC-PR` and `Log-Det SNR`'s own $C_w$ `mAP@10` whitening gain).
5. **Loss-specific health telemetry:** `alpha_lw` & Cholesky retries (for covariance losses), per-view EP zero-clamp rate (for `Spherical log-SIGReg`), radial gradient fraction (when testing Euclidean/hybrid losses), and pre-LN patch/token norm max-to-median ratios.

---

## 7. Alternatives We Tested, Where They Struggled, and What Remains Unresolved

### 7.1 Tested alternatives and controls

| Objective / Variant | Reference | Where It Struggled (1–2 Sentences) |
| :--- | :--- | :--- |
| **Full Wristband (our 5-image impl.)** `[Adapted]` | Parakhin et al. (2026), [arXiv:2605.08749](https://arxiv.org/abs/2605.08749) | [Tested] At batch size 128 with hidden BN the warm comparison gave 46.48% for the reference and 70.12% for [Angular Log-MMD](benchmarks/experiments/text-angular-mmd-vs-wristband/summary.md). |
| **Euclidean `log-SIGReg`** `[Our formulation]` | [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) + [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf) | The [warm controls](benchmarks/experiments/text-warm-controls-and-sweeps/summary.md) retain the Euclidean comparator. Match batch size and normalization before comparing with the spherical objective. |
| **Fixed-Scale `SIGReg` (`B_ref=128`)** `[Adapted]` | Debiased variant of [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) | Warm `BN` text runs (`B=32/128`) reached two-seed extended-grid means of `66.1–67.1%` (`λ = 0.1–0.25`), still requiring `λ` tuning and trailing warm `MMSE-LW` (`73.8%`). |
| **Mixed Spherical-Invariance + Euclidean-`SIGReg`** `[Our formulation]` | Hybrid of $S^{D-1}$ alignment + [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) | Retained additive `λ` sensitivity without matching pure spherical log-coupled or covariance-SNR losses. *(The reverse mix — Euclidean MSE invariance + spherical spread — has a trivial zero-norm collapse path.)* |
| **Unshrunk `MMSE`** *(sanity check)* `[Classical]` | Pillai (1955); W-MSE / CorInfoMax ([arXiv:2007.06346](https://arxiv.org/abs/2007.06346), [arXiv:2209.07999](https://arxiv.org/abs/2209.07999)) | With full row rank of the stacked contrasts, the limit as jitter vanishes is $1-(B-1)/D$. [Dimensions alone do not determine this limit](docs/losses/logdet-snr.md#rank-gain-and-divergence). [Tested] Recall reached 0.98% without shrinkage and 65.72% with cluster shrinkage in the small-batch LN text comparison (reproduced on Vision `LN B=32`, seed 42, in Card 1). |
| **Dimension-Only Floor (`1/D`) & Reduced-`p` `CC-PR`** `[Adapted]` | [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf) | [Tested] The dimension-only floor trailed `"exact_b1"` on small-batch `LN` text and collapsed on Vision `LN B=32` (Card 2). Compare matched [width and batch settings](benchmarks/experiments/text-ccpr-width-batch-scaling/summary.md). |
| **Same-Batch Counterfactual Twin Sampling** `[Experimental]` | Hard minimal-pair batch co-location | [Tested] The [four mean differences](benchmarks/text/results.md) favored placing twins together over adjacent batches. The gain varied by seed. Comparisons with the base also change style and class exposure. |

### 7.2 Not Benchmarked Head-to-Head Here

- **Nash-MTL / MGDA** ([arXiv:2202.01017](https://arxiv.org/abs/2202.01017), [arXiv:1810.04650](https://arxiv.org/abs/1810.04650)) — late in SSL, alignment and spread gradients become nearly orthogonal, widening the Pareto-stationary weight corridor so local gradient geometry stops selecting a specific operating point.
- **MMCR / Centered Spherical MMCR / Centroid Spectral Coupling** ([arXiv:2303.03307](https://arxiv.org/abs/2303.03307), [arXiv:2406.09366](https://arxiv.org/abs/2406.09366), [arXiv:2611.22158](https://arxiv.org/abs/2611.22158)) — relies on GPU SVD (slower and numerically trickier near repeated singular values than Cholesky) and hits a simplex false-negative regime when `B ≤ D + 1`.
- **SADL / SACReg** ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596), [arXiv:2609.35288](https://arxiv.org/abs/2609.35288)) — directly target backbone collapse behind `BatchNorm` projectors, at the cost of extra tuning weights and backbone covariance overhead.
- **DINO / DINOv2** ([arXiv:2104.14294](https://arxiv.org/abs/2104.14294), [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)) — strong large-scale vision standard, but relies on EMA/Sinkhorn/temperature schedules and is reported to collapse on severe long-tail data (`ImageNet-LT` in [arXiv:2606.02572](https://arxiv.org/abs/2606.02572)).
- **Fisher Contrastive Learning (FCL)** (Wu et al., [arXiv:2610.40162](https://arxiv.org/abs/2610.40162)) — minimizes $-\log\mathrm{tr}((\Sigma_W + \lambda_{\mathrm{F}} I_d)^{-1}\Sigma_B)$ with a grid-searched ridge $\lambda_{\mathrm{F}} > 0$ (Hotelling–Lawley trace form whose scale depends on $\lambda_{\mathrm{F}}$; two-view $\Sigma_W^{\text{repo}} = 2\Sigma_W^{\text{FCL}}$); closely related to `MMSE-LW` (bounded Pillai trace + analytical cluster shrinkage), not yet benchmarked head-to-head here.
- **VICReg & Barlow Twins** ([arXiv:2105.04906](https://arxiv.org/abs/2105.04906), [arXiv:2103.03230](https://arxiv.org/abs/2103.03230)) — classic `O(BD²)` 2nd-order baselines with multiple sensitive loss weights; we did not run matched comparisons against them here.

---

## 8. Drop-In PyTorch Implementations

The ten reference losses below are implemented in [`losses/`](losses/) with **PyTorch as the only dependency** and a single unified contract: pass `views` of shape `(V, B, D)` (`V` augmented views, `B` examples, `D` projector width without final normalization; `D ≥ 2` for `AngularLogMMDLoss`) and get back a `float32` scalar loss (AMP autocast is disabled internally where needed):

```python
import torch
from losses import MMSELWLoss, build_loss

views = torch.randn(4, 128, 256, requires_grad=True)  # (V, B, D)

# Use directly or swap any loss by name in 1 line:
criterion = MMSELWLoss()                              # or build_loss("cc_pr", floor="exact_b1")
loss, metrics = criterion(views, return_metrics=True) # metrics: alpha_lw, chol_retry_count, etc.
loss.backward()
```

| Loss | Deep Dive | Module & Class | Provenance | Precision | Official / Upstream Reference Repo |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`MMSE-LW`** | [Full analysis →](docs/losses/mmse-lw.md) | [`losses/covariance_snr.py`](losses/covariance_snr.py) · `MMSELWLoss` | `[Our formulation]` | `fp64` | Classical MANOVA Pillai's trace + cluster LW *(no single upstream repo)* |
| **`Log-Det SNR`** | [Full analysis →](docs/losses/logdet-snr.md) | [`losses/covariance_snr.py`](losses/covariance_snr.py) · `LogDetSNRLoss` | `[Our formulation]` | `fp64` | Classical Wilks' $\Lambda$ + cluster LW *(no single upstream repo)* |
| **`CC-PR`** | [Full analysis →](docs/losses/cc-pr.md) | [`losses/spherical.py`](losses/spherical.py) · `CCPRLoss` | `[Adapted]` | `fp32` | [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf); FroSSL link: [OFSkean/frossl](https://github.com/OFSkean/frossl) |
| **`Spherical log-SWD`** | [Full analysis →](docs/losses/spherical-log-swd.md) | [`losses/spherical.py`](losses/spherical.py) · `SphericalLogSWDLoss` | `[Our formulation]` | `fp32` | Uses 1D SWD from [altoslabs/visreg](https://github.com/altoslabs/visreg) |
| **`Spherical log-SIGReg`** | [Full analysis →](docs/losses/spherical-log-sigreg.md) | [`losses/spherical.py`](losses/spherical.py) · `SphericalLogSIGRegLoss` | `[Our formulation]` | `fp32` | Uses Epps–Pulley CF test from [galilai-group/lejepa](https://github.com/galilai-group/lejepa) |
| **`Angular Log-MMD`** | [Full analysis →](docs/losses/angular-log-mmd.md) | [`losses/spherical.py`](losses/spherical.py) · `AngularLogMMDLoss` | `[Our formulation]` | `fp64` / `fp32` | Wang & Isola kernel (`t=2/3`): [SsnL/align_uniform](https://github.com/SsnL/align_uniform) |
| **`Shared Gaussianization`** | [Full analysis →](docs/losses/shared-gaussianization.md) | [`losses/gaussian.py`](losses/gaussian.py) · `SharedGaussianizationLoss` | `[Adapted]` | `fp64` | Paper: [arXiv:2610.10299](https://arxiv.org/abs/2610.10299) *(no official repo published yet)* |
| **`SIGReg`** | [Full analysis →](docs/losses/sigreg.md) | [`losses/gaussian.py`](losses/gaussian.py) · `SIGRegLoss` | `[Paper]` | `fp32` | Official: [galilai-group/lejepa](https://github.com/galilai-group/lejepa) · [stable-pretraining](https://github.com/galilai-group/stable-pretraining) |
| **`VISReg`** | [Full analysis →](docs/losses/visreg.md) | [`losses/gaussian.py`](losses/gaussian.py) · `VISRegLoss` | `[Paper]` | `fp32` | Official: [altoslabs/visreg](https://github.com/altoslabs/visreg) |
| **`InfoNCE` / `SimCLR`** | [Full analysis](docs/losses/infonce.md) · [`excess_loss`](docs/losses/infonce.md#interpreting-excess-loss) | [`losses/contrastive.py`](losses/contrastive.py) · `InfoNCELoss` | `[Paper]` (`V=2`) / `[Adapted]` (`V>2`) | `fp32` | Official: [google-research/simclr](https://github.com/google-research/simclr) |

### What We Changed vs. Original Formulations (and How It Reduced Hyperparameters)

`SIGRegLoss`, `VISRegLoss`, and two-view `InfoNCELoss` are faithful paper implementations included as baselines (links above). For the seven `[Adapted]` and `[Our formulation]` objectives, changes targeted **reducing loss-weight sweeps and batch-size / normalization fragility**:

| Loss | Starting Point | What We Changed / Added | Why & Which Hyperparameters Were Reduced |
| :--- | :--- | :--- | :--- |
| **`MMSE-LW`** | Classical Pillai's trace (`DeepLDA`, related to `W-MSE` / `CorInfoMax`) & additive covariance losses (`VICReg` / `Barlow Twins`) | Single bounded noise-to-total ratio `(1/D) tr((Σ̃_W + S_B)⁻¹ Σ̃_W)` + **analytical object-clustered Ledoit–Wolf-style shrinkage** on `Σ_W` only (detached `α_LW`, differentiable `μ_w`, `fp64` Cholesky retry floor). | **Removed `λ` and statistical ridge tuning** (retaining numerical Cholesky safeguards). One dimensionless ratio eliminates balance weights; cluster shrinkage adapts automatically when `B·V ≤ D`. [Tested] With LN and 32 objects, recall rose from 0.98% to 65.72%. |
| **`Log-Det SNR`** | Classical Wilks' $\Lambda$ / `CorInfoMax` (additive weights + tuned ridge) | Log-ratio (for inactive diagonal clamps) `-(1/(2D)) log(det(Σ̃_W + S_B) / det(Σ̃_W)) = -(1/D) ∑ log((L_T)_ii / (L_W)_ii)` via `fp64` Cholesky diagonals + same analytical cluster shrinkage on `Σ_W`. | **Removed `λ` and statistical ridge tuning.** Keeps zero balance weights while continuing to reward high-SNR directions logarithmically (pairs well with feature whitening for k-NN). |
| **`CC-PR`** | Sharpe (2026) single-batch Coherence Capital (full participation ratio; related to `FroSSL`) | Adapted to multi-view SSL with self-excluded `I_inv` and unbiased `M_2` in **log-ratio form** (`p = 0.5`); evaluated batch-aware floors (`1/(B−1)` matching Sharpe/FroSSL up to constants for unit rows, `1/min(B,D)`, `1/√(BD)`, `const_tan_bd`) alongside `1/D`. | **Replaced additive `λ` with fixed `p = 0.5` + analytical `"exact_b1"` floor.** Batch-aware floors damp the spread coefficient near isotropy without lowering `p` (`+13.7 pp` warm `LN B=32` text and `+60.5 pp` Vision `LN B=32`, seed 42, with `exact_b1` vs. `1/D`). |
| **`Spherical log-SWD`** | Official `VISReg` (`λ`, `scale`, `shape`, `center` weights in Euclidean space) | Projected embeddings onto `√D · S^{D−1}` (zero per-sample radial gradient above norm eps) and coupled 1D `SWD²` with spherical `I_inv` using the [mean of per-view logs](docs/glossary.md#spherical-log-coupling). | **Collapsed 4 Euclidean weights (`λ`, `scale`, `shape`, `center`) to fixed `p = 0.5, log_eps = 0.01`.** Transferred from text to `ImageNette` and `Galaxy10` with zero retuning and `0/4` online drawdowns above 10 pp (`0/16` across all spherical image runs). |
| **`Spherical log-SIGReg`** | Official `SIGReg` (Euclidean MSE + `B`-scaled plug-in Epps–Pulley + additive `λ`) | Projected onto `√D · S^{D−1}`, replaced `B`-scaled plug-in EP with an **off-diagonal U-statistic** (dropping the `B` multiplier), and coupled in **log space** (`p = 0.5, log_eps = 0.01`). | **Removed `B`-scaling drift and additive `λ`** (note: because `EP_unb ≪ 0.01` near isotropy, `log_eps` fixes the local weight `~46`). We observed `0/4` online drawdowns above 10 pp across both image datasets, and spherical log-SIGReg trailed `SWD` on `20k` scratch `LN`. |
| **`Angular Log-MMD`** | Parakhin et al. (2026) full Wristband (`λ_rad`, `λ_mom`, MC calibration) & Wang–Isola (`t = 2`, additive weight) | **Dropped the radial branch** (whose $\chi^2_D$ CDF Jacobian plausibly creates an $O(\sqrt{D})$ radial-vs-angular imbalance on the shell and vanishes as $r^{D-1}$ near zero), kept the Wang–Isola kernel at `t = 2/3` with **closed-form `_0F_1` uniform baseline** evaluated numerically in `fp64`, coupled in **log space**. | **Removed `λ`, `λ_rad`, `λ_mom`, slice count `M`, and MC calibration** (retaining `p = 0.5, log_eps = 0.01`). The loss has no radial branch. [Tested] At B=128 with warm BN it reached 70.1% versus 46.5% for our full Wristband reference. |
| **`Shared Gaussianization`** | Zhao et al. (2026) 2-view Shared Gaussianization (MC frequency sampling) | Extended to **arbitrary `V ≥ 2` views**, using deterministic symmetric trapezoidal quadrature on `[-3, 3]` (`17` nonnegative knots, `fp64`), **unclamped** off-diagonal U-statistic, `batch_scale = 1.0`, and optional independent RNG generators. | **Zero `λ` by construction + removed frequency-sampling tuning.** Unnormalized centroid length couples alignment and spread inside one normality test; matches `SIGReg` (`λ = 0.02`, minimal-example default) on `ImageNette` untuned. |

Run the included CPU verification suite (shapes, `bf16` autocast & module-cast safety, scale invariance, zero radial gradients, quadrature/slogdet/reference checks, and small-batch singularity rescue):

```bash
pip install -e ".[dev]"
pytest tests/
```

**Optional Lean proofs.** The guides for [CC-PR and coherence](docs/losses/cc-pr.md#2-exact-mathematics--symmetry), [Angular Log-MMD](docs/losses/angular-log-mmd.md#uniform-reference), [InfoNCE](docs/losses/infonce.md#2-exact-mathematics--asymptotic-geometry), [SIGReg and quadrature](docs/losses/sigreg.md#what-the-implementation-computes), [U-statistics](docs/losses/shared-gaussianization.md#removing-self-pairs), [SWD](docs/losses/spherical-log-swd.md#why-sorting-works), [MMSE-LW](docs/losses/mmse-lw.md#shared-spectrum), [Helmert contrasts](docs/losses/mmse-lw.md#helmert-contrasts-and-direct-centering) and [Log-Det SNR](docs/losses/logdet-snr.md#2-exact-mathematics--symmetry) link to proofs over the reals. With [Elan](https://lean-lang.org/install/) installed, run `cd lean && lake build` from the repository root. For a faster first build, run `lake exe cache get` inside `lean/` first. Python users can skip Lean entirely.

---

## 9. Open Artifacts, Reproducibility, and Verification

Published vision and text benchmark checkpoints, extracted embedding banks, and our synthetic text dataset are openly hosted on Hugging Face with commit- and SHA-256-pinned manifests in [`benchmarks/experiments/`](benchmarks/experiments/) (see [`benchmarks/README.md`](benchmarks/README.md) for current catalog coverage, pinned revisions, and which companion or newly added studies are not yet packaged into the bank):

- **Vision:** [Checkpoints](https://huggingface.co/langotime/stable-ssl-losses-vision-checkpoints) · [Embedding banks (`fp32`)](https://huggingface.co/datasets/langotime/stable-ssl-losses-embeddings)
- **Text:** [Synthetic dataset](https://huggingface.co/datasets/langotime/stable-ssl-losses-text) · [Checkpoints](https://huggingface.co/langotime/stable-ssl-losses-text-checkpoints) · [Embedding banks](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings)

Reproduce published tables on a laptop CPU (zero PyTorch) or retrain on a single GPU:

```bash
# Laptop CPU replay from published embedding banks (zero PyTorch)
pip install --group analysis
python -m benchmarks.examples.cpu_analysis --experiments imagenette-400ep text-paramfree-sweep

# Inspect or retrain a benchmark preset on 1 GPU
python -m benchmarks.run text --preset paramfree-sweep --dry-run
```

**Verification:** Alongside automated CPU tests (`pytest`), SHA-256-verified embedding banks, and formal Lean 4 proofs over the reals, our experiment designs, implementations, and verdicts are independently audited by a **multi-family AI review panel** (frontier models from distinct labs — Anthropic, OpenAI, and Google) checking for split leakage, missing baselines, bugs, and overclaiming.

---

## 10. Contributing, Extensions, and Compute Support

The current release evaluates **single-GPU (`1× GPU`) setups** and a **limited set of models, datasets, and tasks**. Many important regimes remain open — including multi-GPU/DDP training (`all_gather` vs. per-rank statistics and `SyncBatchNorm`), larger backbones and datasets, additional modalities (audio, video, graphs, multimodal), and predictive/world-model objectives.

We welcome help expanding this research in two ways:
- **Contributions & extensions:** Open an [issue](https://github.com/langotime/stable-ssl-losses/issues) or pull request to add new experiments (see the append-only workflow in [`benchmarks/README.md`](benchmarks/README.md#5-adding-a-new-experiment-or-extraction-append-only-zero-merge-conflicts)), evaluate more models, datasets, or tasks, test multi-GPU/DDP regimes, or contribute new losses and Lean proofs.
- **Donations of GPU time & token credits:** Running controlled multi-seed sweeps, diagnostics, and formal checks across broader regimes is compute- and token-bound. If you or your organization can donate **GPU compute** or **API / token credits** to fund additional experiments, please reach out via [GitHub Issues](https://github.com/langotime/stable-ssl-losses/issues) or [`hello@langotime.ai`](mailto:hello@langotime.ai).

---

*Using an AI research or coding agent? Load **[`SKILL.md`](SKILL.md)** as a thin routing skill — it points agents directly to each loss's deep-dive page in [`docs/losses/`](docs/losses/) (each with a collapsible **Agent Implementation & Debugging Notes** checklist) and enforces per-loss precision and scientific-honesty guardrails.*
