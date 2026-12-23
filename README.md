# Your SSL Loss Can Change the Answer to Your Research Question

*Practical anti-collapse defaults for fast research experiments across images, text, and time series*

> **Before concluding that your research idea failed, check whether your SSL objective changed what the encoder was learning.**

> **[Tested] Synthetic text benchmark results.** For short scratch BatchNorm runs, compare `p = 0.25` and `0.50` on validation. For spherical log-SIGReg their mean ordering changes with the ridge penalty grid. Include an untrained encoder and TF-IDF under the same grid. Spherical log-SWD led spherical log-SIGReg in all nine long scratch recipes. On the base corpus its gain over training-free controls remained unclear on the wider grid. [Results, uncertainty and coverage](benchmarks/text/results-v2.md)

I got tired of tuning self-supervised loss weights every time I changed the modality, batch size, normalization layer, or dataset while iterating fast on cross-modal Platonic reasoning.

**Absolute vs. relative goals:**
- **Large-scale SoTA pretraining** optimizes **absolute** downstream scores — every last 1–2 percentage points matters, and tuning a task-specific loss is worth the sweep budget.
- **Fast research iteration** optimizes **relative ranking** — you need reliable comparisons across architectures, data mixtures, views, and hypotheses. Leaving 2–3 pp on the table is fine because you can always reclaim it later by specializing the loss once the design is settled. What actually breaks research is an anti-collapse term that silently flips which **idea** looks better.

In our [warm text comparison](benchmarks/experiments/text-paramfree-sweep/summary.md), replacing BatchNorm with LayerNorm cost half-range SIGReg over 23 points of retrieval. For MMSE-LW the difference was under one point. On images, whitening changed some k-NN scores by over six points.

This guide is what I wish I had when I started: **untuned starting configurations so the loss stops confounding fast experiments, concrete failure modes that can invalidate a conclusion, and cheap diagnostics to catch them early.**

*(This is not a frontier pretraining leaderboard. If you are pretraining at ImageNet-1K/22K or billion-parameter scale, start from published large-scale recipes such as `LeJEPA` or `DINOv2` and use this guide as a debugging checklist.)*

---

## Scope: What Was Tested (and What Was Not)

> [!IMPORTANT]
> **Experimental regime:** All first-hand numbers below come from small- and medium-scale research benchmarks designed for rapid iteration — not frontier-scale pretraining.
>
> - **Images:** `ViT-S/8` trained from scratch on `128×128` `ImageNette` (10 classes, 9,469 train / 3,925 val) and imbalanced `Galaxy10 DECaLS` (15,962 train / 1,774 test), `B = 256`, `V = 4` crops, 400 epochs (`BatchNorm` across all 10 losses on `ImageNette` and 8 non-contrastive losses on `Galaxy10`, plus `random_init`), plus `ImageNette` `LayerNorm` (`B = 256`, 400 ep, 2 seeds) and small-batch singularity (`B = 32`, `V = 4`, `B·V − 1 = 127 < D = 256`, 200 ep, `lr = 3.5e-4`, seed `42`) stress tests.
> - **Text:** Our synthetic time-series–description benchmark has 20,000 training groups (six captions per group, each prompted in a different style) and four supplemental pools. We trained BERT-base from pretrained weights and a 12-layer, 384-dimensional BERT from scratch. The [run table](benchmarks/reference/text_v2_runs.csv) gives technical-description to frozen MantisV2 recall at ten on the original ridge grid, with [extended-grid sensitivity](benchmarks/reference/text_v2_sensitivity.csv). Single-run examples below use seed 42 and the original grid unless stated otherwise.
> - **Time Series (Multi-View P0):** `ViT-XS` (`256d`, `LayerNorm` projector `D = 64`), `B = 256`, `V = 3` masked views (1 full + 2 local, `45.3%` visible), 512-sample waveforms, `5,000` updates across all 10 losses × 3 regimes (`synthetic`, `real BOOM`, `50/50 mixed`) × 2 seeds (`42, 43`) + 12 anchor controls (72 runs total; companion study in [PR #1](https://github.com/langotime/stable-ssl-losses/pull/1) / `lenepa-milets-2026`). Evaluated on 12 official UCR classification datasets, continuous sine-frequency regression (512 held-out waveforms), rare-spike detection, and internal BOOM forecasting.
> - **Uncertainty:** [Paired intervals](benchmarks/text/results-v2.md) describe query variation conditional on the fitted maps, encoders and gallery. Check individual seeds and the validation grid before interpreting a difference.
> - **Not tested here:** `ImageNet-1K/22K`, `ImageNet-LT` pretraining, billion-parameter LLM pretraining, multi-node DDP, `BatchNorm` or small-batch (`B ≤ 32`) time-series sweeps, or final test-split predictive/autoregressive JEPA rankings.
> - **Zero paired neural training.** Each text-benchmark ridge map uses 2,000 fit pairs, 1,024 validation pairs, zero calibration pairs and 1,024 separate test pairs. The separate historical studies and decoding experiments used different protocols.
> - **"Zero-sweep"** means running a fixed objective configuration without tuning loss weights for the new experiment. View construction, architecture, normalization, optimizer recipe, and readout still matter.

> - **Normalization convention:** `BN` and `LN` refer to the **hidden layers** of the MLP projector (`BatchNorm1d` vs. `LayerNorm`); the final linear output of the projector is unnormalized.
> - **Reference:** See [`docs/glossary.md`](docs/glossary.md) for metric definitions (`RankMe`, `PR_c`, `C_w` whitening, `last4`, `tan_r`, `S_inv`, etc.).

**Tags used throughout:**
- **Provenance:** `[Paper]` original published loss · `[Adapted]` published loss with our disclosed changes · `[Our formulation]` our combination of established mathematical components · `[Classical]` pre-SSL statistical baseline · `[Experimental]` controller/ablation.
- **Evidence:** `[Tested]` · `[Extrapolated]` *(not directly benchmarked here)* · `[Paper result]` *(reported by original authors)*.

---

## 1. Three Questions Every SSL Run Must Answer Separately

Across modalities, three engineering problems regularly decouple and move in opposite directions:

1. **Did the loss prevent representation collapse?** *(Rank and variance stay healthy — necessary, never sufficient.)*
2. **Did the encoder preserve the information your task needs?** *(High view-agreement can coexist with erasing minority or fine-grained factors.)*
3. **Can your downstream readout actually extract that information?** *(Linear probes, raw cosine k-NN, whitened k-NN, cross-modal Procrustes, and generative decoders can rank the exact same encoders in opposite orders.)*

### Choosing a training projector

Compute the SSL loss on the projector output and keep the encoder features available for evaluation. **Choose the head using the downstream performance of the features you will deploy.**

- **Start with three linear layers.** `[Tested]` Our standard text and vision heads use two hidden layers of width 2048 and a raw output of width 256. Hidden normalization depends on the loss. For pretrained text, start with LayerNorm for MMSE-LW or BatchNorm for the historical SIGReg recipe. Our image baseline uses BatchNorm.
- **Vary one dimension at a time.** `[Paper result]` [Garrido et al., Table S5](https://arxiv.org/pdf/2206.02574#page=26) found that widening VICReg's hidden layers helped even at a fixed 256-dimensional output. [LeNEPA, Table 5](https://arxiv.org/pdf/2607.00958#page=7) found a benefit from adding a head to time-series models, with no further gain from increasing its capacity.
- **Select the readout separately.** `[Paper result]` [Bordes et al., Fig. 6](https://arxiv.org/pdf/2206.13378#page=9) found that changing how positive pairs were chosen could reverse the ranking of encoder and projector features. Both models trained with a projector.

See the [projector guide](docs/projectors.md) for loss-specific defaults, evidence on width and depth, and checks for a collapsing encoder behind a healthy head. The [projector theory chapter](docs/projector-theory.md) gives the conditions for removing a head, a sharp width and stability bound, the fixed-covariance MMSE optimum and checks of the gradient through the head for every loss.

---

## 2. Quick-Start Decision Guide (General → Specialized)

> **Prerequisite:** Everything below assumes you have semantic-preserving augmentations/views. On 512-sample time-series forecasting, fixed final-layer probes of all `60/60` masked multi-view runs failed to beat last-value persistence on internal BOOM (`13.13` MAE vs. best multi-view `14.92`; heavy-tailed caveat: one query accounts for `62.3%` of persistence error) `[Tested]`, so we exclude future forecasting from the multi-view protocol. When augmentations distort target semantics *(forecasting, video, world models, medical waveforms, or fine-grained spatial tasks)*, move to masked/future latent prediction (**`I-JEPA`**, **`V-JEPA`**, **`LeWorldModel`**, or shifted-pair predictive JEPA) or **`MAE`** `[Extrapolated]`. *(If you have clean known negatives for instance retrieval, start with **`InfoNCE`** / **`SimCLR`**.)*

### TL;DR: Zero-Sweep Defaults
- **One safe default across norms, warm-starts, small batches, Vision `LN`, and time-series classification / in-range frequency regression (`D ≤ 512`; P0 time-series tested at `D = 64`, wider `[Extrapolated]`):** start with **`MMSE-LW`**.
- **Wide projector (`D ≥ 1024`), unknown domain, or cheapest deterministic baseline:** start with **`CC-PR`** (`floor="exact_b1"`).
- **Balanced images from scratch (`BatchNorm`, large batch) with zero `λ` tuning:** start with **`Shared Gaussianization`** *(or tune **`SIGReg`** for peak accuracy; switch to **`Spherical log-SWD`** / **`VISReg`** on long-tail images)*.

### Decision Tree

![SSL Anti-Collapse Loss Decision Tree](assets/ssl_loss_decision_tree.png)

*[Editable vector SVG](assets/ssl_loss_decision_tree.svg) · [Generator script](scripts/build_decision_tree.py)*

### Capability Matrix *(Nine Non-Contrastive Losses)*

**Legend:** `✅` strong / reliable · `~` works with caveat (see footnotes/cards) · `❌` avoid / known failure · `?` no valid run here *(for the contrastive baseline, see [`InfoNCE`](docs/losses/infonce.md) in Section 4)*

| Loss *(general → specialized)* | Zero-Sweep | `BN` | `LN` | `B ≤ 32` | `D ≥ 1024` (cost)‖ | Pretrained Text | From-Scratch Text | Balanced Images | Long-Tail Images | `10k+` Text | `TS (UCR)`◊ | `TS (Freq. Reg.)`◊ | Raw k-NN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [**`MMSE-LW`**](docs/losses/mmse-lw.md) | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | `~` | ✅ | `?` | ✅ | ✅ | `~`* |
| [**`CC-PR`**](docs/losses/cc-pr.md) | `~`¶ | `~`† | ✅ | `~`† | ✅ | ✅ | ✅ | `~` | `~` | `?` | ✅ | `~` | ❌* |
| [**`Log-Det SNR`**](docs/losses/logdet-snr.md) | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | `~` | ✅ | `?` | ✅◊ | ✅◊ | ❌* |
| [**`Spherical log-SWD`**](docs/losses/spherical-log-swd.md) | `~`‡ | ✅ | `~`‡ | ✅ | ✅ | ✅ | `~`‡ | `~` | ✅ | `~`‡ | `~` | `~` | `~` |
| [**`Spherical log-SIGReg`**](docs/losses/spherical-log-sigreg.md) | `~`‡ | ✅ | `~` | `~`‡ | ✅ | ✅ | `~`‡ | `~` | ✅ | ❌‡ | `~` | `~` | ✅ |
| [**`Shared Gaussianization`**](docs/losses/shared-gaussianization.md) | ✅ | `~` | ❌◊ | ❌ | ✅ | ❌ | ❌ | ✅ | `~` | `?` | `~`◊ | `~` | ✅ |
| [**`SIGReg`**](docs/losses/sigreg.md) | ❌ | ✅ | ❌ | ❌ | ✅ | `~` | `~` | ✅ | `~` | `?` | `~` | ✅ | ✅ |
| [**`VISReg`**](docs/losses/visreg.md) | ❌ | `~`§ | `~`§ | `~`§ | ✅ | `~` | `?` | `~`§ | ✅§ | `?` | `~` | ✅ | ✅§ |
| [**`Angular Log-MMD`**](docs/losses/angular-log-mmd.md) | `~` | ✅ | ❌ | `~` | `~`‖ | ✅ | ✅ | `~` | `?` | `?` | `~`◊ | `~` | `~` |

- *\* **Raw k-NN:** `CC-PR` and `Log-Det SNR` lag on raw `BN` image cosine k-NN, but train-fitted z-scoring / 2-crop augmentation-noise whitening (`C_w`) recovers `+5.30` to `+6.64 pp` without retraining. `MMSE-LW`'s `~` is specific to balanced `BN` images (`85.35%`); it leads raw k-NN on Vision `LN` (`86.37%` at `B=256`, `87.13%` at `B=32`) and ties `Spherical log-SWD` on `Galaxy10` (`73.79%` vs. `73.51%`).*
- *† **`CC-PR` + `BN`:** Strong on warm-start `BN` and large-batch images, but showed scratch `BN` failures at `D/B = 8` (`B = 32, D = 256` at `0.98%` and `B = 128, D = 1024` at `7.23%` orig / `24.41%` ext, seed 42) under `floor="inv_d"` (use `LN` or verify `exact_b1` there). Small-batch column tested at `B = 32, D = 256` (Vision `LN B=32` is seed 42, 200 ep, `lr = 3.5e-4`).*
- *¶ **`CC-PR` Zero-Sweep:** Fixed `p = 0.5` needs no `λ` sweep; shipped `"exact_b1"` (`1/(B−1)`) is the primary analytical default across warm `LN B=32` (`69.53%`), scratch `LN B=32` (`65.53%` orig / `68.65%` ext), wide `LN D=1024 B=32` (`64.16%`), and Vision `LN B=32` (`84.41%` vs. `23.95%` `inv_d`), though `const_tan_bd` slightly edged it at scratch `LN B=32` (`65.92%` / `68.85%`) and fixed `0.01` edged it at scratch `LN D=1024 B=128` (`66.80%` vs. `65.53%`).*
- *‡ **Spherical log-losses** use no additive `λ`. Start with `p = 0.5` for images, warm-start text and `20k` scratch `LN`; validate both `0.25` and `0.50` for short scratch `BN` text (where `Spherical log-SIGReg` remains viable at `61.18–63.82%` orig / `68.1–68.2%` ext). In the `20k`-step scratch `LN` runs of our text benchmark, `Spherical log-SWD` led `Spherical log-SIGReg` in all 9/9 recipes (while `Spherical log-SIGReg` fell to `22.31%` ext on base and `1.46%` orig / `2.00%` ext near-chance final-layer cross-modal retrieval on adjacent 25% twins, with residual L4 technical-to-plain text retrieval `15.53% / 19.24%`); pooled across both spherical losses, only `4/36` unadjusted paired 95% intervals on the extended grid lay entirely above zero vs. untrained/TF-IDF controls (`10/36` positive point estimates; base 20k `SWD` `45.75%` was unresolved vs. untrained `47.51%` and TF-IDF `46.78%`, while `50%` singletons reached `50.98%`, `+3.47` / `+4.20 pp`).*
- *§ **`VISReg`:** Strong peak linear accuracy on long-tail images and strong `1:1:1` raw k-NN (`89.22% last4 / 90.14% L12`), with [every-epoch monitoring showing temporary online probe drawdowns of 14–70 pp in all eight runs](docs/losses/visreg.md#online-probe-history). Text benchmark runs cover warm-start `BN` only (`LN` reflects P0 time series; small-batch `B=32` reflects warm `BN` text; scratch text was not run).*
- *‖ **`D ≥ 1024 (cost)`:** Reflects $O(D)$ computational scaling; empirical quality at `D = 1024` was tested on text `CC-PR` (`D ≥ 1024` images are `[Extrapolated]`). `Angular Log-MMD` scales as $O(V B^2 D)$ — linear in $D$ when $B \le 256$, but quadratic in batch size ($B \ge 512$).*
- *◊ **Time Series (`TS (UCR)` classification & `TS (Freq. Reg.)` in-range sine-frequency regression):** From the 72-run LeJEPA P0 companion study (`ViT-XS`, `LN`, `D = 64`, `B = 256`, `V = 3` — 1 full + 2 masked local views, `n_global = 1` for anchor-configurable losses — 5k steps, seeds `42 / 43`, fixed final-layer mean; see [benchmarks/README.md](benchmarks/README.md#time-series-companion-study-p0); `BN`, `B ≤ 32`, and `D > 64` TS sweeps remain open). Rankings are conditional on a shared fixed optimizer and `1.0` gradient clip (`Log-Det SNR`, `Spherical log-SWD`, `Spherical log-SIGReg`, and `Angular Log-MMD` clipped `100%` of steps across their 6 native arms; `InfoNCE` `97.8%`; `SIGReg` `28.3%`; `CC-PR` `27.7%`; `MMSE-LW` `16.4%`; `VISReg` `1.7%`; `Shared Gauss` `1.6%`). On mixed UCR, the top group is `Log-Det SNR` (`89.53% / 93.06%`), `InfoNCE` (`91.20% / 90.75%`), `MMSE-LW` (`91.11% / 90.16%`), and `CC-PR` (`90.70% / 89.88%`) — order unresolved with two seeds; `MMSE-LW`'s gains over raw linear (`88.01%`) remain uncertain (`+3.10 [−0.60, 7.32]` and `+2.15 [−3.17, 7.28] pp`). Mixing synthetic+real data lifted `MMSE-LW` (`+4.36 / +3.11 pp`) and `Log-Det SNR` (`+4.06 / +4.15 pp`), whereas `Angular Log-MMD` (`84.86% / 85.65%`) was the only tested recipe negative at **both seeds** (`−2.38 / −1.77 pp` at 5k; exposure-matched 2.5k CIs include zero; P0 had no `BN` arm). On in-range sine-frequency regression (512 held-out sines, MAE ↓ vs. `random_init` `14.16 / 13.52 Hz`), `MMSE-LW` (`5.81 / 4.63 Hz`) and `Log-Det SNR` (`5.78 / 5.74 Hz`) lead clearly, followed by `VISReg` (`6.39 / 5.85 Hz`) and `SIGReg` (`6.79 / 6.43 Hz`), ahead of `CC-PR` (`7.71 / 7.89 Hz`), `InfoNCE` (`8.50 / 8.36 Hz`), and `Spherical log-SWD` (`9.83 / 9.52 Hz`) — note `MMSE-LW` still trailed `InfoNCE` on trend slope (`0.6245/0.6367` vs. `0.5815/0.5930`), `catch22` on `>170 Hz` extrapolation, and `random_init` under 0 dB Gaussian noise. Two P0 geometry nuances: `Shared Gaussianization` did **not** collapse under P0 `LN` (`Proj RankMe 44.3/64`, `1.6%` clip), while real-only `Log-Det SNR` concentrated projector variance along 1D on the OOD sine diagnostic (see Silent Failure #7).*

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
- **Reading the loss at small batches.** With 32 objects and 256 features, MMSE has a lower bound of $1-31/256\approx0.879$, even with `shrink=True`. More crops leave this bound unchanged. A loss near 0.9 alone tells you little about collapse. [Check centroid spread, `alpha_lw` and `mu_w`](docs/losses/mmse-lw.md#what-shrinkage-cannot-fix).
- **Why it helps fast iteration:**
  - **Projector normalization.** [Tested] In the [warm sweep](benchmarks/experiments/text-paramfree-sweep/summary.md), MMSE-LW reached 73.83% with BN and 73.24% with LN. Historical half-range SIGReg scored 61.33% and 37.89%. On real `ImageNette` with a **`LayerNorm` projector (`B = 256`)**, `MMSE-LW` leads clearly (`85.56%` L2, `86.37%` raw k-NN — beating `SIGReg LN` `83.07% / 81.21%`, `CC-PR LN` `80.55% / 78.97%`, and `Shared Gaussianization LN` `71.51% / 65.75%`).
  - **Zero clipping across the warm MMSE-LW text sweep and small-batch scratch text** (`0.005%` on balanced `BN` images, `0.00%` on `LN B=32` images; note `16.4%` clip on time-series P0 `LN D=64`).
  - **Small batches.** [Tested] With 32 objects and eight views, [text retrieval](benchmarks/experiments/text-scratch-b32-singularity/summary.md) reached 65.72% with shrinkage versus 0.98% without it. On **real `ImageNette` (`LN`, `B = 32, V = 4`, `B·V − 1 = 127 < D = 256`, 200 ep, `lr = 3.5e-4`, seed 42)**, `MMSE-LW` hit **`86.11%` L2 / `87.13%` raw k-NN (`0.00%` clip)** while unshrunk MMSE (`shrink=False`) froze at **`49.78%` L2 / `30.32%` raw k-NN** (indistinguishable from `random_init` `50.25% / 32.05%`).
  - **Time-series classification & in-range frequency regression (P0, `LN`, `D=64`):** Among the strongest mixed UCR results (`91.11% / 90.16%`, alongside `InfoNCE` `91.20% / 90.75%`, `Log-Det SNR` `89.53% / 93.06%`, and `CC-PR` `90.70% / 89.88%`; `+4.36 / +3.11 pp` mixed vs. real) and lowest two-seed mean in-range sine-frequency MAE (`5.81 / 4.63 Hz` vs. `InfoNCE` `8.50 / 8.36 Hz` and `random_init` `14.16 / 13.52 Hz`). On rare spikes, mean pooling trails `InfoNCE`, while the dev-selected event readout (`max-abs` patch deviation + logistic `C=10`) lifts `MMSE-LW` by `+20.38 / +17.94 pp` to `78.31 / 75.21` (`76.73 / 75.75` at fixed `C=1`; see Silent Failure #4). Note negative P0 slices: trailed `InfoNCE` on trend slope, `catch22` on `>170 Hz` extrapolation, and `random_init` under 0 dB Gaussian noise.
  - **Solid long-tail images without drawdowns:** On 400-ep `Galaxy10 DECaLS` (`BN`), `MMSE-LW` reaches `79.48%` L2 / `77.04%` Macro-F1 / `73.79%` raw k-NN (`74.63%` $C_w$ k-NN), with `0/2` pre-LN spikes and `0/2` drawdowns above 10 pp on 50-ep telemetry (within ~1–2 pp of `Spherical log-SWD` / `VISReg`).
- **Knobs & constraints:** Keep projector width **`D ≤ 512`** (`O(D³)` `fp64` Cholesky cost: `~4.5 ms/step` on text shapes; live 400-ep `ViT-S/8` epoch wall-clock `8.36 s/ep` matched `SIGReg` `8.46 s/ep` at `D = 256`, though a standalone microbenchmark showed a `39 ms` outlier on `B=256, V=4`).
- **Watch-outs:** On 400-epoch balanced `BN` images (`ImageNette`), `MMSE-LW` leads early (ep 100: `86.8%` vs. `84.3%` `SIGReg`) and at early layers (`L3/L6`), then plateaus at `L9→L12`, finishing `-2.00 pp` behind `SIGReg` on linear probe (`89.02%` vs. `91.02%`) and `-3.52 pp` on raw k-NN (`85.35%` vs. `88.87%`). Finalized readout forensics confirmed neither MLP/patch probes (`-0.11 pp` difference-in-differences) nor val-selected spectral filters (`-0.50 pp`) close this gap, and pre-LayerNorm residual extraction (`norm=False`) exposed `>3×` patch-norm outlier spikes in `MMSE-LW` (absent in `SIGReg`/`Shared Gaussianization`/`CC-PR`). Long-horizon (`10k+`) text and generative decoding remain `[Extrapolated]`.
- **Evidence:** `[Tested]` across warm-start and from-scratch text, `ImageNette` (`BN`, `LN`, `B = 32`), `Galaxy10 DECaLS`, and Time Series (P0, `LN`, `D = 64`).

<details>
<summary>Math & Literature Provenance (Pillai's Trace + Object-Clustered Shrinkage)</summary>

- **Classical ancestor:** Algebraically $\mathcal{L}_{\text{MMSE}} = \frac{1}{D}\mathrm{tr}((\tilde{\Sigma}_W + S_B)^{-1}\tilde{\Sigma}_W) = 1 - \frac{1}{D}\mathrm{tr}((\tilde{\Sigma}_W + S_B)^{-1}S_B)$, a normalized **Pillai-type trace** (Pillai 1955, classical MANOVA; note normalized covariances differ from raw scatter matrices by $V/(V-1)$, and $S_B$ retains $\sim \Sigma_W/V$ view-noise leakage). Using generalized within/between eigenvalues as a neural loss also appears in **DeepLDA** (Dorfer, Kelz & Widmer, ICLR 2016) and connects to W-MSE (`arXiv:2007.06346`) and CorInfoMax (`arXiv:2209.07999`).
- **Our synthesis:** Treating each object + its $V$ views as one statistical cluster for Ledoit–Wolf-style shrinkage on $\Sigma_W$ only ($S_B$ never shrunk; $\alpha_{\text{LW}}$ detached; $\mu_w = \mathrm{tr}(\Sigma_W)/D$ kept differentiable; $O(BV^2D)$ Gram computation; `fp64` Cholesky retry ladder).
- **Symmetry:** With invertible total covariance, the idealized unshrunk zero-jitter MMSE is $\mathrm{GL}(D)$-invariant (plus common translations); adding isotropic shrinkage $\mu_w I$ breaks full $\mathrm{GL}(D)$ while keeping translation, $O(D)$, and global scale invariance of the scalar loss (via scale-equivariant shrinkage, while absolute floors remain inactive; `global_rad_frac ≈ 0`, `per_sample_rad_frac > 0`).
- **Two rank boundaries:** $\mathrm{rank}(\Sigma_W) \le B(V-1)$, $\mathrm{rank}(S_B) \le B-1$ (this upper bound is independent of the number of views), and $\mathrm{rank}(\Sigma_{T,\text{raw}}) \le BV-1$ (singular for $BV-1 < D$). As jitter vanishes with shrinkage disabled, full row rank of the stacked contrasts gives the [MMSE limit](docs/losses/mmse-lw.md#woodbury-and-rank-boundaries) $1-(B-1)/D$. The [ideal Log-Det loss](docs/losses/logdet-snr.md#rank-gain-and-divergence) diverges exactly when adding $S_B$ increases rank.
</details>

---

### Card 2: [`CC-PR`](docs/losses/cc-pr.md) (Coherence Capital) `[Adapted]` — Cheapest Cross-Domain Fallback & Wide Projectors

- **Use when:** You want one deterministic 10-line loss across an unknown domain, a wide projector (`D ≥ 1024` where `O(D³)` matrix solves are slow), or a starting point for the separate historical soft-prefix decoding task.
- **How it works:** Normalizes embeddings onto the unit sphere above the norm floor and combines cross-view cosine alignment with average squared pairwise cosine between different examples inside logarithms (`-log(max(I_inv, 1e-6)) + 0.5 * mean_v log(M2_v + floor)`). Scaling spread alone gives an approximately constant loss shift when spread `≫ floor`. Near isotropy the floor controls the [gradient weights](docs/glossary.md#spherical-log-coupling). Using a batch-aware floor (`"exact_b1"` = `1/(B−1)` default, or `"inv_min_bd"` = `1/min(B, D)`) damps the spread coefficient at small `B` without lowering `p`.
- **Why it helps fast iteration:**
  - **Deterministic, zero SVD, zero random projections:** `O(VBD·min(B, D))`.
  - **Separate historical study of soft-prefix generative decoding (`LN`, `floor=1/D`):** `44.64%` unseen-style Macro-F1 (`+3.82 pp` vs. `SIGReg`, `+7.39 pp` vs. `bge-large`, noting `bge-large` kept higher strict counterfactual accuracy `30.53%` vs. `26.67%`).
  - **Batch-aware floor.** [Tested] In the [warm LN sweep](benchmarks/experiments/text-ccpr-floor/summary.md) at batch size 32, shipped `"exact_b1"` (`1/(B−1)`) raised recall from 55.86% (`inv_d`) to **69.53%** (`inv_min_bd` reached 67.19%). On **real `ImageNette` (`LN`, `B = 32 < D = 256`, 200 ep, `lr = 3.5e-4`, seed 42)**, `floor="exact_b1"` reached **`84.41%` L2 (`4.2%` clip)** whereas `floor="inv_d"` collapsed to **`23.95%` L2 (`100%` clip, `-60.46 pp`, far below `random_init` `50.25%`)**.
- **Watch-outs:**
  - **Never lower `p` to calm small-batch noise** — lowering `p` weakens anti-collapse globally (triggered total rank-1 collapse at `5.1%` in our historical reduced-`p` protocol). Adjust the **floor**, not `p`.
  - **Avoid `BatchNorm` on scratch runs when `D/B = 8` under `floor="inv_d"`** (`B = 32, D = 256` at `0.98%` and `B = 128, D = 1024` at `7.23%` orig / `24.41%` ext, seed 42; use `LayerNorm` or verify `exact_b1` before running `BN`).
  - **2nd-order only → check raw k-NN:** On `BN` images (`floor=1/D`), `CC-PR` lags `SIGReg` on raw cosine k-NN (`82.47%` vs. `88.87%`), **but train-fitted z-scoring + 2-crop augmentation-noise whitening (`C_w`) recovers `+6.64 pp` to `89.11%`** without retraining. Under `LN B=256` on `ImageNette`, `CC-PR (exact_b1)` scores `80.55%` L2 (`-5.0 pp` vs. `MMSE-LW LN`).
- **Evidence:** `[Tested]` on text, images (`BN`, `LN`, and `B = 32` `exact_b1` vs. `inv_d`; wide-`D ≥ 1024` images remain `[Extrapolated]`), and Time Series (P0, `LN`, `D = 64`).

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
  - **Matches `SIGReg` (`λ=0.02`, official minimal-example default) on 400-epoch `ImageNette` with zero `λ`:** `90.75%` vs. `91.02%` frozen L2 (`-0.27 pp`, 95% CI `[-0.80, +0.27]`), `90.88%` vs. `90.55%` SGD, `89.27%` vs. `88.87%` raw k-NN (`last4`), and `91.18%` MLP probe.
  - **Fast and scales linearly in width `D`:** `~1.6–3.6 ms/step`, `0.06%` clipping, zero patch-norm outlier spikes (`0 / 3,925` images `>3×`).
- **Watch-outs:**
  - **Requires `BatchNorm` + large batch even on images:** Switching the projector from `BN` to `LN` on `ImageNette` (`B = 256`) drops `Shared Gaussianization` by **`-19.24 pp` L2 (`90.75% → 71.51%`)** and **`-23.52 pp` raw k-NN (`89.27% → 65.75%`)**, and `LN B=32` drops further to **`59.59%` L2 / `51.46%` raw k-NN**.
  - **Long-tail images (`Galaxy10`, `BN`):** Runs stably (`0/2` spikes, `0.04%` clip, `0/2` drawdowns on 50-ep checks), reaching `79.09%` L2 / `76.38%` Macro-F1 / `71.57%` raw k-NN — slightly behind `Spherical log-SWD` (`80.36%` / `79.11%` F1).
  - [Check view agreement and rank separately](docs/losses/shared-gaussianization.md#diagnosing-view-disagreement-and-collapse). Crops can cancel within one example, and perfectly aligned crops can still point in the same direction across all examples. Keep the U-statistic unclamped.
- **Evidence:** `[Tested]` on `ImageNette` (`BN`, `LN`, `B = 32`), `Galaxy10 DECaLS` (`BN`), [warm text](benchmarks/experiments/text-paramfree-sweep/summary.md) and [scratch text](benchmarks/experiments/text-scratch-b32-singularity/summary.md), and Time Series (P0, `LN`, `D = 64`).

<details>
<summary>Math & Literature Provenance (Zhao et al., arXiv:2610.10299)</summary>

- **Original paper:** Zhao, Chen, Zhang, Zou & Che (Oct 2026), *Shared Gaussianization*, `arXiv:2610.10299` (two-view construction, random $\chi_D$ radius on the unnormalized mean of unit-normalized views $\bar{u}_b$, unclamped off-diagonal U-statistic, and nuisance-preference analysis).
- **Our adaptation:** Extended to $V > 2$ views with symmetric trapezoidal Epps–Pulley quadrature on `[-3, 3]` (`17` nonnegative knots on `[0, 3]`, equivalent to a `33`-knot symmetric grid, `M=1024`, `batch_scale=1.0`, `fp64` internal, optional independent RNG generators). Note: the raw off-diagonal estimator is unbiased for this discretized quadrature objective for iid observations (not literally matching Zhao et al.'s Monte Carlo frequency sampling; `BatchNorm` can couple samples). Complexity: $O(VBD + BDM + BMK)$.
</details>

---

## 4. Part II — When Tuning or Specialized Objectives Are Worth It

### Peak Balanced From-Scratch Images → [**`SIGReg`**](docs/losses/sigreg.md) (LeJEPA, `λ = 0.02`) `[Paper | Tested]`
- **When to switch:** Balanced natural images, `BatchNorm`, high batch (`B ≥ 256`), and you care about peak frozen linear (`91.02%`), MLP (`91.63%`), and $C_w$-whitened k-NN (`90.82%` val-selected / `91.08%` hindsight-best) with zero patch-norm outliers.
- **Why:** All-order 1D-sliced Gaussian regularization keeps the top-layer spectrum compact (`L12 PR ≈ 35` vs. `92` for `MMSE-LW`), aligning well with coarse object classes; `λ = 0.02` worked out-of-the-box on `ImageNette`.
- **Why not universal:** Scales its penalty by batch size `B` (shifting optimal `λ` across batch sizes and risking zero-norm collapse at small `B`), degrades **`-7.95 pp` under `LayerNorm` on `ImageNette`** (`91.02% → 83.07%` at `B = 256`, `80.43%` at `B = 32`, `PR_c = 7.1`), and watch integration range across codebases (`[-3, 3]` vs. `[0, 3]` differs by a factor of `2×`!).

### [`VISReg`](docs/losses/visreg.md) (`λ = 0.6`) — Tuned Gaussian Matching for Long-Tail Images `[Paper | Tested]`
- **What it is:** A Euclidean Gaussian-matching objective (Wu et al., `arXiv:2606.02572`) that splits regularization into three explicit terms — per-dimension centering, scale restoration (flat below the standard deviation floor), and 1D Sliced 2-Wasserstein shape matching with `stop_grad(σ)` (`scale : shape : center` = `1:1:1` or shape-heavy `0.5:2:0.5`).
- **When to pick it:** Skewed / long-tail image datasets (`Galaxy10`, `ImageNet-LT`, medical/wild imagery) where clustering methods like `DINO` collapse (`5.1%` vs. `35.1%` for `VISReg` on `ImageNet-LT`, `[Paper result]`), and you want high linear probe accuracy (`80.92 ± 2.35%` on `Galaxy10`, unresolved vs. `Spherical log-SIGReg` `80.55%`) and are willing to tune `λ` and component weights.
- **Watch-out:** [Every-epoch monitoring](docs/losses/visreg.md#online-probe-history) found online probe drawdowns above 10 pp in 8/8 `VISReg` and 3/4 `SIGReg` runs. All regained their previous peak. A post hoc five-epoch rolling median reduced the counts to 3/8 and 1/4. In a [separate two-seed ImageNette pilot](docs/losses/visreg.md#four-crop-ablation), differentiating through the shape denominator reduced the largest drop in both pairs. Keep `std.detach()` for paper fidelity.

### [`Spherical log-SWD`](docs/losses/spherical-log-swd.md) (`p = 0.5, f = 0.01`) — Zero-`λ` Stability for Long-Tail Images & Long Runs `[Our formulation | Tested]`
- **What it is:** Above the norm floor, projects each embedding onto $\sqrt{D}\,S^{D-1}$. Each view matches sorted 1D projections to standard normal quantiles. The loss is $-\log\max(I_{\text{inv}},10^{-6}) + \frac pV\sum_v\log(\mathrm{SWD}_v^2 + 0.01)$. Because `SWD²` has no zero-clamping step, it avoids the clamp-induced gradient suppression of `Spherical log-SIGReg`.
- **When to pick it:**
  - **Long-tail images without tuning `λ`:** Transferred zero-retune from text to `Galaxy10` with **0/2 online drawdowns above 10 pp** (`0/4` across both image datasets), posting the highest observed class-balanced **Macro-F1 (`79.11%`)** and strong **k-NN (`73.51%`, tied with `MMSE-LW` `73.79%`)** (linear top-1 `80.36%`, within `< 1.5 pp` of `VISReg` `80.92%`, `Log-Det SNR` `79.80%`, and `MMSE-LW` `79.48%`).
  - **Long scratch runs.** [Tested] At 20,000 steps on our base text corpus, spherical log-SWD reached 40.72% versus 22.17% for spherical log-SIGReg across two seeds. The [wider grid](benchmarks/text/results-v2.md) gave 45.75% and 22.31%, with an untrained backbone at 47.51%.
- **Watch-out.** Validate the exponent on the actual readout. On balanced images, raw cosine k-NN (`86.57%`) trails `Spherical log-SIGReg` (`88.20%`) and `SIGReg` (`88.87%`).

### [`Spherical log-SIGReg`](docs/losses/spherical-log-sigreg.md) (`p = 0.5, f = 0.01`) — Spherical Characteristic-Function Alternative `[Our formulation | Tested]`
- **What it is:** Same spherical log-ratio skeleton as `Spherical log-SWD`, but replaces sorted 1D quantile matching (`SWD²`) with an off-diagonal 1D **Epps–Pulley characteristic-function test** (`EP_unb`, clamped $\ge 0$ per view) on $\sqrt{D}\,S^{D-1}$. Closely related to **SPHERE-JEPA / SUSReg** (`arXiv:2605.26900`) and **PolarReg** (`arXiv:2611.31216`), differing via log-ratio coupling rather than additive `λ`.
- **How it differs from `Spherical log-SWD` (when to pick which):**
  - **Prefer `Spherical log-SIGReg`** when you care about **raw cosine k-NN on balanced images** (`88.20%` vs. `86.57%` on `ImageNette`; `80.55%` L2 & `73.25%` k-NN on `Galaxy10`, `0/4` online drawdowns above 10 pp across both image datasets).
  - **Compare both losses** for text. [Tested] The short pretrained comparison remained inconclusive. [Long scratch comparisons](benchmarks/text/results-v2.md) favored SWD under both evaluation grids.
- **Watch-out.** The short scratch result for the exponent depends on the penalty grid. Compare 0.25 and 0.50 on validation.

### Whitened / Spectral k-NN Readouts → [**`Log-Det SNR`**](docs/losses/logdet-snr.md) (Wilks' $\Lambda$ + Cluster LW) `[Our formulation | Tested]`
- **When to switch:** When your downstream pipeline allows fitting a cheap unsupervised feature transform (z-scoring or 2-crop augmentation-noise whitening $C_w$) on frozen training embeddings.
- **Why:** Unlike bounded `MMSE-LW`, `Log-Det SNR` continues rewarding high-SNR directions logarithmically. On balanced images, its raw k-NN looked poor (`83.11%`), **yet train-fitted $C_w$ / PCA whitening lifted it by `+5.30 pp` to `88.41%`**, flipping it cleanly ahead of `MMSE-LW` (`86.80%`). On `Galaxy10` long-tail images it reached **`79.80%` L2 / `77.75%` Macro-F1 / `75.00%` $C_w$ k-NN** with `0/2` spikes and `0/2` drawdowns on 50-ep telemetry. On time-series P0 (`LN`, `D = 64`), it matched `MMSE-LW` on UCR (`89.53% / 93.06%`) and continuous frequency regression (`5.78 / 5.74 Hz`), though real-only training concentrated projector variance on an OOD sine diagnostic (see Silent Failure #7). Watch late gradient clipping (`11.2%` on `ImageNette`, `12.0%` on `Galaxy10` s42) and `>3×` pre-LN patch outliers on `ImageNette`.

### Deterministic Higher-Order Spread (Moderate `BN` Batch `B ≤ 256`) → [**`Angular Log-MMD`**](docs/losses/angular-log-mmd.md) (`t = 2/3`) `[Our formulation | Tested]`
- **When to switch:** You want deterministic, slice-free higher-order angular uniformity on `BatchNorm` at `B ≤ 256` (`70.12%` warm `BN B=128`, `60.35%` warm `BN B=32`). On 400-ep `ImageNette` (`BN, B = 256`), it reached **`87.70%` L2 / `86.72%` raw k-NN / `88.49%` z-std k-NN** (`3.3%` clip — stronger raw k-NN than `CC-PR`, `Log-Det SNR`, and `MMSE-LW`, though `-3.3 pp` L2 behind `SIGReg`). Uses the Wang & Isola (`2020`) Gaussian kernel with `t = 2/3` and exact closed-form uniform baseline subtraction (`log_eps = 0.01`).

### Outside Multi-View Invariance (No Clean Augmentations or Clean Negatives Available)
- **Augmentations distort target semantics** *(forecasting, video, world models, or waveforms whose views distort the target label)*: Use **masked/future latent prediction (`I-JEPA`, `V-JEPA`, `LeWorldModel` [`arXiv:2603.19312`])** or **masked reconstruction (`MAE`)** instead of multi-view invariance. `[Paper | Extrapolated]`
- **Clean negatives available / instance-level retrieval (and mean-pooled rare events on time series):** Use **contrastive [`InfoNCE` / `SimCLR`](docs/losses/infonce.md)** (or pairwise sigmoid **`SigLIP`** when paired multimodal supervision is available). On our 10-class `ImageNette` benchmark (`tau = 0.1`, `BN, B = 256`), `InfoNCE` reached **`88.17%` L2 / `85.26%` raw k-NN / `88.17%` $C_w$ k-NN** (`0` spikes, `57%` clip) — trailing `SIGReg` (`91.02%`) and `Shared Gaussianization` (`90.75%`) by `~2.6–2.9 pp`, consistent with false-negative collisions when class count is small. On time-series P0 (`LN`, `D = 64`), `InfoNCE` was in the top UCR group (`91.20% / 90.75%`), led **mean-pooled** rare-spike detection (`67.70 / 68.17` Macro-F1), and lowered trend-slope MAE (`0.5815 / 0.5930` vs. `MMSE-LW` `0.6245 / 0.6367`), while clearly trailing `MMSE-LW` and `Log-Det SNR` on in-range sine-frequency regression (`8.50 / 8.36 Hz` vs. `5.81 / 4.63 Hz` and `5.78 / 5.74 Hz`).

---

## 5. Seven Silent Failures That Can Invalidate an Experiment (and How to Catch Them)

1. **Eight views of one example are still one example (small-batch covariance degeneracy):** In our run with `B = 32` distinct objects, `V = 8` crops and a `D = 256` projector, the unshrunk **MMSE/Pillai** covariance loss approached a near-constant with negligible learning signal (`0.98%` retrieval; reproduced on Vision `LN B=32`, seed 42, in Card 1 alongside `CC-PR inv_d` in Card 2) without throwing a `NaN`. With full row rank of the stacked contrasts, the ideal unshrunk log ratio diverges as jitter vanishes. *Check:* compare `B × V` and `B` against `D`; use cluster shrinkage (`MMSE-LW`), spherical `CC-PR` (`floor="exact_b1"`), or shrink `D`.
2. **A healthy projector can send conflicting gradients back into the encoder (`BN` vs. `LN`):** In earlier gradient diagnostics under `LayerNorm`, `SIGReg` variants looked fine on projector metrics yet sent updates that locally *worsened* view agreement at backbone Layer 12 (negative invariance descent $S_{\text{inv}} = 1 + \rho c < 0$). *Check:* always verify `BN` vs. `LN` explicitly, or log top-layer invariance descent $S_{\text{inv}}$.
3. **High effective rank (`RankMe`) and early-layer leads do not guarantee final-layer superiority:** On 400-ep images, `MMSE-LW` hit projector `RankMe = 246/256` (backbone `L12 RankMe = 286.8/384`) and led `SIGReg` at `L3`/`L6` (`+2.75 pp` at `L3`), yet plateaued from `L9 → L12` (`+0.27 pp` vs. `+2.50 pp`) and finished `2.00 pp` behind `SIGReg` (projector `RankMe = 64/256`, backbone `193.3/384`). *Check:* always log `random_init`, classical controls, and intermediate layers (`L3/L6/L9/L12`, `L4/L8/L12`).
4. **Raw evaluation metrics can misrank healthy encoders:**
   - **Lexical overlap & intra-modal ceiling saturation:** `[Tested]` On our synthetic text benchmark, `109/175` trained runs reached `≥ 99%` technical-to-plain Recall@10, and the untrained small encoder reached `85.50%`. Compare against an untrained encoder and a training-only word baseline on the same gallery.
   - **k-NN, event-pooling & attention-sink traps:** Train-fitted z-scoring / 2-crop $C_w$ whitening lifted `CC-PR` image k-NN by **`+6.64 pp`** (`82.5% → 89.1%`) and `Log-Det SNR` by **`+5.30 pp`** (`83.1% → 88.4%`) without retraining. On time-series rare spikes (P0), a brief excursion may contribute little to a temporal mean: switching from fixed mean pooling (`C=1`) to the dev-selected readout (`max-abs` patch deviation + logistic `C=10`) lifted `MMSE-LW` by **`+20.38 / +17.94 pp`** (`57.93 / 57.28 → 78.31 / 75.21` Macro-F1; isolating pooling at fixed `C=1` still gave `76.73 / 75.75`, `+18.80 / +18.47 pp`, vs. matched random features `52.81 / 54.51`; dev-selected `InfoNCE` reached `66.88 / 76.66`, reversing on seed 43), while degrading median frequency MAE across 60 fixed-penalty arms (`8.25 → 18.59 Hz`) — check task-matched pooling before changing the loss. On two tested pre-RMSNorm causal `Qwen3` models, token-0 attention sinks took `94%–99.9%` of energy; dropping token 0 gained `+14.9–27.6 pp` over raw mean, and per-channel z-scoring of plain mean added another `+3.5–8.2 pp` while staying safe post-RMSNorm.
   - **Linear-readout / Ridge grid-truncation & heavy-tail trap:** Every probe or Ridge score evaluates the **representation and fitted map together**. In the [synthetic text benchmark](benchmarks/text/results-v2.md), `171/175` trained models hit the lower boundary of the original Ridge grid (`α = 0.1`). Extending down to `1e-6` changed `136/175` selections and flipped the sign of `7/50` paired comparisons. Five runs still reached the lower boundary. Similarly, in an internal heavy-tailed time-series forecasting screening (artifacts not published here), pairing a fixed Ridge penalty with extreme target outliers inverted the `RankMe`–MAE correlation so a collapsed encoder appeared best, whereas 5-fold GroupKFold CV-tuned regularization restored the expected negative correlation. *Check:* if models pile up at a probe or Ridge grid boundary, expand the grid until validation optima are interior (flagging any remaining boundary hits), inspect target tails/robust transforms, run step-0 and lexical (`TF-IDF`) controls on the **same** grid, and verify fitted linear maps with a target-permutation check. On warm-start text, `MMSE-LW` (`73.8%` `BN` / `73.2%` `LN`) and `Log-Det SNR` (`71.8%` / `72.95%`) kept interior optima at `α = 0.1` **on the extended grid** and led on both grids (while on small-batch scratch `LN`, both still benefited from extending to `α = 0.01`).
5. **Post-LayerNorm hides residual-stream outlier spikes:** On frozen `ViT-S/8`, `MMSE-LW` and `Log-Det SNR` developed `>3×` patch-norm spikes at `L9–L12` (`4–206 / 3,925` images vs. `0` in `SIGReg`/`Shared Gaussianization`/`CC-PR`), yet reading post-LayerNorm (`norm=True`) compressed all ratios near `1.0` and reversed the sign. *Check:* inspect pre-normalization residual streams (`norm=False`) when debugging token/patch anomalies.
6. **Scale-invariant losses still drift in effective step size:** Even with zero radial gradient, angular step size scales as `~η/‖z‖²` under SGD (closer to `1/‖z‖` under AdamW). In our image runs, projector norms drifted **`5.5–5.75×`** across arms — a **`30–33×`** idealized SGD factor. And an open-loop replay of another seed's recorded weight trajectory captured `93–95%` of a closed-loop gradient-ratio controller's gain (`+0.18 pp` from live feedback), suggesting weight schedules matter more than live per-batch control.
7. **A 1D-concentrated or low-rank projector can hide behind a healthy backbone AND high 1-NN accuracy:** In time-series P0 (`LN`, `D = 64`), real-only BOOM-trained `Log-Det SNR` concentrated **`99.45%` / `99.52%`** of centered projector variance into its first eigenvector (`Proj RankMe = 3.51 / 3.50` vs. healthy backbone `49.5 / 50.8`) on an out-of-domain 256-sine diagnostic — yet projected 1-NN still classified **`93.0% / 91.4%`** correctly (mixed training kept `Proj RankMe = 34.4 / 33.1`; real-input geometry was not measured separately). Similarly, on warm `LN` `Shared Gaussianization` in our text benchmark, backbone `RankMe` stayed `219.98` while projector `RankMe` fell to `11.26`. *Check:* log `RankMe` and top-eigenvector variance share **separately** for backbone and projector on both in-domain and OOD slices — never infer projector isotropy from 1-NN accuracy, or backbone collapse from projector rank alone.

---

## 6. Minimal Diagnostic Checklist (Investigation Prompts, Not Rigid Cutoffs)

Before trusting a new SSL run, log:
1. **`random_init` + simple classical/lexical baseline** on the *actual* downstream task and readout, using the **same** unclipped probe/Ridge regularization grid (expand whenever validation optima hit a grid boundary, flag remaining boundary hits, and run a target-permutation check for fitted linear maps).
2. **Layer choice.** Probe intermediate and final backbone layers (`L3/L6/L9/L12` on ViT, `L4/L8/L12` on BERT). If you saved the training head, include its hidden layers and output in the [comparison](https://arxiv.org/abs/2206.13378). Use the same readout and validation split to select the layer.
3. **Effective rank (`RankMe` / centered `PR`) + projector norm `‖z‖`** (treat sudden collapse OR near-`D` saturation as a prompt to inspect downstream metrics).
4. **Train-fitted feature standardization (`z-score` / $C_w$ whitening)** alongside raw cosine k-NN.
5. **Loss-specific health telemetry:** `alpha_lw` & Cholesky retries (for covariance losses), per-view EP zero-clamp rate (for `Spherical log-SIGReg`), radial gradient fraction (when testing Euclidean/hybrid losses), and pre-LN patch/token norm max-to-median ratios.

---

## 7. Alternatives We Tested, Where They Struggled, and What Remains Unresolved

### 7.1 Tested alternatives and controls

| Objective / Variant | Reference | Where It Struggled (1–2 Sentences) |
| :--- | :--- | :--- |
| **Full Wristband (our 5-image impl.)** `[Adapted]` | Parakhin et al. (2026), [arXiv:2605.08749](https://arxiv.org/abs/2605.08749) | [Tested] At batch size 128 with hidden BN the warm comparison gave 46.48% for the reference and 70.12% for [Angular Log-MMD](benchmarks/experiments/text-angular-mmd-vs-wristband/summary.md). |
| **Euclidean `log-SIGReg`** `[Our formulation]` | [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) + [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf) | The [warm controls](benchmarks/experiments/text-warm-controls-and-sweeps/summary.md) retain the Euclidean comparator. Match batch size and normalization before comparing with the spherical objective. |
| **Fixed-Scale `SIGReg` (`B_ref=128`)** `[Adapted]` | Debiased variant of [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) | Historical diagnostics showed `2.5 pp` spread across `16×` batch swings via fixed reference scaling and U-statistics; in the current text benchmark, warm `BN` runs (`B=32/128`) reached two-seed extended-grid means of `66.1–67.1%` (`λ = 0.1–0.25`), still requiring `λ` tuning and trailing warm `MMSE-LW` (`73.8%`). |
| **Mixed Spherical-Invariance + Euclidean-`SIGReg`** `[Our formulation]` | Hybrid of $S^{D-1}$ alignment + [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) | Retained additive `λ` sensitivity without matching pure spherical log-coupled or covariance-SNR losses. *(The reverse mix — Euclidean MSE invariance + spherical spread — has a trivial zero-norm collapse path.)* |
| **Unshrunk `MMSE`** *(sanity check)* `[Classical]` | Pillai (1955); W-MSE / CorInfoMax ([arXiv:2007.06346](https://arxiv.org/abs/2007.06346), [arXiv:2209.07999](https://arxiv.org/abs/2209.07999)) | With full row rank of the stacked contrasts, the limit as jitter vanishes is $1-(B-1)/D$. [Dimensions alone do not determine this limit](docs/losses/logdet-snr.md#rank-gain-and-divergence). [Tested] Recall reached 0.98% without shrinkage and 65.72% with cluster shrinkage in the small-batch LN text comparison (reproduced on Vision `LN B=32`, seed 42, in Card 1). |
| **Historical Dimension-Only Floor (`1/D`) & Reduced-`p` `CC-PR`** `[Adapted]` | [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf) | [Tested] The dimension-only floor trailed `"exact_b1"` on small-batch `LN` text and collapsed on Vision `LN B=32` (Card 2). Compare matched [width and batch settings](benchmarks/experiments/text-ccpr-width-batch-scaling/summary.md). |
| **Closed-Loop `Gradient-Ratio Controller`** `[Experimental]` | Online EMA tangential-ratio controller | Replaying another seed's recorded weight trajectory reproduced `93%–95%` of the gain (`+0.18 pp` from live feedback), and matching projector ratios did not fix `LayerNorm` backbone conflict. *(Hand-designed parametric decay schedules remain future work.)* |
| **Hybrid `JEPA + MLM` Reconstruction** `[Experimental]` | Latent JEPA + MLM ([arXiv:1810.04805](https://arxiv.org/abs/1810.04805)) | Auxiliary token reconstruction pulled embeddings back toward surface wording, hurting cross-register generative decoding relative to pure zero-MLM Text-JEPA. |
| **Same-Batch Counterfactual Twin Sampling** `[Experimental]` | Hard minimal-pair batch co-location | [Tested] The [four mean differences](benchmarks/text/results-v2.md) favored placing twins together over adjacent batches. The gain varied by seed. Comparisons with the base also change style and class exposure. |

### 7.2 Not Benchmarked Head-to-Head Here

- **Nash-MTL / MGDA** ([arXiv:2202.01017](https://arxiv.org/abs/2202.01017), [arXiv:1810.04650](https://arxiv.org/abs/1810.04650)) — late in SSL, alignment and spread gradients become nearly orthogonal, widening the Pareto-stationary weight corridor so local gradient geometry stops selecting a specific operating point.
- **MMCR / Centered Spherical MMCR / Centroid Spectral Coupling** ([arXiv:2303.03307](https://arxiv.org/abs/2303.03307), [arXiv:2406.09366](https://arxiv.org/abs/2406.09366), [arXiv:2611.22158](https://arxiv.org/abs/2611.22158)) — relies on GPU SVD (slower and numerically trickier near repeated singular values than Cholesky) and hits a simplex false-negative regime when `B ≤ D + 1`.
- **SADL / SACReg** ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596), [arXiv:2609.35288](https://arxiv.org/abs/2609.35288)) — directly target backbone collapse behind `BatchNorm` projectors, at the cost of extra tuning weights and backbone covariance overhead.
- **DINO / DINOv2** ([arXiv:2104.14294](https://arxiv.org/abs/2104.14294), [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)) — strong large-scale vision standard, but relies on EMA/Sinkhorn/temperature schedules and is reported to collapse on severe long-tail data (`ImageNet-LT` in [arXiv:2606.02572](https://arxiv.org/abs/2606.02572)).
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
| **`CC-PR`** | Sharpe (2026) single-batch Coherence Capital (full participation ratio; related to `FroSSL`) | Adapted to multi-view SSL with self-excluded `I_inv` and unbiased `M_2` in **log-ratio form** (`p = 0.5`); evaluated batch-aware floors (`1/(B−1)` matching Sharpe/FroSSL up to constants for unit rows, `1/min(B,D)`, `1/√(BD)`, `const_tan_bd`) alongside `1/D`. | **Replaced additive `λ` with fixed `p = 0.5` + analytical `"exact_b1"` floor.** Batch-aware floors damp the spread coefficient near isotropy without lowering `p` (`+13.67 pp` warm `LN B=32` text and `+60.46 pp` Vision `LN B=32`, seed 42, with `exact_b1` vs. `1/D`). |
| **`Spherical log-SWD`** | Official `VISReg` (`λ`, `scale`, `shape`, `center` weights in Euclidean space) | Projected embeddings onto `√D · S^{D−1}` (zero per-sample radial gradient above norm eps) and coupled 1D `SWD²` with spherical `I_inv` using the [mean of per-view logs](docs/glossary.md#spherical-log-coupling). | **Collapsed 4 Euclidean weights (`λ`, `scale`, `shape`, `center`) to fixed `p = 0.5, log_eps = 0.01`.** Transferred from text to `ImageNette` and `Galaxy10` with zero retuning and `0/4` online drawdowns above 10 pp (`0/16` across all spherical image runs). |
| **`Spherical log-SIGReg`** | Official `SIGReg` (Euclidean MSE + `B`-scaled plug-in Epps–Pulley + additive `λ`) | Projected onto `√D · S^{D−1}`, replaced `B`-scaled plug-in EP with an **off-diagonal U-statistic** (dropping the `B` multiplier), and coupled in **log space** (`p = 0.5, log_eps = 0.01`). | **Removed `B`-scaling drift and additive `λ`** (note: because `EP_unb ≪ 0.01` near isotropy, `log_eps` fixes the local weight `~46`). We observed `0/4` online drawdowns above 10 pp across both image datasets, and spherical log-SIGReg trailed `SWD` on `20k` scratch `LN`. |
| **`Angular Log-MMD`** | Parakhin et al. (2026) full Wristband (`λ_rad`, `λ_mom`, MC calibration) & Wang–Isola (`t = 2`, additive weight) | **Dropped the radial branch** (which took `99.2–99.9%` of gradient norm in our 5-image truncated-kernel re-implementation), kept the Wang–Isola kernel at `t = 2/3` with **closed-form `_0F_1` uniform baseline** evaluated numerically in `fp64`, coupled in **log space**. | **Removed `λ`, `λ_rad`, `λ_mom`, slice count `M`, and MC calibration** (retaining `p = 0.5, log_eps = 0.01`). The loss has no radial branch. [Tested] At B=128 with warm BN it reached 70.12% versus 46.48% for our full implementation. |
| **`Shared Gaussianization`** | Zhao et al. (2026) 2-view Shared Gaussianization (MC frequency sampling) | Extended to **arbitrary `V ≥ 2` views**, using deterministic symmetric trapezoidal quadrature on `[-3, 3]` (`17` nonnegative knots, `fp64`), **unclamped** off-diagonal U-statistic, `batch_scale = 1.0`, and optional independent RNG generators. | **Zero `λ` by construction + removed frequency-sampling tuning.** Unnormalized centroid length couples alignment and spread inside one normality test; matches `SIGReg` (`λ = 0.02`, minimal-example default) on `ImageNette` untuned. |

Run the included CPU verification suite (shapes, `bf16` autocast & module-cast safety, scale invariance, zero radial gradients, quadrature/slogdet/reference checks, and small-batch singularity rescue):

```bash
pip install -e ".[dev]"
pytest tests/
```

**Optional Lean proofs.** The guides for [CC-PR and coherence](docs/losses/cc-pr.md#2-exact-mathematics--symmetry), [Angular Log-MMD](docs/losses/angular-log-mmd.md#uniform-reference), [InfoNCE](docs/losses/infonce.md#2-exact-mathematics--asymptotic-geometry), [SIGReg and quadrature](docs/losses/sigreg.md#what-the-implementation-computes), [U-statistics](docs/losses/shared-gaussianization.md#removing-self-pairs), [SWD](docs/losses/spherical-log-swd.md#why-sorting-works), [MMSE-LW](docs/losses/mmse-lw.md#shared-spectrum), [Helmert contrasts](docs/losses/mmse-lw.md#helmert-contrasts-and-direct-centering) and [Log-Det SNR](docs/losses/logdet-snr.md#2-exact-mathematics--symmetry) link to proofs over the reals. With [Elan](https://lean-lang.org/install/) installed, run `cd lean && lake build` from the repository root. For a faster first build, run `lake exe cache get` inside `lean/` first. Python users can skip Lean entirely.

---

The [benchmark guide](benchmarks/README.md) lists 12 experiments covering 62 vision and 175 text runs. Use the [CPU replay script](benchmarks/examples/cpu_analysis.py) to analyze the published banks without PyTorch. The [synthetic text benchmark](benchmarks/text/dataset-v2.md) includes six additional text controls.

*Using an AI research or coding agent? Load **[`SKILL.md`](SKILL.md)** as a thin routing skill — it points agents directly to each loss's deep-dive page in [`docs/losses/`](docs/losses/) (each with a collapsible **Agent Implementation & Debugging Notes** checklist) and enforces per-loss precision and scientific-honesty guardrails.*
