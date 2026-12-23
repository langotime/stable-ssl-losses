---
name: stable-ssl-losses
description: Practical routing, implementation invariants, precision rules, and debugging triage for anti-collapse self-supervised learning (SSL / JEPA) losses across images, text, and time series. Use when selecting, implementing, porting, or debugging multi-view SSL objectives without wasting sweeps on loss hyperparameters.
---

# `stable-ssl-losses` — Agent Routing Skill & Playbook

> **Core principle:** *Before concluding that a research idea failed, check whether the SSL objective changed what the encoder was learning.* Collapse prevention, semantic preservation, and downstream readout accessibility are three separate problems. In fast research, optimize **relative ranking reliability** first — you can always reclaim the last 2–3 pp later by specializing the loss once the design is settled.
>
> **Experimental scope:** First-hand defaults come from small- and medium-scale benchmarks (`ViT-S/8` 128px `ImageNette`/`Galaxy10`, `BERT-base` warm-start & `BERT-small` from-scratch on our synthetic text benchmark, and `ViT-XS` 512-sample 1D time-series waveforms) — **not** validated at `ImageNet-1K/22K` or billion-parameter scale. Treat `< 2 pp` gaps conservatively.

> **[Tested] Synthetic text benchmark results.** For short scratch BatchNorm runs, compare `p = 0.25` and `0.50` on validation. For spherical log-SIGReg their mean ordering changes with the ridge penalty grid. Include an untrained encoder and TF-IDF under the same grid. Spherical log-SWD led spherical log-SIGReg in all nine long scratch recipes. On the base corpus its gain over training-free controls remained unclear on the wider grid. [Results, uncertainty and coverage](benchmarks/text/results.md)

## Progressive Disclosure — Read Only the Deep-Dive Page You Need

Do **not** guess per-loss math, floor formulas, or numerical edge cases from memory. Pick the matching regime below, then read its deep-dive page (every page ends with a collapsible **Agent Implementation & Debugging Notes** checklist) and [`docs/glossary.md`](docs/glossary.md).

*(If this skill is loaded outside a local clone, fetch pages from `https://github.com/langotime/stable-ssl-losses/blob/main/<path>`.)*

### 1. Fast Routing Table

| Regime / Setup | Primary Default | Alternative / Tuned | Deep-Dive Page & Key Guardrail |
| :--- | :--- | :--- | :--- |
| **Warm-start text, Vision `LN`, or small batch (`B ≤ 32`, `D ≤ 512`)** | **`MMSE-LW`** `[Our formulation]` | **`Log-Det SNR`** `[Our formulation]` · **`CC-PR`** (`exact_b1`) `[Adapted]` | [`docs/losses/mmse-lw.md`](docs/losses/mmse-lw.md) · [`logdet-snr.md`](docs/losses/logdet-snr.md) — `[Tested]` on text and Vision `LN` (`Log-Det` Vision `LN` `[Extrapolated]`). Keep `shrink=True` and [check centroid spread and noise](docs/losses/mmse-lw.md#what-shrinkage-cannot-fix). |
| **Time series (multi-view `LN`, `D=64` tested; wider `[Extrapolated]`): UCR classification & in-range frequency regression** | **`MMSE-LW`** `[Our formulation]` | **`Log-Det SNR`** (freq/UCR) · **`CC-PR`** (`exact_b1`, UCR) · **`VISReg`** (freq) · **`InfoNCE`** (UCR, mean-pooled spikes, slope) | [`docs/losses/mmse-lw.md`](docs/losses/mmse-lw.md) · [`logdet-snr.md`](docs/losses/logdet-snr.md) · [`cc-pr.md`](docs/losses/cc-pr.md) — `[Tested]` on 1D waveforms (`ViT-XS`, `LN`, `D=64`): `MMSE-LW` sits in the top UCR group and achieves the lowest in-range frequency MAE (`5.8 / 4.6 Hz` vs. `InfoNCE` `8.5 / 8.4 Hz`). For rare spikes, test event-sensitive (`max-abs`) pooling before switching losses; for `Log-Det SNR`, check projector top-eigenvector share on both in-domain and OOD slices. Avoid `Angular Log-MMD` on mixed time series (only recipe negative vs. real at both seeds; no `BN` arm was run). |
| **Wide projector (`D ≥ 1024`) or cheapest deterministic baseline** | **`CC-PR`** (`floor="exact_b1"`) `[Adapted]` | **`Spherical log-SWD`** (`20k` `LN`, validate vs. controls) `[Our formulation]` | [`docs/losses/cc-pr.md`](docs/losses/cc-pr.md) — `[Tested]` on text and images (`exact_b1` rescues small-batch `LN` images `+60.5 pp` vs. `inv_d`, seed 42; `D≥1024` images `[Extrapolated]`). Never lower `p < 0.5`; avoid scratch `BN` under `inv_d` at `D/B = 8`. |
| **Balanced from-scratch images (`BN`, `B ≥ 256`)** | **`Shared Gaussianization`** `[Adapted]` (zero `λ`) | **`SIGReg`** (`λ=0.02`) `[Paper]` · **`VISReg`** (`1:1:1`, `λ=0.6`) `[Paper]` | [`docs/losses/shared-gaussianization.md`](docs/losses/shared-gaussianization.md) · [`sigreg.md`](docs/losses/sigreg.md) — `[Tested]`. [Check view agreement and rank separately](docs/losses/shared-gaussianization.md#diagnosing-view-disagreement-and-collapse) and keep the centroid unnormalized. Requires `BN` + large batch on images/text (drops `~19 pp` under Vision `LN`; did not collapse on 1D time-series `LN`). |
| **Imbalanced / long-tail images** | **`Spherical log-SWD`** (`p=0.5`, `0/4` image drawdowns > 10 pp) `[Our formulation]` | **`VISReg`** (`0.5:2:0.5`, `λ=0.6`) `[Paper]` · **`Spherical log-SIGReg`** / **`Log-Det SNR`** / **`MMSE-LW`** `[Our formulation]` | [`docs/losses/spherical-log-swd.md`](docs/losses/spherical-log-swd.md) · [`visreg.md`](docs/losses/visreg.md) · [`spherical-log-sigreg.md`](docs/losses/spherical-log-sigreg.md) — `[Tested]` (`ImageNet-LT` `[Paper result]`). Track [online probe drawdowns](docs/losses/visreg.md#online-probe-history) every epoch (`8/8` `VISReg` runs dipped > 10 pp on raw curves, `3/8` on 5-ep rolling median; `MMSE-LW` and `Log-Det SNR` had `0/2` on 50-ep checks). Keep `std.detach()` for paper fidelity, check [column gradients](docs/losses/visreg.md#column-gradients), and compare CLS with projector variance during dips ([four-crop pilot](docs/losses/visreg.md#four-crop-ablation)). Compare `p = 0.25` vs. `0.50` on validation for short scratch `BN` text. |
| **Deterministic higher-order spread (`BN`, `B ≤ 256`)** | **`Angular Log-MMD`** (`t=2/3`) `[Our formulation]` | **`CC-PR`** (`exact_b1`) `[Adapted]` | [`docs/losses/angular-log-mmd.md`](docs/losses/angular-log-mmd.md#unit-rows-and-the-normalization-floor) — `[Tested]` on text and balanced `BN` images (`Galaxy10` `[Extrapolated]`). Set `n_global` explicitly to match global crops (changing anchor count shifts `tan_r` substantially in synthetic checks) and keep `log_eps=0.01`. Avoid under `LN` on text (check the [text sweep](benchmarks/experiments/text-angular-mmd-vs-wristband/summary.md)). |
| **Clean negatives / high-cardinality instance retrieval** | **`InfoNCE` / `SimCLR`** `[Paper/Adapted]` | `SigLIP` (paired multimodal) | [`docs/losses/infonce.md`](docs/losses/infonce.md) — `[Tested]` on `ImageNette` (`~2.6–2.9 pp` behind non-contrastive leaders, consistent with 10-class false negatives), our text benchmark, and 1D time series (leads mean-pooled spikes and trend slope, top UCR group, trails in-range frequency). For $V > 2$, inspect `excess_loss` (`negative_penalty` vs. `positive_imbalance`) and `logit_grad_metrics=True` before tuning `τ`. |
| **Forecasting or no semantic-preserving augmentations** *(video, world models, medical waveforms)* | **`I-JEPA` / `V-JEPA` / `LeWorldModel` / `MAE`** `[Paper]` | Exploratory `MMSE-LW` / `CC-PR` only if views preserve semantics | `[Tested]` on 64-step time-series forecasting (`0/60` fixed final-layer probes of masked multi-view encoders beat last-value persistence; heavy-tailed test queries); `[Extrapolated]` for predictive-objective superiority, video, world models, and medical waveforms. Validate the view contract before tuning any loss. |

---

### 2. Per-Loss Precision & Compiler Policy (Enforce Strictly)

All losses in [`losses/`](losses/) accept `(V, B, D)` (`V ≥ 2, B ≥ 2`), disable AMP autocast internally, and return an `fp32` scalar. Never apply a blanket `fp32` or `fp64` rule:

| Loss (`build_loss` name) | Internal Precision | `@torch.compiler.disable` | Scaling & Practical Limit |
| :--- | :---: | :---: | :--- |
| **`MMSE-LW`** (`mmse_lw`), **`Log-Det SNR`** (`logdet_snr`) | **`fp64`** | **Yes** | $O(BVD^2 + BV^2D + D^3)$ — keep $D \le 512$ |
| **`Shared Gaussianization`** (`shared_gaussianization`) | **`fp64`** | **Yes** | $O(VBD + BDM + BMK)$ — linear in $D$; chunk slices |
| **`Angular Log-MMD`** (`angular_log_mmd`) | **Mixed `fp64` / `fp32`** (`fp64` Gram, `exp`, `_0F_1`; `fp32` coherence/log) | **Yes** (forward) | $O(VB^2D)$ — practical for $B \le 256$ |
| **`CC-PR`** (`cc_pr`) | **`fp32`** | No | $O(VBD\min(B, D))$ — fast at $D \ge 1024$ |
| **`Spherical log-SWD`** (`spherical_log_swd`), **`VISReg`** (`visreg`) | **`fp32`** | No | $O(VBM(D + \log B))$ — linear in $D$ |
| **`Spherical log-SIGReg`** (`spherical_log_sigreg`), **`SIGReg`** (`sigreg`) | **`fp32`** | No | $O(VBDM + VBMK)$ — linear in $D$ |
| **`InfoNCE`** (`infonce`) | **`fp32`** (including [all metrics](docs/losses/infonce.md#interpreting-excess-loss)) | No | $O(V^2B^2D)$ compute, $O(V^2B^2)$ logit memory |

- **[Training projector](docs/projectors.md):** Treat hidden width, output width and depth as separate choices. Keep BN/LN in the hidden layers and pass the raw final linear output to the loss. Check encoder and projector features separately on validation data. A checkpoint loaded without its head still reflects the head used during training. Consult [projector theory](docs/projector-theory.md) before inferring encoder geometry from head agreement or applying the fixed-covariance MMSE optimum to refitted shrinkage.
- **Quadrature buffers:** Keep the criterion in its native dtype and cast inputs as needed. The three EP losses rebuild [quadrature weights](docs/losses/sigreg.md#what-the-implementation-computes) when the buffers have the wrong dtype.

---

### 3. Cross-Cutting Diagnostics & Readout Checks

Treat metrics as **investigation prompts**, not universal cutoffs (`tan_r` is undefined for single-term losses `MMSE-LW`, `Log-Det SNR`, `Shared Gaussianization`):
1. **Before blaming an encoder on frozen k-NN or localized events:** Test train-fitted `z_std` and 2-crop augmentation-noise whitening $C_w$ on images (recovers `+5.3` to `+6.6 pp`), and test event-sensitive (`max-abs` patch) pooling on localized time-series events (lifted `MMSE-LW` by `+18–20 pp` on rare spikes, `+18.5 pp` at fixed `C=1`, at the cost of higher frequency error).
2. **Pre-LN residual-stream & separate projector-vs-backbone checks:** Inspect ViT patch-norm `max/p50` **before** final `LayerNorm` (`norm=False`; post-LN masks and reverses outlier ratios), and log `RankMe` + top-eigenvector variance share **separately** for backbone and projector on both in-domain and OOD slices (a 1D-concentrated projector can hide behind `91–93%` 1-NN, and a low-rank projector does not by itself imply backbone collapse).
3. **Causal LLM pooling & online probe dips:** Check for pre-RMSNorm token-0 attention sinks (train-fitted `z_std` is safe both pre- and post-RMSNorm). Never declare representation collapse from a single raw detached online probe dip alone — check recovery duration, rolling medians, and training loss (`VISReg`/`SIGReg` dips all recovered).
4. **Always run `random_init` + cross-register + lexical/classical + intermediate-layer dev checks on an unclipped readout grid:** Catches lexical traps on short from-scratch text, late-layer plateaus on images, heavy-tail target/penalty inversions, and Ridge/probe boundary artifacts (every readout evaluates representation + fitted map together — expand `α`/`C` until validation optima are interior, flag boundary hits, and run a target-permutation check on fitted maps).
5. **Other comparisons.** See the [evidence for alternative objectives](README.md#71-tested-alternatives-and-controls) and the [paired text benchmark results](benchmarks/text/results.md). The effect of twin placement varied by seed.

---

### 4. Non-Negotiable Scientific Honesty Guardrails

1. **Tag provenance and evidence:** Always label `[Paper]` / `[Adapted]` / `[Our formulation]` and `[Tested]` / `[Extrapolated]` / `[Paper result]`. Never attribute our adaptations to upstream paper authors.
2. **Credit classical ancestors:** Pillai's trace (1955), Wilks' $\Lambda$ (1932), DeepLDA (2016), FroSSL (`arXiv:2310.02903`), Wang & Isola (`arXiv:2005.10242`), and SupCon (`arXiv:2004.11362`). Never call `Log-Det SNR` "FIM".
3. **Keep math exact:** $B(V-1)<D$ guarantees singular $\Sigma_W$. At $BV-1\le D$, unshrunk [MMSE](docs/losses/mmse-lw.md#woodbury-and-rank-boundaries) uses Woodbury with [Helmert contrasts](docs/losses/mmse-lw.md#helmert-contrasts-and-direct-centering). Shape alone cannot predict the MMSE limit. Full row rank of the stacked contrasts gives the limit $1-(B-1)/D$ as jitter vanishes. Ideal unshrunk [Log-Det](docs/losses/logdet-snr.md#rank-gain-and-divergence) diverges exactly when adding $S_B$ increases rank. With `shrink=True` check `alpha_lw * mu_w`. Either factor can vanish. MMSE is at least $1-\min(D,B-1)/D$ for positive definite noise. A small gradient can reflect saturated signal or coincident centroids. Inspect [centroid spread](docs/losses/mmse-lw.md#what-shrinkage-cannot-fix) before declaring collapse. Shrinkage preserves translation and orthogonal symmetry. Common scaling of both covariances preserves the ratios. For `Log-Det`, assume inactive diagonal clamps for rotation and scale invariance. See the [shared formulas](docs/losses/mmse-lw.md#shared-spectrum).
4. **Disclose protocol differences:** For new runs [match loss anchors to global crops](benchmarks/README.md#crop-generation-and-loss-anchors) where supported. Reserve `two-anchors` for ablations. Report crop and anchor counts separately. Specify the SIGReg range (`[-3, 3]` vs. `[0, 3]` changes scale by `2×`) and disclose paired alignment and validation budgets separately from zero-pair neural training.
5. **Never claim unbenchmarked methods are superseded:** `VICReg`, `Barlow Twins`, `DINOv2`, `MMCR` (*Centroid Spectral Coupling*, `arXiv:2611.22158`), and `Nash-MTL` were not run head-to-head here.
