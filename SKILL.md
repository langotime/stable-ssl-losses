---
name: stable-ssl-losses
description: Practical routing, implementation invariants, precision rules, and debugging triage for anti-collapse self-supervised learning (SSL / JEPA) losses across images and text. Use when selecting, implementing, porting, or debugging multi-view SSL objectives without wasting sweeps on loss hyperparameters.
---

# `stable-ssl-losses` — Agent Routing Skill & Playbook

> **Core principle:** *Before concluding that a research idea failed, check whether the SSL objective changed what the encoder was learning.* Collapse prevention, semantic preservation, and downstream readout accessibility are three separate problems. In fast research, optimize **relative ranking reliability** first — you can always reclaim the last 2–3 pp later by specializing the loss once the design is settled.
>
> **Experimental scope:** First-hand defaults come from small- and medium-scale benchmarks (`ViT-S/8` 128px `ImageNette`/`Galaxy10`, `BERT-base` warm-start & `BERT-small` from-scratch text) — **not** validated at `ImageNet-1K/22K` or billion-parameter scale. Treat `< 2 pp` gaps conservatively.

## Progressive Disclosure — Read Only the Deep-Dive Page You Need

Do **not** guess per-loss math, floor formulas, or numerical edge cases from memory. Pick the matching regime below, then read its deep-dive page (every page ends with a collapsible **Agent Implementation & Debugging Notes** checklist) and [`docs/glossary.md`](docs/glossary.md).

*(If this skill is loaded outside a local clone, fetch pages from `https://github.com/langotime/stable-ssl-losses/blob/main/<path>`.)*

### 1. Fast Routing Table

| Regime / Setup | Primary Default | Alternative / Tuned | Deep-Dive Page & Key Guardrail |
| :--- | :--- | :--- | :--- |
| **Warm-start text, `LN` or `BN`, or small batch (`B ≤ 32`, `D ≤ 512`)** | **`MMSE-LW`** `[Our formulation]` | **`Log-Det SNR`** `[Our formulation]` · **`CC-PR`** `[Adapted]` | [`docs/losses/mmse-lw.md`](docs/losses/mmse-lw.md) · [`logdet-snr.md`](docs/losses/logdet-snr.md) — `[Tested]`. `BN ≈ LN`. Keep `shrink=True` and [check centroid spread and noise](docs/losses/mmse-lw.md#what-shrinkage-cannot-fix). |
| **Wide projector (`D ≥ 1024`), long scratch `LN` (`10k+`), or soft-prefix decoding** | **`CC-PR`** (`floor="exact_b1"` or `"inv_min_bd"`) `[Adapted]` | **`Spherical log-SWD`** (`20k` `LN`) `[Our formulation]` | [`docs/losses/cc-pr.md`](docs/losses/cc-pr.md) — `[Tested]` on text and images (`exact_b1` rescues `LN B=32` images `+60.5 pp` vs `inv_d`; `D≥1024` images `[Extrapolated]`). Never lower `p < 0.5`; avoid scratch `BN` at `B=32`. |
| **Balanced from-scratch images (`BN`, `B ≥ 256`)** | **`Shared Gaussianization`** `[Adapted]` (zero `λ`) | **`SIGReg`** (`λ=0.02`) `[Paper]` · **`VISReg`** (`1:1:1`, `λ=0.6`) `[Paper]` | [`docs/losses/shared-gaussianization.md`](docs/losses/shared-gaussianization.md) · [`sigreg.md`](docs/losses/sigreg.md) — `[Tested]`. [Check view agreement and rank separately](docs/losses/shared-gaussianization.md#diagnosing-view-disagreement-and-collapse). Keep the centroid unnormalized. Requires `BN` + large batch (drops `-19.2 pp` under Vision `LN` and `-26.5 pp` vs `MMSE-LW` at Vision `LN B=32`). |
| **Imbalanced / long-tail images or long warm-start `BN` (`10k+`)** | **`Spherical log-SWD`** (`p=0.5`, 0/4 drawdowns above 10 pp) `[Our formulation]` | **`VISReg`** (`0.5:2:0.5`, `λ=0.6`) `[Paper]` · **`Spherical log-SIGReg`** / **`Log-Det SNR`** / **`MMSE-LW`** `[Our formulation]` | [`docs/losses/spherical-log-swd.md`](docs/losses/spherical-log-swd.md) · [`visreg.md`](docs/losses/visreg.md) · [`spherical-log-sigreg.md`](docs/losses/spherical-log-sigreg.md) — `[Tested]` (`ImageNet-LT` `[Paper result]`). Track [online probe drawdowns](docs/losses/visreg.md#online-probe-history) every epoch (8/8 `VISReg` runs exceeded 10 pp on raw curves, 3/8 with a five-epoch rolling median). `MMSE-LW` (`79.5%`) and `Log-Det SNR` (`79.8%`) also completed `Galaxy10` cleanly with `0` drawdowns on 50-ep checks. Keep `std.detach()` for shape and check [column gradients](docs/losses/visreg.md#column-gradients). Never lower `p < 0.5` on warm-start (`−3.4` to `−11.3 pp`). |
| **Deterministic higher-order spread (`BN`, `B ≤ 256`)** | **`Angular Log-MMD`** (`t=2/3`) `[Our formulation]` | **`CC-PR`** (`inv_sqrt_bd`) `[Adapted]` | [Angular Log-MMD](docs/losses/angular-log-mmd.md#unit-rows-and-the-normalization-floor) — the distance identity requires unit rows. `[Tested]` on text and balanced `BN` images (`87.7%` L2 / `86.7%` raw k-NN on `ImageNette`; `Galaxy10` `[Extrapolated]`). Avoid under `LN` (`−5.5` to `−11 pp`). |
| **Clean negatives / high-cardinality instance retrieval** | **`InfoNCE` / `SimCLR`** `[Paper/Adapted]` | `SigLIP` (paired multimodal) | [`docs/losses/infonce.md`](docs/losses/infonce.md) — `[Tested]` on `ImageNette` (`88.2%` L2, trails non-contrastive leaders by `~2.6–2.9 pp` due to 10-class false negatives) and public text bank. Avoid on low-class-count benchmarks. |
| **No semantic-preserving augmentations** *(video, world models, raw TS)* | **`I-JEPA` / `V-JEPA` / `LeWorldModel` / `MAE`** `[Paper]` | Exploratory `MMSE-LW` / `CC-PR` only if views preserve semantics | `[Extrapolated]` for continuous waveforms. Validate the view contract before tuning any loss. |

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

- **[Training projector](docs/projectors.md):** Treat hidden width, output width and depth as separate choices. Keep BN/LN in the hidden layers and pass the raw final linear output to the loss. Check encoder and projector features separately on validation data. A checkpoint loaded without its head still reflects the head used during training. Consult [projector theory](docs/projector-theory.md) before inferring encoder geometry from head agreement or applying the fixed-covariance MMSE optimum to refitted shrinkage. For [desired gradients](docs/projector-theory.md#desired-gradients-at-the-deployed-layer), distinguish stability across views, usefulness for the target task and local learnability through encoder weights. Their mismatch as a guide to head design remains a hypothesis.
- **[Trace projector gradients](docs/projectors.md#three-ways-a-projector-changes-the-gradient)** by asking which values affect each operation. ReLU/GELU uses one **cell** (local slope), LN one **row** (features of one view), and BN with current statistics one **column** (rows sharing a channel). Hold weights and the output probe fixed. Differentiate one projected coordinate in one row with respect to all input rows to isolate the head from loss coupling. Record the BN reduction group and statistics source. Fixed-stat BN is affine. If activation and normalization changed together, leave their individual contributions unresolved.
- **Quadrature buffers:** Keep the criterion in its native dtype and cast inputs as needed. The three EP losses rebuild [quadrature weights](docs/losses/sigreg.md#what-the-implementation-computes) when the buffers have the wrong dtype.

---

### 3. Cross-Cutting Diagnostics & Readout Checks

Treat metrics as **investigation prompts**, not universal cutoffs (`tan_r` is undefined for single-term losses `MMSE-LW`, `Log-Det SNR`, `Shared Gaussianization`):
1. **Before blaming an encoder on frozen image k-NN:** Test train-fitted `z_std` and 2-crop augmentation-noise whitening $C_w$ (recovers `+5.30 pp` on `Log-Det SNR` and `+6.64 pp` on `CC-PR`).
2. **Pre-LN residual-stream check:** Inspect ViT patch-norm `max/p50` **before** final `LayerNorm` (`norm=False`); post-LN masks and reverses outlier ratios.
3. **Causal LLM pooling:** Check for pre-RMSNorm token-0 attention sinks (train-fitted `z_std` is safe both pre- and post-RMSNorm).
4. **Always run `random_init` + cross-register + lexical/classical + intermediate-layer dev checks on an unclipped readout grid:** Catches lexical traps on short from-scratch text, late-layer plateaus on images, and Ridge/probe boundary artifacts (every readout evaluates representation + fitted map together — expand `α`/`C` until validation optima are interior, flag boundary hits, and run a target-permutation check on fitted maps).
5. **Known dead ends to avoid re-inventing:** Our 5-image truncated-kernel `Full Wristband` (`>99%` radial grad), `Euclidean log-SIGReg`, `Reduced-p CC-PR` (`p < 0.5`), `JEPA + MLM`, and same-batch counterfactual twin sampling (see [`README.md`](README.md#7-alternatives-we-tested-where-they-struggled-and-what-remains-unresolved) for details).

---

### 4. Non-Negotiable Scientific Honesty Guardrails

1. **Tag provenance and evidence:** Always label `[Paper]` / `[Adapted]` / `[Our formulation]` and `[Tested]` / `[Extrapolated]` / `[Paper result]`. Never attribute our adaptations to upstream paper authors.
2. **Credit classical ancestors:** Pillai's trace (1955), Wilks' $\Lambda$ (1932), DeepLDA (2016), FroSSL (`arXiv:2310.02903`), Wang & Isola (`arXiv:2005.10242`), and SupCon (`arXiv:2004.11362`). Never call `Log-Det SNR` "FIM".
3. **Keep math exact:** $B(V-1)<D$ guarantees singular $\Sigma_W$. At $BV-1\le D$, unshrunk [MMSE](docs/losses/mmse-lw.md#woodbury-and-rank-boundaries) uses Woodbury with [Helmert contrasts](docs/losses/mmse-lw.md#helmert-contrasts-and-direct-centering). Shape alone cannot predict the MMSE limit. Full row rank of the stacked contrasts gives the limit $1-(B-1)/D$ as jitter vanishes. Ideal unshrunk [Log-Det](docs/losses/logdet-snr.md#rank-gain-and-divergence) diverges exactly when adding $S_B$ increases rank. With `shrink=True` check `alpha_lw * mu_w`. Either factor can vanish. MMSE is at least $1-\min(D,B-1)/D$ for positive definite noise. A small gradient can reflect saturated signal or coincident centroids. Inspect [centroid spread](docs/losses/mmse-lw.md#what-shrinkage-cannot-fix) before declaring collapse. Shrinkage preserves translation and orthogonal symmetry. Common scaling of both covariances preserves the ratios. For `Log-Det`, assume inactive diagonal clamps for rotation and scale invariance. See the [shared formulas](docs/losses/mmse-lw.md#shared-spectrum).
4. **Disclose protocol differences:** For new runs [match loss anchors to global crops](benchmarks/README.md#crop-generation-and-loss-anchors) where supported. Reserve `two-anchors` for ablations. Report crop and anchor counts separately. Specify the SIGReg range (`[-3, 3]` vs. `[0, 3]` changes scale by `2×`) and disclose paired alignment and validation budgets separately from zero-pair neural training.
5. **Never claim unbenchmarked methods are superseded:** `VICReg`, `Barlow Twins`, `DINOv2`, `MMCR` (*Centroid Spectral Coupling*, `arXiv:2611.22158`), and `Nash-MTL` were not run head-to-head here.
