# Diagnostics & Silent Failure Modes

Across modalities, three engineering questions regularly decouple and move in opposite directions:

1. **Did the loss prevent representation collapse?** *(Rank and variance stay healthy — necessary, never sufficient.)*
2. **Did the encoder preserve the information your task needs?** *(High view-agreement can coexist with erasing minority or fine-grained factors.)*
3. **Can your downstream readout actually extract that information?** *(Linear probes, raw cosine k-NN, whitened k-NN, and cross-modal Procrustes/Ridge maps can rank the exact same encoders in opposite orders.)*

Below are the concrete silent failure modes observed across our vision, text, and 1D time-series benchmarks, followed by a minimal diagnostic checklist.

---

## Silent Failure Modes

### Small-batch covariance degeneracy

Eight views of one example are still one example. With `B = 32` distinct objects, `V = 8` views, and a `D = 256` projector, unshrunk **MMSE/Pillai** covariance loss approached a near-constant (`1.0%` retrieval — chance — reproduced on Vision `LN B=32`, seed 42, alongside `CC-PR inv_d`) without throwing a `NaN`. With full row rank of the stacked contrasts, the ideal unshrunk log ratio diverges as jitter vanishes (see [`docs/losses/mmse-lw.md`](losses/mmse-lw.md#woodbury-and-rank-boundaries) and [`docs/losses/logdet-snr.md`](losses/logdet-snr.md#rank-gain-and-divergence)).

*Check:* Compare `B × V` and `B` against `D`; use object-clustered shrinkage (`MMSE-LW`), spherical `CC-PR` (`floor="exact_b1"`), or shrink `D`.

### Mismatched loss and projector head (`BN` vs. `LN`)

Swapping the training projector's hidden normalization changes the effective objective the encoder sees — a healthy projector can send conflicting gradients back into the encoder when paired with the wrong head norm. In our [warm-start `BERT-base` gradient diagnostics](../benchmarks/reference/text_diagnostics.csv) ([script](../benchmarks/examples/text_diagnostics.py); `B = 128`, `V = 8`, `n_global = 2`, step 500, 8-batch mean across seeds `42/43`), `Spherical log-SIGReg` and `Spherical log-SWD` kept nearly unchanged projector `tan_r` (`~3.0–3.2`) yet flipped Layer-12 invariance descent $S_{\text{inv}} = 1 + \rho c$ from positive under `BN` (`+0.51` to `+0.61`) to **negative** under `LN` (`-0.74` to `-0.37`); half-range `SIGReg` also flipped (`+0.17–0.20` → `-0.70` to `-0.46`, with `tan_r` rising `4.35–4.39 → 5.90–6.10`), while symmetric `SIGReg` (`λ = 0.02`) stayed near zero (`BN +0.05/+0.08`, `LN -0.01/+0.03`). `CC-PR (exact_b1)` ran at lower `tan_r` (`0.97`) and — after a negative `LN` start at step 100 (`-0.63/-0.61`) — reached positive `S_inv` at step 500 under both norms (`+0.41–+0.42` `BN`, `+0.21–+0.26` `LN`).

*Check:* Use the paired projector head from [`losses.design_projector`](../losses/projector_design.py); whenever you deviate from the paired head norm, log top-layer invariance descent $S_{\text{inv}}$ and re-validate.

### Effective rank, Gaussianity, and fine-tuning traps

High effective rank (`RankMe`), closer Gaussian match, and early-layer leads do not guarantee downstream superiority. On 400-epoch `ImageNette`, `MMSE-LW` reached much higher backbone rank than `SIGReg` (`287` vs. `193` out of `384`) and led at `L3/L6`, yet plateaued late and finished `2.0 pp` behind `SIGReg`.

- **Do not retain anti-collapse regularizers (`SIGReg`) during supervised fine-tuning (`[Paper result]`):** In robot manipulation (`LeWorldModel` on 40 LIBERO tasks, [Tang et al., arXiv:2612.39328](https://arxiv.org/abs/2612.39328)), neither lower `SIGReg` discrepancy nor higher effective rank ordered policies by closed-loop success, and keeping `SIGReg` active during fine-tuning improved Gaussian matching (`2.448 → 1.121`) and offline progress `R²` (`0.961 → 0.968`) while lowering control success in all three training runs (`86.82% → 81.38%`, `−5.44 pp`). Treat anti-collapse losses as pretraining catalysts on the discarded projector head, not universal fine-tuning terms.
- **Decodability ≠ usability / compositionality (`[Paper result]`):** Linear probes, k-NN, and Ridge evaluate whether information is linearly decodable or alignable, not whether a downstream module can compose it across steps or closed-loop actions ([Tao, arXiv:2612.37803](https://arxiv.org/abs/2612.37803): `98.2%` intermediate grid decodability vs. `43.5%` composed accuracy, lifted to `81.9%` by re-encoding the decoded state; [Tang et al., arXiv:2612.39328](https://arxiv.org/abs/2612.39328): `Progress R² = 0.970` on frozen features vs. `54.77%` control success).

*Check:* Always log `random_init`, classical controls, intermediate layers (`L3/L6/L9/L12` on ViT, `L4/L8/L12` on BERT), and the actual downstream readout/task rather than optimizing `RankMe` or Gaussian discrepancy directly.

### Sequential variance-allocation bias and positional shortcuts (`[Paper result]`)

When extending anti-collapse or masked-prediction objectives to patch sequences, video, or 1D trajectories, two additional silent failure modes appear even when global rank and Gaussianity look healthy:

- **Persistent-vs-residual variance bias under global `SIGReg`:** [TC-LeWM (Liu et al., arXiv:2607.26924)](https://arxiv.org/abs/2607.26924) shows that applying `SIGReg` to whole trajectory latents couples persistent (series/trajectory identity) and dynamic residual variance under one near-unit budget, letting predictable persistent variation absorb `75%–95%` of total variance while suppressing within-episode dynamics. Applying `SIGReg` to temporally centered residuals ($r_t = z_t - \bar{z}_t$) decouples the budget and lifted LIBERO closed-loop success from `63.6%` to `83.8%` (10-task avg).
- **Positional shortcuts in masked patch prediction:** [CRISP (Arteaga et al., arXiv:2612.39544)](https://arxiv.org/abs/2612.39544) shows that absolute patch coordinates act as a pretraining shortcut in MIM/DINOv2/I-JEPA that shapes the learned representations and prototype vocabulary, and that post-hoc projection/whitening after training does not fully remove sensitivity to spatial shifts.

*Check:* For sequential or patch-level SSL, log (i) the within-trajectory residual variance ratio $\mathrm{tr}\,\mathrm{Cov}(z_t - \bar{z}_{\text{traj}}) / \mathrm{tr}\,\mathrm{Cov}(z_t)$ and (ii) linear $R^2$ for predicting absolute patch/time index $t$ from token representations.

### Readout, centering, pooling, and regularization-grid traps

Raw evaluation metrics can misrank healthy encoders in four distinct ways:

- **Lexical overlap & intra-modal ceiling saturation:** `[Tested]` On our synthetic text benchmark, `109/175` trained runs reached `≥ 99%` technical-to-plain `Recall@10`, and the untrained small encoder alone scored `85.5%`. Always include an untrained encoder and a training-only word baseline (`TF-IDF`) on the same gallery.
- **k-NN centering, event pooling & attention sinks:** Train-fitted centering alone recovers most of `CC-PR` and `Log-Det SNR`'s own $C_w$ whitening gain on balanced `BN` images, and full 2-crop $C_w$ whitening lifts frozen image k-NN by `+6.6 pp` on `CC-PR` and `+5.3 pp` on `Log-Det SNR` without retraining — test train-mean centering first before diagnosing cosine retrieval collapse. On time-series rare spikes, a brief excursion contributes little to a temporal mean: switching to an event-sensitive `max-abs` patch readout lifted `MMSE-LW` by `+18–20 pp` while roughly doubling median frequency error — check task-matched pooling before changing the loss. On two pre-RMSNorm causal `Qwen3` models, token-0 attention sinks absorbed `>94%` of energy; dropping token 0 gained `+15–28 pp` over raw mean, and per-channel z-scoring added another `+3.5–8.2 pp` while staying safe post-RMSNorm.
- **Coarse class vs. fine-grained instance geometry:** Major stress-test failure modes (`LN`, small batch, `20k` scratch) replicate across classification and retrieval, and coarse 10-class linear probes agree with class retrieval on balanced `BN` images — whereas fine-grained instance crop retrieval can flip the ranking (favoring high-rank `MMSE-LW` on `ImageNette` and spherical losses on `Galaxy10`; see the [cross-task study](../benchmarks/task-vs-modality.md)).
- **Single-pass mild Tikhonov ZCA (`η ≈ 0.5–0.7`) vs. empirical `LW-ZCA`:** `[Tested]` Without needing crop pairs, train-fit mild Tikhonov ZCA consistently improves cosine nearest-centroid (prototype) accuracy on images and lifts cross-model `Procrustes` alignment across text and vision ([text-P0](../benchmarks/experiments/unified-p0-spectral-audit/summary.md), [vision-P0](../benchmarks/experiments/unified-vision-p0-spectral-audit/summary.md)). Unlike empirical `LW-ZCA` — which can degrade balanced-image `k-NN` and break back-projection into the original target gallery at small anchor budgets — mild damping (`η ≈ 0.5–0.7`) stays well-conditioned; validate `k-NN` per dataset because its direction varies across image domains.
- **Same-architecture `random_init → random_init` alignment trap:** `[Tested]` Two independently initialized `ViT-S/8` models align to each other at `>94%` `Procrustes R@1` without any training ([vision-P0](../benchmarks/experiments/unified-vision-p0-spectral-audit/summary.md)), whereas `trained ↔ random_init` stays low and within-class anchor shuffling collapses instance `R@1` while keeping class `k-NN` high. High cross-seed `R@1` within one architecture never establishes learned semantic convergence on its own — always pair it with `trained ↔ random_init` and within-class shuffle controls.
- **Linear-readout / Ridge grid truncation & heavy tails:** Every probe or Ridge score evaluates **representation and fitted map together**. In our [synthetic text benchmark](../benchmarks/text/results.md), `171/175` trained models hit the lower boundary of the original Ridge grid (`α = 0.1`); extending to `1e-6` changed `136/175` selections and flipped `7/50` paired comparisons (5 still hit the floor), and the same boundary effect appeared on `ImageNette` linear probes ([cross-task study](../benchmarks/task-vs-modality.md)). Similarly, in a separate heavy-tailed time-series forecasting screening (artifacts not published here), pairing a fixed Ridge penalty with extreme target outliers inverted the `RankMe`–MAE correlation so a collapsed encoder looked best, whereas 5-fold GroupKFold CV-tuned regularization restored the expected negative correlation.

*Check:* Expand the probe/Ridge grid until validation optima are interior (flagging remaining boundary hits), inspect target tails, run step-0 and lexical controls on the **same** grid, and verify fitted maps with a target-permutation check. On warm-start text, `MMSE-LW` and `Log-Det SNR` kept interior optima at `α = 0.1` on the extended grid and led on both grids.

### Post-LayerNorm masking residual-stream spikes

On frozen `ViT-S/8`, `MMSE-LW` and `Log-Det SNR` developed `>3×` patch-norm spikes at `L9–L12` (up to `5%` of `ImageNette` images vs. `0%` in `SIGReg`/`Shared Gaussianization`/`CC-PR`), yet reading post-LayerNorm (`norm=True`) compressed all ratios near `1.0` and reversed the sign.

*Check:* Inspect pre-normalization residual streams (`norm=False`) when debugging token/patch anomalies.

### Effective step-size drift in scale-invariant losses

Even with zero radial gradient, angular step size scales as `~η/‖z‖²` under SGD (closer to `1/‖z‖` under AdamW). In our image runs, projector norms drifted `~5.5×` across arms — a `~30×` idealized SGD factor.

*Check:* Log projector norm `‖z‖` alongside learning rate and weight decay when comparing spherical objectives.

### Projector concentration behind a healthy backbone

A 1D-concentrated or low-rank projector can hide behind a healthy backbone **and** high 1-NN accuracy. In our 1D time-series benchmark (`LN`, `D = 64`), `Log-Det SNR` trained on real-world windows alone concentrated **`~99.5%`** of centered projector variance into its first eigenvector (`Proj RankMe ≈ 3.5` vs. healthy backbone `≈ 50`) on an OOD 256-sine diagnostic — yet projected 1-NN still classified **`91–93%`** correctly (mixed training kept `Proj RankMe ≈ 34`; real-input geometry was not measured separately). Similarly, on warm `LN` `Shared Gaussianization` in our text benchmark, backbone `RankMe` stayed `220` while projector `RankMe` fell to `11`.

*Check:* Log `RankMe` and top-eigenvector variance share **separately** for backbone and projector on both in-domain and OOD slices — never infer projector isotropy from 1-NN accuracy, or backbone collapse from projector rank alone.

---

## Minimal Diagnostic Checklist

Treat these metrics as **investigation prompts**, not rigid cutoffs. Before trusting a new SSL run, log:

1. **`random_init` + simple classical/lexical baseline** on the *actual* downstream task and readout, using the **same** unclipped probe/Ridge regularization grid (expand whenever validation optima hit a grid boundary, flag remaining boundary hits, and run `trained ↔ random_init` plus global / within-class target-permutation checks for fitted alignment maps).
2. **Layer choice & zero-pair pre-screening:** Probe intermediate and final backbone layers (`L3/L6/L9/L12` on ViT, `L4/L8/L12` on BERT). If you saved the training head, include its hidden layers and output in the [comparison](https://arxiv.org/abs/2206.13378). Use the same readout and validation split to select the layer — or, when labels/cross-modal pairs are unavailable during screening, use fit-only centered / $C_w$-whitened unimodal proxies alongside `step-0` controls (see **[`docs/proxies.md`](proxies.md)**; never use `RankMe` or raw uncentered InfoNCE on backbone $H$ alone).
3. **Effective rank (`RankMe` / centered `PR`) + projector norm `‖z‖`** separately for backbone and projector (treat sudden collapse OR near-`D` saturation as a prompt to inspect downstream metrics).
4. **Train-fitted centering, standardization (`z-score`), mild Tikhonov ZCA (`η ≈ 0.5–0.7`), and $C_w$ whitening** alongside raw cosine retrieval, nearest-centroid, and k-NN.
5. **Loss-specific health telemetry:** `alpha_lw` & Cholesky retries (for covariance losses), per-view EP zero-clamp rate (for `Spherical log-SIGReg`), radial gradient fraction (when testing Euclidean/hybrid losses), pre-LN patch/token norm max-to-median ratios, and—for sequential/patch runs—within-trajectory residual variance share and linear $R^2$ of patch/time index $t$.
