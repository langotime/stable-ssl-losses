# Reference Losses, Formulation Changes & Lean 4 Proofs

All reference objectives live in [`losses/`](../../losses/) with **PyTorch as the only runtime dependency** and one unified API: pass `views` of shape `(V, B, D)` (`V ≥ 2`, `B ≥ 2`, unnormalized final projector output; `D ≥ 2` for `AngularLogMMDLoss`) and receive a `float32` scalar loss (AMP autocast is disabled internally where needed).

For projector design rules and the label-free [`losses.design_projector`](../../losses/projector_design.py) constructor, see [`docs/projectors.md`](../projectors.md) and [`docs/projector-theory.md`](../projector-theory.md).

---

## Loss Catalog

| Loss (`build_loss` key) | Deep Dive | Module & Class | Provenance | Precision | Official / Upstream Reference Repo |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`MMSE-LW`** (`mmse_lw`) | [Full analysis →](mmse-lw.md) | [`losses/covariance_snr.py`](../../losses/covariance_snr.py) · `MMSELWLoss` | `[Our formulation]` | `fp64` | Classical MANOVA Pillai's trace + cluster LW *(no single upstream repo)* |
| **`Nested MMSE-LW`** (`nested_mmse_lw`) | [Nested section →](mmse-lw.md#nested-mmse-lw--ema-shrinkage-variants) | [`losses/covariance_snr.py`](../../losses/covariance_snr.py) · `NestedMMSELWLoss` | `[Our formulation]` | `fp64` | Single-Cholesky prefix Pillai trace + per-block cluster LW |
| **`Log-Det SNR`** (`logdet_snr`) | [Full analysis →](logdet-snr.md) | [`losses/covariance_snr.py`](../../losses/covariance_snr.py) · `LogDetSNRLoss` | `[Our formulation]` | `fp64` | Classical Wilks' $\Lambda$ + cluster LW *(no single upstream repo)* |
| **`CC-PR`** (`cc_pr`) | [Full analysis →](cc-pr.md) | [`losses/spherical.py`](../../losses/spherical.py) · `CCPRLoss` | `[Adapted]` | `fp32` | [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf); FroSSL link: [OFSkean/frossl](https://github.com/OFSkean/frossl) |
| **`Spherical log-SWD`** (`spherical_log_swd`) | [Full analysis →](spherical-log-swd.md) | [`losses/spherical.py`](../../losses/spherical.py) · `SphericalLogSWDLoss` | `[Our formulation]` | `fp32` | Uses 1D SWD from [altoslabs/visreg](https://github.com/altoslabs/visreg) |
| **`Spherical log-SIGReg`** (`spherical_log_sigreg`) | [Full analysis →](spherical-log-sigreg.md) | [`losses/spherical.py`](../../losses/spherical.py) · `SphericalLogSIGRegLoss` | `[Our formulation]` | `fp32` | Uses Epps–Pulley CF test from [galilai-group/lejepa](https://github.com/galilai-group/lejepa) |
| **`Angular Log-MMD`** (`angular_log_mmd`) | [Full analysis →](angular-log-mmd.md) | [`losses/spherical.py`](../../losses/spherical.py) · `AngularLogMMDLoss` | `[Our formulation]` | `fp64` / `fp32` | Wang & Isola kernel (`t=2/3`): [SsnL/align_uniform](https://github.com/SsnL/align_uniform) |
| **`Shared Gaussianization`** (`shared_gaussianization`) | [Full analysis →](shared-gaussianization.md) | [`losses/gaussian.py`](../../losses/gaussian.py) · `SharedGaussianizationLoss` | `[Adapted]` | `fp64` | Paper: [arXiv:2610.10299](https://arxiv.org/abs/2610.10299) *(no official repo published yet)* |
| **`SIGReg`** (`sigreg`) | [Full analysis →](sigreg.md) | [`losses/gaussian.py`](../../losses/gaussian.py) · `SIGRegLoss` | `[Paper]` | `fp32` | Official: [galilai-group/lejepa](https://github.com/galilai-group/lejepa) · [stable-pretraining](https://github.com/galilai-group/stable-pretraining) |
| **`VISReg`** (`visreg`) | [Full analysis →](visreg.md) | [`losses/gaussian.py`](../../losses/gaussian.py) · `VISRegLoss` | `[Paper]` | `fp32` | Official: [altoslabs/visreg](https://github.com/altoslabs/visreg) |
| **`InfoNCE` / `SimCLR`** (`infonce`) | [Full analysis](infonce.md) · [`excess_loss`](infonce.md#interpreting-excess-loss) | [`losses/contrastive.py`](../../losses/contrastive.py) · `InfoNCELoss` | `[Paper]` (`V=2`) / `[Adapted]` (`V>2`) | `fp32` | Official: [google-research/simclr](https://github.com/google-research/simclr) |

### Predictive Loss Catalog (`build_predictive_loss` — separate 2-arg `(y_hat, y_target)` API)

Kept strictly separate from the 1-arg multi-view `LOSS_REGISTRY` because predictive objectives require `(y_hat, y_target)` of shape `(M, N_T, D)` across $M \ge 2$ spread non-overlapping `(context, future)` pairs per trajectory:

| Loss (`build_predictive_loss` key) | Deep Dive | Module & Class | Provenance | Precision | Reference / Status |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`Pred-Pillai-LW`** (`pred_pillai_lw`) | [Full analysis →](pred-pillai-lw.md) | [`losses/predictive.py`](../../losses/predictive.py) · `PredPillaiLWLoss` | `[Our formulation]` | `fp64` | Within-trajectory Pillai SNR + LW shrinkage (`[Tested]` BOOM 64-step `#86`–`#88` inconclusive; exploratory, not a general default) |

---

## What We Changed vs. Original Formulations

`SIGRegLoss`, `VISRegLoss`, and two-view `InfoNCELoss` are faithful paper implementations included as baselines (links above). For every `[Adapted]` and `[Our formulation]` objective, our changes targeted **eliminating brittle loss-weight sweeps and batch-size / normalization fragility**:

| Loss | Starting Point | What We Changed / Added | Why & Which Hyperparameters Were Reduced |
| :--- | :--- | :--- | :--- |
| **`MMSE-LW`** | Classical Pillai's trace (`DeepLDA`, related to `W-MSE` / `CorInfoMax`) & additive covariance losses (`VICReg` / `Barlow Twins`) | Single bounded noise-to-total ratio `(1/D) tr((Σ̃_W + S_B)⁻¹ Σ̃_W)` + **analytical object-clustered Ledoit–Wolf-style shrinkage** on `Σ_W` only (detached `α_LW`, differentiable `μ_w`, `fp64` Cholesky retry floor). | **Removed `λ` and statistical ridge tuning** (retaining numerical Cholesky safeguards). One dimensionless ratio eliminates balance weights; cluster shrinkage adapts automatically when `B·V ≤ D`. `[Tested]` With LN and 32 objects, recall rose from `0.98%` to `65.72%`. |
| **`Log-Det SNR`** | Classical Wilks' $\Lambda$ / `CorInfoMax` (additive weights + tuned ridge) | Log-ratio (for inactive diagonal clamps) `-(1/(2D)) log(det(Σ̃_W + S_B) / det(Σ̃_W)) = -(1/D) ∑ log((L_T)_ii / (L_W)_ii)` via `fp64` Cholesky diagonals + same analytical cluster shrinkage on `Σ_W`. | **Removed `λ` and statistical ridge tuning.** Keeps zero balance weights while continuing to reward high-SNR directions logarithmically (pairs well with feature whitening for k-NN). |
| **`CC-PR`** | Sharpe (2026) single-batch Coherence Capital (full participation ratio; related to `FroSSL`) | Adapted to multi-view SSL with self-excluded `I_inv` and unbiased `M_2` in **log-ratio form** (`p = 0.5`); evaluated batch-aware floors (`1/(B−1)` matching Sharpe/FroSSL up to constants for unit rows, `1/min(B,D)`, `1/√(BD)`, `const_tan_bd`) alongside `1/D`. | **Replaced additive `λ` with fixed `p = 0.5` + analytical `"exact_b1"` floor.** Batch-aware floors damp the spread coefficient near isotropy without lowering `p` (`+13.7 pp` warm `LN B=32` text and `+60.5 pp` Vision `LN B=32`, seed 42, with `exact_b1` vs. `1/D`). |
| **`Spherical log-SWD`** | Official `VISReg` (`λ`, `scale`, `shape`, `center` weights in Euclidean space) | Projected embeddings onto `√D · S^{D−1}` (zero per-sample radial gradient above norm eps) and coupled 1D `SWD²` with spherical `I_inv` using the [mean of per-view logs](../glossary.md#spherical-log-coupling). | **Collapsed 4 Euclidean weights (`λ`, `scale`, `shape`, `center`) to fixed `p = 0.5, log_eps = 0.01`.** Transferred from text to `ImageNette` and `Galaxy10` with zero retuning and `0/4` online drawdowns above 10 pp (`0/16` across all spherical image runs). |
| **`Spherical log-SIGReg`** | Official `SIGReg` (Euclidean MSE + `B`-scaled plug-in Epps–Pulley + additive `λ`) | Projected onto `√D · S^{D−1}`, replaced `B`-scaled plug-in EP with an **off-diagonal U-statistic** (dropping the `B` multiplier), and coupled in **log space** (`p = 0.5, log_eps = 0.01`). | **Removed `B`-scaling drift and additive `λ`** (note: because `EP_unb ≪ 0.01` near isotropy, `log_eps` fixes the local weight `~46`). Observed `0/4` online drawdowns above 10 pp across both image datasets; trailed `SWD` on `20k` scratch `LN`. |
| **`Angular Log-MMD`** | Parakhin et al. (2026) full Wristband (`λ_rad`, `λ_mom`, MC calibration) & Wang–Isola (`t = 2`, additive weight) | **Dropped the radial branch** (whose $\chi^2_D$ CDF Jacobian plausibly creates an $O(\sqrt{D})$ radial-vs-angular imbalance on the shell and vanishes as $r^{D-1}$ near zero), kept the Wang–Isola kernel at `t = 2/3` with **closed-form `${}_0F_1` uniform baseline** evaluated numerically in `fp64`, coupled in **log space**. | **Removed `λ`, `λ_rad`, `λ_mom`, slice count `M`, and MC calibration** (retaining `p = 0.5, log_eps = 0.01`). `[Tested]` At `B = 128` with warm BN it reached `70.1%` versus `46.5%` for our full Wristband reference. |
| **`Shared Gaussianization`** | Zhao et al. (2026) 2-view Shared Gaussianization (MC frequency sampling) | Extended to **arbitrary `V ≥ 2` views**, using deterministic symmetric trapezoidal quadrature on `[-3, 3]` (`17` nonnegative knots, `fp64`), **unclamped** off-diagonal U-statistic, `batch_scale = 1.0`, and optional independent RNG generators. | **Zero `λ` by construction + removed frequency-sampling tuning.** Unnormalized centroid length couples alignment and spread inside one normality test; matches `SIGReg` (`λ = 0.02`, minimal-example default) on `ImageNette` out of the box. |
| **`InfoNCE` (`V > 2`)** | SimCLR / NT-Xent (`V = 2`) & SupCon ([arXiv:2004.11362](https://arxiv.org/abs/2004.11362)) | Extended to **arbitrary `V ≥ 2` views** by averaging positive log-probabilities across the other `V − 1` views of each example (multi-positive contrastive form) and exposing `excess_loss` (`negative_penalty` vs. `positive_imbalance`) diagnostics. | **Supports arbitrary `V` with no extra loss weight** (retains temperature `τ`). |
| **`Pred-Pillai-LW`** | Predictive JEPA MSE (`I-JEPA` / `V-JEPA`) & Pillai's trace | Replaced unnormalized MSE with a bounded Pillai trace ratio `(1/D) tr((Σ̃_pred + S_within)⁻¹ Σ̃_pred)` using **within-trajectory** future covariance $S_{\mathrm{within}}$ and analytical Ledoit–Wolf shrinkage (`iid` or trajectory-`cluster`), `fp64` Cholesky, live targets by default. | **Removed balance weights and ridge tuning** (retains `M ≥ 2` spread non-overlapping windows). `[Tested]` Did not beat persistence on BOOM 64-step under frozen linear residual probes (`alpha = inf`); degraded static `UCR`/frequency transfer vs. multi-view `MMSE-LW`. |

---

## Formal Proofs in Lean 4

Mathematical properties of the objectives and projector constructor are machine-checked over the reals in the optional [`lean/`](../../lean/StableSSL.lean) package (CI-verified with `axiom-audit`, zero `sorry`, zero project axioms):

- **Losses & estimators:** [CC-PR and coherence](cc-pr.md#2-exact-mathematics--symmetry) · [Angular Log-MMD](angular-log-mmd.md#uniform-reference) · [InfoNCE](infonce.md#2-exact-mathematics--asymptotic-geometry) · [SIGReg and quadrature](sigreg.md#what-the-implementation-computes) · [U-statistics](shared-gaussianization.md#removing-self-pairs) · [SWD](spherical-log-swd.md#why-sorting-works) · [MMSE-LW shared spectrum](mmse-lw.md#shared-spectrum) & [Helmert contrasts](mmse-lw.md#helmert-contrasts-and-direct-centering) · [Log-Det SNR](logdet-snr.md#2-exact-mathematics--symmetry) · [Pred-Pillai-LW](pred-pillai-lw.md#2-exact-mathematics--lean-4-proofs) ([`PredPillai.lean`](../../lean/StableSSL/PredPillai.lean)) · [Spherical log coupling](../glossary.md#spherical-log-coupling).
- **Projectors:** [`ConstructorLaws.lean`](../../lean/StableSSL/Projectors/ConstructorLaws.lean), [`FisherRao.lean`](../../lean/StableSSL/FisherRao.lean) (simplicial Fisher–Rao / chordal-Hellinger metric pullback, radius-2 sphere norm, and corner-collapse rank bound), [`NestedMMSE.lean`](../../lean/StableSSL/NestedMMSE.lean) (single-Cholesky prefix Pillai trace, block-orthogonal invariance, and conditional residual-isometric Gram bound), and the full formal chapters in [`docs/projector-theory.md`](../projector-theory.md).

Python users can skip Lean completely. To verify the proofs locally with [Elan](https://lean-lang.org/install/):

```bash
cd lean
lake exe cache get   # optional: speeds up first Mathlib build
lake build
```
