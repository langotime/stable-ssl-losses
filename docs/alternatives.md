# Tested Alternatives & Unbenchmarked Objectives

This page tracks alternative objectives, controls, and ablations that we tested (including negative or mixed results), as well as prominent SSL objectives not yet benchmarked head-to-head in this repository.

---

## Tested alternatives and controls

| Objective / Variant | Reference | Where It Struggled (1–2 Sentences) |
| :--- | :--- | :--- |
| **Full Wristband (our 5-image impl.)** `[Adapted]` | Parakhin et al. (2026), [arXiv:2605.08749](https://arxiv.org/abs/2605.08749) | `[Tested]` At batch size 128 with hidden BN the warm comparison gave `46.48%` for the reference and `70.12%` for [Angular Log-MMD](../benchmarks/experiments/text-angular-mmd-vs-wristband/summary.md). |
| **Euclidean `log-SIGReg`** `[Our formulation]` | [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) + [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf) | The [warm controls](../benchmarks/experiments/text-warm-controls-and-sweeps/summary.md) retain the Euclidean comparator. Match batch size and normalization before comparing with the spherical objective. |
| **Fixed-Scale `SIGReg` (`B_ref=128`)** `[Adapted]` | Debiased variant of [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) | Warm `BN` text runs (`B=32/128`) reached two-seed extended-grid means of `66.1–67.1%` (`λ = 0.1–0.25`), still requiring `λ` tuning and trailing warm `MMSE-LW` (`73.8%`). |
| **Mixed Spherical-Invariance + Euclidean-`SIGReg`** `[Our formulation]` | Hybrid of $S^{D-1}$ alignment + [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) | Retained additive `λ` sensitivity without matching pure spherical log-coupled or covariance-SNR losses. *(The reverse mix — Euclidean MSE invariance + spherical spread — has a trivial zero-norm collapse path.)* |
| **Unshrunk `MMSE`** *(sanity check)* `[Classical]` | Pillai (1955); W-MSE / CorInfoMax ([arXiv:2007.06346](https://arxiv.org/abs/2007.06346), [arXiv:2209.07999](https://arxiv.org/abs/2209.07999)) | With full row rank of the stacked contrasts, the limit as jitter vanishes is $1-(B-1)/D$. [Dimensions alone do not determine this limit](losses/logdet-snr.md#rank-gain-and-divergence). `[Tested]` Recall reached `0.98%` without shrinkage and `65.72%` with cluster shrinkage in the small-batch LN text comparison (reproduced on Vision `LN B=32`, seed 42: `49.8%` vs. `86.1%`). |
| **Dimension-Only Floor (`1/D`) & Reduced-`p` `CC-PR`** `[Adapted]` | [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf) | `[Tested]` The dimension-only floor trailed `"exact_b1"` on small-batch `LN` text (`+13.7 pp` rescue) and collapsed on Vision `LN B=32` (`+60.5 pp` rescue, seed 42). Compare matched [width and batch settings](../benchmarks/experiments/text-ccpr-width-batch-scaling/summary.md). |
| **Same-Batch Counterfactual Twin Sampling** `[Experimental]` | Hard minimal-pair batch co-location | `[Tested]` The [four mean differences](../benchmarks/text/results.md) favored placing twins together over adjacent batches. The gain varied by seed. Comparisons with the base also change style and class exposure. |

---

## Not Benchmarked Head-to-Head Here

We do **not** claim that any unbenchmarked objective below is superseded by the losses in this repository:

- **Nash-MTL / MGDA** ([arXiv:2202.01017](https://arxiv.org/abs/2202.01017), [arXiv:1810.04650](https://arxiv.org/abs/1810.04650)) — late in SSL, alignment and spread gradients become nearly orthogonal, widening the Pareto-stationary weight corridor so local gradient geometry stops selecting a specific operating point.
- **MMCR / Centered Spherical MMCR / Centroid Spectral Coupling** ([arXiv:2303.03307](https://arxiv.org/abs/2303.03307), [arXiv:2406.09366](https://arxiv.org/abs/2406.09366), [arXiv:2611.22158](https://arxiv.org/abs/2611.22158)) — relies on GPU SVD (slower and numerically trickier near repeated singular values than Cholesky) and hits a simplex false-negative regime when `B ≤ D + 1`.
- **SADL / SACReg** ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596), [arXiv:2609.35288](https://arxiv.org/abs/2609.35288)) — directly target backbone collapse behind `BatchNorm` projectors, at the cost of extra tuning weights and backbone covariance overhead.
- **DINO / DINOv2** ([arXiv:2104.14294](https://arxiv.org/abs/2104.14294), [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)) — strong large-scale vision standard, but relies on EMA/Sinkhorn/temperature schedules and is reported to collapse on severe long-tail data (`ImageNet-LT` in [arXiv:2606.02572](https://arxiv.org/abs/2606.02572)).
- **Fisher Contrastive Learning (FCL)** (Wu et al., [arXiv:2610.40162](https://arxiv.org/abs/2610.40162)) — minimizes $-\log\mathrm{tr}((\Sigma_W + \lambda_{\mathrm{F}} I_d)^{-1}\Sigma_B)$ with a grid-searched ridge $\lambda_{\mathrm{F}} > 0$ (Hotelling–Lawley trace form whose scale depends on $\lambda_{\mathrm{F}}$; two-view $\Sigma_W^{\text{repo}} = 2\Sigma_W^{\text{FCL}}$); closely related to `MMSE-LW` (bounded Pillai trace + analytical cluster shrinkage), not yet benchmarked head-to-head here.
- **VICReg & Barlow Twins** ([arXiv:2105.04906](https://arxiv.org/abs/2105.04906), [arXiv:2103.03230](https://arxiv.org/abs/2103.03230)) — classic `O(BD²)` 2nd-order baselines with multiple sensitive loss weights; we did not run matched comparisons against them here.
