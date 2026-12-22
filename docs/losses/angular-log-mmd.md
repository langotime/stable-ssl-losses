[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `Angular Log-MMD`

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`BERT-base`/`BERT-small` text, 6L event transformer; not yet benchmarked on images, `10k+` horizons, or ImageNet-1K/billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.

| Property | Value |
| :--- | :--- |
| **Family** | Spherical (deterministic higher-order kernel MMD, log-coupled) |
| **Provenance** | `[Our formulation]` using the **Wang & Isola (2020)** Gaussian uniformity kernel (`t = 2/3`) + exact `_0F_1` baseline in log space |
| **Implementation** | [`losses/spherical.py`](../../losses/spherical.py) · `AngularLogMMDLoss` · `build_loss("angular_log_mmd")` |
| **Upstream / Related** | Wang & Isola official repo: [SsnL/align_uniform](https://github.com/SsnL/align_uniform) ([arXiv:2005.10242](https://arxiv.org/abs/2005.10242)) · Parakhin et al. Wristband ([arXiv:2605.08749](https://arxiv.org/abs/2605.08749)) |
| **Precision & Cost** | **Mixed `fp64`/`fp32`** (`fp64` pairwise Gram, `exp`, `_0F_1` baseline under `@compiler_disable`; `fp32` positive coherence & outer log; AMP disabled) · deterministic · $O(V B^2 D)$ — practical for $B \le 256$ |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** Moderate **`BatchNorm`** batches ($B \le 256$) where you want **deterministic, slice-free higher-order angular uniformity** with zero random projections and zero Monte Carlo gradient noise (strong on warm-start `BN` text at `B = 32–128` and discrete event streams).
- **Avoid when:**
  - **`LayerNorm` projectors** — consistently drops `-5.5` to `-11.0 pp` behind [`CC-PR`](cc-pr.md) and compresses projector rank (projector `RankMe = 26–84` vs `157–182`).
  - **Large batches ($B \ge 512$)** — quadratic $O(V B^2 D)$ pairwise cost grows fast (switch to `CC-PR` or sliced [`Spherical log-SWD`](spherical-log-swd.md)).
  - **Images or long-horizon (`10k+`) runs** — `[Extrapolated]` (not yet benchmarked on images or `10k+` steps).

---

## 2. Exact Mathematics & Symmetry

On L2-normalized vectors $u_{v,b} = z_{v,b} / \max(\|z_{v,b}\|_2, 10^{-6}) \in S^{D-1}$ ($D \ge 2$), apply the Wang & Isola (2020) hyperspherical RBF kernel at Parakhin's chordal balance $t = \beta\alpha^2 = 8 \cdot \frac{1}{12} = \frac{2}{3}$ ($\kappa = 2t = \frac{4}{3}$):

$$k_{\text{ang}}(u_i, u_j) = \exp\!\Big(-\tfrac{2}{3}\|u_i - u_j\|^2\Big) = \exp\!\big(\kappa(\langle u_i, u_j\rangle - 1)\big), \qquad \kappa = \tfrac{4}{3}.$$

By Funk–Hecke / rotational invariance on $S^{D-1}$, the exact uniform expectation is closed-form via the confluent hypergeometric limit function ${}_0F_1$:

$$E_{\text{unif}}(D, \kappa) = \mathbb{E}_{u, u' \sim \mathrm{Unif}(S^{D-1})}\!\big[e^{\kappa(\langle u, u'\rangle - 1)}\big] = e^{-\kappa}\,{}_0F_1\!\left(\frac{D}{2};\,\frac{\kappa^2}{4}\right) = e^{-\kappa}\sum_{m=0}^{\infty}\frac{(\kappa^2/4)^m}{m!\,(D/2)_m},$$

which is strictly positive and monotonic; at default $t_{\text{kernel}} = 2/3$ and $D \ge 2$, the series converges to full IEEE-754 `fp64` precision in $\le 32$ terms (the implementation allows up to `512` terms and raises an explicit error if non-convergent for extreme custom $t_{\text{kernel}}$). The deterministic V-statistic `MMD²` and log-coupled loss are:

$$\mathrm{MMD}^2_V(u_v) = \max\!\left(\frac{1}{B^2}\sum_{i,j=1}^{B} k_{\text{ang}}(u_{v,i}, u_{v,j}) - E_{\text{unif}}(D, \kappa),\; 0\right)$$

$$\mathcal{L}_{\text{ang-mmd}} = -\log\max(I_{\text{inv}}, 10^{-6}) + \frac{p}{V}\sum_{v=1}^{V}\log\!\big(\mathrm{MMD}^2_V(u_v) + \varepsilon_{\log}\big), \qquad p = 0.5,\;\varepsilon_{\log} = 0.01.$$

### Built-In Finite-Sample Batch Damping (V-Statistic Bias)
Because the diagonal self-pairs ($i = j$, $k_{\text{ang}} = 1$) are included, $\mathrm{MMD}^2_V$ is Mercer-nonnegative (avoiding unbiased Epps–Pulley's negative-view clamping) and carries an exact finite-sample expectation under $\mathrm{Unif}(S^{D-1})$ of:

$$\mathbb{E}_{\text{unif}}\!\big[\mathrm{MMD}^2_V\big] = \frac{1 - E_{\text{unif}}(D, \kappa)}{B} \approx \frac{0.735}{B} \quad (D = 256, \kappa = 4/3).$$

This equals **`~0.0057` at `B = 128`** and **`~0.0229` at `B = 32`**. Combined with explicit `log_eps = 0.01`, the effective floor in `MMD²` units at `B = 32` is **`~0.033`**. *(Scale note: expanding $k_{\text{ang}}$ to second order gives $\mathrm{MMD}^2 \approx e^{-\kappa}(\kappa^2/2) M_2 \approx 0.234\,M_2$ for zero-mean views, so `0.033` in `MMD²` units corresponds to an `M_2`-equivalent floor of `~0.14` — roughly `4.5×` stronger damping than `CC-PR`'s `1/B = 0.03125`.)*

### What We Changed vs. Original Formulations (Hyperparameters Removed)
- **Dropped the radial Wristband branch completely:** In our five-image truncated reflected-kernel radial+angular re-implementation of Parakhin et al. (`arXiv:2605.08749`) with radial $W_2$ and diagonal KL, **radial gradients took `99.2%–99.9%` of gradient norm** (`total_grad_ratio = 14.5×–69.4×`), collapsing scratch text below `random_init` and trailing `Angular Log-MMD` by `3.9–35.7 pp`. Dropping the radial branch eliminated `λ_rad`, `λ_mom`, and radial gradient takeover. *(Note: specific to our re-implementation; does not refute the original paper's own training recipe.)*
- **Exact `_0F_1` baseline + log-coupling:** Eliminated Monte Carlo baseline calibration, random projection slice counts (`M`), and additive `λ` tuning.

---

## 3. Mechanistic Behavior

### Why Radial Wristband Took Over (Candidate $O(\sqrt{D})$ Jacobian Mechanism)
For the radial probability integral transform $t = F_{\chi^2_D}(\|z\|^2) \in [0, 1]$, on the concentrated high-dimensional shell ($\|z\| \sim \sqrt{D}$) the radial derivative $\mathrm{d}t / \mathrm{d}\|z\| = 2\|z\| f_{\chi^2_D}(\|z\|^2) = O(1)$, whereas the angular projection $u = z/\|z\|$ has tangential Jacobian $O(1/\sqrt{D})$ (`1/16` at $D = 256$). Balancing *expected squared chordal distances* ($\alpha^2 = 1/12$) does not balance Euclidean *gradient norms*, plausibly creating an $O(\sqrt{D})$ radial-to-tangential imbalance. Removing the radial term restores `reg_rad_frac = 0.000` and keeps `tan_r` in **`1.27–1.76`** across every tested batch size.

### Why It Struggles Under `LayerNorm` (Candidate Mechanism)
Expanding $k_{\text{ang}}(u_i, u_j) = \exp(\kappa(\langle u_i, u_j\rangle - 1))$ around $\langle u_i, u_j\rangle = 0$ at $\kappa = 4/3$:
- The **1st-order mean-centering term** carries weight $\kappa = 1.333$,
- While the **2nd-order covariance/rank term** carries weight $\kappa^2/2 = 0.889$.

With `BatchNorm1d` in the projector's hidden layers (stabilizing hidden-layer centering across the batch; note the final projector output layer is unnormalized), this softer $\kappa = 4/3$ kernel remains well-conditioned. Under `LayerNorm`, the weaker 2nd-order coefficient relative to `CC-PR`'s pure quadratic `log(M_2 + f)` coincides with `2–6×` lower projector `RankMe` (`26–84` vs `157–182` for `CC-PR LN`).

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Warm-Start Text (`BN`, `B=128`)** | `D=256`, `p=0.5` | **`38.64%`** canonical R@10 (`tan_r = 1.68`) | **`+1.30 pp`** vs `Spherical log-SWD`, `+5.34 pp` vs `VISReg`, `+9.18 pp` vs `SIGReg`; ties `CC-PR BN` on canonical (trails `-2.4 pp` on multi-style). |
| **Warm-Start Text (`BN`, `B=32`)** | `D=256`, `p=0.5` | **`35.76%`** canonical · `54.33%` multi-style | **`+2.26 pp`** vs `Spherical log-SWD`, `+4.35 pp` vs `VISReg`; ties `CC-PR BN inv_sqrt`. |
| **Scratch Text (`BN`, `B=128`)** | `1.5k` steps | **`14.10%`** canonical R@10 (`tan_r = 1.71`) | **`+7.05 pp`** vs `Spherical log-SWD (p=0.5)`, ties `SIGReg` & `CC-PR BN`. |
| **Event Streams (`1k`, `BN`, `B=128/32`)** | `D=256`, `p=0.5` | **`99.15%` / `99.50%`** coarse F1 · `78.7% / 77.5%` comp. F1 | Above `Spherical log-SWD` (`+0.92 pp`) and `Spherical log-SIGReg` (`+1.37 / +5.04 pp`) at `B=32`. |
| **Warm / Scratch Text (`LN`)** | `B=32–128` | `30.8% / 24.6%` warm · `9.1% / 7.7%` scratch | **`-5.55` to `-11.00 pp`** behind `CC-PR LN`; avoid with `LayerNorm`. |

---

## 5. Known Failure Modes & Limitations

1. **Avoid under `LayerNorm`:** Loses `5.5–11.0 pp` vs `CC-PR LN` with compressed projector `RankMe` (`26–84`).
2. **Weak on from-scratch `BN` small batch (`B = 32`):** Scores `7.03%` canonical R@10 — avoids total collapse unlike `CC-PR BN 1/D` (`3.87%`), yet trails `VISReg` (`-3.74 pp`), `CC-PR BN inv_min` (`-1.82 pp`), and `Spherical log-SWD` (`-1.45 pp`).
3. **Quadratic batch scaling $O(V B^2 D)$:** Fast for $B \le 256$; for $B \ge 512$, switch to `CC-PR` or sliced `Spherical log-SWD` (or spectral Neumann expansions).
4. **Untested regimes:** Images (`ImageNette`/`Galaxy10`) and `10k+` horizons remain `[Extrapolated]`.

---

## 6. Quick Usage

```python
import torch
from losses import AngularLogMMDLoss

views = torch.randn(4, 128, 256, requires_grad=True)   # (V, B, D), B <= 256, BatchNorm
criterion = AngularLogMMDLoss(p=0.5, t_kernel=2.0 / 3.0, log_eps=0.01)
loss, metrics = criterion(views, return_metrics=True)  # metrics: i_inv, mmd2_mean
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Mixed precision: run the pairwise Gram matrix, `exp`, and `_0F_1` baseline subtraction strictly in **`fp64`** under **`@torch.compiler.disable`**; positive coherence and outer log run in **`fp32`** (AMP disabled internally).
  - Leave the cosine Gram matrix `u @ u.T` **unclamped** so near-identical pairs retain smooth gradients (clamping cosines to `[-1, 1]` kills gradients at exact alignment).
  - Validate positive finite `t_kernel` and raise if `_0F_1` fails to converge within 512 terms (default `t_kernel = 2/3, D >= 2` converges in `<= 32` terms).
  - Keep both the V-statistic diagonal (`i == j`) and explicit `log_eps = 0.01`.
- **Minimal regression check:** Verify `_spherical_gaussian_uniform_expectation(D=2, t_kernel=2/3)` matches `exp(-4/3) * I_0(4/3)` to `< 1e-12`, verify finite loss/grad on `(4, 64, 128)`, and verify per-sample scale invariance.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `i_inv`, `mmd2_mean`.
  - *External diagnostics to compute in trainer:* projector `RankMe`, `tan_r`, and wall-clock time if `B > 256`.
- **Conditional symptom → action triage:**
  - Sharp projector `RankMe` compression under `LayerNorm` → switch to `CCPRLoss` or `MMSELWLoss`.
  - Step time grows quadratically at `B >= 512` → switch to `CCPRLoss` or `SphericalLogSWDLoss`.
  - Small-batch from-scratch `BN` (`B <= 32`) underperforms → switch to `LayerNorm` + `MMSELWLoss` or `CCPRLoss`.

</details>
