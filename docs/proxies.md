# Representation & Alignment Proxies

An extensible catalog of **label-free representation proxies** — diagnostics computed from a single modality's frozen embeddings (and its multi-view augmentations or paraphrases) to pre-screen checkpoints, layers, pooling rules, and training recipes before running downstream probes or paired cross-modal alignment.

> **Core rule:** Unimodal proxies measure view-invariance and spread under one specific augmentation contract — never downstream task accuracy or guaranteed cross-modal convergence. Always score `random_init` / `step-0` controls under the **same preprocessing**, and always verify on the actual downstream task or held-out cross-modal split.

**Tags:** `[Paper]` published formulation · `[Adapted]` published formulation with disclosed changes · `[Our formulation]` our combination of established components · `[Classical]` pre-SSL baseline · `[Tested]` benchmarked in this repo · `[Extrapolated]` not directly benchmarked here.

**Companion artifacts:**
- **Lean 4 proofs:** [`lean/StableSSL/Proxies.lean`](../lean/StableSSL/Proxies.lean) (16 declarations, zero `sorry`, zero project axioms) · **Parity tests:** [`tests/test_proxies.py`](../tests/test_proxies.py)
- **CPU benchmark report:** [`benchmarks/unimodal-proxies.md`](../benchmarks/unimodal-proxies.md) · [`benchmarks/analysis/unimodal_proxies.py`](../benchmarks/analysis/unimodal_proxies.py) · [`benchmarks/examples/unimodal_proxies.py`](../benchmarks/examples/unimodal_proxies.py)

---

## 1. Proxy Catalog

All proxies below take multi-view embeddings $Z \in \mathbb{R}^{V \times N \times D}$ from one frozen representation (`encoder_H` or `projector_Z`). Fit any preprocessing strictly on a disjoint unimodal `fit` split (`fit_views`), never on the evaluation gallery.

| Proxy | Provenance | Direction | Preprocessing | Hyperparameters | Best Used For `[Tested]` | Main Caveat |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **`InfoNCE (centered)`** (`infonce_cent`) | `[Adapted]` ([arXiv:2611.02917](https://arxiv.org/abs/2611.02917)) | Lower | Fit-only centering → L2 norm | $\tau = 0.1$ *(or $0.05$)*, gallery $N$ | **Safest general default** for cross-loss pre-screening without whitening random noise | Gallery-size ($N$) and $\tau$ dependent; weaker on one scratch `CC-PR` width sweep (`+0.25`) |
| **`InfoNCE (C_w-whitened)`** (`infonce_cw`) | `[Our formulation]` | Lower | Fit-only centering + multi-view LW within-view whitening $C_w^{-1/2}$ → L2 norm | $\tau = 0.1$ (analytical LW) | **Strongest text ranking** across all 10 regimes and top zero-pair layer selector under unclipped readouts | Lifts untrained controls above weak `LN` runs — **always include `step-0` / `random_init`**; readout-dependent layer selection |
| **`InfoNCE (Tikhonov ZCA)`** (`infonce_zca`) | `[Our formulation]` | Lower | Fit-only centering + mild Tikhonov ZCA ($\eta = 0.7$, single-pass covariance) → L2 norm | $\tau = 0.1$, $\eta = 0.7$ | `LN` and small-batch (`B = 32`) regimes without needing view pairs to fit the whitener | Trails `cent` / `cw` slightly on warm `BN` extended `MantisV2` |
| **`MMSE-LW`** (`mmse_lw`) | `[Our formulation]` | Lower | None *(translation- & orthogonal-invariant; cluster LW on $\Sigma_W$)* | None | **Hyperparameter-free** complement; leads `20k` scratch `LN` and warm `BN` `FFT` | Inverts `SIGReg` `BN` vs. `LN`; weak on warm `BN B = 32`; unshrunk limit is `GL(D)`-invariant |
| **`InfoNCE (raw)`** (`infonce_raw`) | `[Paper]` ([arXiv:2611.02917](https://arxiv.org/abs/2611.02917)) | Lower | L2 norm only | $\tau = 0.1$, gallery $N$ | **Projector space $Z$** or single-loss sweeps | Fails on frozen backbone $H$ across mixed SSL losses (inverts `BN` vs. `LN`) |
| **`Augmentation Gap Ratio`** (`aug_gap_cent`, $\Delta_X / \sigma_X$) | `[Adapted]` ([arXiv:2611.02917](https://arxiv.org/abs/2611.02917)) | Higher | Fit-only centering → L2 norm | RBF $\omega = 1.0$ | Direct RBF diagnostic ($\Delta_X / \sigma_X = \chi\cos\theta_X$) without InfoNCE's $\tau$ relaxation | Scales with $\chi$ and $N$ (compare only at matched $N$ and view contract; raw $\Delta_X \le 1 - e^{-2\omega}$) |
| **`CC-PR`** (`ccpr_cent`) | `[Adapted]` ([`CCPRLoss`](losses/cc-pr.md)) | Lower | Fit-only centering → L2 norm | $p = 0.5$, `exact_b1` | Deterministic $O(VND^2)$ spherical-moment check linked to our Hermite bounds | Weaker cross-modal text ranking than InfoNCE / `MMSE-LW` |
| **Sanity baselines** (`RankMe`, `RankMe_c`, `PR_c`, `pos_cos_raw`) | `[Classical]` / `[Paper]` | Higher | Raw or centered SVD; raw unit cosine | None | **Mandatory controls** to check whether a proxy beats pure rank or positive alignment | `RankMe` hurts extended-grid layer selection; `pos_cos_raw` correlates **negatively** on pooled text |

*Adding a new proxy:* (1) formalize key invariances, bounds, or counterexamples in [`lean/StableSSL/Proxies.lean`](../lean/StableSSL/Proxies.lean), (2) add parity and edge-case tests in `tests/` and `benchmarks/tests/`, (3) evaluate with strict `fit → val → test` separation, unstratified zero-label sampling, and sanity baselines, and (4) add a row above with both wins and caveats.

---

## 2. Empirical Scope: What Works and Where Proxies Fail `[Tested]`

Full per-regime tables, 95% CIs, LOFO checks, and control diagnostics live in **[`benchmarks/unimodal-proxies.md`](../benchmarks/unimodal-proxies.md)** (`175` trained + `6` control text banks; `58` trained + `4` control vision banks).

### Where they help

- **Cross-loss text pre-screening:** Once fit-only centering, Tikhonov ZCA, or $C_w$ whitening removes loss-dependent mean offsets on frozen backbone `L12`, post-hoc InfoNCE tracks held-out cross-modal Ridge `Recall@10` to both frozen `MantisV2` (including unseen novel concepts) and classical `FFT`. Across all `10/10` homogeneous text regimes on extended `MantisV2`, `infonce_cw` stays in $\rho_s \in [+0.794, +1.000]$ (`+0.938` pooled across `116` arms, `+0.902` on `FFT`), and `infonce_cent` stays in `[+0.762, +1.000]` in `9/10` regimes. Target choice still matters: on warm `BN` `FFT`, `mmse_lw` (`+0.881`), `infonce_zca` (`+0.873`), and `infonce_raw` (`+0.837`) edge `infonce_cent` (`+0.622`) and `infonce_cw` (`+0.666`).
- **Zero-pair layer selection (`{L4, L8, L12}`) — readout-dependent:** Picking one layer per run from unimodal validation paraphrases with `infonce_cw` improves held-out extended-grid (`1e-6..1e3`) `MantisV2` by **`+1.28 pp`** (arm-clustered 95% CI `[+0.57, +2.18]`, oracle regret `1.54 → 0.26 pp`) and 5-axis accuracy by **`+1.53 pp`** `[+0.65, +2.65]`, beating `RankMe` (`-0.15 pp`; centered `RankMe_c` `-3.08 pp`). However, under the clipped original Ridge grid (`0.1..1e3`, which heavily underfits `L4`), the exact same `infonce_cw` layer choices **reverse to `-0.64 pp`** `[-1.37, -0.06]`, whereas `mmse_lw` gains `+0.26 pp` `[+0.01, +0.60]`. Layer-selection gains require an unclipped readout.
- **Vision collapse detection (`LN`, `B = 32`):** On `ImageNette LN B = 32` ($n = 6$), `infonce_cent`, `infonce_zca`, `infonce_cw`, `mmse_lw`, `aug_gap_cent`, and `RankMe` all rank held-out accuracy and class `mAP@10` at `+1.000` (ahead of `infonce_raw` `+0.943`).

### Where they fail, invert, or stay inconclusive

- **Raw InfoNCE on backbone $H$ vs. projector $Z$:** Across `115` matched trained text arms, raw InfoNCE tracks `MantisV2` well in projector space $Z$ (`+0.920` orig / `+0.858` ext) but drops sharply on frozen backbone `L12` $H$ (`+0.447` / `+0.372`), inverting `BN` vs. `LN` on both `SIGReg` and `Shared Gaussianization`. Note that `mmse_lw` also inverts the `SIGReg` `BN`/`LN` pair (`0.606` vs. `0.584`) and drops on warm `BN B = 32` (`+0.236` extended `MantisV2`).
- **Healthy balanced images (`ImageNette BN`, inconclusive / negative):** On `12` healthy `ImageNette BN` arms, 2-crop proxies have wide CIs spanning zero on `last4` 10-class accuracy (`+0.02..+0.17`, CIs roughly `[-0.7, +0.8]`) and class `mAP@10` (`-0.15..-0.01`), and negative point estimates on `l12` accuracy (`-0.33..-0.47`). High correlation with internal train-crop `R@1` (`+0.75..+0.91`) is a same-task consistency check on the same 2-crop distribution, not coarse-class prediction.
- **View-contract shortcuts ($J_X \ne J_Y$):** Any nuisance shared across unimodal views (recording, patient, or device identity) can drive unimodal loss to its floor while cross-modal alignment remains at chance.
- **`C_w` false positives on untrained backbones:** $C_w$ whitening lifts `step-0` / `random_init` controls above degraded `LN` runs (`2.15` / `2.42` vs. `2.59` / `3.04`), mirroring their extended-grid lexical floor while masking that nothing was learned.

---

## 3. Practical Checklist

1. **Keep splits and budgets clean:** Fit preprocessing strictly on unimodal `fit` views and score on disjoint `val` views with unstratified sampling (`0` cross-modal pairs, `0` labels). Disclose any cross-modal pairs used to tune $\tau$, $\eta$, or select among proxies separately as validation budget.
2. **Tag representation space:** Always record whether features come from `encoder_H` or `projector_Z`; do not apply raw uncentered InfoNCE across heterogeneous backbones in $H$.
3. **Use a small complementary panel + controls:** Pair `infonce_cent`, `infonce_cw`, and hyperparameter-free `mmse_lw` with `RankMe` and `random_init` / `step-0` controls under the exact same preprocessing.
4. **Match the proxy to the view contract:** Use unimodal proxies to prune degraded layers/recipes and catch collapse cheaply — never as a substitute for held-out class validation on healthy image runs or final cross-modal test splits.

---

## 4. Formal Bounds & Counterexamples (Lean 4)

The theorems below are machine-checked over the reals for uniformly weighted finite samples ($N \ge 2$) in [`lean/StableSSL/Proxies.lean`](../lean/StableSSL/Proxies.lean) (zero `sorry`, zero project axioms) and paired with PyTorch parity checks in [`tests/test_proxies.py`](../tests/test_proxies.py). Population extensions and empirical interpretations are marked explicitly.

### Exact RBF kernel scale ceiling ($\sigma_X < 1/2$)

For unit vectors $x_1, \dots, x_N \in S^{D-1}$ and Gaussian kernel $K_{ij} = \exp(\omega(\langle x_i, x_j\rangle - 1)) \in [e^{-2\omega}, 1]$ ($\omega = 1/\sigma^2 > 0$), define the uniformly weighted V-statistic centered scale $\sigma_X := \left(\frac{1}{N^2}\sum_{i,j=1}^N (K^c_{ij})^2\right)^{1/2}$. Because double-centering is shift-invariant and an orthogonal contraction in Frobenius norm, shifting by $(1 + e^{-2\omega})/2$ yields the exact finite-sample ceiling (extending analytically to any spherical distribution):

$$
\sigma_X \le \frac{1 - e^{-2\omega}}{2} < \frac{1}{2}.
$$

At $\omega = 1$, the maximum is $(1 - e^{-2})/2 \approx 0.432332$, attained by balanced antipodal support ($N = 2$, $x_1 = -x_2$). Across all `846` text and vision bank rows in our study, the observed maximum is `0.4082`.

- **Correction to [arXiv:2611.02917](https://arxiv.org/abs/2611.02917):** Appendix K (Figs. 33b and 35 in the arXiv PDF) plots Theorem 2 curves at $\sigma_X \in \{0.8, 1.0, 1.2\}$, all above the theoretical ceiling. At realistic $\sigma_X \le 0.432$, $\tau = 0.1$, $\omega = 1$, and empirical losses $L_X \approx 0.12\text{–}0.32$ (even with $\varepsilon_X = 0$), Theorem 2's upper bound exceeds $1$.
- **Lean 4:** [`doubleCenter_sub_const`](../lean/StableSSL/Proxies.lean), [`doubleCenter_frobSq_le`](../lean/StableSSL/Proxies.lean), [`kernelScale_le_half_range`](../lean/StableSSL/Proxies.lean), [`rbf_centered_scale_le`](../lean/StableSSL/Proxies.lean), [`rbf_centered_scale_antipodal_attained`](../lean/StableSSL/Proxies.lean).

### Infeasibility of $L < L_1$ in Theorem 1

For $a, b, D > 0$ and $\chi > 0$, Mashiah et al.'s unclamped chain $a - b L \le \chi\sqrt{D L}$ implies the non-strict lower bound:

$$
L \ge L_1 := \left(\frac{2a}{\sqrt{\chi^2 D + 4ab} + \chi\sqrt{D}}\right)^2.
$$

Thus the region $L \in (0, L_1)$ where the clamped scalar function equals $1$ contains no feasible encoder at finite $\chi > 0$. At $\tau = 0.1, \omega = 1, \chi = 1$, the symmetric ($\theta_X = \theta_Y < \pi/4$, $\cos\theta_X > 1/\sqrt{2}$) positive-CKA window is $L \in [0.0166, 0.0262]$ (vs. $a/b \approx 0.1030$ where $\cos\theta_X = 0$, and $\sim 2\times 10^{-5}$ at $\chi = \sqrt{1023}$), while real encoders sit at normalized $L \approx 0.12\text{–}0.32$. Unimodal InfoNCE is therefore useful as an **empirical ranking proxy**, not a tight certificate.

- **Lean 4:** [`infeasibility_lower_root`](../lean/StableSSL/Proxies.lean).

### Direct spherical moment bounds (`CC-PR` and `Angular Log-MMD`)

Using the Hermite-at-0 quadratic bound $e^{\omega c} \le 1 + \omega c + (e^\omega - 1 - \omega) c^2$ and secant bound $|e^{\omega c} - 1| \le (e^\omega - 1)|c|$ on $[-1, 1]$, we avoid InfoNCE's log-MGF relaxation (which scales $M_2$ by $(1 + 4/\log 2)\tau R_\tau \approx 19.8\times$ at $\tau = 0.1$). Let $m_{2,V} := \frac{1}{N^2}\sum_{i,j} \langle x_i, x_j\rangle^2 = \frac{1}{N} + \frac{N-1}{N} M_{2,U}$ be the diagonal-inclusive V-statistic second moment ($m_{2,V} \to M_{2,U}$ as $N \to \infty$), $\bar{x} = \frac{1}{N}\sum_i x_i$, and $A_X := \frac{1}{N}\sum_i \langle x_i, x_i^+\rangle$ be mean positive cosine (ideal $A_X = 1$):

- **`CC-PR` kernel & scale bounds:**
  $$
  \hat{S}_X := \frac{1}{N^2}\sum_{i,j} K_{ij} \le e^{-\omega}\!\left(1 + \omega \|\bar{x}\|^2 + (e^\omega - 1 - \omega) m_{2,V}\right), \qquad \sigma_X \le (1 - e^{-\omega})\sqrt{m_{2,V}}.
  $$
- **`Angular Log-MMD` gap bound:**
  $$
  \Delta_X := \frac{1}{N}\sum_i \exp\!\big(\omega(\langle x_i, x_i^+\rangle - 1)\big) - \hat{S}_X \ge \exp\!\big(\omega(A_X - 1)\big) - \hat{S}_X
  $$
  (ideal gap $1 - e^{-\omega} \approx 0.632$ at $\omega = 1$, vs. $0.432$ under the linear relaxation).
- **Bhatia–Davis variance bound:** $\sigma_X^2 \le (1 - \hat{S}_X)(\hat{S}_X - e^{-2\omega})$.
- **Lean 4:** [`exp_quad_upper`](../lean/StableSSL/Proxies.lean), [`exp_sub_one_abs_le`](../lean/StableSSL/Proxies.lean), [`ccpr_independent_kernel_upper`](../lean/StableSSL/Proxies.lean), [`rbf_scale_le_m2`](../lean/StableSSL/Proxies.lean), [`mmd_gap_lower_bound`](../lean/StableSSL/Proxies.lean), [`kernelScale_sq_bhatia_davis`](../lean/StableSSL/Proxies.lean).

### View-contract mismatch ($J_X \ne J_Y$)

For four unit vectors representing normalized centered kernels (two encoders and two distinct augmentation kernels $J_X \ne J_Y$), the spherical triangle inequality adds an irreducible mismatch angle $\theta_{\mathrm{view}} = \angle(\widehat{J_X - 1}, \widehat{J_Y - 1})$:

$$
\mathrm{CKA}(E_X, E_Y) \ge \cos\!\big(\min\{\pi,\, \theta_X + \theta_{\mathrm{view}} + \theta_Y\}\big).
$$

- **Lean 4:** [`arccos_triangle`](../lean/StableSSL/Proxies.lean), [`view_mismatch_triangle`](../lean/StableSSL/Proxies.lean).

### Geometry counterexamples (`MMSE-LW` vs. linear CKA, and mean offset)

1. **`GL(D)` invariance vs. linear CKA:** For two differently stretched 2D isotropic clouds $P = \mathrm{diag}(s, 1)$ and $Q = \mathrm{diag}(1, s)$ ($s > 0$), unshrunk zero-jitter Pillai trace (`MMSE`) is invariant (`= 1/2`), whereas their mutual 2D linear CKA equals $2s^2 / (s^4 + 1) \to 0$ as $s \to \infty$. In the finite-sample `MMSELWLoss` / `unimodal_mmse_lw_proxy` estimator, exact `GL(D)` invariance is broken by the isotropic shrinkage target $\mu_w I$, refitted shrinkage intensity $\alpha_{\mathrm{LW}}$, and isotropic numerical jitter ([`tests/test_proxies.py`](../tests/test_proxies.py)).
2. **Mean-offset collapse of raw L2 cosine:** Shifting orthogonal unit vectors $e_1, e_2$ by $c(e_1 + e_2)$ drives raw L2-normalized cosine to $(2c^2 + 2c)/(2c^2 + 2c + 1) \to 1$ as $c \to \infty$; subtracting the recovered shared offset restores orthogonality.
- **Lean 4:** [`unshrunk_mmse_gl_vs_linear_cka`](../lean/StableSSL/Proxies.lean), [`mean_offset_l2_cosine`](../lean/StableSSL/Proxies.lean).
