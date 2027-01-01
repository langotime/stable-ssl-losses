# Representation & Alignment Proxies

This guide is an extensible catalog of **zero-label / zero-pair representation proxies** — diagnostics computed strictly from a single modality's frozen embeddings (and its multi-view augmentations or paraphrases) to pre-screen checkpoints, layers, pooling rules, and training recipes *before* paying for downstream probes or paired cross-modal alignment.

> **Core rule:** Unimodal proxies measure **view-invariance vs. spread geometry under a specific augmentation contract** — never downstream task accuracy or guaranteed cross-modal convergence. Always compare against `random_init` / `step-0` controls under the **same preprocessing**, and always verify on the actual downstream task or cross-modal split.

**Provenance & evidence tags:**
- **Provenance:** `[Paper]` published formulation · `[Adapted]` published formulation with disclosed changes · `[Our formulation]` our combination of established components · `[Classical]` pre-SSL baseline.
- **Evidence:** `[Tested]` directly benchmarked in this repository · `[Extrapolated]` not directly benchmarked here · `[Paper result]` reported by original authors.

**Companion artifacts:**
- **Formal Lean 4 proofs over the reals:** [`lean/StableSSL/Proxies.lean`](../lean/StableSSL/Proxies.lean) (16 declarations, zero `sorry`, zero project axioms)
- **PyTorch numerical parity tests:** [`tests/test_proxies.py`](../tests/test_proxies.py)
- **243-bank CPU benchmark report (zero GPU, zero PyTorch):** [`benchmarks/unimodal-proxies.md`](../benchmarks/unimodal-proxies.md) · [`benchmarks/analysis/unimodal_proxies.py`](../benchmarks/analysis/unimodal_proxies.py) · [`benchmarks/examples/unimodal_proxies.py`](../benchmarks/examples/unimodal_proxies.py)

---

## 1. When Unimodal Proxies Help — and What They Cannot Certify

Mashiah et al. ([arXiv:2611.02917](https://arxiv.org/abs/2611.02917)) show that low population unimodal InfoNCE loss in two modalities implies high cross-modal RBF Centered Kernel Alignment ($\mathrm{CKA\text{-}RBF}$) **if** both modalities share the same semantic augmentation kernel $J_X = J_Y$ and draw modality-specific nuisances independently. Across `243` published embedding banks in this repository (`181` text banks = `175` trained + `6` controls across `L4/L8/L12/projection`, and `62` vision banks = `58` trained + `4` `random_init` controls across `l12/last4`), our Lean 4 audit and zero-leakage CPU study establish a concrete operational boundary:

- **Where unimodal proxies work well `[Tested]`:**
  1. **Pre-screening text SSL losses and recipes for cross-modal alignment:** Once fit-only unimodal **centering**, **mild Tikhonov ZCA ($\eta = 0.7$)**, or **$C_w$ whitening** removes loss-dependent mean offsets and anisotropy on frozen backbone `L12`, post-hoc unimodal InfoNCE tracks held-out cross-modal Ridge `Recall@10` to both frozen `MantisV2` and classical `FFT` anchors, including unseen (`novel`) test concepts. Across **all 10 homogeneous text regimes** on the published extended `MantisV2` Ridge grid, `infonce_cw` achieves arm-level Spearman $\rho_s \in [+0.794, +1.000]$ (`+0.938` `[+0.90, +0.96]` pooled across `116` trained arms; `+0.902` `[+0.84, +0.94]` on `FFT`), and `infonce_cent` achieves $\rho_s \in [+0.762, +1.000]$ in `9/10` regimes (dropping to `+0.250` on `scratch_ccpr_scaling_layer_b128`, where `infonce_zca` `+0.893`, `infonce_cw` `+0.857`, and `mmse_lw` `+0.893` remain strong). Note that target choice matters: on `prerelease_warm_batch_b128`, `infonce_cent` / `infonce_cw` lead on extended `MantisV2` (`+0.968` / `+0.948`), whereas on `FFT orig` `mmse_lw` (`+0.881`), `infonce_zca` (`+0.873`), and `infonce_raw` (`+0.837`) edge `infonce_cent` (`+0.622`) and `infonce_cw` (`+0.666`).
  2. **Readout-dependent zero-pair layer selection (`{L4, L8, L12}`) on frozen text encoders:** Selecting one backbone layer per run purely from unimodal validation paraphrases (0 TS pairs, 0 labels) with `infonce_cw` improves held-out **extended-grid** (`1e-6 .. 1e3`) `MantisV2 Recall@10` by **`+1.28 pp`** (arm-clustered 95% CI `[+0.57, +2.18]`, `55.55% → 56.83%`, cutting oracle regret `83%` from `1.54 → 0.26 pp`) and **5-axis linear accuracy** by **`+1.53 pp`** `[+0.65, +2.65]` (`88.85% → 90.38%`), beating singular-value `RankMe` (`-0.15 pp` `[-0.91, +0.74]` on extended `MantisV2`, `+1.01 pp` on 5-axis Acc; centered `RankMe` `-3.08 pp`). **Crucial readout caveat:** on the published **original clipped** Ridge grid (`0.1 .. 1e3`), which underfits earlier layers severely (`always_L4 = -16.56 pp`), the exact same `infonce_cw` layer choices **lose `-0.64 pp`** `[-1.37, -0.06]` (`51.93% → 51.29%`), whereas `mmse_lw` gains `+0.26 pp` `[+0.01, +0.60]`. Zero-pair layer-selection benefit therefore depends on pairing with an unclipped downstream readout.
  3. **Detecting stress-test collapse on vision (`LN`, `B = 32`):** On `ImageNette LN B = 32` ($n = 6$ arms), `infonce_cent`, `infonce_zca`, `infonce_cw`, `mmse_lw`, `aug_gap_cent`, and singular-value `RankMe` all achieve $\rho_s = +1.000$ on both held-out linear accuracy and class $C_w$ `mAP@10`, ahead of `infonce_raw` (`+0.943`).
- **Where unimodal proxies fail, invert, or remain inconclusive `[Tested]`:**
  1. **Raw uncentered InfoNCE across heterogeneous non-contrastive backbones:** Different SSL losses leave markedly different mean offsets and residual anisotropy on frozen backbone features $H$. At arm level (`n = 115` arms with saved heads), raw InfoNCE correlates strongly with `MantisV2` in **projector space $Z$** (`+0.920` orig / `+0.858` ext) but drops sharply on **frozen backbone `L12` $H$** (`+0.447` orig / `+0.372` ext), inverting `BN` vs. `LN` on `SIGReg` (`6.06` vs. `3.31` despite `61.3%` vs. `37.9%` `MantisV2`) and `Shared Gaussianization` (`4.26` vs. `3.55` despite `54.0%` vs. `43.4%`). Note that **`mmse_lw` also inverts the `SIGReg` `BN` vs. `LN` pair** (`0.606` vs. `0.584`) and drops on `prerelease_warm_batch_b32` (`+0.236` extended `MantisV2`).
  2. **Coarse class transfer on healthy balanced images (`ImageNette BN`, inconclusive / negative):** On healthy `ImageNette BN B = 256` ($n = 12$ arms), unimodal 2-crop proxies show wide CIs spanning zero on `last4` held-out 10-class accuracy (`+0.02` to `+0.17`, CIs roughly `[-0.7, +0.8]`) and class $C_w$ `mAP@10` (`-0.15` to `-0.01`), and negative point estimates on `l12` linear accuracy (`-0.33` to `-0.47`, CIs crossing zero). Meanwhile their high correlation with internal train-crop $C_w$ `R@1` (`+0.75` to `+0.91`) is a same-task consistency check on the same 2-crop view distribution, not independent coarse-class prediction.
  3. **View-contract shortcuts (`J_X ≠ J_Y`):** If unimodal views share a nuisance shortcut (such as static recording, patient, or device identity) absent from the target modality, unimodal loss can approach its floor while cross-modal alignment remains at chance.
  4. **Untrained/random backbones under $C_w$ whitening:** Fitting $C_w$ whitening on an untrained encoder (`initial-scratch_small` or `random-warm_base`) makes its whitened proxy score (`2.15` / `2.42`) look better than degraded trained `LN` runs (`2.59` / `3.04`) — mirroring its extended-grid Ridge lexical floor (`47.9%` / `46.2%`), but masking that no representation was learned.

**Pair and label accounting rule:** Computing any proxy in this catalog uses **zero cross-modal pairs and zero class labels**, provided preprocessing (`mean`, `ZCA`, or `C_w`) is fit strictly on an isolated unimodal `fit` view split and evaluated on a disjoint unimodal `val` view split (with unstratified sampling). If any cross-modal pairs or labels are used to pick proxy hyperparameters ($\tau$, $\eta$) or select among candidate proxies, disclose them separately as validation/selection budget.

---

## 2. Proxy Catalog

This catalog is structured to grow as additional unimodal, spectral, and trajectory proxies are formalized and audited. All proxies below operate on multi-view embeddings $Z \in \mathbb{R}^{V \times N \times D}$ from one frozen representation (`encoder_H` or `projector_Z`), with preprocessing fit strictly on a separate unimodal `fit_views` split.

| Proxy | Provenance | Direction | Preprocessing | Hyperparameters | Primary Role `[Tested]` | Main Failure Mode / Caveat |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **`InfoNCE (centered)`** (`infonce_cent`) | `[Adapted]` from [arXiv:2611.02917](https://arxiv.org/abs/2611.02917) | Lower is better | Fit-only mean centering → L2 unit norm | $\tau = 0.1$ *(check $\tau = 0.05$)*, gallery $N$ | **Safest general default** for cross-loss pre-screening without whitening random noise; `+0.762` to `+1.000` in `9/10` text regimes (`MantisV2 ext`) | Weak on `scratch_ccpr_scaling_layer_b128` (`+0.250`); gallery-size ($N$) and $\tau$ dependent; tracks fine-grained $J_X$, not coarse classes |
| **`InfoNCE (C_w-whitened)`** (`infonce_cw`) | `[Our formulation]` | Lower is better | Fit-only centering + multi-view Ledoit–Wolf within-view whitening $C_w^{-1/2}$ → L2 norm | $\tau = 0.1$, LW shrinkage (analytical) | **Most consistent text ranking** (`+0.794` to `+1.000` across `10/10` regimes on `MantisV2 ext`; `+0.941` orig / `+0.938` ext pooled) and strongest layer selector on extended Ridge (`+1.28 pp`) & 5-axis Acc (`+1.53 pp`) | **Readout-dependent** layer selection (`-0.64 pp` on clipped `α ≥ 0.1` Ridge); lifts untrained controls above degraded `LN` runs — **always include `step-0` / `random_init`** |
| **`InfoNCE (Tikhonov ZCA)`** (`infonce_zca`) | `[Our formulation]` | Lower is better | Fit-only centering + mild Tikhonov ZCA ($\eta = 0.7$, single-pass covariance, no crop pairs needed to fit) → L2 norm | $\tau = 0.1$, $\eta = 0.7$ | Strong under `LN` & `B = 32` singularity (`+0.958` `MantisV2 ext`, `+0.975` `FFT`), `scratch_ccpr_scaling` (`+0.893`), and `warm_paramfree_ln` (`+1.000`) | Mildly weaker than `cent`/`cw` on `prerelease_warm_batch_b128` extended `MantisV2` (`+0.792` vs. `+0.968`/`+0.948`) |
| **`MMSE-LW` proxy** (`mmse_lw`) | `[Our formulation]` | Lower is better | None needed *(translation- & orthogonal-invariant; cluster LW shrinkage on $\Sigma_W$)* | None *(zero $\tau$, zero $\eta$)* | **Hyperparameter-free** complement; leads `20k` scratch `LN` (`+0.924` `Mantis ext`, `+0.947` `FFT`), `warm_batch_b128` `FFT` (`+0.881`), and clipped-grid layer selection (`+0.26 pp`) | Inverts `warm-sigreg-hist` `BN` vs. `LN` (`0.606` vs. `0.584`); weak on `prerelease_warm_batch_b32` (`+0.236` `Mantis ext`); unshrunk zero-jitter form is `GL(D)`-invariant |
| **`InfoNCE (raw)`** (`infonce_raw`) | `[Paper]` ([arXiv:2611.02917](https://arxiv.org/abs/2611.02917)) | Lower is better | L2 unit norm only | $\tau = 0.1$, gallery $N$ | Strong in **projector space $Z$** (`+0.920` orig / `+0.858` ext across `115` arms); competitive on warm `BN` `FFT orig` (`+0.837`) and `Galaxy10` class `mAP@10` (`+0.612`, wide CI) | **Fails on frozen backbone $H$ across mixed SSL losses** (`+0.380` ext pooled; inverts `BN` vs. `LN` on `SIGReg` and `Shared Gaussianization`) |
| **`Augmentation Gap Ratio` ($\Delta_X / \sigma_X$)** (`aug_gap_cent`) | `[Adapted]` from [arXiv:2611.02917](https://arxiv.org/abs/2611.02917) | Higher is better | Fit-only centering → L2 unit norm | RBF $\omega = 1.0$ | Direct chordal RBF ratio ($\Delta_X / \sigma_X = \chi\cos\theta_X$ in Mashiah et al.); solid layer selector on extended Ridge (`+0.94 pp`) and warm `BN` (`+0.836` ext / `+0.908` orig) | Ratio scales with $\chi$ and $N$ (compare only at matched $N$ and view contract; raw $\Delta_X \le 1 - e^{-2\omega}$); weaker on `scratch_ccpr_scaling` (`+0.321`) and `ccpr_floor` (`-0.029`) |
| **`CC-PR` proxy** (`ccpr_cent`) | `[Adapted]` from [`CCPRLoss`](losses/cc-pr.md) | Lower is better | Fit-only centering → L2 unit norm | $p = 0.5$, floor `exact_b1` | Deterministic $O(VND^2)$ spherical-moment check linked to our Hermite RBF bounds | Weaker cross-modal text ranking than InfoNCE/`MMSE-LW` (`+0.362` pooled `Mantis ext`) |
| **Trivial baselines** (`RankMe`, `RankMe_c`, `PR_c`, `pos_cos_raw`) | `[Classical]` / `[Paper]` | Higher is better | Raw (`RankMe`) or centered (`RankMe_c`, `PR_c`) singular values; raw unit cosine (`pos_cos_raw`) | None | **Mandatory sanity controls** to verify that a proxy beats pure rank or pure positive alignment | `RankMe` loses on extended `MantisV2` layer selection (`-0.15 pp`; centered `RankMe_c` `-3.08 pp`); `pos_cos_raw` is **negatively** correlated on pooled text (`-0.453` orig / `-0.304` ext) |

*Adding a new proxy to this catalog:* Follow the same four-part discipline used for losses — (1) formalize key invariances, bounds, or failure counterexamples in [`lean/StableSSL/Proxies.lean`](../lean/StableSSL/Proxies.lean), (2) add numerical parity and edge-case tests in `tests/` and `benchmarks/tests/`, (3) evaluate with strict `fit → val → test` separation, unstratified zero-label sampling, and trivial baselines across our CPU embedding banks, and (4) document both positive and negative results here.

---

## 3. Formal Bounds, Corrections & Counterexamples (Lean 4)

The mathematical theorems below are machine-checked over the reals for uniformly weighted finite samples ($N \ge 2$) in [`lean/StableSSL/Proxies.lean`](../lean/StableSSL/Proxies.lean) (16 declarations, zero `sorry`, zero project axioms) and paired with PyTorch numerical parity tests in [`tests/test_proxies.py`](../tests/test_proxies.py). Population analogues and empirical interpretations are explicitly separated from the formalized statements.

### Exact RBF kernel scale ceiling ($\sigma_X < 1/2$)

For unit vectors $x_1, \dots, x_N \in S^{D-1}$ and chordal/spherical Gaussian kernel $K_{ij} = \exp(\omega(\langle x_i, x_j\rangle - 1)) \in [e^{-2\omega}, 1]$ ($\omega = 1/\sigma^2 > 0$), define the uniformly weighted V-statistic centered kernel scale $\sigma_X := \left(\frac{1}{N^2}\sum_{i,j=1}^N (K^c_{ij})^2\right)^{1/2}$, where $K^c$ is double-centered. Because double-centering is shift-invariant and an orthogonal contraction in Frobenius norm, shifting by $c = (1 + e^{-2\omega})/2$ yields the exact finite-sample ceiling (which extends analytically to any probability law on $S^{D-1}$):

$$
\sigma_X \le \frac{1 - e^{-2\omega}}{2} < \frac{1}{2}.
$$

At $\omega = 1$ ($\sigma = 1$), the exact maximum is $(1 - e^{-2})/2 \approx 0.432332$, attained by balanced two-point antipodal support ($N = 2$, $x_1 = -x_2$).

- **Empirical check `[Tested]`:** Across all `722` text bank rows, `val_sigma_x_raw` has median `0.0694` and max `0.3850` (`val_sigma_x_cent` median `0.1053`, max `0.4082`). Across all `124` vision bank rows, `crop_sigma_x_raw` has median `0.0244` and max `0.2528` (`crop_sigma_x_cent` median `0.0673`, max `0.2768`).
- **Correction to [arXiv:2611.02917](https://arxiv.org/abs/2611.02917):** Appendix K (Figs. 33b and 35 in the arXiv PDF) plots illustrative Theorem 2 curves at $\sigma_X \in \{0.8, 1.0, 1.2\}$, all strictly above the theoretical ceiling $(1 - e^{-2\omega})/2 < 0.5$. At realistic $\sigma_X \le 0.432$, $\tau = 0.1$, $\omega = 1$, and empirical losses $L_X \approx 0.12\text{–}0.32$ (even with $\varepsilon_X = 0$), Theorem 2's upper bound exceeds $1$ (vacuous).
- **Lean 4 (finite-sample V-stat):** [`StableSSL.Proxies.doubleCenter_sub_const`](../lean/StableSSL/Proxies.lean), [`doubleCenter_frobSq_le`](../lean/StableSSL/Proxies.lean), [`kernelScale_le_half_range`](../lean/StableSSL/Proxies.lean), [`rbf_centered_scale_le`](../lean/StableSSL/Proxies.lean), [`rbf_centered_scale_antipodal_attained`](../lean/StableSSL/Proxies.lean).

### Infeasibility of $L < L_1$ and practical vacuity of Theorem 1

In Mashiah et al.'s Theorem 1 chain, for any $a, b, D > 0$ and $\chi > 0$, the unclamped inequalities $a - b L \le \chi\sqrt{D L}$ imply the non-strict lower bound:

$$
L \ge L_1 := \left(\frac{2a}{\sqrt{\chi^2 D + 4ab} + \chi\sqrt{D}}\right)^2.
$$

Thus the region $L \in (0, L_1)$ where the clamped scalar function $\min(1, [a - bL]_+ / (\chi\sqrt{DL}))$ equals $1$ contains **no feasible encoder** at finite $\chi > 0$. At $\tau = 0.1, \omega = 1, \chi = 1$, the symmetric ($\theta_X = \theta_Y < \pi/4$, i.e., $\cos\theta_X > 1/\sqrt{2}$) positive-CKA window is $L \in [0.0166, 0.0262]$ (vs. $a/b \approx 0.1030$ where $\cos\theta_X = 0$, and shrinking to $\sim 2\times 10^{-5}$ at same-instance concentration $\chi = \sqrt{1023} \approx 32$), whereas real encoders sit at normalized $L \approx 0.12\text{–}0.32$. The practical value of unimodal InfoNCE is therefore as an **empirical ranking proxy**, not a tight numerical certificate.

- **Lean 4:** [`StableSSL.Proxies.infeasibility_lower_root`](../lean/StableSSL/Proxies.lean).

### Direct spherical moment bounds (`CC-PR` and `Angular Log-MMD`)

Passing through InfoNCE's log-MGF relaxation introduces a $(1 + 4/\log 2)\tau R_\tau \approx 19.8\times$ factor on $M_2$ at $\tau = 0.1$. Using the sharp Hermite-at-0 quadratic upper bound on $[-1, 1]$ and the secant bound $|e^{\omega c} - 1| \le (e^\omega - 1)|c|$ on $[-1, 1]$,

$$
e^{\omega c} \le 1 + \omega c + (e^\omega - 1 - \omega) c^2 \qquad \forall\, c \in [-1, 1],
$$

we bound the uniformly weighted V-statistic RBF moments directly from the spherical moments optimized by [`CC-PR`](losses/cc-pr.md) and [`Angular Log-MMD`](losses/angular-log-mmd.md). Let $m_{2,V} := \frac{1}{N^2}\sum_{i,j} \langle x_i, x_j\rangle^2 = \frac{1}{N} + \frac{N-1}{N} M_{2,U}$ be the diagonal-inclusive V-statistic second moment (where $M_{2,U}$ is the off-diagonal U-statistic in `CCPRLoss`; $m_{2,V} \to M_{2,U}$ as $N \to \infty$), let $\bar{x} = \frac{1}{N}\sum_i x_i$, and let $A_X := \frac{1}{N}\sum_i \langle x_i, x_i^+\rangle$ be the mean positive cosine similarity (ideal $A_X = 1$):

- **Direct independent-kernel & scale bounds (`CC-PR`):**
  $$
  \hat{S}_X := \frac{1}{N^2}\sum_{i,j} K_{ij} \le e^{-\omega}\!\left(1 + \omega \|\bar{x}\|^2 + (e^\omega - 1 - \omega) m_{2,V}\right), \qquad \sigma_X \le (1 - e^{-\omega})\sqrt{m_{2,V}}.
  $$
- **Direct gap bound (`Angular Log-MMD`):**
  $$
  \Delta_X := \frac{1}{N}\sum_i \exp\!\big(\omega(\langle x_i, x_i^+\rangle - 1)\big) - \hat{S}_X \ge \exp\!\big(\omega(A_X - 1)\big) - \hat{S}_X
  $$
  (ideal gap $1 - e^{-\omega} \approx 0.632$ at $\omega = 1$, $A_X = 1$, $\hat{S}_X = e^{-\omega}$, vs. $0.432$ under the linear relaxation).
- **Bhatia–Davis variance bound on $\sigma_X^2$:** $\sigma_X^2 \le (1 - \hat{S}_X)(\hat{S}_X - e^{-2\omega})$.
- **Lean 4:** [`StableSSL.Proxies.exp_quad_upper`](../lean/StableSSL/Proxies.lean), [`exp_sub_one_abs_le`](../lean/StableSSL/Proxies.lean), [`ccpr_independent_kernel_upper`](../lean/StableSSL/Proxies.lean), [`rbf_scale_le_m2`](../lean/StableSSL/Proxies.lean), [`mmd_gap_lower_bound`](../lean/StableSSL/Proxies.lean), [`kernelScale_sq_bhatia_davis`](../lean/StableSSL/Proxies.lean).

### View-contract mismatch ($J_X \ne J_Y$)

For any four unit vectors representing normalized centered kernels (the two encoders and two distinct augmentation kernels $J_X \ne J_Y$), the spherical triangle inequality inserts an irreducible mismatch angle $\theta_{\mathrm{view}} = \angle(\widehat{J_X - 1}, \widehat{J_Y - 1})$:

$$
\mathrm{CKA}(E_X, E_Y) \ge \cos\!\big(\min\{\pi,\, \theta_X + \theta_{\mathrm{view}} + \theta_Y\}\big).
$$

Even with $\theta_X = \theta_Y = 0$ (perfect unimodal optimality), large $\theta_{\mathrm{view}}$ destroys cross-modal alignment — explaining why unimodal shortcuts escape unimodal proxy detection and why 2-crop image proxies decouple from coarse 10-class probes.

- **Lean 4:** [`StableSSL.Proxies.arccos_triangle`](../lean/StableSSL/Proxies.lean), [`view_mismatch_triangle`](../lean/StableSSL/Proxies.lean).

### Why `MMSE-LW` and raw cosine behave differently

1. **Unshrunk zero-jitter MMSE is `GL(D)`-invariant, while linear CKA is not:** Comparing two differently stretched 2D isotropic clouds $P = \mathrm{diag}(s, 1)$ and $Q = \mathrm{diag}(1, s)$ ($s > 0$), unshrunk zero-jitter Pillai trace (`MMSE`) is identically invariant (`= 1/2`, via `Covariance.congruence`), whereas the mutual 2D linear CKA between $P$ and $Q$ equals $2s^2 / (s^4 + 1) \to 0$ as $s \to \infty$. In the implemented finite-sample estimator (`MMSELWLoss` / `unimodal_mmse_lw_proxy`), exact `GL(D)` invariance is broken by the isotropic Ledoit–Wolf shrinkage target $\mu_w I$, the refitted shrinkage intensity $\alpha_{\mathrm{LW}}$, and isotropic numerical jitter (verified numerically in [`tests/test_proxies.py`](../tests/test_proxies.py)).
2. **Mean-offset collapse of raw L2 cosine:** Shifting orthogonal unit vectors $e_1, e_2$ by a shared mean offset $c(e_1 + e_2)$ yields L2-normalized cosine $(2c^2 + 2c)/(2c^2 + 2c + 1) \to 1$ as $c \to \infty$; subtracting the recovered shared offset restores orthogonal separation immediately.
- **Lean 4:** [`StableSSL.Proxies.unshrunk_mmse_gl_vs_linear_cka`](../lean/StableSSL/Proxies.lean), [`mean_offset_l2_cosine`](../lean/StableSSL/Proxies.lean).

---

## 4. Practical Playbook (Zero-Pair Pre-Screening)

Based on our [243-bank CPU study](../benchmarks/unimodal-proxies.md):

1. **Always separate `fit` and `val` unimodal view splits (0 cross-modal pairs, 0 labels):** Fit centering, Tikhonov ZCA ($\eta = 0.7$), or $C_w$ whitening on `fit_views`, and score proxies on disjoint `val_views` (never fit whitening on the evaluation gallery). Tag whether features come from `encoder_H` or `projector_Z` — raw InfoNCE behaves very differently in $Z$ (`+0.920` orig / `+0.858` ext across `115` arms) than in $H$ (`+0.447` orig / `+0.372` ext).
2. **Pair `infonce_cent`, `infonce_cw`, and `mmse_lw` with `RankMe` and `step-0` / `random_init` controls:**
   - For cross-loss pre-screening on frozen text backbones, `infonce_cw` (`+0.794` to `+1.000` across `10/10` regimes on extended `MantisV2`) and `infonce_cent` (`+0.762` to `+1.000` in `9/10` regimes) are the most reliable defaults; add hyperparameter-free `mmse_lw` (leads `20k` scratch `LN` and warm `BN` `FFT`), while keeping in mind that `mmse_lw` can invert `SIGReg` `BN`/`LN` and `infonce_cw` lifts untrained controls.
   - For zero-pair layer selection (`L4`/`L8`/`L12`), `infonce_cw` helps cleanly when downstream Ridge uses an unclipped regularization grid (`+1.28 pp` `[+0.57, +2.18]` on extended `MantisV2`, `+1.53 pp` `[+0.65, +2.65]` on 5-axis Acc), but **do not expect gains under a clipped `α ≥ 0.1` Ridge grid** (`-0.64 pp` `[-1.37, -0.06]`).
3. **Respect the view contract (`J_X` vs. target task):**
   - When the unimodal view kernel aligns closely with target semantics (paraphrases of synthetic time-series descriptions, or detecting `LN`/`B = 32` collapse), proxies provide strong rank ordering.
   - When views capture fine-grained instance identity while the target is a coarse class partition (healthy `ImageNette BN` or `Galaxy10` 10-class probes), do not use 2-crop proxies as a substitute for held-out class validation.
4. **Never skip downstream / cross-modal verification:** Use unimodal proxies to prune clearly degraded layers/recipes and surface collapse cheaply — never as a final benchmark metric.
