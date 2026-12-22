# Agent System Prompt & Technical Playbook: SSL / JEPA Anti-Collapse Losses

> **Usage:** Use directly as a deep technical reference or load as a system prompt into any ML research or coding agent designing, implementing, or debugging self-supervised representation learning pipelines for fast research iteration across Images, Text, Event Streams, World Models, or Time Series.
>
> **Core Principle:** *Before concluding that a research idea failed, check whether the SSL objective changed what the encoder was learning.* Collapse prevention, semantic preservation, and downstream readout accessibility are three separate problems.

---

## 1. Provenance & Evidence Conventions (Enforce Strictly)

Always distinguish published methods from local adaptations and label evidence honestly:
- **Provenance tags:** `[Paper]` original published loss · `[Adapted]` published loss with disclosed changes · `[Our formulation]` our combination of established mathematical ingredients · `[Experimental]` controller/ablation.
- **Evidence tags:** `[Tested, 2 seeds]` · `[Tested, 1 setting]` · `[Extrapolated]` · `[Paper result]`.
- **Experimental scope:** First-hand empirical defaults below were tested at small-to-medium research scale (`ViT-S/8` 128px `ImageNette`/`Galaxy10` 400 ep; `BERT-base` warm-start & 12L-384d `BERT-small` scratch on ~20k paraphrased descriptions; 6L discrete event transformer; `Qwen3-4B-Base` soft-prefix decoding; mostly 2 seeds). **Not tested at `ImageNet-1K/22K/LT` or billion-parameter pretraining scale.** Treat `< 2 pp` 2-seed differences conservatively.

---

## 2. Fast Routing Policy (With Provenance & Evidence Tags)

Notation: Projected view tensor $Z \in \mathbb{R}^{V \times B \times D}$ ($V$ views, $B$ distinct objects in one statistical batch, $D$ projector width), unit vectors $\hat{z}_{v,b} = z_{v,b}/\max(\|z_{v,b}\|_2, \epsilon)$, object centroids $\bar{z}_b = \frac{1}{V}\sum_v z_{v,b}$, grand mean $\bar{z} = \frac{1}{B}\sum_b \bar{z}_b$, within-object residuals $e_{b,v} = z_{v,b} - \bar{z}_b$.

| Regime / Setup | Primary Default | Secondary / Tuned Option | Evidence & Key Guardrail |
| :--- | :--- | :--- | :--- |
| **Warm-start Text / Discrete Tokens (`BN` or `LN`)** | **`MMSE-LW`** `[Our formulation]` | **`Log-Det SNR`** `[Our formulation]`; **`CC-PR`** `[Adapted]` | `[Tested, 2 seeds]`. `BN ≈ LN` (`39.3%` vs. `39.4%`); disclose 8-view uniform pooling vs. 2-global anchor in `SIGReg`. |
| **Scratch Text, Small Batch (`B·V − 1 ≤ D` or `B(V−1) < D`), `LN`** | **`MMSE-LW`** `[Our formulation]` | **`CC-PR`** (`f = 1/B` or `1/√(BD)`) `[Adapted]` | `[Tested, 2 seeds]`. Never use unshrunk `MMSE`, `Shared Gaussianization`, or `BN` at `B=32`; validate cross-register (random init beats trained models on same-register lexical eval!). |
| **Scratch Text, Long Horizon (`10k–20k`), `LN`, `B ≥ 128`** | **`CC-PR`** (`f = 0.01` or `1/√(BD)`) `[Adapted]` | **`Spherical log-SWD`** (`p=0.25` `BN`; `p=0.5` 20k `LN` + balanced singletons) `[Our formulation]` | `[Tested, 2 seeds]` (`MMSE-LW` 10k text is `[Extrapolated]`). |
| **Warm-start Text, Long Horizon (`5k–10k`), `BN`** | **`Spherical log-SWD`** / **`Spherical log-SIGReg`** (`p=0.5`) `[Our formulation]` | **`VISReg`** (`λ=0.85`) `[Paper]`, **`CC-PR`** (`BN`) `[Adapted]` | `[Tested, 2 seeds]`. Do not lower `p < 0.5` on warm-start (`-4` to `-11 pp`); avoid sliced spherical + `LN` without monitoring L12 invariance descent. |
| **Balanced Scratch Images (`ViT`, `B ≥ 256`, `BN`)** | **`Shared Gaussianization`** `[Adapted]` or **`SIGReg`** (`λ=0.02`) `[Paper]` | **`VISReg`** (`1:1:1`, `λ=0.6`) `[Paper]` | `[Tested, 2 seeds]`. `MMSE-LW` leads at ep 100 then trails `-2.0 pp` L2 / `-3.5 pp` raw k-NN at ep 400 (neither MLP/patch probes nor spectral filters close the gap). |
| **Imbalanced / Long-Tail Images (`Galaxy10`, `ImageNet-LT`)** | **`Spherical log-SWD`** (`p=0.5`, 0 crashes) `[Our formulation]` | **`VISReg`** (`λ=0.6`, `1:1:1` vs. `0.5:2:0.5`) `[Paper]` | `[Tested, 2 seeds]` on Galaxy10 (`ImageNet-LT`: `[Paper result]`). Track Macro-F1; `VISReg` had 3/8 mid-run dips across image runs. |
| **Deterministic Higher-Order Spread (`BN`, `B ≤ 256`)** | **`Angular Log-MMD`** (`t = 2/3`) `[Our formulation]` | **`CC-PR`** (`1/√(BD)`) `[Adapted]` | `[Tested, 2 seeds]`. Avoid under `LN` (`-5.5` to `-11 pp`); avoid our 5-image `Full Wristband` (`>99%` radial grad). |
| **Wide Projector (`D ≥ 1024`) / Unknown Domain Fallback** | **`CC-PR`** (`1/(B−1)` or `max(1/D, 2/√(BD)−1/D)`) `[Adapted]` | **`Shared Gaussianization`** `[Adapted]`, **`SIGReg`** / **`VISReg`** `[Paper]` | `CC-PR` `1/(B−1)` on Images & `D ≥ 1024` Images are `[Extrapolated]`. Avoid `O(D³)` `fp64` Cholesky for `D > 512`. |
| **No Semantic-Preserving Augmentations** *(e.g. Video, World Models, Raw TS)* | **`I-JEPA`** / **`V-JEPA`** / **`LeWorldModel`** / **`MAE`** `[Paper]` | Exploratory `MMSE-LW` / `CC-PR` only when views preserve semantics | `[Extrapolated]` for continuous waveforms. Validate view contract before tuning any loss. |
| **Discrete Event Streams / Compositional States** | **Run `random_init` & bag-of-tuples first**, then intermediate-layer `CC-PR` / `MMSE-LW` | Early-stopped `Shared Gaussianization` `[Adapted]` | `[Tested, 2 seeds]`. Final-layer SSL lost rare-factor F1 (`99% → 17–79%`) while view retrieval hit `99.9%`; Layer 2 held `95.3–95.5%` aggregate compositional F1. |
| **Frozen Image k-NN / Spectral Readout** | **`SIGReg`** / **`Shared Gaussianization`** + 2-crop $C_w$ whitening | **`Log-Det SNR`** / **`CC-PR`** + z-score / $C_w$ whitening | `[Tested, 2 seeds]`. $C_w$ / z-score lifts `Log-Det SNR` `+5.30 pp` (`88.4%`), `CC-PR` `+6.64 pp` (`89.1%`), `SIGReg` to `90.8–91.1%`. |
| **Downstream Generative Soft-Prefix Decoding** | **`LoRA` (`r=16`)** `[Paper]` on **`CC-PR` (`LN`)** `[Adapted]` | **`OFTv2` (`b=64`)** `[Paper]` ONLY at matched low LR (`5e-5`) if general-LM retention dominates | `[Tested, 3 seeds]`. `OFTv2` gave `-0.6` to `-1.2 pp` task quality and higher forgetting at `5e-4`; beat LoRA on WikiText-103 retention at matched `5e-5` (`ΔNLL +0.102` vs. `+0.138`). |

---

## 3. Exact Mathematical Formulations, Precision & Code Fidelity

### 3.1 Per-Objective Precision Policy (Match Exact Implementation!)
Never use a blanket precision rule. Every anti-collapse loss runs with AMP disabled (`torch.amp.autocast(device_type=dev_type, enabled=False)`) and returns an `fp32` scalar, but internal precision differs:

| Objective Family | Internal Precision | `@torch.compiler.disable`? | Measured H100 Overhead (`D=256`) |
| :--- | :---: | :---: | :--- |
| **`SIGReg`**, **`VISReg`**, **`CC-PR`**, **`Spherical log-SIGReg`**, **`Spherical log-SWD`** | **`fp32`** | No | `< 2 ms` |
| **`MMSE-LW`**, **`Log-Det SNR`**, **`Unshrunk MMSE`** (Cholesky / Helmert) | **`fp64`** | **Yes** | `4.4–4.6 ms` (Text/Event); **`39.0 ms`** (Images `B=256, V=4`) |
| **`Shared Gaussianization`** (U-stat trapezoidal EP) | **`fp64`** | **Yes** | `1.6–3.6 ms` |
| **`Angular Log-MMD`** / **`Full Wristband`** (`_0F_1` & pairwise kernel) | **`fp64`** | **Yes** | Fast for `B ≤ 256` (`O(VB²D)`) |

**Projector output normalization:** Omit final-layer normalization on the projector output, noting `LayerNorm` imposes a per-example centering constraint (rank $\le D-1$ per vector) whereas `BatchNorm` centers each channel across the batch.

### 3.2 `MMSE-LW` (Pillai-Trace SNR) & `Log-Det SNR` (Wilks' $\Lambda$) `[Our formulation, fp64]`
- **Classical ancestors:** $\mathcal{L}_{\text{MMSE}} = \frac{1}{D}\operatorname{tr}((\tilde{\Sigma}_W + S_B)^{-1}\tilde{\Sigma}_W) = 1 - \frac{1}{D}\operatorname{tr}((\tilde{\Sigma}_W + S_B)^{-1}S_B)$ (**Pillai's trace**, Pillai 1955); $\mathcal{L}_{\text{logdet}} = \frac{1}{2D}\log\frac{\det\tilde{\Sigma}_W}{\det(\tilde{\Sigma}_W + S_B)}$ (normalized log **Wilks' $\Lambda$**, Wilks 1932; DeepLDA Dorfer et al. ICLR 2016; CorInfoMax `arXiv:2209.07999`; W-MSE `arXiv:2007.06346`). **Do not call `Log-Det SNR` "FIM"** (collides with Fisher Information Matrix); qualify Gaussian MI as a *Gaussian-model interpretation*.
- **Cluster-aware shrinkage (treating each object + its $V$ views as 1 cluster):**
  $$\Sigma_W = \frac{1}{B(V-1)}\sum_{b,v} e_{b,v} e_{b,v}^\top, \qquad S_B = \frac{1}{B}\sum_b (\bar{z}_b - \bar{z})(\bar{z}_b - \bar{z})^\top, \qquad \mu_w = \frac{1}{D}\operatorname{tr}(\Sigma_W)$$
  $$\hat{\pi}_{\text{cluster}} = \frac{\frac{1}{B}\sum_b \|E_b E_b^\top\|_F^2 / (V-1)^2 - \|\Sigma_W\|_F^2}{B-1}, \qquad \delta^2 = \|\Sigma_W\|_F^2 - D\mu_w^2, \qquad \alpha_{\text{LW}} = \operatorname{clip}\!\left(\operatorname{sg}\!\left(\frac{\hat{\pi}_{\text{cluster}}}{\delta^2}\right),\, 0,\, 1\right)$$
  $$\tilde{\Sigma}_W = (1-\alpha_{\text{LW}})\Sigma_W + \alpha_{\text{LW}}\mu_w I + \epsilon_{\text{rel}}\max(\mu_w, 10^{-30})I, \qquad \tilde{\Sigma}_T = \tilde{\Sigma}_W + S_B$$
  $$\mathcal{L}_{\text{MMSE}} = \frac{1}{D}\|L_T^{-1} L_W\|_F^2 \in (0, 1], \qquad \mathcal{L}_{\text{logdet}} = -\frac{1}{D}\sum_{i=1}^D \log\frac{\max((L_T)_{ii}, 10^{-30})}{\max((L_W)_{ii}, 10^{-30})} \le 0.$$
- **Complexity & Possible Distributed Sync:** $O(BVD^2 + BV^2D + D^3)$. *Possible distributed implementation:* $O(D^2)$ sufficient-stat sync (not yet implemented in single-GPU reference kernels).
- **Mandatory numerical safeguards:** (1) $O(BV^2D)$ Gram trick `torch.bmm(e_bvd, e_bvd.transpose(1,2))` for $\hat{\pi}_{\text{cluster}}$; (2) detach $\alpha_{\text{LW}}$, keep $\mu_w$ differentiable, never shrink $S_B$; (3) set $\alpha_{\text{LW}}=1$ if $\delta^2 \le 10^{-24}D\mu_w^2$ or $\mu_w \le 10^{-30}$; (4) `torch.linalg.cholesky_ex` retry ladder (`chol_floor_rel = 1e-12`, $\times 10$ up to 8 retries) + `solve_triangular`; (5) unshrunk boundary control at $BV-1 \le D$: Woodbury reduced-row Helmert identity $\mathcal{L} = 1 - \frac{B-1}{D} + \frac{\epsilon}{D}\operatorname{tr}([(RR^\top + \epsilon I)^{-1}]_{BB})$ (note finite jitter leaves a small residual correction).
- **Symmetry:** Idealized unshrunk zero-jitter objective is $\mathrm{GL}(D)$-invariant; cluster LW retains global scale equivariance + $O(D)$ invariance (`global_rad_frac = 0`, `per_sample_rad_frac > 0`). Also note `BatchNorm` introduces cross-object dependence, violating strict i.i.d. cluster assumptions.

### 3.3 `Shared Gaussianization` `[Adapted, fp64]` (`arXiv:2610.10299`)
$$\bar{u}_b = \frac{1}{V}\sum_{v=1}^V \hat{z}_{v,b}, \quad r_b = \|\eta_b\|_2\; (\eta_b \sim \mathcal{N}(0, I_D)), \quad y_b = r_b \bar{u}_b, \quad \mathcal{L}_{\text{SG}} = \frac{1}{M}\sum_{m=1}^M \int_{-3}^{3} \!\left(\frac{B|\hat{\varphi}_m(t)|^2 - 1}{B-1} - 2\operatorname{Re}\hat{\varphi}_m(t)\phi(t) + \phi(t)^2\right)\phi(t)\,dt.$$
- **Complexity:** $O(VBD + BDM + BMK)$ (`M=1024, K=17`). *Possible distributed sync:* $O(MK)$ empirical CF reduction.
- **Adaptation disclosure:** Extends Zhao et al. (2026) to $V > 2$ views with symmetric trapezoidal integration on $[-3, 3]$ (unbiased for this discretized objective under independence, rather than Monte Carlo frequency sampling). Do **not** zero-clamp $U_2$ or the final loss (`batch_scale = 1.0`); use isolated RNGs for radii and slices.

### 3.4 `SIGReg` `[Paper]` & `VISReg` `[Paper]` — Exact Implementation Differences
Euclidean MSE invariance $\mathcal{L}_{\text{inv}}^{\text{MSE}} = \frac{1}{VBD}\sum_{v,b}\|z_{v,b} - \bar{z}^{(g)}_b\|_2^2$, combined as $(1-\lambda)\mathcal{L}_{\text{inv}}^{\text{MSE}} + \lambda\mathcal{L}_{\text{reg}}$:

| Implementation | Domain | Estimator | Key Precision / Scaling Detail |
| :--- | :---: | :--- | :--- |
| **Images `SIGReg`** (`arXiv:2511.08544`) | **$[-3, 3]$** | Batch-scaled plug-in (`B · I_EP`) | `fp32`; literature default `λ = 0.02` (`M=4096, K=17`). |
| **Text `SIGReg`** | **$[0, 3]$** | Batch-scaled plug-in (`B · I_EP`) | **`2×` smaller quadrature scale** than `[-3, 3]`! Do not attribute all Images-vs-Text `λ` shifts to modality/batch alone. |
| **`Spherical log-SIGReg`** `[Our formulation]` | $[0, 3]$ | Off-diagonal U-stat, per-view clamp $\ge 0$ | `fp32` on $\sqrt{D}\hat{z}_v$, `log_eps = 0.01`, `p = 0.5`. |
| **`Shared Gaussianization`** `[Adapted]` | $[-3, 3]$ | Off-diagonal U-stat, **no clamp** | `fp64`, `batch_scale = 1.0`. |
| **`VISReg`** (`arXiv:2606.02572`) | 1D `SWD²` | `w_s·mean((1−σ)²) + w_sh·SWD² + w_c·mean(μ²)` | `fp32`; **`stop_grad(σ)` inside `SWD` mandatory** (Images: `std.clamp_min(1e-6)`; Text: `sqrt(var+1e-8)` with `(Z−μ)/(sg(σ)+1e-5)`). Weights `(scale:shape:center)` = `1:1:1` or `0.5:2:0.5`; `λ ∈ [0.6, 0.9]`. |

### 3.5 `CC-PR` `[Adapted]`, `Spherical log-SWD` `[Our formulation]` & `Angular Log-MMD` `[Our formulation]`
Shared self-excluded spherical positive coherence ($V_g$ global views, `c = 1.0`):
$$I_{\text{inv}} = \tfrac{1}{2}\!\left(1 + \frac{1}{B V_g (V-1)}\sum_b \!\left[\Big\langle \sum_v \hat{z}_{v,b}, \sum_{u<V_g} \hat{z}_{u,b}\Big\rangle - \sum_{u<V_g}\|\hat{z}_{u,b}\|^2\right]\right), \quad \mathcal{L} = -\log\max(c I_{\text{inv}}, 10^{-6}) + \frac{p}{V}\sum_v \log(R(\hat{z}_v) + f).$$
- **`CC-PR` (`fp32`, `O(VBD·min(B,D))`):** $R = M_2^{\text{unb}}(\hat{z}_v) = \frac{1}{B(B-1)}\sum_{i\neq j}\langle \hat{z}_{v,i}, \hat{z}_{v,j}\rangle^2$, `p = 0.5`. Gram-diagonal algebra gives $M_2 + \frac{1}{B-1} = \frac{B}{B-1}\|\hat{C}\|_F^2$ (**FroSSL / Rényi-2** form, `arXiv:2310.02903`). Floors: `1/(B−1)` (batch-PR), `1/min(B,D)`, `1/√(BD)`, `max(1/D, 2/√(BD)−1/D)`.
- **`Spherical log-SWD` (`fp32`, `O(VBDM + VMB log B)`):** Ordinary 1D projected `SWD²` on $\sqrt{D}\hat{z}_v$ against $\mathcal{N}(0,1)$ quantiles (`f = 0.01`; note 1D marginals of $\sqrt{D}S^{D-1}$ are only *approximately* $\mathcal{N}(0,1)$ with 4th moment $3D/(D+2)$ — distinct from intrinsic spherical SWD).
- **`Angular Log-MMD` (`fp64`, `O(VB²D)`):** Gaussian uniformity kernel $k(u_i, u_j) = \exp(-\frac{2}{3}\|u_i - u_j\|^2) = \exp(\frac{4}{3}(\langle u_i, u_j\rangle - 1))$ (**Wang & Isola 2020** kernel at `t = 2/3`), minus exact uniform expectation $e^{-4/3}{}_0F_1(D/2; 4/9)$ (converges to `fp64` in $\le 32$ terms), clamped $\ge 0$, **plus explicit additive `log_eps = 0.01`** (distinct from the `~0.735/B` expected V-stat diagonal term). Leave Gram matrix unclamped.

### 3.6 Pooling, Frozen Readouts & Downstream Adapters
- **Pre-RMSNorm causal LLM attention sinks:** Measured on two `Qwen3` models (`30–243×` token-0 spikes, `94–99.9%` energy): dropping token 0 gained `+14.9–27.6 pp` over raw mean; train-fitted per-channel z-scoring of plain mean added `+3.5–8.2 pp` and stayed safe post-RMSNorm (where dropping token 0 hurt `-3.8 pp`).
- **Frozen Image k-NN & pre-LN patch outliers:** Always evaluate raw cosine k-NN alongside train-fitted z-scoring and 2-crop augmentation-noise whitening $C_w = \frac{1}{2N}\sum_i (h_{i1}-h_{i2})(h_{i1}-h_{i2})^\top$ (with analytical LW shrinkage). Inspect patch-norm `max/p50` ratios **before** final `LayerNorm` (`norm=False`), since post-LN masks and reverses outlier ratios.
- **Downstream soft-prefix LLM decoding:** Prefer additive **`LoRA` (`r=16`)** over **`OFTv2` (`b=64`)** as default; if using `OFTv2` at low LR (`5e-5`) for retention, monitor orthogonality error (`max_orth_err_fp32 > 1e-2` triggers Exact-Cayley fallback at `1.55×` step cost) and inspect both pre-RMSNorm and post-RMSNorm hidden layers.

---

## 4. Alternatives Tested (Where They Struggled) & Untested Candidates

### 4.1 Empirically Tested & Replaced
- **`Full Wristband` (our 5-image impl.)** `[Adapted]` ([arXiv:2605.08749](https://arxiv.org/abs/2605.08749)): Radial gradient norm reached `99.2–99.9%`, collapsing log-coupled scratch text below random-init (`-3.9` to `-35.7 pp` vs. `Angular Log-MMD`; additive tuned reached `6.66%` vs. `5.76%` random at `B=128`). Specific to our 5-image + W2 + diag-KL re-implementation.
- **`Euclidean log-SIGReg`** `[Our formulation]`: `-16.8` to `-18.2 pp` behind spherical on warm-start; rank-1 collapse under `LN` and `p ≤ 0.15`.
- **`Fixed-Scale SIGReg` (`B_ref=128`)** `[Adapted]`: Stabilized `16×` batch shifts but did not recover competitive accuracy and still needed `λ`.
- **`Mixed Spherical-Inv + Euclidean-SIGReg`** `[Our formulation]`: Kept additive `λ` fragility without beating pure spherical/covariance losses (reverse MSE + spherical collapses norms to zero).
- **`Unshrunk MMSE`** `[Classical]` (sanity check): Exact constant $1-(B-1)/D$ in the zero-jitter limit when `B·V − 1 ≤ D` (`3.2%` vs. `16.4%` with cluster shrinkage).
- **`Default-Floor (1/D)` & `Reduced-p CC-PR`** `[Adapted]`: `1/D` lost `-22.5 pp` at warm `LN B=32`; lowering `p` caused rank-1 collapse (`5.1%`).
- **`Closed-Loop Gradient-Ratio Controller`** `[Experimental]`: Cross-seed open-loop replay of recorded weights captured `93–95%` of the gain (`+0.18 pp` live feedback); parametric decay schedules remain untested.
- **`JEPA + MLM`** `[Experimental]`: Degraded cross-register generative decoding vs. pure zero-MLM Text-JEPA.
- **`Same-Batch Counterfactual Twin Sampling`** `[Experimental]`: Initialization-dependent sign flip and `-14` to `-15 pp` cross-register drop vs. balanced singletons.

### 4.2 Not Benchmarked Head-to-Head Here
- **Nash-MTL / MGDA** (`arXiv:2202.01017`, `arXiv:1810.04650`); **MMCR / Centered MMCR** (`arXiv:2303.03307`, `arXiv:2406.09366`, `arXiv:2611.22158`); **SADL / SACReg** (`arXiv:2611.21596`, `arXiv:2609.35288`); **DINO / DINOv2** (`arXiv:2104.14294`, `arXiv:2304.07193`); **VICReg & Barlow Twins** (`arXiv:2105.04906`, `arXiv:2103.03230` — note `O(BD²)` is cheaper than `O(D³)` `MMSE-LW`; do **not** claim they are empirically superseded without matched runs!).

---

## 5. Conditional Diagnostic Prompts (Not Universal Cutoffs!)

Unified single-term losses (`MMSE-LW`, `Log-Det SNR`, `Shared Gaussianization`) have **no unique alignment-vs-regularizer split**, so `tan_r` is undefined for them. Treat all diagnostics as *investigation prompts*:
1. **`bb_RankMe`, `proj_RankMe`, centered `PR_c` + projector norm `‖z‖`:** Prompt to check collapse (sharp drop), over-flattening (`RankMe ≈ D`), or large norm drift (changes idealized `η/‖z‖²` angular scale — verify actual AdamW updates separately).
2. **Radial gradient fraction:** Distinguish squared-norm vs. norm conventions across codebases; values `> 0.9` prompt checking for radial takeover.
3. **Backbone top-layer invariance gradient cosine & actual optimizer-step cosine:** Distinguish raw gradient conflict from actual AdamW step descent.
4. **Per-view EP clamp frequency vs. whole-batch clamp:** Check whether clamping actually zeroes the full batch gradient.
5. **`alpha_lw` & `chol_retry_count`:** Prompt to check shrinkage saturation (`alpha_lw → 1.0`) or numerical ill-conditioning.
6. **BN `M2` eval/train ratio & pre-LN (`norm=False`) patch/token norm `max/p50`:** Prompt to check cross-sample BN coupling or residual-stream outliers hidden by post-LN.
7. **Cross-register / `random_init` + intermediate-layer dev check:** Mandatory guardrail against same-register lexical traps and final-layer compositional erasure.

---

## 6. Open-Source Libraries & Verified Bibliography

**Libraries:** `galilai-group/stable-pretraining` (`arXiv:2511.19484`), `galilai-group/lejepa`, `altoslabs/visreg`, `lightly-ai/lightly`.

**Core Literature:**
- **Classical & Covariance:** Pillai (1955) *MANOVA trace*; Wilks (1932) *Wilks' $\Lambda$*; Ledoit & Wolf (2004) *Well-conditioned covariance shrinkage*; Dorfer et al. (ICLR 2016) *DeepLDA*; Ermolov et al. (`arXiv:2007.06346`) *W-MSE*; Ozsoy et al. (`arXiv:2209.07999`) *CorInfoMax*; Skean et al. (`arXiv:2310.02903`) *FroSSL*.
- **Gaussianization & Spherical JEPA (2025–2026):** Balestriero & LeCun (`arXiv:2511.08544`) *LeJEPA / SIGReg*; Maes, Le Lidec, Scieur, LeCun & Balestriero (`arXiv:2603.19312`) *LeWorldModel*; Nicollier et al. (`arXiv:2605.26900`) *SPHERE-JEPA / SUSReg*; Parakhin, Carvalho & Haluptzok (`arXiv:2605.08749`) *Wristband Gaussian Loss*; Wu, Balestriero & Levine (`arXiv:2606.02572`) *VISReg*; Zhao, Chen, Zhang, Zou & Che (`arXiv:2610.10299`) *Shared Gaussianization*; PolarReg (`arXiv:2611.31216`); Sharpe (Dec 2026, non-peer-reviewed) *The Platonic Manifold*.
- **Geometry, Views, PRH & Adapters:** Wang & Isola (`arXiv:2005.10242`) *Alignment & Uniformity* (asymptotic limit); Tian et al. (`arXiv:2005.10243`) *InfoMin*; Huh, Cheung, Wang & Isola (`arXiv:2405.07987`) *Platonic Representation Hypothesis*; Balestriero & LeCun (`arXiv:2610.39302`) *Proving and Improving PRH with JEPAs* & (`arXiv:2611.41696`) *Platonic Reasoning*; Kamai et al. (`arXiv:2606.11190`) *When to Align, When to Predict*; Gupta et al. (`arXiv:2602.17584`) *Canonicalizing Multimodal Contrastive Learning*; Schnaus, Dagès, Cremers, Wang & Isola (`arXiv:2610.09411`) *Shared Geometry As A Rosetta Stone (`GeoWarP`)*; Qiu et al. (2025) *OFTv2*; Zhai et al. (`arXiv:2303.15343`) *SigLIP*; Garrido et al. (ICML 2023) *RankMe*; van Laarhoven (2017) / Arora et al. (2018) *scale-invariant effective LR*; Ethayarajh (2019) *anisotropy*; Xiao et al. *StreamingLLM attention sinks*; Li et al. (ICLR 2023) *DeCap*.

---

## 7. Non-Negotiable Scientific Honesty Rules for Agents

1. **Always tag provenance (`[Paper]` / `[Adapted]` / `[Our formulation]`) and evidence (`[Tested]` / `[Extrapolated]`).** Never attribute our adaptations to the original paper's authors.
2. **Never claim a universal winner or frontier-scale validity** from small/medium 2-seed experiments.
3. **Always credit classical ancestors** (Pillai's trace, Wilks' $\Lambda$, DeepLDA, FroSSL, Wang–Isola `t=2/3` kernel) alongside our multi-view shrinkage/coupling synthesis.
4. **Never confuse `B(V−1) < D` (singular $\Sigma_W$) with `B·V − 1 ≤ D` (zero-jitter MMSE constant limit $1-(B-1)/D$)**, and note $\operatorname{rank}(S_B) \le B-1$ regardless of $V$.
5. **Never claim `MMSE-LW` is strictly $\mathrm{GL}(D)$-invariant** (only unshrunk zero-jitter is; cluster LW is global-scale + $O(D)$ invariant) or that shrinkage saturation *causally* proves over-whitening.
6. **Always disclose objective-level view-pooling differences** (`2`-global anchor vs. uniform `8`-view pooling) and `SIGReg` `[-3,3]` vs. `[0,3]` factor-of-2 quadrature differences.
7. **Never call `VICReg`/`Barlow Twins` empirically superseded** without matched runs, never claim `SigLIP` requires global InfoNCE negative batches, and never extrapolate discrete event results directly to continuous waveforms.
8. **Never claim `zero paired training` without accounting for downstream linear alignment/validation pairs** and any unlabeled string overlap.
