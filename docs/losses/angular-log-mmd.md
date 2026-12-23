[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `Angular Log-MMD`

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px `ImageNette`, `BERT-base`/`BERT-small` text, `ViT-XS` 1D time-series P0; not yet benchmarked on `Galaxy10`, `10k+` horizons, or ImageNet-1K/billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.
>
> **Text benchmark.** [Synthetic text benchmark](../../benchmarks/text/results-v2.md) scores below measure technical-to-Mantis recall at ten on the original grid, seed 42 unless noted. Check the [wider grid](../../benchmarks/reference/text_v2_sensitivity.csv) before comparing losses. Separate historical studies cover gradient diagnostics and decoding.

| Property | Value |
| :--- | :--- |
| **Family** | Spherical (deterministic higher-order kernel MMD, log-coupled) |
| **Provenance** | `[Our formulation]` using the **Wang & Isola (2020)** Gaussian uniformity kernel (`t = 2/3`) + exact `_0F_1` baseline in log space |
| **Implementation** | [`losses/spherical.py`](../../losses/spherical.py) · `AngularLogMMDLoss` · `build_loss("angular_log_mmd")` |
| **Upstream / Related** | Wang & Isola official repo: [SsnL/align_uniform](https://github.com/SsnL/align_uniform) ([arXiv:2005.10242](https://arxiv.org/abs/2005.10242)) · Parakhin et al. Wristband ([arXiv:2605.08749](https://arxiv.org/abs/2605.08749)) |
| **Precision & Cost** | **Mixed `fp64`/`fp32`** (`fp64` pairwise Gram, `exp`, `_0F_1` baseline under `@compiler_disable`; `fp32` positive coherence & outer log; AMP disabled) · deterministic · $O(V B^2 D)$ — practical for $B \le 256$ |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** Moderate **`BatchNorm`** batches ($B \le 256$) where you want **deterministic, slice-free higher-order angular uniformity** with zero random projections and zero Monte Carlo gradient noise (strong on warm-start `BN` text at `B = 32–128`).
- **Avoid when:**
  - **`LayerNorm` projectors** — in warm-start text, drops `-9.4 pp` at `B=128` (`59.47%` vs `68.85%`) and `-20.6 pp` at `B=32` (`48.93%` vs `69.53%`) behind [`CC-PR`](cc-pr.md) (`exact_b1`), and compresses projector rank (historical projector `RankMe = 26–84` vs `157–182`).
  - **Large batches ($B \ge 512$)** — quadratic $O(V B^2 D)$ pairwise cost grows fast (switch to `CC-PR` or sliced [`Spherical log-SWD`](spherical-log-swd.md)).
  - **Long-tail images or long-horizon (`10k+`) runs** — `[Extrapolated]` (`Galaxy10` and `10k+` horizons not yet benchmarked).

---

## 2. Exact Mathematics & Symmetry

See [shared log coupling](../glossary.md#spherical-log-coupling) for the floors, effective weights and scale conditions.

### Unit rows and the normalization floor

Python uses $u=z/\max(\|z\|_2,10^{-6})$ for each row in $D\ge2$ dimensions. It evaluates the dot-product kernel at $\kappa=2t$, with $t=2/3$ by default (Parakhin's chordal balance $8/12$). For unit rows this is the Wang & Isola Gaussian kernel.

$$k_\kappa(x,y)=\exp(\kappa(\langle x,y\rangle-1))=\exp(-t\|x-y\|^2).$$

For rows of norm at most one, $e^{-2\kappa}\le k_\kappa\le1$. Below the normalization floor, the distance formula can fail. Two zero rows give $e^{-\kappa}$ in the code and $1$ in the distance formula. Positive per-row rescaling preserves the loss when all rows stay above the floor.

> **Lean** · [`StableSSL.Angular.chordal`, `StableSSL.Angular.kernel_bounds`, `StableSSL.Angular.feature_dot`, `StableSSL.Angular.kernel_psd`](../../lean/StableSSL/Angular.lean). The dot-product kernel is positive semidefinite for $\kappa\ge0$ even off the sphere. Each power of the inner product is a dot product of coordinate products, and the exponential combines these with nonnegative weights.

### Uniform reference

Let $Y$ be uniform on the unit sphere and $x$ any fixed unit vector. By rotational symmetry, $M_r=\mathbb E[\langle x,Y\rangle^r]$ is independent of $x$. Odd moments vanish, $M_0=1$, and

$$M_{2m+2}=\frac{2m+1}{D+2m}M_{2m}.$$

Integrating the exponential series gives the same reference for any unit row and for two independent uniform draws.

$$c=E_{\rm unif}(D,\kappa)=\mathbb E[k_\kappa(x,Y)]=e^{-\kappa}{}_0F_1(D/2;\kappa^2/4)=e^{-\kappa}\sum_{m=0}^\infty a_m,\qquad a_m=\frac{(\kappa^2/4)^m}{m!\,(D/2)_m}.$$

Here $(D/2)_m$ is the rising factorial. Python starts from $a_0=1$ and multiplies by $(\kappa^2/4)/[(m+1)(D/2+m)]$ to obtain $a_{m+1}$. It stops when the new term is at most $10^{-18}$ times the partial sum. Overflow or failure to meet this criterion within 512 terms raises an error.

> **Lean** · [`StableSSL.Angular.moment_step`, `StableSSL.Angular.term_step`, `StableSSL.Angular.uniform_expectation`](../../lean/StableSSL/Angular.lean). The recurrence and infinite sum use equal moments for equal-length projections. [`StableSSL.Angular.surface_spherical`](../../lean/StableSSL/Angular.lean) proves this symmetry for normalized surface measure. A reflection exchanges any two such directions and preserves the volume of the cone over each surface patch. Python evaluates the product directly. For very large $\kappa$, $e^{-\kappa}$ can round to zero. This can affect the loss and gradient for short rows with extremely small `log_eps`.

### Log coupling

For a unit batch the two cross terms and the reference self term in squared maximum mean discrepancy (MMD) combine to $-2c+c=-c$. The implementation includes all ordered pairs in each view and clamps before taking logs.

$$\mathrm{MMD}^2_V(u_v) = \max\!\left(\frac{1}{B^2}\sum_{i,j=1}^{B} k_\kappa(u_{v,i}, u_{v,j}) - E_{\text{unif}}(D, \kappa),\; 0\right)$$

$$\mathcal{L}_{\text{ang-mmd}} = -\log\max(I_{\text{inv}}, 10^{-6}) + \frac{p}{V}\sum_{v=1}^{V}\log\!\big(\mathrm{MMD}^2_V(u_v) + \varepsilon_{\log}\big), \qquad p = 0.5,\;\varepsilon_{\log} = 0.01.$$

> **Lean** · [`StableSSL.Angular.moment_gap`, `StableSSL.Angular.raw_nonneg`, `StableSSL.Angular.zero_rows`](../../lean/StableSSL/Angular.lean). For $B,D>0$ and $\kappa\ge0$, the raw difference for unit rows is nonnegative because every degree contributes a squared difference of feature means. For an all-zero view the raw difference is $e^{-\kappa}-c<0$ when $\kappa>0$. The clamp then changes the result even in exact arithmetic.

> **Lean** · [`StableSSL.Angular.loss_floor`](../../lean/StableSSL/Angular.lean) uses [positive coherence](cc-pr.md#2-exact-mathematics--symmetry) and proves $\mathcal L\ge p\log\varepsilon_{\log}$ for $p\ge0$, $\varepsilon_{\log}>0$, $B>0$, $V\ge2$, a nonempty global-view set and row norms at most one.

### Built-In Finite-Sample Batch Damping (V-Statistic Bias)

**What changes with batch size?** For one view with $B\ge2$ unit rows, write $k_{ij}=k_\kappa(u_i,u_j)$, $c=E_{\mathrm{unif}}(D,\kappa)$ and $\varepsilon>0$ for `log_eps`. Each self-pair contributes one. Separating those $B$ terms gives the following identity in exact arithmetic, without any sampling assumption.

$$U=\frac{1}{B(B-1)}\sum_{i\ne j} k_{ij}-c,\qquad
R=\mathrm{MMD}^2_V=\frac{B-1}{B}U+\frac{1-c}{B}.$$

Factoring out $(B-1)/B$ exposes the shift in the off-diagonal statistic.

$$\log(R+\varepsilon)=\log\frac{B-1}{B}+\log(U+f_B),\qquad
f_B=\frac{1-c}{B-1}+\frac{B\varepsilon}{B-1}.$$

The first log is constant for a fixed batch size. The per-view weight on $dU$ in the loss is $p/[V(U+f_B)]$. The diagonal alone adds $(1-c)/(B-1)$ to $U$ in this denominator. At the same $U$ this damps the weight more in smaller batches. For $D=256$, $\kappa=4/3$ and `log_eps=0.01`, the total shift $f_B$ is about $0.0340$ at $B=32$ and $0.0159$ at $B=128$.

> **Lean** · [`StableSSL.Angular.damping`, `StableSSL.Angular.log_damping`](../../lean/StableSSL/AngularBalance.lean) give the decomposition and log identity. See the [log derivative](../glossary.md#spherical-log-coupling) for the weight.

**What the mean tells you.** With iid uniform rows, $\mathbb E U=0$ and $\mathbb E R=(1-c)/B$. For the same example the mean is $0.0230$ at $B=32$ and $0.0057$ at $B=128$. Individual batches can have $U<0$, so $R$ can fall below this mean. The clamp guarantees $R+\varepsilon\ge\varepsilon$. To estimate the average gradient weight, average the reciprocal over observations. Plugging in the mean can underestimate it by Jensen's inequality.

$$\mathbb E\!\left[\frac{1}{R+\varepsilon}\right]\ge\frac{1}{\mathbb E R+\varepsilon}.$$

The inequality is strict when $R$ varies across batches.

> **Lean** · [`StableSSL.Angular.expected_raw`](../../lean/StableSSL/Angular.lean) needs only unit rows and the common off-diagonal expectation. Correlated samples can change that expectation.

**Hypothesis.** This damping may help stabilize small-batch training. Whether adapting `log_eps` to $B$ and $D$ improves on the fixed default is an open experimental question.

### Tangent gradient balance across views

**What does a ratio of one mean?** It gives the spread and alignment terms equal root-mean-square (RMS) gradient norms in a specified model. This is a diagnostic for choosing experiments. Keep `log_eps=0.01` as the default. Correlation between views can move the ratio far from one even when the independent model predicts balance.

#### Exact gradients

Take $B,D,V\ge2$ and $G=$ `n_global` with $1\le G\le V$. For a unit row $x=u_{v,i}$ let $P_x y=y-(x^\top y)x$. On the smooth branch, the raw per-view statistic and batch coherence $I=I_{\rm inv}$ give

$$\nabla_x^T R_v=\frac{2\kappa}{B^2}\sum_{j\ne i} k_\kappa(x,u_{v,j})P_x u_{v,j},\qquad
\nabla_x^T I=\frac{\sum_{a\ne v}w_{va}P_x u_{a,i}}{2BG(V-1)}.$$

Each ordered pair contributes to **both** endpoints. Thus $w_{va}=\mathbf{1}_{v\le G}+\mathbf{1}_{a\le G}$ with views numbered from one. Two global views have weight two. Two local views have weight zero. The loss contributions are

$$g_R=\frac{p}{V}\frac{\nabla_x^T R_v}{R_v+\varepsilon},\qquad
g_I=-\frac{\nabla_x^T I}{I}.$$

For a pre-normalization row $z$ above the norm floor, divide both by $\|z\|$. Unequal lengths reweight pooled norms. Below the floor the map is linear and the unit-sphere formulas need not apply. A strictly clipped $R_v$ or $I$ contributes zero through that clamp. At equality the scalar clamp has no classical derivative. See [observed PyTorch backward conventions](../glossary.md#normalization-and-pair-gradients).

> **Lean** · [`StableSSL.Angular.raw_slope`, `StableSSL.Angular.coherence_tangent`](../../lean/StableSSL/AngularBalance.lean) collect both pair orders in the [shared derivatives](../glossary.md#normalization-and-pair-gradients). [`StableSSL.LogCoupling.derivative`](../../lean/StableSSL/LogCoupling.lean) gives the two log weights.

#### Exact second moments for independent uniform rows

Fix $x$ and draw each neighbor independently and uniformly on the sphere. For $s=x^\top Y$, write $C_D(\kappa)=c$ and $\tau=(D-1)/D$. Then

$$A_D=\mathbb E[(1-s^2)e^{2\kappa(s-1)}]=\tau C_{D+2}(2\kappa),\qquad
\mathrm{RMS}(\nabla_x^T R_v)=\frac{2\kappa}{B^2}\sqrt{(B-1)A_D}.$$

Weighting the projection moments by $1-s^2$ gives $M_r-M_{r+2}$. Its zeroth moment is $\tau$ and its recursion is the one for dimension $D+2$. Each projected force has conditional mean zero by reflection fixing $x$. Independence then cancels the mixed terms in its sum. This argument applies separately to other objects in one view and to other views of one object.

For alignment, $q_v=\sum_{a\ne v}w_{va}^2$ equals $4(G-1)+(V-G)=V+3G-4$ on global rows and $G$ on local rows. Pooling **squared** norms across all views gives

$$\bar q=\frac{2G(V+G-2)}{V},\qquad
\mathrm{RMS}(\nabla_x^T I)=\frac{\sqrt{\bar q\tau}}{2BG(V-1)}.$$

> **Lean** · [`StableSSL.Angular.tangent_expectation`](../../lean/StableSSL/Angular.lean) proves the dimension shift. [`StableSSL.Angular.force_mean`, `StableSSL.Angular.iid_force_sq`, `StableSSL.Angular.raw_rms`, `StableSSL.Angular.alignment_sq`](../../lean/StableSSL/AngularBalance.lean) integrate over independent surface draws at fixed $x$. [`StableSSL.Angular.q_row`, `StableSSL.Angular.q_mean`](../../lean/StableSSL/AngularBalance.lean) count the weights.

#### Approximation for choosing a candidate

Replace $I$ by $I_0=1/2$ and $R_v$ by $(1-c)/B$ **only in the denominators**. For $p,\kappa>0$ the predicted ratio of pooled RMS norms and its candidate shift are

$$n=\frac{4p\kappa G(V-1)I_0}{V\sqrt{\bar q\tau}}\sqrt{(B-1)A_D},\qquad
\widehat r=\frac{n}{1-c+B\varepsilon},\qquad
\varepsilon_*=\max\!\left(\varepsilon_{\min},\frac{n-(1-c)}B\right).$$

If the required shift falls below $\varepsilon_{\min}$, even the smallest allowed value gives $\widehat r<1$. For $G=V$, $n=p\kappa\sqrt{(V-1)(B-1)A_D/\tau}$. With two views and large $D$ at fixed $\kappa$, $c\approx e^{-\kappa}$ and $A_D\approx e^{-2\kappa}$. At the defaults this gives approximately $(0.1757\sqrt{B-1}-0.7364)/B$ before flooring.

The true squared spread norm involves $\mathbb E[\|\nabla_x^T R_v\|^2/(R_v+\varepsilon)^2]$. Its numerator and denominator can co-vary. The same issue applies to alignment. A ratio of pooled RMS norms can differ from the mean of batch ratios and from [`tan_r`](../glossary.md) on a particular batch.

> **Lean** · [`StableSSL.Angular.proxy_ratio`, `StableSSL.Angular.all_global`, `StableSSL.Angular.balance`](../../lean/StableSSL/AngularBalance.lean) prove the algebra after substitution. The accuracy of that substitution is empirical.

#### When views agree

For a controlled example let every distinct pair of views of one object have cosine $\rho$. Now $I=(1+\rho)/2$, and two different projected neighbors have dot product $\rho-\rho^2$. Writing $m_v=\sum_{a\ne v}w_{va}$, which equals $V+G-2$ for global views and $G$ for local views, gives

$$\left\|\sum_{a\ne v} w_{va}P_xu_{a,i}\right\|^2=(1-\rho)(q_v+\rho m_v^2).$$

Thus in the ratio formula replace $\bar q\tau$ by $(1-\rho)(\bar q+\rho\,\overline{m^2})$ and $I_0$ by $(1+\rho)/2$. This adjustment assumes independent uniform objects in each view. It uses a common cosine across pairs. An arbitrary batch's mean cosine alone cannot determine the mixed terms. At $\rho=1$ the alignment gradient vanishes and the ratio is undefined.

> **Lean** · [`StableSSL.Angular.weight_sum`, `StableSSL.Angular.matched_sq`](../../lean/StableSSL/AngularBalance.lean) prove the weight sum and the fixed-cosine identity.

#### Synthetic check [Tested]

Run `python -m benchmarks.examples.angular_balance` from the repository root ([CPU script](../../benchmarks/examples/angular_balance.py), PyTorch 2.15.0, seed 20261222). We used $p=0.5$, $\kappa=4/3$ and a **simulation-only** minimum of $10^{-6}$. Each batch uses the same unit inputs for both shifts. Observations pool squared norms using the actual denominators. On the first three batches of each of 15 settings, the analytical alignment and spread gradients agreed separately with autograd to relative L2 error below $1.3\times10^{-7}$.

**Two independent views, both global, $D=256$.** Here $c=0.264514$ and $A_D=0.0701724$. Retaining $\tau=255/256$ gives $\varepsilon_*=0.009833$ at $B=128$. The default is already close for this geometry.

| Batch | Batches sampled | Default prediction → observed | Candidate shift | Candidate prediction → observed |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 256 | 0.765 → 0.763 | 0.000001 | 0.932 → 0.930 |
| 32 | 256 | 0.933 → 0.931 | 0.007803 | 1 → 0.998 |
| 64 | 256 | 1.021 → 1.021 | 0.010453 | 1 → 1.000 |
| 128 | 128 | 0.989 → 0.989 | 0.009833 | 1 → 0.999 |
| 256 | 64 | 0.857 → 0.853 | 0.008165 | 1 → 0.995 |
| 512 | 32 | 0.683 → 0.685 | 0.006376 | 1 → 1.002 |
| 1024 | 16 | 0.516 → 0.514 | 0.004809 | 1 → 0.997 |

**Small batches.** At $B=4,D=3,V=G=2$ the default prediction was $0.610$ versus $0.524$ observed. The candidate hit the minimum and gave $0.647$ versus $0.569$. The raw gradient RMS was within 0.2% of theory, while the RMS after dividing the alignment gradient by the actual $I$ was 17.6% above the approximation. At $B=4,D=8,V=4,G=1$ the corresponding predictions and observations were $0.594$ versus $0.561$ and $0.628$ versus $0.594$ (4096 batches per setting).

**Four views, $B=32,D=64$.** Each setting uses 512 batches. For $\rho=0.75$ each object has a random orthonormal frame, sharing one axis across views with a different residual axis per view. Both input models use the same candidate selected under independence. Each table entry shows **prediction → observation**. Predictions in the last two columns include the fixed-cosine adjustment.

| Global views | Candidate shift | iid default | iid candidate | Matched default | Matched candidate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.015572 | 1.169 → 1.163 | 1 → 0.995 | 2.568 → 2.555 | 2.196 → 2.185 |
| 2 | 0.024218 | 1.432 → 1.425 | 1 → 0.995 | 2.933 → 2.924 | 2.048 → 2.044 |
| 4 | 0.031506 | 1.654 → 1.647 | 1 → 0.998 | 3.186 → 3.170 | 1.926 → 1.918 |

Estimated Monte Carlo standard errors of the ratios were at most 0.006 (paired delta method over batches). The candidate can be close to one under independence and still overshoot by a factor of two with correlated views. Whether a different shift helps stability or downstream accuracy requires training experiments.

#### What the historical text ratios measured [Tested]

These gradient ratios come from an earlier two-seed study. Both training and diagnostics used **two anchors**, the first two global crops followed by six local crops, $D=256$, $\kappa=4/3$, $p=0.5$ and $\varepsilon=0.01$. The public [single-seed benchmark](../../benchmarks/experiments/text-angular-mmd-vs-wristband/summary.md) is a different series. Its [published configuration](../../benchmarks/configs/text_v2.json) explicitly uses eight loss anchors with two global crops. Its training loop does not record `tan_r`.

The original diagnostic detached the raw projector output $z$ of the **last training batch** before the final optimizer update, converted it to float32 and differentiated the two log terms separately **with respect to $z$**. It normalized rows inside the graph, re-normalizing in float64 for the kernel, then removed each radial component along $u=z/\|z\|$. For lengths $l_{vi}=\|z_{vi}\|$ above the floor and inactive clamps, the resulting statistic is

$$T=\frac{\sqrt{\sum_{v,i}\|g_{R,vi}\|^2/l_{vi}^2}}
{\max\!\left(10^{-12},\sqrt{\sum_{v,i}\|g_{I,vi}\|^2/l_{vi}^2}\right)}.$$

Here $g_R,g_I$ are the unit-sphere gradients above, including $p/V$, each view's $R_v+\varepsilon$ and the shared $I$. The reduction uses one norm across views, objects and coordinates per term. The code rounded each ratio to six decimals, read the final history entry per seed and averaged those ratios. Earlier steps, milestones and evaluation splits have no weight in that mean.

| BatchNorm text, $B=128$ | Last step | Seed 42 | Seed 43 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Warm start | 1,000 | 1.668694 | 1.695251 | 1.681973 |
| Scratch | 1,500 | 1.690602 | 1.730092 | 1.710347 |

The source and archived per-seed telemetry establish the reduction. The original last-batch tensors are unavailable here. The [CPU implementation](../../benchmarks/examples/angular_balance.py) reproduced the original diagnostic to all six reported decimals on 100 synthetic inputs.

#### Paired anchor check [Tested]

The same script draws 64 independent Gaussian batches per setting and reuses the draws for $G=2$ and $G=V$. Each raw row is $\sqrt{\gamma}\,h_i+\sqrt{1-\gamma}\,e_{vi}$ with independent standard Gaussian vectors. The shared part sets correlation **before** normalization. At $\gamma=0$, row lengths are independent of directions, so their common inverse-square moment cancels in the population RMS ratio for $D>2$. At $\gamma=0.5$ the realized pair cosines vary. The fixed-cosine identity is only a model for these batches.

Entries show **mean batch $T$ / pooled RMS ratio** at the default shift, with actual denominators and row lengths. The last columns compare the iid candidate with the shift found numerically for pooled balance at $\gamma=0.5$.

| $V,B,D$ | $G$ | Independent | Correlation 0.5 | iid candidate | Numerical shift at 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4, 256, 256 | 2 | 1.2834 / 1.2836 | 1.8182 / 1.8185 | 0.01368 | 0.02055 |
| 4, 256, 256 | 4 | 1.4821 / 1.4823 | 1.9919 / 1.9923 | 0.01624 | 0.02279 |
| 8, 32, 256 | 2 | 1.6295 / 1.6295 | 1.8787 / 1.8786 | 0.03089 | 0.03898 |
| 8, 32, 256 | 8 | 2.4623 / 2.4623 | 2.4605 / 2.4605 | 0.05847 | 0.05818 |
| 8, 128, 256 | 2 | 1.7295 / 1.7296 | 1.9916 / 1.9919 | 0.02152 | 0.02562 |
| 8, 128, 256 | 8 | 2.6150 / 2.6151 | 2.6083 / 2.6087 | 0.03547 | 0.03534 |

At $V=8,B=128,G=2$, the empirical balancing shift moved from $0.02150$ to $0.02562$. At $D=64,B=32,V=8$ the corresponding move was $0.03186$ to $0.03957$. Across all 20 settings the absolute difference between the projected autograd ratio and its batch formula was below $8\times10^{-6}$. Similar values in training and simulation cannot identify the anchor count.

**Possible training comparison.** For $V=8,B=128,D=256$, compare $(G,\varepsilon)$ at $(8,0.01)$, $(2,0.01)$, $(8,0.03547)$ and $(2,0.02152)$. The first two isolate anchor choice at a fixed shift. The other two test the iid candidates within each anchor count. None of these synthetic checks establishes an optimal training setting.

### Relation to CC-PR

Keep the common factor $e^{-\kappa}$ and truncate both exponentials in the dot product through degree two. With row mean $\bar u$ and [CC-PR's off-diagonal second moment](cc-pr.md#2-exact-mathematics--symmetry) $M_2$, the resulting difference is

$$\Delta_2=e^{-\kappa}\left[\kappa\|\bar u\|^2+\frac{\kappa^2}{2}\left(\frac1B+\frac{B-1}{B}M_2-\frac1D\right)\right].$$

The diagonal contributes $1/B$ and the uniform reference subtracts $1/D$. For the four compass points $\{\pm e_1,\pm e_2\}$ in $D=2$, $M_2=1/3$ and $\Delta_2=0$, while the full kernel still detects higher-order differences.

> **Lean** · [`StableSSL.Angular.quadratic`](../../lean/StableSSL/Angular.lean) proves the polynomial identity after factoring out $e^{-\kappa}$, for $B\ge2$ and unit rows. It gives no bound on the omitted higher degrees.

### What We Changed vs. Original Formulations (Hyperparameters Removed)
- **Dropped the radial Wristband branch completely:** In our historical five-image truncated reflected-kernel radial+angular re-implementation of Parakhin et al. (`arXiv:2605.08749`) with radial $W_2$ and diagonal KL, **radial gradients took `99.2%–99.9%` of gradient norm** (`total_grad_ratio = 14.5×–69.4×`). The [text sweep](../../benchmarks/experiments/text-angular-mmd-vs-wristband/summary.md) compares these implementations at B=128. The difference cannot isolate the role of radial gradients or establish performance for the original paper’s recipe.
- **Exact `_0F_1` baseline + log-coupling:** Eliminated Monte Carlo baseline calibration, random projection slice counts (`M`), and additive `λ` tuning.

---

## 3. Mechanistic Behavior

### Radial Wristband Jacobian on and off the shell
For the radial probability integral transform $t = F_{\chi^2_D}(\|z\|^2) \in [0, 1]$ with $r = \|z\|$, the exact radial derivative is

$$\frac{\mathrm{d}t}{\mathrm{d}r} = 2 r\, f_{\chi^2_D}(r^2) = \frac{2}{2^{D/2}\Gamma(D/2)}\, r^{D-1} e^{-r^2/2}.$$

This single Jacobian creates **opposite pathologies on and off the Gaussian shell** ($D = 256$, shell radius $\sqrt{D} = 16$):
- **On the shell ($r \approx \sqrt{D}$):** $\mathrm{d}t/\mathrm{d}r \approx 0.56 = O(1)$, whereas the angular projection $u = z/\|z\|$ has tangential Jacobian $O(1/\sqrt{D})$ (`1/16` at $D = 256$). Balancing *expected squared chordal distances* ($\alpha^2 = 1/12$) does not balance Euclidean *gradient norms*, plausibly creating an $O(\sqrt{D})$ radial-to-tangential imbalance (`99.2%–99.9%` radial takeover in our full-Wristband re-implementation).
- **Near zero ($r \ll \sqrt{D}$) and in the outer tail ($r \gg \sqrt{D}$):** $\mathrm{d}t/\mathrm{d}r$ vanishes as $r^{D-1}$ — far steeper than [`SIGReg`'s linear $O(r)$ decay](sigreg.md#near-zero-collapse-basin). At $D = 256$, $\mathrm{d}t/\mathrm{d}r \approx 4.8 \times 10^{-36}$ at $r = 8$, $\approx 1.3 \times 10^{-79}$ at $r = 5$ (underflows to exact `0.0` in `fp32`), and $\approx 1.2 \times 10^{-252}$ at $r = 1$. Pure Wristband radial repulsion is therefore dead well before $r = 0$ (including at typical $O(1)$ initialization scales), which is why full Wristband implementations rely on auxiliary radial scale/moment penalties (`radial W_2`, `kl_diag`, or `log r`) that re-introduce extra weights.
- **What dropping the radial branch changes:** Removing the radial branch in `Angular Log-MMD` eliminates both the off-shell $r^{D-1}$ dead zone and on-shell radial takeover (`reg_rad_frac = 0.000`, `tan_r = 1.27–1.76`) for all rows above the normalization floor $\delta = 10^{-6}$. Strictly inside $\|z\| < \delta$, however, an all-zero view gives raw MMD $e^{-\kappa} - c < 0$ ([`StableSSL.Angular.zero_rows`](../../lean/StableSSL/Angular.lean)), so `clamp_min(0)` silences the regularizer gradient in an open neighborhood of $0$ ([`StableSSL.LogCoupling.clipped`](../../lean/StableSSL/LogCoupling.lean)).

### Why It Struggles Under `LayerNorm` (Candidate Mechanism)
Expanding $k_\kappa(u_i, u_j) = \exp(\kappa(\langle u_i, u_j\rangle - 1))$ around $\langle u_i, u_j\rangle = 0$ at $\kappa = 4/3$:
- The **1st-order mean-centering term** carries weight $\kappa = 1.333$,
- While the **2nd-order covariance/rank term** carries weight $\kappa^2/2 = 0.889$.

With `BatchNorm1d` in the projector's hidden layers (stabilizing hidden-layer centering across the batch; note the final projector output layer is unnormalized), this softer $\kappa = 4/3$ kernel remains well-conditioned. Under `LayerNorm`, the weaker 2nd-order coefficient relative to `CC-PR`'s pure quadratic `log(M_2 + f)` coincides with `2–6×` lower projector `RankMe` (`26–84` vs `157–182` for `CC-PR LN`).

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Warm text** | BN, B=128 | 70.12% | [Wristband](../../benchmarks/experiments/text-angular-mmd-vs-wristband/summary.md) reached 46.48%. |
| **Warm text** | BN, B=32 | 60.35% | This also changes the number of examples processed per step. |
| **Scratch text** | BN, B=128 | 65.72% | Wristband reached 2.15% at 1,500 steps. |
| **Balanced Images (`ImageNette`, `BN`)** | `ViT-S/8`, `400 ep`, `B=256, n_global=4` (2 seeds) | `87.70%` L2 (`87.44 / 87.95`) · **`86.72%`** raw k-NN · **`88.49%`** z-std k-NN (`3.3%` clip) | Stronger raw k-NN than `CC-PR` (`82.47%`), `Log-Det SNR` (`83.11%`), and `MMSE-LW` (`85.35%`); trails `SIGReg` (`91.02%`) by `-3.32 pp` L2 (`0` on seed 42 and `15` on seed 43 out of `3,925` images with pre-LN spikes `>3×`). |
| **Warm text** | LN, B=128 / 32 | 59.47% / 48.93% | Both trailed their BN counterparts (`-10.65 / -11.42 pp`) and `CC-PR exact_b1` (`-9.38 / -20.60 pp`). |
| **Time Series (P0, `LN`, mixed)** | `ViT-XS`, `D=64, B=256, V=3`, 5k steps, seeds `42/43` | UCR mixed `84.86 / 85.65%` (real-only `87.24 / 87.42%`) · Freq MAE `8.66 / 8.54 Hz` · Spikes `51.53 / 52.70` | Only tested recipe whose mixed-vs-real UCR delta was negative at **both seeds** at equal optimizer steps (`-2.38 / -1.77 pp` at 5k; exposure-matched 2.5k CIs include 0; P0 had no `BN` arm); trails `MMSE-LW` on UCR and in-range frequency regression; `100%` 6-arm clip. |

---

## 5. Known Failure Modes & Limitations

1. **Normalization.** Check hidden-layer normalization in the intended training recipe. Warm text `LN` runs trailed `BN` at both batch sizes tested.
2. **Time-Series P0 mixed-vs-real reversal.** On P0 (which tested `LN` only, with no `BN` arm), `Angular Log-MMD` was the only recipe with negative mixed-vs-real UCR deltas at both seeds at 5k steps (`-2.38 / -1.77 pp`; exposure-matched 2.5k CIs include 0; `100%` 6-arm clip). Because P0 held normalization fixed, the cause is unresolved.
3. **Coverage.** The scratch text comparison uses 128 objects. The warm batch-size comparison need not carry over to scratch.
4. **Quadratic batch scaling $O(V B^2 D)$:** Fast for $B \le 256$; for $B \ge 512$, switch to `CC-PR` or sliced `Spherical log-SWD` (or spectral Neumann expansions).
5. **Untested regimes:** Long-tail images (`Galaxy10`) and `10k+` horizons remain `[Extrapolated]`.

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
  - Leave the dot-product Gram matrix `u @ u.T` **unclamped** so near-identical pairs retain smooth gradients (clipping can change gradients when numerical error takes a dot product outside `[-1, 1]`).
  - Validate positive finite `t_kernel` and raise if `_0F_1` fails to converge within 512 terms (default `t_kernel = 2/3, D >= 2` converges in `<= 32` terms).
  - Keep the diagonal and `log_eps = 0.01`. When changing batch size, check the [effective shift](#built-in-finite-sample-batch-damping-v-statistic-bias) before attributing a change in gradient weight to training instability. Estimate weights per view before averaging. The [synthetic balance calculation](#tangent-gradient-balance-across-views) depends on `n_global` and positive agreement. Do not infer an optimal training shift from iid rows.
- **Minimal regression check:** Verify `_spherical_gaussian_uniform_expectation(dim=2, kappa=4/3)` matches `exp(-4/3) * I_0(4/3)` to `< 1e-12`, verify finite loss/grad on `(4, 64, 128)`, and verify per-sample scale invariance above the normalization floor.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `i_inv`, `mmd2_mean`.
  - *External diagnostics to compute in trainer:* projector `RankMe`, `tan_r`, and wall-clock time if `B > 256`.
- **Conditional symptom → action triage:**
  - Sharp projector `RankMe` compression under `LayerNorm` → switch to `CCPRLoss` or `MMSELWLoss`.
  - Step time grows quadratically at `B >= 512` → switch to `CCPRLoss` or `SphericalLogSWDLoss`.
  - Small-batch from-scratch `BN` (`B <= 32`) underperforms → switch to `LayerNorm` + `MMSELWLoss` or `CCPRLoss`.

</details>
