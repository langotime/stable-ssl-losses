[← Back to Guide](../../README.md) · [Glossary](../glossary.md)

# `VISReg` (Variance–Invariance–Sketching Regularization)

> **Evidence scope:** Unless labeled `[Paper result]` or `[Extrapolated]`, empirical numbers below are `[Tested]` small-to-medium research benchmarks (`ViT-S/8` 128px `ImageNette`/`Galaxy10`, `BERT-base`/`BERT-small` text, `ViT-XS` 1D time-series P0; not validated at ImageNet-1K or billion-parameter scale). Mechanistic explanations are hypotheses unless backed by a controlled intervention.
>
> **Text benchmark.** [Synthetic text benchmark](../../benchmarks/text/results-v2.md) scores below measure technical-to-Mantis recall at ten on the original grid, seed 42 unless noted. Check the [wider grid](../../benchmarks/reference/text_v2_sensitivity.csv) before comparing losses. Separate historical studies cover gradient diagnostics and decoding.

| Property | Value |
| :--- | :--- |
| **Family** | Gaussian Matching (additive `λ`, 3 decoupled terms + 1D `SWD²`) |
| **Provenance** | `[Paper]` Wu, Balestriero & Levine (June 2026), *VISReg* |
| **Implementation** | [`losses/gaussian.py`](../../losses/gaussian.py) · `VISRegLoss` · `build_loss("visreg")` |
| **Official Repository** | [altoslabs/visreg](https://github.com/altoslabs/visreg) (`visreg/losses/visreg.py`) · Paper: [arXiv:2606.02572](https://arxiv.org/abs/2606.02572) |
| **Precision & Cost** | `fp32` (AMP disabled internally) · $O(V B M (D + \log B))$ · `~13.7%` less VRAM than 17-knot `SIGReg` (`[Paper result]`, Wu et al. 2026) |

---

## 1. TL;DR — When to Use (and When to Avoid)

- **Best for:** **Long-tail / imbalanced image pretraining** (`Galaxy10`, `ImageNet-LT`, medical/wild imagery) where clustering methods like `DINO` collapse (`5.1%` vs `35.1%` for `VISReg` on `ImageNet-LT`, `[Paper result]`), when you want peak linear probe accuracy (`80.92%` on `Galaxy10`, single-seed `82.58%`) and can monitor/tune `λ` and `(scale, shape, center)` weights.
- **Avoid when:**
  - You need stable online probe accuracy. All eight image runs had [temporary drops above 10 pp](#online-probe-history).
  - The [warm comparison](../../benchmarks/experiments/text-warm-controls-and-sweeps/summary.md) cannot resolve small-batch behavior from scratch.

---

## 2. Exact Mathematics & Mandatory `stop_grad(σ)` Mechanism

Given projected views $Z \in \mathbb{R}^{V \times B \times D}$ in `float32`, let $\bar{z}_b^{(g)} = \frac{1}{V_g}\sum_{v=1}^{V_g} z_{v,b}$ be the anchor centroid of the first $V_g$ global views, $\mathcal{L}_{\text{inv}}^{\text{MSE}} = \frac{1}{V B D}\sum_{v,b}\|z_{v,b} - \bar{z}_b^{(g)}\|_2^2$, $\mu_v = \frac{1}{B}\sum_b z_{v,b}$, centered features $\hat{z}_{v,b} = z_{v,b} - \mu_v$, per-dimension standard deviation $\sigma_{v,j} = \max\!\big(\sqrt{\frac{1}{B}\sum_b \hat{z}_{v,b,j}^2},\; 10^{-6}\big)$, and $W \in \mathbb{R}^{D \times M}$ be $M$ unit-norm random slice directions:

$$\mathcal{L}_{\text{center}} = \frac{1}{V D}\sum_{v,j}\mu_{v,j}^2, \qquad \mathcal{L}_{\text{scale}} = \frac{1}{V D}\sum_{v,j}(1 - \sigma_{v,j})^2$$

$$\tilde{z}_{v,b,j} = \frac{\hat{z}_{v,b,j}}{\mathrm{sg}(\sigma_{v,j})}, \qquad \mathcal{L}_{\text{shape}} = \mathrm{SWD}^2(\tilde{z}) = \frac{1}{V B M}\sum_{v,i,m}\Big(\mathrm{sort}_i\big((\tilde{z}_v W)_{:,m}\big) - \Phi^{-1}\!\Big(\tfrac{i}{B+1}\Big)\Big)^2$$

$$\mathcal{L}_{\text{VISReg}} = (1 - \lambda)\mathcal{L}_{\text{inv}}^{\text{MSE}} + \lambda\Big(w_{\text{scale}}\mathcal{L}_{\text{scale}} + w_{\text{shape}}\mathcal{L}_{\text{shape}} + w_{\text{center}}\mathcal{L}_{\text{center}}\Big).$$

For each column, write $s^2=B^{-1}\sum_b (z_b-\mu)^2$ and $\sigma=\max(s,\delta)$ with $\delta=10^{-6}$. Centering removes the mean and splits the second moment as $B^{-1}\sum_b z_b^2=\mu^2+s^2$. The standardized column has zero mean and variance $s^2/\sigma^2$, equal to one only when $s\ge\delta$. If all rows and views equal a vector $c$, invariance vanishes. The center, scale and shape terms are $\|c\|^2/D$, $(1-\delta)^2$ and $B^{-1}\sum_i q_i^2$ respectively, where $q_i$ are the Gaussian grid points.

> **Lean** · [`StableSSL.VISReg.centered`, `StableSSL.VISReg.energy`, `StableSSL.VISReg.covariance`, `StableSSL.VISReg.standardized`, `StableSSL.VISReg.unit_variance`, `StableSSL.VISReg.collapse`](../../lean/StableSSL/VISReg.lean) and [`StableSSL.SWD.sliced_optimal`](../../lean/StableSSL/SWD.lean). The latter minimizes the mean cost over independent assignments for each finite projection.

### Exact Configuration Matrix Across Upstream & Our Benchmarks

| Configuration | Slices `M` | Variance Stabilization | Notes |
| :--- | :---: | :--- | :--- |
| **Upstream `altoslabs/visreg`** | `256` | `std.clamp_min(1e-6)` | Official repository (`visreg/losses/visreg.py`). |
| **This package (`VISRegLoss`)** | `1024` | `std.clamp_min(1e-6)` | Matches official clamping & `stop_grad(σ)`. |
| **Our image benchmark** | `4096` | `std.clamp_min(1e-6)` | `ViT-S/8`, `λ = 0.6`, presets `1:1:1` and `0.5:2:0.5`. |
| **Earlier text studies (not the current benchmark)** | `1024` | `sqrt(var + 1e-8)` with `(Z - μ)/(sg(σ) + 1e-5)` | Slightly smoothed denominator near zero variance; `λ ∈ [0.5, 0.85]`. |

### Why `stop_grad(σ)` Inside `SWD²` Is Mandatory
Above the floor, the scale penalty has slope $2(s-1)$ with respect to $s$. Strictly below it the penalty is constant. This term alone cannot push a collapsed column off the floor.

For fixed directions and a common positive rescaling $a$ with all standard deviations above the floor both before and after rescaling, recomputing $\sigma$ cancels $a$ in the shape term. Holding $\sigma$ fixed during backward gives the same forward value at $a=1$ and a different derivative in general. For a sorted standardized projection $y$ it gives

$$\left.\frac{d}{da}\frac1B\sum_i(a y_i-q_i)^2\right|_{a=1}=\frac2B\sum_i(y_i-q_i)y_i.$$

This is a single-slice derivative. Its sign depends on the projected values. The shape term averages these slopes over the sampled directions. The [CPU regression](../../tests/test_losses.py) uses $y=(-1,1)$, giving $2(1-\Phi^{-1}(2/3))$ instead of zero.

> **Lean** · [`StableSSL.VISReg.rescale`, `StableSSL.VISReg.ordinary_slope`, `StableSSL.VISReg.scale_flat`](../../lean/StableSSL/VISReg.lean) and [`StableSSL.SWD.frozen_slope`, `StableSSL.SWD.sliced_slope`](../../lean/StableSSL/SWD.lean).

### Column gradients

Fix a view and a feature. Let $x=z-\bar z$ be its centered **column across the batch**, $s=\|x\|/\sqrt B>\delta>0$ and $g$ the upstream gradient at $x/s$. The shape gradients with respect to the original column are

$$d=\frac{g-\bar g}{s}, \qquad \ell=d-\frac{\langle d,x\rangle}{\langle x,x\rangle}x,\qquad \langle \ell,x\rangle=0.$$

Here $d$ freezes the denominator as in VISReg and $\ell$ differentiates through it. They give identical forward values. Only $d$ can push along the column, where the scale gradient $2(s-1)x/(VDBs)$ also acts. The two pushes can reinforce or oppose each other. This orthogonality is specific to the projector output and need not survive propagation into shared weights.

> **Lean** · [`StableSSL.VISReg.shape_pullback`](../../lean/StableSSL/VISReg.lean) proves both directional derivatives and orthogonality for any upstream vector. The [CPU test](../../tests/test_losses.py) checks the projection against autograd with fixed slices. The theorem does not choose a sort derivative at ties or a clamp derivative at equality.

- **Near zero.** For $\delta<s<1$ the scale gradient encourages larger variance. Strictly below the floor the scale gradient vanishes and both shape rules divide the centered upstream gradient by $\delta$. At equality the clamp has a kink. The [negative right slope for Euclidean SWD](../../lean/StableSSL/SWD.lean) (`StableSSL.SWD.right_slope_zero`, `StableSSL.SWD.no_zero_local_min`) assumes a fixed ray with a nonconstant projection and a strictly increasing centered grid. It cannot determine the sign of the frozen slope at unit scale.
- **Role of each term vs. `stop_grad(σ)` (`[Paper result]`):** In Wu et al.'s component-removal ablations on `ImageNette`, removing $\mathcal{L}_{\text{scale}}$ collapsed accuracy `91.8% → 20.8%` and removing $\mathcal{L}_{\text{shape}}$ dropped it `91.8% → 33.4%`. These ablations do not imply that shape and scale gradients always agree.
- **No hidden `B` multiplier:** Unlike `SIGReg`, `VISReg` is batch-size normalized, shifting the operating regime to **`λ ∈ [0.6, 0.9]`** (`0.6` small datasets, `0.7–0.9` ImageNet-1K/22K).
- **Two paper weight presets:** Balanced **`1:1:1`** (`scale=1, shape=1, center=1`) vs. long-tail / shape-heavy **`0.5:2:0.5`** (`shape 4:1`, achieving `35.14%` on `ImageNet-LT` vs `32.11%` `1:1:1` and `5.13%` `DINO` in the paper).

---

## 3. Mechanistic & Layer-by-Layer Behavior

### Balanced Images (`ImageNette`) vs. Long-Tail Images (`Galaxy10`)
- **`ImageNette` (`1:1:1`, `λ=0.6`, 400 ep):** Matches `SIGReg` closely: `90.89 ± 0.05%` L2, `90.79%` SGD, `89.22%` raw `last4` k-NN, **`90.14%` raw `L12` k-NN** (`90.94%` z-std), compact spectrum (`BB RankMe = 174.6 / 384`, `PR_c = 31.9`, `Proj RankMe = 49.8`, `tan_r = 0.450`, `reg_rad_frac = 0.304`), and steep layer progression (`L3 74.47% → L6 83.15% → L9 88.98% → L12 91.12%`).
- **`Galaxy10 DECaLS` (`shape 4:1` `0.5:2:0.5`, `λ=0.6`, 400 ep):** Posts the highest linear top-1 mean (**`80.92 ± 2.35%`**, single-seed peak **`82.58%`**, within `< 2 pp` of `Spherical log-SIGReg 80.55%` and `Spherical log-SWD 80.36%`) and lifts `PR_c` (`12.1` vs `7.9` for `1:1:1` and `7.8` for `SIGReg`), **but** with `3.33 pp` seed spread and slightly lower k-NN (`72.38%`) than `Spherical log-SWD` (`73.51%`).

### Online probe history

**[Tested]** We recovered all 400 epochs from the original training states. The public weights exclude training histories. The CSV includes the seven settings run on both datasets (two VISReg presets, SIGReg, two CC-PR floors, spherical log-SIGReg and spherical log-SWD). `MMSE-LW`, `LogDet-SNR`, and `Shared Gaussianization` are outside this *every-epoch* comparison (their `Galaxy10` runs logged 50-epoch checkpoint telemetry, where all had `0/2` drawdowns `> 10 pp`). The [correct prediction counts](../../benchmarks/reference/online_correct.csv) cover 3,925 ImageNette and 1,774 Galaxy10 evaluation images per epoch. We checked all 21 printed epochs per run against the training logs. The probe learned from detached features. Its accuracy measures how well that classifier tracked the encoder.

For each run we took the largest drop from a running accuracy peak to a later trough, then found the first epoch after the trough at or above the peak. The first eight rows are VISReg. Values are online top-1 percentages with epochs in parentheses. Drops use unrounded values. `4:1` means scale, shape and center weights `0.5:2:0.5`.

| Dataset | Preset | Seed | Peak → trough | Drop (pp) | Recovered at | Epoch 400 |
|---|---|---:|---|---:|---:|---:|
| ImageNette | 1:1:1 | 42 | 68.61 (49) → 37.78 (51) | 30.83 | 54 | 90.85 |
| ImageNette | 1:1:1 | 43 | 58.45 (25) → 37.48 (26) | 20.97 | 31 | 91.18 |
| ImageNette | 4:1 | 42 | 73.76 (55) → 8.31 (62) | 65.45 | 211 | 86.29 |
| ImageNette | 4:1 | 43 | 85.20 (154) → 15.13 (156) | 70.06 | 165 | 90.96 |
| Galaxy10 | 1:1:1 | 42 | 57.05 (32) → 15.22 (35) | 41.83 | 73 | 76.32 |
| Galaxy10 | 1:1:1 | 43 | 41.94 (7) → 23.22 (8) | 18.71 | 9 | 77.96 |
| Galaxy10 | 4:1 | 42 | 59.98 (28) → 45.72 (32) | 14.26 | 33 | 80.50 |
| Galaxy10 | 4:1 | 43 | 41.21 (9) → 14.15 (11) | 27.06 | 35 | 76.78 |
| ImageNette | SIGReg | 42 | 54.34 (19) → 43.69 (21) | 10.65 | 23 | 91.03 |
| ImageNette | SIGReg | 43 | 81.55 (97) → 71.67 (99) | 9.89 | 104 | 90.96 |
| Galaxy10 | SIGReg | 42 | 69.05 (87) → 36.41 (92) | 32.64 | 97 | 78.24 |
| Galaxy10 | SIGReg | 43 | 70.52 (109) → 16.12 (112) | 54.40 | 130 | 78.13 |

At a descriptive cutoff of **more than 10 pp**, the counts depend on the time scale. We applied the same peak-to-trough calculation to every complete sliding window, choosing the smoothing methods after seeing the curves.

| Series | VISReg | SIGReg | Spherical |
|---|---:|---:|---:|
| Every epoch | 8/8 | 3/4 | 0/16 |
| Five-epoch median | 3/8 | 1/4 | 0/16 |
| Five-epoch mean | 4/8 | 1/4 | 0/16 |

The median retained the three VISReg runs with the longest recoveries (26, 41 and 156 epochs **from peak**). The other five took 2–11 epochs. Even the 70.06 pp ImageNette drop shrinks to 7.64 pp with the median. Short, deep dips can disappear. The largest unsmoothed spherical drop was 7.69 pp. Two seeds per setting describe these runs only. A probe dip on its own cannot establish representation collapse.

<details>
<summary>Recompute the table from the public counts (Python standard library)</summary>

```python
import csv
from statistics import mean, median

with open("benchmarks/reference/online_correct.csv") as f:
    rows = list(csv.DictReader(f))

def drawdown(a):
    peak = p = t = 0
    for i, value in enumerate(a):
        if value > a[peak]:
            peak = i
        if a[peak] - value > a[p] - a[t]:
            p, t = peak, i
    recovered = next((i + 1 for i in range(t + 1, len(a)) if a[i] >= a[p]), None)
    return a[p] - a[t], p + 1, t + 1, recovered

for name in list(rows[0])[1:]:
    n = 3925 if name.startswith("imagenette") else 1774
    a = [int(row[name]) for row in rows]
    gap, p, t, recovered = drawdown(a)
    windows = [a[i:i+5] for i in range(len(a)-4)]
    print(name, p, t, 100*gap/n, recovered, 100*a[-1]/n,
          *(100*drawdown(list(map(f, windows)))[0]/n for f in (median, mean)))
```
</details>

### Frozen checkpoint gradients

**[Tested]** The archive kept only epoch 400 weights. Its historical `reg_rad_frac` projects the combined regularizer gradient along each **sample**, across features. It cannot recover the [column projection](#column-gradients) of shape. The logged `ep_clamp_rate` belongs to Epps–Pulley and says nothing about the VISReg floor.

Run `python -m benchmarks.examples.visreg_gradients` with the `vision` dependency group. The [CPU analysis](../../benchmarks/examples/visreg_gradients.py) uses the eight pinned checkpoints and their `fp32-v1` training features. Each run uses 16 disjoint batches of 256 images, two stored crops per image (four in training) and projector batch statistics without buffer updates. Within each dataset, the sample order and the 4,096 slice directions per batch are shared across comparisons. No weights change. These batches probe the same eight models repeatedly.

The [cached features](../../benchmarks/extract.py) use an evaluation-mode backbone without stochastic depth. Replay uses both views as anchors. Training used all four global views. This halves the projector BatchNorm population from 1,024 to 512 and changes the MSE target. The ratios below describe this two-crop replay only.

The table reports medians over 16 batches per run. The script also counts columns below unit standard deviation (`below_one`), where the scale term pushes outward above the floor. $C$ is the cosine of frozen shape and scale gradients at the projector output. $R=\|d-\ell\|/\|d\|$ uses all columns together. $T$ is the norm of the change in the **full** projector parameter gradient divided by its original norm when differentiating through the denominator. It equals $\lambda w_{\mathrm{shape}}\|J^\top(d-\ell)\| / \|\nabla_\theta L\|$ for the projector Jacobian $J=\partial z/\partial\theta$, with all preset weights and $\lambda=0.6$. It measures a change of the gradient vector, before the optimizer step. A ratio above one is possible when the original terms partially cancel.

| Dataset | Preset | Seed | $C$ | $R$ | $T$ |
|---|---|---:|---:|---:|---:|
| ImageNette | 1:1:1 | 42 | −0.529 | 0.573 | 0.801 |
| ImageNette | 1:1:1 | 43 | −0.524 | 0.574 | 0.786 |
| ImageNette | 4:1 | 42 | −0.590 | 0.600 | 1.180 |
| ImageNette | 4:1 | 43 | −0.621 | 0.631 | 1.727 |
| Galaxy10 | 1:1:1 | 42 | −0.520 | 0.561 | 0.731 |
| Galaxy10 | 1:1:1 | 43 | −0.533 | 0.584 | 0.762 |
| Galaxy10 | 4:1 | 42 | −0.629 | 0.640 | 1.552 |
| Galaxy10 | 4:1 | 43 | −0.621 | 0.631 | 1.800 |

The shape and scale gradients had negative cosine on all 128 batches at both the output and the projector parameters. No sampled column hit the floor (minimum $s\approx 0.608$ across 65,536 columns). A negative cosine occurred for both short and long recoveries. It describes opposing components at the final weights and is insufficient to diagnose instability. **Keep `detach` to reproduce VISReg.** Removing it substantially changes the projector gradient in this replay. This comparison cannot tell us which variant trains better. These final snapshots cannot establish what caused earlier dips or rule out near-zero variance then.

### Four-crop ablation

**[Tested]** On ImageNette, differentiating through the shape denominator (`live`) reduced the largest development-set drop in both pairs. Both still dipped. Keep `std.detach()` for the paper implementation. The [column projection](#column-gradients) explains the gradient change at fixed weights. Training also changes the effective balance with scale, clipping and AdamW history.

We selected the two seeds from the historical shape-heavy setting. Each pair used ViT-S/8, 128 px, four global crops and anchors, `B=D=256`, 4,096 slices, `λ=0.6`, and weights `0.5:2:0.5`. We matched initialization, batches, augmentations and directions. Only the shape backward rule changed. This is a new experiment with a different split and RNG schedule, eager BF16 training and FP32 evaluation. The online LayerNorm + linear classifier trained on detached last-layer CLS features in both arms.

We withheld 25 training images per class for monitoring. Drops use [all 400 epochs](../../benchmarks/reference/visreg_ablation.csv) on those 250 images. The three depths use the raw curve and every complete five-epoch median or mean window. Recovery is the first return to the raw peak. The final column uses the separate 3,925-image validation set once at epoch 400.

| Seed | Shape rule | Peak → trough → recovery (epoch) | Drop, raw / median / mean (pp) | Final online / 20-NN (%) |
| --- | --- | --- | --- | --- |
| 42 | detach | 33 → 40 → 155 | 57.6 / 54.4 / 52.3 | 86.45 / 82.57 |
| 42 | live | 126 → 130 → 144 | 30.0 / 6.8 / 10.2 | 90.24 / 86.68 |
| 43 | detach | 76 → 98 → unrecovered at 400 | 75.2 / 70.4 / 69.7 | 81.20 / 76.84 |
| 43 | live | 100 → 102 → 114 | 26.8 / 2.8 / 7.5 | 90.90 / 87.54 |

Final online gains were +3.80 and +9.71 pp. Per-seed paired 95% bootstrap intervals were [+2.90, +4.69] and [+8.61, +10.83] pp. These resample validation images for fixed models and exclude training variation.

**Did only the classifier fall behind?** Across the steepest one-epoch drops with `detach` (36→37 and 91→92), the previous heads achieved just 10% on the new features. The new heads still achieved 62.4% and 70.0% on the previous features. Fresh ridge classifiers (α=1, standardized on each training bank) fell from 60.4% to 38.8% and 80.4% to 26.4%. Cosine 20-NN fell from 62.8% to 19.2% and 77.2% to 16.4%. Both used the same 1,000 training images re-encoded each epoch. Centered CLS variance fell by over 98% in both events. The features themselves degraded, with some class information remaining.

**Same-state checks.** We restarted from epochs 33 and 90 with the optimizer intact. At the parent troughs, the repeated `detach` and switched `live` branches scored 8.8% vs 64.8% and 9.2% vs 77.6%. The first switched branch still fell from 66.4% to 48.0% at epoch 37. The windows were chosen retrospectively. BF16 controls included extra gradient diagnostics and drifted by up to 4.4 and 8.0 pp from the originals. The replay does not separate numerical drift from diagnostic effects. Neither the forks nor the epochs add independent seeds.

Within each steepest drop epoch of the full detached runs, we selected the largest step-to-step growth in backbone update norm after seeing the data. At epoch 37 step 27 and epoch 92 step 1 (relative to the preceding step, across the epoch boundary for the latter), growth was 4.8× and 9.5× vs 1.8× and 2.3× at the same steps in the full live runs. Selection favors this contrast. In the **short forks**, the detached-rule shape gradient (hypothetical on the live branch) opposed scale at the projector output on both trajectories at those steps (cosines −0.55 to −0.50). The sign alone cannot identify a trigger.

No column reached the floor in any full run. In the second detached **repeat**, columns first hit the floor at epoch 98, step 33, after the drop at epoch 92. Development-set projector variance was zero at epochs 99–101 while CLS variance remained positive. This late failure illustrates why monitoring the projector and backbone separately matters.

[Reproduction and diagnostics](../../benchmarks/README.md#four-crop-visreg-ablation). The selected pairs motivate testing fresh seeds. They cannot identify the cause of the historical drops or establish a better default.

### Text Regimes
- For warm BN, 128 objects and 1,000 steps, raising λ from 0.5 to 0.7 increased recall from 56.74% to 60.84%.
- With 32 objects the corresponding scores were 59.08% and 62.11%. This comparison covers one seed.

---

## 4. Empirical Behavior Across Regimes

| Regime | Setup | Observed Result | Comparison |
| :--- | :--- | :--- | :--- |
| **Long-Tail Images (`Galaxy10`)** | `ViT-S/8`, `400 ep`, `4:1`, `λ=0.6` | **`80.92 ± 2.35%`** L2 (`82.58%` peak) · `78.94%` F1 | Highest observed linear top-1 mean (within `< 2 pp` of spherical losses); all four Galaxy10 probes dipped by over 10 pp; trails `Spherical log-SWD` on k-NN (`72.4%` vs `73.5%`). |
| **Long-Tail (`ImageNet-LT`)** | `ViT-S/8`, `400 ep`, `4:1` `[Paper result]` | **`35.14%`** (`32.11%` `1:1:1`) | Above `SIGReg` (`32.0%`), `VICReg` (`33.1%`), and `DINO` (`5.1%` collapse). |
| **Balanced Images (`ImageNette`)** | `ViT-S/8`, `400 ep`, `1:1:1`, `λ=0.6` | **`90.89 ± 0.05%`** L2 · **`90.14%`** raw `L12` k-NN | Matches `SIGReg` (`91.02%`); `4:1` averaged `88.89 ± 2.77%` with large seed variation. |
| **Warm text** | BN, B=128, λ=0.7 | 60.84% | Masked language modeling alone reached 38.09%. |
| **Warm text** | BN, B=32, λ=0.7 | 62.11% | The B=128 and B=32 runs processed different numbers of objects. |
| **Time Series (P0, `LN`, mixed)** | `ViT-XS`, `D=64, B=256, V=3`, 5k steps, seeds `42/43` | UCR `89.18 / 86.50%` · Freq MAE `6.39 / 5.85 Hz` · Spikes `59.35 / 60.63` | Strong on in-range frequency regression (#3 behind `MMSE-LW` and `Log-Det SNR`); trails `MMSE-LW`, `CC-PR`, and `InfoNCE` on UCR; `1.7%` 6-arm clip. |

---

## 5. Known Failure Modes & Limitations

1. **Online probe dips:** Record every epoch. Compare the drop and recovery time with the training losses before diagnosing collapse.
2. **Four coupled hyperparameters (`λ`, `scale`, `shape`, `center`):** Requires retuning across domains (`0.6` images vs `0.7–0.85` text).
3. **Coverage.** The warm sweep does not measure scratch stability on our synthetic text benchmark.
4. **Historical soft-prefix decoding.** Trailed `CC-PR LN` by `-5.84 pp` unseen-style F1 and `-14.33 pp` counterfactual accuracy.

---

## 6. Quick Usage

```python
import torch
from losses import VISRegLoss

views = torch.randn(4, 256, 256, requires_grad=True)  # (V, B, D)
# Balanced preset: (1.0, 1.0, 1.0); long-tail preset: (0.5, 2.0, 0.5)
criterion = VISRegLoss(lamb=0.6, scale_weight=0.5, shape_weight=2.0, center_weight=0.5)
loss, metrics = criterion(views, return_metrics=True)  # metrics: inv_mse, visreg_scale/shape/center
loss.backward()
```

---

<details>
<summary>Agent Implementation & Debugging Notes (click to expand)</summary>

- **Implementation invariants:**
  - Match [altoslabs/visreg](https://github.com/altoslabs/visreg) (`visreg/losses/visreg.py`): **`fp32`** with AMP disabled, `unbiased=False` std (`z_centered.norm(dim=1) / sqrt(B)` clamped at `1e-6`), and **mandatory `std.detach()`** inside `z_centered / std.detach()` before `SWD²` to freeze the denominator only in the shape term.
  - Cache standard normal quantiles `Phi^{-1}(i / (B + 1))` per `(B, device)`.
- **Minimal regression check:** Check the [column projection](#column-gradients) with identical slices and the flat scale penalty below the floor.
- **Returned metrics vs. external diagnostics:**
  - *Returned by `criterion(..., return_metrics=True)`:* `inv_mse`, `visreg_scale`, `visreg_shape`, `visreg_center`.
  - *External diagnostics to compute in trainer:* online probe accuracy every epoch, minimum per-column std, and `PR` / top-eigenvalue anisotropy on small batches (`B <= 32`).
- **Conditional symptom → action triage:**
  - A dip alone cannot identify the cause. Compare [history](#online-probe-history) and the [four-crop ablation](#four-crop-ablation) before changing `std.detach()` or the floor.
  - Rank-1 collapse or `tan_r` blow-up at `B <= 32` → switch to `MMSELWLoss` or `CCPRLoss`.

</details>
