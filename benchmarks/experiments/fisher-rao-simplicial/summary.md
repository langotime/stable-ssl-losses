# Track A: Simplicial Fisher–Rao (`SEM-Hellinger`) vs. `Block-L2` under `MMSE-LW`

> **Provenance:** `[Our formulation]` / `[Tested]` · Parent plan [`#83`](https://github.com/langotime/stable-ssl-losses/issues/83) · Hypotheses [`#84`](https://github.com/langotime/stable-ssl-losses/issues/84) (`H10a`: **`inconclusive`**), [`#85`](https://github.com/langotime/stable-ssl-losses/issues/85) (`H10b`: **`inconclusive`**) · Code commit `f049350` · Formal Lean 4 proofs: [`lean/StableSSL/FisherRao.lean`](../../../lean/StableSSL/FisherRao.lean) · Reusable PyTorch modules: [`losses/projector_design.py`](../../../losses/projector_design.py) · Sanitized metrics: [`galaxy10_metrics.json`](galaxy10_metrics.json), [`text_scr384_metrics.json`](text_scr384_metrics.json).

## Goal and Main Outcomes

We tested whether replacing the raw linear output of an `MMSE-LW` projection head with a grouped chordal-Hellinger / local Fisher–Rao simplicial map (`SEM-Hellinger`, $\psi(p) = 2\exp(\tfrac{1}{2}\log\mathrm{softmax}(a/\tau))$ across $L$ simplices $\Delta^{K-1}$ of total width $D = L \cdot K$) improves frozen encoder representations over a matched product-of-unit-spheres head (`Block-L2`), raw simplex probabilities (`SEM-Softmax`), and standard MLPs (`bn_mlp`, `none_mlp`, plus `wide_linear` on text).

1. **Both pre-registered primary hypotheses (`H10a` on Galaxy10 DECaLS and `H10b` on synthetic text `scr384`) are `inconclusive` under their exact two-seed paired 95% CI rules:**
   - **Galaxy10 DECaLS (`H10a`, `encoder_H last4` linear-probe Macro-F1, `N = 1,774`):** Among the arms run on both seeds, `SEM-Hellinger` ($\tau = 1.0$) had the highest point estimate on both seeds (`77.87%` / `78.33%`, mean `78.10%` vs. `Block-L2` `76.66%` / `77.84%`, mean `77.25%`; on seed 81 alone, the single-seed temperature ablation `tau = 0.5` edged `tau = 1.0` at `77.98%`). However, the class-stratified paired bootstrap 95% CIs crossed zero on both seeds (`+1.21 pp [-0.63, +3.23]` on seed 81; `+0.49 pp [-1.00, +2.05]` on seed 82; deduplicated `N = 1,766`: `+1.12 [-0.74, +3.10]` and `+0.65 [-0.86, +2.25]`).
   - **Synthetic text `scr384` (`H10b`, `encoder_H` `MantisV2 T→TS` Procrustes `CSLS@10`, `N = 1,024`):** `SEM-Hellinger` ($\tau = 1.0$) beat `Block-L2` cleanly on seed 91 (`61.33%` vs. `58.01%`, `+3.32 pp [+1.66, +4.98]`), but crossed zero on seed 92 (`59.77%` vs. `59.18%`, `+0.59 pp [-0.98, +2.15]`), while `head_Z` Procrustes favored `Block-L2` on seed 92 (`-2.73 pp [-4.59, -0.88]`).
2. **Reproducible secondary & diagnostic findings (exploratory, no multiplicity correction across secondary contrasts):**
   - **Rare corner saturation, zero dead categories, and zero pre-LN spikes:** Across every Galaxy10 and text simplicial run (`tau ∈ {0.5, 1.0, 2.0}`), saturated one-hot corners remained rare (`c99 ≤ 0.00021`, i.e., `< 0.03%`, max `6 / 28,384` blocks on Galaxy10 `tau = 2.0`; `c95 ≤ 0.00137`), all `K = 16` categories stayed active (`dead = 0.000`), and Galaxy10 pre-LN `>3×` outliers were `0 / 1,774`.
   - **Secondary advantage of `SEM-Hellinger` over raw `SEM-Softmax` on Galaxy10:** While the primary `last4` Macro-F1 contrast crossed zero on both seeds (`+1.59 [-0.50, +3.84]` / `+1.48 [-0.41, +3.43]`), `SEM-Hellinger` ($\tau = 1.0$) showed strictly positive paired 95% CIs on both seeds on `head_Z` Macro-F1 (`+2.48 [+0.83, +4.25]` / `+2.21 [+0.10, +4.38]`), 2-crop $C_w$ k-NN Macro-F1 (`+2.36 [+0.60, +4.29]` / `+3.54 [+1.18, +5.90]`), and $C_w$ `mAP@10` macro (`+1.59 [+0.93, +2.26]` / `+1.83 [+1.10, +2.59]`). Descriptively, `SEM-Hellinger` also had `~11×` larger mean squared Jacobian Frobenius norm (`J2 = 0.895` vs. `0.080/0.082`, i.e., `~3.3×` RMS Jacobian norm), higher entropy (`Hc = 0.930/0.931` vs. `0.891/0.881`), and higher `encoder_H` RankMe (`150.3/148.7` vs. `101.0/103.1`), though this comparison is descriptive and does not isolate Jacobian norm causally.
   - **Confounded comparison vs. `none_mlp` on Galaxy10:** `SEM-Hellinger` beat `none_mlp` on $C_w$ `mAP@10` macro on both seeds (`+1.89 [+1.17, +2.66]` / `+1.40 [+0.71, +2.03]`), but `SEM-Hellinger` uses a `BN+GELU` trunk whereas `none_mlp` omits hidden `BatchNorm1d`. Because `bn_mlp` beats `none_mlp` by a comparable margin (`~+1.6 pp` on both seeds) and `SEM-Hellinger` does not separate from `bn_mlp` (`+0.27` / `-0.16 pp` on `mAP@10`), the gain over `none_mlp` is confounded by trunk `BatchNorm1d`. Meanwhile, `bn_mlp` and `none_mlp` maintain higher `encoder_H` RankMe (`172–184`) than `SEM-Hellinger` (`~150`) and `Block-L2` (`95–103`), and `Block-L2` trailed `bn_mlp` on $C_w$ `mAP@10` macro on both seeds (`-0.74 [-1.41, -0.04]` / `-0.79 [-1.47, -0.10]`).
   - **No consistent advantage over standard projectors on synthetic text `scr384`:** On text, `SEM-Hellinger` ($\tau = 1.0$) operated in the near-uniform simplex center (`Hc = 0.976–0.977`, `mean_max_prob = 0.117–0.119` vs. uniform `0.0625`). Relative to `bn_mlp`, it won on seed 91 primary `H` Procrustes (`+1.66 [+0.20, +3.22]`), crossed zero negatively on seed 92 (`-1.07 [-2.73, +0.49]`), trailed on `H` Ridge on both seeds (`-2.05 [-4.10, -0.10]` / `-2.05 [-3.81, -0.29]`), and trailed on `Z` Procrustes (`-1.95 [-3.91, +0.00]` touching zero on s91; `-2.64 [-4.39, -0.88]` on s92). It also trailed `wide_linear` by `-10.84` / `-11.82 pp` on unwhitened `H` Procrustes, a gap substantially narrowed (without establishing equivalence) by damped Tikhonov-ZCA ($\eta = 0.7$) and Ridge.
   - **Uncentered `Z_RM` vs. centered `Z_pr_c` artifact on nonnegative outputs:** On text, uncentered `head_Z` RankMe fell steeply with $\tau$ (`116.0/115.8` at $\tau = 0.5$ → `71.8/71.6` at $\tau = 1.0$ → `34.7/34.5` at $\tau = 2.0$), yet centered participation ratio `Z_pr_c` remained flat and uncollapsed (`124.1–125.1` across all $\tau$, vs. `125.5` `Block-L2` and `128.5` `bn_mlp`; on Galaxy10 `Z_pr_c = 189.3` vs. `195.5` `bn_mlp`). This drop in uncentered `RankMe` is a mean-offset artifact of $\psi(p) \ge 0$ concentrated near $(2/\sqrt{K})\mathbf{1}$, not head rank collapse.

## What the Findings Mean

- **Long-tail vision (`Galaxy10 DECaLS`):** `SEM-Hellinger` ($\tau \in \{0.5, 1.0\}$) trains stably with `MMSE-LW`, avoids dead categories and pre-LN spikes, outperforms raw `SEM-Softmax` on secondary retrieval/`Z` metrics, and avoids the $C_w$ `mAP@10` dip seen with `Block-L2` relative to `bn_mlp`. However, because primary Macro-F1 differences vs. `Block-L2` and `bn_mlp` sit inside the `±1.5–2.0 pp` paired bootstrap width on `Galaxy10`'s `N = 1,774` test set, `SEM-Hellinger` should be documented as an **exploratory optional output head**, not promoted above the `BN+MLP` / `norm="none"` default.
- **Synthetic text (`scr384`):** Because `MMSE-LW` is invariant to translations, orthogonal rotations, and common positive scaling (under its documented numerical assumptions), a bounded simplicial head with moderate $\tau$ stays near the uniform simplex interior (`Hc ≈ 0.98`). Unlike `SEM-Softmax` (which lies in a $(D-L)$-dimensional affine subspace $\sum_k p_{l,k} = 1$), `SEM-Hellinger` lies on a product of $L$ spheres ($\sum_k \psi_{l,k}^2 = 4$, the same quadratic constraint as `Block-L2`); it loses $L$ *first-order tangent* linear degrees of freedom only locally near the uniform center (`block_sum_var_mean = 0.00019` at $\tau = 2$ on text vs. `0.253` on Galaxy10) or under exact corner collapse (proved in [`StableSSL.FisherRao.corner_collapse_rank_le`](../../../lean/StableSSL/FisherRao.lean)). For cross-modal text alignment under `MMSE-LW`, `bn_mlp` + damped Tikhonov-ZCA (or `wide_linear` when unwhitened `H` angles are needed) remains the practical choice.

## Key Limitations

- **Single-GPU, 2-seed, medium-scale scope:** `Galaxy10 DECaLS` (`15,962` train / `1,774` test, `ViT-S/8`, 200 epochs, seeds `81, 82`; temperature ablations `tau ∈ {0.5, 2.0}` on seed 81 only) and synthetic text `Dataset v2` (`scr384`, 2,000 steps, `val N = 1,024`, fresh seeds `91, 92`; exploratory disclosure: `val` was used in prior projector studies while `test` was never deserialized). Paired bootstraps reflect test-sample uncertainty, not training-seed variance, and secondary contrasts are uncorrected for multiplicity.
- **Rare-class test variance:** Galaxy10 class 4 has `28` test images, giving wide paired bootstrap CIs (`±10–15 pp`) on class-4 test F1; 5-fold train OOF class-4 F1 (`N = 306` positives) and exact `TP/FP/FN` counts are therefore reported alongside test F1.
- **Trunk-matched scope:** Within each regime, `SEM-Hellinger`, `SEM-Softmax`, `Block-L2`, and `bn_mlp` share the exact matched `BN+GELU` hidden trunk and parameter count (`n_hidden = 2`, `384 → 2048 → 2048 → 256` on Galaxy10; `n_hidden = 1`, `384 → 768 → 192` on text `scr384`), isolating the final output geometry cleanly among the `BN`-trunk arms. `none_mlp` omits hidden `BatchNorm1d` (fewer parameters and no batch mixing) and is therefore not trunk-matched to `SEM-Hellinger`.
- **Reproducibility note:** Aggregate JSON archives store all verified point estimates and bootstrap intervals; the Galaxy10 paired-CI merge refit each arm's single `best_c` `LogisticRegression` with `OMP_NUM_THREADS=4` (asserting `< 1e-12` match against the full 10-value 5-fold CV evals, adding macro-`mAP@10`, deduplicated, and `L12` intervals beyond the standalone runner's micro-`mAP@10`), and text paired CIs were computed from `row_credits.npz` via 5,000-draw 256-block (and 8-block `Fresh Foil`) paired bootstraps.

---

## Regime A1: Galaxy10 DECaLS (`ViT-S/8`, 200 ep, `D = 256 = 16 × 16`)

### Per-Seed Summary Table (`encoder_H last4` primary; `L12`, `head_Z`, `C4`, $C_w$ k-NN & `mAP@10`)

Every run selected an interior `C` on the wide 10-value grid (`1e-4 .. 1e5`, `0 / 14` boundary hits) and recorded `0` pre-LN `>3×` spikes.

| Run | `L4` Macro-F1 | `L4` Dedup (`N=1766`) | `L12` Macro-F1 | `Z` Macro-F1 | Class 4 Test F1 (`TP/FP/FN`) | Class 4 OOF F1 (`N=306`) | $C_w$ k-NN F1 | $C_w$ `mAP@10` Macro | `H` RankMe | `Z` RankMe (`PR_c`) | `Hc` / `Hm` / `c99` / `J2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s81-sem_hellinger_tau1` | 77.87% | 78.01% | 77.41% | 72.83% | 73.1% (`19/5/9`) | 73.4% | 70.48% | 52.28% | 150.3 | 147.3 (`189.3`) | `0.930 / 0.999 / 0.0001 / 0.895` |
| `s81-sem_hellinger_tau05` *(s81)* | **77.98%** | **78.21%** | **78.13%** | 72.67% | 72.0% (`18/4/10`) | 73.8% | 70.20% | 52.02% | 142.1 | 151.7 (`187.5`) | `0.922 / 0.998 / 0.0000 / 3.559` |
| `s81-sem_hellinger_tau2` *(s81)* | 76.64% | 76.87% | 75.73% | **73.85%** | 64.0% (`16/6/12`) | 72.8% | 71.65% | **52.56%** | 155.0 | 142.2 (`191.5`) | `0.938 / 1.000 / 0.0002 / 0.225` |
| `s81-block_l2` | 76.66% | 76.89% | 76.38% | 71.78% | 69.6% (`16/2/12`) | 70.8% | 69.79% | 51.27% | 94.7 | 124.9 (`94.6`) | — |
| `s81-sem_softmax_tau1` | 76.27% | 76.39% | 76.61% | 70.35% | 69.6% (`16/2/12`) | 70.6% | 68.12% | 50.69% | 101.0 | 196.9 (`162.8`) | `0.891 / 0.970 / 0.0000 / 0.080` |
| `s81-bn_mlp` | 77.09% | 77.27% | 77.34% | 72.60% | 74.5% (`19/4/9`) | 72.9% | **71.69%** | 52.01% | 181.0 | 247.2 (`195.5`) | — |
| `s81-none_mlp` | 77.45% | 77.67% | 77.19% | 70.38% | **76.0%** (`19/3/9`) | 73.5% | 68.73% | 50.38% | 184.4 | 245.9 (`194.2`) | — |
| `s81-random_init` | 41.26% | 41.31% | 39.84% | 38.19% | 4.4% (`1/16/27`) | 7.2% | 29.70% | 14.42% | 3.3 | 2.8 (`1.3`) | — |
| `s82-sem_hellinger_tau1` | **78.33%** | **78.56%** | **77.47%** | 72.30% | **77.6%** (`19/2/9`) | 74.7% | **70.83%** | 51.98% | 148.7 | 147.0 (`189.4`) | `0.931 / 0.999 / 0.0001 / 0.895` |
| `s82-block_l2` | 77.84% | 77.92% | 76.61% | 72.29% | 75.0% (`18/2/10`) | 73.0% | 69.71% | 51.35% | 102.7 | 123.5 (`93.6`) | — |
| `s82-sem_softmax_tau1` | 76.85% | 76.93% | 76.25% | 70.09% | 66.7% (`17/6/11`) | 75.0% | 67.29% | 50.15% | 103.1 | 196.8 (`162.8`) | `0.881 / 0.963 / 0.0000 / 0.082` |
| `s82-bn_mlp` | 77.45% | 77.63% | 77.33% | **72.43%** | 69.4% (`17/4/11`) | 73.8% | 70.60% | **52.14%** | 172.3 | 247.1 (`195.8`) | — |
| `s82-none_mlp` | 77.02% | 77.20% | 76.94% | 71.67% | 74.5% (`19/4/9`) | **75.2%** | 69.00% | 50.58% | 179.5 | 245.9 (`194.3`) | — |
| `s82-random_init` | 42.22% | 42.15% | 40.68% | 38.34% | 9.1% (`2/14/26`) | 7.6% | 30.90% | 14.73% | 3.5 | 3.0 (`1.3`) | — |

### Galaxy10 Paired Class-Stratified Bootstrap 95% CIs (2,000 resamples, pp)

| Contrast (`A − B`) | Seed | `L4` Macro-F1 (Primary) | `Z` Macro-F1 | Class 4 F1 | $C_w$ k-NN Macro-F1 | $C_w$ `mAP@10` Macro |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sem_hellinger_tau1 − block_l2` (`H10a`)** | `s81` | `+1.21 [-0.63, +3.23]` | `+1.05 [-0.81, +2.89]` | `+3.51 [-8.72, +17.18]` | `+0.69 [-1.06, +2.52]` | **`+1.01 [+0.45, +1.54]`** |
| **`sem_hellinger_tau1 − block_l2` (`H10a`)** | `s82` | `+0.49 [-1.00, +2.05]` | `+0.01 [-1.77, +1.56]` | `+2.55 [-3.20, +10.26]` | `+1.12 [-0.82, +3.27]` | `+0.63 [-0.03, +1.34]` |
| `sem_hellinger_tau1 − sem_softmax_tau1` | `s81` | `+1.59 [-0.50, +3.84]` | **`+2.48 [+0.83, +4.25]`** | `+3.51 [-10.35, +19.73]` | **`+2.36 [+0.60, +4.29]`** | **`+1.59 [+0.93, +2.26]`** |
| `sem_hellinger_tau1 − sem_softmax_tau1` | `s82` | `+1.48 [-0.41, +3.43]` | **`+2.21 [+0.10, +4.38]`** | `+10.88 [-1.38, +23.86]` | **`+3.54 [+1.18, +5.90]`** | **`+1.83 [+1.10, +2.59]`** |
| `sem_hellinger_tau1 − bn_mlp` | `s81` | `+0.77 [-0.90, +2.60]` | `+0.23 [-1.58, +1.95]` | `-1.43 [-12.58, +9.86]` | `-1.22 [-2.96, +0.48]` | `+0.27 [-0.39, +0.95]` |
| `sem_hellinger_tau1 − bn_mlp` | `s82` | `+0.89 [-0.96, +2.77]` | `-0.13 [-1.88, +1.65]` | `+8.16 [-3.85, +20.83]` | `+0.23 [-1.52, +2.04]` | `-0.16 [-0.75, +0.43]` |
| `sem_hellinger_tau1 − none_mlp` *(trunk BN differs)* | `s81` | `+0.42 [-1.26, +2.21]` | **`+2.45 [+0.38, +4.58]`** | `-2.92 [-13.80, +8.48]` | **`+1.75 [+0.04, +3.52]`** | **`+1.89 [+1.17, +2.66]`** |
| `sem_hellinger_tau1 − none_mlp` *(trunk BN differs)* | `s82` | `+1.31 [-0.35, +2.97]` | `+0.63 [-1.35, +2.56]` | `+3.04 [-5.00, +11.11]` | `+1.83 [-0.18, +3.86]` | **`+1.40 [+0.71, +2.03]`** |
| `sem_hellinger_tau05 − sem_hellinger_tau1` | `s81` | `+0.11 [-1.67, +1.89]` | `-0.16 [-1.62, +1.39]` | `-1.08 [-12.97, +9.63]` | `-0.28 [-2.26, +1.57]` | `-0.25 [-0.91, +0.41]` |
| `sem_hellinger_tau2 − sem_hellinger_tau1` | `s81` | `-1.23 [-3.42, +0.82]` | `+1.02 [-0.47, +2.61]` | `-9.08 [-23.60, +4.00]` | `+1.17 [-0.64, +2.89]` | `+0.29 [-0.38, +1.01]` |
| `block_l2 − bn_mlp` | `s81` / `s82` | `-0.43` / `+0.39` | `-0.82` / `-0.14` | `-4.94` / `+5.61` | **`-1.91 [-3.67, -0.19]`** / `-0.89` | **`-0.74 [-1.41, -0.04]`** / **`-0.79 [-1.47, -0.10]`** |

---

## Regime A2: Synthetic Text `scr384` (`12L 384d` BERT, 2,000 steps, `D = 192 = 12 × 16`)

### Per-Seed Summary Table (`MantisV2` `CSLS@10`, `Nov R@1`, `Fresh Foil`, `RankMe`, Simplicial Diagnostics)

Note: `Matched-Rank H / Z` projects the TS anchor onto its top `r = 192` PCs (`r = 384` for `initial / random`, where `head = encoder`), while `H` remains `384d` and `Z` `192d`.

| Run (`s91` / `s92`) | `H` Proc (`T→TS`) | `Z` Proc (`T→TS`) | `H` Ridge (`T→TS`) | `H` Tikh-ZCA ($\eta=0.7$) | Matched-Rank `H` / `Z` | `Nov R@1` | `Fresh Foil` | `H` / `Z` RankMe (`Z PR_c`) | `Hc` / `c99` / `J2` (`s91` · `s92`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sem_hellinger_tau1` | `61.33 / 59.77` | `66.89 / 66.02` | `74.12 / 73.73` | `71.00 / 70.02` | `59.77 / 58.69` vs `66.80 / 66.11` | `98.73 / 98.63` | `53.01 / 53.52` | `95.4/93.3` · `71.8/71.6` (`124.7/124.5`) | `0.977/0.000/0.929` · `0.976/0.000/0.928` |
| `sem_hellinger_tau05` | `59.57 / 58.01` | `66.60 / 67.38` | `76.17 / 76.37` | `70.90 / 71.00` | `59.47 / 57.13` vs `66.41 / 67.38` | `98.34 / 98.34` | `53.95 / 52.89` | `93.0/92.2` · `116.0/115.8` (`124.1/124.4`) | `0.909/0.000/3.559` · `0.907/0.000/3.557` |
| `sem_hellinger_tau2` | `59.96 / 59.57` | `67.48 / 68.16` | `75.10 / 75.29` | `70.12 / 69.82` | `58.89 / 57.81` vs `67.68 / 67.77` | `98.93 / 98.44` | `53.95 / 53.24` | `95.2/94.1` · `34.7/34.5` (`125.1/124.8`) | `0.994/0.000/0.234` · `0.994/0.000/0.234` |
| `sem_softmax_tau1` | `59.67 / 58.69` | `66.02 / 66.41` | `74.71 / 75.20` | `70.31 / 70.02` | `58.69 / 58.01` vs `66.41 / 66.41` | `98.83 / 98.54` | `54.53 / 53.67` | `91.9/90.8` · `109.3/109.0` (`115.5/115.8`) | `0.981/0.000/0.064` · `0.980/0.000/0.064` |
| `block_l2` | `58.01 / 59.18` | `66.80 / 68.75` | `75.88 / 74.51` | `71.09 / 70.31` | `56.84 / 57.91` vs `66.21 / 68.85` | `98.63 / 98.63` | `53.55 / 54.14` | `88.7/89.6` · `121.1/120.5` (`125.7/125.4`) | — |
| `bn_mlp` | `59.67 / 60.84` | `68.85 / 68.65` | `76.17 / 75.78` | `70.80 / 70.51` | `58.50 / 60.25` vs `69.04 / 68.36` | `98.83 / 98.63` | `53.95 / 53.40` | `94.7/94.2` · `180.3/180.2` (`128.5/128.5`) | — |
| `none_mlp` | `61.04 / 62.40` | `69.04 / 70.12` | `75.59 / 75.10` | `71.48 / 72.56` | `60.25 / 61.23` vs `69.63 / 69.34` | `98.93 / 98.83` | `53.36 / 53.95` | `98.7/98.3` · `179.6/179.8` (`129.0/129.5`) | — |
| `wide_linear` | **`72.17 / 71.58`** | `67.09 / 68.65` | `74.61 / 75.20` | `70.90 / 71.09` | **`70.31 / 70.12`** vs `67.19 / 68.65` | `99.02 / 98.63` | `51.64 / 53.63` | `219.0/217.9` · `179.6/179.0` (`130.7/129.4`) | — |
| `initial` / `random` | `39.65` | `39.65` | `54.49` | `43.55` | `39.55` vs `39.55` *(r=384)* | `37.21` | `51.64` | `7.8` · `7.8` (`3.0`) | — |

### Synthetic Text Paired 256-Block Bootstrap 95% CIs (`sem_hellinger_tau1` minus comparator, pp)

| Comparator | Seed | `H` Proc (`H10b` Primary) | `Z` Proc | `H` Ridge | `H` Tikh-ZCA ($\eta=0.7$) | `Fresh Foil` (8-block) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`block_l2` (`H10b`)** | `s91` | **`+3.32 [+1.66, +4.98]`** | `+0.10 [-1.86, +2.15]` | `-1.76 [-3.42, +0.00]` | `-0.10 [-1.86, +1.66]` | `-0.55 [-3.01, +1.76]` |
| **`block_l2` (`H10b`)** | `s92` | `+0.59 [-0.98, +2.15]` | **`-2.73 [-4.59, -0.88]`** | `-0.78 [-2.44, +0.88]` | `-0.29 [-2.15, +1.56]` | `-0.63 [-1.91, +0.55]` |
| `sem_softmax_tau1` | `s91` / `s92` | **`+1.66 [+0.20, +3.22]`** / `+1.07 [-0.20, +2.44]` | `+0.88` / `-0.39` | `-0.59` / `-1.46` | `+0.68` / `+0.00` | **`-1.52 [-2.62, -0.35]`** / `-0.16` |
| `bn_mlp` | `s91` / `s92` | **`+1.66 [+0.20, +3.22]`** / `-1.07 [-2.73, +0.49]` | `-1.95 [-3.91, +0.00]` / **`-2.64 [-4.39, -0.88]`** | **`-2.05 [-4.10, -0.10]`** / **`-2.05 [-3.81, -0.29]`** | `+0.20` / `-0.49` | `-0.94` / `+0.12` |
| `none_mlp` *(trunk BN differs)* | `s91` / `s92` | `+0.29 [-1.37, +1.86]` / **`-2.64 [-4.30, -1.07]`** | **`-2.15 [-4.10, -0.20]`** / **`-4.10 [-5.96, -2.25]`** | `-1.46` / `-1.37` | `-0.49` / **`-2.54 [-4.39, -0.68]`** | `-0.35` / `-0.43` |
| `wide_linear` | `s91` / `s92` | **`-10.84 [-13.57, -8.20]`** / **`-11.82 [-14.45, -9.08]`** | `-0.20` / **`-2.64 [-4.59, -0.68]`** | `-0.49` / `-1.46` | `+0.10` / `-1.07` | `+1.37` / `-0.12` |

Secondary anchors across the nonlinear projectors (`s91, s92`): `catch22+FFT` `H` Proc `51.9–55.8%`, `random_init_ts` `29.4–32.1%` (`wide_linear` `33.8–35.0%`), intrinsic `uCKA_H = 0.308–0.328` vs. permutation null `0.000–0.001` (`wide_linear` `0.002`), and `mNN@10 = 0.145–0.152` vs. permutation null `0.011–0.013`.

---

## Final Verdicts (Reviewed 3/3 by Independent Post-Run Panel)

- **Panel provenance (3/3 unanimous):** `Codex Astra High` (`gpt-6.3-astra`, high, read-only CLI), `Claude Opus High` (`claude-opus-5-6`, high, read-only CLI), `agy Neon High` (`Gemini Neon (High)`, independent native subagent).
- **[`#84`](https://github.com/langotime/stable-ssl-losses/issues/84) (`H10a` — Galaxy10 `SEM-Hellinger` vs. `Block-L2`, `encoder_H last4` Macro-F1):** **`inconclusive`** — consistent positive direction on both seeds (`+1.21 pp [-0.63, +3.23]` s81; `+0.49 pp [-1.00, +2.05]` s82; deduplicated set agrees), and highest point estimate among two-seed arms, but both paired 95% CIs cross zero. Secondary contrasts establish `SEM-Hellinger > SEM-Softmax` on both seeds for `head_Z` Macro-F1, $C_w$ k-NN Macro-F1, and $C_w$ `mAP@10` macro, with rare corner saturation (`c99 ≤ 0.00021`) and zero dead categories.
- **[`#85`](https://github.com/langotime/stable-ssl-losses/issues/85) (`H10b` — Synthetic Text `scr384` `SEM-Hellinger` vs. `Block-L2`, `encoder_H` `MantisV2 T→TS` Procrustes):** **`inconclusive`** — strictly positive on seed 91 (`+3.32 pp [+1.66, +4.98]`) but crosses zero on seed 92 (`+0.59 pp [-0.98, +2.15]`), while `head_Z` favors `Block-L2` on seed 92 (`-2.73 pp [-4.59, -0.88]`), `bn_mlp` leads on `H` Ridge on both seeds, and `wide_linear` leads by `~11 pp` on unwhitened `H` Procrustes.
