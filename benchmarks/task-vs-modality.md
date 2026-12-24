# Modality vs. Task Type Across 243 Published SSL Embedding Banks (CPU-Only)

**Zero-GPU CPU replay · 181 synthetic text banks (175 trained + 6 step-zero controls) + 62 Vision banks** · [Script](examples/task_vs_modality.py) · [Core module](analysis/task_vs_modality.py) · [Text runs CSV](reference/task_vs_modality_text_runs.csv) · [Vision runs CSV](reference/task_vs_modality_vision_runs.csv) · [Paired 95% CIs](reference/task_vs_modality_paired.csv) · [Regime correlations](reference/task_vs_modality_correlations.csv) · [Controls & audits CSV](reference/task_vs_modality_controls.csv)

## Question

On the already-published, SHA-256-pinned `fp32` Hugging Face embedding banks (zero GPU hours, zero retraining, zero bank edits), how stable are SSL loss rankings when **downstream task type** (classification vs. retrieval) and **readout geometry** (`raw`, `centered`, `z_std`, 2-view $C_w$ whitening) change within each modality — and how much of the apparent Vision vs. Text difference is explained by task structure and readout geometry rather than modality?

> **Exploratory scope & uncertainty:** All evaluations reuse existing locked test/val splits (`ImageNette` val `3,925`, `Galaxy10` test `1,774`, synthetic text test `1,024`) and report descriptive effect sizes and conditional 95% bootstrap intervals (2,000 resamples; fixed trained seeds, galleries, and fitted maps/transforms) alongside per-seed differences and within-task two-seed rank reliability. Modality remains confounded with architecture, initialization, dataset skew, and label cardinality, so cross-modality comparisons are descriptive rather than causal percentage attributions.

---

## Executive Summary

1. **Major stress-test failure modes replicate across classification and retrieval in both modalities, with concrete regime exceptions (`[Tested]`).**
   - **`LayerNorm` projector sensitivity:** Replacing `BN → LN` severely degrades `SIGReg` and `Shared Gaussianization` while `MMSE-LW` leads under `LN` across headline tasks in both modalities (with `Log-Det SNR` matching or edging it on several warm-text readouts):
     - *Warm Text (`B = 128`, 1-seed):* `MMSE-LW` is near-invariant (`0.00 pp` 5-axis accuracy, `-0.59 pp` MantisV2 extended), whereas `SIGReg` drops `-14.55 pp` accuracy / `-57.81 pp` exact-5 / `-27.10 pp` raw paraphrase `R@1` / `-23.73 pp` MantisV2, and `Shared Gaussianization` drops `-15.31 pp` accuracy / `-51.37 pp` exact-5 / `-31.15 pp` raw paraphrase `R@1` / `-13.18 pp` MantisV2 (on unimodal factor $C_w$ `mAP@10`, `Shared Gaussianization` `LN − BN` is null at `-0.27 pp` `[-0.69, 0.13]`).
     - *Vision (`ImageNette B = 256`, 2-seed):* `MMSE-LW` is **not** invariant under Vision `LN` — it drops `-1.58 pp` `[-2.26, -0.89]` linear, `-3.63 pp` `[-4.14, -3.13]` $C_w$ `mAP@10`, and `-8.70 pp` `[-9.43, -7.96]` crop `R@1` — yet its drop is far smaller than `SIGReg` (`-7.31 / -15.68 / -22.60 pp`) and `Shared Gaussianization` (`-20.12 / -38.52 / -53.50 pp`). `ImageNette LN B=256` ($n = 4$) has $\rho = 1.000$ (`6/0`) between linear classification and class `mAP@10` across all four readouts, and $\rho = 0.800$ (`5/1`) against crop `R@1` (where `CC-PR exact_b1` beats `SIGReg`).
   - **Small-batch singularity (`B = 32`, `LN`):** `MMSE-LW` shrinkage (`+60.82 pp` text factor accuracy / `+96.29 pp` exact-5; `+37.12 pp` vision linear / `+57.03 pp` $C_w$ `mAP@10` / `+60.76 pp` crop `R@1`) and `CC-PR` `exact_b1` vs. `inv_d` (`+59.29 pp` vision linear / `+60.66 pp` $C_w$ `mAP@10`; `+7.62 pp` text `D = 1024` accuracy / `+30.08 pp` exact-5) hold with $\rho = 1.000$ (`15/0`) on Vision `LN B=32` and $\rho = 0.944$–$0.965$ on Text `LN B=32` ($n = 12$) between 5-axis accuracy, MantisV2, and paraphrase retrieval. **Exceptions:** on Text `scratch_singularity_layer_b32`, 5-axis accuracy vs. unimodal factor $C_w$ `mAP@10` drops to $\rho = 0.615$ (`0.333` post-hoc `> 45%` acc, $n = 10$), and on `scratch_ccpr_scaling_layer_b128` ($n = 7$), 5-axis accuracy correlates only moderately with MantisV2 ($\rho = 0.571$) and factor $C_w$ `mAP@10` ($\rho = 0.429$).
   - **`20k` from-scratch `LN` text (`text-scratch-20k-ln`, 36 runs):** `Spherical log-SWD` beats `Spherical log-SIGReg` on **factor classification** too (`74.3%` vs. `61.9%`, `+12.43 pp` `[11.40, 13.39]`; exact-5 `18.5%` vs. `2.4%`), **and still loses badly to both the untrained encoder (`-21.48 pp` accuracy, `-64.60 pp` exact-5) and `TF-IDF` (`-20.51 pp` accuracy, `-62.40 pp` exact-5)**. While `20k SWD` beats step-0 (`+15.58 pp`) and `TF-IDF` (`+34.25 pp`) on **raw** paraphrase `R@1`, **matched 2-view $C_w$ whitening reverses this completely**: step-0 jumps to `90.04%` (`SWD − step-0 = -34.47 pp` `[-37.01, -32.01]`) and `TF-IDF` jumps to `87.84%` (`SWD − TF-IDF = -32.28 pp` `[-35.26, -29.40]`) vs. `20k SWD` `55.57%`. The weakness of `20k` scratch `SWD` is **not** a MantisV2 ridge artifact — 20k steps of 2-view spherical SSL erased linearly decodable factor compositionality (novel exact-5 fell to `6.45%` vs. `82.2%` at step-0).
   - **Spherical exponent flip (`text-spherical-p-flip`):** Switching `p = 0.50` vs. `0.25` flips cleanly on factor classification with zero ridge-grid ambiguity — warm `BN` favors `p = 0.50` (`+0.64 pp` / `+3.22 pp` exact-5 for `SWD`; `+1.15 pp` / `+5.76 pp` for `SIGReg`), while scratch `BN` favors `p = 0.25` (`-13.96 pp` / `-54.64 pp` exact-5 for `SWD`; `-6.50 pp` / `-25.98 pp` for `SIGReg`, both seeds agree in sign, though `SIGReg` scratch shows large seed magnitude spread `-49.22; -2.73 pp`).
2. **Coarse-class vs. fine-grained instance geometry separates `BN` Vision rankings more than classification vs. class retrieval — with a sharp `Galaxy10` reversal (`[Tested]`).**
   - On `ImageNette BN B=256` ($n = 12$ trained arms), **coarse 10-class linear classification and coarse 10-class retrieval (`mAP@10`) agree closely** once mean-offset bias is removed (`raw` $\rho = 0.650$, `centered` $\rho = 0.720$, `z_std` $\rho = 0.762$, $C_w$ $\rho = 0.678$, cross-seed $\rho = 0.576$ against a linear two-seed reliability of `0.550`). `Shared Gaussianization`, `SIGReg`, and `VISReg 1:1:1` lead both tasks.
   - **Fine-grained instance crop-to-crop retrieval completely decouples from coarse 10-class accuracy on `ImageNette BN`** (`last4`: $\rho = 0.084$, cross-seed $\rho = -0.219$; `L12`: $\rho = -0.301$, $\tau_b = -0.229$ `25/40/1`, cross-seed $\rho = -0.306$, despite `0.951` crop two-seed reliability). High-rank **`MMSE-LW`** leads `ImageNette` crop $C_w$ `R@1` at **`80.27%`** (`81.64%` within-class), beating **`SIGReg`** (`66.40%`, **`-13.87 pp`** `[-14.68, -13.09]`) and **`VISReg 1:1:1`** (`63.61%`, **`-16.66 pp`**). *(Methodological caveat below: published `crops.safetensors` stores `train` crops only.)*
   - **Negative/reversal result on `Galaxy10` crops:** That `ImageNette` crop leader does **not** carry over to `Galaxy10 BN` — on `Galaxy10` train-split crops, **spherical losses lead** (`CC-PR 0.01` `76.10%`, `Spherical log-SIGReg` `71.10%`, `Spherical log-SWD` `70.97%`), beating `MMSE-LW` (`65.02%`, `#6/10`; `Sph log-SWD − MMSE-LW = +5.96 pp` `[5.25, 6.68]`) and `Log-Det SNR` (`54.52%`, `#8/10`).
   - **Negative result on Text unimodal factor $C_w$ `mAP@10`:** Unlike classification (`99.96%`), paraphrase `R@1` (`99.27%`), and MantisV2 (`73.2%`), training on the synthetic text benchmark barely moves — and usually lowers — unimodal factor $C_w$ `mAP@10`: untrained controls (`58.3%–58.6%`) outperform warm `MMSE-LW LN` (`56.4%`; only `3/175` trained text banks exceed `58.6%`), and `Warm MMSE-LW LN` vs. untouched pretrained `BERT-base` (`56.0%`) is null (`+0.33 pp` `[-0.28, 0.96]`).
3. **Readout geometry (centering alone!) and regularization grid bounds explain major apparent task discrepancies (`[Tested]`).**
   - Adding a `centered`-only readout arm (`train` mean subtracted, then L2-normalized) shows that **78–87% of each loss's own $C_w$ `mAP@10` whitening gain** on `ImageNette BN` comes from simple **mean offset**, not anisotropic variance: `CC-PR inv_d` jumps `+9.62 pp` of its `+11.09 pp` total (`86.8%`: `65.97% → 75.59%`, vs. `77.06%` $C_w$), `CC-PR 0.01` jumps `+9.71 pp` of `+11.34 pp` (`85.6%`), and `Log-Det SNR` jumps `+5.28 pp` of `+6.80 pp` (`77.7%`: `71.21% → 76.49%`, vs. `78.01%` $C_w$).
   - Expanding the inner-CV Vision linear-probe `C` grid from a matched narrow-grid replay comparator `{0.1, 1.0, 10.0}` to `{1e-4 .. 1e5}` revealed that **all 24/24 trained `ImageNette BN B=256` runs** selected `C = 0.001` or `0.01` (strictly below `0.1`), changing accuracy by `-0.31` to `+2.04 pp` per seed (`+0.22` to `+1.71 pp` arm-mean, median `+1.15 pp`; `infonce-t0p1-s43` drops `-0.31 pp`) and lifting `Galaxy10` `MMSE-LW` (`80.72%`) to tie `VISReg 4:1` (`80.69%`), `Spherical log-SWD` (`80.61%`), and `SIGReg` (`80.55%`).
4. **Within-modality dataset shift (`ImageNette` → `Galaxy10`) breaks healthy `BN` rank agreement more than switching classification → class retrieval (`[Tested]`).**
   - Across the 10 shared `BN B=256` trained arms, `ImageNette` vs. `Galaxy10` class $C_w$ `mAP@10` shows **no detectable positive cross-dataset agreement** ($\rho = -0.236$, LOO `[-0.533, -0.083]`, cross-seed `-0.036`; two-seed reliability `0.721 / 0.624`): `Shared Gaussianization` drops from `#3` on balanced `ImageNette` (`82.47%`, behind `VISReg 1:1:1` `82.90%` and `SIGReg` `82.64%`) to `#10` on 8:1 skewed `Galaxy10` (`53.02%`), while `Log-Det SNR` (`56.80%` micro / `53.75%` macro) and `MMSE-LW` (`56.72%` / `53.49%`) move to the top.

---

## 1. Matched Evaluation Matrix & Hygiene Controls

To compare classification and retrieval without confounding task type with supervised cross-modal alignment or readout scaling, every bank is evaluated on matched cells:

| Task Family | Vision (`last4` 1536d & `L12` 384d, 62 runs) | Text (`layer12` 384/768d + `L4/L8`, 181 banks) | Readouts & Splits |
| :--- | :--- | :--- | :--- |
| **Linear Classification** | 10-class L2 `LogisticRegression` (inner 85/15 `train` CV on `C ∈ 1e-4..1e5`, refit on `train`, eval on `val/test`) | 5-axis multi-output multiclass L2 `LogisticRegression` on `facts` (`trend` 9, `osc` 18, `event` 19, `vol` 4, `bg` 3; `fit` → `val` `C ∈ 1e-4..1e5` → `test`) + cross-style frozen `tech → plain` + `N_fit=250` ceiling check + 3 ordinal Ridge regressions | `z_std` & `l2` preprocessing; zero `val/test` leakage; boundary & `max_iter` logging |
| **Unimodal Label Retrieval** *(zero label-fitted map)* | `eval → train` (primary) & `eval → eval` LOO (sensitivity); micro & macro exact tie-aware `mAP@10`, `Hit@1`, `P@10`, `Hit@10` | `test → fit` (same view, `tech` & `plain`), 5-axis mean exact tie-aware `mAP@10`, `Hit@1`, `P@10`, `Hit@10` (all queries & active-only `!= '-'`) | `raw`, `centered`, `z_std`, 2-view $C_w$ (all fit strictly on `train` / `fit`) |
| **Unimodal Instance Retrieval** *(zero label-fitted map)* | `crops.safetensors` `crop0 ↔ crop1` on disjoint stratified 50/50 `train` split (fit on `train_fit` pooled crops, eval on `train_eval`); full & within-class `R@1`, `R@10`, `MRR` | `test.0 ↔ test.1` (`tech ↔ plain`), symmetrized exact tie-aware `R@1`, `R@10`, `MRR` (cosine & CSLS) | `raw`, `centered`, `z_std`, 2-view $C_w$ (fit on `train_fit` / `fit`) |
| **Cross-Modal Retrieval** *(supervised linear map)* | — | Replayed `Text → MantisV2` (`fit` 2,000, `val` 1,024, `test` 1,024; original & extended Ridge grids; exact match ≤ `1e-3 pp` to `text_sensitivity.csv`) | CSLS & cosine |

### Tie-Handling, Boundary, Convergence & Data-Hygiene Audits (`[Tested]`)
All audit numbers are exported in [`task_vs_modality_controls.csv`](reference/task_vs_modality_controls.csv).

- **Exact tie-aware expectations (`fp64`, `tie_tol=1e-12`):** Multi-positive `AP@10` uses the McSherry & Najork (2008) quadratic closed form, `Hit@10` uses the exact hypergeometric complement $1 - \binom{n-m}{c}/\binom{n}{c}$, and single-positive `MRR` uses $(H_{b+t} - H_b)/t$, with unified chained near-tie grouping across single-positive and multi-positive scorers and ULP-safe snapping (`1e-12`) in rank correlations. All formulas match brute-force enumeration of all $n!$ permutations in [`test_task_vs_modality.py`](tests/test_task_vs_modality.py).
- **Chance & permutation checks (5 seeds, rerunning full `val` `C` selection):**
  - Text `fit`-majority baseline on `test`: **`38.44%`** mean 5-axis accuracy (`9.91%` Macro-F1, `0.00%` exact-5). Joint-row 5-seed permutations landed right on majority: `warm-mmse-lw-ln` `38.46%` (`10.04%` F1), `base-20k-swd` `38.48%` (`10.29%` F1), `initial-scratch_small-42` `38.42%` (`10.02%` F1).
  - Vision exact random-ranking `mAP@10` chance: `ImageNette` `3.63%` micro / `3.64%` macro; `Galaxy10` `4.30%` micro / `3.73%` macro. Five-seed label permutations on `L12`: `Galaxy10` `15.43%` acc / `4.83%` Macro-F1 (majority `14.09%`, seeds `12.3–18.4%`); `ImageNette` `13.10%` acc (majority `9.10%` — 4/5 seeds sat at `9.76%–12.10%`, with 1 noisy inner-CV seed at `20.71%`).
- **Regularization boundary & solver convergence (`C ∈ 1e-4 .. 1e5`, `max_iter=1000`):**
  - Text `layer12` technical `z_std`: `27/905` axis fits (`19/181` banks, predominantly weak/collapsed `20k` `SIGReg` runs) touched a grid boundary (`5` plateaus), and `54/905` hit `max_iter=1000`. Re-running the 4 headline `base-20k` text banks (`SWD` & `SIGReg`, seeds 42/43) at `max_iter=5000` gave `0` hits and shifted 5-axis accuracy by `+0.29 / +0.08 pp` (`SWD`) and `-0.39 / -0.02 pp` (`SIGReg`), slightly widening `SWD − SIGReg` (`+12.43 → +12.82 pp`).
  - Vision wide `C` grid: only `2/62` (`last4`) and `1/62` (`L12`) touched a boundary — exclusively `galaxy10/random-init` and collapsed `ln-b32-ccpr-invd`. Zero healthy trained Vision runs hit a boundary or `max_iter=1000` (only the 4 `random-init` and 2 collapsed `ln-b32` runs hit `max_iter`).
  - Narrow-grid Vision comparator: `last4` on `{0.1, 1.0, 10.0}` is a matched narrow-grid replay comparator using our inner 85/15 CV (not a direct reproduction of `published_results.json`, where `SIGReg` was `91.02%` vs. narrow replay `89.87%` and wide replay `91.03%`). Widening to `1e-4..1e5` selected `C ∈ {0.001, 0.01}` for all 24/24 trained `ImageNette BN` runs.
- **$C_w$ centering sensitivity:** Centering $C_w$ on `core` `train` mean vs. two-crop mean changed `L12` `mAP@10` by median `0.040 pp` (max `0.336 pp`) across all 62 vision banks.
- **`Galaxy10` exact cross-split embedding matches (new data-hygiene finding):** Across all 22 `Galaxy10` banks (including `random-init`), **8 zero-based test rows** (`56, 76, 206, 226, 882, 1109, 1197, 1737`) have bit-identical `L12` embeddings to `train` rows, and **all 8 carry conflicting train/test labels** (`(0,7), (0,7), (1,7), (1,7), (5,1), (6,8), (7,0), (9,5)`). Excluding those 8 test rows shifts every trained arm upward by `+0.19–0.25 pp` linear accuracy and `+0.14–0.19 pp` $C_w$ `mAP@10`; retrieval ordering is unchanged (`Log-Det SNR` `56.99%` > `VISReg 4:1` `56.95%` > `MMSE-LW` `56.89%`) and linear accuracy ties `MMSE-LW` (`80.92%`) with `VISReg 4:1` (`80.92%`).

---

## 2. Text Results: Factor Classification & Unimodal Retrieval vs. MantisV2 Retrieval

### Controls (Synthetic Text Test, `N = 1,024`)

| Control | Mantis Ext R@10 | 5-Axis Acc (`all` / `fam` / `nov`) | 5-Axis F1 | Exact-5 (`all` / `nov`) | Frozen `Tech→Plain` | `N_fit=250` Acc | Ord $R^2$ (`freq` / `ev` / `vol`) | Factor Ret `raw` / $C_w$ mAP@10 | Para `raw` / $C_w$ R@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `majority_fit` | — | `38.4%` / `38.4%` / `38.4%` | `9.9%` | `0.0%` / `0.0%` | — | — | — | — | — |
| `tfidf_ssl_l2` *(native L2)*‡ | `46.8%` | `94.8%` / `95.3%` / `94.3%` | `92.0%` | `80.9%` / `79.3%` | `94.8%` | `87.8%` | `0.98` / `0.71` / `0.59` | `41.0%` / `55.0%` | `20.7%` / **`87.8%`** |
| `tfidf_ssl_zstd` *(scaled)* | — | `94.2%` / `94.7%` / `93.6%` | `91.1%` | `78.3%` / `76.8%` | `93.9%` | `85.4%` | — | — | — |
| `initial-scratch_small` *(2-seed)* | `47.5%` | `95.8%` / `96.1%` / `95.4%` | `93.9%` | `83.1%` / `82.2%` | `95.0%` | `85.5%` | `0.95` / `0.72` / `0.63` | `51.8%` / `58.3%` | `39.4%` / **`90.0%`** |
| `initial-warm_base` *(BERT-base)*† | `44.4%` | `91.7%` / `92.7%` / `90.6%` | `88.9%` | `64.3%` / `60.9%` | `90.0%` | `72.3%` | `0.47` / `0.77` / `0.73` | `44.7%` / `56.0%` | `10.4%` / `40.8%` |
| `random-warm_base` *(2-seed)* | `46.3%` | `96.1%` / `96.2%` / `96.1%` | `94.5%` | `83.7%` / `83.3%` | `95.6%` | `84.2%` | `0.95` / `0.74` / `0.68` | `50.8%` / **`58.6%`** | `32.4%` / `85.1%` |

*†`initial-warm_base-42` and `-43` share identical pretrained backbone weights (`layer4/8/12`) and are counted once. ‡`TF-IDF` MantisV2 `46.8%` is sourced from [`reference/text_lexical.csv`](reference/text_lexical.csv); native L2 `TF-IDF` (`94.8%` / `80.9%` exact-5) outperforms scaled `TF-IDF` (`94.2%` / `78.3%`), and fitting vocab on `ssl+fit` gave virtually identical `94.7%` / `80.6%`.*

### Headline Text Contrasts Across Tasks (Test `all`, 256-Block Paired 95% CIs in pp)

Bolded cells mark contrasts whose 95% CI excludes zero **and** whose individual seeds (when 2 seeds exist) agree in sign. Per-seed differences (`s42; s43`) are reported for all 2-seed contrasts.

| Regime & Contrast | Mantis Ext R@10 | 5-Axis Linear Acc | Exact-5 Match | Unimodal Factor $C_w$ mAP@10 | Paraphrase Raw R@1 | Paraphrase $C_w$ R@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Warm `LN B=128` (1-seed):** `MMSE-LW` vs. `SIGReg` | **`+35.35`** `[31.6, 39.3]` | **`+14.82`** `[13.9, 15.8]` | **`+59.18`** `[56.2, 62.1]` | **`+5.46`** `[4.9, 6.0]` | **`+53.03`** `[50.3, 55.9]` | **`+43.12`** `[40.4, 45.8]` |
| **Warm `LN B=128` (1-seed):** `MMSE-LW` vs. `Shared Gauss` | **`+29.79`** `[26.7, 32.9]` | **`+19.14`** `[18.2, 20.1]` | **`+69.82`** `[67.0, 72.9]` | **`+3.07`** `[2.4, 3.7]` | **`+66.80`** `[63.9, 69.4]` | **`+58.98`** `[56.2, 61.7]` |
| **Warm `LN` vs. `BN` (1-seed):** `MMSE-LW` | `-0.59` `[-2.4, 1.2]` | `0.00` `[0.0, 0.0]` | `0.00` `[0.0, 0.0]` | **`+0.34`** `[0.2, 0.5]` | **`-0.68`** `[-1.3, -0.2]` | `-0.29` `[-0.6, 0.0]` |
| **Warm `LN` vs. `BN` (1-seed):** `SIGReg` | **`-23.73`** `[-27.9, -19.8]` | **`-14.55`** `[-15.5, -13.7]` | **`-57.81`** `[-60.8, -54.8]` | **`-4.92`** `[-5.5, -4.4]` | **`-27.10`** `[-30.4, -23.8]` | **`-37.16`** `[-39.6, -34.7]` |
| **Warm `LN` vs. `BN` (1-seed):** `Shared Gauss` | **`-13.18`** `[-16.1, -10.1]` | **`-15.31`** `[-16.3, -14.3]` | **`-51.37`** `[-55.0, -47.9]` | `-0.27` `[-0.7, 0.1]` | **`-31.15`** `[-34.0, -28.5]` | **`-35.01`** `[-37.8, -32.1]` |
| **Warm `LN B=128` (1-seed):** `MMSE-LW` vs. `TF-IDF` | `+26.46` *(ref)* | **`+5.16`** `[4.3, 6.2]` | **`+18.95`** `[15.8, 22.3]` | **`+1.40`** `[0.9, 1.9]` | **`+77.56`** `[75.2, 79.9]` | **`+11.43`** `[9.8, 13.1]` |
| **Warm `LN B=128` (1-seed):** `MMSE-LW` vs. Pretrained BERT | **`+28.81`** `[25.3, 32.1]` | **`+8.30`** `[7.5, 9.1]` | **`+35.55`** `[32.4, 38.5]` | `+0.33` `[-0.3, 1.0]` | **`+87.89`** `[86.1, 89.6]` | **`+58.50`** `[55.9, 61.3]` |
| **Scratch `LN B=32` (1-seed):** `MMSE-LW` vs. Unshrunk | **`+69.14`** `[65.8, 72.5]` | **`+60.82`** `[59.3, 62.3]` | **`+96.29`** `[95.0, 97.5]` | **`+42.44`** `[41.8, 43.1]` | **`+95.85`** `[94.6, 97.0]` | **`+97.75`** `[97.0, 98.5]` |
| **Scratch `LN B=32` (1-seed):** `MMSE-LW` vs. `Shared Gauss` | **`+69.43`** `[66.2, 72.8]` | **`+60.02`** `[58.7, 61.4]` | **`+96.29`** `[95.0, 97.5]` | **`+40.30`** `[39.5, 41.1]` | **`+95.80`** `[94.6, 96.9]` | **`+97.61`** `[96.8, 98.3]` |
| **Scratch `LN B=32 D=1024` (1-seed):** `CC-PR exact_b1` vs. `inv_d` | **`+16.70`** `[13.5, 19.9]` | **`+7.62`** `[6.7, 8.5]` | **`+30.08`** `[26.7, 33.5]` | **`+4.89`** `[4.4, 5.4]` | **`+63.09`** `[60.3, 66.0]` | **`+43.07`** `[40.3, 45.9]` |
| **20k Scratch `LN` (base, 2-seed):** `Sph log-SWD` vs. `Sph log-SIGReg` | **`+23.44`** `[20.7, 26.2]` *(+27.3; +19.5)* | **`+12.43`** `[11.4, 13.4]` *(+10.4; +14.5)* | **`+16.06`** `[14.2, 18.1]` *(+14.4; +17.8)* | **`+3.05`** `[2.5, 3.6]` *(+1.4; +4.7)* | **`+40.50`** `[38.2, 42.9]` *(+40.8; +40.2)* | **`+41.14`** `[38.7, 43.6]` *(+40.5; +41.8)* |
| **20k Scratch `LN` (base, 2-seed):** `Sph log-SWD` vs. Step-0 | `-1.76` `[-5.2, 1.8]` *(+5.0; -8.5)* | **`-21.48`** `[-22.5, -20.5]` *(-21.9; -21.1)* | **`-64.60`** `[-67.4, -61.7]` *(-66.6; -62.6)* | **`-4.44`** `[-4.8, -4.1]` *(-4.8; -4.0)* | **`+15.58`** `[12.6, 18.6]` *(+16.7; +14.5)* | **`-34.47`** `[-37.0, -32.0]` *(-34.5; -34.5)* |
| **20k Scratch `LN` (base, 2-seed):** `Sph log-SWD` vs. `TF-IDF` | `-1.03` `[-4.6, 2.8]` *(ref)* | **`-20.51`** `[-21.6, -19.5]` *(-20.8; -20.3)* | **`-62.40`** `[-65.6, -59.2]` *(-63.5; -61.3)* | **`-1.15`** `[-1.7, -0.6]` *(-1.3; -1.1)* | **`+34.25`** `[31.3, 37.2]` *(+34.9; +33.6)* | **`-32.27`** `[-35.3, -29.4]` *(-32.3; -32.2)* |
| **Warm `BN` `p`-flip (2-seed):** `Sph log-SWD p=0.50` vs. `0.25` | **`+3.32`** `[1.3, 5.3]` *(+5.3; +1.4)* | **`+0.64`** `[0.4, 0.8]` *(+0.6; +0.6)* | **`+3.22`** `[2.2, 4.3]` *(+3.2; +3.2)* | `+0.83` `[0.7, 1.0]` *(+1.8; -0.1)* | **`+2.78`** `[1.4, 4.2]` *(+3.1; +2.5)* | **`+3.47`** `[2.3, 4.8]` *(+3.7; +3.3)* |
| **Scratch `BN` `p`-flip (2-seed):** `Sph log-SWD p=0.50` vs. `0.25` | `-1.76` `[-3.9, 0.3]` *(-4.3; +0.8)* | **`-13.96`** `[-14.8, -13.1]` *(-15.8; -12.1)* | **`-54.64`** `[-57.6, -51.7]` *(-59.4; -49.9)* | **`-2.14`** `[-2.5, -1.8]` *(-1.1; -3.2)* | **`-29.18`** `[-31.9, -26.4]` *(-34.6; -23.8)* | **`-28.76`** `[-31.4, -26.1]` *(-34.9; -22.6)* |
| **Scratch `BN` `p`-flip (2-seed):** `Sph log-SIGReg p=0.50` vs. `0.25` | `+0.10` `[-1.8, 1.9]` *(-1.5; +1.7)* | **`-6.50`** `[-7.1, -5.9]` *(-12.3; -0.7)* | **`-25.98`** `[-28.1, -23.9]` *(-49.2; -2.7)* | **`-2.96`** `[-3.3, -2.7]` *(-3.8; -2.2)* | **`-12.57`** `[-14.3, -10.9]` *(-20.5; -4.7)* | **`-12.09`** `[-13.7, -10.5]` *(-20.9; -3.3)* |

- **Ceiling check & intermediate layers:** On warm-start `BN`/`LN`, `MMSE-LW` (`99.96%` acc, `99.80%` exact-5, `98.9%` even at `N_fit = 250`, ordinal freq $R^2 = 0.99$) and `Log-Det SNR` (`99.96%`, `99.80%` exact-5) sit near ceiling — yet `N_fit = 250`, exact-5 match, frozen `tech → plain` transfer, and paraphrase `R@1` cleanly separate healthy losses from degraded ones (`SIGReg LN` drops to `40.6%` exact-5 and $R^2 = -0.04$ on ordinal frequency; `Shared Gauss LN` drops to `30.0%` exact-5 and $R^2 = 0.05$). On `scratch-b32-unshrunk-mmse-ln`, `layer4` retains `95.0%` factor accuracy and `layer8` retains `86.0%` before collapsing to `38.4%` (exact majority) at `layer12`.
- **Headline negative findings on Text retrieval:**
  1. **Whitened controls beat `20k` `SWD` on paraphrase `R@1`:** Under 2-view $C_w$ whitening, step-0 `initial-scratch_small` (`90.04%`) and native L2 `TF-IDF` (`87.84%`) crush `20k SWD` (`55.57%`) by `+34.47 pp` and `+32.28 pp` respectively. The `+15.58 pp` / `+34.25 pp` raw paraphrase lead of `20k SWD` was purely a raw-space nuisance-alignment gain that a closed-form linear whitener on the untrained encoder surpasses by `>30 pp`.
  2. **Unimodal factor $C_w$ `mAP@10` favors untrained controls:** Untrained `random-warm_base` (`58.6%`) and `initial-scratch_small` (`58.3%`) exceed warm `MMSE-LW LN` (`56.4%`); only `3/175` trained text banks exceed `58.6%`. Because `mAP@10` on single factor axes mixes 4 orthogonal nuisance factors in cosine space, isotropic high-dimensional untrained representations preserve single-axis nearest neighbors as well as (or better than) multi-view SSL encoders.
- **Same-recipe rank agreement in Text (`trained_all` / post-hoc `> 45%` acc filter):**
  - `public_warm_paramfree_layer_b128` ($n = 5$): 5-Axis Acc vs. Mantis Ext $\rho = 0.872$ (`8/1/1`), vs. Paraphrase Raw `R@1` $\rho = 1.000$ (`9/0/1`), Unimodal Factor $C_w$ vs. Mantis Ext $\rho = 1.000$ (`10/0`).
  - `public_warm_ccpr_floor_ln_b32` ($n = 6$): **$\rho = 1.000$ (`15/0`)** across 5-Axis Acc, Exact-5, Frozen `Tech→Plain`, Factor Retrieval, Paraphrase `R@1`, and Mantis Ext.
  - `scratch_singularity_layer_b32` ($n = 12$, post-hoc `> 45%` $n = 10$): 5-Axis Acc vs. Mantis Ext $\rho = 0.944$ (`0.915`), vs. Paraphrase $C_w$ `R@1` $\rho = 0.965$ (`0.939`), **but vs. Unimodal Factor $C_w$ `mAP@10` only $\rho = 0.615$ (`0.333`)**, and Factor $C_w$ vs. Mantis Ext only $\rho = 0.539$ (`0.212`).
  - `scratch_ccpr_scaling_layer_b128` ($n = 7$): 5-Axis Acc vs. Paraphrase $C_w$ `R@1` $\rho = 0.893$ (`19/2`), **but vs. Mantis Ext $\rho = 0.571$ (`15/6`) and vs. Factor $C_w$ `mAP@10` $\rho = 0.429$ (`14/7`)**.
  - `scratch_20k_ln_b128` ($n = 18$, post-hoc `> 45%` $n = 17$, 2 seeds): 5-Axis Acc vs. Mantis Ext $\rho = 0.946$ (`0.936`; two-seed reliability `0.800 / 0.759`, cross-seed `0.776`), vs. Factor `raw` `mAP@10` $\rho = 0.957$ (`0.949`), vs. Paraphrase `raw` `R@1` $\rho = 0.922$ (`0.907`).
  - `prerelease_warm_batch_b128` ($n = 14$, separated from public warm due to `cosine_zero`/`n_global=2`, 2 seeds): 5-Axis Acc vs. Mantis Ext $\rho = 0.561$ (`66/24/1`, cross-seed `0.509`), Frozen `Tech→Plain` vs. Mantis Ext $\rho = 0.667$ (`70/20/1`, cross-seed `0.585`), 5-Axis Acc vs. Paraphrase $C_w$ `R@1` $\rho = 0.793$ (`76/15/0`, cross-seed `0.803`) — lower against MantisV2 mainly because 11 of 14 arms cluster tightly at `98.8%–99.7%` factor accuracy.

---

## 3. Vision Results: Linear Classification vs. Class Retrieval vs. Instance Crop Retrieval

### 3.1 Balanced From-Scratch Images (`imagenette-400ep`, `BN B=256`, 2-Seed Arm Means)

| Arm (`last4` unless noted) | Wide `C` L2 Acc | `L12` L2 Acc | Class `mAP@10` (`raw` → `cent` → `z_std` → $C_w$) | `L12` $C_w$ `mAP@10` | Crop Full `R@1` (`raw` → $C_w$) | Crop Within-Class $C_w$ `R@1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `shared-gauss` | **91.07%** | 91.02% | **80.86%** → 81.46% → 81.42% → 82.47% | 83.82% | 70.16% → 72.79% | 74.29% |
| `sigreg-l0p02` | **91.03%** | 90.84% | 79.79% → 81.71% → 81.78% → 82.64% | **84.03%** | 63.50% → 66.40% | 68.21% |
| `visreg-111-l0p6` | 90.99% | **91.12%** | 79.52% → **82.03%** → **82.25%** → **82.90%** | 83.90% | 59.12% → 63.61% | 65.37% |
| `sph-log-sigreg` | 89.87% | 89.69% | 79.00% → 79.87% → 79.99% → 80.63% | 82.19% | 72.81% → 74.37% | 75.92% |
| `ccpr-invd` | 89.85% | 89.44% | 65.97% → **75.59%** (`+9.6`) → 76.07% → 77.06% | 78.03% | 71.37% → 72.88% | 74.67% |
| `ang-mmd` | 89.12% | 88.22% | 78.45% → 79.22% → 79.20% → 78.74% | 80.52% | 65.51% → 69.10% | 71.29% |
| `ccpr-0p01` | 89.08% | 88.96% | 64.76% → **74.47%** (`+9.7`) → 75.19% → 76.10% | 77.25% | 72.46% → 76.00% | 77.72% |
| `logdet-snr` | 89.04% | 88.92% | 71.21% → **76.49%** (`+5.3`) → 77.92% → 78.01% | 79.52% | 72.06% → 74.29% | 75.91% |
| `mmse-lw` | 88.88% | 88.41% | 74.59% → 77.70% → 78.46% → 78.08% | 79.45% | **79.11%** → **80.27%** | **81.64%** |
| `sph-log-swd` | 88.74% | 88.41% | 76.73% → 77.83% → 77.90% → 78.83% | 80.36% | 70.56% → 71.49% | 73.36% |
| `visreg-41-l0p6` | 88.69% | 89.12% | 74.84% → 77.36% → 77.36% → 78.34% | 79.45% | 60.40% → 63.16% | 65.55% |
| `infonce-t0p1` | 88.39% | 88.60% | 68.66% → **73.93%** (`+5.3`) → 73.47% → 72.58% | 73.31% | 57.29% → 65.61% | 68.43% |
| *`random-init` (ctrl)* | *51.40%* | *49.13%* | *13.42% → 13.51% → 13.84% → 20.28%* | *19.90%* | *0.61% → 1.32%* | *2.86%* |

- **Key paired contrasts (`ImageNette BN`, 2-seed query 95% CIs):**
  - `SIGReg − MMSE-LW`: Linear **`+2.15 pp`** `[1.53, 2.82]`, Class `raw mAP@10` **`+5.20 pp`** `[4.65, 5.80]`, Class $C_w$ `mAP@10` **`+4.56 pp`** `[3.99, 5.12]`, **Crop $C_w$ `R@1` `-13.87 pp` `[-14.68, -13.09]`** *(seeds `-13.75; -13.99`)*.
  - `SIGReg − CC-PR inv_d`: Linear `+1.19 pp` `[0.57, 1.77]`, Class `raw mAP@10` `+13.83 pp` `[13.15, 14.54]` → narrows to `+5.58 pp` `[5.09, 6.07]` after $C_w$, **Crop $C_w$ `R@1` `-6.48 pp` `[-7.08, -5.89]`**.
  - `Log-Det SNR − MMSE-LW`: Linear `+0.17 pp` `[-0.41, 0.70]`, Class `raw mAP@10` `-3.38 pp` `[-3.83, -2.95]` → closes completely to **`-0.07 pp` `[-0.50, 0.36]`** after $C_w$, while `MMSE-LW` leads Crop $C_w$ `R@1` by `+5.98 pp` `[5.43, 6.58]`.

### 3.2 Long-Tail Imbalanced Images (`galaxy10-400ep`, `BN B=256`, 8:1 Skew, 2-Seed Means)

| Arm (`last4` unless noted) | Wide `C` L2 Acc / Macro-F1 | Class `mAP@10` (`raw` → `z_std` → $C_w$) | Macro `mAP@10` (`raw` → $C_w$) | `L12` $C_w$ `mAP@10` | Crop Full `R@1` (`raw` → $C_w$, `N=7981`) | Crop `N=4735` $C_w$ `R@1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mmse-lw` | **80.72%** / 78.82% | **55.86%** → **57.25%** → 56.72% | **52.54%** → 53.49% | 56.95% | 52.87% → 65.02% | 67.23% |
| `visreg-41-l0p6` | 80.69% / 78.54% | 53.93% → 55.86% → 56.78% | 50.25% → 53.39% | 57.12% | 49.93% → 65.55% | 67.93% |
| `sph-log-swd` | 80.61% / 78.96% | 53.73% → 54.64% → 55.11% | 50.47% → 51.98% | 55.09% | 71.25% → 70.97% | 73.18% |
| `sigreg-l0p02` | 80.55% / 78.59% | 53.69% → 55.89% → 56.64% | 50.20% → 53.32% | 56.50% | 58.68% → 60.14% | 62.85% |
| `sph-log-sigreg` | 80.41% / **79.05%** | 54.67% → 55.82% → 55.96% | 51.30% → 52.84% | 56.00% | 70.45% → 71.10% | 73.24% |
| `visreg-111-l0p6` | 80.13% / 78.05% | 51.92% → 54.41% → 55.09% | 48.31% → 51.80% | 54.97% | 45.79% → 51.12% | 54.40% |
| `ccpr-0p01` | 79.93% / 77.53% | 54.19% → 55.21% → 55.71% | 51.16% → 52.83% | 55.83% | **76.06%** → **76.10%** | **77.75%** |
| `logdet-snr` | 79.74% / 77.56% | 54.56% → 56.66% → **56.80%** | 51.27% → **53.75%** | **57.22%** | 40.08% → 54.52% | 57.18% |
| `ccpr-invd` | 79.42% / 77.53% | 52.89% → 53.75% → 54.86% | 49.53% → 51.82% | 54.92% | 69.38% → 69.29% | 71.26% |
| `shared-gauss` | 79.11% / 76.54% | 50.79% → 52.25% → 53.02% | 47.26% → 49.71% | 52.92% | 34.46% → 44.20% | 47.49% |
| *`random-init` (ctrl)* | *46.20% / 41.16%* | *12.64% → 13.51% → 16.16%* | *10.90% → 15.14%* | *15.79%* | *0.21% → 0.37%* | *0.48%* |

- On `Galaxy10`, all 10 trained arms sit within `1.6 pp` linear accuracy (two-seed reliability `-0.180` for `last4` accuracy, `0.552` for Macro-F1), whereas class `mAP@10` separates them reliably (two-seed reliability `0.624` $C_w$, `0.806` `eval→eval` $C_w$): **`MMSE-LW`** beats `Spherical log-SWD` on both micro (`+1.62 pp` `[0.97, 2.26]`, seeds `+1.88; +1.35`) and macro (`+1.51 pp` `[0.71, 2.24]`, seeds `+1.86; +1.17`) $C_w$ `mAP@10`, while `Spherical log-SWD` beats `Shared Gaussianization` across every task (`+2.42 pp` Macro-F1, `+2.27 pp` macro $C_w$ `mAP@10`, `+26.77 pp` crop `R@1`).
- **Crop-retrieval reversal vs. `ImageNette`:** On `Galaxy10` crops, spherical losses (`CC-PR 0.01` `76.10%`, `Spherical log-SIGReg` `71.10%`, `Spherical log-SWD` `70.97%`, `CC-PR inv_d` `69.29%`) clearly beat `MMSE-LW` (`65.02%`, `#6/10`; `Sph log-SWD − MMSE-LW = +5.96 pp` `[5.25, 6.68]`, seeds `+7.32; +4.59`) and `Log-Det SNR` (`54.52%`, `#8/10`; `Log-Det SNR − SIGReg = -5.63 pp` `[-6.42, -4.80]`), reversing the `ImageNette` crop lead of `MMSE-LW`.

### 3.3 Vision `LayerNorm` & Small-Batch Stress Tests (`imagenette-ln-and-small-batch`)

| Regime & Arm | Wide `C` L2 Acc | Class `mAP@10` (`raw` → `z_std` → $C_w$) | Crop Full $C_w$ `R@1` | Crop Within-Class $C_w$ `R@1` |
| :--- | :---: | :---: | :---: | :---: |
| **`LN B=256` (2-seed):** `MMSE-LW` | **87.30%** | **72.75%** → **73.66%** → **74.45%** | **71.58%** | **73.90%** |
| **`LN B=256` (2-seed):** `SIGReg` | 83.72% | 66.53% → 68.51% → 66.97% | 43.80% | 48.50% |
| **`LN B=256` (2-seed):** `CC-PR exact_b1` | 82.08% | 60.66% → 62.07% → 61.60% | 51.71% | 56.13% |
| **`LN B=256` (2-seed):** `Shared Gauss` | 70.96% | 42.32% → 44.15% → 43.95% | 19.30% | 26.54% |
| **`LN B=32` (`s42`):** `MMSE-LW` | **87.80%** | **76.10%** → **75.99%** → **76.18%** | **61.88%** | **65.07%** |
| **`LN B=32` (`s42`):** `CC-PR exact_b1` | 84.20% | 65.06% → 66.53% → 66.91% | 49.94% | 54.64% |
| **`LN B=32` (`s42`):** `SIGReg` | 80.43% | 58.03% → 64.08% → 61.79% | 26.45% | 32.21% |
| **`LN B=32` (`s42`):** `Shared Gauss` | 59.90% | 28.07% → 30.14% → 31.86% | 11.47% | 17.95% |
| **`LN B=32` (`s42`):** `Unshrunk MMSE` | 50.68% | 12.56% → 13.03% → 19.15% | 1.12% | 2.59% |
| **`LN B=32` (`s42`):** `CC-PR inv_d` | 24.92% | 5.70% → 5.67% → 6.25% | 0.08% | 0.43% |

- **Direct `LN − BN` paired contrasts on `ImageNette B=256` (2-seed query 95% CIs, all seeds agree in sign):**
  - `MMSE-LW`: Linear **`-1.58 pp`** `[-2.26, -0.89]` *(-2.04; -1.12)*, Class $C_w$ `mAP@10` **`-3.63 pp`** `[-4.14, -3.13]` *(-3.70; -3.57)*, Crop $C_w$ `R@1` **`-8.70 pp`** `[-9.43, -7.96]` *(-8.56; -8.83)*.
  - `SIGReg`: Linear **`-7.31 pp`** `[-8.19, -6.41]` *(-7.87; -6.75)*, Class $C_w$ `mAP@10` **`-15.68 pp`** `[-16.48, -14.87]` *(-16.07; -15.28)*, Crop $C_w$ `R@1` **`-22.60 pp`** `[-23.66, -21.52]` *(-22.80; -22.41)*.
  - `Shared Gauss`: Linear **`-20.12 pp`** `[-21.31, -18.90]` *(-20.00; -20.23)*, Class $C_w$ `mAP@10` **`-38.52 pp`** `[-39.53, -37.53]` *(-38.22; -38.83)*, Crop $C_w$ `R@1` **`-53.50 pp`** `[-54.68, -52.27]` *(-53.40; -53.59)*.
  - `CC-PR exact_b1 (LN)` vs. `inv_d (BN)`: Linear **`-7.77 pp`** `[-8.71, -6.84]`, Class $C_w$ `mAP@10` **`-15.46 pp`** `[-16.23, -14.71]`, Crop $C_w$ `R@1` **`-21.18 pp`** `[-22.22, -20.14]`.
- Within `LN B=256`, `MMSE-LW` leads `SIGReg` by `+3.58 pp` Linear, `+7.49 pp` `[6.89, 8.05]` $C_w$ `mAP@10`, and **`+27.78 pp` `[26.78, 28.82]`** Crop $C_w$ `R@1`; `CC-PR exact_b1` beats `SIGReg` on crops (`51.71%` vs. `43.80%`, making linear vs. crop $\rho = 0.800$, `5/1`). `LN B=32` has zero rank inversions across all six arms and all tasks (`15/0` pairs).

---

## 4. Cross-Task & Cross-Dataset Rank Agreement Summary (Trained Arms Only)

Controls (`random-init`, step-0, `TF-IDF`) are excluded from all correlations below so low outliers cannot inflate agreement. Correlations are computed on unrounded `float64` seed means with ULP-safe tie snapping (`1e-12`). Post-hoc non-collapsed filters (`> 55%` linear accuracy on Vision, `> 45%` 5-axis accuracy on Text) are reported alongside `trained_all` wherever they exclude any arm.

| Regime | Comparison (Task A vs. Task B) | $n$ | Spearman $\rho$ `[LOO min, max]` | Kendall $\tau_b$ (`C/D/T`) | Two-Seed Reliability `(A, B)` | Cross-Seed $\rho$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Vision `ImageNette BN B=256` | `last4` Linear Acc vs. Class `raw` `mAP@10` | 12 | `0.650` `[0.545, 0.782]` | `0.515` (`50/16/0`) | `0.550, 0.867` | `0.509` |
| Vision `ImageNette BN B=256` | `last4` Linear Acc vs. Class `z_std` `mAP@10` | 12 | **`0.762`** `[0.691, 0.864]` | **`0.606`** (`53/13/0`) | `0.550, 0.797` | **`0.576`** |
| Vision `ImageNette BN B=256` | `last4` Linear Acc vs. Class $C_w$ `mAP@10` | 12 | `0.678` `[0.582, 0.755]` | `0.455` (`48/18/0`) | `0.550, 0.790` | `0.569` |
| Vision `ImageNette BN B=256` | `last4` Linear Acc vs. **Crop $C_w$ `R@1`** | 12 | **`0.084`** `[-0.173, 0.255]` | **`0.030`** (`34/32/0`) | `0.550, 0.951` | **`-0.219`** |
| Vision `ImageNette BN B=256` | `L12` Linear Acc vs. **Crop $C_w$ `R@1`** | 12 | **`-0.301`** `[-0.428, -0.091]` | **`-0.229`** (`25/40/1`) | `0.417, 0.951` | **`-0.306`** |
| Vision `Galaxy10 BN B=256` | `last4` Linear Acc vs. Class `z_std` `mAP@10` | 10 | `0.624` `[0.483, 0.833]` | `0.511` (`34/11/0`) | `-0.180, 0.515` | `-0.068` |
| Vision `Galaxy10 BN B=256` | `last4` Macro-F1 vs. Class `raw` Macro `mAP@10` | 10 | `0.552` `[0.383, 0.717]` | `0.422` (`32/13/0`) | `0.552, 0.636` | `0.346` |
| Vision `Galaxy10 BN B=256` | `last4` Linear Acc vs. **Crop $C_w$ `R@1`** | 10 | `0.261` `[-0.017, 0.417]` | `0.156` (`26/19/0`) | `-0.180, 0.794` | `-0.043` |
| Vision `ImageNette LN B=256` | `last4` Linear Acc vs. Class $C_w$ `mAP@10` | 4 | **`1.000`** `[1.000, 1.000]` | **`1.000`** (`6/0/0`) | `1.000, 1.000` | **`1.000`** |
| Vision `ImageNette LN B=256` | `last4` Linear Acc vs. Crop $C_w$ `R@1` | 4 | `0.800` `[0.500, 1.000]` | `0.667` (`5/1/0`) | `1.000, 1.000` | `0.800` |
| Vision `ImageNette LN B=32` | `last4` Linear Acc vs. Class $C_w$ & Crop `R@1` *(post-hoc `>55%`)* | 6 *(4)* | **`1.000`** *(`1.000`)* | **`1.000`** (`15/0/0`) | *(1 seed)* | — |
| Vision **Cross-Dataset Baseline** | `ImageNette` vs. `Galaxy10` (`last4` $C_w$ `mAP@10`) | 10 | `-0.236` `[-0.533, -0.083]` | `-0.200` (`18/27/0`) | `0.721, 0.624` | `-0.036` |
| Text `Warm Paramfree LN B=128` | 5-Axis Acc vs. Mantis Ext / Para Raw `R@1` | 5 | `0.872` / **`1.000`** | `0.738` / `1.000` | *(1 seed)* | — |
| Text `Warm CC-PR Floor LN B=32` | 5-Axis Acc vs. Mantis Ext / Factor / Para `R@1` | 6 | **`1.000`** `[1.000, 1.000]` | **`1.000`** (`15/0/0`) | *(1 seed)* | — |
| Text `Scratch Singularity LN B=32` | 5-Axis Acc vs. Mantis Ext *(post-hoc `>45%`)* | 12 *(10)* | **`0.944`** *(`0.915`)* `[0.927, 0.955]` | `0.788` *(`0.733`)* | *(1 seed)* | — |
| Text `Scratch Singularity LN B=32` | 5-Axis Acc vs. **Factor $C_w$ `mAP@10`** *(post-hoc `>45%`)* | 12 *(10)* | **`0.615`** *(`0.333`)* `[0.500, 0.836]` | `0.485` *(`0.244`)* | *(1 seed)* | — |
| Text `Scratch CC-PR Scaling LN B=128` | 5-Axis Acc vs. Mantis Ext / **Factor $C_w$ `mAP@10`** | 7 | `0.571` / `0.429` | `0.429` / `0.333` | *(1 seed)* | — |
| Text `Scratch 20k LN` | 5-Axis Acc vs. Mantis Ext *(post-hoc `>45%`)* | 18 *(17)* | **`0.946`** *(`0.936`)* `[0.936, 0.964]` | `0.839` *(`0.819`)* | `0.800, 0.759` | **`0.776`** |
| Text `Pre-Release Warm BN B=128` | Frozen `Tech→Plain` vs. Mantis Ext | 14 | `0.667` `[0.593, 0.861]` | `0.553` (`70/20/1`) | `0.978, 0.857` | `0.585` |
| Text `Pre-Release Warm BN B=128` | 5-Axis Acc vs. Paraphrase $C_w$ `R@1` | 14 | `0.793` `[0.742, 0.940]` | `0.670` (`76/15/0`) | `0.920, 0.982` | **`0.803`** |

---

## 5. Limitations & Methodological Caveats

1. **Train-only published vision crops:** `crops.safetensors` in `langotime/stable-ssl-losses-embeddings` stores `train/two_crop_cls_l{09..12}_post_ln` only (no `val`/`test` two-crop tensors). Our stratified 50/50 `train_fit`/`train_eval` split prevents transform leakage (`z_std`/$C_w$ are strictly out-of-sample), but the encoder weights saw these training images during SSL pretraining, and crop-to-crop retrieval directly mirrors the SSL invariance objective. Treat crop-to-crop retrieval as a fine-grained intra-class geometry diagnostic, separate from held-out semantic benchmarks.
2. **Eval-to-train near-duplicates & `Galaxy10` label conflicts:** Maximum `eval → train` `L12` cosine similarity spanned `0.979–1.000` (`p99` `0.942–1.000`) across Vision banks, and `Galaxy10` contains 8 exact `test`/`train` duplicate images with conflicting labels (Section 1; exclusion shifts trained arms uniformly by `+0.14–0.25 pp` without changing retrieval order). Held-out `eval → eval` LOO `mAP@10` yielded consistent rankings (`ImageNette BN`: $\rho = 0.755$ with linear accuracy vs. `0.678` for `eval → train`).
3. **Single-seed stress tests & narrow `Galaxy10` linear range:** `ImageNette LN B=32`, `text-paramfree-sweep`, `text-ccpr-floor`, `text-ccpr-width-batch-scaling`, and `text-scratch-b32-singularity` have 1 seed (`s42`), so their intervals reflect query/block sampling uncertainty only. On `Galaxy10 BN`, linear accuracy sits inside a `1.6 pp` band below single-arm seed variance (`two-seed reliability = -0.180`), making class `mAP@10` and Macro-F1 more reliable discriminators.
4. **Confounded modality comparison:** Vision (`ViT-S/8`, 10-class natural/astronomical images) and Text (`BERT-base`/`BERT-small`, 5-factor synthetic captions with 99% 8-gram overlap) differ in architecture, initialization, corpus size, and label structure. Results characterize **within-modality task/readout stability** and cross-regime consistency, not a causal variance decomposition of modality.

---

## 6. Reproduction

```bash
pip install --group analysis --group dev  # zero PyTorch, zero pandas, zero pyarrow
python -m benchmarks.examples.task_vs_modality --stage all --workers 6
python -m pytest -q benchmarks/tests/test_task_vs_modality.py
```
