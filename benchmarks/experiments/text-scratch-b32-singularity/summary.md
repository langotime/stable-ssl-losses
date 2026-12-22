# Experiment: From-Scratch Small-Batch Singularity, `CC-PR` Floors, `Angular Log-MMD`, & `InfoNCE` (Public Code)

- **Question:** With properly tuned from-scratch `BERT-small` optimization (`lr = 3e-4, warmup = 10%, wd = 0.05`), how do all major loss families behave at the small-batch covariance singularity (`B = 32, V = 8, D = 256`, where $B \cdot V - 1 = 255 < D$), how do `Angular Log-MMD` vs. 5-image `Wristband` behave from scratch across `BN`/`LN`, and how does contrastive `InfoNCE` ($\tau = 0.1$) compare across warm-start and from-scratch?
- **Setup:** Exact preset `text.scratch-b32-singularity` in [`benchmarks/configs/presets.yaml`](../../configs/presets.yaml) (`train_code_commit`: `f6256087`), 19 runs (`seed = 42`): 11 from-scratch `LN B = 32` runs (2,000 steps), 4 from-scratch `B = 128` `Angular Log-MMD` vs. `Wristband` runs (1,500 steps), and 4 `InfoNCE` baselines (completing 10/10 loss coverage in the CPU Embedding Bank). Supersedes the 16 retracted `lr = 1e-3` `scratch-*` runs in `text-paramfree-sweep`, `text-ccpr-floor`, and `text-angular-mmd-vs-wristband`.
- **Artifacts:**
  - Checkpoints (`train_code_commit`: `f6256087bdbdabe9a511282d9854598ca2c005c0`): 19 sanitized `safetensors` in `langotime/stable-ssl-losses-text-checkpoints` @ `9e56e07c60bbc8039929ca83f2e9c86260223180`.
  - CPU Embedding Bank (`fp32-v1`, `extract_code_commit`: `f6256087`): all 19 runs published in `langotime/stable-ssl-losses-embeddings` @ `5572d76d0f40ecf59aa557dd726dbe20c39e22e0`.

## Zero-PyTorch CPU Bank Replay (`2,000`-Pair Ridge Fit / `1,024` Test Gallery, Chance `0.98%`)

### 1. Small-Batch Covariance Singularity (`BERT-small`, `LN`, `B = 32, V = 8, D = 256`, 2,000 Steps)

| Loss / Variant | `split_a` R@10 | `split_b` R@10 | Pure-Text R@10 | Clip Rate | `BB RankMe` | `Proj RankMe` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Log-Det SNR`** | **90.62%** | 29.20% | 26.27% | **0.0%** | 67.6 | 175.6 |
| **`MMSE-LW` (`shrink=True`)** | **90.23%** | 29.79% | **27.83%** | **0.0%** | 66.5 | 184.3 |
| **`Unshrunk MMSE` (`shrink=False`)** | **0.98%** (`-89.3 pp`) | **0.98%** | 2.34% | 0.05% | **1.0** | **1.0** |
| `InfoNCE (τ=0.1)` | 43.36% | 15.92% | 22.27% | 90.8% | 51.1 | 18.0 |
| `SIGReg (hist λ=0.5)` | 29.10% | 13.38% | 9.67% | **100.0%** | 38.8 | 27.8 |
| `Shared Gaussianization` | **0.98%** *(collapse)* | **1.27%** | 1.86% | 13.4% | **2.7** | **1.5** |

### 2. `CC-PR` Floor Sweep From Scratch (`BERT-small`, `LN`, `B = 32, D = 256`, 2,000 Steps)

| Floor Mode | `split_a` R@10 | `split_b` R@10 | Pure-Text R@10 | Clip Rate | `BB RankMe` | `Proj RankMe` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.01` | **93.07%** | 31.15% | 21.19% | 89.8% | 98.5 | 190.2 |
| `inv_sqrt_bd` (`0.0110`) | **91.50%** | 32.03% | 21.68% | 81.9% | 96.4 | 187.7 |
| `const_tan_bd` (`0.0182`) | **90.92%** | 32.03% | **26.95%** | 53.8% | 94.5 | 171.7 |
| `inv_min_bd` (`0.03125`) | 85.55% | 31.15% | 26.07% | **32.0%** | 87.0 | 149.4 |
| `exact_b1` (`0.0323`, shipped default) | 84.18% | **32.13%** | 25.78% | **31.5%** | 85.3 | 146.6 |
| `inv_d` (`0.0039`) | 81.84% | 31.45% | 15.53% | **100.0%** | 107.8 | 190.5 |

### 3. `Angular Log-MMD` vs. 5-Image `Wristband` & `InfoNCE` Baselines (`B = 128`)

| Run | Mode / Norm | `split_a` R@10 | `split_b` R@10 | Pure-Text R@10 | Clip Rate | `BB RankMe` | `Proj RankMe` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`warm-b128-infonce-bn-s42`** | Warm `BN` | **92.68%** | **69.34%** | **77.54%** | 33.3% | 90.7 | 32.0 |
| `warm-b128-infonce-ln-s42` | Warm `LN` | 77.34% (`-15.3 pp`) | 66.21% | 70.12% | 42.0% | 142.1 | 21.8 |
| **`scratch-b128-ang-mmd-bn-s42`** | Scratch `BN` | **86.82%** | 28.71% | 25.98% | **13.3%** | 67.7 | 149.3 |
| `scratch-b128-infonce-bn-s42` | Scratch `BN` | **83.59%** | **32.71%** | **28.71%** | 19.1% | 69.9 | 45.6 |
| `scratch-b128-ang-mmd-ln-s42` | Scratch `LN` | 55.57% (`-31.3 pp`) | 21.48% | 19.63% | **100.0%** | 68.5 | 69.1 |
| `scratch-b128-wristband-bn-s42` | Scratch `BN` | **5.86%** (`-81.0 pp`) | 4.10% | 3.12% | 98.2% | **3.2** | **6.2** |
| `scratch-b128-wristband-ln-s42` | Scratch `LN` | **0.68%** *(collapse)* | **0.98%** | 3.22% | 52.4% | **1.6** | **1.1** |

## Key Takeaways
- **Exact `-89.3 pp` small-batch singularity proof:** At $B = 32, V = 8, D = 256$ ($B \cdot V - 1 = 255 < D$), `Unshrunk MMSE` suffers exact rank-1 collapse (`0.98%`, `RankMe = 1.0`), whereas object-clustered Ledoit–Wolf shrinkage in `MMSE-LW` (`90.23%`) and `Log-Det SNR` (`90.62%`) converges cleanly with **`0.0%` gradient clipping**.
- **Contrastive `InfoNCE` works strongly with `BN` (`92.68%` warm / `83.59%` scratch) but drops sharply under `LN` (`-15.3 pp` warm) and small-batch `LN B = 32` (`43.36%`, `90.8%` clip)**, with low projector effective rank (`18–46`) relative to covariance-SNR losses (`175–184`).
- **From-scratch `Angular Log-MMD` (`86.82%` `BN`) cleanly beats our 5-image `Wristband` re-implementation (`5.86%` `BN` / `0.68%` `LN`)** while confirming `Angular Log-MMD`'s `-31.3 pp` `LN` penalty.

## Reproduce (CPU Replay or Full GPU Retrain)

```bash
# Laptop CPU replay (zero PyTorch)
python benchmarks/examples/cpu_analysis.py --experiments text-scratch-b32-singularity

# Full GPU retrain (~30 min on 1x H100)
python -m benchmarks.run text --preset scratch-b32-singularity --hf-anchors split_a
```

## Limits
- Single seed (`42`) per arm; `FullWristbandRefLoss` is our 5-image truncated-kernel re-implementation (`docs/losses/angular-log-mmd.md`) and does not refute the original paper's own recipe.
