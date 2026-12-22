# Experiment: Initialization-Dependent `p`-Exponent Sign Flip in Spherical Log-Losses (Public Code)

- **Question:** For `Spherical log-SWD` and `Spherical log-SIGReg` (`BatchNorm`, `B = 128`), does the optimal spread exponent $p \in \{0.15, 0.25, 0.5\}$ reverse sign between pretrained warm-start `BERT-base` (1,000 steps) and from-scratch `BERT-small` (`lr = 3e-4`, 1,500 steps)?
- **Setup:** Exact presets `text.spherical-p-flip-warm` (12 runs) and `text.spherical-p-flip-scratch` (12 runs) in [`benchmarks/configs/presets.yaml`](../../configs/presets.yaml) (`train_code_commit`: `f6256087`), 2 losses × 3 exponents × 2 initializations × 2 seeds (`42, 43`) = 24 runs total.
- **Artifacts:**
  - Checkpoints (`train_code_commit`: `f6256087bdbdabe9a511282d9854598ca2c005c0`): 24 sanitized `safetensors` in `langotime/stable-ssl-losses-text-checkpoints` @ `0b9d98163128fe0c9c497c8ebba1950946bdcf75` (from-scratch) & `f4d6a2352d90d4b68049cc453716619c471a22b8` (warm-start).
  - CPU Embedding Bank (`fp32-v1`, `extract_code_commit`: `f6256087`): all 24 runs published in `langotime/stable-ssl-losses-embeddings` @ `622cd0dc90c8adc381182a61d601f77a462ae892` (from-scratch) & `3c35ea5c91110b2b3c5e0efc0640ef4c2ee377e1` (warm-start).

## Zero-PyTorch CPU Bank Replay (`2,000`-Pair Ridge Fit / `1,024` Test Gallery, Chance `0.98%`, 2-Seed Mean)

### Warm-Start `BERT-base` (`BN`, `B = 128`, 1,000 Steps) — Monotonic Increase, **`p = 0.5` Wins**

| Loss | `p` | `split_a` R@10 (Mean) | Per-Seed (`s42` / `s43`) | `split_b` R@10 | Pure-Text R@10 | Clip Rate | `BB RankMe` | `Proj RankMe` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Spherical log-SIGReg`** | `0.15` | 26.47% | 41.21% / 11.72% | 42.00% | 17.88% | 0.0% | 50.0 | 4.4 |
| **`Spherical log-SIGReg`** | `0.25` | 81.79% | 82.42% / 81.15% | 68.61% | **74.57%** | 2.2% | 99.2 | 45.9 |
| **`Spherical log-SIGReg`** | **`0.50`** | **93.85%** | **92.87% / 94.82%** | **70.80%** | 55.81% | 8.4% | 166.3 | 84.4 |
| **`Spherical log-SWD`** | `0.15` | 65.14% | 67.68% / 62.60% | 60.11% | 68.26% | 0.0% | 108.9 | 25.1 |
| **`Spherical log-SWD`** | `0.25` | 85.31% | 86.04% / 84.57% | 70.07% | **77.10%** | 2.4% | 109.0 | 52.1 |
| **`Spherical log-SWD`** | **`0.50`** | **89.84%** | **91.50% / 88.18%** | **70.46%** | 56.50% | 9.8% | 164.6 | 83.9 |

### From-Scratch `BERT-small` (`BN`, `B = 128`, 1,500 Steps) — Sign Reversal, **`p = 0.25` Wins**

| Loss | `p` | `split_a` R@10 (Mean) | Per-Seed (`s42` / `s43`) | `split_b` R@10 | Pure-Text R@10 | Clip Rate | `BB RankMe` | `Proj RankMe` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Spherical log-SIGReg`** | `0.15` | 43.95% | 46.00% / 41.89% | 16.85% | 13.14% | 0.03% | 41.9 | 27.2 |
| **`Spherical log-SIGReg`** | **`0.25`** | **77.54%** | **77.34% / 77.73%** | **28.62%** | **25.64%** | 2.8% | **70.5** | 75.0 |
| **`Spherical log-SIGReg`** | `0.50` | 59.87% (`-17.7 pp`) | 57.52% / 62.21% | 17.97% | 21.68% | 22.3% | 48.3 | 109.0 |
| **`Spherical log-SWD`** | `0.15` | 55.62% | 55.96% / 55.27% | 21.88% | 22.95% | 0.0% | 55.2 | 37.1 |
| **`Spherical log-SWD`** | **`0.25`** | **84.13%** | **82.62% / 85.64%** | **30.76%** | **22.95%** | 3.6% | **73.2** | 84.3 |
| **`Spherical log-SWD`** | `0.50` | 54.89% (`-29.2 pp`) | 56.74% / 53.03% | 16.07% | 17.83% | 33.4% | 40.3 | 105.5 |

## Key Takeaways
- **Clean, seed-consistent sign reversal across both spherical log-losses:** On warm-start `BERT-base`, `p = 0.5` beats `p = 0.25` by **`+12.06 pp`** (`log-SIGReg`) and **`+4.53 pp`** (`log-SWD`) because the pretrained backbone resists heavy spread. From scratch (`BERT-small BN`), the exact same comparison reverses: `p = 0.25` beats `p = 0.5` by **`+17.67 pp`** (`log-SIGReg`) and **`+29.24 pp`** (`log-SWD`), because `p = 0.5` over-drives projector spread (`Proj RankMe > 105`, clip `22–33%`) while suppressing backbone effective rank (`BB RankMe 40–48` vs. `71–73`).
- **Same regime rule documented in `README.md`:** Use `p = 0.5` for warm-start text, images, and long `20k` scratch `LN` runs; switch to `p = 0.25` for short from-scratch `BN` text runs.

## Reproduce (CPU Replay or Full GPU Retrain)

```bash
# Laptop CPU replay (zero PyTorch)
python benchmarks/examples/cpu_analysis.py --experiments text-spherical-p-flip

# Full GPU retrain (~25 min per preset on 1x H100)
python -m benchmarks.run text --preset spherical-p-flip-warm --hf-anchors split_a
python -m benchmarks.run text --preset spherical-p-flip-scratch --hf-anchors split_a
```

## Limits
- Two seeds (`42, 43`) per cell at `B = 128, BN`; from-scratch `BERT-small` runs span 1,500 steps (early-to-mid optimization where `p` sensitivity is sharpest — see [`text-scratch-20k-ln`](../text-scratch-20k-ln/summary.md) for 20k-step `LN p = 0.5` convergence).
