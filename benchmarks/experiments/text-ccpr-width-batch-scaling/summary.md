# Experiment: `CC-PR` Width (`D`), Batch Size (`B`), Normalization, and Floor Scaling (Public Code)

- **Question:** On from-scratch `BERT-small` (`lr = 3e-4, warmup = 10%, wd = 0.05`, 1,500 steps), how does `CC-PR` behave as projector width scales up (`D ∈ {64, 256, 1024}`) across batch sizes (`B ∈ {32, 128, 512}`), `LayerNorm` vs. `BatchNorm`, and floor choices (`1/D` vs. `0.01` vs. analytical `exact_b1 = 1/(B-1)`)?
- **Setup:** Exact preset `text.ccpr-width-batch-scaling` in [`benchmarks/configs/presets.yaml`](../../configs/presets.yaml) (`train_code_commit`: `f6256087`), 16 runs (`seed = 42`), `langotime/stable-ssl-losses-text` corpus (`V = 8` views).
- **Artifacts:**
  - Checkpoints (`train_code_commit`: `f6256087bdbdabe9a511282d9854598ca2c005c0`): 16 sanitized `safetensors` in `langotime/stable-ssl-losses-text-checkpoints` @ `514e2e4423b4f2a38289bbaf5618149dc19f2df6`.
  - CPU Embedding Bank (`fp32-v1`, `extract_code_commit`: `f6256087`): all 16 runs published in `langotime/stable-ssl-losses-embeddings` @ `3fa4c9ab5d9b895dfc8d4922ef7e2f4f0f77c39e`.

## Zero-PyTorch CPU Bank Replay (`2,000`-Pair Ridge Fit / `1,024` Test Gallery, Chance `0.98%`)

### 1. Extreme `D / B` Ratio (`D = 1024`, `LayerNorm`)

| Batch Size (`D/B`) | Floor Mode | `split_a` R@10 | Delta vs. `1/D` | `split_b` R@10 | Pure-Text R@10 | Clip Rate | `BB RankMe` | `Proj RankMe` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B = 32` (`D/B = 32`) | **`exact_b1`** (`1/31`) | **93.85%** | **`+59.87 pp`** | **32.91%** | **23.34%** | **43.3%** | 90.4 | 289.6 |
| `B = 32` (`D/B = 32`) | `0.01` | 88.57% | `+54.59 pp` | 30.47% | 15.04% | 91.9% | 107.3 | 423.4 |
| `B = 32` (`D/B = 32`) | `inv_d` (`1/1024`) | **33.98%** | `0.00 pp` | 30.08% | 8.89% | **100.0%** | 121.3 | 420.6 |
| `B = 128` (`D/B = 8`) | **`exact_b1`** (`1/127`) | **91.50%** | **`+11.32 pp`** | **31.74%** | **21.68%** | 40.9% | 93.6 | 471.7 |
| `B = 128` (`D/B = 8`) | `0.01` | **91.11%** | **`+10.93 pp`** | 31.64% | 17.19% | **35.4%** | 87.7 | 450.0 |
| `B = 128` (`D/B = 8`) | `inv_d` (`1/1024`) | 80.18% | `0.00 pp` | 23.05% | 6.84% | 87.2% | 143.1 | 517.3 |
| `B = 512` (`D/B = 2`) | `0.01` *(1k steps)* | **89.55%** | `+2.73 pp` | 30.08% | 22.56% | **23.8%** | 74.3 | 476.5 |
| `B = 512` (`D/B = 2`) | `inv_d` *(1k steps)* | 86.82% | `0.00 pp` | 29.20% | 16.60% | 54.4% | 134.7 | 529.4 |

### 2. Width Sweep (`B = 128`, `LN`) & `BatchNorm` Collapse Boundary (`inv_d`)

| Arm | `D` / `B` | `split_a` R@10 | `split_b` R@10 | Pure-Text R@10 | Clip Rate | `BB RankMe` | `Proj RankMe` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ln-d64-b128` (`inv_d` / `0.01`) | `64 / 128` | 81.84% / 84.18% | 28.22% / 28.42% | **33.69%** / 30.08% | 22.9% / 28.2% | 89.7 / 91.0 | 61.2 / 60.7 |
| `ln-d256-b128` (`inv_d` / `0.01`) | `256 / 128` | **92.87%** / 87.40% | 31.54% / 30.08% | 20.02% / 24.22% | 67.3% / 39.1% | 90.2 / 82.3 | 209.7 / 207.3 |
| `bn-d64-b128-inv-d` | `64 / 128` | **88.87%** | **32.71%** | 26.07% | 0.7% | 77.9 | 60.4 |
| `bn-d256-b128-inv-d` | `256 / 128` | 82.32% | 26.95% | 23.14% | 1.2% | 62.8 | 203.6 |
| **`bn-d1024-b128-inv-d`** (`D/B = 8`) | `1024 / 128` | **1.07%** *(collapse)* | **0.98%** | 7.32% | 1.3% | **1.0** | **1.1** |
| **`bn-d256-b32-inv-d`** (`D/B = 8`) | `256 / 32` | **1.07%** *(collapse)* | **0.98%** | 8.30% | 21.0% | **1.0** | **1.0** |

## Key Takeaways
- **Analytical `exact_b1` (`1/(B-1)`) scales cleanly to extreme `D = 1024, B = 32` (`D/B = 32`):** It hits **`93.85%`** `split_a` R@10 (`+59.87 pp` over `inv_d` at `33.98%`) while cutting gradient clipping from `100.0%` down to `43.3%`.
- **From-scratch `BatchNorm` + `CC-PR` collapses at `D / B ≥ 8`:** Both `bn-d1024-b128` (`1.07%`, `RankMe = 1.0`) and `bn-d256-b32` (`1.07%`, `RankMe = 1.0`) suffer exact rank-1 collapse from scratch, whereas `LayerNorm` stays healthy across all tested widths and batch sizes.

## Reproduce (CPU Replay or Full GPU Retrain)

```bash
# Laptop CPU replay (zero PyTorch)
python benchmarks/examples/cpu_analysis.py --experiments text-ccpr-width-batch-scaling

# Full GPU retrain (~25 min on 1x H100)
python -m benchmarks.run text --preset ccpr-width-batch-scaling --hf-anchors split_a
```

## Limits
- Single seed (`42`) per arm; `B = 512` runs trained for 1,000 steps (same token budget scale) while `B = 32/128` trained for 1,500 steps.
