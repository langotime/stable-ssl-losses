# Experiment: Parameter-Free vs. Gaussian-Matching Text SSL Sweep (Public Code)

- **Question:** Trained end-to-end with the public `benchmarks/run.py text --preset paramfree-sweep` runner (`train_code_commit`: `76f7781d`), how do zero-`λ` objectives (`MMSE-LW`, `Log-Det SNR`, `CC-PR exact_b1`, `Shared Gaussianization`) compare against `SIGReg` across `BatchNorm` vs. `LayerNorm` on warm-start `BERT-base` (`B = 128`, 1,000 steps) and small-batch from-scratch `BERT-small` (`B = 32, V = 8, D = 256`, 1,500 steps)?
- **Setup:** Exact preset `text.paramfree-sweep` in [`benchmarks/configs/presets.yaml`](../../configs/presets.yaml), 16 runs (`seed = 42`), `langotime/stable-ssl-losses-text` corpus (`paraphrase_corpus.parquet`, 8 cropped/masked views per example).
- **Artifacts:**
  - Checkpoints (`train_code_commit`: `76f7781d58fd6e57f191d4df79509d23501bf26a`): 16 sanitized `safetensors` in `langotime/stable-ssl-losses-text-checkpoints` @ `daa8970f24c3d39319696d784d39d7f1ad57a596`.
  - CPU Embedding Bank (`fp32-v1`, `extract_code_commit`: `76f7781d`): all 16 runs published in `langotime/stable-ssl-losses-embeddings` @ `6197ba41a047c9a6712510f5a2d691a5ac2a5e46`.

## Zero-PyTorch CPU Bank Replay (`2,000`-Pair Ridge Fit / `1,024` Test Gallery, Chance `0.98%`)

### Warm-Start `BERT-base` (`B = 128`, 1,000 Steps)

| Loss | Norm | `split_a` R@10 | `split_b` R@10 | Pure-Text R@10 | Clip Rate | `BB RankMe` | `Proj RankMe` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Log-Det SNR`** | `BN` / `LN` | **95.12%** / **93.95%** | **69.04%** / **70.02%** | 71.48% / 64.06% | **0.0%** / **0.0%** | 180.7 / 180.4 | 224.5 / 212.8 |
| **`MMSE-LW`** | `BN` / `LN` | **94.73%** / **93.95%** | **69.24%** / **69.73%** | 68.95% / 69.14% | **0.0%** / **0.0%** | 190.1 / 191.2 | 231.9 / 220.4 |
| **`CC-PR (exact_b1)`** | `BN` / `LN` | **94.73%** / **93.16%** | 69.04% / 62.50% | 58.59% / 55.47% | 1.4% / 16.9% | 207.6 / 347.8 | 205.3 / 209.2 |
| **`SIGReg (hist λ=0.5)`** | `BN` / `LN` | 82.32% → **33.50%** (`-48.8 pp`) | 67.19% → 53.61% | 28.81% / 27.83% | 66.4% / **100%** | 168.4 / 253.6 | 89.5 / 31.5 |
| **`Shared Gaussianization`** | `BN` / `LN` | 58.40% → **13.57%** (`-44.8 pp`) | 62.50% → 50.20% | 77.05% / 26.66% | 0.3% / 4.4% | 87.1 / 129.9 | 22.8 / 7.4 |

### Small-Batch From-Scratch `BERT-small` (`B = 32, V = 8, D = 256`, 1,500 Steps)
- `scratch-mmse-lw-ln-b32-s42`: `split_a = 3.42%` (only arm cleanly above `0.98%` chance at `lr = 1e-3`, `clip = 0.2%`, `BB RankMe = 3.2`, `Proj RankMe = 4.0`).
- `scratch-unshrunk-mmse-ln-b32-s42`: **`0.98%` chance**, exact **`BB RankMe = 1.0`, `Proj RankMe = 1.0`** (Woodbury small-batch singularity collapse when $B \cdot V - 1 = 255 < D = 256$).

## Reproduce (CPU Replay or Full GPU Retrain)

```bash
# Laptop CPU replay (zero PyTorch)
python benchmarks/examples/cpu_analysis.py --experiments text-paramfree-sweep

# Full GPU retrain (~30 min on 1x H100)
python -m benchmarks.run text --preset paramfree-sweep --hf-anchors split_a
```

## Limits
- Single seed (`42`) per arm for fast public reproducibility.
- **Retraction notice:** The 6 `scratch-*` runs in this directory were originally trained at `lr = 1e-3, warmup = 5%` (too aggressive for 12-layer post-LN `BERT-small` from scratch) and have been marked `"status": "retracted"` in their `run.json` manifests; all 10 `warm-*` runs remain active. Use `text-scratch-b32-singularity` (`lr = 3e-4, warmup = 10%, wd = 0.05`) for converged small-batch from-scratch comparisons and [`text-scratch-20k-ln`](../text-scratch-20k-ln/summary.md) for 20k-step trajectories.
