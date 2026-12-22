# Experiment: Warm-Start Text SSL Controls & $\lambda$-Sensitivity Sweeps (`MLM-Only`, `VISReg`, `Fixed-Scale SIGReg`, `log_eps`)

- **Question:** On warm-start `BERT-base`, how much cross-modal retrieval does pure token-level `MLM-only` achieve compared to multi-view SSL, how sensitive are Euclidean `VISReg` and `Fixed-Scale SIGReg` (`B_ref = 128`) across $\lambda$ and batch size (`B = 128` vs. `32`), and how do `Spherical log-SIGReg` (`p = 0.15` vs. `log_eps = 0.004`) and `Euclidean log-SIGReg` behave at `B = 32`?
- **Setup:** 15 warm-start `BERT-base` arms × 2 seeds (`42, 43`, 30 checkpoints total) archived from pre-release training and extracted canonically in IEEE `fp32` (`text-eval-v1`, `extract_code_commit`: `f6256087`). Note that `mlm-only-b128` has no SSL projector (`has_projector = false`), so `core.safetensors` stores backbone layers (`cls_last`, `cls_l04`, `cls_l08`) without `proj_z`.
- **Artifacts:**
  - Checkpoints (`train_code_commit`: `private-pre-release`): 30 sanitized `safetensors` in `langotime/stable-ssl-losses-text-checkpoints` @ `6cf07360e242a41bc32578dac9c83bcf7492cda1`.
  - CPU Embedding Bank (`fp32-v1`, `extract_code_commit`: `f6256087`): all 30 runs published in `langotime/stable-ssl-losses-embeddings` @ `bca79aec5a1110f4260e04b2ea1db7a55294920a` & `6d564d9d5a4b6aaed2c1a0e604314be87574b283`.

## Zero-PyTorch CPU Bank Replay (`2,000`-Pair Ridge Fit / `1,024` Test Gallery, Chance `0.98%`, 2-Seed Mean)

| Arm (`BN` unless noted) | `B` | `split_a` R@10 | `split_b` R@10 | Pure-Text R@10 | `BB RankMe` | `Proj RankMe` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Spherical log-SIGReg (log_eps=0.004)`** | 128 | **90.43%** | **67.09%** | 47.32% | 214.5 | 143.5 |
| **`Fixed-Scale SIGReg (λ=0.25)`** | 128 | 79.89% | 69.19% | 72.75% | 123.2 | 78.3 |
| `VISReg (λ=0.7)` | 128 | 75.64% | 66.56% | 78.03% | 82.2 | 41.5 |
| `Fixed-Scale SIGReg (λ=0.1)` | 128 | 75.10% | 67.68% | 77.59% | 101.8 | 44.2 |
| `VISReg (λ=0.5)` | 128 | 72.03% | 63.57% | 74.47% | 63.3 | 29.8 |
| `VISReg (λ=0.2)` | 128 | 71.88% | 64.94% | 63.28% | 48.2 | 38.8 |
| `VISReg (λ=0.7)` | 32 | 70.90% | 65.68% | 68.51% | 72.3 | 45.5 |
| `Spherical log-SIGReg (p=0.15)` | 128 | 68.66% | 61.92% | 71.15% | 98.1 | 33.4 |
| `Fixed-Scale SIGReg (λ=0.5)` | 32 | 68.36% | 68.02% | 65.04% | 102.1 | 62.7 |
| `VISReg (λ=0.5)` | 32 | 63.38% | 65.82% | 57.72% | 61.7 | 39.8 |
| `Fixed-Scale SIGReg (λ=0.02)` | 128 | 55.86% | 60.21% | 70.80% | 59.1 | 15.4 |
| `Fixed-Scale SIGReg (λ=0.1)` | 32 | 53.37% | 60.11% | 63.53% | 59.6 | 18.6 |
| `Euclidean log-SIGReg (p=0.5)` | 32 | **36.77%** | 56.89% | 20.17% | 88.1 | 22.6 |
| `Fixed-Scale SIGReg (λ=0.02)` | 32 | **6.88%** | 20.02% | 1.52% | **5.6** | 67.7 |
| **`MLM-Only Control`** *(no projector)* | 128 | **2.59%** | 49.32% | **0.98%** | 68.6 | `n/a` |

## Key Takeaways
- **Token-level `MLM-only` fails cross-register semantics:** Pure MLM scores near chance on `split_a` (`2.59%`) and pure-text cross-register retrieval (`0.98%`), confirming that multi-view latent invariance is doing the heavy lifting.
- **Additive $\lambda$ sensitivity persists even after batch-size debiasing:** `Fixed-Scale SIGReg` (`B_ref = 128`) spans `6.88%` to `79.89%` across $\lambda \in [0.02, 0.5]$ and still trails parameter-free `MMSE-LW` / `Log-Det SNR` (`~94–95%`) and `Spherical log-SIGReg` (`90.4%` even at `log_eps = 0.004`).
- **Euclidean `log-SIGReg` degrades sharply at `B = 32` (`36.77%`, high cross-seed variance `27.5%` / `46.0%`)**, reinforcing why spherical normalization matters under log-coupling.

## Reproduce (CPU Replay)

```bash
python benchmarks/examples/cpu_analysis.py --experiments text-warm-controls-and-sweeps
```

## Limits
- Pre-release checkpoints (`train_code_commit: "private-pre-release"`), extracted with public code (`f6256087`). Companion core warm-start arms (`CC-PR`, `Spherical log-SWD/SIGReg p=0.5`, `VISReg λ=0.85`) live in [`text-warm-bn-ln`](../text-warm-bn-ln/summary.md).
