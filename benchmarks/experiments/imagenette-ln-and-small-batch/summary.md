# Experiment: Vision `LayerNorm` & Small-Batch Singularity Stress Test (`ImageNette`, `ViT-S/8`)

- **Question:** Do our text findings on **`LayerNorm` projector sensitivity** and **small-batch singularity (`B·V − 1 < D` and `B < D` floor scaling)** reproduce on real natural images (`ViT-S/8`, `ImageNette`)?
- **Setup:** `ViT-S/8` (`128×128`, 12L/384d) with a **3-layer `LayerNorm` MLP projector `[2048, 2048, 256]`** (`proj_norm = "layer"`, unnormalized output), `V = 4` DINO multi-crop views (`n_global = 4` for all configurable losses), `weight_decay = 5e-2`, `warmup_epochs = 5`:
  - **Part A — `LayerNorm` at `B = 256` (8 runs):** 400 epochs, `lr = 1e-3`, 2 seeds (`42, 43`), sanitized trajectory checkpoints at epochs `(10, 25, 50, 100, 200, 300, 400)` across `MMSE-LW`, `CC-PR (exact_b1)`, `SIGReg (λ = 0.02)`, and `Shared Gaussianization`. Directly comparable to `BatchNorm` runs in [`imagenette-400ep`](../imagenette-400ep/summary.md).
  - **Part B — `LayerNorm` small-batch singularity at `B = 32` (6 runs):** `V = 4 ⇒ B·V − 1 = 127 < D = 256`, 200 epochs with sqrt-scaled `lr = 3.5e-4`, seed `42`, sanitized trajectory checkpoints at epochs `(5, 15, 25, 50, 100, 150, 200)` (where epoch 50 matches the optimizer step count of 400 epochs at `B = 256`). Compares `MMSE-LW (shrink=True)` vs. `Unshrunk MMSE (shrink=False)`, `CC-PR (exact_b1)` vs. `CC-PR (inv_d)`, `SIGReg (λ = 0.02)`, and `Shared Gaussianization`.
- **Artifacts:**
  - Checkpoints (`train_code_commit`: `776ff801`): 14 sanitized final `safetensors` + 84 intermediate trajectory checkpoints (`intermediate_checkpoints` in `run.json`) in `langotime/stable-ssl-losses-vision-checkpoints` (`5c0ff524`, `feaddb1c`, `f6f3391e`, `b7ce5f17`).
  - CPU Embedding Bank (`fp32-v1`, `core + crops + patch500`, `extract_code_commit`: `776ff801`): all 14 runs published in `langotime/stable-ssl-losses-embeddings` @ `5565e7848de6d53f5c3043ba4dffb5e10c0d73a9` (split `imagenette-v2`: `9,469` train / `3,925` val).

## Part A: `LayerNorm` vs. `BatchNorm` at `B = 256` (400 Epochs, 2-Seed Means on ImageNette Val)

| Objective | `LN` `last4` L2 | `BN` `last4` L2 *(ref)* | `LN − BN` Δ | `LN` Raw k-NN | `LN` $C_w$ k-NN | Clip Rate | CPU Bank `L3 → L6 → L9 → L12` L2 (s42) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MMSE-LW`** *(zero `λ`)* | **85.56%** (`84.94 / 86.17`) | 89.02% | **`-3.46 pp`** | **86.37%** | **86.84%** | `0.18%` | **`77.7% → 82.7% → 85.3% → 86.0%`** |
| **`SIGReg (λ=0.02)`** | 83.07% (`82.93 / 83.21`) | 91.02% | `-7.95 pp` | 81.21% | 82.61% | `1.81%` | `71.4% → 77.3% → 82.2% → 83.7%` |
| **`CC-PR (exact_b1)`** | 80.55% (`80.87 / 80.23`) | 89.68% *(inv_d)* | `-9.13 pp` | 78.97% | 79.66% | `4.51%` | `72.9% → 78.9% → 80.5% → 81.8%` |
| **`Shared Gaussianization`** | **71.51%** (`71.26 / 71.75`) | 90.75% | **`-19.24 pp`** | **65.75%** | 68.03% | `0.26%` | `64.0% → 68.6% → 70.8% → 71.1%` |

## Part B: Small-Batch Singularity at `LayerNorm`, `B = 32` (`B·V − 1 = 127 < D = 256`, 200 Epochs, `s42`)

| Objective | `last4` L2 Linear | Raw k-NN | $C_w$ k-NN | Clip Rate | Pre-LN `>3×` Spikes | `L12 PR_c` | CPU Bank `L3 → L6 → L9 → L12` L2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MMSE-LW (shrink=True)`** | **86.11%** | **87.13%** | **88.00%** | **`0.00%`** | `2` | `48.1` | **`74.6% → 82.4% → 86.0% → 87.2%`** |
| **`CC-PR (exact_b1)`** | **84.41%** | 81.25% | 83.24% | `4.22%` | `0` | `32.8` | `72.1% → 78.4% → 82.0% → 84.6%` |
| **`SIGReg (λ=0.02)`** | 80.43% | 75.80% | 80.05% | `0.00%` | `0` | `7.1` | `68.4% → 76.1% → 79.3% → 80.3%` |
| **`Shared Gaussianization`** | **59.59%** | **51.46%** | 56.94% | `0.73%` | `0` | `9.0` | `49.9% → 55.0% → 57.4% → 57.9%` |
| **`Unshrunk MMSE (shrink=False)`** | **49.78%** *(freeze)* | **30.32%** | 41.07% | `0.00%` | `3` | `4.2` | `41.8% → 43.1% → 44.1% → 44.8%` |
| **`CC-PR (inv_d)`** | **23.95%** *(collapse)* | **16.15%** | 17.43% | **`100.00%`** | `13` | `7.5` | `21.0% → 22.6% → 22.4% → 21.2%` |
| *Reference: `random-init` (`s42/s43`)* | *50.25%* | *32.05%* | *42.08%* | *—* | *0* | *3.3* | *`45.4% → 46.0% → 46.7% → 46.9%`* |

## Key Findings Confirmed on Real Vision
1. **`MMSE-LW` dominates `LayerNorm` on real images (`B = 256` AND `B = 32`):** Leads at every depth (`L3 → L12`) under `LN B=256` (`85.56%` L2 / `86.37%` raw k-NN — raw k-NN actually *beats* its own `BN` run `85.35%`!) and improves further at `LN B=32` (`86.11%` L2 / `87.13%` raw k-NN / `88.00%` $C_w$ k-NN, `0.00%` clip).
2. **`Shared Gaussianization` depends heavily on `BatchNorm` + large batch even on Vision:** Swapping `BN → LN` crashes it `-19.24 pp` L2 (`90.75% → 71.51%`) and `-23.52 pp` raw k-NN (`89.27% → 65.75%`), and `LN B=32` drops further to `59.59%` (`-26.52 pp` behind `MMSE-LW`).
3. **Ledoit–Wolf shrinkage is mechanistically indispensable when `B·V − 1 < D`:** Disabling shrinkage (`shrink=False`) freezes the loss at `0.8789` (the exact rank bound `1 − (B−1)/D`), leaving `49.78%` L2 / `30.32%` raw k-NN — below `random-init` (`50.25% / 32.05%`), `-36.33 pp` L2 / `-56.81 pp` k-NN behind `shrink=True`.
4. **`CC-PR` batch-aware floor (`exact_b1`) rescues small-batch Vision by `+60.46 pp`:** At `B = 32 < D = 256`, `floor="inv_d"` hits `100.00%` gradient clipping and collapses across all layers (`23.95%` L2 / `16.15%` raw k-NN, far below `random-init`), whereas `floor="exact_b1"` (`1/(B-1)`) cuts clipping to `4.22%` and hits `84.41%` L2 (`+60.46 pp`).

## Zero-PyTorch CPU Replay

```bash
pip install --group analysis
python benchmarks/examples/cpu_analysis.py --experiments imagenette-ln-and-small-batch
```

## Limits
- Part B (`B = 32`) ran 1 seed (`s42`) per arm; the structural effects (`+36.3 pp` for LW shrinkage, `+60.5 pp` for `CC-PR exact_b1`, `-26.5 pp` for `Shared Gaussianization`) are orders of magnitude larger than seed variance, whereas small gaps (`1–2 pp`) remain tentative.
- `B = 32` used 200 epochs (`59,000` steps) with sqrt-scaled `lr = 3.5e-4`; epoch 50 (`14,750` steps, archived under `intermediate_checkpoints`) matches the step budget of `400 ep @ B = 256` (`14,400` steps), where `MMSE-LW` already reached `81.45%` L12 vs. `Unshrunk MMSE` `48.36%`, `CC-PR exact_b1` `72.84%` vs. `CC-PR inv_d` `24.46%`, `SIGReg` `65.89%`, and `Shared Gaussianization` `47.77%`.
