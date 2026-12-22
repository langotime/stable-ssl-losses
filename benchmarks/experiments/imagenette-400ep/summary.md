# Experiment: Balanced From-Scratch Vision SSL (`ImageNette`, `ViT-S/8`, 400 Epochs)

- **Question:** How do untuned zero-sweep SSL objectives (`Shared Gaussianization`, `MMSE-LW`, `Log-Det SNR`, `CC-PR`, `Spherical log-SWD`, `Spherical log-SIGReg`) compare against tuned Gaussian-matching baselines (`SIGReg`, `VISReg`) on balanced from-scratch images across frozen linear, MLP, raw k-NN, 2-crop $C_w$ whitened k-NN, and pre-LN (`norm=False`) residual-stream diagnostics?
- **Setup:** `ViT-S/8` (`128×128`, 12L/384d, 3-layer `BatchNorm1d` MLP `[2048, 2048, 256]`), `B = 256`, `V = 4` DINO multi-crop views, 400 epochs, AdamW (`lr = 1e-3`, `wd = 5e-2`, 5-ep warmup, cosine to `1e-6`), 2 seeds (`42`, `43`) per configuration (20 sanitized checkpoints in total).
- **Artifacts:**
  - Checkpoints (`"train_code_commit": "private-pre-release"`): 20 sanitized `safetensors` (`103 MiB`, 166 tensors, optimizer states stripped) in `langotime/stable-ssl-losses-vision-checkpoints` @ `e00aef2b1fc15250b4401fde04217cd3e6e963de`.
  - CPU Embedding Bank (`fp32-v1`, `core + crops + patch500`, `extract_code_commit`: `76f7781d`): all 20 runs published in `langotime/stable-ssl-losses-embeddings` (split `imagenette-v2`: `9,469` train / `3,925` val).

## Headline Outcomes (2-Seed Means on Locked ImageNette Val, `N = 3,925`)

| Run Family | `last4` L2 Linear | `last4` Raw k-NN | `last4` Val-Sel Whitened k-NN | Pre-LN `>3×` Spikes (`/3,925`) |
| :--- | :---: | :---: | :---: | :---: |
| `sigreg-l0p02` | **91.02%** (`91.18 / 90.85`) | 88.87% | **90.82%** | `0 / 0` |
| `visreg-111-l0p6` | 90.89% | 89.22% | — | `0 / 0` |
| `shared-gauss` *(zero `λ`)* | **90.75%** | **89.27%** | 90.38% | `0 / 0` |
| `ccpr-invd` | 89.68% | 82.47% | **89.11%** (`+6.64 pp`) | `0 / 0` |
| `sph-log-sigreg` | 89.67% | 88.20% | — | — |
| `logdet-snr` *(zero `λ`)* | 89.12% | 83.11% | **88.41%** (`+5.30 pp`) | `6 / 206` |
| `mmse-lw` *(zero `λ`)* | 89.02% | 85.35% | 86.80% | `4 / 159` |
| `sph-log-swd` | 88.83% | 86.57% | — | — |

## Zero-PyTorch CPU Replay (Verified via `benchmarks/examples/cpu_analysis.py`)

```bash
pip install --group analysis
python benchmarks/examples/cpu_analysis.py --experiments imagenette-400ep
```

Representative seed-42 CPU bank replay (`L12` 2-crop $C_w$ whitening, fixed `C = 0.1` fast logistic probe):
- `sigreg-l0p02-s42`: `knn_raw = 88.89%` → `knn_cw_l12 = 90.88%`, `pre_ln_spikes = 0`, `L12 PR_c = 35.1`
- `shared-gauss-s42`: `knn_raw = 89.35%` → `knn_cw_l12 = 90.39%`, `pre_ln_spikes = 0`, `L12 PR_c = 60.0`
- `ccpr-invd-s42`: `knn_raw = 82.65%` → `knn_cw_l12 = 89.40%` (`+6.75 pp`), `pre_ln_spikes = 0`
- `logdet-snr-s42`: `knn_raw = 83.06%` → `knn_cw_l12 = 88.23%` (`+5.17 pp`), `pre_ln_spikes = 6`
- `mmse-lw-s42`: `knn_raw = 85.02%` → `knn_zstd = 88.05%`, `pre_ln_spikes = 4`, `L12 PR_c = 91.0`

## Limits
- Small balanced 10-class benchmark (`9,469` train / `3,925` val at `128×128`), 2 seeds per arm — treat `< 2 pp` differences conservatively and do not extrapolate directly to ImageNet-1K/22K.
