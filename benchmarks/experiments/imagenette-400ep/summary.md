# Experiment: Balanced From-Scratch Vision SSL (`ImageNette`, `ViT-S/8`, 400 Epochs)

- **Question:** How do untuned zero-sweep SSL objectives (`Shared Gaussianization`, `MMSE-LW`, `Log-Det SNR`, `CC-PR`, `Spherical log-SWD`, `Spherical log-SIGReg`) compare against tuned Gaussian-matching baselines (`SIGReg`, `VISReg`) on balanced from-scratch images across frozen linear, MLP, raw k-NN, 2-crop $C_w$ whitened k-NN, and pre-LN (`norm=False`) residual-stream diagnostics?
- **Setup:** `ViT-S/8` (`128×128`, 12L/384d, 3-layer `BatchNorm1d` MLP `[2048, 2048, 256]`), `B = 256`, `V = 4` DINO multi-crop views, 400 epochs, AdamW (`lr = 1e-3`, `wd = 5e-2`, 5-ep warmup, cosine to `1e-6`), 2 seeds (`42`, `43`) per configuration (20 sanitized checkpoints in total).
- **Provenance note:** All 20 checkpoints in this directory were trained before public repository release (`"train_code_commit": "private-pre-release"`) and exported as sanitized encoder+projector `safetensors` (`103 MiB`, 166 tensors, optimizer states stripped) pinned at Hugging Face revision `e00aef2b1fc15250b4401fde04217cd3e6e963de`.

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

## Reproducing Frozen Readout Forensics (Zero Retraining)

```bash
python -m benchmarks.run vision --preset replay-imagenette-forensics \
  --hf-checkpoint imagenette-400ep/logdet-snr-s42
```

## Limits
- Small balanced 10-class benchmark (`9,469` train / `3,925` val at `128×128`), 2 seeds per arm — treat `< 2 pp` differences conservatively and do not extrapolate directly to ImageNet-1K/22K.
- Frozen embedding bank extractions (`core.safetensors` + paired L9–L12 `crops.safetensors` + `patch500.safetensors`) are pending GPU extraction from these 20 pinned checkpoints.
