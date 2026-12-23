# Experiment: Balanced From-Scratch Vision SSL (`ImageNette`, `ViT-S/8`, 400 Epochs, `BatchNorm`)

- **Question:** How do all 10 public SSL objectives (`Shared Gaussianization`, `MMSE-LW`, `Log-Det SNR`, `CC-PR`, `Spherical log-SWD`, `Spherical log-SIGReg`, `Angular Log-MMD`, `SIGReg`, `VISReg`, `InfoNCE`) and `random_init` compare on balanced from-scratch images across frozen linear, MLP, raw k-NN, 2-crop $C_w$ whitened k-NN, per-layer (`L3/L6/L9/L12`) probes, and pre-LN (`norm=False`) residual-stream diagnostics?
- **Setup:** `ViT-S/8` (`128×128`, 12L/384d, 3-layer `BatchNorm1d` MLP `[2048, 2048, 256]`), `B = 256`, `V = 4` DINO multi-crop views, 400 epochs, AdamW (`lr = 1e-3`, `wd = 5e-2`, 5-ep warmup, cosine to `1e-6`), 2 seeds (`42`, `43`) per configuration (**26 sanitized final checkpoints** in total, covering all 10/10 losses + `random_init`). New public runs (`infonce-t0p1`, `ang-mmd`) also archive sanitized trajectory checkpoints at epochs `(10, 25, 50, 100, 200, 300)` under `intermediate_checkpoints` in `run.json`.
- **Artifacts:**
  - Checkpoints: 26 sanitized `safetensors` (`103 MiB`, optimizer states stripped) + 24 intermediate trajectory checkpoints in `langotime/stable-ssl-losses-vision-checkpoints` (`e00aef2b` for original 20 runs; `525064b9` & `c10133eb` for `infonce-t0p1`, `ang-mmd`, `random-init`).
  - CPU Embedding Bank (`fp32-v1`, `core + crops + patch500`): all 26 runs published in `langotime/stable-ssl-losses-embeddings` (split `imagenette-v2`: `9,469` train / `3,925` val; `851853f9` + `56be9f45`).

## Headline Outcomes (2-Seed Means on Locked ImageNette Val, `N = 3,925`)

| Run Family | `last4` L2 Linear | `last4` Raw k-NN | `last4` Whitened / $C_w$ k-NN | Pre-LN `>3×` Spikes (`/3,925`) | CPU Bank `L3 → L6 → L9 → L12` L2 (s42) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sigreg-l0p02` | **91.02%** (`91.18 / 90.85`) | 88.87% | **90.82%** *(val-sel)* | `0 / 0` | *(in bank)* |
| `visreg-111-l0p6` | 90.89% | 89.22% | — | `0 / 0` | *(in bank)* |
| `shared-gauss` *(zero `λ`)* | **90.75%** | **89.27%** | 90.38% *(val-sel)* | `0 / 0` | *(in bank)* |
| `ccpr-invd` | 89.68% | 82.47% | **89.11%** (`+6.64 pp`, *val-sel*) | `0 / 0` | *(in bank)* |
| `sph-log-sigreg` | 89.67% | 88.20% | — | — | *(in bank)* |
| `logdet-snr` *(zero `λ`)* | 89.12% | 83.11% | **88.41%** (`+5.30 pp`, *val-sel*) | `6 / 206` | *(in bank)* |
| `mmse-lw` *(zero `λ`)* | 89.02% | 85.35% | 86.80% *(val-sel)* | `4 / 159` | *(in bank)* |
| `sph-log-swd` | 88.83% | 86.57% | — | — | *(in bank)* |
| `infonce-t0p1` *(public `3c5445e`)* | 88.17% (`87.54 / 88.79`) | 85.26% | 88.17% *($C_w$)* | `0 / 0` | `74.0% → 81.5% → 86.6% → 88.5%` |
| `ang-mmd` *(public `776ff80`)* | 87.70% (`87.44 / 87.95`) | 86.72% | 87.94% *($C_w$)* | `0 / 15` | `74.0% → 82.3% → 86.5% → 87.6%` |
| `random-init` *(public `5157d12`)* | 50.25% (`50.04 / 50.45`) | 32.05% | 42.08% *($C_w$)* | `0 / 0` | `45.3% → 45.9% → 47.1% → 47.1%` |

## Zero-PyTorch CPU Replay (Verified via `benchmarks/examples/cpu_analysis.py`)

```bash
pip install --group analysis
python benchmarks/examples/cpu_analysis.py --experiments imagenette-400ep
```

Representative seed-42 CPU bank replay (`L12` 2-crop $C_w$ whitening, fixed `C = 0.1` fast logistic probe, `L3/L6/L9/L12` layer sweep):
- `sigreg-l0p02-s42`: `knn_raw = 88.89%` → `knn_cw_l12 = 90.88%`, `pre_ln_spikes = 0`, `L12 PR_c = 35.1`
- `shared-gauss-s42`: `knn_raw = 89.35%` → `knn_cw_l12 = 90.39%`, `pre_ln_spikes = 0`, `L12 PR_c = 60.0`
- `ccpr-invd-s42`: `knn_raw = 82.65%` → `knn_cw_l12 = 89.40%` (`+6.75 pp`), `pre_ln_spikes = 0`
- `logdet-snr-s42`: `knn_raw = 83.06%` → `knn_cw_l12 = 88.23%` (`+5.17 pp`), `pre_ln_spikes = 6`
- `mmse-lw-s42`: `knn_raw = 85.02%` → `knn_zstd = 88.05%`, `pre_ln_spikes = 4`, `L12 PR_c = 91.0`
- `infonce-t0p1-s42`: `L2 = 87.64%`, `knn_raw = 85.40%` → `knn_cw_l12 = 88.38%`, `pre_ln_spikes = 0` (`50.9–63.0%` training clip; ~2.6–2.9 pp below non-contrastive leaders, consistent with 10-class false-negative collisions)
- `ang-mmd-s42`: `L2 = 87.41%`, `knn_raw = 86.57%` → `knn_zstd = 88.20%` / `knn_cw_l12 = 88.18%`, `pre_ln_spikes = 0` (`15` on `s43`)
- `random-init-s42`: `L2 = 49.73%`, `knn_raw = 32.00%` → `knn_cw_l12 = 40.99%`, `pre_ln_spikes = 0`

## Limits
- Small balanced 10-class benchmark (`9,469` train / `3,925` val at `128×128`), 2 seeds per arm — treat `< 2 pp` differences conservatively and do not extrapolate directly to ImageNet-1K/22K.
- For `LayerNorm` and small-batch (`B = 32`) image stress tests, see [`imagenette-ln-and-small-batch`](../imagenette-ln-and-small-batch/summary.md).
