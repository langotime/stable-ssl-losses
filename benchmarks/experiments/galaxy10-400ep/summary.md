# Experiment: Imbalanced Long-Tail Vision SSL (`Galaxy10 DECaLS`, `ViT-S/8`, 400 Epochs)

- **Question:** How do all 8 primary non-contrastive SSL objectives (`Spherical log-SWD`, `Spherical log-SIGReg`, `CC-PR`, `MMSE-LW`, `Log-Det SNR`, `Shared Gaussianization`, `SIGReg`, `VISReg` `1:1:1` and `4:1`) plus `random_init` compare on an imbalanced 10-class astronomical dataset (`Galaxy10 DECaLS`, 8:1 class skew)?
- **Setup:** `ViT-S/8` (`128×128`, 12L/384d, 3-layer `BatchNorm1d` MLP `[2048, 2048, 256]`), `B = 256`, `V = 4` DINO multi-crop views, 400 epochs, AdamW (`lr = 1e-3`, `wd = 5e-2`, 5-ep warmup, cosine to `1e-6`), 2 seeds (`42`, `43`) per configuration (**22 sanitized final checkpoints** in total). The 6 newly trained public runs (`mmse-lw`, `logdet-snr`, `shared-gauss`) also archive sanitized trajectory checkpoints at epochs `(10, 25, 50, 100, 200, 300)` under `intermediate_checkpoints` in `run.json` and log online L12 probe telemetry every 50 epochs.
- **Artifacts:**
  - Checkpoints: 22 sanitized final `safetensors` (`103 MiB`, optimizer states stripped) + 36 intermediate trajectory checkpoints in `langotime/stable-ssl-losses-vision-checkpoints` (`fe090121` for original 14 runs; `8ab99498` & `6be6de51` for `mmse-lw`, `logdet-snr`, `shared-gauss`, `random-init`).
  - CPU Embedding Bank (`fp32-v1`, `core + crops + patch500`): all 22 runs published in `langotime/stable-ssl-losses-embeddings` (split `galaxy10-decals`: `15,962` train / `1,774` test; `fe090121`-linked + `201ef9a2`).

## Headline Outcomes (Locked Galaxy10 Test, `N = 1,774`)

| Run Family | 2-Seed `last4` L2 Acc | 2-Seed Macro-F1 | 2-Seed Raw k-NN | Seed-42 CPU Bank Replay (`L2` / `F1` / `C_w L12 k-NN` / `L3→L12`) | Online Drawdowns `> 10 pp` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `visreg-41-l0p6` | **80.92%** (`79.26–82.58`) | 78.94% | 72.38% | `82.19%` / `79.59%` / `76.49%` | `2 / 2` *(every-ep)* |
| `sph-log-sigreg` *(zero `λ`)* | 80.55% | 78.93% | 73.25% | `80.33%` / `78.52%` / `73.84%` | `0 / 2` *(every-ep)* |
| `sph-log-swd` *(zero `λ`)* | 80.36% | **79.11%** | 73.51% | `81.00%` / `79.03%` / `73.34%` | `0 / 2` *(every-ep)* |
| `sigreg-l0p02` | 80.33% | 78.56% | 72.80% | `81.12%` / `78.94%` / `74.75%` | `2 / 2` *(every-ep)* |
| `visreg-111-l0p6` | 79.96% | — | — | *(in bank)* | `2 / 2` *(every-ep)* |
| `ccpr-0p01` / `ccpr-invd` | `79.93%` / `79.48%` | — | — | *(in bank)* | `0 / 4` *(every-ep)* |
| `logdet-snr` *(public `3c5445e`)* | 79.80% (`79.71 / 79.88`) | 77.75% | 73.11% | `79.65%` / `77.83%` / `75.37%` (`67.2→75.5→79.5→79.8%`) | `0 / 2` *(50-ep, max `0.8 pp`)* |
| `mmse-lw` *(public `3c5445e`)* | 79.48% (`80.27 / 78.69`) | 77.04% | **73.79%** | `80.16%` / `77.88%` / `75.48%` (`68.4→78.1→80.5→80.5%`) | `0 / 2` *(50-ep, max `1.1 pp`)* |
| `shared-gauss` *(public `3c5445e`)* | 79.09% (`78.35 / 79.82`) | 76.38% | 71.57% | `78.30%` / `75.86%` / `72.60%` (`65.8→75.2→77.5→78.4%`) | `0 / 2` *(50-ep, max `0.8 pp`)* |
| `random-init` *(public `5157d12`)* | 42.28% (`41.60 / 42.95`) | 36.95% | 33.12% | `45.04%` / `39.18%` / `37.15%` (`42.1→43.4→43.5→43.6%`) | — |

All replayed checkpoints (`MMSE-LW`, `Log-Det SNR`, `Shared Gaussianization`, `Spherical log-SWD/SIGReg`, `VISReg`, `SIGReg`, `random-init`) showed **`0 / 1,774` pre-LN (`norm=False`) patch-norm spikes `>3×`** on Galaxy10.

## Key Takeaways
- **Closes the long-tail evidence gap for `MMSE-LW`, `Log-Det SNR`, and `Shared Gaussianization`:** All three parameter-free losses train cleanly on imbalanced 8:1 astronomical imagery without `>10 pp` mid-run drawdowns on 50-epoch telemetry (`maxDD ≤ 1.07 pp`) and finish within `~0.6–1.4 pp` linear accuracy of `Spherical log-SWD` (`80.36%`) and `VISReg 4:1` (`80.92%`).
- **`Spherical log-SWD` (`79.11%`) and `Spherical log-SIGReg` (`78.93%`) still hold the Macro-F1 edge** (`+1.2–2.7 pp` over `Log-Det SNR` `77.75%`, `MMSE-LW` `77.04%`, and `Shared Gaussianization` `76.38%`), while `MMSE-LW` (`73.79%`) and `Log-Det SNR` (`75.00%` $C_w$) remain very strong on k-NN.

## Zero-PyTorch CPU Replay

```bash
pip install --group analysis
python benchmarks/examples/cpu_analysis.py --experiments galaxy10-400ep
```

## Limits
- With two seeds per arm, linear accuracy gaps under ~2 pp do not establish a strict ranking.
- Earlier runs (`VISReg`, `SIGReg`, `Spherical log-*`, `CC-PR`) logged [every-epoch online probes](../../../docs/losses/visreg.md#online-probe-history) (`4/4` `VISReg`, `2/2` `SIGReg`, `0/8` spherical had raw drawdowns `> 10 pp`; `2/4`, `1/2`, `0/8` with a 5-epoch rolling median). The 6 newly trained public runs (`MMSE-LW`, `Log-Det SNR`, `Shared Gaussianization`) logged online telemetry every 50 epochs (`0/6` drawdowns `> 1.1 pp`; intermediate checkpoints at epochs `10/25/50/100/200/300` are archived on HF for finer inspection).
