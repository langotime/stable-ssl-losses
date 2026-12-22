# Experiment: Imbalanced Long-Tail Vision SSL (`Galaxy10 DECaLS`, `ViT-S/8`, 400 Epochs)

- **Question:** How do zero-`λ` spherical log-losses (`Spherical log-SWD`, `Spherical log-SIGReg`, `CC-PR`) compare against tuned Gaussian-matching baselines (`SIGReg`, `VISReg` `1:1:1` and shape-heavy `4:1`) on an imbalanced 10-class astronomical dataset (`Galaxy10 DECaLS`, 8:1 class skew)?
- **Setup:** `ViT-S/8` (`128×128`, 12L/384d, 3-layer `BatchNorm1d` MLP `[2048, 2048, 256]`), `B = 256`, `V = 4` DINO multi-crop views, 400 epochs, AdamW (`lr = 1e-3`, `wd = 5e-2`, 5-ep warmup, cosine to `1e-6`), 2 seeds (`42`, `43`) per configuration (14 sanitized checkpoints in total).
- **Artifacts:**
  - Checkpoints (`"train_code_commit": "private-pre-release"`): 14 sanitized `safetensors` (`103 MiB`, 166 tensors, optimizer states stripped) in `langotime/stable-ssl-losses-vision-checkpoints` @ `fe090121721ecc9d61b3faf8a6a2807a64aac014`.
  - CPU Embedding Bank (`fp32-v1`, `core + crops + patch500`, `extract_code_commit`: `76f7781d`): all 14 runs published in `langotime/stable-ssl-losses-embeddings` (split `galaxy10-decals`: `15,962` train / `1,774` test).

## Headline Outcomes (Locked Galaxy10 Test, `N = 1,774`)

| Run Family | Published 2-Seed `last4` L2 Acc | Published 2-Seed Macro-F1 | Published Raw k-NN | Seed-42 CPU Bank Replay (`L2` / `F1` / `C_w k-NN` / `L12 PR_c`) | [Online drawdowns above 10 pp](../../../docs/losses/visreg.md#online-probe-history) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sph-log-swd` *(zero `λ`)* | 80.36% | **79.11%** | **73.51%** | `81.00%` / `79.03%` / `73.34%` / `30.0` | `0 / 2` |
| `sph-log-sigreg` *(zero `λ`)* | 80.55% | 78.93% | 73.25% | `80.33%` / `78.52%` / `73.84%` / `25.7` | `0 / 2` |
| `visreg-41-l0p6` | **80.92%** (`79.26–82.58`) | 78.94% | 72.38% | `82.19%` / `79.59%` / `76.49%` / `12.6` | `2 / 2` |
| `visreg-111-l0p6` | 79.96% | — | — | *(in bank)* | `2 / 2` |
| `sigreg-l0p02` | 80.33% | 78.56% | 72.80% | `81.12%` / `78.94%` / `74.75%` / `7.7` | `2 / 2` |
| `ccpr-invd` / `ccpr-0p01` | `79.48%` / `79.93%` | — | — | *(in bank)* | `0 / 4` |

All four replayed seed-42 checkpoints showed **`0 / 1,774` pre-LN (`norm=False`) patch-norm spikes `>3×`**.

## Zero-PyTorch CPU Replay

```bash
pip install --group analysis
python benchmarks/examples/cpu_analysis.py --experiments galaxy10-400ep
```

## Limits
- Moderate-scale imbalanced benchmark (`15,962` train / `1,774` test, 10 classes), 2 seeds per arm — `< 2 pp` differences between `Spherical log-SWD`, `Spherical log-SIGReg`, `VISReg 4:1`, and `SIGReg` are within noise; the primary operational distinction is stability (no spherical drawdowns over 10 pp, all six `VISReg` and `SIGReg` runs above 10 pp) and zero `λ` retuning.
