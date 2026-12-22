# Experiment: `Angular Log-MMD` vs. 5-Image Radial+Angular `Wristband` Across `BN`/`LN` (Public Code)

- **Question:** Does dropping the radial branch from our 5-image truncated-kernel Wristband re-implementation (`FullWristbandRefLoss`) to obtain deterministic `Angular Log-MMD` (`t = 2/3` with exact `_0F_1` uniform baseline) eliminate radial-gradient takeover under `BatchNorm`, and how large is `Angular Log-MMD`'s `BatchNorm` vs. `LayerNorm` sensitivity?
- **Setup:** Exact preset `text.angular-mmd-vs-wristband` in [`benchmarks/configs/presets.yaml`](../../configs/presets.yaml) (`train_code_commit`: `76f7781d`), 10 runs (`seed = 42`): warm-start `BERT-base` (1,000 steps) and scratch `BERT-small` (1,500 steps) across `BN`/`LN` and `B = 128`/`32`.
- **Artifacts:**
  - Checkpoints (`train_code_commit`: `76f7781d58fd6e57f191d4df79509d23501bf26a`): 10 sanitized `safetensors` in `langotime/stable-ssl-losses-text-checkpoints` @ `93551419eaa16c088f7142a965b1809e4894aa99`.
  - CPU Embedding Bank (`fp32-v1`, `extract_code_commit`: `76f7781d`): all 10 runs published in `langotime/stable-ssl-losses-embeddings` @ `51e9baa04e433ba90887067298bc13e37b812a63`.

## Zero-PyTorch CPU Bank Replay — Warm-Start `BERT-base` (`N = 1,024`, Chance `0.98%`)

| Run | Norm / `B` | `split_a` R@10 | `split_b` R@10 | Pure-Text R@10 | Clip Rate | `BB RankMe` | `Proj RankMe` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`warm-ang-mmd-bn-b128-s42`** | `BN` / `128` | **94.73%** | **70.41%** | 66.31% | **5.8%** | 178.6 | 120.9 |
| `warm-ang-mmd-bn-b32-s42` | `BN` / `32` | **80.37%** | **69.82%** | 70.41% | 10.3% | 86.9 | 40.7 |
| `warm-ang-mmd-ln-b128-s42` | `LN` / `128` | 70.51% (`-24.2 pp`) | 58.79% | 61.04% | 23.5% | 243.6 | **31.8** |
| `warm-ang-mmd-ln-b32-s42` | `LN` / `32` | 44.43% (`-35.9 pp`) | 58.01% | 77.15% | 30.0% | 168.0 | **19.9** |
| `warm-wristband-bn-b128-s42` | `BN` / `128` | **22.75%** (`-72.0 pp`) | 35.35% | 11.62% | **99.6%** | **10.6** | **7.1** |
| `warm-wristband-ln-b128-s42` | `LN` / `128` | 31.54% | 56.45% | 14.16% | **99.4%** | 147.9 | **7.7** |

## Reproduce (CPU Replay or Full GPU Retrain)

```bash
# Laptop CPU replay (zero PyTorch)
python benchmarks/examples/cpu_analysis.py --experiments text-angular-mmd-vs-wristband

# Full GPU retrain (~15 min on 1x H100)
python -m benchmarks.run text --preset angular-mmd-vs-wristband --hf-anchors split_a
```

## Limits
- `FullWristbandRefLoss` is our 5-image truncated-kernel re-implementation (`docs/losses/angular-log-mmd.md`) and does not refute the original paper's own training recipe.
- Single seed (`42`) per arm.
- **Retraction notice:** The 4 `scratch-*` runs in this directory were trained at `lr = 1e-3, warmup = 5%` (under-converged for 12-layer post-LN `BERT-small` from scratch) and have been marked `"status": "retracted"` in `run.json`; all 6 `warm-*` runs remain active. Converged from-scratch `Angular Log-MMD` vs. `Wristband` runs (`lr = 3e-4, warmup = 10%`) live in `text-scratch-b32-singularity`.
