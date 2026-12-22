# Experiment: `CC-PR` Batch-Aware Floor Comparison at `B < D` (Public Code)

- **Question:** On small-batch `LayerNorm` runs where $B = 32 < D = 256$, how much does switching from the dimension-only `1/D` floor to analytical batch-aware floors (`exact_b1 = 1/(B-1)`, `inv_min_bd = 1/min(B,D)`, `const_tan_bd`, `inv_sqrt_bd`, `0.01`) reduce gradient clipping and recover cross-modal retrieval?
- **Setup:** Exact preset `text.ccpr-floor` in [`benchmarks/configs/presets.yaml`](../../configs/presets.yaml) (`train_code_commit`: `76f7781d`), 6 floors × (`warm_base` 1,000 steps, `scratch_small` 1,500 steps) at `B = 32, D = 256, LN` (`seed = 42`, 12 runs total).
- **Artifacts:**
  - Checkpoints (`train_code_commit`: `76f7781d58fd6e57f191d4df79509d23501bf26a`): 12 sanitized `safetensors` in `langotime/stable-ssl-losses-text-checkpoints` @ `778548019efb37b6b7ca9081c990a5a6bffc1a91`.
  - CPU Embedding Bank (`fp32-v1`, `extract_code_commit`: `76f7781d`): all 12 runs published in `langotime/stable-ssl-losses-embeddings` @ `3033533acc2ed451f89547129c91c611c835de7b`.

## Zero-PyTorch CPU Bank Replay — Warm-Start `LN B = 32` (`N = 1,024`, Chance `0.98%`)

| Floor Mode | Formula at `(B=32, D=256)` | `split_a` R@10 | Delta vs. `1/D` | `split_b` R@10 | Pure-Text R@10 | Clip Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exact_b1`** *(shipped default)* | `1/31 ≈ 0.0323` | **89.65%** | **`+56.94 pp`** | **68.16%** | 48.14% | **22.1%** |
| **`const_tan_bd`** | `0.0182` | **87.21%** | **`+54.50 pp`** | 61.43% | 40.04% | 49.6% |
| **`inv_min_bd`** | `1/32 = 0.03125` | **86.72%** | **`+54.01 pp`** | **68.16%** | **50.49%** | **23.5%** |
| **`inv_sqrt_bd`** | `1/√(8192) ≈ 0.0110` | 72.07% | `+39.36 pp` | 58.30% | 29.49% | 99.7% |
| **`0.01`** | `0.0100` | 64.45% | `+31.74 pp` | 56.15% | 27.64% | 100.0% |
| **`inv_d`** *(baseline heuristic)* | `1/256 ≈ 0.0039` | 32.71% | `0.00 pp` | 45.21% | 17.09% | 100.0% |

## Reproduce (CPU Replay or Full GPU Retrain)

```bash
# Laptop CPU replay (zero PyTorch)
python benchmarks/examples/cpu_analysis.py --experiments text-ccpr-floor

# Full GPU retrain (~15 min on 1x H100)
python -m benchmarks.run text --preset ccpr-floor --hf-anchors split_a
```

## Limits
- Single seed (`42`) per arm.
- **Retraction notice:** The 6 `scratch-*` runs in this directory were trained at `lr = 1e-3, warmup = 5%` (under-converged for 12-layer post-LN `BERT-small` from scratch) and have been marked `"status": "retracted"` in `run.json`; all 6 `warm-*` runs remain active. Converged from-scratch `CC-PR` floor comparisons (`lr = 3e-4, warmup = 10%`) live in `text-scratch-b32-singularity`.
