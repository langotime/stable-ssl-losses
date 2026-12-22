# Experiment: 20k-Step From-Scratch `LayerNorm` Text SSL (`Spherical log-SWD` vs. `Spherical log-SIGReg`)

- **Question:** Across 9 distinct multi-view corpus and batching families trained from scratch for `20,000` steps under `LayerNorm`, does zero-clamping-free `Spherical log-SWD` sustain higher effective rank and downstream cross-modal / cross-register retrieval than `Spherical log-SIGReg`?
- **Setup:** Randomly initialized 12-layer 384d `BERT-small` (`[CLS]` pooling, 3-layer `LayerNorm` MLP `[2048, 2048, 256]`), `B = 128`, `20,000` steps, `p = 0.5`, `log_eps = 0.01`, `M = 1024`, 9 corpus/batching families × 2 losses (`Spherical log-SWD`, `Spherical log-SIGReg`) × 2 seeds (`42`, `43`) = **36 sanitized checkpoints**.
- **Artifacts:**
  - Checkpoints (`"train_code_commit": "private-pre-release"`): 36 sanitized `safetensors` in `langotime/stable-ssl-losses-text-checkpoints` @ `34b3be4756b3f65b4132292518946b9c839b5ce2`.
  - CPU Embedding Bank (`fp32-v1`, `extract_code_commit`: `76f7781d`): all 36 runs published in `langotime/stable-ssl-losses-embeddings` (split `text-eval-v1`).

## Zero-PyTorch CPU Bank Replay (Representative Seed-42 Pairs, `N = 1,024`, Chance `0.98%`)

| Corpus Family | Loss | `split_a` R@10 | `split_b` R@10 | Pure-Text Cross-Reg R@10 | `BB RankMe` | `Proj RankMe` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `base-20k` | **`Spherical log-SWD`** | **9.67%** | **15.72%** | **27.83%** | **86.1** | 48.2 |
| `base-20k` | `Spherical log-SIGReg` | 5.96% | 11.43% | 17.29% | 59.2 | 40.7 |
| `all-axes-singletons-50pct` | **`Spherical log-SWD`** | **11.82%** | **18.46%** | **29.59%** | **92.2** | 50.7 |
| `all-axes-singletons-50pct` | `Spherical log-SIGReg` | 6.93% | 9.57% | 14.94% | 73.9 | 44.7 |
| `all-axes-samebatch-50pct` | **`Spherical log-SWD`** | **14.55%** | **18.55%** | **25.78%** | **80.0** | 46.7 |
| `all-axes-samebatch-50pct` | `Spherical log-SIGReg` | 5.08% | 13.18% | 16.80% | 57.8 | 35.9 |

Across every replayed family, `Spherical log-SWD` retained higher backbone effective rank (`+18` to `+27` `RankMe`) and outperformed `Spherical log-SIGReg` by `+3.7` to `+9.5 pp` on `split_a` R@10, `+4.3` to `+8.9 pp` on `split_b` R@10, and `+9.0` to `+14.7 pp` on pure-text cross-register retrieval.

## Zero-PyTorch CPU Replay

```bash
pip install --group analysis
python benchmarks/examples/cpu_analysis.py --experiments text-scratch-20k-ln
```

## Limits
- Trained on synthetic multi-view time-series descriptions (`BERT-small` 12L/384d from scratch, 20k steps); external generalization to web-scale natural-language corpora is not tested here.
