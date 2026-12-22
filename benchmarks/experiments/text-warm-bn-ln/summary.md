# Experiment: Warm-Start Text SSL Across `BN`/`LN` and Batch Size (`BERT-base`)

- **Question:** How do spherical log-coupled losses (`CC-PR`, `Spherical log-SWD`, `Spherical log-SIGReg`) and Gaussian-matching objectives (`SIGReg`, `Fixed-Scale SIGReg`, `VISReg`, `Euclidean log-SIGReg`) behave when adapting pretrained `BERT-base` across projector normalization (`BatchNorm` vs. `LayerNorm`) and batch size (`B = 128` vs. `B = 32`)?
- **Setup:** Pretrained `google-bert/bert-base-uncased` (`12L/768d`, `[CLS]` pooling, 3-layer MLP `[2048, 2048, 256]`), synthetic multi-view paraphrase corpus (`langotime/stable-ssl-losses-text`, `V = 8` views), 14 configurations × 2 seeds (`42`, `43`) = **28 sanitized checkpoints**.
- **Artifacts:**
  - Checkpoints (`"train_code_commit": "private-pre-release"`): 28 sanitized `safetensors` in `langotime/stable-ssl-losses-text-checkpoints` @ `21f8b6cfc88e893ccc57e571496b306b2af879a6`.
  - CPU Embedding Bank (`fp32-v1`, `extract_code_commit`: `76f7781d`): all 28 runs published in `langotime/stable-ssl-losses-embeddings` (split `text-eval-v1`: 13 splits covering `split_a` and `split_b` fit/val/test/counterfactual).

## Zero-PyTorch CPU Bank Replay (`2,000`-Pair Ridge Fit / `1,024` Test Gallery, Chance `0.98%`)

| Seed-42 Run | `split_a` Canonical R@10 | `split_b` Canonical R@10 | Pure-Text Cross-Register R@10 | `BB RankMe` | `Proj RankMe` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ccpr-invd-bn-b128-s42` | **94.63%** | **70.41%** | 67.97% | 168.8 | 203.1 |
| `ccpr-invd-ln-b128-s42` | **94.63%** | 65.33% | 63.28% | 273.4 | 209.3 |
| `sph-log-swd-bn-b128-s42` | **94.53%** | 69.24% | 67.77% | 158.6 | 113.3 |
| `sph-log-sigreg-bn-b128-s42` | 87.01% | 68.95% | 70.02% | 138.7 | 108.9 |
| `ccpr-0p01-ln-b32-s42` | **84.28%** | 62.40% | 42.48% | 288.4 | 177.6 |
| `ccpr-invd-ln-b32-s42` *(over-reg `1/D`)* | 52.15% (`-32.1 pp`) | 51.17% | 28.42% | 339.0 | 189.7 |
| `visreg-l0p85-bn-b128-s42` | 75.00% | 68.85% | 75.20% | 94.6 | 62.3 |
| `euclid-log-sigreg-bn-b128-s42` | 58.69% (`-28.3 pp` vs. spherical) | 61.04% | 41.50% | 144.3 | 74.4 |
| `sigreg-bn-b32-s42` | 49.51% | 61.13% | 52.73% | 54.7 | 16.2 |

## Zero-PyTorch CPU Replay

```bash
pip install --group analysis
python benchmarks/examples/cpu_analysis.py --experiments text-warm-bn-ln
```

## Limits
- Cross-modal R@10 values above use the full `2,000`-pair Ridge fit (`1,024`-pair val selection, `1,024`-item test gallery) against the public frozen time-series anchors (`langotime/stable-ssl-losses-text-anchors`); absolute values differ from smaller-budget (`~300–782`-pair) alignment probes reported in `README.md`, while relative rankings align cleanly.
- Trained on a domain-specific synthetic paraphrase corpus (Claude Haiku origin; see HF Dataset Card).
