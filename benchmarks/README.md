# Reproducible Benchmarks for `stable-ssl-losses`

This directory contains the isolated, reproducible benchmark suites backing the empirical numbers in [`README.md`](../README.md) and [`docs/losses/`](../docs/losses/).

The core library (`losses/`) stays strictly **PyTorch-only** (`pip install -e .`). All heavier benchmark dependencies (`timm`, `torchvision`, `transformers`, `datasets`, `aionoscope-fsm`) live strictly inside this isolated sub-project (`benchmarks/pyproject.toml`), and no large datasets or checkpoints are committed to Git.

---

## 1. Installation

Install the core library first, then whichever benchmark suites you want to run:

```bash
# 1. Core library (torch only)
pip install -e .

# 2. Choose one or more benchmark suites
pip install -e "benchmarks[events]"   # Zero downloads — installs langotime/aionoscope-fsm
pip install -e "benchmarks[vision]"   # ImageNette v2, Galaxy10 DECaLS, readout forensics
pip install -e "benchmarks[text]"     # Warm-start BERT-base & scratch BERT-small
pip install -e "benchmarks[all,dev]"  # Everything + pytest/ruff
```

---

## 2. Four Reproduction Tiers

| Tier | Purpose | Compute Budget | Command |
| :--- | :--- | :--- | :--- |
| **Tier 0 — Smoke (`verify`)** | End-to-end install, numerical & pipeline check | `< 2 min` (CPU) | `python -m benchmarks.run smoke` |
| **Tier 1 — Quick (`demo`)** | Reproduce headline failure mechanisms live | `~5–15 min/suite` (1 GPU) | `python -m benchmarks.run events --preset quick-layerwise` |
| **Tier 2 — Replay (`replay`)** | Recompute frozen readouts & forensics without retraining | `~2–35 min` (1 GPU) | `python -m benchmarks.run vision --preset replay-imagenette-forensics --hf-checkpoint imagenette-logdet-snr-s42` |
| **Tier 3 — Full (`retrain`)** | Full 400-epoch / 5k-step / 10k-step matrix | Hours (`~16.5 H100h` for full Vision matrix) | `python -m benchmarks.run vision --preset imagenette-400ep` |

Pass `--dry-run` to any command to inspect required downloads, estimated compute, and planned arms before starting.

> [!WARNING]
> **Do not use gradient accumulation (`--grad-accum-steps > 1`) on 24 GB GPUs!**
> Anti-collapse SSL objectives (`MMSE-LW`, `Log-Det SNR`, `CC-PR`, `SIGReg`, `VISReg`, `Shared Gaussianization`) compute batch-level covariances, U-statistics, or quantiles per forward call. Splitting a batch via gradient accumulation changes the effective batch size seen by the loss and invalidates comparisons. Use **`--activation-checkpointing`** instead.

---

## 3. Claim-to-Reproduction Index

| Published Claim (`README.md`) | Suite & Preset | Reference Artifact / External Data |
| :--- | :--- | :--- |
| **Event streams:** `99.9%` view retrieval with final-layer rare-factor erasure (`99% → 17–79%`) vs. `L2` recovery (`95.3–95.5%`) | `events --preset full-5k-symmetric` | Zero external downloads ([`langotime/aionoscope-fsm`](https://github.com/langotime/aionoscope-fsm)) |
| **Balanced images (`ImageNette`):** `Shared Gaussianization` (`90.75%`) ties `SIGReg` (`91.02%`) with zero `λ`; `MMSE-LW` (`89.02%`) plateaus late | `vision --preset imagenette-400ep` | Upstream Fast.ai `imagenette2-160.tgz` (`~99 MB`) |
| **Long-tail images (`Galaxy10`):** `Spherical log-SWD` (`79.11%` F1, `0` crashes) vs. `VISReg 4:1` (`80.92%` L2, `3/8` mid-run dips) | `vision --preset galaxy10-400ep` | Upstream HF `matthieulel/galaxy10_decals` (`15,962` train / `1,774` test) |
| **Frozen readout forensics:** 2-crop $C_w$ whitening lifts `Log-Det SNR` `+5.30 pp` & `CC-PR` `+6.64 pp`; pre-LN (`norm=False`) patch spikes | `vision --preset replay-imagenette-forensics` | Sanitized `safetensors` checkpoints on HF Hub (`langotime/stable-ssl-losses-vision-checkpoints`) |
| **Warm-start Text `BN` vs. `LN`:** `MMSE-LW` (`39.3%` vs. `39.4%`) vs. historical `SIGReg` (`-15.61 pp`, `100%` clip) | `text --preset warm-bn-ln` | HF Dataset `langotime/stable-ssl-losses-text` (`~10 MB`) + optional `langotime/stable-ssl-losses-text-anchors` |
| **Small-batch singularity (`B=32, V=8, D=256`):** `MMSE-LW` (`16.37%`) vs. unshrunk `MMSE` (`3.17%`) vs. `CC-PR exact_b1` (`14.06%`) | `text --preset scratch-b32-singularity` | Same as above |

Per-seed published reference metrics live in [`reference/published_results.json`](reference/published_results.json) and artifact manifests live in [`manifests/artifacts.json`](manifests/artifacts.json).

---

## 4. Important Reproducibility Details

1. **Historical Text `SIGReg` (`[0, 3]` half-range):** The public library default (`losses.SIGRegLoss`) integrates symmetrically over `[-3, 3]`, matching official `galilai-group/lejepa`. Historical Text benchmarks integrated over `[0, 3]` (`0.5×` regularizer scale). Because converting $\lambda_{\text{sym}} = \lambda_{\text{half}} / (2 - \lambda_{\text{half}})$ scales the total convex-combination loss by `4/3` at $\lambda = 0.5$ (affecting gradient clipping), `benchmarks/text/model.py` provides `HistoricalHalfRangeSIGRegLoss` strictly for historical Text replay.
2. **Dual Text Evaluation (Pure Text + Cross-Modal Anchors):** Every Text run automatically logs **pure text-only** retrieval (with exact `chance = k / N_gallery`), `step-0` untrained BERT, Bag-of-Words TF-IDF, and `RankMe`/`PR_c`. Passing `--anchor-npz-path` additionally runs the exact **cross-modal `R@10`** linear-alignment evaluation (`gallery = 1,024`, `chance = 0.98%`) using precomputed frozen anchors — no time-series foundation models need to be installed.
3. **Synthetic Text Corpus Provenance:** The ~20k multi-view (`V = 8`) text corpus was synthetically generated using Claude Haiku to paraphrase synthetic time-series dynamics across diverse registers. It is hosted externally on Hugging Face (`langotime/stable-ssl-losses-text`) with full generation metadata and provenance disclosures in its Dataset Card.
4. **External Cache & Offline Mode:** Downloads are stored outside the repository under `$STABLE_SSL_CACHE_DIR` (default `~/.cache/stable-ssl-losses`). Pass `--offline` after initial caching.

---

## 5. Verification

```bash
pytest -q benchmarks/tests/
ruff check benchmarks/
```
