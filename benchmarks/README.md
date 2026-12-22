# Reproducible Benchmarks & CPU Embedding Bank (`stable-ssl-losses`)

This directory contains the reproducible benchmark suites and lightweight **CPU Embedding Bank** backing [`README.md`](../README.md) and [`docs/losses/`](../docs/losses/).

The core library (`losses/`) stays strictly **PyTorch-only** (`pip install stable-ssl-losses`). All benchmark and analysis dependencies live in **PEP 735 `[dependency-groups]`** inside the single root [`pyproject.toml`](../pyproject.toml) (never shipped in the PyPI wheel), and no large datasets or checkpoints are committed to Git.

---

## 1. Installation (One `pyproject.toml`, Zero-PyTorch Laptop Analysis)

```bash
# Laptop CPU embedding analysis ONLY — ~60 MB, ZERO PyTorch, ZERO pandas/pyarrow!
# Requires pip >= 25.1 (or `uv sync --group analysis --no-install-project`)
pip install --group analysis

# Core library only (torch only)
pip install -e .

# Full benchmark suites (includes torch + suite dependencies)
pip install -e . --group events          # Zero downloads — installs langotime/aionoscope-fsm
pip install -e . --group vision          # ImageNette v2, Galaxy10 DECaLS, readout forensics
pip install -e . --group text            # Warm-start BERT-base & scratch BERT-small
pip install -e . --group all-benchmarks  # Everything
```

---

## 2. Analyzing Embeddings on a Laptop Without a GPU (`benchmarks/bank.py`)

Every experiment lives in one self-contained folder under `benchmarks/experiments/<exp_id>/`:
- `summary.md` — human report (question, setup, per-seed numbers + 95% CIs, limits)
- `<run_id>/run.json` — immutable training config, code commit, seed, and pinned HF checkpoint (`repo_id`, 40-char `hf_revision`, `checkpoint_sha256`)
- `<run_id>/<extract_id>.json` — immutable extraction manifest (`extract_code_commit`, `checkpoint_sha256`, `ordered_samples_sha256`, pinned HF `core.safetensors` / `crops.safetensors` / `patch500.safetensors` + `file_sha256`, readout metrics)

```python
from benchmarks.bank import list_runs, load

print(list_runs("imagenette-400ep"))
# Once embeddings are extracted and published for a run:
a, b = load("imagenette-400ep/logdet-snr-s42", "imagenette-400ep/ccpr-invd-s42")
X, Y, y = a["val/cls_l12_post_ln"], b["val/cls_l12_post_ln"], a.y("val")
```

`load()` enforces fail-closed checks automatically: full HF commit pinning (`token=False`), SHA-256 verification, `checkpoint_sha256` binding, decompressed canonical row-order verification across models, and retraction refusal.

---

## 3. Four Reproduction Tiers

| Tier | Purpose | Compute Budget | Command |
| :--- | :--- | :--- | :--- |
| **Tier 0 — Smoke (`verify`)** | End-to-end install, numerical & pipeline check | `< 2 min` (CPU) | `python -m benchmarks.run smoke` |
| **Tier 1 — Quick (`demo`)** | Reproduce headline failure mechanisms live | `~5–15 min/suite` (1 GPU) | `python -m benchmarks.run events --preset quick-layerwise` |
| **Tier 2 — Replay (`replay`)** | Recompute frozen readouts & forensics without retraining | `~2–35 min` (1 GPU) | `python -m benchmarks.run vision --preset replay-imagenette-forensics --hf-checkpoint imagenette-400ep/logdet-snr-s42` |
| **Tier 3 — Full (`retrain`)** | Full 400-epoch / 5k-step / 10k-step matrix | Hours (`~16.5 H100h` for full Vision matrix) | `python -m benchmarks.run vision --preset imagenette-400ep` |

Pass `--dry-run` to any command to inspect required downloads, estimated compute, and planned arms before starting.

> [!WARNING]
> **Do not use gradient accumulation (`--grad-accum-steps > 1`) on 24 GB GPUs!**
> Anti-collapse SSL objectives (`MMSE-LW`, `Log-Det SNR`, `CC-PR`, `SIGReg`, `VISReg`, `Shared Gaussianization`) compute batch-level covariances, U-statistics, or quantiles per forward call. Splitting a batch via gradient accumulation changes the effective batch size seen by the loss and invalidates comparisons. Use **`--activation-checkpointing`** instead.

---

## 4. Claim-to-Reproduction Index

| Published Claim (`README.md`) | Suite & Preset / Experiment | Reference Artifact / External Data |
| :--- | :--- | :--- |
| **Event streams:** `99.9%` view retrieval with final-layer rare-factor erasure (`99% → 17–79%`) vs. `L2` recovery (`95.3–95.5%`) | `events --preset full-5k-symmetric` | Zero external downloads ([`langotime/aionoscope-fsm`](https://github.com/langotime/aionoscope-fsm)) |
| **Balanced images (`ImageNette`):** `Shared Gaussianization` (`90.75%`) ties `SIGReg` (`91.02%`) with zero `λ`; `MMSE-LW` (`89.02%`) plateaus late | [`experiments/imagenette-400ep/summary.md`](experiments/imagenette-400ep/summary.md) · `vision --preset imagenette-400ep` | Upstream Fast.ai `imagenette2-160.tgz` (`~99 MB`) + 20 pinned `safetensors` checkpoints on HF Hub |
| **Long-tail images (`Galaxy10`):** `Spherical log-SWD` (`79.11%` F1, `0` crashes) vs. `VISReg 4:1` (`80.92%` L2, `3/8` mid-run dips) | `vision --preset galaxy10-400ep` | Upstream HF `matthieulel/galaxy10_decals` (`15,962` train / `1,774` test) |
| **Frozen readout forensics:** 2-crop $C_w$ whitening lifts `Log-Det SNR` `+5.30 pp` & `CC-PR` `+6.64 pp`; pre-LN (`norm=False`) patch spikes | `vision --preset replay-imagenette-forensics --hf-checkpoint imagenette-400ep/logdet-snr-s42` | Sanitized `safetensors` checkpoints on HF Hub (`langotime/stable-ssl-losses-vision-checkpoints`) |
| **Warm-start Text `BN` vs. `LN`:** `MMSE-LW` (`39.3%` vs. `39.4%`) vs. historical `SIGReg` (`-15.61 pp`, `100%` clip) | `text --preset warm-bn-ln --hf-anchors split_a` | HF Dataset `langotime/stable-ssl-losses-text` (`1.56 MB`) + `langotime/stable-ssl-losses-text-anchors` |
| **Small-batch singularity (`B=32, V=8, D=256`):** `MMSE-LW` (`16.37%`) vs. unshrunk `MMSE` (`3.17%`) vs. `CC-PR exact_b1` (`14.06%`) | `text --preset scratch-b32-singularity --hf-anchors split_a` | Same as above |

---

## 5. Adding a New Experiment or Extraction (Append-Only, Zero Merge Conflicts)

1. Run training / canonical `fp32` extraction (`benchmarks/extract.py`, which scatters rows by explicit `row_idx` with `autocast=False` and `allow_tf32=False`).
2. Publish safetensors to Hugging Face (your own repo or `langotime/stable-ssl-losses-embeddings`):
   ```bash
   python -m benchmarks.publish /tmp/out_ext --run imagenette-400ep/logdet-snr-s42 --extract-id fp32-v1
   ```
3. Add or update `benchmarks/experiments/<exp_id>/summary.md` and open a PR containing only new files.

---

## 6. Verification

```bash
pytest -q tests/ benchmarks/tests/
ruff check losses tests scripts benchmarks
```
