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
pip install -e . --group vision          # ImageNette v2, Galaxy10 DECaLS, readout forensics
pip install -e . --group text            # Warm-start BERT-base & scratch BERT-small
pip install -e . --group all-benchmarks  # Everything
```

---

## 2. Analyzing 136 Published Models on a Laptop Without a GPU (`benchmarks/bank.py`)

Every experiment lives in one self-contained folder under `benchmarks/experiments/<exp_id>/`:
- `summary.md` — human report (question, setup, CPU replay numbers, limits)
- `<run_id>/run.json` — immutable training config, code commit, seed, and pinned HF checkpoint (`repo_id`, 40-char `hf_revision`, `checkpoint_sha256`)
- `<run_id>/fp32-v1.json` — immutable canonical IEEE `fp32` (`autocast=False`, `allow_tf32=False`, zero `BF16`) extraction manifest (`extract_code_commit`, `checkpoint_sha256`, `ordered_samples_sha256`, pinned HF `safetensors` + `file_sha256`)

```python
from benchmarks.bank import list_runs, list_extractions, load

print(len(list_runs()), len(list_extractions()))  # 136 runs, 136 fp32-v1 extractions
a, b = load("imagenette-400ep/logdet-snr-s42", "imagenette-400ep/ccpr-invd-s42")
X, Y, y = a["val/cls_l12_post_ln"], b["val/cls_l12_post_ln"], a.y("val")
```

Run the ready-made **zero-PyTorch** CPU replay script across any published experiment:

```bash
python benchmarks/examples/cpu_analysis.py --experiments imagenette-400ep galaxy10-400ep text-paramfree-sweep
```

`load()` enforces fail-closed checks automatically: full HF commit pinning (`token=False`), SHA-256 verification, `checkpoint_sha256` binding, decompressed canonical row-order verification across models, and retraction refusal.

---

## 3. Published Experiments Catalog (136 Checkpoints + 136 `fp32-v1` Extractions)

All checkpoints and canonical `fp32` embeddings are publicly hosted on Hugging Face Hub (`langotime/stable-ssl-losses-vision-checkpoints`, `langotime/stable-ssl-losses-text-checkpoints`, `langotime/stable-ssl-losses-embeddings`, `langotime/stable-ssl-losses-text`, `langotime/stable-ssl-losses-text-anchors`):

| Experiment (`benchmarks/experiments/`) | Modality & Backbone | Runs & Extractions | Training Provenance | Headline Question Answered |
| :--- | :--- | :---: | :---: | :--- |
| [**`imagenette-400ep`**](experiments/imagenette-400ep/summary.md) | Vision (`ViT-S/8`, 400 ep) | 20 / 20 (`core+crops+patch500`) | Pre-release | Balanced images (`Shared Gaussianization` ties `SIGReg` zero-`λ`; 2-crop $C_w$ lifts `CC-PR` `+6.75 pp` & `Log-Det SNR` `+5.17 pp`; pre-LN spikes) |
| [**`galaxy10-400ep`**](experiments/galaxy10-400ep/summary.md) | Vision (`ViT-S/8`, 400 ep) | 14 / 14 (`core+crops+patch500`) | Pre-release | Imbalanced long-tail images (`Spherical log-SWD` `79.11%` Macro-F1 & [online drawdowns above 10 pp](../docs/losses/visreg.md#online-probe-history) in 0/2 `Spherical log-SWD`, 4/4 `VISReg` and 2/2 `SIGReg` runs) |
| [**`text-warm-bn-ln`**](experiments/text-warm-bn-ln/summary.md) | Text (`BERT-base` warm) | 28 / 28 (`text-eval-v1`) | Pre-release | `BN` vs. `LN` & `B = 128` vs. `32` across spherical & Gaussian losses (`CC-PR`, `Spherical log-SWD/SIGReg`, `VISReg`, `SIGReg`, `Euclidean log-SIGReg`) |
| [**`text-scratch-20k-ln`**](experiments/text-scratch-20k-ln/summary.md) | Text (`BERT-small` 20k `LN`) | 36 / 36 (`text-eval-v1`) | Pre-release | 9 corpus/batching families × 2 seeds: `Spherical log-SWD` beats `Spherical log-SIGReg` consistently (`+3.7–9.5 pp` R@10, higher rank) |
| [**`text-paramfree-sweep`**](experiments/text-paramfree-sweep/summary.md) | Text (`BERT-base` & `small`) | 16 / 16 (`text-eval-v1`) | Public `76f7781` | Zero-`λ` `MMSE-LW` (`94.7/94.0%`, `0%` clip) & `Log-Det SNR` vs. `Shared Gaussianization` (`58.4 → 13.6%`) & `SIGReg` (`82.3 → 33.5%`, `100%` clip); unshrunk MMSE rank-1 collapse at `B=32` |
| [**`text-ccpr-floor`**](experiments/text-ccpr-floor/summary.md) | Text (`BERT-base` & `small`) | 12 / 12 (`text-eval-v1`) | Public `76f7781` | 6 `CC-PR` floors at `B=32 < D=256` (`exact_b1` `89.65%` vs. `inv_d` `32.71%`, `+56.9 pp`, clip `100% → 22%`) |
| [**`text-angular-mmd-vs-wristband`**](experiments/text-angular-mmd-vs-wristband/summary.md) | Text (`BERT-base` & `small`) | 10 / 10 (`text-eval-v1`) | Public `76f7781` | Deterministic `Angular Log-MMD` (`94.73%` `BN` vs. `70.51%` `LN`) vs. 5-image radial+angular Wristband (`22.75%`, `99.6%` clip) |

---

## 4. Four Reproduction Tiers

| Tier | Purpose | Compute Budget | Command |
| :--- | :--- | :--- | :--- |
| **Tier 0 — Smoke (`verify`)** | End-to-end install, numerical & pipeline check | `< 2 min` (CPU) | `python -m benchmarks.run smoke` |
| **Tier 1 — CPU Bank (`analyze`)** | Reproduce frozen linear, $C_w$ k-NN, pre-LN spikes & cross-modal R@10 | Seconds–minutes (**CPU, zero `torch`**) | `python benchmarks/examples/cpu_analysis.py --experiments text-paramfree-sweep` |
| **Tier 2 — GPU Replay (`replay`)** | Re-extract or run full GPU forensics from pinned HF checkpoints | `~2–15 min` (1 GPU) | `python -m benchmarks.run vision --preset replay-imagenette-forensics --hf-checkpoint imagenette-400ep/logdet-snr-s42` |
| **Tier 3 — Full (`retrain`)** | Retrain Text presets (`15–30 min`) or full 400-epoch Vision (`~16.5 H100h`) | Minutes–hours (1 GPU) | `python -m benchmarks.run text --preset paramfree-sweep --hf-anchors split_a` |

Pass `--dry-run` to any `benchmarks.run` command to inspect required downloads, estimated compute, and planned arms before starting.

> [!WARNING]
> **Do not use gradient accumulation (`--grad-accum-steps > 1`) on 24 GB GPUs!**
> Anti-collapse SSL objectives (`MMSE-LW`, `Log-Det SNR`, `CC-PR`, `SIGReg`, `VISReg`, `Shared Gaussianization`) compute batch-level covariances, U-statistics, or quantiles per forward call. Splitting a batch via gradient accumulation changes the effective batch size seen by the loss and invalidates comparisons. Use **`--activation-checkpointing`** instead.

---

## 5. Adding a New Experiment or Extraction (Append-Only, Zero Merge Conflicts)

1. Run training / canonical `fp32` batch extraction (`python -m benchmarks.extract vision|text --batch-manifest ...`, which scatters rows by explicit `row_idx` with `autocast=False` and `allow_tf32=False`).
2. Publish safetensors to Hugging Face (single run or atomic batch via `--batch-manifest`):
   ```bash
   python -m benchmarks.publish /tmp/out_ext --run imagenette-400ep/logdet-snr-s42 --extract-id fp32-v1
   ```
3. Add `benchmarks/experiments/<exp_id>/summary.md` and open a PR containing only new files.

---

## 6. Verification

```bash
pytest -q tests/ benchmarks/tests/
ruff check losses tests scripts benchmarks
```
