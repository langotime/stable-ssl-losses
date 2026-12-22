# Reproducible Benchmarks & CPU Embedding Bank (`stable-ssl-losses`)

This directory contains the reproducible benchmark suites and lightweight **CPU Embedding Bank** backing [`README.md`](../README.md) and [`docs/losses/`](../docs/losses/).

The core library (`losses/`) stays strictly **PyTorch-only** (`pip install stable-ssl-losses`). All benchmark and analysis dependencies live in **PEP 735 `[dependency-groups]`** inside the single root [`pyproject.toml`](../pyproject.toml) (never shipped in the PyPI wheel), and no large datasets or checkpoints are committed to Git.

For new synthetic Track B text experiments use [Dataset v2](text/dataset-v2.md) for the joint training and evaluation split, offline verification and usage.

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

## 2. Analyzing 209 Active Published Models on a Laptop Without a GPU (`benchmarks/bank.py`)

Every experiment lives in one self-contained folder under `benchmarks/experiments/<exp_id>/`:
- `summary.md` — human report (question, setup, CPU replay numbers, limits)
- `<run_id>/run.json` — immutable training config, code commit, seed, and pinned HF checkpoint (`repo_id`, 40-char `hf_revision`, `checkpoint_sha256`)
- `<run_id>/fp32-v1.json` — immutable canonical IEEE `fp32` (`autocast=False`, `allow_tf32=False`, zero `BF16`) extraction manifest (`extract_code_commit`, `checkpoint_sha256`, `ordered_samples_sha256`, pinned HF `safetensors` + `file_sha256`)

```python
from benchmarks.bank import list_runs, list_extractions, load

print(len(list_runs()), len(list_extractions()))  # 209 active runs (225 incl. 16 retracted)
a, b = load("imagenette-400ep/logdet-snr-s42", "imagenette-400ep/ccpr-invd-s42")
X, Y, y = a["val/cls_l12_post_ln"], b["val/cls_l12_post_ln"], a.y("val")
```

Run the ready-made **zero-PyTorch** CPU replay script across any published experiment:

```bash
python benchmarks/examples/cpu_analysis.py --experiments imagenette-400ep galaxy10-400ep text-paramfree-sweep
```

`load()` enforces fail-closed checks automatically: full HF commit pinning (`token=False`), SHA-256 verification, `checkpoint_sha256` binding, decompressed canonical row-order verification across models, and retraction refusal.

---

## 3. Published Experiments Catalog (11 Experiments, 209 Active / 225 Total Checkpoints & `fp32-v1` Extractions — 10/10 Losses)

All checkpoints and canonical `fp32` embeddings are publicly hosted on Hugging Face Hub (`langotime/stable-ssl-losses-vision-checkpoints`, `langotime/stable-ssl-losses-text-checkpoints`, `langotime/stable-ssl-losses-embeddings`, `langotime/stable-ssl-losses-text`, `langotime/stable-ssl-losses-text-anchors`):

| Experiment (`benchmarks/experiments/`) | Modality & Backbone | Active / Total Runs | Training Provenance | Headline Question Answered |
| :--- | :--- | :---: | :---: | :--- |
| [**`imagenette-400ep`**](experiments/imagenette-400ep/summary.md) | Vision (`ViT-S/8`, 400 ep) | 20 / 20 (`core+crops+patch500`) | Pre-release | Balanced images (`Shared Gaussianization` ties `SIGReg` zero-`λ`; 2-crop $C_w$ lifts `CC-PR` `+6.75 pp` & `Log-Det SNR` `+5.17 pp`; pre-LN spikes) |
| [**`galaxy10-400ep`**](experiments/galaxy10-400ep/summary.md) | Vision (`ViT-S/8`, 400 ep) | 14 / 14 (`core+crops+patch500`) | Pre-release | Imbalanced long-tail images (`Spherical log-SWD` `79.11%` Macro-F1 & [online drawdowns above 10 pp](../docs/losses/visreg.md#online-probe-history) in 0/2 `Spherical log-SWD`, 4/4 `VISReg` and 2/2 `SIGReg` runs) |
| [**`text-warm-bn-ln`**](experiments/text-warm-bn-ln/summary.md) | Text (`BERT-base` warm) | 28 / 28 (`text-eval-v1`) | Pre-release | `BN` vs. `LN` & `B = 128` vs. `32` across spherical & Gaussian losses (`CC-PR`, `Spherical log-SWD/SIGReg`, `VISReg`, `SIGReg`, `Euclidean log-SIGReg`) |
| [**`text-warm-controls-and-sweeps`**](experiments/text-warm-controls-and-sweeps/summary.md) | Text (`BERT-base` warm) | 30 / 30 (`text-eval-v1`) | Pre-release | Pure `MLM-only` control (`2.59%`, projector-free), `VISReg` & `Fixed-Scale SIGReg` $\lambda$-sweeps (`B=128/32`), `log_eps=0.004`, `Euclidean log-SIGReg B=32` |
| [**`text-scratch-20k-ln`**](experiments/text-scratch-20k-ln/summary.md) | Text (`BERT-small` 20k `LN`) | 36 / 36 (`text-eval-v1`) | Pre-release | 9 corpus/batching families × 2 seeds: `Spherical log-SWD` beats `Spherical log-SIGReg` consistently (`+3.7–9.5 pp` R@10, higher rank) |
| [**`text-paramfree-sweep`**](experiments/text-paramfree-sweep/summary.md) | Text (`BERT-base` warm) | 10 / 16* (`text-eval-v1`) | Public `76f7781` | Zero-`λ` `MMSE-LW` (`94.7/94.0%`, `0%` clip) & `Log-Det SNR` vs. `Shared Gaussianization` (`58.4 → 13.6%`) & `SIGReg` (`82.3 → 33.5%`, `100%` clip) |
| [**`text-ccpr-floor`**](experiments/text-ccpr-floor/summary.md) | Text (`BERT-base` warm) | 6 / 12* (`text-eval-v1`) | Public `76f7781` | 6 `CC-PR` floors at `B=32 < D=256` (`exact_b1` `89.65%` vs. `inv_d` `32.71%`, `+56.9 pp`, clip `100% → 22%`) |
| [**`text-angular-mmd-vs-wristband`**](experiments/text-angular-mmd-vs-wristband/summary.md) | Text (`BERT-base` warm) | 6 / 10* (`text-eval-v1`) | Public `76f7781` | Deterministic `Angular Log-MMD` (`94.73%` `BN` vs. `70.51%` `LN`) vs. 5-image radial+angular Wristband (`22.75%`, `99.6%` clip) |
| [**`text-scratch-b32-singularity`**](experiments/text-scratch-b32-singularity/summary.md) | Text (`BERT-small` & `base`) | 19 / 19 (`text-eval-v1`) | Public `f625608` | Converged `lr=3e-4` small-batch singularity (`MMSE-LW` `90.23%` vs. `Unshrunk MMSE` `0.98%` rank-1 collapse), scratch `CC-PR` floors, `Angular Log-MMD` vs. `Wristband`, & **`InfoNCE`** (`92.7%` `BN` / `77.3%` `LN` warm, `83.6%` scratch) |
| [**`text-ccpr-width-batch-scaling`**](experiments/text-ccpr-width-batch-scaling/summary.md) | Text (`BERT-small` scratch) | 16 / 16 (`text-eval-v1`) | Public `f625608` | `CC-PR` width (`D=64/256/1024`) × batch (`B=32/128/512`) × `BN`/`LN`: `exact_b1` hits `93.85%` at `D=1024, B=32` (`+59.9 pp` over `1/D`); `BN` collapses at `D/B ≥ 8` |
| [**`text-spherical-p-flip`**](experiments/text-spherical-p-flip/summary.md) | Text (`BERT-base` vs. `small`) | 24 / 24 (`text-eval-v1`) | Public `f625608` | 2-seed initialization sign flip across `p ∈ {0.15, 0.25, 0.5}`: warm-start favors `p=0.5` (`93.8/89.8%`), from-scratch `BN` flips to `p=0.25` (`77.5/84.1%`, `+17.7/+29.2 pp`) |

*\*16 under-converged `lr = 1e-3` from-scratch runs from early Wave-3 presets are marked `"status": "retracted"` in their `run.json` manifests (excluded from `list_runs()` / `load()` by default) and superseded by `text-scratch-b32-singularity` (`lr = 3e-4, warmup = 10%`).*

---

### Analytical projector study

Start with [the text study](configs/text-analytical-projectors.yaml) and the [verified Dataset v2 release](https://github.com/langotime/stable-ssl-losses/blob/8aa5b8c6b649f3b4f8f416f00490cebaac109f12/benchmarks/text/dataset-v2.md). Compare the [spectral predictions](../docs/projector-theory.md#8-can-we-compute-the-head-before-training) for reconstruction, one-step utility and subspace stability. Then compare frozen encoder retrieval after MMSE-LW training against a random orthogonal head of equal rank. Rank technical queries against the full plain-language gallery before reporting familiar and novel combinations separately.

Use the [dedicated runner](text/projectors.py) with the benchmark dependencies and a CUDA GPU. Point `DATASET` at the unpacked release and `OUT` at a fresh persistent directory for this study. Cache the pinned BERT model and tokenizer before running offline.

```bash
set -e
for stage in verify diagnostics train val test; do
  python -m benchmarks.text.projectors "$stage" --dataset-v2 "$DATASET" --output "$OUT"
done
```

Repeat the loop with the same inputs, revision and output directory after an interruption. Keep resume files and evaluation caches private. For a CPU integration check, append `--smoke` to **every** invocation and use a separate directory. This uses the verified release and real tokenizer with a tiny random encoder and cannot test the scientific predictions.

`diagnostics` saves the spectral design and one-step measurements. `train` runs short pilots followed by the full comparisons. Validation precedes test. `results.json` summarizes the paired reconstruction and retrieval differences, conditional on the trained models and gallery. Secondary geometric controls, pilot uncertainty and scientific interpretation require separate analysis.

Use only the verified `training/ssl.jsonl` for neural training and selection of spectral directions. The historical corpus, the last-512 split and old checkpoints are ineligible. Review text results before considering an ImageNette replication. No image jobs are scheduled.

### Crop generation and loss anchors

For new comparisons, use `python -m benchmarks.run text --preset global-anchors --dry-run` or replace `text` with `vision`. Both [presets](configs/presets.yaml) set `loss_kwargs.n_global` to the global crop count for all six supported losses (text 2, vision 4). Use `two-anchors` for the matched vision ablation. In text it aliases the baseline. Existing presets retain their original choices. To reproduce a published run, use its recorded training revision and settings, including the learning rate and warmup. Check the run's status before interpreting a result.

**Two different counts.** The [text sampler](text/train_and_eval.py) shuffles the paraphrase pool per object, emits views in view-major order and uses `n_global_views` for the first long crops (normally two of eight). The hash-tokenized smoke path skips cropping. [Vision](vision/train_and_eval.py) produces four global training crops by default. The [encoder](vision/model.py) transposes the projected batch to $(V,B,D)$ in crop order. The two-crop evaluation loader is independent of training. Both runners pass only `loss_kwargs` into the criterion. Choosing two loss anchors for vision leaves the other two crops global.

| Loss | What the first $G$ views do |
| --- | --- |
| SIGReg, VISReg | Form the mean target for MSE over **all** views. Gradients also flow through the mean. |
| CC-PR, Angular Log-MMD, spherical log-SIGReg, spherical log-SWD | Anchor ordered pairs against every other view of the object, excluding self. Regularization still covers all views. |
| MMSE-LW, LogDet-SNR | Use all views for within-object and between-object scatter. No anchor option. |
| Shared Gaussianization | Uses the all-view centroid of normalized directions. No anchor option. |
| InfoNCE | Every row is an anchor with all other views of its object as positives. No anchor option. |

For two global and six local crops the [coherence sum](../losses/_common.py) with $G=8$ gives global–global, mixed and local–local pairs weights $2/56$, $24/56$, $30/56$. With $G=2$ the weights become $2/14$, $12/14$, $0$. This removes direct local–local alignment. Whether it preserves useful differences in local meaning is an open question. See [`StableSSL.coherence_sum` and `StableSSL.mse_anchor`](../lean/StableSSL/Common.lean).

**Recovering a run.** Keep `n_views`, `n_global_views` and `loss_kwargs` from training output or checkpoint metadata in `run.json` → `resolved_config`. The first two describe inputs. For the six configurable public losses, $G$ is `loss_kwargs.n_global`, falling back to `n_views` when omitted or null. The historical half-range SIGReg helper instead defaults to the first two, capped at $V$. The public full Wristband reference always uses all ordered pairs. A frozen replay cannot reconstruct missing training settings.

**Historical exceptions.** The original training code and later public presets are distinct sources. A missing field on a pre-release run does not establish the public default.

- The public [Angular comparison](experiments/text-angular-mmd-vs-wristband/summary.md), [CC-PR floor study](experiments/text-ccpr-floor/summary.md) and CC-PR arms of the [parameter-free sweep](experiments/text-paramfree-sweep/summary.md) at `76f7781` used $G=V=8$ by construction. The half-range reference used $G=2$.
- The earlier warm-start and short from-scratch text studies used two global then six local views with $G=2$ for both mean targets and ordered coherence. That includes the original Angular and full Wristband diagnostics. The earlier Euclidean log-SIGReg variant used spherical coherence with a Euclidean regularizer. The [20k-step corpus study](experiments/text-scratch-20k-ln/summary.md) used two full-span global views and no locals, so $G=V=2$.
- The original 400-epoch vision trainer used $G=V=4$ for SIGReg, VISReg and spherical objectives. The later public SIGReg presets and their published `resolved_config` entries specify $G=2$. Keep that distinction when comparing retraining with [ImageNette](experiments/imagenette-400ep/summary.md) or [Galaxy10](experiments/galaxy10-400ep/summary.md) checkpoint readouts. The other configurable image losses in those presets use all four.

### What changes with fewer anchors?

For a fixed subset $A$ of $G$ views, raw coherence is $I_A=G^{-1}\sum_{i\in A}X_i$, where $X_i$ uses only view $i$ as anchor against all other views. Exchangeability means that permuting views together across the batch preserves their joint law. It allows dependence. Then $\mathbb E I_A=\mathbb E I_V$ (all views). Different global and local crop distributions can break this symmetry. Equal means also need not survive a log or clamp.

With common variance $a$ and distinct-pair covariance $b$,

$$
\mathrm{Var}(I_A)=b+\frac{a-b}{G},\qquad
\mathrm{Var}(I_A)-\mathrm{Var}(I_V)=
\left(\frac1G-\frac1V\right)(a-b)\ge 0.
$$

Indeed $a-b=\mathbb E[(X_i-X_j)^2]/2$ for $i\ne j$. The same equations give $\mathbb E\|\nabla I_A\|^2$ and its excess if $a=\mathbb E\|H_i\|^2$, $b=\mathbb E\langle H_i,H_j\rangle$ for $H_i=\nabla X_i$ in the same full input coordinates. This requires differentiability and finite, permutation-invariant moments. The RMS scale is the square root of the mean squared norm.

> **Lean** · [`StableSSL.Anchors.coherence_avg`, `coherence_mean`, `symmetric_pairs`, `exchangeable_variance`, `avg_slope`, `gradient_energy`, `cross_le_self`, `gap`](../lean/StableSSL/Anchors.lean) assume the relevant moment symmetries.

For MSE, let $\mu_A$ be the selected mean and $L_A=\sum_i\|z_i-\mu_A\|_F^2/(VBD)$. Differentiating through the target gives, **on each batch**,

$$
\Delta=L_A-L_V=\frac{\|\mu_A-\mu_V\|_F^2}{BD},\qquad
\|\nabla_z L_A\|^2-\|\nabla_z L_V\|^2
=\frac{4\Delta}{BD}\left(\frac1G+\frac1V\right).
$$

> **Lean** · [`StableSSL.mse_anchor`](../lean/StableSSL/Common.lean) and [`StableSSL.Anchors.mse_slope`, `mse_gradient_energy`](../lean/StableSSL/Anchors.lean) per coordinate, before averaging over $B,D$.

Uniformly sampling subsets on a fixed batch also gives exchangeability via random permutation. For single-anchor scores centered on their all-view mean, $b=-a/(V-1)$ since they sum to zero. Thus subset variance is $f=(V-G)/(G(V-1))$ times the single-anchor variance. Applying this to each centroid coordinate gives $\mathbb E_A\Delta=f L_V$. Since $\|\nabla_z L_V\|^2=4L_V/(VBD)$, the MSE gradient RMS ratio to all views is $\sqrt{1+(V/G+1)f}$ when $L_V>0$. These averages need not describe a fixed prefix of heterogeneous crops.

**[Tested]** Run `python -m benchmarks.examples.anchor_selection` (CPU, float64, seed 42). On one Gaussian batch per setting, [the script](examples/anchor_selection.py) enumerates every subset of each tested size, comparing autograd on raw inputs to all views. At $V=8,G=2,B=128,D=256$, raw coherence gradient RMS grew by a factor of 1.508 for independent views and 1.310 with correlation 0.5 before normalization. MSE grew by 1.429 and its gradient RMS by 1.773 in both cases. For four views and two anchors the corresponding MSE factors were 1.333 and 1.414. These are component gradients before weighting or combining losses.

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
