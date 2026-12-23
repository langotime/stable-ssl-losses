# Reproducible Benchmarks & CPU Embedding Bank (`stable-ssl-losses`)

This directory contains the reproducible benchmark suites and lightweight **CPU Embedding Bank** backing [`README.md`](../README.md) and [`docs/losses/`](../docs/losses/).

The core library (`losses/`) stays strictly **PyTorch-only** (`pip install stable-ssl-losses`). All benchmark and analysis dependencies live in **PEP 735 `[dependency-groups]`** inside the single root [`pyproject.toml`](../pyproject.toml) (never shipped in the PyPI wheel), and no large datasets or checkpoints are committed to Git.

For new synthetic time-series–description text experiments use our [synthetic text benchmark](text/dataset-v2.md) for the joint training and evaluation split, offline verification and usage. The [text benchmark analysis](text/results-v2.md) covers all 175 active text runs and six extra controls. [Checkpoints](https://huggingface.co/langotime/stable-ssl-losses-text-checkpoints-v2/tree/e6c7df3386ec51da812ad7c10278af65491cc11c) · [Embedding banks](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings-v2/tree/df05720b6c4566dd4017dd84ce23968828929237) · [All 181 records](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings-v2/blob/df05720b6c4566dd4017dd84ce23968828929237/manifest.json).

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

## 2. Analyzing 237 Active Published Models on a Laptop Without a GPU (`benchmarks/bank.py`)

Every experiment lives in one self-contained folder under `benchmarks/experiments/<exp_id>/`:
- `summary.md` — human report (question, setup, CPU replay numbers, limits)
- `<run_id>/run.json` — immutable training config, code commit, seed, pinned HF final checkpoint (`repo_id`, 40-char `hf_revision`, `checkpoint_sha256`), and optional `intermediate_checkpoints` trajectory schedule (`ep 10/25/50/100/200/300` or `ep 5/15/25/50/100/150`)
- Text uses `<run_id>/mixed-v2.json` with three views per split and float32 storage after mixed-precision inference. See [pinned data and replay](text/dataset-v2.md).
- Vision uses `<run_id>/fp32-v1.json` — immutable canonical IEEE `fp32` (`autocast=False`, `allow_tf32=False`, zero `BF16`) extraction manifest (`extract_code_commit`, `checkpoint_sha256`, `ordered_samples_sha256`, pinned HF `safetensors` + `file_sha256`)

```python
from benchmarks.bank import list_runs, list_extractions, load

print(len(list_runs()), len(list_extractions()))  # 237 runs and 237 extractions
a, b = load("imagenette-400ep/logdet-snr-s42", "imagenette-400ep/ccpr-invd-s42")
X, Y, y = a["val/cls_l12_post_ln"], b["val/cls_l12_post_ln"], a.y("val")
```

Run the ready-made **zero-PyTorch** CPU replay script (including `L3/L6/L9/L12` Vision layer sweeps) across any published experiment:

```bash
python -m benchmarks.examples.cpu_analysis --experiments imagenette-400ep galaxy10-400ep imagenette-ln-and-small-batch
```

`load()` enforces fail-closed checks automatically: full HF commit pinning (`token=False`), SHA-256 verification, `checkpoint_sha256` binding, decompressed canonical row-order verification across models, and retraction refusal.

---

## 3. Published experiments

The catalog contains 62 vision runs and 175 text runs. The text release also includes six step-zero controls listed separately in the manifest. Vision continues to use [vision checkpoints](https://huggingface.co/langotime/stable-ssl-losses-vision-checkpoints) and [vision embeddings](https://huggingface.co/datasets/langotime/stable-ssl-losses-embeddings).

| Experiment (`benchmarks/experiments/`) | Modality & Backbone | Active / Total Runs | Training Provenance | Headline Question Answered |
| :--- | :--- | :---: | :---: | :--- |
| [**`imagenette-400ep`**](experiments/imagenette-400ep/summary.md) | Vision (`ViT-S/8`, 400 ep, `BN`) | 26 / 26 (`core+crops+patch500`) | Pre-release + Public `5157d12`/`3c5445e`/`776ff80` | Full 10/10 losses + `random-init` on balanced images (`Shared Gaussianization` ties `SIGReg` zero-`λ`; `InfoNCE` `88.17%`, `Angular Log-MMD` `87.70%`; 2-crop $C_w$ lifts `CC-PR` `+6.64 pp` & `Log-Det SNR` `+5.30 pp` on 2-seed val-selected `last4`, or `+6.75 / +5.17 pp` on seed-42 `L12`) |
| [**`galaxy10-400ep`**](experiments/galaxy10-400ep/summary.md) | Vision (`ViT-S/8`, 400 ep, `BN`) | 22 / 22 (`core+crops+patch500`) | Pre-release + Public `5157d12`/`3c5445e` | Full 8/8 non-contrastive losses + `random-init` on imbalanced long-tail images (`Spherical log-SWD` `79.11%` Macro-F1; `MMSE-LW` `79.48%`, `Log-Det SNR` `79.80%`, `Shared Gauss` `79.09%` all with `0` drawdowns on 50-ep telemetry and `0` spikes) |
| [**`imagenette-ln-and-small-batch`**](experiments/imagenette-ln-and-small-batch/summary.md) | Vision (`ViT-S/8`, `LN`, `B=256/32`) | 14 / 14 (`core+crops+patch500`) | Public `776ff80` | Real-image `LayerNorm` & small-batch singularity (`B=32`, `B·V−1=127 < D=256`): `MMSE-LW` leads `LN B=256` (`85.56%`, `Shared Gauss` crashes `-19.2 pp` to `71.51%`) and `LN B=32` (`86.11%` vs. unshrunk `49.78%`); `CC-PR exact_b1` `84.41%` vs. `inv_d` `23.95%` (`-60.5 pp`, `100%` clip) |
| [**`text-warm-bn-ln`**](experiments/text-warm-bn-ln/summary.md) | Text (BERT) | 28 | [Synthetic text](text/dataset-v2.md) | How sensitive is short pretrained training to projector normalization? |
| [**`text-warm-controls-and-sweeps`**](experiments/text-warm-controls-and-sweeps/summary.md) | Text (BERT) | 30 | [Synthetic text](text/dataset-v2.md) | How do the masked-language control and regularization sweeps compare? |
| [**`text-scratch-20k-ln`**](experiments/text-scratch-20k-ln/summary.md) | Text (BERT) | 36 | [Synthetic text](text/dataset-v2.md) | How do corpus composition and twin placement affect the two spherical objectives? |
| [**`text-paramfree-sweep`**](experiments/text-paramfree-sweep/summary.md) | Text (BERT) | 10 | [Synthetic text](text/dataset-v2.md) | How do fixed objectives perform with a pretrained encoder? |
| [**`text-ccpr-floor`**](experiments/text-ccpr-floor/summary.md) | Text (BERT) | 6 | [Synthetic text](text/dataset-v2.md) | How sensitive is CC-PR to its denominator floor? |
| [**`text-angular-mmd-vs-wristband`**](experiments/text-angular-mmd-vs-wristband/summary.md) | Text (BERT) | 6 | [Synthetic text](text/dataset-v2.md) | How does Angular Log-MMD compare with its reference? |
| [**`text-scratch-b32-singularity`**](experiments/text-scratch-b32-singularity/summary.md) | Text (BERT) | 19 | [Synthetic text](text/dataset-v2.md) | What happens with a small batch and a wide projector? |
| [**`text-ccpr-width-batch-scaling`**](experiments/text-ccpr-width-batch-scaling/summary.md) | Text (BERT) | 16 | [Synthetic text](text/dataset-v2.md) | How does the CC-PR floor interact with width and batch size? |
| [**`text-spherical-p-flip`**](experiments/text-spherical-p-flip/summary.md) | Text (BERT) | 24 | [Synthetic text](text/dataset-v2.md) | Does the preferred exponent change with initialization and training recipe? |

Use the [synthetic text benchmark](text/dataset-v2.md) for all text runs; earlier text artifacts have been removed, so older checkouts may point to files that no longer exist. The `fp32-v1` identifier in the vision catalog describes its extraction format and remains valid.

### Time-Series Companion Study (P0)

The 72-run 1D time-series P0 benchmark (`ViT-XS`, `LN` projector `D = 64`, `B = 256`, `V = 3` views: 1 full + 2 masked local views with `n_global = 1` for anchor-configurable losses, `5,000` updates across all 10 losses × 3 regimes × seeds `42 / 43` + 12 anchor controls) lives in [PR #1](https://github.com/langotime/stable-ssl-losses/pull/1) and is not yet part of the 62-vision / 175-text CPU catalog above. See its pinned [protocol (`P0.md`)](https://github.com/langotime/stable-ssl-losses/blob/f759b2eba3332d956cbd293491c73120227d598a/benchmarks/timeseries/P0.md), [results summary](https://github.com/langotime/stable-ssl-losses/blob/f759b2eba3332d956cbd293491c73120227d598a/benchmarks/timeseries/results/summary.md), and [compute & geometry diagnostics](https://github.com/langotime/stable-ssl-losses/blob/f759b2eba3332d956cbd293491c73120227d598a/benchmarks/timeseries/results/compute.md). Unless noted otherwise, P0 scores reported across this repository follow seed order `42 / 43`, use `50/50 mixed` pretraining with fixed final-layer mean pooling, and report 6-arm average clipping and `RankMe` telemetry under a shared fixed optimizer and `1.0` gradient clip.

---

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

### Four-crop VISReg ablation

With the `vision` group, use a local ImageNette v2 root containing `train/` and `val/`. Run each seed (42, 43) once on a BF16 GPU, in separate fresh output directories outside the checkout.

```bash
python -m benchmarks.examples.visreg_ablation --smoke --seed 42 --out /tmp/visreg-smoke
seed=42
python -m benchmarks.examples.visreg_ablation --data "$DATA" --seed "$seed" --out "$OUT/check-$seed" --preflight
python -m benchmarks.examples.visreg_ablation --data "$DATA" --seed "$seed" --out "$OUT/seed-$seed"
python -m benchmarks.examples.visreg_analysis "$OUT/seed-42" "$OUT/seed-43"  # after both runs
```

The [runner](examples/visreg_ablation.py) compares the public shape rule (`detach`) with differentiating through its denominator (`live`). It pairs initialization, sample order, crops and SWD directions. Preflight repeats epoch 2 from epoch 1 with the same extra diagnostics as the forks. Its loss differences include any execution effects of those diagnostics. Rerun the same command to resume from the last 50-epoch checkpoint. Keep the environment, code and data unchanged.

- `config.json` records the split and file order hashes. `steps.csv` tracks losses, column scales, gradient and update norms and clipping. `epochs.csv` adds held-out probe accuracy, cross-entropy, cosine 20-NN, variance and centered participation ratio, plus **pre-update** gradient comparisons on the last training batch. These use the same four crops, batch statistics and slices for both rules.
- Each epoch saves the online head and center-crop CLS features for the training bank and development images. The [analysis](examples/visreg_analysis.py) swaps heads across the peak and trough and fits separate ridge classifiers with bank-only standardization. The paired validation bootstrap resamples images separately for each pair. `done.json` includes final validation metrics for full runs.
- The detached run retains the peak, trough, recovery if observed, and the later of the peak and eight epochs before the trough. Two short forks restart there with the same optimizer and schedule, through three epochs past the trough or epoch 400. Both log gradient comparisons every step. The full live run also keeps matching checkpoints. The fork window is selected retrospectively.

See [results and limitations](../docs/losses/visreg.md#four-crop-ablation).

## 4. Four Reproduction Tiers

| Tier | Purpose | Compute Budget | Command |
| :--- | :--- | :--- | :--- |
| **Tier 0 — Smoke (`verify`)** | End-to-end install, numerical & pipeline check | `< 2 min` (CPU) | `python -m benchmarks.run smoke` |
| **Tier 1 — CPU Bank (`analyze`)** | Reproduce frozen linear, $C_w$ k-NN, pre-LN spikes & cross-modal R@10 | Seconds–minutes (**CPU, zero `torch`**) | `python -m benchmarks.examples.cpu_analysis --experiments text-paramfree-sweep` |
| **Tier 2 — GPU Replay (`replay`)** | Re-extract or run full GPU forensics from pinned HF checkpoints | `~2–15 min` (1 GPU) | `python -m benchmarks.run vision --preset replay-imagenette-forensics --hf-checkpoint imagenette-400ep/logdet-snr-s42` |
| **Tier 3 — Full (`retrain`)** | Retrain Text presets (`15–30 min`) or full 400-epoch Vision (`~16.5 H100h`) | Minutes–hours (1 GPU) | `python -m benchmarks.run text --preset paramfree-sweep` |

Pass `--dry-run` to any `benchmarks.run` command to inspect required downloads, estimated compute, and planned arms before starting.

> [!WARNING]
> **Do not use gradient accumulation (`--grad-accum-steps > 1`) on 24 GB GPUs!**
> Anti-collapse SSL objectives (`MMSE-LW`, `Log-Det SNR`, `CC-PR`, `SIGReg`, `VISReg`, `Shared Gaussianization`) compute batch-level covariances, U-statistics, or quantiles per forward call. Splitting a batch via gradient accumulation changes the effective batch size seen by the loss and invalidates comparisons. Use **`--activation-checkpointing`** instead.

---

## 5. Adding a New Experiment or Extraction (Append-Only, Zero Merge Conflicts)

For our synthetic text benchmark use the [text workflow](text/dataset-v2.md). The following instructions apply to vision.

1. Run training / canonical `fp32` batch extraction (`python -m benchmarks.extract vision --batch-manifest ...`, which scatters rows by explicit `row_idx` with `autocast=False` and `allow_tf32=False`).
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
