<h1 align="center">Your SSL Loss Can Change the Answer to Your Research Question</h1>

<p align="center">
  <em>Zero-sweep anti-collapse SSL defaults for fast research — stop retuning <code>λ</code> every time you change domain, batch size, or dataset.</em>
</p>

<p align="center">
  <a href="https://huggingface.co/collections/langotime/stable-ssl-losses-6b2d12bc52236fbb1e51b77d"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Collection-FFD21E?style=flat" alt="Hugging Face Collection"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/PyTorch-%E2%89%A52.1-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch >= 2.1"></a>
  <a href="https://github.com/langotime/stable-ssl-losses/actions/workflows/lean.yml"><img src="https://github.com/langotime/stable-ssl-losses/actions/workflows/lean.yml/badge.svg" alt="Lean 4 Proofs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#which-loss-should-i-use">Choose a Loss</a> ·
  <a href="#before-trusting-a-run">Diagnostics</a> ·
  <a href="#open-artifacts--cpu-replay">🤗 HF Artifacts</a> ·
  <a href="#verification-lean-4-proofs--ai-workflow">Lean 4 &amp; Verification</a> ·
  <a href="#included-losses--pytorch-api">Losses &amp; API</a> ·
  <a href="benchmarks/README.md">Benchmarks</a> ·
  <a href="SKILL.md">For AI Agents</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ssl_loss_hero_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/ssl_loss_hero_light.png">
  <img alt="Four stress-test comparisons of stable zero-sweep SSL losses vs. fixed SIGReg: Domain shift on BN text paraphrase R@1 (99% vs 52%, +47 pp), Small batch B=32 scratch text 5-attr exact match (94% vs 28%, +66 pp), Data hypothesis on 1D time-series UCR mixing synthetic and real (+4 pp YES vs -0.4 pp NO), and Long horizon 20k-step text paraphrase R@1 (Spherical log-SWD 51% vs Spherical log-SIGReg 13% across 18/18 runs)" src="assets/ssl_loss_hero_light.png" width="100%">
</picture>

<p align="center">
  <sub>
    Sources:
    <a href="benchmarks/experiments/text-paramfree-sweep/summary.md">Domain shift</a> ·
    <a href="benchmarks/experiments/text-scratch-b32-singularity/summary.md">Small batch</a> ·
    <a href="benchmarks/timeseries/results/summary.md">Time-series UCR</a> ·
    <a href="benchmarks/experiments/text-scratch-20k-ln/summary.md">20k-step study</a> ·
    <a href="scripts/build_hero.py">Generator</a>
  </sub>
</p>

> **Experimental scope:** All first-hand benchmarks cover **single-GPU (`1× GPU`)** small- and medium-scale research setups across images, text, and 1D time series — not multi-GPU/DDP or frontier `ImageNet-1K/22K` / billion-parameter pretraining. For large-scale distributed pretraining, start from published recipes (`LeJEPA`, `DINOv2`) and use this repo as a diagnostic checklist.

---

## Why This Exists

> **Before concluding that your research idea failed, check whether your SSL objective changed what the encoder was learning.**

I got tired of tuning self-supervised loss weights every time I changed the modality, batch size, normalization layer, or dataset while iterating fast on cross-modal Platonic reasoning.

- **Large-scale SoTA pretraining** optimizes **absolute** downstream scores — every last 1–2 percentage points matters, and tuning a task-specific loss is worth the sweep budget.
- **Fast research iteration** optimizes **relative ranking** across architectures, data mixtures, views, and hypotheses. **Leaving 2–3 pp on the table is fine** because you can always reclaim it later by specializing the loss once the design is settled. What actually breaks research is an anti-collapse term that silently collapses or flips which idea looks better.

Here, **"zero-sweep"** means running a fixed objective configuration without tuning loss weights for each new experiment. This repository pairs untuned starting defaults with PyTorch reference implementations, formal Lean 4 proofs over the reals, CPU-replayable Hugging Face embedding banks, and an AI-agent routing skill ([`SKILL.md`](SKILL.md)).

---

## Which Loss Should I Use?

Start here when your views or augmentations preserve target semantics. The same defaults cover **both classification and centered / $C_w$-whitened retrieval** ([cross-task study](benchmarks/task-vs-modality.md)).

| Your setup | Start with | Know this first |
| :--- | :--- | :--- |
| **Default** — `LayerNorm`, warm-start text, small batch (`B ≤ 32`), or time-series classification / in-range frequency | [**`MMSE-LW`**](docs/losses/mmse-lw.md) `[Our formulation]` | **No `λ` to tune.** Runs smoothly up to `D = 2048` on datacenter GPUs (keep `D ≤ 512` on consumer GPUs or small `B`). Leaves `~2 pp` to `SIGReg` on balanced `BN` images. |
| Cheapest deterministic `O(D)` baseline (or very wide `D` on small `B` / consumer GPUs) | [**`CC-PR`**](docs/losses/cc-pr.md) `[Adapted]` | Use `floor="exact_b1"` and `p = 0.5`. Center features before judging raw cosine k-NN. |
| Balanced images from scratch (`BN`, `B ≥ 256`) with zero `λ` tuning | [**`Shared Gaussianization`**](docs/losses/shared-gaussianization.md) `[Adapted]` | Matches tuned [`SIGReg`](docs/losses/sigreg.md) (`λ = 0.02`) on `BN` images; drops `~19–20 pp` under `LayerNorm`. |
| Imbalanced / long-tail images | [**`Spherical log-SWD`**](docs/losses/spherical-log-swd.md) `[Our formulation]` | Zero `λ` and zero online probe drawdowns > 10 pp. [`VISReg`](docs/losses/visreg.md) is the tuned alternative. |
| Clean known negatives / instance-level retrieval | [**`InfoNCE`**](docs/losses/infonce.md) `[Paper / Adapted]` | Degrades when random negatives frequently share the same class. |
| Augmentations distort target semantics *(forecasting, video, world models)* | Skip multi-view invariance → **`I-JEPA`**, **`V-JEPA`**, **`LeWorldModel`**, **`MAE`** `[Extrapolated]` | `[Tested]` `0/60` masked multi-view time-series encoders beat persistence on 64-step forecasting. |

`BN` / `LN` refer to the **hidden layers** of the MLP projector (the final linear output is unnormalized). For the full decision tree, capability matrices, three-family geometry diagram, and specialized objectives (`SIGReg`, `VISReg`, `Spherical log-SIGReg`, `Log-Det SNR`, `Angular Log-MMD`), see **[`docs/choosing-a-loss.md`](docs/choosing-a-loss.md)**.

### Choosing a training projector

Compute the SSL loss on the projector output `Z`, keep the encoder representation `H` for evaluation, and pick the head using downstream performance of the deployed features. Start from [`losses.design_projector`](losses/projector_design.py) (`d → max(2048, 2*d) → D_out` with hidden `BatchNorm1d + GELU` for covariance/Gaussianizer losses or `norm="none"` for spherical losses; switch to `MMSE-LW` + `norm="none"` if `BatchNorm1d` conflicts with your setup, or `preserve_encoder_geometry=True` when rigid unwhitened `H` angles matter). See **[`docs/projectors.md`](docs/projectors.md)** and the Lean-verified **[`docs/projector-theory.md`](docs/projector-theory.md)**.

---

## Before Trusting a Run

Collapse prevention, semantic preservation, and downstream readout accessibility regularly decouple and move in opposite directions. Before acting on a new SSL comparison, check:

1. **Always run `random_init` + a simple lexical/classical baseline** on the *same* unclipped probe/Ridge grid (expand regularization whenever validation optima hit a grid boundary).
2. **Verify `BN` vs. `LN` explicitly** — a healthy projector can send conflicting gradients back into the encoder when hidden normalization changes.
3. **Compare `B` and `B × V` against `D`** — small-batch covariance degeneracy and rank floors fail silently without `NaN`s.
4. **Test train-mean centering (and $C_w$ whitening / task-matched pooling) before blaming the encoder** — centering alone recovers most of `CC-PR` and `Log-Det SNR`'s raw k-NN gap, and `max-abs` pooling lifted rare-spike detection by `+18–20 pp`.
5. **Log `RankMe` and top-eigenvector share separately for backbone and projector** (plus intermediate layers and pre-LN patch/token norms) — a 1D-concentrated projector can hide behind `>90%` 1-NN accuracy.

Full evidence and failure-mode analyses live in **[`docs/diagnostics.md`](docs/diagnostics.md)**; tested alternatives, negative results, and unbenchmarked baselines live in **[`docs/alternatives.md`](docs/alternatives.md)**; shared notation and metrics live in **[`docs/glossary.md`](docs/glossary.md)**.

---

## Open Artifacts & CPU Replay

All checkpoints, extracted embedding banks, and synthetic datasets live in one **[Hugging Face Collection](https://huggingface.co/collections/langotime/stable-ssl-losses-6b2d12bc52236fbb1e51b77d)** with commit- and SHA-256-pinned manifests in [`benchmarks/`](benchmarks/README.md):

| Benchmark | What was tested (`1× GPU`) | Hugging Face Artifacts |
| :--- | :--- | :--- |
| **Vision** | `ViT-S/8` (`128×128`) on `ImageNette` (`BN`, `LN`, `B=32`) & imbalanced `Galaxy10 DECaLS` (`400 ep`) | [Checkpoints](https://huggingface.co/langotime/stable-ssl-losses-vision-checkpoints) · [Embedding banks (`fp32`)](https://huggingface.co/datasets/langotime/stable-ssl-losses-embeddings) |
| **Text** | `BERT-base` warm-start & `BERT-small` scratch on synthetic TS–description benchmark (`Recall@10` to frozen `MantisV2`) | [Synthetic dataset](https://huggingface.co/datasets/langotime/stable-ssl-losses-text) · [Checkpoints](https://huggingface.co/langotime/stable-ssl-losses-text-checkpoints) · [Embeddings & projector study](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings) |
| **1D Time Series** | `ViT-XS` (`LN`, `D=64`, `V=3`, 72 runs) across UCR classification, frequency regression, rare spikes & forecasting | [Checkpoints](https://huggingface.co/langotime/stable-ssl-losses-timeseries-checkpoints) · [Embeddings (`timeseries-p0/`)](https://huggingface.co/datasets/langotime/stable-ssl-losses-embeddings/tree/main/timeseries-p0) · [Protocol](benchmarks/timeseries/P0.md) |

Replay published tables on a laptop CPU with **zero PyTorch** (requires `pip >= 25.1` or `uv`):

```bash
pip install --group analysis
python -m benchmarks.examples.cpu_analysis --experiments imagenette-400ep text-paramfree-sweep
```

See [`benchmarks/README.md`](benchmarks/README.md) for GPU retraining presets, crop/anchor provenance, and the append-only workflow for adding new experiments.

---

## Verification, Lean 4 Proofs & AI Workflow

- **Formal Lean 4 proofs over the reals ([`lean/`](lean/StableSSL.lean)):** Machine-checked in CI with `axiom-audit` (**zero `sorry`, zero project axioms**). Covers invariance/symmetry, lower bounds, rank boundaries, Helmert contrasts, quadrature, U-statistics, spherical log coupling, and closed-loop projector laws ([`ConstructorLaws.lean`](lean/StableSSL/Projectors/ConstructorLaws.lean) · [`docs/projector-theory.md`](docs/projector-theory.md)). Python users can skip Lean entirely.
- **CPU verification suite (`tests/`):** Verifies tensor contracts, `bf16` autocast & module-cast safety, scale invariance, zero radial gradients, quadrature/slogdet references, and small-batch singularity rescue.
- **Fail-closed artifact replay:** `benchmarks/bank.py` verifies exact HF commit SHAs, file SHA-256 digests, and canonical sample ordering automatically.
- **AI-agent native & multi-family reviewed:** Load **[`SKILL.md`](SKILL.md)** in any coding or research agent for progressive routing into `docs/losses/` (each with an *Agent Implementation & Debugging Notes* checklist) and strict per-loss precision guardrails. Experiment designs, implementations, and verdicts are reviewed across distinct frontier model families (Anthropic, OpenAI, and Google) alongside tests and formal proofs.

<details>
<summary>Run local verification (<code>pytest</code>, <code>ruff</code>, docs check, and optional Lean 4 build)</summary>

```bash
pip install -e ".[dev]"
pytest -q tests/
ruff check losses tests scripts
python tests/test_docs_math.py

# Optional formal proof verification (requires Elan: https://lean-lang.org/install/)
cd lean && lake exe cache get && lake build
```

</details>

---

## Included Losses & PyTorch API

Every loss in [`losses/`](losses/) depends **only on PyTorch**, accepts `(V, B, D)` unnormalized projector outputs, disables AMP autocast internally where required, and returns a differentiable `float32` scalar.

**Provenance tags:** `[Paper]` original published loss · `[Adapted]` published loss with disclosed changes · `[Our formulation]` our combination of established components. For exact mathematical changes vs. original papers and removed hyperparameters, see **[`docs/losses/README.md`](docs/losses/README.md)** (and [`SKILL.md`](SKILL.md#2-per-loss-precision--compiler-policy-enforce-strictly) for per-loss precision rules).

| Loss (`build_loss` key) | Provenance | Upstream / Ancestor Reference | Deep Dive |
| :--- | :---: | :--- | :--- |
| **`MMSE-LW`** (`mmse_lw`) | `[Our formulation]` | Pillai's trace (1955) + cluster Ledoit–Wolf | [Guide →](docs/losses/mmse-lw.md) |
| **`Log-Det SNR`** (`logdet_snr`) | `[Our formulation]` | Wilks' $\Lambda$ (1932) + cluster Ledoit–Wolf | [Guide →](docs/losses/logdet-snr.md) |
| **`CC-PR`** (`cc_pr`) | `[Adapted]` | [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf) · [OFSkean/frossl](https://github.com/OFSkean/frossl) | [Guide →](docs/losses/cc-pr.md) |
| **`Spherical log-SWD`** (`spherical_log_swd`) | `[Our formulation]` | 1D SWD from [altoslabs/visreg](https://github.com/altoslabs/visreg) | [Guide →](docs/losses/spherical-log-swd.md) |
| **`Spherical log-SIGReg`** (`spherical_log_sigreg`) | `[Our formulation]` | Epps–Pulley test from [galilai-group/lejepa](https://github.com/galilai-group/lejepa) | [Guide →](docs/losses/spherical-log-sigreg.md) |
| **`Angular Log-MMD`** (`angular_log_mmd`) | `[Our formulation]` | Wang & Isola kernel: [SsnL/align_uniform](https://github.com/SsnL/align_uniform) | [Guide →](docs/losses/angular-log-mmd.md) |
| **`Shared Gaussianization`** (`shared_gaussianization`) | `[Adapted]` | Zhao et al. ([arXiv:2610.10299](https://arxiv.org/abs/2610.10299)) | [Guide →](docs/losses/shared-gaussianization.md) |
| **`SIGReg`** (`sigreg`) | `[Paper]` | Official: [galilai-group/lejepa](https://github.com/galilai-group/lejepa) · [stable-pretraining](https://github.com/galilai-group/stable-pretraining) | [Guide →](docs/losses/sigreg.md) |
| **`VISReg`** (`visreg`) | `[Paper]` | Official: [altoslabs/visreg](https://github.com/altoslabs/visreg) | [Guide →](docs/losses/visreg.md) |
| **`InfoNCE` / `SimCLR`** (`infonce`) | `[Paper]` (`V=2`) / `[Adapted]` (`V>2`) | Official: [google-research/simclr](https://github.com/google-research/simclr) | [Guide →](docs/losses/infonce.md) |

```bash
pip install git+https://github.com/langotime/stable-ssl-losses.git
```

```python
import torch
from losses import build_loss

views = torch.randn(4, 128, 256, requires_grad=True)  # (V, B, D)

criterion = build_loss("mmse_lw")                     # or build_loss("cc_pr", floor="exact_b1")
loss, metrics = criterion(views, return_metrics=True) # metrics: alpha_lw, chol_retry_count, ...
loss.backward()
```

---

## Contributing

Contributions are welcome — new benchmarks, multi-GPU/DDP studies, additional modalities, new losses, and Lean 4 proofs. See **[`CONTRIBUTING.md`](CONTRIBUTING.md)** or open a [GitHub Issue](https://github.com/langotime/stable-ssl-losses/issues).

**Compute & token support:** Running broader multi-seed sweeps, diagnostics, and formal verification is compute- and token-bound. If you or your organization can donate GPU time or API credits, please reach out at [`hello@langotime.ai`](mailto:hello@langotime.ai) or via [GitHub Issues](https://github.com/langotime/stable-ssl-losses/issues).

## Citation

If you use this library, its benchmarks, or its original loss formulations in your research, please cite this repository (see also [`CITATION.cff`](CITATION.cff)) along with the original papers for any `[Paper]` or `[Adapted]` losses you use:

```bibtex
@misc{chemeris2026stablessl,
  author       = {Chemeris, Alexander},
  title        = {stable-ssl-losses: Practical Anti-Collapse Losses for Self-Supervised Learning},
  year         = {2026},
  howpublished = {\url{https://github.com/langotime/stable-ssl-losses}},
  note         = {Langotime, version 0.1.0}
}
```

## License

[MIT](LICENSE) © 2026 Langotime.
