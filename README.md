<h1 align="center">Zero-Sweep Multi-View JEPA &amp; SSL Losses</h1>

<p align="center">
  <em>Your loss can change the answer to your research question — drop-in <strong>LeJEPA-style</strong> objectives and paired training projectors without retuning <code>λ</code> across domains, batch sizes, and datasets.</em>
</p>

<p align="center">
  <a href="https://huggingface.co/collections/langotime/stable-ssl-losses-6b2d12bc52236fbb1e51b77d"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Collection-FFD21E?style=flat" alt="Hugging Face Collection"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/PyTorch-%E2%89%A52.1-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch >= 2.1"></a>
  <a href="https://github.com/langotime/stable-ssl-losses/actions/workflows/lean.yml"><img src="https://github.com/langotime/stable-ssl-losses/actions/workflows/lean.yml/badge.svg" alt="Lean 4 Proofs"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#scope-symmetric-multi-view-jepa--ssl-lejepa-style">Scope</a> ·
  <a href="#which-loss-should-i-use">Choose a Loss</a> ·
  <a href="#before-trusting-a-run">Diagnostics</a> ·
  <a href="docs/proxies.md">Proxies</a> ·
  <a href="#open-artifacts--gpu-free-experiments">🤗 HF Artifacts</a> ·
  <a href="#verification-lean-4-proofs--ai-workflow">Lean 4 &amp; Verification</a> ·
  <a href="#included-losses--pytorch-api">Losses &amp; API</a> ·
  <a href="benchmarks/README.md">Benchmarks</a> ·
  <a href="SKILL.md">For AI Agents</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ssl_loss_hero_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/ssl_loss_hero_light.png">
  <img alt="Absolute vs Relative JEPA / SSL comparison: On Absolute SoTA pretraining (balanced ImageNette BN, 2 seeds), MMSE-LW leaves about 2 pp on the table vs tuned SIGReg (LeJEPA) (89% vs 91%). On Relative fast research, before-to-after arrows show what happens when changing one axis without tuning: 1. Change domain (Images to Text, BN, lambda 0.02): MMSE-LW 89% to 99.6% vs Fixed-lambda SIGReg (LeJEPA) 91% to 52%; 2. Change batch size (B=128 to 32, scratch text D=1024): CC-PR exact_b1 96% to 96% vs CC-PR 1/D 68% to 53%; 3. Change data mix (Real to Real+Synth, 1D UCR, 2 seeds): MMSE-LW 87% to 91% (+3.7 pp) vs Angular Log-MMD 87% to 85% (-2.1 pp)." src="assets/ssl_loss_hero_light.png" width="100%">
</picture>

---

## Scope: Symmetric Multi-View JEPA & SSL (LeJEPA-style)

This repository targets **symmetric (predictor-free) multi-view JEPA & SSL** — the **`LeJEPA` / `VISReg` / `VICReg`** regime: a single shared encoder $f_\theta$, a paired training projector $g_\phi$ (`design_projector`, discarded after training), and a **complete loss** $\mathcal{L}(Z)$ that combines **view invariance + explicit anti-collapse** in one callable on `(V, B, D)`. Collapse is prevented purely by the loss — **no EMA teacher, no stop-grad, no predictor, and no reconstruction decoder**. Asymmetric predictive JEPA and EMA/stop-grad architectures (`I-JEPA`, `V-JEPA`, `LeWorldModel`, `BYOL`, `DINO`) and reconstruction/generative objectives (`MAE`, masked LM, forecasting) are out of scope.

![Scope: Symmetric Multi-View JEPA / SSL (LeJEPA-style)](assets/ssl_multiview_architecture.png)

---

## Why This Exists

**Before concluding that your research idea failed, check whether your JEPA / SSL objective changed what the encoder was learning.**

Changing a modality, batch size, or dataset routinely breaks tuned self-supervised loss weights, turning fast research iteration into endless `λ` sweeps.

- **Absolute (SoTA pretraining):** chases peak downstream scores — every last 1–2 percentage points matters, and sweeping a task-specific loss is worth the budget once the design is settled.
- **Relative (fast research iteration):** compares architectures, data mixtures, views, and hypotheses. **Leaving ~2 pp on the table is fine** while exploring — you can specialize the objective later. What breaks research is a JEPA / SSL loss that silently collapses or flips which hypothesis looks better.

Here, **"zero-sweep"** means running a fixed `(loss, paired training projector)` recipe without tuning loss weights for each new experiment. This repository pairs these zero-sweep recipes with PyTorch reference implementations, formal Lean 4 proofs over the reals, open Hugging Face embedding banks for testing new probes and hypotheses on CPU (no GPU or PyTorch required), and an AI-agent routing skill ([`SKILL.md`](SKILL.md)).

**Experimental scope:** All first-hand benchmarks cover **single-GPU (`1× GPU`)** small- and medium-scale research setups across images, text, and 1D time series.

---

## Which Loss Should I Use?

Start with **`MMSE-LW` + its paired training projector** for almost everything when your views preserve target semantics. The same defaults cover **both classification and centered / $C_w$-whitened retrieval** ([cross-task study](benchmarks/task-vs-modality.md)):

| Goal / constraint | Start with | Paired head (`design_projector`) | Know this first |
| :--- | :--- | :--- | :--- |
| **General default** — text (pretrained or from scratch), images, small batches (`B ≤ 32`), 1D time-series classification & in-range frequency | [**`MMSE-LW`**](docs/losses/mmse-lw.md) `[Our formulation]` | `BN + GELU` *(or `norm="none"` if `BatchNorm1d` is unavailable)* | **No `λ` to tune.** Scales cleanly to wide projectors via automatic exact Row-Space Woodbury (warns if falling back to dense `O(D³)`). Leaves `~2 pp` to `SIGReg` (`LeJEPA`) on balanced images; untested on `10k+` text. |
| Cheapest deterministic `O(D)` baseline (or when both width and batch are large) | [**`CC-PR`**](docs/losses/cc-pr.md) `[Adapted]` | `norm="none"` *(spherical)* | Use `floor="exact_b1"` and `p = 0.5`. Center features before judging raw cosine k-NN. |
| Balanced images from scratch (`B ≥ 256`), chasing that last `~2 pp` without `λ` | [**`Shared Gaussianization`**](docs/losses/shared-gaussianization.md) `[Adapted]` | `BN + GELU` *(or pass `center_views=True` for `LN` / `norm="none"`)* | Matches tuned [`SIGReg` (`LeJEPA`)](docs/losses/sigreg.md) (`λ = 0.02`) on balanced images; `center_views=True` removes the `BatchNorm1d` requirement on long balanced vision runs. Still use `MMSE-LW` on text, small batches, or short runs. |
| Imbalanced / long-tail images *(optional alternative to `MMSE-LW`)* | [**`Spherical log-SWD`**](docs/losses/spherical-log-swd.md) `[Our formulation]` | `norm="none"` *(spherical; `BN` tested on images)* | Zero `λ` and zero online probe drawdowns > 10 pp; [`VISReg`](docs/losses/visreg.md) is the tuned alternative. |
| Clean known negatives / instance-level retrieval | [**`InfoNCE`**](docs/losses/infonce.md) `[Paper / Adapted]` | `norm="none"` | Degrades when random negatives frequently share the same class. |
| Augmentations distort target semantics *(forecasting, video, world models)* | Skip symmetric multi-view JEPA/SSL → predictive JEPA (**`I-JEPA`**, **`V-JEPA`**, **`LeWorldModel`**) or **`MAE`** `[Extrapolated]` | Predictive head | `[Tested]` `0/60` masked multi-view time-series encoders beat persistence on 64-step forecasting. |

![Multi-View JEPA / SSL Loss Decision Tree](assets/ssl_loss_decision_tree.png)

For capability matrices, the loss-family geometry diagram, and specialized objectives (`SIGReg` / `LeJEPA`, `VISReg`, `Spherical log-SIGReg`, `Log-Det SNR`, `Angular Log-MMD`), see **[`docs/choosing-a-loss.md`](docs/choosing-a-loss.md)**.

### Choosing a training projector

**The training projector — including its hidden normalization (`BatchNorm1d`, `LayerNorm`, or `norm="none"`) — is part of the JEPA / SSL loss harness, not a fixed property of your backbone.** A `LayerNorm` Transformer (`ViT`, `BERT`, etc.) can still train with a `BatchNorm1d` projector head; compute the SSL loss on the projector output `Z`, keep encoder features `H` for evaluation, and build both together with [`losses.design_projector`](losses/projector_design.py). Drop `BatchNorm1d` from the head (`allow_batch_mixing=False`) only when real systems or data constraints conflict with batch mixing (tiny per-GPU micro-batch, gradient accumulation, non-i.i.d. grouped batches, or multi-GPU without `SyncBatchNorm`), or set `preserve_encoder_geometry=True` when rigid unwhitened `H` angles matter. See **[`docs/projectors.md`](docs/projectors.md)** and the Lean-verified **[`docs/projector-theory.md`](docs/projector-theory.md)**.

---

## Before Trusting a Run

Collapse prevention, semantic preservation, and downstream readout accessibility regularly decouple and move in opposite directions. Before acting on a new SSL comparison, check:

1. **Always run `random_init` + a simple lexical/classical baseline** on the *same* unclipped probe/Ridge grid (expand regularization whenever validation optima hit a grid boundary).
2. **Keep the loss and its projector head paired** — swapping hidden projector normalization changes the effective objective the encoder sees; if you deviate from the paired head, log $S_{\text{inv}}$ and re-validate.
3. **Compare `B` and `B × V` against `D`** — small-batch covariance degeneracy and rank floors fail silently without `NaN`s.
4. **Test train-mean centering (and mild Tikhonov ZCA / $C_w$ whitening / task-matched pooling) before blaming the encoder** — centering alone recovers most of `CC-PR` and `Log-Det SNR`'s raw k-NN gap, single-pass mild Tikhonov ZCA (`η ≈ 0.5–0.7`) lifts prototype scoring and cross-model alignment without crop pairs, and `max-abs` pooling lifted rare-spike detection by `+18–20 pp`.
5. **Log `RankMe` and top-eigenvector share separately for backbone and projector** (plus intermediate layers and pre-final-LayerNorm **encoder** patch/token norms) — a 1D-concentrated projector can hide behind `>90%` 1-NN accuracy. Treat anti-collapse losses as **pretraining catalysts on the discarded head** (not fine-tuning regularizers), and remember that linear probes/k-NN test decodability rather than closed-loop control or multi-step composition.

Full evidence and failure-mode analyses live in **[`docs/diagnostics.md`](docs/diagnostics.md)**; representation and alignment proxies live in **[`docs/proxies.md`](docs/proxies.md)**; tested alternatives, negative results, and unbenchmarked baselines live in **[`docs/alternatives.md`](docs/alternatives.md)**; shared notation and metrics live in **[`docs/glossary.md`](docs/glossary.md)**.

---

## Open Artifacts & GPU-Free Experiments

All checkpoints, extracted embedding banks, and synthetic datasets live in one **[Hugging Face Collection](https://huggingface.co/collections/langotime/stable-ssl-losses-6b2d12bc52236fbb1e51b77d)** with commit- and SHA-256-pinned manifests in [`benchmarks/`](benchmarks/README.md):

| Benchmark | What was tested (`1× GPU`) | Hugging Face Artifacts |
| :--- | :--- | :--- |
| **Vision** | `ViT-S/8` (`128×128`) on `ImageNette` (`BN`/`LN` head ablations, `B=256/32`) & imbalanced `Galaxy10 DECaLS` (`400 ep`) | [Checkpoints](https://huggingface.co/langotime/stable-ssl-losses-vision-checkpoints) · [Embedding banks (`fp32`)](https://huggingface.co/datasets/langotime/stable-ssl-losses-embeddings) |
| **Text** | `BERT-base` warm-start & `BERT-small` scratch on synthetic TS–description benchmark (`Recall@10` to frozen `MantisV2`) | [Synthetic dataset](https://huggingface.co/datasets/langotime/stable-ssl-losses-text) · [Checkpoints](https://huggingface.co/langotime/stable-ssl-losses-text-checkpoints) · [Embeddings & projector study](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings) |
| **1D Time Series** | `ViT-XS` (`LN` head, `D=64`, `V=3`, 72 runs) across UCR classification, frequency regression, rare spikes & forecasting | [Checkpoints](https://huggingface.co/langotime/stable-ssl-losses-timeseries-checkpoints) · [Embeddings (`timeseries-p0/`)](https://huggingface.co/datasets/langotime/stable-ssl-losses-embeddings/tree/main/timeseries-p0) · [Protocol](benchmarks/timeseries/P0.md) |

Test new probes, readouts, and hypotheses — or reproduce published tables — on a laptop CPU with **zero GPU and zero PyTorch** (requires `pip >= 25.1` or `uv`):

```bash
pip install --group analysis
python -m benchmarks.examples.cpu_analysis --experiments imagenette-400ep text-paramfree-sweep
```

See [`benchmarks/README.md`](benchmarks/README.md) for GPU retraining presets, crop/anchor provenance, and the append-only workflow for adding new experiments.

---

## Verification, Lean 4 Proofs & AI Workflow

- **Formal Lean 4 proofs over the reals ([`lean/`](lean/StableSSL.lean)):** Machine-checked in CI with `axiom-audit` (**zero `sorry`, zero project axioms**). Covers invariance/symmetry, lower bounds, rank boundaries, Helmert contrasts, quadrature, U-statistics, spherical log coupling, closed-loop projector laws ([`ConstructorLaws.lean`](lean/StableSSL/Projectors/ConstructorLaws.lean) · [`docs/projector-theory.md`](docs/projector-theory.md)), and proxy bounds ([`Proxies.lean`](lean/StableSSL/Proxies.lean) · [`docs/proxies.md`](docs/proxies.md)). Python users can skip Lean entirely.
- **CPU verification suite (`tests/`):** Verifies tensor contracts, `bf16` autocast & module-cast safety, scale invariance, zero radial gradients, quadrature/slogdet references, and small-batch singularity rescue.
- **Verified artifact loading:** `benchmarks/bank.py` checks exact HF commit SHAs, file SHA-256 digests, and canonical sample ordering fail-closed.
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

Every loss in [`losses/`](losses/) is a **complete multi-view JEPA / SSL objective** (view invariance + anti-collapse together, not just a standalone regularizer), depends **only on PyTorch**, accepts `(V, B, D)` unnormalized projector outputs, disables AMP autocast internally where required, and returns a differentiable `float32` scalar.

**Provenance tags:** `[Paper]` original published loss · `[Adapted]` published loss with disclosed changes · `[Our formulation]` our combination of established components. For exact mathematical changes vs. original papers and removed hyperparameters, see **[`docs/losses/README.md`](docs/losses/README.md)** (and [`SKILL.md`](SKILL.md#2-per-loss-precision--compiler-policy-enforce-strictly) for per-loss precision rules).

| Loss (`build_loss` key) | Provenance | Upstream / Ancestor Reference | Deep Dive |
| :--- | :---: | :--- | :--- |
| **`MMSE-LW`** (`mmse_lw`) | `[Our formulation]` | Pillai's trace (1955) + cluster Ledoit–Wolf | [Guide →](docs/losses/mmse-lw.md) |
| **`Log-Det SNR`** (`logdet_snr`) | `[Our formulation]` | Wilks' $\Lambda$ (1932) + cluster Ledoit–Wolf | [Guide →](docs/losses/logdet-snr.md) |
| **`CC-PR`** (`cc_pr`) | `[Adapted]` | [Sharpe (2026)](https://coherence.greenloom.org/papers/the-platonic-manifold.pdf) · [OFSkean/frossl](https://github.com/OFSkean/frossl) | [Guide →](docs/losses/cc-pr.md) |
| **`Spherical log-SWD`** (`spherical_log_swd`) | `[Our formulation]` | 1D SWD from [altoslabs/visreg](https://github.com/altoslabs/visreg) | [Guide →](docs/losses/spherical-log-swd.md) |
| **`Spherical log-SIGReg`** (`spherical_log_sigreg`) | `[Our formulation]` | Epps–Pulley test from [galilai-group/lejepa](https://github.com/galilai-group/lejepa) (`LeJEPA` / `SPHERE-JEPA` family) | [Guide →](docs/losses/spherical-log-sigreg.md) |
| **`Angular Log-MMD`** (`angular_log_mmd`) | `[Our formulation]` | Wang & Isola kernel: [SsnL/align_uniform](https://github.com/SsnL/align_uniform) | [Guide →](docs/losses/angular-log-mmd.md) |
| **`Shared Gaussianization`** (`shared_gaussianization`) | `[Adapted]` | Zhao et al. ([arXiv:2610.10299](https://arxiv.org/abs/2610.10299)) | [Guide →](docs/losses/shared-gaussianization.md) |
| **`SIGReg` (`LeJEPA`)** (`sigreg`) | `[Paper]` | Official: [galilai-group/lejepa](https://github.com/galilai-group/lejepa) · [stable-pretraining](https://github.com/galilai-group/stable-pretraining) | [Guide →](docs/losses/sigreg.md) |
| **`VISReg`** (`visreg`) | `[Paper]` | Official: [altoslabs/visreg](https://github.com/altoslabs/visreg) | [Guide →](docs/losses/visreg.md) |
| **`InfoNCE` / `SimCLR`** (`infonce`) | `[Paper]` (`V=2`) / `[Adapted]` (`V>2`) | Official: [google-research/simclr](https://github.com/google-research/simclr) | [Guide →](docs/losses/infonce.md) |

*Experimental projector-free and frozen-subspace objectives (`losses/projector_free.py`) are cataloged separately in [`docs/losses/README.md`](docs/losses/README.md#experimental-projector-free--frozen-subspace-losses-lossesprojector_freepy) and [`docs/alternatives.md`](docs/alternatives.md).*

```bash
pip install git+https://github.com/langotime/stable-ssl-losses.git
```

```python
import torch
from losses import build_loss, build_projector, design_projector

# Build the loss and its paired training projector together
spec = design_projector("mmse_lw", d_encoder=768, batch_size=128, n_views=4)
head = build_projector(spec)
criterion = build_loss("mmse_lw")

h = torch.randn(4, 128, 768, requires_grad=True)        # (V, B, d_encoder)
views = head(h.flatten(0, 1)).unflatten(0, h.shape[:2]) # (V, B, D_out)
loss, metrics = criterion(views, return_metrics=True)   # metrics: alpha_lw, chol_retry_count, ...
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
  title        = {stable-ssl-losses: Zero-Sweep Multi-View JEPA and SSL Losses},
  year         = {2026},
  howpublished = {\url{https://github.com/langotime/stable-ssl-losses}},
  note         = {Langotime, version 0.1.0}
}
```

## License

[MIT](LICENSE) © 2026 Langotime.
