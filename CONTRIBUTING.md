# Contributing to `stable-ssl-losses`

We welcome community contributions that expand this research beyond the current single-GPU (`1× GPU`) benchmarks — including new models, datasets, tasks, modalities (audio, video, graphs, multimodal), multi-GPU/DDP studies, new multi-view SSL losses, and Lean 4 proofs.

---

## Development Setup & Local Verification

Install the library with development tools from a local checkout:

```bash
git clone https://github.com/langotime/stable-ssl-losses.git
cd stable-ssl-losses
pip install -e ".[dev]"
```

Run the fast CPU verification suite (shapes, `bf16` autocast & module-cast safety, scale invariance, zero radial gradients, quadrature/slogdet/reference checks, and small-batch singularity rescue), linter, and Markdown checks before opening a PR:

```bash
pytest -q tests/
ruff check losses tests scripts
python tests/test_docs_math.py
```

If your changes touch mathematical statements, formulas, or Lean files, also verify the formal proofs (requires [Elan](https://lean-lang.org/install/)):

```bash
cd lean
lake exe cache get   # optional: fetches prebuilt Mathlib cache
lake build
```

---

## Adding New Experiments or Embedding Banks

Benchmark experiments use an append-only layout under `benchmarks/experiments/` designed for zero merge conflicts and SHA-256-pinned Hugging Face artifacts. Follow the step-by-step workflow in [`benchmarks/README.md`](benchmarks/README.md#5-adding-a-new-experiment-or-extraction-append-only-zero-merge-conflicts).

---

## Adding or Modifying Losses, Docs & Diagrams

See [`AGENTS.md`](AGENTS.md) for the repository's engineering and scientific invariants:

- **PyTorch-only runtime:** every loss in `losses/` depends only on PyTorch + Python stdlib, accepts `(V, B, D)` tensors, disables AMP autocast internally where required, returns a `float32` scalar (or `(loss, metrics)` when `return_metrics=True`), and is registered in `LOSS_REGISTRY`.
- **Provenance & honesty:** tag every loss `[Paper]`, `[Adapted]`, or `[Our formulation]` and every empirical claim `[Tested]`, `[Extrapolated]`, or `[Paper result]`; document changes vs. upstream papers in the class docstring, `docs/losses/<loss>.md`, and [`docs/losses/README.md`](docs/losses/README.md).
- **Synchronized Python, Lean & prose:** keep implementations, formal proofs, human guides, and [`SKILL.md`](SKILL.md) consistent in the same PR.
- **Programmatic diagrams:** edit generator scripts in `scripts/` and regenerate `.svg`/`.png` assets in `assets/` rather than hand-editing PNGs.

---

## Compute & Token Support

Running controlled multi-seed sweeps, diagnostics, and formal checks across larger scales and additional modalities is compute- and token-bound. If you or your organization can donate **GPU compute** or **API / token credits** to support additional benchmarks, please open a [GitHub Issue](https://github.com/langotime/stable-ssl-losses/issues) or email [`hello@langotime.ai`](mailto:hello@langotime.ai).
