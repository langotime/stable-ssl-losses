# AGENTS.md — `stable-ssl-losses`

Practical anti-collapse self-supervised learning (SSL) losses — a human practitioner guide, an AI agent playbook, and drop-in PyTorch reference implementations for fast research iteration.

> **Scope:** Practical defaults and PyTorch implementations for fast **single-GPU (`1× GPU`)** small- and medium-scale SSL research across a limited set of models, datasets, and tasks — **not** validated on multi-GPU/DDP setups or at frontier `ImageNet-1K/22K` or billion-parameter pretraining scale.

## Repository Map

- `README.md` — Concise practitioner landing page (for humans; keep under ~1,500 words, avoid hardcoded counts in headings, and route deep details to `docs/`).
- `SKILL.md` — Thin routing skill & technical playbook (for AI agents). **Read this first when selecting, implementing, or debugging an SSL loss.**
- `CONTRIBUTING.md` — Development setup, verification commands, benchmark contribution workflow, and compute support.
- `CITATION.cff` — Machine-readable citation metadata for GitHub's "Cite this repository" button.
- `docs/choosing-a-loss.md` — Full decision tree, capability matrices, loss-family geometry, and regime trade-offs.
- `docs/diagnostics.md` — Silent failure modes and diagnostic checklist.
- `docs/alternatives.md` — Tested alternatives, negative results, and unbenchmarked objectives.
- `docs/glossary.md` — Shared metric, probe, and notation definitions.
- `docs/projectors.md` & `docs/projector-theory.md` — Projector engineering defaults and formal transfer theory.
- `docs/losses/` — Loss catalog & formulation changes (`docs/losses/README.md`) plus per-loss deep-dive pages (full math, layer-by-layer dynamics, failure modes, and collapsible *Agent Implementation & Debugging Notes*).
- `losses/` — Standalone PyTorch-only `nn.Module` implementations and `build_loss` / `LOSS_REGISTRY`.
- `tests/` — Fast CPU verification suite for `losses/` (`torch` only) plus Markdown math/link checks.
- `benchmarks/` — Reproducible benchmarks and torch-free CPU Embedding Bank (`benchmarks/bank.py`, `benchmarks/experiments/<exp_id>/`; dependencies declared via PEP 735 `[dependency-groups]` in root `pyproject.toml`, excluded from PyPI wheel).
- `scripts/` → `assets/` — Programmatic SVG diagram generators and rendered assets. Always edit scripts, never hand-edit PNGs.

## Using This Repo in Another Project

Read `SKILL.md` (and the relevant `docs/losses/` deep-dive page) before choosing or debugging an SSL loss, and import losses directly from `losses/`.

## Invariants for Maintaining or Extending This Repo

1. **Unified PyTorch API & zero extra deps:** Every multi-view loss in `losses/` must depend only on PyTorch + Python stdlib, accept `views` of shape `(V, B, D)` (`V >= 2`, `B >= 2`), disable AMP autocast internally, return a `float32` scalar (or `(loss, metrics)` when `return_metrics=True`), be registered in `LOSS_REGISTRY`, and have CPU test coverage in `tests/`. Two-argument predictive losses (accepting `(pred, target)` of shape `(M, N_traj, D)` with `M >= 2`, `N_traj >= 1`) follow the same PyTorch-only, AMP-disabled, `float32` scalar/metrics, and CPU-tested contract in `losses/predictive.py`, registered separately in `PREDICTIVE_LOSS_REGISTRY` / `build_predictive_loss` so single-argument `LOSS_REGISTRY` callers remain unaffected.
2. **Per-loss precision & compiler policy:** Never apply a blanket `fp32` or `fp64` rule. Follow the per-loss precision table in `SKILL.md` (keep `fp64` + `@compiler_disable` strictly on numerically sensitive kernels such as Cholesky / `_0F_1` / unclamped U-stat EP, and `fp32` on the rest).
3. **Provenance, attribution & honesty:**
   - Tag every loss `[Paper]`, `[Adapted]`, or `[Our formulation]` and every empirical claim `[Tested]` / `[Extrapolated]` / `[Paper result]`.
   - Link the official upstream repo in docstrings and `README.md` for `[Paper]` losses (and related upstream repos for adaptations).
   - For any `[Adapted]` or `[Our formulation]` loss, document **what was changed, why, and which hyperparameters it removed** in the class docstring, its `docs/losses/` page, and the summary table in `docs/losses/README.md`. `README.md` must show each loss's provenance tag, upstream link, and link to `docs/losses/README.md`.
   - Credit classical ancestors and never claim universal winners or frontier-scale transfer without direct evidence.
4. **Cross-file consistency:** Keep `README.md`, `SKILL.md`, `CONTRIBUTING.md`, `docs/choosing-a-loss.md`, `docs/diagnostics.md`, `docs/alternatives.md`, `docs/glossary.md`, `docs/losses/`, `losses/` docstrings, and `scripts/` + `assets/` synchronized (always regenerate `.png` from `.svg` and visually inspect after diagram edits).
5. **Portable, self-contained hygiene:** Keep all docs, code, scripts, and tests self-contained and understandable to outside researchers — no unexplained private IDs or machine-specific paths.
6. **GitHub-compatible Markdown math:** Follow GitHub MathJax limitations in all `.md` files.

## Required synchronization of Python, Lean and human-readable math

- **Keep all three in sync in the same PR.** When a formula, assumption or mathematical finding changes, check the Python implementation and docstrings, Lean statements and proofs, and the relevant human-readable page. Update each affected representation. Add or adjust CPU regression tests for observable behavior.
- **Lean → Python and docs.** Carry proof discoveries, missing assumptions and counterexamples back to the code or its documented contract. Show the corrected formula, conditions and a plain-language explanation of what changes for users.
- **Python and experiments → Lean and docs.** Reproduce the finding in pytest. Prove the underlying mathematical claim or formalize its counterexample in Lean. Show the result in words and equations next to the implementation and proof links. Keep measured training outcomes labeled as empirical. Clearly mark conjectures and numerical effects outside the proof.
- Keep reusable proofs in the optional `lean/` package and link by file and declaration name from existing pages. Avoid separate registries, coverage manifests and generated Python. Lean checks theorems over the reals, pytest checks numerical values and gradients, and benchmarks measure training outcomes.
- Pin Lean and Mathlib together and commit `lake-manifest.json`. Import proof modules through `StableSSL.lean`. CI runs `lean-action` with `axiom-audit` enabled. No `sorry` or project axioms.

### Benchmark anchors

For new experiments with configurable anchors, explicitly set `loss_kwargs.n_global` to the number of global crops (`n_global_views` in text, `n_views` for all-global vision). Reserve `two-anchors` for ablations. Keep [crop counts and loss anchors](benchmarks/README.md#crop-generation-and-loss-anchors) separate. Preserve prior presets, archived configurations and public defaults.

### Trajectory checkpoints

By default, save sanitized trajectory checkpoints (`model.safetensors` + `config.json`, optimizer states stripped) on a log-dense-early, uniform-later schedule alongside a `step-0` / `random_init` control:

- **400-epoch vision (`B = 256`):** epochs `(10, 25, 50, 100, 200, 300, 400)`.
- **200-epoch small-batch vision (`B = 32`):** epochs `(5, 15, 25, 50, 100, 150, 200)` (where epoch 50 matches the optimizer step count of 400 epochs at `B = 256`).
- **Step-based training:** use an equivalent log-dense-early, uniform-later step grid (plus `step-0` / `random_init`).

Record intermediate checkpoint paths, revisions, and SHA-256 digests under `intermediate_checkpoints` in `run.json` so trajectory embeddings can be extracted cheaply without retraining.

### Practicality and minimalism

- Synchronization means semantic consistency. A new Lean proof alone does not require a Python change.
- Change runtime code only to fix a defect in supported usage, deliver a demonstrated practical benefit, or simplify the implementation.
- Keep proof-specific constructions and purely mathematical edge cases in Lean and the human-readable explanation. Add Python handling only when they affect observable behavior in supported usage.
- Validate inputs once at the public API boundary. Avoid redundant checks, conversions and computations inside training loops.
- When changing a hot path, compare values, gradients and execution time before and after on representative inputs. Prefer the simplest implementation that meets the documented numerical contract.

## Branch cleanup

After merging a temporary branch into `main`, delete it from the remote and remove any unused local copy. First verify that the branch tip was merged and that no open pull request still uses the branch. Keep protected and long-lived branches.

## Verification Before Committing

```bash
pytest -q tests/
ruff check losses tests scripts
```

For changes to the math, run `cd lean && lake build` from the repository root. On a fresh checkout, `lake exe cache get` inside `lean/` can speed up the first build.
