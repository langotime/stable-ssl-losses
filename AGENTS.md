# AGENTS.md — `stable-ssl-losses`

Practical anti-collapse self-supervised learning (SSL) losses — a human practitioner guide, an AI agent playbook, and drop-in PyTorch reference implementations for fast research iteration.

> **Scope:** Practical defaults and PyTorch implementations for fast small- and medium-scale SSL research — **not** validated at frontier `ImageNet-1K/22K` or billion-parameter pretraining scale.

## Repository Map

- `README.md` — Practitioner guide (for humans).
- `SKILL.md` — Thin routing skill & technical playbook (for AI agents). **Read this first when selecting, implementing, or debugging an SSL loss.**
- `docs/glossary.md` — Shared metric, probe, and notation definitions.
- `docs/losses/` — Per-loss deep-dive pages (full math, layer-by-layer dynamics, failure modes, and collapsible *Agent Implementation & Debugging Notes*).
- `losses/` — Standalone PyTorch-only `nn.Module` implementations and `build_loss` / `LOSS_REGISTRY`.
- `tests/` — Fast CPU verification suite for `losses/` (`torch` only).
- `benchmarks/` — Isolated reproducible benchmark sub-project (`benchmarks/pyproject.toml`) for Events ([`aionoscope-fsm`](https://github.com/langotime/aionoscope-fsm)), Vision (`ImageNette`, `Galaxy10 DECaLS`, frozen readout forensics), and Multi-View Text.
- `scripts/` → `assets/` — Programmatic SVG diagram generators and rendered assets. Always edit scripts, never hand-edit PNGs.

## Using This Repo in Another Project

Read `SKILL.md` (and the relevant `docs/losses/` deep-dive page) before choosing or debugging an SSL loss, and import losses directly from `losses/`.

## Invariants for Maintaining or Extending This Repo

1. **Unified PyTorch API & zero extra deps:** Every loss in `losses/` must depend only on PyTorch + Python stdlib, accept `views` of shape `(V, B, D)` (`V >= 2`, `B >= 2`), disable AMP autocast internally, return a `float32` scalar (or `(loss, metrics)` when `return_metrics=True`), be registered in `LOSS_REGISTRY`, and have CPU test coverage in `tests/`.
2. **Per-loss precision & compiler policy:** Never apply a blanket `fp32` or `fp64` rule. Follow the per-loss precision table in `SKILL.md` (keep `fp64` + `@compiler_disable` strictly on numerically sensitive kernels such as Cholesky / `_0F_1` / unclamped U-stat EP, and `fp32` on the rest).
3. **Provenance, attribution & honesty:**
   - Tag every loss `[Paper]`, `[Adapted]`, or `[Our formulation]` and every empirical claim `[Tested]` / `[Extrapolated]` / `[Paper result]`.
   - Link the official upstream repo in docstrings and `README.md` for `[Paper]` losses (and related upstream repos for adaptations).
   - For any `[Adapted]` or `[Our formulation]` loss, document **what was changed, why, and which hyperparameters it removed** in both `README.md` and the class docstring.
   - Credit classical ancestors and never claim universal winners or frontier-scale transfer without direct evidence.
4. **Cross-file consistency:** Keep `README.md`, `SKILL.md`, `docs/glossary.md`, `docs/losses/`, `losses/` docstrings, and `scripts/` + `assets/` synchronized (always regenerate `.png` from `.svg` and visually inspect after diagram edits).
5. **Portable, self-contained hygiene:** Keep all docs, code, scripts, and tests self-contained and understandable to outside researchers — no unexplained private IDs or machine-specific paths.

## Verification Before Committing

```bash
pytest -q tests/
ruff check losses tests scripts
```
