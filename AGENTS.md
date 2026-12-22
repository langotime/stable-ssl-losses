# AGENTS.md — `stable-ssl-losses`

Practical anti-collapse self-supervised learning (SSL) losses — a human practitioner guide, an AI agent playbook, and drop-in PyTorch reference implementations for fast research iteration.

> **Scope:** Practical defaults and PyTorch implementations for fast small- and medium-scale SSL research — **not** validated at frontier `ImageNet-1K/22K` or billion-parameter pretraining scale.

## Repository Map

- `README.md` — Practitioner guide (for humans).
- `AGENT_PROMPT.md` — Technical playbook & system prompt (for AI agents). **Read this first when selecting, implementing, or debugging an SSL loss.**
- `losses/` — Standalone PyTorch-only `nn.Module` implementations and `build_loss` / `LOSS_REGISTRY`.
- `tests/` — Fast CPU verification suite.
- `scripts/` → `assets/` — Programmatic SVG diagram generators and rendered assets. Always edit scripts, never hand-edit PNGs.

## Using This Repo in Another Project

Read `AGENT_PROMPT.md` before choosing or debugging an SSL loss, and import losses directly from `losses/`.

## Invariants for Maintaining or Extending This Repo

1. **Unified PyTorch API & zero extra deps:** Every loss in `losses/` must depend only on PyTorch + Python stdlib, accept `views` of shape `(V, B, D)` (`V >= 2`, `B >= 2`), disable AMP autocast internally, return a `float32` scalar (or `(loss, metrics)` when `return_metrics=True`), be registered in `LOSS_REGISTRY`, and have CPU test coverage in `tests/`.
2. **Per-loss precision & compiler policy:** Never apply a blanket `fp32` or `fp64` rule. Follow the per-loss precision table in `AGENT_PROMPT.md` (keep `fp64` + `@compiler_disable` strictly on numerically sensitive kernels such as Cholesky / `_0F_1` / unclamped U-stat EP, and `fp32` on the rest).
3. **Provenance, attribution & honesty:**
   - Tag every loss `[Paper]`, `[Adapted]`, or `[Our formulation]` and every empirical claim `[Tested]` / `[Extrapolated]` / `[Paper result]`.
   - Link the official upstream repo in docstrings and `README.md` for `[Paper]` losses (and related upstream repos for adaptations).
   - For any `[Adapted]` or `[Our formulation]` loss, document **what was changed, why, and which hyperparameters it removed** in both `README.md` and the class docstring.
   - Credit classical ancestors and never claim universal winners or frontier-scale transfer without direct evidence.
4. **Cross-file consistency:** Keep `README.md`, `AGENT_PROMPT.md`, `losses/` docstrings, and `scripts/` + `assets/` synchronized (always regenerate `.png` from `.svg` and visually inspect after diagram edits).
5. **Portable, self-contained hygiene:** Keep all docs, code, scripts, and tests self-contained and understandable to outside researchers — no unexplained private IDs or machine-specific paths.

## Verification Before Committing

```bash
pytest -q tests/
ruff check losses tests scripts
```
