# AGENTS.md — `stable-ssl-loss-guide`

Practical decision guide, drop-in PyTorch reference implementations, and technical playbook (for both humans and AI agents) covering **anti-collapse self-supervised learning (SSL) losses** in fast research iteration.

> **Scope:** Small- and medium-scale research benchmarks (`ViT-S/8` images, warm/scratch text transformers, discrete event streams, mostly 2 seeds) — **not** a frontier `ImageNet-1K/22K` or billion-parameter pretraining benchmark.

## Repository Map (Load on Demand)

- `README.md` — Practitioner guide: TL;DR defaults, Decision Tree, Capability Matrix, loss cards, silent failure modes, and *What We Changed vs. Original Formulations*.
- `AGENT_PROMPT.md` — Deep technical reference & playbook (for both humans and AI agents): exact equations, per-loss precision table, diagnostics, bibliography, and scientific honesty rules. **Read this first when selecting, implementing, or debugging an SSL loss.**
- `losses/` — Standalone PyTorch-only `nn.Module` implementations (`covariance_snr.py`, `spherical.py`, `gaussian.py`, `contrastive.py`, `_common.py`, `__init__.py` with `build_loss` / `LOSS_REGISTRY`).
- `tests/test_losses.py` — Fast CPU verification suite (shapes, `bf16` autocast safety, scale invariance, zero radial gradients, small-batch singularity rescue).
- `scripts/build_decision_tree.py`, `scripts/build_three_geometries.py` → `assets/*.{svg,png}` — Programmatic diagram generators. Always edit the Python scripts, never hand-edit PNGs.

## Using This Repo in Another Project

Read `AGENT_PROMPT.md` (Sections 2, 3, and 5) before selecting, implementing, or debugging an SSL loss, and import directly from `losses/` (all objectives accept `views: (V, B, D)` and return a `float32` scalar).

## Invariants for Maintaining or Extending This Repo

1. **Unified PyTorch API & zero extra deps:** Every loss in `losses/` must:
   - depend only on PyTorch + Python stdlib;
   - accept `views: torch.Tensor` of shape `(V, B, D)` (`V >= 2`, `B >= 2`);
   - disable AMP autocast internally and return a `float32` scalar (or `(loss, metrics)` when `return_metrics=True`);
   - be registered in `LOSS_REGISTRY` in `losses/__init__.py` and covered in `tests/test_losses.py`.
2. **Per-loss precision & compiler policy:** Never apply a blanket `fp32` or `fp64` rule:
   - Keep `fp64` + `@compiler_disable` on Cholesky / `_0F_1` / unclamped U-stat EP kernels (`MMSELWLoss`, `LogDetSNRLoss`, `AngularLogMMDLoss`, `SharedGaussianizationLoss`).
   - Keep `fp32` on `CCPRLoss`, `SphericalLogSWDLoss`, `SphericalLogSIGRegLoss`, `SIGRegLoss`, `VISRegLoss`, and `InfoNCELoss`.
3. **Provenance, attribution & honesty:**
   - Tag every loss `[Paper]`, `[Adapted]`, or `[Our formulation]` and every empirical claim `[Tested]` / `[Extrapolated]` / `[Paper result]`.
   - Include the official upstream repo URL in docstrings and `README.md` for every `[Paper]` loss (and related upstream repos for adaptations).
   - For any `[Adapted]` or `[Our formulation]` loss, explicitly document **what was changed, why, and which hyperparameters it removed** both in `README.md` and in the class docstring.
   - Credit classical ancestors (Pillai's trace, Wilks' Λ, Ledoit–Wolf, DeepLDA, FroSSL, Wang–Isola `t=2/3` kernel). Never claim universal winners or frontier-scale transfer without direct evidence.
4. **Cross-file consistency:** Whenever a loss, default, caveat, or term changes, keep `README.md`, `AGENT_PROMPT.md`, `losses/` docstrings, and `scripts/build_*.py` + `assets/*.{svg,png}` synchronized (never let `.svg` and `.png` diverge).
5. **Public-clean hygiene:** Never introduce internal experiment IDs, private dataset split labels, or machine-specific absolute paths (`/Users/...`) into docs, code, scripts, or tests.

## Verification Before Committing

```bash
pytest -q tests/
ruff check losses tests scripts
```

If you edited `scripts/build_*.py`, regenerate both `.svg` and `2x` `.png` and visually inspect the rendered PNGs before committing:

```bash
python3 scripts/build_decision_tree.py
python3 scripts/build_three_geometries.py
# Re-render PNGs from SVGs (e.g. headless Chrome --force-device-scale-factor=2)
```
