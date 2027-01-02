# Projector-Free & Frozen-Subspace Multi-View SSL Study

This study tests whether complete multi-view SSL objectives (`proj = nn.Identity()`) can match paired trainable-projector defaults (`MMSE-LW + BN/LN-MLP`) across **Vision** (`ImageNette` 400 ep), **Text** (`BERT-base` warm-start), **1D Time Series** (`P0`, 34 tasks), and **12-Lead Clinical ECG** (`PTB-XL`).

All implementations live in [`losses/projector_free.py`](../../../losses/projector_free.py) and [`losses/covariance_snr.py`](../../../losses/covariance_snr.py). Formal Lean 4 proofs live in [`lean/StableSSL/ProjectorFree.lean`](../../../lean/StableSSL/ProjectorFree.lean), [`lean/StableSSL/Unified.lean`](../../../lean/StableSSL/Unified.lean), and [`lean/StableSSL/CLPR.lean`](../../../lean/StableSSL/CLPR.lean). See [`summary.md`](summary.md) for the full cross-modal verdict, verified tables, machine-readable JSON archives, negative results, and split-hygiene disclosures.

## Summary of Benchmarked Families

| Family | Objectives (`losses/projector_free.py` / `covariance_snr.py`) | Main Outcome |
| :--- | :--- | :--- |
| **Frozen orthogonal `MMSE-LW`** | `FrozenOrthogonalHeadLoss(base_loss="mmse_lw", base_kwargs={"shrink": True})` and `"nested_mmse_lw"` | Strongest experimental option when trainable projectors are disallowed: within `0.0–1.3 pp` of trained `BN/LN-MLP` on ECG Super-5 (`k=64`), Vision (`k=64`), and Text `val` `Mantis@10` (`k=127`), though `2.2 pp` behind on Text `val` `T2P@1`; subspace width `k` remains per-modality. |
| **Coordinate-split & angular** | `SplitCAMRLoss`, `SplitSoftNSRLoss`, `SplitAICAMRLoss` | `SplitCAMRLoss(split_ratio=0.5)` reaches `89.25%` on Vision (`+1.08 pp` extended grid, exploratory; legacy-grid CI `+0.48 [-0.31, +1.30]` overlaps zero), but collapses warm-start BERT (`val` Mantis `22.9%`) and degrades ECG `L8` (`0.828`). |
| **Cross-fitted spectral** | `CrossFitReliabilityLoss(weighting="rank")`, `DualSpectralCAMRLoss` | `CrossFitReliabilityLoss(weighting="rank")` performs well on Text (`val` `67.9%`, `test` `70.9%` Mantis) and ECG `F10` k-NN (`0.884`), but lags on Vision (`85.0%` L2, `77.4%` k-NN) and ECG `L8` linear probes. |
| **Unified bounded-coordinate spectral** | `KBLMILoss`, `KBIFRLoss`, `KBERHDLoss`, `PowerLawKBLMILoss` | Avoid BERT collapse (`val` `64.2–64.7%`, `test` `67.0–68.8%` Mantis), but trail `MMSE-LW` on Vision (`82.8–83.4%`), 1D P0 `Rare`, and ECG `L8` linear probes. |
| **Single-ratio `CLPR` & unshrunk `MMSE`** | `CLPRLoss`, `FrozenOrthogonalHeadLoss(base_loss="mmse_lw", base_kwargs={"shrink": False})` | `CLPR` reaches `86.9%` on Vision (`Q_192`), but lowers ECG `L8` Super-5 AUROC to `0.775` (`PR = 299`) and collapses Text `val` (`RankMe 54–90`). Unshrunk `MMSE` lowers `PR` without improving Vision linear accuracy (nested vs. non-nested basis confound) and loses `-1.3` to `-2.1 pp` on Text `val`. |

## Reproducing Checks & Runs

```bash
# Local verification (PyTorch + docs + Lean 4)
pytest -q tests/
ruff check losses tests benchmarks
python tests/test_docs_math.py
cd lean && lake build && cd ..

# CPU smoke checks across runners ($LENEPA_REPO = checkout of langotime/lenepa-milets-2026)
python -m benchmarks.vision.projector_free_runner --smoke --arms clpr_q_auto --seeds 42 --output /tmp/pf_vis_smoke
python -m benchmarks.text.projector_free_runner --smoke --arms clpr_q_auto --seeds 42 --output /tmp/pf_txt_smoke
PYTHONPATH=.:$LENEPA_REPO python -m benchmarks.timeseries.p0_projector_free --mode smoke

# Full GPU runners (2 seeds: 42, 43)
python -m benchmarks.vision.projector_free_runner --arms mmse_lw_q64 split_camr_half --seeds 42 43 --output "$OUT/vision"
python -m benchmarks.text.projector_free_runner --arms mmse_lw_q_auto xfit_rel_rank --text-dataset "$TEXT_DS" --seeds 42 43 --output "$OUT/text"
P0_CODE_SHA="$(git rev-parse HEAD)" PYTHONPATH=.:$LENEPA_REPO python -m benchmarks.timeseries.p0_projector_free --mode step1 --extract-split dev --train "$P0_TRAIN" --tasks "$P0_TASKS" --out "$OUT/timeseries"
for seed in 42 43; do
  PYTHONPATH=.:$LENEPA_REPO python -m benchmarks.ecg.train_and_eval --ptbxl-dir "$PTBXL_DIR" --output "$OUT/ecg_val" --arms mmse_lw_q64_nb mmse_lw_ln_mlp --seed "$seed" --steps 5000 --eval-split val --device cuda
done
```
