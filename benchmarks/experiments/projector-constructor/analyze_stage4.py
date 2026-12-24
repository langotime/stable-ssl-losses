"""Portable analyzer for Stage 4 projector-constructor runs (BGE-large, scratch 384d BERT, ViT-S/8).

Usage:
    python benchmarks/experiments/projector-constructor/analyze_stage4.py --results-dir /path/to/stage4_results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _grouped_boot(
    a: np.ndarray,
    b: np.ndarray,
    blocks: np.ndarray | None,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Cluster-block paired bootstrap 95% CI in percentage points (conditional on trained seeds)."""
    diff = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) * 100.0
    if diff.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    if blocks is None:
        n = diff.size
        idx = rng.integers(0, n, size=(n_boot, n))
        means = diff[idx].mean(axis=1)
        return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    uniq, inv = np.unique(blocks, return_inverse=True)
    n_b = len(uniq)
    sums = np.bincount(inv, weights=diff, minlength=n_b)
    cnts = np.bincount(inv, minlength=n_b)
    idx = rng.integers(0, n_b, size=(n_boot, n_b))
    means = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _analyze_text(
    name: str,
    eval_paths: list[Path],
    credit_paths: list[Path],
    prefix: str,
    contrasts: list[tuple[str, str, str, str, bool]],
) -> None:
    print(f"\n=== {name} ===")
    all_runs: dict[str, Any] = {}
    for p in eval_paths:
        if p.exists():
            all_runs.update(json.loads(p.read_text()).get("runs", {}))
    all_credits: dict[str, np.ndarray] = {}
    val_blocks: np.ndarray | None = None
    val_novel_mask: np.ndarray | None = None
    fresh_blocks: np.ndarray | None = None
    for p in credit_paths:
        if not p.exists():
            continue
        npz = np.load(p)
        for k in npz.files:
            if k == "val_blocks":
                val_blocks = npz[k]
            elif k == "val_novel_mask":
                val_novel_mask = npz[k].astype(bool)
            elif k == "fresh_blocks":
                fresh_blocks = npz[k]
            else:
                all_credits[k] = npz[k]
    if not all_runs:
        print("No runs present.")
        return

    seeds = sorted({int(k.split("-")[0][1:]) for k in all_runs if k.startswith("s") and f"-{prefix}-" in k})

    def _get(seed: int, arm: str, suffix: str, novel_only: bool) -> np.ndarray | None:
        key = f"s{seed}-{prefix}-{arm}__{suffix}"
        if key not in all_credits:
            return None
        v = all_credits[key]
        if novel_only and val_novel_mask is not None and v.shape[0] == val_novel_mask.shape[0]:
            return v[val_novel_mask]
        return v

    for label, arm_a, arm_b, suffix, novel_only in contrasts:
        sa = [_get(s, arm_a, suffix, novel_only) for s in seeds]
        sb = [_get(s, arm_b, suffix, novel_only) for s in seeds]
        if any(x is None for x in sa + sb):
            continue
        ca = np.mean(np.stack([x for x in sa if x is not None], axis=0), axis=0)
        cb = np.mean(np.stack([x for x in sb if x is not None], axis=0), axis=0)
        blocks = (
            fresh_blocks
            if "fresh_foil" in suffix
            else (val_blocks[val_novel_mask] if (novel_only and val_blocks is not None and val_novel_mask is not None) else val_blocks)
        )
        d, lo, hi = _grouped_boot(ca, cb, blocks)
        per_s = ", ".join(
            f"s{s}={(xa.mean() - xb.mean()) * 100:+.2f}"
            for s, xa, xb in zip(seeds, sa, sb, strict=True)
            if xa is not None and xb is not None
        )
        tag = f"{suffix}{'_nov' if novel_only else ''}"
        print(f"  [{tag:28s}] {label:34s}: {d:+6.2f} pp [{lo:+6.2f}, {hi:+6.2f}] ({per_s})")

    # SIGReg H - Z Mantis Ridge (pooled and novel-only)
    for novel_only in (False, True):
        sh = [_get(s, "sigreg-ctor_bn", "mantis_tech_ridge", novel_only) for s in seeds]
        sz = [_get(s, "sigreg-ctor_bn", "mantis_head_tech_ridge", novel_only) for s in seeds]
        if all(x is not None for x in sh + sz):
            ch = np.mean(np.stack([x for x in sh if x is not None], axis=0), axis=0)
            cz = np.mean(np.stack([x for x in sz if x is not None], axis=0), axis=0)
            blocks = val_blocks[val_novel_mask] if (novel_only and val_blocks is not None and val_novel_mask is not None) else val_blocks
            d, lo, hi = _grouped_boot(ch, cz, blocks)
            per_s = ", ".join(f"s{s}={(xh.mean() - xz.mean()) * 100:+.2f}" for s, xh, xz in zip(seeds, sh, sz, strict=True) if xh is not None and xz is not None)
            tag = "H-Z mantis_ridge_nov" if novel_only else "H-Z mantis_ridge"
            print(f"  [{tag:28s}] {'sigreg-ctor_bn':34s}: {d:+6.2f} pp [{lo:+6.2f}, {hi:+6.2f}] ({per_s})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Stage 4 projector-constructor outputs.")
    parser.add_argument("--results-dir", required=True, type=Path, help="Directory with bge-s81, bge-s82, scr384, vis-s81, vis-s82")
    args = parser.parse_args()
    base = args.results_dir

    _analyze_text(
        "Stage 4.1 BGE-large",
        [base / "bge-s81" / "stage2_eval.json", base / "bge-s82" / "stage2_eval.json"],
        [base / "bge-s81" / "row_credits.npz", base / "bge-s82" / "row_credits.npz"],
        "bge",
        [
            ("MMSE ctor_bn - identity", "mmse-ctor_in_mod_bn", "mmse-base_identity", "raw_cosine__val_r1_sym", True),
            ("MMSE ctor_priv - identity", "mmse-ctor_in_mod_priv", "mmse-base_identity", "raw_cosine__val_r1_sym", True),
            ("SIGReg ctor_bn - base_ln", "sigreg-ctor_bn", "sigreg-base_ln", "raw_cosine__val_r1_sym", True),
            ("SIGReg ctor_bn - base_d1024", "sigreg-ctor_bn", "sigreg-base_d1024", "raw_cosine__val_r1_sym", True),
            ("SIGReg orth256 - base_d1024", "sigreg-ctor_orth256", "sigreg-base_d1024", "raw_cosine__val_r1_sym", True),
            ("SIGReg ctor_bn - base_ln (M_T)", "sigreg-ctor_bn", "sigreg-base_ln", "mantis_tech_ridge", False),
            ("SIGReg ctor_bn - base_ln (M_T nov)", "sigreg-ctor_bn", "sigreg-base_ln", "mantis_tech_ridge", True),
            ("MMSE prh - ctor_bn (M_T)", "mmse-ctor_prh_ridge", "mmse-ctor_in_mod_bn", "mantis_tech_ridge", False),
            ("MMSE prh - ctor_bn (H_Proc)", "mmse-ctor_prh_ridge", "mmse-ctor_in_mod_bn", "mantis_tech_proc", False),
        ],
    )
    _analyze_text(
        "Stage 4.2a Scratch 384d BERT",
        [base / "scr384" / "stage2_eval.json"],
        [base / "scr384" / "row_credits.npz"],
        "scr384",
        [
            ("MMSE ctor_bn - identity", "mmse-ctor_in_mod_bn", "mmse-base_identity", "raw_cosine__val_r1_sym", True),
            ("MMSE ctor_bn - identity (fresh)", "mmse-ctor_in_mod_bn", "mmse-base_identity", "raw_cosine__fresh_foil", False),
            ("SIGReg ctor_bn - base_ln", "sigreg-ctor_bn", "sigreg-base_ln", "raw_cosine__val_r1_sym", True),
            ("SIGReg ctor_bn - base_d384", "sigreg-ctor_bn", "sigreg-base_d384", "raw_cosine__val_r1_sym", True),
            ("SIGReg ctor_bn - base_ln (M_T)", "sigreg-ctor_bn", "sigreg-base_ln", "mantis_tech_ridge", False),
            ("MMSE prh - ctor_bn (M_T)", "mmse-ctor_prh_ridge", "mmse-ctor_in_mod_bn", "mantis_tech_ridge", False),
            ("MMSE prh - ctor_bn (H_Proc)", "mmse-ctor_prh_ridge", "mmse-ctor_in_mod_bn", "mantis_tech_proc", False),
        ],
    )


if __name__ == "__main__":
    main()
