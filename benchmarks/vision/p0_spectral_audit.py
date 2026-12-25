"""Vision-P0 CPU-Only Spectral Audit across archived ViT-S/8 embedding banks.

Zero GPU, zero PyTorch, zero new models. Audits train-fit spectral transforms
(raw, train-centered, per-feature z-std, empirical Ledoit-Wolf ZCA, Tikhonov-damped ZCA
for eta in {0.1, 0.3, 0.5, 0.7, 1.0}, 2-crop augmentation-noise whitening C_w with clean
train centering, PCA-256 matched-dim controls, and head_Z) on SHA-256-verified Hugging
Face banks:
  - imagenette-400ep (balanced 10-class, BN head, 7 arms x 2 seeds = 14 runs)
  - galaxy10-400ep   (imbalanced 10-class, minority class 4, BN head, 7 arms x 2 seeds = 14 runs)
  - imagenette-ln-and-small-batch (LN B=256 and LN B=32 controls, 6 runs)

Pre-run 3-model review panel safeguards integrated:
  - Fail-closed cross-bank verification of split name, ordered_samples_sha256, labels,
    sample counts, and train/eval sample-ID disjointness.
  - Expected recall under uniform random tie-breaking in fp64 (with non-finite guard,
    tie-rate and zero-norm diagnostics).
  - Scale-invariant analytic SVD-GCV Ridge alpha grid (49 points relative to mean(s^2)).
  - Complete 2x2 one-sided vs two-sided alignment factorial + shared H_centered gallery
    back-projection via W_target^{-1}, random-init in both directions, global &
    within-class shuffled-anchor nulls, anchor-only whitening check, and PCA-256 / Z->Z
    controls.
  - Bounded-memory design: caches only compact (mu, W) parameters (~1.1 MB) + fp32 base
    arrays, shares one eigendecomposition across LW/Tikhonov transforms, blocks k-NN
    queries (512/block), and writes atomic checkpoints after every suite.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from benchmarks.bank import load
from benchmarks.common.runtime import compute_rankme_and_pr

IMAGENETTE_RUNS: tuple[str, ...] = (
    "imagenette-400ep/mmse-lw-s42/fp32-v1",
    "imagenette-400ep/mmse-lw-s43/fp32-v1",
    "imagenette-400ep/sigreg-l0p02-s42/fp32-v1",
    "imagenette-400ep/sigreg-l0p02-s43/fp32-v1",
    "imagenette-400ep/shared-gauss-s42/fp32-v1",
    "imagenette-400ep/shared-gauss-s43/fp32-v1",
    "imagenette-400ep/infonce-t0p1-s42/fp32-v1",
    "imagenette-400ep/infonce-t0p1-s43/fp32-v1",
    "imagenette-400ep/ccpr-0p01-s42/fp32-v1",
    "imagenette-400ep/ccpr-0p01-s43/fp32-v1",
    "imagenette-400ep/sph-log-swd-s42/fp32-v1",
    "imagenette-400ep/sph-log-swd-s43/fp32-v1",
    "imagenette-400ep/random-init-s42/fp32-v1",
    "imagenette-400ep/random-init-s43/fp32-v1",
)

GALAXY10_RUNS: tuple[str, ...] = (
    "galaxy10-400ep/mmse-lw-s42/fp32-v1",
    "galaxy10-400ep/mmse-lw-s43/fp32-v1",
    "galaxy10-400ep/sigreg-l0p02-s42/fp32-v1",
    "galaxy10-400ep/sigreg-l0p02-s43/fp32-v1",
    "galaxy10-400ep/shared-gauss-s42/fp32-v1",
    "galaxy10-400ep/shared-gauss-s43/fp32-v1",
    "galaxy10-400ep/ccpr-0p01-s42/fp32-v1",
    "galaxy10-400ep/ccpr-0p01-s43/fp32-v1",
    "galaxy10-400ep/sph-log-swd-s42/fp32-v1",
    "galaxy10-400ep/sph-log-swd-s43/fp32-v1",
    "galaxy10-400ep/visreg-111-l0p6-s42/fp32-v1",
    "galaxy10-400ep/visreg-111-l0p6-s43/fp32-v1",
    "galaxy10-400ep/random-init-s42/fp32-v1",
    "galaxy10-400ep/random-init-s43/fp32-v1",
)

LN_SMALLB_RUNS: tuple[str, ...] = (
    "imagenette-ln-and-small-batch/ln-b256-mmse-lw-s42/fp32-v1",
    "imagenette-ln-and-small-batch/ln-b256-mmse-lw-s43/fp32-v1",
    "imagenette-ln-and-small-batch/ln-b256-sigreg-l0p02-s42/fp32-v1",
    "imagenette-ln-and-small-batch/ln-b256-sigreg-l0p02-s43/fp32-v1",
    "imagenette-ln-and-small-batch/ln-b32-mmse-lw-s42/fp32-v1",
    "imagenette-ln-and-small-batch/ln-b32-ccpr-exact-b1-s42/fp32-v1",
)

CW_FLAGSHIP_ARMS: frozenset[str] = frozenset({
    "mmse-lw",
    "sigreg-l0p02",
    "ccpr-0p01",
    "sph-log-swd",
    "random-init",
    "ln-b256-mmse-lw",
    "ln-b256-sigreg-l0p02",
    "ln-b32-mmse-lw",
})

ETAS: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 1.0)
RIDGE_REL_ALPHAS: np.ndarray = np.logspace(-6, 6, 49, dtype=np.float64)


@dataclass(frozen=True)
class LinearTransformSpec:
    """Compact train-fitted affine/linear map: x -> (x - mu) @ W (or raw if mu is None)."""

    source: str  # "H" or "Z"
    mu: np.ndarray | None  # (1, d_in) float64
    w: np.ndarray | None  # (d_in, d_out) float64
    w_inv: np.ndarray | None = None  # optional inverse for square invertible transforms

    def apply(self, x: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        if self.mu is not None:
            x64 = x64 - self.mu
        return x64 if self.w is None else (x64 @ self.w)


def _eta_key(eta: float, prefix: str = "H_tikh_eta") -> str:
    return f"{prefix}{str(eta).replace('.', 'p')}"


def _l2_normalize_fp64(x: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, int]:
    """L2-normalize rows in fp64, returning (unit_vectors, zero_norm_count)."""
    x64 = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x64).all():
        raise ValueError("Non-finite values encountered before L2 normalization.")
    norms = np.linalg.norm(x64, axis=1, keepdims=True)
    zero_count = int((norms[:, 0] <= eps).sum())
    safe_norms = np.where(norms > eps, norms, 1.0)
    unit = np.where(norms > eps, x64 / safe_norms, 0.0)
    return unit, zero_count


def _cov_eig_and_lw_alpha(xc: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Shared fp64 covariance eigendecomposition + exact sklearn-parity Ledoit-Wolf alpha.

    Uses standard empirical divisor `n` for both covariance S = X^T X / n and
    beta_hat = (mean(||x_i||^4) - ||S||_F^2) / n (matching sklearn.covariance.ledoit_wolf).
    """
    n, d = xc.shape
    cov = (xc.T @ xc) / float(max(n, 1))
    cov = 0.5 * (cov + cov.T)
    mu_iso = float(np.trace(cov) / float(d))
    row_sq = np.sum(xc * xc, axis=1)
    tr_s2 = float(np.sum(cov * cov))
    delta_sq = max(tr_s2 - float(d) * (mu_iso**2), 0.0)
    beta_hat = max((float(np.mean(row_sq**2)) - tr_s2) / float(max(n, 1)), 0.0)
    if delta_sq <= max(1e-24 * float(d) * (mu_iso**2), 1e-60) or mu_iso <= 1e-30:
        alpha = 1.0
    else:
        alpha = float(np.clip(beta_hat / delta_sq, 0.0, 1.0))
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 0.0)
    return evals, evecs, mu_iso, alpha


def fit_ledoit_wolf_zca(x_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Train-only analytical Ledoit-Wolf shrinkage ZCA toward mu * I_d (fp64).

    Returns (mu, W, W_inv, alpha_lw).
    """
    x64 = np.asarray(x_tr, dtype=np.float64)
    mu = x64.mean(axis=0, keepdims=True)
    evals, evecs, mu_iso, alpha = _cov_eig_and_lw_alpha(x64 - mu)
    shrunk_evals = (1.0 - alpha) * evals + alpha * mu_iso
    floor = max(1e-12 * max(mu_iso, 1e-30), 1e-30)
    clamped = np.maximum(shrunk_evals, floor)
    inv_sqrt = 1.0 / np.sqrt(clamped)
    sqrt_v = np.sqrt(clamped)
    w = (evecs * inv_sqrt[None, :]) @ evecs.T
    w_inv = (evecs * sqrt_v[None, :]) @ evecs.T
    return mu, w, w_inv, alpha


def fit_tikhonov_zca(x_tr: np.ndarray, *, eta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Train-only Tikhonov-damped ZCA (Sigma + eta * mu * I)^{-1/2} in fp64.

    Returns (mu, W, W_inv, rho_equiv).
    """
    if not np.isfinite(eta) or eta <= 0.0:
        raise ValueError(f"Expected finite eta > 0, got {eta!r}")
    x64 = np.asarray(x_tr, dtype=np.float64)
    mu = x64.mean(axis=0, keepdims=True)
    evals, evecs, mu_iso, _ = _cov_eig_and_lw_alpha(x64 - mu)
    damped = np.maximum(evals + float(eta) * max(mu_iso, 1e-30), 1e-30)
    inv_sqrt = 1.0 / np.sqrt(damped)
    sqrt_v = np.sqrt(damped)
    w = (evecs * inv_sqrt[None, :]) @ evecs.T
    w_inv = (evecs * sqrt_v[None, :]) @ evecs.T
    rho_equiv = float(eta / (1.0 + eta))
    return mu, w, w_inv, rho_equiv


def fit_cw_ledoit_wolf(
    h_clean_tr: np.ndarray, h1: np.ndarray, h2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Train-only 2-crop augmentation-noise C_w whitener with clean train centering.

    Estimates C_w = E[(h1 - h2)(h1 - h2)^T / 2] with exact Ledoit-Wolf shrinkage (divisor n,
    assume_centered=True), but returns the CLEAN train mean `mu_clean = mean(h_clean_tr)` so
    clean embeddings remain zero-mean after whitening. Also returns relative crop-difference
    mean norm `||mean(diff)|| / sqrt(tr(C_w))` as a symmetry diagnostic.
    """
    x_clean = np.asarray(h_clean_tr, dtype=np.float64)
    x1 = np.asarray(h1, dtype=np.float64)
    x2 = np.asarray(h2, dtype=np.float64)
    diff = (x1 - x2) / np.sqrt(2.0)
    evals, evecs, mu_iso, alpha = _cov_eig_and_lw_alpha(diff)
    tr_cw = max(float(evals.sum()), 1e-30)
    diff_mean_rel = float(np.linalg.norm(diff.mean(axis=0)) / np.sqrt(tr_cw))

    shrunk_evals = (1.0 - alpha) * evals + alpha * mu_iso
    # Slightly higher floor (1e-6 * mu_iso) matching benchmarks/examples/cpu_analysis.py
    floor = max(1e-6 * max(mu_iso, 1e-12), 1e-30)
    clamped = np.maximum(shrunk_evals, floor)
    inv_sqrt = 1.0 / np.sqrt(clamped)
    sqrt_v = np.sqrt(clamped)
    w = (evecs * inv_sqrt[None, :]) @ evecs.T
    w_inv = (evecs * sqrt_v[None, :]) @ evecs.T
    mu_clean = x_clean.mean(axis=0, keepdims=True)
    return mu_clean, w, w_inv, alpha, diff_mean_rel


def build_transform_specs(
    h_tr: np.ndarray,
    *,
    z_tr: np.ndarray | None = None,
    crops_tr: np.ndarray | None = None,
    etas: tuple[float, ...] = ETAS,
    include_pca256: bool = True,
) -> tuple[dict[str, LinearTransformSpec], dict[str, Any]]:
    """Fit all compact (mu, W) transforms strictly on train using one shared eigendecomposition."""
    h64 = np.asarray(h_tr, dtype=np.float64)
    mu_h = h64.mean(axis=0, keepdims=True)
    xc = h64 - mu_h
    evals, evecs, mu_iso, alpha_lw = _cov_eig_and_lw_alpha(xc)

    meta: dict[str, Any] = {
        "d_h": int(h64.shape[1]),
        "lw_zca_alpha": round(float(alpha_lw), 6),
        "cw_status": "skipped",
    }
    specs: dict[str, LinearTransformSpec] = {}
    specs["H_raw"] = LinearTransformSpec("H", None, None)
    specs["H_centered"] = LinearTransformSpec("H", mu_h, None)

    std_h = np.maximum(xc.std(axis=0), 1e-12)
    specs["H_zstd"] = LinearTransformSpec("H", mu_h, np.diag(1.0 / std_h), np.diag(std_h))

    # Empirical LW-ZCA from shared eigendecomposition
    shrunk_evals = (1.0 - alpha_lw) * evals + alpha_lw * mu_iso
    floor_lw = max(1e-12 * max(mu_iso, 1e-30), 1e-30)
    clamped_lw = np.maximum(shrunk_evals, floor_lw)
    w_lw = (evecs * (1.0 / np.sqrt(clamped_lw))[None, :]) @ evecs.T
    w_lw_inv = (evecs * np.sqrt(clamped_lw)[None, :]) @ evecs.T
    specs["H_lw_zca"] = LinearTransformSpec("H", mu_h, w_lw, w_lw_inv)

    # Tikhonov-damped ZCA for all etas from the SAME eigendecomposition
    for eta in etas:
        damped = np.maximum(evals + float(eta) * max(mu_iso, 1e-30), 1e-30)
        w_t = (evecs * (1.0 / np.sqrt(damped))[None, :]) @ evecs.T
        w_t_inv = (evecs * np.sqrt(damped)[None, :]) @ evecs.T
        specs[_eta_key(eta)] = LinearTransformSpec("H", mu_h, w_t, w_t_inv)

    # Matched-dim PCA-256 controls when d_h > 256 (to deconfound 256d Z_head vs 384d H)
    if include_pca256 and z_tr is not None and h64.shape[1] > z_tr.shape[1]:
        k_pca = int(z_tr.shape[1])
        order = np.argsort(evals)[::-1][:k_pca]
        v_k = evecs[:, order]
        ev_k = evals[order]
        specs["H_pca256_centered"] = LinearTransformSpec("H", mu_h, v_k)
        mu_k = float(ev_k.mean())
        damped_k = np.maximum(ev_k + 0.7 * max(mu_k, 1e-30), 1e-30)
        specs["H_pca256_tikh_eta0p7"] = LinearTransformSpec(
            "H", mu_h, v_k * (1.0 / np.sqrt(damped_k))[None, :]
        )

    # 2-crop C_w whitening with clean train centering
    if crops_tr is not None:
        mu_c, w_cw, w_cw_inv, alpha_cw, diff_rel = fit_cw_ledoit_wolf(h64, crops_tr[:, 0], crops_tr[:, 1])
        meta["cw_status"] = "fitted"
        meta["cw_lw_alpha"] = round(float(alpha_cw), 6)
        meta["cw_crop_diff_mean_rel_norm"] = round(float(diff_rel), 6)
        specs["H_cw_lw"] = LinearTransformSpec("H", mu_c, w_cw, w_cw_inv)

    # Projector Z_head transforms (including Tikhonov-0.7 on Z for apples-to-apples comparison)
    if z_tr is not None:
        z64 = np.asarray(z_tr, dtype=np.float64)
        meta["d_z"] = int(z64.shape[1])
        mu_z = z64.mean(axis=0, keepdims=True)
        z_evals, z_evecs, z_mu_iso, z_alpha_lw = _cov_eig_and_lw_alpha(z64 - mu_z)
        meta["z_lw_zca_alpha"] = round(float(z_alpha_lw), 6)
        specs["Z_head_raw"] = LinearTransformSpec("Z", None, None)
        specs["Z_head_centered"] = LinearTransformSpec("Z", mu_z, None)
        damped_z = np.maximum(z_evals + 0.7 * max(z_mu_iso, 1e-30), 1e-30)
        w_z7 = (z_evecs * (1.0 / np.sqrt(damped_z))[None, :]) @ z_evecs.T
        w_z7_inv = (z_evecs * np.sqrt(damped_z)[None, :]) @ z_evecs.T
        specs["Z_head_tikh_eta0p7"] = LinearTransformSpec("Z", mu_z, w_z7, w_z7_inv)

    return specs, meta


def compute_spectrum_stats(x_eval: np.ndarray) -> dict[str, Any]:
    """Centered RankMe, participation ratio (abs & dim-normalized), and top-1/top-5 eig shares."""
    x64 = np.asarray(x_eval, dtype=np.float64)
    d = int(x64.shape[1])
    xc = x64 - x64.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / float(max(xc.shape[0], 1))
    cov = 0.5 * (cov + cov.T)
    evals = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
    total = float(evals.sum())
    if total <= 1e-30:
        return {
            "dim": d,
            "zero_variance": True,
            "rankme": 0.0,
            "rankme_norm": 0.0,
            "pr_c": 0.0,
            "pr_c_norm": 0.0,
            "top1_eig_share": None,
            "top5_eig_share": None,
        }
    geom = compute_rankme_and_pr(xc)
    top1 = float(evals[0] / total)
    top5 = float(evals[: min(5, d)].sum() / total)
    return {
        "dim": d,
        "zero_variance": False,
        "rankme": round(float(geom["rankme"]), 2),
        "rankme_norm": round(float(geom["rankme"]) / float(d), 4),
        "pr_c": round(float(geom["pr_c"]), 2),
        "pr_c_norm": round(float(geom["pr_c"]) / float(d), 4),
        "top1_eig_share": round(top1, 5),
        "top5_eig_share": round(top5, 5),
    }


def _classification_metrics(
    y_ev: np.ndarray,
    preds: np.ndarray,
    classes: np.ndarray,
    *,
    minority_class: int | None = None,
) -> dict[str, float]:
    cls_list = [int(c) for c in classes]
    cls_to_pos = {c: i for i, c in enumerate(cls_list)}
    acc = float((preds == y_ev).mean())
    macro_f1 = float(f1_score(y_ev, preds, labels=cls_list, average="macro", zero_division=0))
    per_cls_f1 = f1_score(y_ev, preds, labels=cls_list, average=None, zero_division=0)
    out: dict[str, float] = {
        "acc": round(acc, 5),
        "macro_f1": round(macro_f1, 5),
        "worst_class_f1": round(float(np.min(per_cls_f1)), 5),
    }
    if minority_class is not None and int(minority_class) in cls_to_pos:
        mc = int(minority_class)
        mask = y_ev == mc
        rec = float((preds[mask] == mc).mean()) if mask.any() else 0.0
        out["minority_f1"] = round(float(per_cls_f1[cls_to_pos[mc]]), 5)
        out["minority_recall"] = round(rec, 5)
        out["minority_n_eval"] = int(mask.sum())
    return out


def eval_knn_joint(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    classes: np.ndarray | None = None,
    k: int = 20,
    tau: float = 0.07,
    block_size: int = 512,
    minority_class: int | None = None,
    include_k1_and_unweighted: bool = True,
) -> tuple[dict[str, Any], np.ndarray]:
    """Block-computed cosine k-NN (fp64 norm -> fp32 GEMM -> fp64 votes) without giant RAM spikes.

    Computes temperature-weighted k-NN (matching cpu_analysis.py), and optionally 1-NN plus
    unweighted k-NN vote from the SAME similarity blocks.
    """
    cls = np.unique(y_tr) if classes is None else np.asarray(classes, dtype=np.int64)
    cls_to_pos = {int(c): i for i, c in enumerate(cls)}
    y_tr_pos = np.array([cls_to_pos[int(c)] for c in y_tr], dtype=np.int64)
    n_cls = len(cls)

    tr_u64, tr_zero = _l2_normalize_fp64(x_tr)
    ev_u64, ev_zero = _l2_normalize_fp64(x_ev)
    tr32 = tr_u64.astype(np.float32, copy=False)
    ev32 = ev_u64.astype(np.float32, copy=False)

    n_ev = ev32.shape[0]
    k_eff = min(int(k), tr32.shape[0])
    preds_w20 = np.empty(n_ev, dtype=np.int64)
    preds_k1 = np.empty(n_ev, dtype=np.int64) if include_k1_and_unweighted else None
    preds_u20 = np.empty(n_ev, dtype=np.int64) if include_k1_and_unweighted else None

    for start in range(0, n_ev, block_size):
        end = min(start + block_size, n_ev)
        sims = ev32[start:end] @ tr32.T  # (B, N_tr) float32
        b_len = end - start
        rows = np.arange(b_len)

        if preds_k1 is not None:
            preds_k1[start:end] = cls[y_tr_pos[np.argmax(sims, axis=1)]]

        if k_eff == 1:
            top_pos = y_tr_pos[np.argmax(sims, axis=1)]
            preds_w20[start:end] = cls[top_pos]
            if preds_u20 is not None:
                preds_u20[start:end] = cls[top_pos]
        else:
            topk_idx = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
            topk_sims = np.take_along_axis(sims, topk_idx, axis=1).astype(np.float64)
            topk_pos = y_tr_pos[topk_idx]
            weights = np.exp((topk_sims - topk_sims.max(axis=1, keepdims=True)) / float(tau))
            votes_w = np.zeros((b_len, n_cls), dtype=np.float64)
            for j in range(k_eff):
                np.add.at(votes_w, (rows, topk_pos[:, j]), weights[:, j])
            preds_w20[start:end] = cls[votes_w.argmax(axis=1)]

            if preds_u20 is not None:
                votes_u = np.zeros((b_len, n_cls), dtype=np.int64)
                for j in range(k_eff):
                    np.add.at(votes_u, (rows, topk_pos[:, j]), 1)
                preds_u20[start:end] = cls[votes_u.argmax(axis=1)]

    res: dict[str, Any] = {
        "knn20": _classification_metrics(y_ev, preds_w20, cls, minority_class=minority_class),
        "zero_norm_train": tr_zero,
        "zero_norm_eval": ev_zero,
    }
    if preds_k1 is not None and preds_u20 is not None:
        res["knn1"] = _classification_metrics(y_ev, preds_k1, cls, minority_class=minority_class)
        res["knn20_unweighted"] = _classification_metrics(y_ev, preds_u20, cls, minority_class=minority_class)
    return res, preds_w20


def eval_nearest_centroid(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    classes: np.ndarray | None = None,
    minority_class: int | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Cosine nearest-class-centroid classifier fitted strictly on train (fp64 accumulation).

    Note: averages unnormalized train embeddings per class before L2-normalizing centroids.
    """
    cls = np.unique(y_tr) if classes is None else np.asarray(classes, dtype=np.int64)
    x_tr64 = np.asarray(x_tr, dtype=np.float64)
    centroids = np.stack([x_tr64[y_tr == c].mean(axis=0) for c in cls], axis=0)
    c_norm, _ = _l2_normalize_fp64(centroids)
    ev_norm, _ = _l2_normalize_fp64(x_ev)
    preds = cls[np.argmax(ev_norm @ c_norm.T, axis=1)]
    return _classification_metrics(y_ev, preds, cls, minority_class=minority_class), preds


def _solve_ridge_gcv_svd(
    xc: np.ndarray,
    yc: np.ndarray,
    *,
    rel_alphas: np.ndarray = RIDGE_REL_ALPHAS,
) -> tuple[np.ndarray, float, bool]:
    """Exact analytic SVD-GCV Ridge with centered intercept (scale-invariant alpha grid)."""
    n = xc.shape[0]
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    s2 = s * s
    uty = u.T @ yc
    yc_norm_sq = float(np.sum(yc * yc))
    uty_norm_sq = float(np.sum(uty * uty))
    orth_resid_sq = max(yc_norm_sq - uty_norm_sq, 0.0)
    uty_row_sq = np.sum(uty * uty, axis=1)

    scale = max(float(np.mean(s2)), 1e-12)
    eff_alphas = scale * rel_alphas

    best_alpha = float(eff_alphas[0])
    best_gcv = float("inf")
    best_idx = 0
    for idx_a, a in enumerate(eff_alphas):
        af = float(a)
        shrink = af / (s2 + af)
        rss = orth_resid_sq + float(np.sum((shrink * shrink) * uty_row_sq))
        df_eff = 1.0 + float(np.sum(s2 / (s2 + af)))
        denom = max(1.0 - df_eff / float(n), 1e-6)
        gcv = (rss / float(n)) / (denom * denom)
        if gcv < best_gcv:
            best_gcv = gcv
            best_alpha = af
            best_idx = idx_a

    filt = s / (s2 + best_alpha)
    w = vt.T @ (filt[:, None] * uty)
    at_boundary = bool(best_idx == 0 or best_idx == len(eff_alphas) - 1)
    return w, best_alpha, at_boundary


def eval_ridge_classifier_gcv(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    classes: np.ndarray | None = None,
    rel_alphas: np.ndarray = RIDGE_REL_ALPHAS,
    minority_class: int | None = None,
) -> dict[str, Any]:
    """Multi-class one-hot Ridge classifier with scale-invariant analytic SVD GCV."""
    x_tr64 = np.asarray(x_tr, dtype=np.float64)
    x_ev64 = np.asarray(x_ev, dtype=np.float64)
    n = x_tr64.shape[0]
    cls = np.unique(y_tr) if classes is None else np.asarray(classes, dtype=np.int64)
    cls_to_pos = {int(c): i for i, c in enumerate(cls)}
    y_oh = np.zeros((n, len(cls)), dtype=np.float64)
    for i, c in enumerate(y_tr):
        y_oh[i, cls_to_pos[int(c)]] = 1.0

    mu_x = x_tr64.mean(axis=0, keepdims=True)
    mu_y = y_oh.mean(axis=0, keepdims=True)
    w, best_alpha, at_boundary = _solve_ridge_gcv_svd(x_tr64 - mu_x, y_oh - mu_y, rel_alphas=rel_alphas)
    logits = (x_ev64 - mu_x) @ w + mu_y
    preds = cls[np.argmax(logits, axis=1)]
    out: dict[str, Any] = _classification_metrics(y_ev, preds, cls, minority_class=minority_class)
    out["best_alpha"] = best_alpha
    out["alpha_at_boundary"] = at_boundary
    return out


def paired_bootstrap_ci(
    diff: np.ndarray, *, n_boot: int = 2000, seed: int = 202604, chunk: int = 500
) -> dict[str, float]:
    """Conditional paired percentile bootstrap 95% CI on per-sample eval indicator deltas."""
    arr = np.asarray(diff, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    means = np.empty(int(n_boot), dtype=np.float64)
    for start in range(0, int(n_boot), int(chunk)):
        b = min(int(chunk), int(n_boot) - start)
        idx = rng.integers(0, n, size=(b, n))
        means[start : start + b] = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(arr.mean()), 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
    }


def paired_bootstrap_f1_delta_ci(
    y_ev: np.ndarray,
    preds_cand: np.ndarray,
    preds_base: np.ndarray,
    *,
    classes: np.ndarray,
    minority_class: int | None = None,
    n_boot: int = 1000,
    seed: int = 202605,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI on macro-F1 (and minority F1/recall if given) by resampling eval rows."""
    n = len(y_ev)
    cls_list = [int(c) for c in classes]
    cls_to_pos = {c: i for i, c in enumerate(cls_list)}
    rng = np.random.default_rng(seed)
    macro_d = np.empty(int(n_boot), dtype=np.float64)
    min_f1_d = np.empty(int(n_boot), dtype=np.float64) if minority_class is not None else None
    min_rec_d = np.empty(int(n_boot), dtype=np.float64) if minority_class is not None else None

    for i in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        yb = y_ev[idx]
        pc = preds_cand[idx]
        pb = preds_base[idx]
        f1_c = f1_score(yb, pc, labels=cls_list, average=None, zero_division=0)
        f1_b = f1_score(yb, pb, labels=cls_list, average=None, zero_division=0)
        macro_d[i] = float(f1_c.mean() - f1_b.mean())
        if minority_class is not None and min_f1_d is not None and min_rec_d is not None:
            mc = int(minority_class)
            pos = cls_to_pos[mc]
            min_f1_d[i] = float(f1_c[pos] - f1_b[pos])
            mask = yb == mc
            if mask.any():
                min_rec_d[i] = float((pc[mask] == mc).mean() - (pb[mask] == mc).mean())
            else:
                min_rec_d[i] = 0.0

    # Point estimates
    pt_c = f1_score(y_ev, preds_cand, labels=cls_list, average=None, zero_division=0)
    pt_b = f1_score(y_ev, preds_base, labels=cls_list, average=None, zero_division=0)
    lo_m, hi_m = np.percentile(macro_d, [2.5, 97.5])
    out: dict[str, Any] = {
        "delta_macro_f1": {
            "mean": round(float(pt_c.mean() - pt_b.mean()), 5),
            "ci95_lo": round(float(lo_m), 5),
            "ci95_hi": round(float(hi_m), 5),
        }
    }
    if minority_class is not None and min_f1_d is not None and min_rec_d is not None:
        mc = int(minority_class)
        pos = cls_to_pos[mc]
        lo_f, hi_f = np.percentile(min_f1_d, [2.5, 97.5])
        lo_r, hi_r = np.percentile(min_rec_d, [2.5, 97.5])
        mask = y_ev == mc
        pt_rec = float((preds_cand[mask] == mc).mean() - (preds_base[mask] == mc).mean()) if mask.any() else 0.0
        out["delta_minority_f1"] = {
            "mean": round(float(pt_c[pos] - pt_b[pos]), 5),
            "ci95_lo": round(float(lo_f), 5),
            "ci95_hi": round(float(hi_f), 5),
        }
        out["delta_minority_recall"] = {
            "mean": round(pt_rec, 5),
            "ci95_lo": round(float(lo_r), 5),
            "ci95_hi": round(float(hi_r), 5),
        }
    return out


def score_retrieval_fp64(
    yh_c: np.ndarray, ye_c: np.ndarray, *, tol: float = 1e-12
) -> tuple[dict[str, Any], np.ndarray]:
    """Tie-safe expected R@1 / R@10 in fp64 under uniform random tie-breaking.

    Rejects non-finite inputs. Returns (metrics_dict, per_query_r1_credits).
    """
    yh_n, z_pred = _l2_normalize_fp64(yh_c)
    ye_n, z_tgt = _l2_normalize_fp64(ye_c)
    sims = yh_n @ ye_n.T  # (N_ev, N_ev) float64
    diag = np.diag(sims)
    strict = (sims > diag[:, None] + tol).sum(axis=1)
    ties = (np.abs(sims - diag[:, None]) <= tol).sum(axis=1)  # >= 1 (includes self)
    r1_vec = np.clip((1.0 - strict) / ties, 0.0, 1.0)
    r10_vec = np.clip((10.0 - strict) / ties, 0.0, 1.0)
    return (
        {
            "r1": round(float(r1_vec.mean()), 5),
            "r10": round(float(r10_vec.mean()), 5),
            "mean_cos": round(float(diag.mean()), 5),
            "tie_rate": round(float((ties > 1).mean()), 5),
            "zero_norm_pred": z_pred,
            "zero_norm_tgt": z_tgt,
        },
        r1_vec,
    )


def eval_cross_model_alignment(
    x_tr: np.ndarray,
    x_ev: np.ndarray,
    y_tr: np.ndarray,
    y_ev: np.ndarray,
    *,
    y_tr_labels: np.ndarray,
    y_ev_labels: np.ndarray,
    anchor_idx: np.ndarray,
    anchor_target_perm: np.ndarray | None = None,
    compute_ridge: bool = True,
    compute_transferred_knn: bool = True,
    target_w_inv: np.ndarray | None = None,
    shared_target_ev_centered: np.ndarray | None = None,
    return_per_query_r1: bool = False,
    return_fit_params: bool = False,
    rel_alphas: np.ndarray = RIDGE_REL_ALPHAS,
) -> dict[str, Any]:
    """Fit orthogonal Procrustes (& optional SVD-GCV Ridge) on paired anchors; evaluate on eval.

    Requires d_x <= d_y for row-isometric orthogonal Procrustes Q Q^T = I_{d_x}.
    Optional `anchor_target_perm` permutes target anchor rows ONLY during fit (preserving
    eval correspondence) for global or within-class correspondence-null controls.
    Optional `target_w_inv` + `shared_target_ev_centered` back-projects predictions from a
    whitened target space into the shared `H_centered` target gallery to isolate mapping
    quality from target-gallery hubness changes.
    """
    xa = np.asarray(x_tr[anchor_idx], dtype=np.float64)
    ya_idx = anchor_idx if anchor_target_perm is None else anchor_idx[anchor_target_perm]
    ya = np.asarray(y_tr[ya_idx], dtype=np.float64)
    xe = np.asarray(x_ev, dtype=np.float64)
    ye = np.asarray(y_ev, dtype=np.float64)

    dx, dy = int(xa.shape[1]), int(ya.shape[1])
    if dx > dy:
        raise ValueError(f"Row-isometric Procrustes requires d_x <= d_y, got d_x={dx}, d_y={dy}")

    mu_x = xa.mean(axis=0, keepdims=True)
    mu_y = ya.mean(axis=0, keepdims=True)
    xac = xa - mu_x
    yac = ya - mu_y
    xec = xe - mu_x
    ye_c = ye - mu_y

    # 1. Orthogonal (or semi-orthogonal) Procrustes: Q = U V^T from SVD(X_c^T Y_c)
    cross = xac.T @ yac
    u_p, s_p, vt_p = np.linalg.svd(cross, full_matrices=False)
    q_proc = u_p @ vt_p
    rank_tol = max(float(s_p[0]) * 1e-10, 1e-15) if len(s_p) else 1e-15
    cross_num_rank = int((s_p > rank_tol).sum())
    # Fraction of centered target eval variance captured inside range(Q) = span(V_p)
    ye_proj = (ye_c @ vt_p.T) @ vt_p
    tgt_energy_in_range_q = float(np.sum(ye_proj**2) / max(float(np.sum(ye_c**2)), 1e-30))

    yhat_proc_c = xec @ q_proc

    classes = np.unique(y_tr_labels)
    y_tr_c = (np.asarray(y_tr, dtype=np.float64) - mu_y) if compute_transferred_knn else None

    def _score(yhat_c: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        m, r1_vec = score_retrieval_fp64(yhat_c, ye_c)
        if compute_transferred_knn and y_tr_c is not None:
            km, _ = eval_knn_joint(
                y_tr_c, y_tr_labels, yhat_c, y_ev_labels,
                classes=classes, k=20, include_k1_and_unweighted=False,
            )
            m["transferred_knn_acc"] = km["knn20"]["acc"]
            m["transferred_knn_macro_f1"] = km["knn20"]["macro_f1"]
        if target_w_inv is not None and shared_target_ev_centered is not None:
            # Back-project whitened prediction into shared H_centered target gallery
            yh_back = yhat_c @ target_w_inv
            m_back, _ = score_retrieval_fp64(yh_back, shared_target_ev_centered)
            m["shared_gallery_r1"] = m_back["r1"]
            m["shared_gallery_r10"] = m_back["r10"]
            m["shared_gallery_mean_cos"] = m_back["mean_cos"]
        return m, r1_vec

    proc_m, proc_r1_vec = _score(yhat_proc_c)
    out: dict[str, Any] = {
        "n_paired_anchors": int(xa.shape[0]),
        "d_source": dx,
        "d_target": dy,
        "cross_cov_num_rank": cross_num_rank,
        "nonunique_procrustes": bool(cross_num_rank < min(dx, dy)),
        "target_energy_in_range_q": round(tgt_energy_in_range_q, 5),
        "procrustes": proc_m,
    }
    if return_per_query_r1:
        out["_proc_r1_vec"] = proc_r1_vec
    if return_fit_params:
        out["_fit_params"] = {"mu_x": mu_x, "mu_y": mu_y, "Q": q_proc}

    if compute_ridge:
        w_ridge, best_alpha, at_boundary = _solve_ridge_gcv_svd(xac, yac, rel_alphas=rel_alphas)
        yhat_ridge_c = xec @ w_ridge
        ridge_m, ridge_r1_vec = _score(yhat_ridge_c)
        ridge_m["best_alpha"] = best_alpha
        ridge_m["alpha_at_boundary"] = at_boundary
        out["ridge"] = ridge_m
        if return_per_query_r1:
            out["_ridge_r1_vec"] = ridge_r1_vec
        if return_fit_params:
            out["_fit_params"]["W_ridge"] = w_ridge
            out["_fit_params"]["best_alpha"] = best_alpha

    return out


def _arm_name(run_ref: str) -> str:
    run_id = run_ref.split("/")[1]
    for suf in ("-s42", "-s43"):
        if run_id.endswith(suf):
            return run_id[: -len(suf)]
    return run_id


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _within_class_permutation(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute indices strictly within each class (breaks instance pairs, preserves class pairs)."""
    perm = np.arange(len(labels), dtype=np.int64)
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if len(idx) > 1:
            perm[idx] = rng.permutation(idx)
    return perm


def _verify_and_load_suite(
    run_refs: tuple[str, ...], cache_dir: str | None = None
) -> tuple[
    dict[str, Any],
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    str,
    dict[str, Any],
]:
    """Load all runs and fail-closed verify cross-bank split, sample ID, order & label identity."""
    handles: dict[str, Any] = {}
    cached_h: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cached_z: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cached_crops: dict[str, np.ndarray] = {}

    ref_split_name: str | None = None
    ref_eval_split: str | None = None
    ref_ord_hashes: dict[str, str] | None = None
    ref_y_tr: np.ndarray | None = None
    ref_y_ev: np.ndarray | None = None
    n_train = 0
    n_eval = 0

    for ref in run_refs:
        h = load(ref, cache_dir=cache_dir)
        handles[ref] = h
        keys = set(h.keys())
        ev_sp = "val" if any(k.startswith("val/") for k in keys) else "test"
        ord_hashes = dict(h.extraction.get("ordered_samples_sha256", {}))
        y_tr_cur = np.asarray(h.y("train"), dtype=np.int64)
        y_ev_cur = np.asarray(h.y(ev_sp), dtype=np.int64)

        if ref_split_name is None:
            ref_split_name = str(h.split_name)
            ref_eval_split = ev_sp
            ref_ord_hashes = ord_hashes
            ref_y_tr = y_tr_cur
            ref_y_ev = y_ev_cur
            n_train = len(y_tr_cur)
            n_eval = len(y_ev_cur)
            # Verify within-split ID uniqueness, and cross-split disjointness where IDs are globally scoped.
            # Note: galaxy10-decals stores split-relative paths `class_XX/{idx_in_split:05d}.png`,
            # so `id` is unique within each split while `(split, id)` is globally unique.
            tr_id_list = [str(r["id"]) for r in h._split_rows if r.get("split") == "train"]
            ev_id_list = [str(r["id"]) for r in h._split_rows if r.get("split") == ev_sp]
            if len(set(tr_id_list)) != len(tr_id_list):
                raise RuntimeError(f"Duplicate train sample IDs in {ref}")
            if len(set(ev_id_list)) != len(ev_id_list):
                raise RuntimeError(f"Duplicate eval sample IDs in {ref}")
            bare_overlap = set(tr_id_list) & set(ev_id_list)
            if bare_overlap and ref_split_name != "galaxy10-decals":
                raise RuntimeError(f"Train/eval sample ID overlap ({len(bare_overlap)}) in {ref}")
        else:
            if str(h.split_name) != ref_split_name:
                raise RuntimeError(f"Split mismatch in {ref}: {h.split_name!r} vs {ref_split_name!r}")
            if ev_sp != ref_eval_split:
                raise RuntimeError(f"Eval split mismatch in {ref}: {ev_sp!r} vs {ref_eval_split!r}")
            if ord_hashes != ref_ord_hashes:
                raise RuntimeError(f"ordered_samples_sha256 mismatch in {ref}: {ord_hashes} vs {ref_ord_hashes}")
            assert ref_y_tr is not None and ref_y_ev is not None
            if not np.array_equal(y_tr_cur, ref_y_tr):
                raise RuntimeError(f"Train label array mismatch in {ref}")
            if not np.array_equal(y_ev_cur, ref_y_ev):
                raise RuntimeError(f"Eval label array mismatch in {ref}")

        h_tr = np.asarray(h["train/cls_l12_post_ln"], dtype=np.float32)
        h_ev = np.asarray(h[f"{ev_sp}/cls_l12_post_ln"], dtype=np.float32)
        z_tr = np.asarray(h["train/proj_z"], dtype=np.float32)
        z_ev = np.asarray(h[f"{ev_sp}/proj_z"], dtype=np.float32)
        if h_tr.shape[0] != n_train or h_ev.shape[0] != n_eval:
            raise RuntimeError(f"CLS row count mismatch in {ref}")
        if z_tr.shape[0] != n_train or z_ev.shape[0] != n_eval:
            raise RuntimeError(f"proj_z row count mismatch in {ref}")
        cached_h[ref] = (h_tr, h_ev)
        cached_z[ref] = (z_tr, z_ev)

        if _arm_name(ref) in CW_FLAGSHIP_ARMS and "crops.safetensors" in h.extraction["files"]:
            crops = np.asarray(h["train/two_crop_cls_l12_post_ln"], dtype=np.float32)
            if crops.shape[0] != n_train:
                raise RuntimeError(f"Crops row count mismatch in {ref}")
            cached_crops[ref] = crops

    assert ref_y_tr is not None and ref_y_ev is not None and ref_eval_split is not None
    correspondence = {
        "split_name": ref_split_name,
        "eval_split": ref_eval_split,
        "ordered_samples_sha256": ref_ord_hashes,
        "within_split_ids_unique_verified": True,
        "train_eval_bare_id_disjoint": ref_split_name != "galaxy10-decals",
        "train_eval_id_note": (
            "galaxy10-decals uses split-relative IDs class_XX/{idx_in_split:05d}.png from HF train/test splits"
            if ref_split_name == "galaxy10-decals"
            else "globally scoped train/val sample IDs verified disjoint"
        ),
        "cross_bank_labels_and_hashes_identical": True,
    }
    return handles, cached_h, cached_z, cached_crops, ref_y_tr, ref_y_ev, ref_eval_split, correspondence


def _audit_suite(
    suite_name: str,
    run_refs: tuple[str, ...],
    *,
    minority_class: int | None,
    run_alignment: bool,
    run_subsample: bool,
    run_layers: bool,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    (
        handles,
        cached_h,
        cached_z,
        cached_crops,
        y_tr,
        y_ev,
        eval_split,
        correspondence,
    ) = _verify_and_load_suite(run_refs, cache_dir=cache_dir)

    n_train, n_eval = len(y_tr), len(y_ev)
    classes = np.unique(y_tr)
    print(
        f"  [{suite_name}] Loaded & verified {len(run_refs)} runs "
        f"(train={n_train}, {eval_split}={n_eval}) in {time.time() - t0:.1f}s",
        flush=True,
    )

    # Fit compact (mu, W) specs for every run and drop raw crops immediately to cap RAM
    specs_by_run: dict[str, dict[str, LinearTransformSpec]] = {}
    meta_by_run: dict[str, dict[str, Any]] = {}
    for ref in run_refs:
        h_tr, _ = cached_h[ref]
        z_tr, _ = cached_z[ref]
        crops = cached_crops.pop(ref, None)
        smap, smeta = build_transform_specs(h_tr, z_tr=z_tr, crops_tr=crops)
        specs_by_run[ref] = smap
        meta_by_run[ref] = smeta

    def _materialize(ref: str, tname: str) -> tuple[np.ndarray, np.ndarray]:
        spec = specs_by_run[ref][tname]
        tr_raw, ev_raw = cached_h[ref] if spec.source == "H" else cached_z[ref]
        return spec.apply(tr_raw), spec.apply(ev_raw)

    # Part A: In-modality downstream readouts across all runs & transforms
    ta = time.time()
    part_a: dict[str, Any] = {}
    for ref in run_refs:
        run_out: dict[str, Any] = {"meta": meta_by_run[ref], "transforms": {}}
        preds_knn20: dict[str, np.ndarray] = {}
        preds_cent: dict[str, np.ndarray] = {}

        for tname in specs_by_run[ref]:
            x_tr, x_ev = _materialize(ref, tname)
            knn_res, p20 = eval_knn_joint(
                x_tr, y_tr, x_ev, y_ev, classes=classes, k=20, minority_class=minority_class
            )
            cent_m, pc = eval_nearest_centroid(
                x_tr, y_tr, x_ev, y_ev, classes=classes, minority_class=minority_class
            )
            ridge_m = eval_ridge_classifier_gcv(
                x_tr, y_tr, x_ev, y_ev, classes=classes, minority_class=minority_class
            )
            spec_m = compute_spectrum_stats(x_ev)
            preds_knn20[tname] = p20
            preds_cent[tname] = pc
            run_out["transforms"][tname] = {
                "spectrum": spec_m,
                "knn20": knn_res["knn20"],
                "knn20_unweighted": knn_res["knn20_unweighted"],
                "knn1": knn_res["knn1"],
                "nearest_centroid": cent_m,
                "ridge_gcv": ridge_m,
            }

        # Conditional paired eval-example bootstrap CIs vs H_centered for ALL transforms
        c_base_k = (preds_knn20["H_centered"] == y_ev).astype(np.float64)
        c_base_c = (preds_cent["H_centered"] == y_ev).astype(np.float64)
        ci_block: dict[str, Any] = {}
        for cmp_key in specs_by_run[ref]:
            if cmp_key in ("H_raw", "H_centered", "Z_head_raw"):
                continue
            entry_ci: dict[str, Any] = {
                "delta_knn20_acc_vs_centered": paired_bootstrap_ci(
                    (preds_knn20[cmp_key] == y_ev).astype(np.float64) - c_base_k
                ),
                "delta_centroid_acc_vs_centered": paired_bootstrap_ci(
                    (preds_cent[cmp_key] == y_ev).astype(np.float64) - c_base_c
                ),
            }
            if cmp_key in ("H_lw_zca", "H_tikh_eta0p1", "H_tikh_eta0p5", "H_tikh_eta0p7", "H_cw_lw", "Z_head_centered"):
                entry_ci["knn20_f1_vs_centered"] = paired_bootstrap_f1_delta_ci(
                    y_ev, preds_knn20[cmp_key], preds_knn20["H_centered"],
                    classes=classes, minority_class=minority_class, n_boot=600,
                )
            ci_block[cmp_key] = entry_ci
        run_out["conditional_paired_eval_ci_vs_centered"] = ci_block
        part_a[ref] = run_out
    print(f"  [{suite_name}] Part A done in {time.time() - ta:.1f}s", flush=True)

    # Part B: Intra-modal vision PRH alignment
    part_b: dict[str, Any] = {}
    if run_alignment:
        tb = time.time()
        rng = np.random.default_rng(202604)
        anchor_1024 = np.sort(rng.choice(n_train, size=min(1024, n_train), replace=False))
        anchor_full = np.arange(n_train, dtype=np.int64)
        anchor_cls_counts = {int(c): int((y_tr[anchor_1024] == c).sum()) for c in classes}

        by_key = {ref.split("/")[1]: ref for ref in run_refs}
        pairs_one_sided: list[tuple[str, str, str]] = []
        # Cross-seed same-loss (including random-init -> random-init control!)
        for arm in ("mmse-lw", "sigreg-l0p02", "ccpr-0p01", "sph-log-swd", "random-init"):
            s42, s43 = f"{arm}-s42", f"{arm}-s43"
            if s42 in by_key and s43 in by_key:
                pairs_one_sided.append((f"xseed_{arm}_s42_to_s43", by_key[s42], by_key[s43]))
        # Cross-loss from mmse-lw (both seeds -> opposite-seed targets + random-init)
        target_arms = [
            a
            for a in ("sigreg-l0p02", "shared-gauss", "infonce-t0p1", "visreg-111-l0p6", "ccpr-0p01", "sph-log-swd", "random-init")
            if f"{a}-s42" in by_key and f"{a}-s43" in by_key
        ]
        for s_src, s_tgt in (("s42", "s43"), ("s43", "s42")):
            src_ref = by_key.get(f"mmse-lw-{s_src}")
            if src_ref is None:
                continue
            for t_arm in target_arms:
                pairs_one_sided.append((f"xloss_mmse_{s_src}_to_{t_arm}_{s_tgt}", src_ref, by_key[f"{t_arm}-{s_tgt}"]))
        # Reverse direction (including random-init -> mmse-lw!) + non-MMSE cross-loss pairs
        if "mmse-lw-s43" in by_key:
            for s_arm in ("sigreg-l0p02", "ccpr-0p01", "sph-log-swd", "random-init"):
                if f"{s_arm}-s42" in by_key:
                    pairs_one_sided.append((f"xloss_{s_arm}_s42_to_mmse_s43", by_key[f"{s_arm}-s42"], by_key["mmse-lw-s43"]))
        if "sigreg-l0p02-s42" in by_key and "ccpr-0p01-s43" in by_key:
            pairs_one_sided.append(("xloss_sigreg_s42_to_ccpr_s43", by_key["sigreg-l0p02-s42"], by_key["ccpr-0p01-s43"]))
        if "sph-log-swd-s42" in by_key and "sigreg-l0p02-s43" in by_key:
            pairs_one_sided.append(("xloss_sph_log_swd_s42_to_sigreg_s43", by_key["sph-log-swd-s42"], by_key["sigreg-l0p02-s43"]))

        one_sided_res: dict[str, Any] = {}
        for pname, sref, tref in pairs_one_sided:
            tgt_tr, tgt_ev = _materialize(tref, "H_centered")
            per_t: dict[str, Any] = {}
            r1_vecs: dict[str, np.ndarray] = {}
            for tname in specs_by_run[sref]:
                if tname in ("H_raw", "Z_head_raw"):
                    continue
                src_tr, src_ev = _materialize(sref, tname)
                al = eval_cross_model_alignment(
                    src_tr, src_ev, tgt_tr, tgt_ev,
                    y_tr_labels=y_tr, y_ev_labels=y_ev, anchor_idx=anchor_1024,
                    return_per_query_r1=True,
                )
                r1_vecs[tname] = al.pop("_proc_r1_vec")
                al.pop("_ridge_r1_vec", None)
                per_t[tname] = al
            # Paired eval-query R@1 CI vs H_centered for key transforms
            r1_ci: dict[str, Any] = {}
            base_v = r1_vecs["H_centered"]
            for ck in ("H_lw_zca", "H_tikh_eta0p1", "H_tikh_eta0p5", "H_tikh_eta0p7", "H_cw_lw", "H_pca256_centered", "Z_head_centered"):
                if ck in r1_vecs:
                    r1_ci[ck] = paired_bootstrap_ci(r1_vecs[ck] - base_v)
            one_sided_res[pname] = {
                "source": sref,
                "target": tref,
                "target_fixed": "H_centered",
                "budgets": {"n_unpaired_cov_fit": n_train, "n_paired_anchors": int(len(anchor_1024)), "n_target_knn_bank": n_train},
                "results_n1024": per_t,
                "paired_proc_r1_ci_vs_centered": r1_ci,
            }

        # Complete 2x2 factorial + symmetric Z->Z + shared-gallery back-projection + random-init controls
        factorial_res: dict[str, Any] = {}
        sym_pairs: list[tuple[str, str, str]] = []
        if "mmse-lw-s42" in by_key and "mmse-lw-s43" in by_key:
            sym_pairs.append(("xseed_mmse_s42_to_s43", by_key["mmse-lw-s42"], by_key["mmse-lw-s43"]))
        for t_arm in ("sigreg-l0p02", "ccpr-0p01", "sph-log-swd", "infonce-t0p1", "visreg-111-l0p6", "random-init"):
            if "mmse-lw-s42" in by_key and f"{t_arm}-s43" in by_key:
                sym_pairs.append((f"xloss_mmse_s42_to_{t_arm}_s43", by_key["mmse-lw-s42"], by_key[f"{t_arm}-s43"]))
        if "random-init-s42" in by_key and "random-init-s43" in by_key:
            sym_pairs.append(("xseed_random_init_s42_to_s43", by_key["random-init-s42"], by_key["random-init-s43"]))

        sym_tlist = (
            "H_centered", "H_lw_zca", "H_tikh_eta0p1", "H_tikh_eta0p3",
            "H_tikh_eta0p5", "H_tikh_eta0p7", "H_tikh_eta1p0", "Z_head_centered", "Z_head_tikh_eta0p7",
        )
        for pname, sref, tref in sym_pairs:
            src_c_tr, src_c_ev = _materialize(sref, "H_centered")
            tgt_c_tr, tgt_c_ev = _materialize(tref, "H_centered")
            # Target eval centered on anchor mean for exact shared-gallery comparison
            tgt_c_ev_anchor_centered = tgt_c_ev - tgt_c_tr[anchor_1024].mean(axis=0, keepdims=True)
            res_sym_1024: dict[str, Any] = {}
            res_tgt_only_1024: dict[str, Any] = {}
            res_sym_full: dict[str, Any] = {}

            for tname in sym_tlist:
                src_tr, src_ev = _materialize(sref, tname)
                tgt_tr, tgt_ev = _materialize(tref, tname)
                t_spec = specs_by_run[tref][tname]
                w_inv = t_spec.w_inv if t_spec.source == "H" else None
                shared_ev = tgt_c_ev_anchor_centered if w_inv is not None else None
                res_sym_1024[tname] = eval_cross_model_alignment(
                    src_tr, src_ev, tgt_tr, tgt_ev,
                    y_tr_labels=y_tr, y_ev_labels=y_ev, anchor_idx=anchor_1024,
                    target_w_inv=w_inv, shared_target_ev_centered=shared_ev,
                )
                # Target-only cell (H_centered -> T(H_tgt)) to complete the 2x2 factorial
                if tname in ("H_lw_zca", "H_tikh_eta0p1", "H_tikh_eta0p7"):
                    res_tgt_only_1024[tname] = eval_cross_model_alignment(
                        src_c_tr, src_c_ev, tgt_tr, tgt_ev,
                        y_tr_labels=y_tr, y_ev_labels=y_ev, anchor_idx=anchor_1024,
                        compute_ridge=False, target_w_inv=w_inv, shared_target_ev_centered=shared_ev,
                    )
                if tname in ("H_centered", "H_lw_zca", "H_tikh_eta0p1", "H_tikh_eta0p7", "Z_head_centered"):
                    tgt_c_ev_full_c = tgt_c_ev - tgt_c_tr.mean(axis=0, keepdims=True)
                    res_sym_full[tname] = eval_cross_model_alignment(
                        src_tr, src_ev, tgt_tr, tgt_ev,
                        y_tr_labels=y_tr, y_ev_labels=y_ev, anchor_idx=anchor_full,
                        target_w_inv=w_inv, shared_target_ev_centered=tgt_c_ev_full_c if w_inv is not None else None,
                    )

            factorial_res[pname] = {
                "source": sref,
                "target": tref,
                "symmetric_n1024": res_sym_1024,
                "target_only_centered_to_T_n1024": res_tgt_only_1024,
                "symmetric_full_train": res_sym_full,
            }

        # Correspondence-shuffled nulls (global & within-class) + anchor-only whitening check
        # on flagship cross-loss pair (mmse-lw-s42 -> sigreg-l0p02-s43)
        nulls_and_anchor_only: dict[str, Any] = {}
        if "mmse-lw-s42" in by_key and "sigreg-l0p02-s43" in by_key:
            sref, tref = by_key["mmse-lw-s42"], by_key["sigreg-l0p02-s43"]
            rng_null = np.random.default_rng(99001)
            perm_global = rng_null.permutation(len(anchor_1024))
            perm_within = _within_class_permutation(y_tr[anchor_1024], rng_null)
            tgt_c_tr, tgt_c_ev = _materialize(tref, "H_centered")
            for tname in ("H_centered", "H_tikh_eta0p7"):
                src_tr, src_ev = _materialize(sref, tname)
                nulls_and_anchor_only[f"global_shuffle_{tname}"] = eval_cross_model_alignment(
                    src_tr, src_ev, tgt_c_tr, tgt_c_ev,
                    y_tr_labels=y_tr, y_ev_labels=y_ev, anchor_idx=anchor_1024,
                    anchor_target_perm=perm_global, compute_transferred_knn=True,
                )
                nulls_and_anchor_only[f"within_class_shuffle_{tname}"] = eval_cross_model_alignment(
                    src_tr, src_ev, tgt_c_tr, tgt_c_ev,
                    y_tr_labels=y_tr, y_ev_labels=y_ev, anchor_idx=anchor_1024,
                    anchor_target_perm=perm_within, compute_transferred_knn=True,
                )
            # Anchor-only preprocessing: fit Tikhonov ZCA strictly on the 1,024 anchor rows
            h_s_tr, h_s_ev = cached_h[sref]
            for eta in (0.1, 0.7):
                mu_a, w_a, _, _ = fit_tikhonov_zca(h_s_tr[anchor_1024], eta=eta)
                src_a_tr = (np.asarray(h_s_tr, dtype=np.float64) - mu_a) @ w_a
                src_a_ev = (np.asarray(h_s_ev, dtype=np.float64) - mu_a) @ w_a
                nulls_and_anchor_only[f"anchor_only_cov_tikh_eta{str(eta).replace('.', 'p')}"] = eval_cross_model_alignment(
                    src_a_tr, src_a_ev, tgt_c_tr, tgt_c_ev,
                    y_tr_labels=y_tr, y_ev_labels=y_ev, anchor_idx=anchor_1024,
                )

        part_b = {
            "anchor_1024_class_counts": anchor_cls_counts,
            "one_sided_target_centered": one_sided_res,
            "factorial_and_symmetric": factorial_res,
            "nulls_and_anchor_only_cov": nulls_and_anchor_only,
        }
        print(f"  [{suite_name}] Part B done in {time.time() - tb:.1f}s", flush=True)

    # Part C: Subsample preprocessing stability (paired nested draws across arms, 5 draws, ddof=1)
    part_c: dict[str, Any] = {}
    if run_subsample:
        tc = time.time()
        by_key = {ref.split("/")[1]: ref for ref in run_refs}
        n_draws = 5
        sub_sizes = tuple(s for s in (512, 1024, 2048, 4096) if s < n_train)
        # Generate paired nested permutations shared identically across all arms
        draw_perms = [np.random.default_rng(77001 + d).permutation(n_train) for d in range(n_draws)]
        anchor_1024 = np.sort(np.random.default_rng(202604).choice(n_train, size=min(1024, n_train), replace=False))
        tgt_ref = by_key.get("sigreg-l0p02-s43")
        tgt_pair = _materialize(tgt_ref, "H_centered") if tgt_ref is not None else None

        for arm in ("mmse-lw", "sigreg-l0p02", "ccpr-0p01", "sph-log-swd"):
            ref = by_key.get(f"{arm}-s42")
            if ref is None:
                continue
            h_tr, h_ev = cached_h[ref]
            h_tr64 = np.asarray(h_tr, dtype=np.float64)
            h_ev64 = np.asarray(h_ev, dtype=np.float64)
            arm_sub: dict[str, Any] = {}
            for n_sub in sub_sizes:
                draws_out: dict[str, list[dict[str, float]]] = {
                    k: [] for k in ("H_lw_zca", "H_tikh_eta0p1", "H_tikh_eta0p5", "H_tikh_eta0p7")
                }
                for draw_id in range(n_draws):
                    idx = draw_perms[draw_id][:n_sub]
                    h_sub = h_tr64[idx]
                    mu_s = h_sub.mean(axis=0, keepdims=True)
                    ev_s, vec_s, mu_iso_s, alpha_s = _cov_eig_and_lw_alpha(h_sub - mu_s)

                    sh_s = np.maximum((1.0 - alpha_s) * ev_s + alpha_s * mu_iso_s, max(1e-12 * max(mu_iso_s, 1e-30), 1e-30))
                    w_lw_s = (vec_s * (1.0 / np.sqrt(sh_s))[None, :]) @ vec_s.T
                    cand_w = {"H_lw_zca": w_lw_s}
                    for eta in (0.1, 0.5, 0.7):
                        dm_s = np.maximum(ev_s + float(eta) * max(mu_iso_s, 1e-30), 1e-30)
                        cand_w[_eta_key(eta)] = (vec_s * (1.0 / np.sqrt(dm_s))[None, :]) @ vec_s.T

                    tr_c = h_tr64 - mu_s
                    ev_c = h_ev64 - mu_s
                    for cname, w_mat in cand_w.items():
                        x_tr_c = tr_c @ w_mat
                        x_ev_c = ev_c @ w_mat
                        km, _ = eval_knn_joint(
                            x_tr_c, y_tr, x_ev_c, y_ev,
                            classes=classes, k=20, minority_class=minority_class,
                            include_k1_and_unweighted=False,
                        )
                        rec_d: dict[str, float] = {
                            "knn20_acc": km["knn20"]["acc"],
                            "knn20_macro_f1": km["knn20"]["macro_f1"],
                        }
                        if tgt_pair is not None and arm == "mmse-lw":
                            al = eval_cross_model_alignment(
                                x_tr_c, x_ev_c, tgt_pair[0], tgt_pair[1],
                                y_tr_labels=y_tr, y_ev_labels=y_ev, anchor_idx=anchor_1024,
                                compute_ridge=False, compute_transferred_knn=False,
                            )
                            rec_d["proc_r1_to_sigreg"] = al["procrustes"]["r1"]
                        draws_out[cname].append(rec_d)

                arm_sub[f"n{n_sub}"] = {
                    cname: {
                        "summary": {
                            m: {
                                "mean": round(float(np.mean([d[m] for d in vals])), 5),
                                "sd": round(float(np.std([d[m] for d in vals], ddof=1)), 5),
                            }
                            for m in vals[0]
                        },
                        "draws": vals,
                    }
                    for cname, vals in draws_out.items()
                }
            part_c[ref] = arm_sub
        print(f"  [{suite_name}] Part C done in {time.time() - tc:.1f}s", flush=True)

    # Part D: Intermediate layer sweep (L3, L6, L9, L12 CLS + L12 patch_mean; includes random-init & eta=1.0)
    part_d: dict[str, Any] = {}
    if run_layers:
        td = time.time()
        by_key = {ref.split("/")[1]: ref for ref in run_refs}
        anchor_1024 = np.sort(np.random.default_rng(202604).choice(n_train, size=min(1024, n_train), replace=False))
        layer_keys = (
            ("cls_l03", "cls_l03_post_ln"),
            ("cls_l06", "cls_l06_post_ln"),
            ("cls_l09", "cls_l09_post_ln"),
            ("cls_l12", "cls_l12_post_ln"),
            ("patch_mean_l12", "patch_mean_l12_post_ln"),
        )
        for arm in ("mmse-lw", "sigreg-l0p02", "random-init"):
            ref42 = by_key.get(f"{arm}-s42")
            ref43 = by_key.get(f"{arm}-s43")
            if ref42 is None or ref43 is None:
                continue
            h42, h43 = handles[ref42], handles[ref43]
            k42, k43 = set(h42.keys()), set(h43.keys())
            arm_layers: dict[str, Any] = {}
            for lname, suffix in layer_keys:
                req = (f"train/{suffix}", f"{eval_split}/{suffix}")
                if not all(k in k42 and k in k43 for k in req):
                    continue
                x42_tr = np.asarray(h42[req[0]], dtype=np.float32)
                x42_ev = np.asarray(h42[req[1]], dtype=np.float32)
                x43_tr = np.asarray(h43[req[0]], dtype=np.float32)
                x43_ev = np.asarray(h43[req[1]], dtype=np.float32)
                s42, _ = build_transform_specs(x42_tr, etas=ETAS, include_pca256=False)
                mu43 = np.asarray(x43_tr, dtype=np.float64).mean(axis=0, keepdims=True)
                t43_c = (np.asarray(x43_tr, dtype=np.float64) - mu43, np.asarray(x43_ev, dtype=np.float64) - mu43)
                l_res: dict[str, Any] = {}
                for tname in ("H_centered", "H_lw_zca", "H_tikh_eta0p1", "H_tikh_eta0p3", "H_tikh_eta0p5", "H_tikh_eta0p7", "H_tikh_eta1p0"):
                    x_tr = s42[tname].apply(x42_tr)
                    x_ev = s42[tname].apply(x42_ev)
                    km, _ = eval_knn_joint(
                        x_tr, y_tr, x_ev, y_ev,
                        classes=classes, k=20, minority_class=minority_class,
                        include_k1_and_unweighted=False,
                    )
                    cm, _ = eval_nearest_centroid(x_tr, y_tr, x_ev, y_ev, classes=classes, minority_class=minority_class)
                    al = eval_cross_model_alignment(
                        x_tr, x_ev, t43_c[0], t43_c[1],
                        y_tr_labels=y_tr, y_ev_labels=y_ev, anchor_idx=anchor_1024,
                        compute_ridge=True, compute_transferred_knn=False,
                    )
                    l_res[tname] = {
                        "spectrum": compute_spectrum_stats(x_ev),
                        "knn20": km["knn20"],
                        "nearest_centroid": cm,
                        "xseed_s42_to_s43_proc_r1": al["procrustes"]["r1"],
                        "xseed_s42_to_s43_ridge_r1": al["ridge"]["r1"],
                    }
                arm_layers[lname] = l_res
            part_d[arm] = arm_layers
        print(f"  [{suite_name}] Part D done in {time.time() - td:.1f}s", flush=True)

    return {
        "suite": suite_name,
        "correspondence": correspondence,
        "eval_split": eval_split,
        "n_train": n_train,
        "n_eval": n_eval,
        "minority_class": minority_class,
        "n_runs": len(run_refs),
        "elapsed_sec": round(time.time() - t0, 2),
        "part_a_downstream": part_a,
        "part_b_alignment": part_b,
        "part_c_subsample": part_c,
        "part_d_layers": part_d,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Vision-P0 CPU spectral audit on archived ViT-S/8 banks.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/experiments/unified-vision-p0-spectral-audit/vision_p0_metrics.json"),
        help="Output JSON path.",
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["imagenette", "galaxy10", "ln_smallb"],
        choices=["imagenette", "galaxy10", "ln_smallb"],
    )
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Preserve already-completed suites in --out and only run missing suites.",
    )
    args = parser.parse_args()

    t_all = time.time()
    payload: dict[str, Any]
    if args.resume and args.out.is_file():
        payload = json.loads(args.out.read_text())
    else:
        payload = {
            "protocol": {
                "description": (
                    "Vision-P0 CPU-only audit of Tikhonov-damped ZCA, LW-ZCA, 2-crop C_w (clean-centered), "
                    "PCA-256 controls, and head_Z across archived ViT-S/8 embedding banks."
                ),
                "primary_carryover_eta": 0.7,
                "sensitivity_sweep_etas": list(ETAS),
                "eval_selection_note": (
                    "All transform parameters (mu, W, Ridge alpha, Procrustes Q) are fitted strictly on train rows. "
                    "Comparing five eta values on eval is an exploratory sensitivity sweep around the text-P0 eta=0.7 "
                    "carry-over hypothesis, not train-CV hyperparameter selection."
                ),
                "ridge_relative_alpha_grid": [
                    float(RIDGE_REL_ALPHAS[0]),
                    float(RIDGE_REL_ALPHAS[-1]),
                    int(len(RIDGE_REL_ALPHAS)),
                ],
                "alignment_paired_anchor_budget": 1024,
                "retrieval_tie_handling": "fp64_expected_uniform_random_tie_breaking_tol_1e-12",
                "ledoit_wolf_divisor": "n_sklearn_parity",
            },
            "suites": {},
        }

    suite_defs = {
        "imagenette": ("imagenette-400ep", IMAGENETTE_RUNS, None, True, True, True),
        "galaxy10": ("galaxy10-400ep", GALAXY10_RUNS, 4, True, True, True),
        "ln_smallb": ("imagenette-ln-and-small-batch", LN_SMALLB_RUNS, None, False, False, False),
    }

    for s_key in args.suites:
        if args.resume and s_key in payload.get("suites", {}):
            print(f"[Vision-P0] Skipping already-completed suite {s_key} (--resume)", flush=True)
            continue
        sname, refs, min_c, do_al, do_sub, do_lay = suite_defs[s_key]
        print(f"[Vision-P0] Auditing {sname} ({len(refs)} runs)...", flush=True)
        payload["suites"][s_key] = _audit_suite(
            sname,
            refs,
            minority_class=min_c,
            run_alignment=do_al,
            run_subsample=do_sub,
            run_layers=do_lay,
            cache_dir=args.cache_dir,
        )
        payload["total_elapsed_sec"] = round(time.time() - t_all, 2)
        _atomic_write_json(args.out, payload)
        print(f"[Vision-P0] Checkpointed {sname} -> {args.out}", flush=True)

    print(f"[Vision-P0] All suites done in {payload['total_elapsed_sec']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
