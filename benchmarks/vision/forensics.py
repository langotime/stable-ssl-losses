"""Frozen Vision readout forensics: L2 probe, raw/z-std/2-crop C_w k-NN, and pre-LN patch spikes."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from benchmarks.common.runtime import compute_rankme_and_pr

from .model import VisionJEPAEncoder


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def _cosine_knn_acc(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    k: int = 20,
    temperature: float = 0.07,
) -> float:
    """Temperature-weighted cosine k-NN classifier (standard ViT SSL protocol)."""
    tr = _l2_normalize(x_train.astype(np.float64))
    ev = _l2_normalize(x_eval.astype(np.float64))
    num_classes = int(max(y_train.max(), y_eval.max())) + 1
    k_eff = min(int(k), tr.shape[0])

    sims = ev @ tr.T
    topk_idx = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)
    weights = np.exp((topk_sims - topk_sims.max(axis=1, keepdims=True)) / float(temperature))
    topk_labels = y_train[topk_idx]

    votes = np.zeros((ev.shape[0], num_classes), dtype=np.float64)
    for c in range(num_classes):
        votes[:, c] = (weights * (topk_labels == c)).sum(axis=1)
    preds = votes.argmax(axis=1)
    return float(accuracy_score(y_eval, preds))


def _fit_cw_whitener(h1: np.ndarray, h2: np.ndarray, eps_rel: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Fit analytical shrunk 2-crop augmentation-noise whitener C_w^{-1/2} strictly in float64."""
    h1_64 = np.asarray(h1, dtype=np.float64)
    h2_64 = np.asarray(h2, dtype=np.float64)
    mean = 0.5 * (h1_64.mean(axis=0, keepdims=True) + h2_64.mean(axis=0, keepdims=True))
    diff = h1_64 - h2_64
    n, d = diff.shape
    cw = (diff.T @ diff) / (2.0 * n)
    mu = float(np.trace(cw) / d)
    # Analytical Ledoit-Wolf shrinkage toward isotropic mu * I
    sq_norms = np.sum(diff**2, axis=1)
    pi_hat = max(float(np.mean(sq_norms**2) / 4.0 - np.sum(cw**2)) / max(n - 1, 1), 0.0)
    delta_sq = max(float(np.sum(cw**2) - d * mu * mu), 1e-12)
    alpha = float(np.clip(pi_hat / delta_sq, 0.0, 1.0))
    cw_shrunk = (1.0 - alpha) * cw + alpha * mu * np.eye(d, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cw_shrunk)
    floor = max(mu * eps_rel, 1e-8)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, floor))
    whitener = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    return mean.astype(np.float64), whitener


@torch.no_grad()
def _extract_features_and_outliers(
    encoder: VisionJEPAEncoder,
    loader: Any,
    *,
    device: torch.device,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Extract last4 [CLS], L12 [CLS], and pre-LN (norm=False) vs post-LN (norm=True) patch spikes."""
    encoder.eval()
    depth = encoder.depth
    last4_indices = tuple(range(max(0, depth - 4), depth))
    last_idx = (depth - 1,)

    last4_list: list[np.ndarray] = []
    l12_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    pre_ln_ratios: list[np.ndarray] = []
    post_ln_ratios: list[np.ndarray] = []

    amp_enabled = bool(use_bf16 and device.type == "cuda")
    for x, y in loader:
        if x.ndim == 5:
            x = x[:, 0]
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            blocks_post = encoder.extract_blocks(x, block_indices=last4_indices, norm=True)
            blocks_pre = encoder.extract_blocks(x, block_indices=last_idx, norm=False)

        cls_cat = torch.cat([b[0].float() for b in blocks_post], dim=-1)
        last4_list.append(cls_cat.cpu().numpy())
        l12_list.append(blocks_post[-1][0].float().cpu().numpy())
        labels_list.append(y.numpy() if isinstance(y, torch.Tensor) else np.asarray(y))

        # Patch-norm max / median ratio before vs. after final LayerNorm
        pre_norms = blocks_pre[0][1].float().norm(dim=-1)
        post_norms = blocks_post[-1][1].float().norm(dim=-1)
        pre_ratio = pre_norms.max(dim=1).values / pre_norms.median(dim=1).values.clamp_min(1e-8)
        post_ratio = post_norms.max(dim=1).values / post_norms.median(dim=1).values.clamp_min(1e-8)
        pre_ln_ratios.append(pre_ratio.cpu().numpy())
        post_ln_ratios.append(post_ratio.cpu().numpy())

    pre_all = np.concatenate(pre_ln_ratios, axis=0)
    post_all = np.concatenate(post_ln_ratios, axis=0)
    return {
        "last4": np.concatenate(last4_list, axis=0),
        "l12": np.concatenate(l12_list, axis=0),
        "labels": np.concatenate(labels_list, axis=0),
        "pre_ln_patch_max_p50_mean": float(pre_all.mean()),
        "pre_ln_patch_max_p50_max": float(pre_all.max()),
        "pre_ln_images_gt_3x": int((pre_all > 3.0).sum()),
        "pre_ln_images_gt_5x": int((pre_all > 5.0).sum()),
        "post_ln_patch_max_p50_mean": float(post_all.mean()),
        "n_images": int(pre_all.size),
    }


@torch.no_grad()
def _extract_two_crop_last4(
    encoder: VisionJEPAEncoder,
    two_crop_loader: Any,
    *,
    device: torch.device,
    use_bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract matched 2-crop last4 and L12 [CLS] embeddings on training images for C_w whitening."""
    encoder.eval()
    depth = encoder.depth
    last4_indices = tuple(range(max(0, depth - 4), depth))
    h1_last4: list[np.ndarray] = []
    h2_last4: list[np.ndarray] = []
    h1_l12: list[np.ndarray] = []
    h2_l12: list[np.ndarray] = []
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    for batch in two_crop_loader:
        vs = batch[0]
        x1 = vs[:, 0].to(device, non_blocking=True)
        x2 = vs[:, 1].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            b1 = encoder.extract_blocks(x1, block_indices=last4_indices, norm=True)
            b2 = encoder.extract_blocks(x2, block_indices=last4_indices, norm=True)
        h1_last4.append(torch.cat([t[0].float() for t in b1], dim=-1).cpu().numpy())
        h2_last4.append(torch.cat([t[0].float() for t in b2], dim=-1).cpu().numpy())
        h1_l12.append(b1[-1][0].float().cpu().numpy())
        h2_l12.append(b2[-1][0].float().cpu().numpy())
    return (
        np.concatenate(h1_last4, axis=0),
        np.concatenate(h2_last4, axis=0),
        np.concatenate(h1_l12, axis=0),
        np.concatenate(h2_l12, axis=0),
    )


def run_vision_readout_forensics(
    encoder: VisionJEPAEncoder,
    train_eval_loader: Any,
    test_eval_loader: Any,
    *,
    two_crop_train_loader: Any | None = None,
    device: torch.device,
    use_bf16: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run leak-free L2 linear probe, raw/z-std/C_w k-NN, geometry, and pre-LN outlier audit."""
    tr = _extract_features_and_outliers(encoder, train_eval_loader, device=device, use_bf16=use_bf16)
    te = _extract_features_and_outliers(encoder, test_eval_loader, device=device, use_bf16=use_bf16)

    y_tr, y_te = tr["labels"], te["labels"]
    # Inner 85/15 stratified C selection strictly on training split (never tune on test)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    inner_tr_idx, inner_val_idx = next(splitter.split(tr["last4"], y_tr))

    scaler = StandardScaler()
    x_itr = scaler.fit_transform(tr["last4"][inner_tr_idx])
    x_ival = scaler.transform(tr["last4"][inner_val_idx])
    best_c, best_val = 1.0, -1.0
    for c_val in (0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c_val, max_iter=500, random_state=seed)
        clf.fit(x_itr, y_tr[inner_tr_idx])
        acc = float(accuracy_score(y_tr[inner_val_idx], clf.predict(x_ival)))
        if acc > best_val:
            best_val, best_c = acc, c_val

    full_scaler = StandardScaler()
    x_tr_s = full_scaler.fit_transform(tr["last4"])
    x_te_s = full_scaler.transform(te["last4"])
    final_clf = LogisticRegression(C=best_c, max_iter=500, random_state=seed)
    final_clf.fit(x_tr_s, y_tr)
    pred_te = final_clf.predict(x_te_s)

    knn_raw_last4 = _cosine_knn_acc(tr["last4"], y_tr, te["last4"], y_te)
    knn_zstd_last4 = _cosine_knn_acc(x_tr_s, y_tr, x_te_s, y_te)
    knn_raw_l12 = _cosine_knn_acc(tr["l12"], y_tr, te["l12"], y_te)

    l12_scaler = StandardScaler()
    knn_zstd_l12 = _cosine_knn_acc(
        l12_scaler.fit_transform(tr["l12"]), y_tr, l12_scaler.transform(te["l12"]), y_te
    )

    cw_metrics: dict[str, float] = {}
    if two_crop_train_loader is not None:
        h1_l4, h2_l4, h1_l12, h2_l12 = _extract_two_crop_last4(
            encoder, two_crop_train_loader, device=device, use_bf16=use_bf16
        )
        mean_cw_l4, whitener_l4 = _fit_cw_whitener(h1_l4, h2_l4)
        tr_w_l4 = (tr["last4"].astype(np.float64) - mean_cw_l4) @ whitener_l4
        te_w_l4 = (te["last4"].astype(np.float64) - mean_cw_l4) @ whitener_l4
        knn_cw_last4 = _cosine_knn_acc(tr_w_l4, y_tr, te_w_l4, y_te)

        mean_cw, whitener = _fit_cw_whitener(h1_l12, h2_l12)
        tr_w = (tr["l12"].astype(np.float64) - mean_cw) @ whitener
        te_w = (te["l12"].astype(np.float64) - mean_cw) @ whitener
        knn_cw_l12 = _cosine_knn_acc(tr_w, y_tr, te_w, y_te)
        cw_metrics = {
            "knn_cw_whitened_last4": knn_cw_last4,
            "knn_cw_lift_last4_pp": 100.0 * (knn_cw_last4 - knn_raw_last4),
            "knn_cw_whitened_l12": knn_cw_l12,
            "knn_cw_lift_l12_pp": 100.0 * (knn_cw_l12 - knn_raw_l12),
        }

    geom_l12 = compute_rankme_and_pr(te["l12"])
    return {
        "linear_l2_last4_acc": float(accuracy_score(y_te, pred_te)),
        "linear_l2_last4_macro_f1": float(f1_score(y_te, pred_te, average="macro")),
        "selected_c": best_c,
        "knn_raw_last4": knn_raw_last4,
        "knn_zstd_last4": knn_zstd_last4,
        "knn_zstd_lift_last4_pp": 100.0 * (knn_zstd_last4 - knn_raw_last4),
        "knn_raw_l12": knn_raw_l12,
        "knn_zstd_l12": knn_zstd_l12,
        **cw_metrics,
        "l12_geometry": geom_l12,
        "pre_ln_outliers_test": {
            "pre_ln_patch_max_p50_mean": te["pre_ln_patch_max_p50_mean"],
            "pre_ln_patch_max_p50_max": te["pre_ln_patch_max_p50_max"],
            "pre_ln_images_gt_3x": te["pre_ln_images_gt_3x"],
            "pre_ln_images_gt_5x": te["pre_ln_images_gt_5x"],
            "post_ln_patch_max_p50_mean": te["post_ln_patch_max_p50_mean"],
            "n_images": te["n_images"],
        },
    }
