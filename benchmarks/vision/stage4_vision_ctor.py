"""Stage 4.2b Cross-Modal Vision SSL Check (ViT-S/8 from scratch on ImageNette).

Tests `losses.design_projector` + `losses.build_projector` under a genuine modality shift
(128x128 RGB multi-crop images, ViT-S/8 `d_encoder=384`, B=256, V=4 crops, 100 epochs,
untouched seeds 81, 82), comparing `encoder_H` vs `head_Z` linear probe and k-NN readouts.

Explicit disclosure: `BN` vs `LN` reference points on ImageNette existed in prior
`stable-ssl-losses` runs; all other constructor decisions (`d_out=192, hidden=768` vs
`identity D=384`, `none+GELU`, `rand_orth D=384`, `H` vs `Z`, and the 3-layer 2048-wide
reference head) are newly tested here. Runs are evaluated at the final epoch (100) without
intermediate trajectory checkpoints; the one Spot-resumed run in Stage 4.2b was
`s82-vit-mmse-base_identity` (resumed at epoch 50 before RNG-state saving was added).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from benchmarks.common.runtime import compute_rankme_and_pr, seed_everything
from losses import (
    BlockTriangularMLP,
    ProjectorSpec,
    build_loss,
    build_projector,
    design_projector,
)

from .data import (
    BatchedGPUVisionAug,
    RamCachedImageFolderDataset,
    SyntheticVisionDataset,
    VisionAugConfig,
    build_crop_only_multicrop_transform,
    build_eval_transform,
    build_multicrop_transform,
    ensure_vision_dataset,
)
from .forensics import _cosine_knn_acc
from .model import VisionJEPAEncoder


def stage4_vision_jobs(smoke: bool = False) -> list[dict[str, Any]]:
    """6 arms x 2 untouched seeds (81, 82) = 12 ViT-S/8 ImageNette runs (100 epochs)."""
    d_enc = 64 if smoke else 384
    bsz = 16 if smoke else 256
    epochs = 2 if smoke else 100
    seeds = (81,) if smoke else (81, 82)
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        jobs.extend([
            {
                "id": f"s{seed}-vit-mmse-ctor_bn",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
                    "deployment_target": "in_modality", "allow_batch_mixing": True,
                    "capacity": "compact",
                },
            },
            {
                "id": f"s{seed}-vit-mmse-ctor_priv",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
                    "deployment_target": "in_modality", "allow_batch_mixing": False,
                    "capacity": "compact",
                },
            },
            {
                "id": f"s{seed}-vit-mmse-base_identity",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "identity", "epochs": epochs, "batch": bsz, "d_out": d_enc,
            },
            {
                "id": f"s{seed}-vit-mmse-base_ref_mlp2_bn256",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "ref_mlp2_bn256", "epochs": epochs, "batch": bsz,
                "d_out": 32 if smoke else 256,
            },
            {
                "id": f"s{seed}-vit-sigreg-ctor_bn",
                "seed": seed, "loss": "sigreg", "loss_kwargs": {"lamb": 0.02, "n_global": 4},
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": {
                    "loss": "sigreg", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
                    "allow_batch_mixing": True, "capacity": "compact",
                },
            },
            {
                "id": f"s{seed}-vit-sigreg-base_d384",
                "seed": seed, "loss": "sigreg", "loss_kwargs": {"lamb": 0.02, "n_global": 4},
                "head_kind": "rand_orth_full", "epochs": epochs, "batch": bsz, "d_out": d_enc,
            },
        ])
    return jobs


def followup_deconfound_jobs(smoke: bool = False) -> list[dict[str, Any]]:
    """Follow-up Vision deconfounding suite (H6a + H6b): 4 trained arms + random_init x 2 seeds.

    Reuses Stage 4.2b completed baselines (seeds 81, 82) with matched ImageNette 100-ep recipe:
      - H6a (SIGReg 2x2 {BN+MLP, rand_orth} x {D=192, D=384}): adds `bn_d384` and `rand_orth_d192`
        to pair with Stage 4.2b's `ctor_bn` (BN+MLP D=192) and `base_d384` (rand_orth D=384).
      - H6b (MMSE-LW capacity ladder): adds `bn_h2048_d1` (new standard H=2048 default, 1 hidden)
        and `bn_h2048_d2` (H=2048, 2 hidden, D=192, GELU) between Stage 4.2b's compact `ctor_bn`
        (H=768, 1 hidden, D=192, GELU) and `base_ref_mlp2_bn256` (H=2048, 2 hidden, D=256, ReLU).
      - Matched 0-epoch `random_init` baseline on the exact same linear probe / k-NN harness.
    """
    d_enc = 64 if smoke else 384
    d_half = 32 if smoke else 192
    h_cmp = 128 if smoke else 768
    bsz = 16 if smoke else 256
    epochs = 2 if smoke else 100
    seeds = (81,) if smoke else (81, 82)
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        jobs.extend([
            {
                "id": f"s{seed}-vit-random_init",
                "seed": seed, "loss": "random_init", "loss_kwargs": {},
                "head_kind": "identity", "epochs": 0, "batch": bsz, "d_out": d_enc,
            },
            {
                "id": f"s{seed}-vit-sigreg-bn_d384",
                "seed": seed, "loss": "sigreg", "loss_kwargs": {"lamb": 0.02, "n_global": 4},
                "head_kind": "mlp1_bn_gelu", "epochs": epochs, "batch": bsz,
                "d_in": d_enc, "hidden_dim": h_cmp, "d_out": d_enc,
            },
            {
                "id": f"s{seed}-vit-sigreg-rand_orth_d192",
                "seed": seed, "loss": "sigreg", "loss_kwargs": {"lamb": 0.02, "n_global": 4},
                "head_kind": "rand_orth", "epochs": epochs, "batch": bsz,
                "d_in": d_enc, "d_out": d_half,
            },
            {
                "id": f"s{seed}-vit-mmse-bn_h2048_d1",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
                    "allow_batch_mixing": True, "capacity": "standard", "n_hidden": 1,
                },
            },
            {
                "id": f"s{seed}-vit-mmse-bn_h2048_d2",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
                    "allow_batch_mixing": True, "capacity": "standard", "n_hidden": 2,
                },
            },
        ])
    return jobs


def p1a_nested_jobs(smoke: bool = False) -> list[dict[str, Any]]:
    """P1a-Nested (H8a/H8b): Single-Factorization Nested MMSE-LW on ViT-S/8 ImageNette (100 ep).

    4 matched arms x 2 seeds (81, 82), H=2048, n_hidden=2, D=192, BN+GELU (or param-matched
    BlockTriangularMLP with h_block=660 -> ~5.4M active params):
      - B0: standard MMSE-LW (also evaluated offline as B4 post-hoc spectral/PCA ordering)
      - B1: independent per-prefix MMSE-LW (K=(32,64,128,192), trace weights 4:3:2:1)
      - B2_blk: single-Cholesky per-block-shrunk NestedMMSELWLoss (K=(32,64,128,192), trace)
      - B2_blocktri: single-Cholesky NestedMMSELWLoss + parameter-matched BlockTriangularMLP
    """
    d_enc = 64 if smoke else 384
    d_out = 32 if smoke else 192
    bsz = 16 if smoke else 256
    epochs = 2 if smoke else 100
    seeds = (81,) if smoke else (81, 82)
    z_prefixes = [8, 16, 24, 32] if smoke else [32, 64, 128, 192]
    h_prefixes = [16, 32, 48, 64] if smoke else [64, 128, 256, 384]
    traj_eps = [1, 2] if smoke else [10, 25, 50, 100]
    h_block = 40 if smoke else 660
    ctor_dense = {
        "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
        "allow_batch_mixing": True, "capacity": "standard", "n_hidden": 2,
    }
    if smoke:
        ctor_dense["hidden_dim"] = 128
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        jobs.extend([
            {
                "id": f"s{seed}-p1a-b0_mmse_full",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": ctor_dense, "eval_nested": True,
                "z_prefixes": list(z_prefixes), "h_prefixes": list(h_prefixes),
                "traj_epochs": traj_eps, "eval_posthoc_b4": True,
            },
            {
                "id": f"s{seed}-p1a-b1_nested_indep",
                "seed": seed, "loss": "nested_mmse_lw",
                "loss_kwargs": {
                    "prefixes": list(z_prefixes), "prefix_weighting": "trace",
                    "shared_shrinkage": False, "shrink": True,
                },
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": ctor_dense, "eval_nested": True,
                "z_prefixes": list(z_prefixes), "h_prefixes": list(h_prefixes),
                "traj_epochs": traj_eps,
            },
            {
                "id": f"s{seed}-p1a-b2_nested_blk",
                "seed": seed, "loss": "nested_mmse_lw",
                "loss_kwargs": {
                    "prefixes": list(z_prefixes), "prefix_weighting": "trace",
                    "shared_shrinkage": True, "per_block_target": True, "shrink": True,
                },
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": ctor_dense, "eval_nested": True,
                "z_prefixes": list(z_prefixes), "h_prefixes": list(h_prefixes),
                "traj_epochs": traj_eps,
            },
            {
                "id": f"s{seed}-p1a-b2_blocktri",
                "seed": seed, "loss": "nested_mmse_lw",
                "loss_kwargs": {
                    "prefixes": list(z_prefixes), "prefix_weighting": "trace",
                    "shared_shrinkage": True, "per_block_target": True, "shrink": True,
                },
                "head_kind": "block_triangular", "epochs": epochs, "batch": bsz,
                "d_out": d_out, "h_prefixes": list(h_prefixes),
                "z_prefixes": list(z_prefixes), "h_block": h_block,
                "traj_epochs": traj_eps, "eval_nested": True,
            },
        ])
    return jobs


def p1a_ema_jobs(smoke: bool = False) -> list[dict[str, Any]]:
    """P1a-EMA (H8c): Breaking alpha_lw -> 0.999 saturation on ViT-S/8 ImageNette (200 ep).

    3 matched arms x 2 seeds (81, 82), trajectory checkpoints + L3/L6/L9/L12 layer sweep:
      - mmse_std_200: standard MMSE-LW baseline
      - mmse_ema_095: scale-equivariant EMA shrinkage target (beta=0.95)
      - mmse_cap_050: diagnostic alpha_lw <= 0.5 clamp
    """
    d_enc = 64 if smoke else 384
    bsz = 16 if smoke else 256
    epochs = 2 if smoke else 200
    seeds = (81,) if smoke else (81, 82)
    traj_eps = [1, 2] if smoke else [10, 25, 50, 100, 150, 200]
    layer_eval_eps = [2] if smoke else [100, 200]
    ctor_dense = {
        "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
        "allow_batch_mixing": True, "capacity": "standard", "n_hidden": 2,
    }
    if smoke:
        ctor_dense["hidden_dim"] = 128
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        for tag, lkw in [
            ("mmse_std_200", {"shrink": True}),
            ("mmse_ema_095", {"shrink": True, "ema_w_decay": 0.95}),
            ("mmse_cap_050", {"shrink": True, "max_alpha_lw": 0.5}),
        ]:
            jobs.append({
                "id": f"s{seed}-p1a-{tag}",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": lkw,
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": ctor_dense,
                "traj_epochs": traj_eps, "layer_eval_epochs": layer_eval_eps,
                "track_cond": True,
            })
    return jobs


@torch.no_grad()
def _eval_h_and_z(
    encoder: VisionJEPAEncoder,
    train_loader: DataLoader[Any],
    test_loader: DataLoader[Any],
    *,
    device: torch.device,
    use_bf16: bool,
    seed: int,
) -> dict[str, Any]:
    """Evaluate frozen encoder H and head Z on linear probe + raw/zstd cosine k-NN + RankMe."""
    encoder.eval()
    amp = bool(use_bf16 and device.type == "cuda")

    def _collect(loader: DataLoader[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hs, zs, ys = [], [], []
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                h = encoder.backbone(x)
                z = encoder.proj(h)
            hs.append(h.float().cpu().numpy())
            zs.append(z.float().cpu().numpy())
            ys.append(y.numpy() if isinstance(y, torch.Tensor) else np.asarray(y))
        return np.concatenate(hs, axis=0), np.concatenate(zs, axis=0), np.concatenate(ys, axis=0)

    h_tr, z_tr, y_tr = _collect(train_loader)
    h_te, z_te, y_te = _collect(test_loader)

    def _score(x_tr: np.ndarray, x_te: np.ndarray) -> dict[str, Any]:
        geom = compute_rankme_and_pr(x_te)
        mean_sq_norm = float(np.mean(np.sum(x_te.astype(np.float64) ** 2, axis=1)))
        mean_coord_var = float(np.mean(np.var(x_te.astype(np.float64), axis=0)))
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr)
        x_te_s = scaler.transform(x_te)
        knn_raw = _cosine_knn_acc(x_tr, y_tr, x_te, y_te)
        knn_zstd = _cosine_knn_acc(x_tr_s, y_tr, x_te_s, y_te)
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
        clf.fit(x_tr_s, y_tr)
        preds = clf.predict(x_te_s)
        lin_acc = float(accuracy_score(y_te, preds))
        return {
            "linear_acc": lin_acc,
            "knn_raw": float(knn_raw),
            "knn_zstd": float(knn_zstd),
            "rankme": float(geom["rankme"]),
            "pr_c": float(geom["pr_c"]),
            "mean_sq_norm": mean_sq_norm,
            "mean_coord_var": mean_coord_var,
            "per_sample_linear_correct": (preds == y_te).astype(np.float32),
        }

    sh = _score(h_tr, h_te)
    sz = sh if isinstance(encoder.proj, torch.nn.Identity) else _score(z_tr, z_te)
    out: dict[str, Any] = {
        "encoder_H": {k: v for k, v in sh.items() if not k.startswith("per_sample_")},
        "head_Z": {k: v for k, v in sz.items() if not k.startswith("per_sample_")},
        "_h_correct": sh["per_sample_linear_correct"],
        "_z_correct": sz["per_sample_linear_correct"],
        "_h_tr": h_tr, "_h_te": h_te, "_z_tr": z_tr, "_z_te": z_te,
        "_y_tr": y_tr, "_y_te": y_te,
    }
    return out


def _score_subset_probe(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    *,
    seed: int,
    standardize: bool = False,
) -> dict[str, float]:
    geom = compute_rankme_and_pr(x_te)
    x_tr64 = np.asarray(x_tr, dtype=np.float64)
    x_te64 = np.asarray(x_te, dtype=np.float64)
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr64)
    x_te_s = scaler.transform(x_te64)
    knn_raw = _cosine_knn_acc(x_tr64, y_tr, x_te64, y_te)
    knn_zstd = _cosine_knn_acc(x_tr_s, y_tr, x_te_s, y_te)

    # Rotation-invariant centering + single scalar RMS scale (preserves orthogonal PCA invariance
    # under L2-regularized LogisticRegression without tail-PC whitening).
    mu = x_tr64.mean(axis=0, keepdims=True)
    xc_tr = x_tr64 - mu
    rms = float(np.sqrt(np.mean(xc_tr * xc_tr)))
    scale = rms if rms > 1e-12 else 1.0
    x_tr_rms = xc_tr / scale
    x_te_rms = (x_te64 - mu) / scale

    clf_rms = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    clf_rms.fit(x_tr_rms, y_tr)
    lin_rms = float(accuracy_score(y_te, clf_rms.predict(x_te_rms)))

    clf_z = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    clf_z.fit(x_tr_s, y_tr)
    lin_zstd = float(accuracy_score(y_te, clf_z.predict(x_te_s)))

    return {
        "linear_acc": lin_zstd if standardize else lin_rms,
        "linear_acc_rms": lin_rms,
        "linear_acc_zstd": lin_zstd,
        "knn_raw": float(knn_raw),
        "knn_zstd": float(knn_zstd),
        "rankme": float(geom["rankme"]),
        "pr_c": float(geom["pr_c"]),
    }


@torch.no_grad()
def _eval_nested_and_b4(
    encoder: VisionJEPAEncoder,
    ev: dict[str, Any],
    train_multicrop_loader: DataLoader[Any] | None,
    *,
    z_prefixes: list[int],
    h_prefixes: list[int],
    eval_b4: bool,
    device: torch.device,
    use_bf16: bool,
    gpu_aug: Any,
    seed: int,
) -> dict[str, Any]:
    """Evaluate prefix accuracy curves on Z and H, random-subset H control, and B4 post-hoc ordering."""
    h_tr, h_te = ev["_h_tr"], ev["_h_te"]
    z_tr, z_te = ev["_z_tr"], ev["_z_te"]
    y_tr, y_te = ev["_y_tr"], ev["_y_te"]

    nested: dict[str, Any] = {
        "Z_prefixes": {},
        "H_prefixes": {},
        "H_random_subset_control": {},
        "Z_block_stats": {},
    }
    for k in z_prefixes:
        if k <= z_tr.shape[1]:
            nested["Z_prefixes"][str(k)] = _score_subset_probe(
                z_tr[:, :k], y_tr, z_te[:, :k], y_te, seed=seed
            )
    prev = 0
    for b_idx, k in enumerate(z_prefixes):
        if k <= z_te.shape[1]:
            blk = z_te[:, prev:k].astype(np.float64)
            nested["Z_block_stats"][f"blk{b_idx}_{prev}_{k}"] = {
                "mean_coord_var": float(np.mean(np.var(blk, axis=0))),
                "rankme": float(compute_rankme_and_pr(blk)["rankme"]),
            }
            prev = k

    for k in h_prefixes:
        if k <= h_tr.shape[1]:
            nested["H_prefixes"][str(k)] = _score_subset_probe(
                h_tr[:, :k], y_tr, h_te[:, :k], y_te, seed=seed
            )
            if k < h_tr.shape[1]:
                r_accs, r_knns = [], []
                for rseed in (0, 1, 2):
                    cols = np.random.default_rng(seed * 100 + k + rseed).choice(
                        h_tr.shape[1], size=k, replace=False
                    )
                    res_r = _score_subset_probe(
                        h_tr[:, cols], y_tr, h_te[:, cols], y_te, seed=seed
                    )
                    r_accs.append(res_r["linear_acc"])
                    r_knns.append(res_r["knn_raw"])
                nested["H_random_subset_control"][str(k)] = {
                    "linear_acc_mean": float(np.mean(r_accs)),
                    "knn_raw_mean": float(np.mean(r_knns)),
                }

    if eval_b4:
        # B4_pca: fit centroid PCA strictly on ImageNette train embeddings
        def _pca_order(tr: np.ndarray, te: np.ndarray, ks: list[int]) -> dict[str, Any]:
            mu = tr.mean(axis=0, keepdims=True)
            xc = (tr - mu).astype(np.float64)
            cov = (xc.T @ xc) / float(len(xc))
            eig, vec = np.linalg.eigh(0.5 * (cov + cov.T))
            w = vec[:, np.argsort(eig)[::-1]]
            tr_p, te_p = (tr - mu) @ w, (te - mu) @ w
            return {
                str(k): _score_subset_probe(
                    tr_p[:, :k], y_tr, te_p[:, :k], y_te, seed=seed, standardize=False
                )
                for k in ks if k <= tr.shape[1]
            }

        nested["B4_pca_Z"] = _pca_order(z_tr, z_te, z_prefixes)
        nested["B4_pca_H"] = _pca_order(h_tr, h_te, h_prefixes)

        # B4_gen_mmse: fit generalized-MMSE spectral ordering strictly on ImageNette train crops
        if train_multicrop_loader is not None:
            encoder.eval()
            amp = bool(use_bf16 and device.type == "cuda")
            h_views_list, z_views_list = [], []
            n_seen = 0
            for x, _ in train_multicrop_loader:
                if gpu_aug is not None:
                    x = gpu_aug(x)
                else:
                    x = x.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    emb, proj = encoder(x)
                bsz_cur, v_cur = x.shape[0], x.shape[1]
                h_views_list.append(emb.float().reshape(bsz_cur, v_cur, -1).cpu().numpy())
                z_views_list.append(proj.float().transpose(0, 1).cpu().numpy())
                n_seen += bsz_cur
                if n_seen >= 2048:
                    break

            def _gen_mmse_order(
                views_bvd: np.ndarray, tr: np.ndarray, te: np.ndarray, ks: list[int]
            ) -> dict[str, Any]:
                b_n, v_n, d_n = views_bvd.shape
                x64 = views_bvd.astype(np.float64)
                zbar = x64.mean(axis=1)  # (B, D)
                mu = zbar.mean(axis=0, keepdims=True)
                e = (x64 - zbar[:, None, :]).reshape(b_n * v_n, d_n)
                sw = (e.T @ e) / float(b_n * (v_n - 1))
                sw = 0.5 * (sw + sw.T)
                c_bd = zbar - mu
                sb = (c_bd.T @ c_bd) / float(b_n)
                sb = 0.5 * (sb + sb.T)
                mu_w = float(np.trace(sw) / float(d_n))
                # Cluster Ledoit-Wolf shrinkage matching P0 and MMSE-LW training.
                e_bvd = x64 - zbar[:, None, :]
                gram_b = np.einsum("bvd,bwd->bvw", e_bvd, e_bvd)
                mean_wb_frob_sq = float(np.mean(np.sum(gram_b * gram_b, axis=(1, 2)))) / float((v_n - 1) ** 2)
                w_frob_sq = float(np.sum(sw * sw))
                delta_sq = max(w_frob_sq - float(d_n) * (mu_w**2), 0.0)
                pi_c = max(mean_wb_frob_sq - w_frob_sq, 0.0) / float(max(b_n - 1, 1))
                alpha_b4 = (
                    1.0
                    if (delta_sq <= max(1e-24 * float(d_n) * (mu_w**2), 1e-60) or mu_w <= 1e-30)
                    else float(np.clip(pi_c / delta_sq, 0.0, 1.0))
                )
                n_reg = (1.0 - alpha_b4) * sw + (alpha_b4 * mu_w + 1e-12 * max(mu_w, 1e-30)) * np.eye(d_n)
                en, vn = np.linalg.eigh(n_reg)
                inv_sn = (vn / np.sqrt(np.maximum(en, 1e-30))[None, :]) @ vn.T
                m = 0.5 * (inv_sn @ sb @ inv_sn + (inv_sn @ sb @ inv_sn).T)
                gm, u = np.linalg.eigh(m)
                p_gen = inv_sn @ u[:, np.argsort(gm)[::-1]]
                tr_p = (tr.astype(np.float64) - mu) @ p_gen
                te_p = (te.astype(np.float64) - mu) @ p_gen
                return {
                    str(k): _score_subset_probe(
                        tr_p[:, :k], y_tr, te_p[:, :k], y_te, seed=seed, standardize=False
                    )
                    for k in ks if k <= d_n
                }

            h_all = np.concatenate(h_views_list, axis=0)
            z_all = np.concatenate(z_views_list, axis=0)
            nested["B4_gen_mmse_Z"] = _gen_mmse_order(z_all, z_tr, z_te, z_prefixes)
            nested["B4_gen_mmse_H"] = _gen_mmse_order(h_all, h_tr, h_te, h_prefixes)

    return nested


@torch.no_grad()
def _eval_layer_sweep(
    encoder: VisionJEPAEncoder,
    train_loader: DataLoader[Any],
    test_loader: DataLoader[Any],
    *,
    device: torch.device,
    use_bf16: bool,
    seed: int,
) -> dict[str, Any]:
    """Evaluate L3, L6, L9, L12 (or all blocks in smoke) linear probe and k-NN."""
    encoder.eval()
    amp = bool(use_bf16 and device.type == "cuda")
    depth = encoder.depth
    indices = (2, 5, 8, 11) if depth >= 12 else tuple(range(depth))

    def _collect(loader: DataLoader[Any]) -> tuple[dict[int, np.ndarray], np.ndarray]:
        per_l: dict[int, list[np.ndarray]] = {i: [] for i in indices}
        ys: list[np.ndarray] = []
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                blocks = encoder.extract_blocks(x, block_indices=indices, norm=True)
            for idx, (cls_tok, _) in zip(indices, blocks, strict=True):
                per_l[idx].append(cls_tok.float().cpu().numpy())
            ys.append(y.numpy() if isinstance(y, torch.Tensor) else np.asarray(y))
        return {i: np.concatenate(per_l[i], axis=0) for i in indices}, np.concatenate(ys, axis=0)

    tr_l, y_tr = _collect(train_loader)
    te_l, y_te = _collect(test_loader)
    return {
        f"L{idx + 1}": _score_subset_probe(tr_l[idx], y_tr, te_l[idx], y_te, seed=seed)
        for idx in indices
    }


def _save_sanitized_trajectory_ckpt(
    encoder: VisionJEPAEncoder, ckpt_dir: Path, meta: dict[str, Any]
) -> None:
    """Save model.safetensors + config.json safely for both standard and custom projectors."""
    from safetensors.torch import save_file

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_w = ckpt_dir / "model.safetensors.tmp"
    state = {k: v.detach().cpu().contiguous() for k, v in encoder.state_dict().items()}
    save_file(state, str(tmp_w))
    tmp_w.replace(ckpt_dir / "model.safetensors")
    tmp_c = ckpt_dir / "config.json.tmp"
    tmp_c.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    tmp_c.replace(ckpt_dir / "config.json")


@torch.no_grad()
def _compute_within_cond_numbers(proj_vbd: torch.Tensor, alpha_lw: float, ema_shape: torch.Tensor | None, alpha_ema: float) -> tuple[float, float]:
    """Periodic once-per-epoch condition number diagnostics of raw and shrunk Sigma_W."""
    z64 = proj_vbd.detach().to(dtype=torch.float64)
    n_v, bsz, dim = z64.shape
    z_bar = z64.mean(dim=0, keepdim=True)
    e = (z64 - z_bar).transpose(0, 1).reshape(bsz * n_v, dim)
    sw = (e.T @ e) / float(bsz * (n_v - 1))
    sw = 0.5 * (sw + sw.T)
    mu_w = float(torch.diagonal(sw).mean().item())
    eye_d = torch.eye(dim, device=sw.device, dtype=torch.float64)
    ev_raw = torch.linalg.eigvalsh(sw).clamp_min(1e-30)
    raw_cond = float((ev_raw[-1] / ev_raw[0]).item())
    if ema_shape is not None and ema_shape.shape == (dim, dim):
        target = (1.0 - alpha_ema) * ema_shape + alpha_ema * eye_d
    else:
        target = eye_d
    sw_shrunk = (1.0 - alpha_lw) * sw + alpha_lw * mu_w * target + (1e-12 * max(mu_w, 1e-30)) * eye_d
    ev_sh = torch.linalg.eigvalsh(0.5 * (sw_shrunk + sw_shrunk.T)).clamp_min(1e-30)
    shrunk_cond = float((ev_sh[-1] / ev_sh[0]).item())
    return raw_cond, shrunk_cond


def run_stage4_vision(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = bool(device.type == "cuda")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    img_size = 32 if args.smoke else 128
    arch = "vit_micro_smoke" if args.smoke else "vit_small_patch8_224"
    aug_cfg = VisionAugConfig(n_global=4, global_img_size=img_size, blur_kernel_size=3 if args.smoke else 9)

    if args.smoke:
        train_ds: Any = SyntheticVisionDataset(
            n_samples=64, num_classes=4, img_size=img_size, seed=81, transform=build_multicrop_transform(aug_cfg)
        )
        train_eval_ds: Any = SyntheticVisionDataset(
            n_samples=64, num_classes=4, img_size=img_size, seed=81, transform=build_eval_transform(img_size)
        )
        test_eval_ds: Any = SyntheticVisionDataset(
            n_samples=32, num_classes=4, img_size=img_size, seed=82, transform=build_eval_transform(img_size)
        )
        gpu_aug = None
    else:
        train_dir, test_dir = ensure_vision_dataset("imagenette", cache_dir=args.cache_dir, offline=False)
        use_gpu_aug = device.type == "cuda"
        train_tf = build_crop_only_multicrop_transform(aug_cfg) if use_gpu_aug else build_multicrop_transform(aug_cfg)
        train_ds = RamCachedImageFolderDataset(train_dir, transform=train_tf, preload_bytes=True)
        train_eval_ds = RamCachedImageFolderDataset(train_dir, transform=build_eval_transform(img_size), shared_bytes=train_ds._raw_bytes)
        test_eval_ds = RamCachedImageFolderDataset(test_dir, transform=build_eval_transform(img_size), preload_bytes=True)
        gpu_aug = BatchedGPUVisionAug(aug_cfg, device=device) if use_gpu_aug else None

    eval_bs = 16 if args.smoke else 256
    train_eval_loader = DataLoader(train_eval_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    test_eval_loader = DataLoader(test_eval_ds, batch_size=eval_bs, shuffle=False, num_workers=0)

    if args.suite == "followup_deconfound":
        jobs = followup_deconfound_jobs(smoke=args.smoke)
    elif args.suite == "p1a_nested":
        jobs = p1a_nested_jobs(smoke=args.smoke)
    elif args.suite == "p1a_ema":
        jobs = p1a_ema_jobs(smoke=args.smoke)
    else:
        jobs = stage4_vision_jobs(smoke=args.smoke)
    if args.only_ids:
        keep = {x.strip() for x in args.only_ids.split(",") if x.strip()}
        known = {j["id"] for j in jobs}
        unknown = sorted(keep - known)
        if unknown:
            raise ValueError(
                f"Unknown --only-ids for suite={args.suite!r}: {unknown}. Valid IDs: {sorted(known)}"
            )
        jobs = [j for j in jobs if j["id"] in keep]

    summary: dict[str, Any] = {}
    credit_arrays: dict[str, np.ndarray] = {}

    for job in jobs:
        jid = job["id"]
        fp_dict: dict[str, Any] = {
            "job": job,
            "smoke": bool(args.smoke),
            "img_size": img_size,
            "arch": arch,
        }
        if job.get("eval_nested"):
            fp_dict["nested_probe_schema"] = "rms-v2"
        fp = json.loads(json.dumps(fp_dict))
        res_file = runs_dir / f"{jid}.json"
        cred_file = runs_dir / f"{jid}.npz"
        if res_file.exists() and cred_file.exists():
            cached = json.loads(res_file.read_text())
            if cached.get("_fp") is None or cached.get("_fp") == fp:
                summary[jid] = cached
                npz = np.load(cred_file)
                credit_arrays[f"{jid}__H"] = npz["h"]
                credit_arrays[f"{jid}__Z"] = npz["z"]
                print(f"[vision] skip completed {jid}", flush=True)
                continue

        seed = int(job["seed"])
        seed_everything(seed)
        bsz = int(job["batch"])
        epochs = int(job["epochs"])

        proj_mod: torch.nn.Module | None = None
        ctor_meta: dict[str, Any] | None = None
        if job["head_kind"] == "ctor":
            spec = design_projector(**job["ctor_kwargs"])
            proj_mod = build_projector(spec, seed=seed + 17000)
            proj_dim = spec.d_out
            ctor_meta = {
                "head_class": spec.head_class, "d_out": spec.d_out,
                "hidden_dim": spec.hidden_dim, "n_hidden": spec.n_hidden,
                "norm": spec.norm, "activation": spec.activation,
                "deploy_layer": spec.deploy_layer,
            }
        elif job["head_kind"] == "identity":
            proj_mod = torch.nn.Identity()
            proj_dim = int(job["d_out"])
        elif job["head_kind"] in ("rand_orth_full", "rand_orth"):
            from losses import OrthonormalProjection
            d_in = int(job.get("d_in", job["d_out"]))
            proj_dim = int(job["d_out"])
            proj_mod = OrthonormalProjection(d_in, proj_dim, seed=seed + 17000)
        elif job["head_kind"] == "mlp1_bn_gelu":
            d_in = int(job["d_in"])
            proj_dim = int(job["d_out"])
            h_dim = int(job["hidden_dim"])
            custom_spec = ProjectorSpec(
                loss=str(job["loss"]), d_encoder=d_in, batch_size=bsz, n_views=4,
                deployment_target="in_modality", aligner="cosine", use_projector=True,
                head_class="mlp", d_out=proj_dim, hidden_dim=h_dim, n_hidden=1,
                norm="batch", activation="gelu", deploy_layer="encoder_H",
                evidence_tier="extrapolated",
            )
            proj_mod = build_projector(custom_spec, seed=seed + 17000)
            ctor_meta = {
                "head_class": "mlp", "d_out": proj_dim, "hidden_dim": h_dim,
                "n_hidden": 1, "norm": "batch", "activation": "gelu",
                "deploy_layer": "encoder_H",
            }
        elif job["head_kind"] == "block_triangular":
            proj_dim = int(job["d_out"])
            proj_mod = BlockTriangularMLP(
                in_prefixes=tuple(int(x) for x in job["h_prefixes"]),
                out_prefixes=tuple(int(x) for x in job["z_prefixes"]),
                h_block=int(job["h_block"]),
                norm="batch",
                seed=seed + 17000,
            )
            ctor_meta = {
                "head_class": "block_triangular",
                "d_out": proj_dim,
                "h_block": int(job["h_block"]),
                "active_params": proj_mod.active_param_count(),
                "h_prefixes": job["h_prefixes"],
                "z_prefixes": job["z_prefixes"],
            }
        elif job["head_kind"] == "ref_mlp2_bn256":
            proj_mod = None  # default VisionJEPAEncoder 3-layer 2048-wide BN+ReLU head
            proj_dim = int(job["d_out"])
        else:
            raise ValueError(f"Unknown head_kind: {job['head_kind']!r}")

        encoder = VisionJEPAEncoder(
            arch=arch, proj_dim=proj_dim, proj_norm="batch", img_size=img_size, proj_module=proj_mod
        ).to(device)
        step = 0
        clipped = 0
        last_loss: float | None = None
        elapsed_prior = 0.0
        resumed_from_epoch: int | None = None
        resume_file: Path | None = None
        epoch_logs: list[dict[str, Any]] = []
        layer_sweep_history: dict[str, Any] = {}
        peak_vram_mb: float | None = None
        train_loader_for_b4: DataLoader[Any] | None = None
        t0 = time.monotonic()

        if epochs > 0 and job["loss"] != "random_init":
            criterion = build_loss(job["loss"], **job["loss_kwargs"]).to(device)

            decay, no_decay = [], []
            for n, p in encoder.named_parameters():
                if not p.requires_grad:
                    continue
                (no_decay if (p.ndim <= 1 or n.endswith(".bias")) else decay).append(p)
            optimizer = torch.optim.AdamW(
                [{"params": decay, "weight_decay": 5e-2}, {"params": no_decay, "weight_decay": 0.0}],
                lr=1e-3,
            )
            num_workers = 0 if args.smoke else 4
            train_loader = DataLoader(
                train_ds, batch_size=bsz, shuffle=True, drop_last=True,
                num_workers=num_workers, pin_memory=(device.type == "cuda"),
                persistent_workers=(num_workers > 0),
            )
            train_loader_for_b4 = train_loader
            total_steps = max(1, epochs * len(train_loader))
            warm_steps = max(1, min(5, epochs) * len(train_loader))
            resume_file = runs_dir / f"resume_{jid}.pt"
            start_ep = 0

            if resume_file.exists():
                ck = torch.load(resume_file, map_location="cpu", weights_only=False)
                if ck.get("_fp") is not None and ck.get("_fp") != fp:
                    raise RuntimeError(f"Resume fingerprint mismatch for {jid}")
                encoder.load_state_dict(ck["encoder"])
                optimizer.load_state_dict(ck["optimizer"])
                if "criterion" in ck:
                    criterion.load_state_dict(ck["criterion"])
                start_ep = int(ck["epoch"])
                resumed_from_epoch = start_ep
                step = int(ck["step"])
                clipped = int(ck["clipped"])
                last_loss = float(ck.get("last_loss", 0.0))
                elapsed_prior = float(ck["elapsed"])
                epoch_logs = list(ck.get("epoch_logs", []))
                layer_sweep_history = dict(ck.get("layer_sweep_history", {}))
                if "torch_rng" in ck:
                    torch.set_rng_state(ck["torch_rng"].cpu())
                if device.type == "cuda" and ck.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device=device)
                if "py_rng" in ck:
                    random.setstate(ck["py_rng"])
                if "np_rng" in ck:
                    np.random.set_state(ck["np_rng"])
                print(f"[vision] resumed {jid} at epoch {start_ep}", flush=True)

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            traj_epochs = set(int(e) for e in job.get("traj_epochs", []))
            layer_eval_epochs = set(int(e) for e in job.get("layer_eval_epochs", []))
            t0 = time.monotonic()
            for ep in range(start_ep, epochs):
                encoder.train()
                criterion.train()
                last_proj_batch: torch.Tensor | None = None
                last_pre_s_hat: torch.Tensor | None = None
                last_metrics: dict[str, torch.Tensor] = {}
                for x, _ in train_loader:
                    if gpu_aug is not None:
                        x = gpu_aug(x)
                    else:
                        x = x.to(device, non_blocking=True)
                    step += 1
                    if step <= warm_steps:
                        lr_now = 1e-3 * (step / warm_steps)
                    else:
                        prog = (step - warm_steps) / max(1, total_steps - warm_steps)
                        lr_now = 1e-6 + (1e-3 - 1e-6) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                        _, proj = encoder(x)
                    if job.get("track_cond"):
                        ema_buf_pre = getattr(criterion, "ema_shape_w", None)
                        ema_steps_pre = int(getattr(criterion, "ema_steps", torch.zeros(())).item())
                        beta_pre = float(getattr(criterion, "ema_w_decay", 0.0))
                        last_pre_s_hat = (
                            (ema_buf_pre.detach().clone() / (1.0 - (beta_pre**ema_steps_pre)))
                            if (ema_buf_pre is not None and ema_steps_pre > 0 and beta_pre > 0.0 and ema_buf_pre.numel() > 0)
                            else None
                        )
                    loss, last_metrics = criterion(proj, return_metrics=True)
                    loss.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0).item())
                    if gn > 1.0:
                        clipped += 1
                    optimizer.step()
                    last_loss = float(loss.detach().item())
                    last_proj_batch = proj.detach()

                ep_num = ep + 1
                if job.get("track_cond") or ep_num in (1, 10, 25, 50, 100, 150, 200) or ep_num == epochs:
                    elog: dict[str, Any] = {"epoch": ep_num, "step": step, "loss": last_loss}
                    for mk, mv in last_metrics.items():
                        elog[mk] = float(mv.item()) if hasattr(mv, "item") else float(mv)
                    if job.get("track_cond") and last_proj_batch is not None:
                        a_lw = float(elog.get("alpha_lw", 0.0))
                        a_ema = float(elog.get("alpha_ema", 1.0))
                        rc, sc = _compute_within_cond_numbers(last_proj_batch, a_lw, last_pre_s_hat, a_ema)
                        elog["raw_cond_w"] = rc
                        elog["shrunk_cond_w"] = sc
                    epoch_logs.append(elog)

                if ep_num in traj_epochs:
                    _save_sanitized_trajectory_ckpt(
                        encoder,
                        runs_dir / "traj" / jid / f"ep{ep_num:04d}",
                        {"job_id": jid, "epoch": ep_num, "step": step, "job": job},
                    )
                if ep_num in layer_eval_epochs and ep_num < epochs:
                    layer_sweep_history[f"ep{ep_num}"] = _eval_layer_sweep(
                        encoder, train_eval_loader, test_eval_loader,
                        device=device, use_bf16=amp, seed=seed,
                    )

                if ep_num % 25 == 0 and ep_num < epochs:
                    tmp = resume_file.with_suffix(".tmp")
                    torch.save({
                        "_fp": fp,
                        "encoder": encoder.state_dict(), "optimizer": optimizer.state_dict(),
                        "criterion": criterion.state_dict(),
                        "epoch": ep_num, "step": step, "clipped": clipped, "last_loss": last_loss,
                        "elapsed": elapsed_prior + (time.monotonic() - t0),
                        "epoch_logs": epoch_logs,
                        "layer_sweep_history": layer_sweep_history,
                        "torch_rng": torch.get_rng_state().cpu(),
                        "cuda_rng": torch.cuda.get_rng_state(device).cpu() if device.type == "cuda" else None,
                        "py_rng": random.getstate(),
                        "np_rng": np.random.get_state(),
                    }, tmp)
                    tmp.replace(resume_file)

            if device.type == "cuda":
                peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)

        train_wall = round(elapsed_prior + (time.monotonic() - t0), 1) if step > 0 else 0.0
        t_eval = time.monotonic()
        ev = _eval_h_and_z(encoder, train_eval_loader, test_eval_loader, device=device, use_bf16=amp, seed=seed)
        nested_eval: dict[str, Any] | None = None
        if job.get("eval_nested"):
            nested_eval = _eval_nested_and_b4(
                encoder, ev, train_loader_for_b4,
                z_prefixes=[int(k) for k in job["z_prefixes"]],
                h_prefixes=[int(k) for k in job["h_prefixes"]],
                eval_b4=bool(job.get("eval_posthoc_b4", False)),
                device=device, use_bf16=amp, gpu_aug=gpu_aug, seed=seed,
            )
        if job.get("layer_eval_epochs"):
            layer_sweep_history[f"ep{epochs}"] = _eval_layer_sweep(
                encoder, train_eval_loader, test_eval_loader,
                device=device, use_bf16=amp, seed=seed,
            )
        eval_wall = round(time.monotonic() - t_eval, 1)
        rec = {
            "_fp": fp,
            "job": job,
            "ctor_spec": ctor_meta,
            "wall_seconds": train_wall,
            "ms_per_step": round(1000.0 * train_wall / max(step, 1), 2) if step > 0 else None,
            "peak_vram_mb": peak_vram_mb,
            "eval_seconds": eval_wall,
            "resumed_from_epoch": resumed_from_epoch,
            "final_loss": last_loss,
            "clip_rate": round(clipped / step, 4) if step > 0 else None,
            "encoder_H": ev["encoder_H"],
            "head_Z": ev["head_Z"],
            "nested_eval": nested_eval,
            "layer_sweep_history": layer_sweep_history or None,
            "epoch_logs": epoch_logs or None,
        }
        tmp_res = res_file.with_suffix(".json.tmp")
        tmp_res.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        tmp_res.replace(res_file)
        np.savez_compressed(cred_file, h=ev["_h_correct"], z=ev["_z_correct"])
        if resume_file is not None and resume_file.exists():
            resume_file.unlink()
        summary[jid] = rec
        credit_arrays[f"{jid}__H"] = ev["_h_correct"]
        credit_arrays[f"{jid}__Z"] = ev["_z_correct"]
        print(
            f"[vision] {jid}: H_lin={ev['encoder_H']['linear_acc']*100:.2f}% Z_lin={ev['head_Z']['linear_acc']*100:.2f}% "
            f"H_knn={ev['encoder_H']['knn_raw']*100:.2f}% H_RM={ev['encoder_H']['rankme']:.1f} "
            f"H_E2={ev['encoder_H']['mean_sq_norm']:.1f} Z_var={ev['head_Z']['mean_coord_var']:.3f} "
            f"train={train_wall:.1f}s eval={eval_wall:.1f}s",
            flush=True,
        )

    (out_dir / "stage4_vision_eval.json").write_text(json.dumps({"runs": summary}, indent=2, sort_keys=True) + "\n")
    np.savez_compressed(out_dir / "vision_credits.npz", **credit_arrays)
    print(f"[vision] Wrote {out_dir / 'stage4_vision_eval.json'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 4.2b Vision SSL projector constructor check.")
    p.add_argument(
        "--suite",
        choices=["stage4", "followup_deconfound", "p1a_nested", "p1a_ema"],
        default="stage4",
    )
    p.add_argument("--output", required=True)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--only-ids", default="")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    run_stage4_vision(p.parse_args())


if __name__ == "__main__":
    main()
