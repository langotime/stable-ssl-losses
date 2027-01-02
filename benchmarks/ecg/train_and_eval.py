"""Real 12-lead PTB-XL ECG SSL Benchmark Runner (First-Class LeJEPA + stable-ssl-losses).

Trains 12-lead ViT-1D-Small encoders directly on PTB-XL v1.0.3 using first-class
``models.stable_ssl.build_ecg_model`` and ``data.ptbxl`` from ``lenepa-milets-2026``
together with registered objectives in ``stable-ssl-losses``.

Protocol invariants (3-seat panel audited):
  - Strict Fold-10 isolation: when ``eval_split == "val"``, Fold 10 is dropped from the
    manifest BEFORE any waveform file is opened, scaled, labeled, or embedded.
  - Strict 1-record-per-patient deduplication (Folds 1-8 train = 15,023; Fold 9 val = 1,942;
    Fold 10 locked test = 1,904, accessed only when ``--eval-split test`` is passed).
  - Without-replacement mini-batching via deterministic per-epoch permutations (zero
    duplicate patients per batch) and deterministic contiguous multi-view cropping.
  - Exact converged fp64 Newton-IRLS L2 logistic probes (constant classes masked out,
    convergence tolerance verified) and train-mean-centered continuous cosine k-NN;
    hyperparameters (``C``, ``k``, ``tau``) tuned strictly on inner Fold 8 (fit Folds 1-7).
  - Full atomic recovery: resume checkpoints save CPU/CUDA Torch RNG state and validate a
    complete config + split fingerprint; final safetensors, predictions, and JSONs use
    atomic ``os.replace``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from data.ptbxl import (
    PTBXL_LEADS,
    PTBXLManifest,
    apply_train_fold_scale,
    build_ptbxl_labels,
    build_ptbxl_manifest,
    decimate_ecg_causal,
    extract_fft_features,
    extract_voltage_features,
    fit_train_lead_stats,
    read_wfdb_record_16,
    reorder_leads,
)
from models.JEPA import sample_contiguous_positions
from models.stable_ssl import build_ecg_model
from safetensors.torch import save_file as save_safetensors
from sklearn.metrics import average_precision_score, roc_auc_score

SCHEMA_VERSION = "ecg_ptbxl_v2"

ARM_DEFS: dict[str, dict[str, Any]] = {
    # Top-3 projector-free losses from Vision + Text tournament (projector="identity", D=384)
    "split_camr_half": {
        "recipe": "lejepa",
        "loss_name": "split_camr",
        "loss_kwargs": {"split_ratio": 0.5, "diversity": "jamr"},
        "projector": "identity",
    },
    "split_camr_quarter": {
        "recipe": "lejepa",
        "loss_name": "split_camr",
        "loss_kwargs": {"split_ratio": 0.25, "diversity": "jamr"},
        "projector": "identity",
    },
    "split_camr_unsplit": {
        "recipe": "lejepa",
        "loss_name": "split_camr",
        "loss_kwargs": {"split_ratio": 1.0, "diversity": "jamr"},
        "projector": "identity",
    },
    "xfit_rel_sg": {
        "recipe": "lejepa",
        "loss_name": "xfit_reliability",
        "loss_kwargs": {"weighting": "sg"},
        "projector": "identity",
    },
    "xfit_rel_rank": {
        "recipe": "lejepa",
        "loss_name": "xfit_reliability",
        "loss_kwargs": {"weighting": "rank"},
        "projector": "identity",
    },
    "dual_spectral_camr": {
        "recipe": "lejepa",
        "loss_name": "dual_spectral_camr",
        "loss_kwargs": {},
        "projector": "identity",
    },
    "kb_lmi": {
        "recipe": "lejepa",
        "loss_name": "kb_lmi",
        "loss_kwargs": {},
        "projector": "identity",
    },
    "kb_lmi_k64": {
        "recipe": "lejepa",
        "loss_name": "kb_lmi",
        "loss_kwargs": {"max_modes": 64},
        "projector": "identity",
    },
    # 2x2 + random-orthogonal factorial holding pre_center=True & norm_modes=255 fixed
    "kb_lmi_f_full_nufull": {
        "recipe": "lejepa",
        "loss_name": "kb_lmi",
        "loss_kwargs": {"pre_center": True, "ridge_modes": 255, "norm_modes": 255},
        "projector": "identity",
    },
    "kb_lmi_f_full_nu64": {
        "recipe": "lejepa",
        "loss_name": "kb_lmi",
        "loss_kwargs": {"pre_center": True, "ridge_modes": 64, "norm_modes": 255},
        "projector": "identity",
    },
    "kb_lmi_f_top64_nufull": {
        "recipe": "lejepa",
        "loss_name": "kb_lmi",
        "loss_kwargs": {"pre_center": True, "max_modes": 64, "ridge_modes": 255, "norm_modes": 255},
        "projector": "identity",
    },
    "kb_lmi_f_top64_nu64": {
        "recipe": "lejepa",
        "loss_name": "kb_lmi",
        "loss_kwargs": {"pre_center": True, "max_modes": 64, "ridge_modes": 64, "norm_modes": 255},
        "projector": "identity",
    },
    "kb_lmi_f_rand64_nu64": {
        "recipe": "lejepa",
        "loss_name": "kb_lmi",
        "loss_kwargs": {
            "pre_center": True,
            "max_modes": 64,
            "subspace_mode": "fixed_rand_orth",
            "ridge_modes": 64,
            "norm_modes": 255,
        },
        "projector": "identity",
    },
    "kb_lmi_f_batch_rand64_nu64": {
        "recipe": "lejepa",
        "loss_name": "kb_lmi",
        "loss_kwargs": {
            "pre_center": True,
            "max_modes": 64,
            "subspace_mode": "batch_rand_orth",
            "ridge_modes": 64,
            "norm_modes": 255,
        },
        "projector": "identity",
    },
    # True pre-DiffKB bypass vs MMSE-LW on identical per-seed Q_64 + PL-LMI
    "pre_kb_lmi_q64": {
        "recipe": "lejepa",
        "loss_name": "frozen_orth",
        "loss_kwargs": {
            "base_loss": "kb_lmi",
            "out_dim": 64,
            "basis_seed": "per_seed",
            "base_kwargs": {"pre_center": True},
        },
        "projector": "identity",
    },
    "post_kb_lmi_q64": {
        "recipe": "lejepa",
        "loss_name": "kb_lmi",
        "loss_kwargs": {
            "pre_center": True,
            "max_modes": 64,
            "subspace_mode": "fixed_rand_orth",
            "ridge_modes": 64,
            "norm_modes": 64,
            "basis_seed": "per_seed",
        },
        "projector": "identity",
    },
    "mmse_lw_q64": {
        "recipe": "lejepa",
        "loss_name": "frozen_orth",
        "loss_kwargs": {
            "base_loss": "mmse_lw",
            "out_dim": 64,
            "basis_seed": "per_seed",
            "base_kwargs": {"shrink": True},
        },
        "projector": "identity",
    },
    # Analytical zero-sweep Matryoshka (Nested-MMSE-LW on nested Q_{k_max}, prefixes (64,128,192))
    "mmse_lw_q64_nb": {
        "recipe": "lejepa",
        "loss_name": "frozen_orth",
        "loss_kwargs": {
            "base_loss": "mmse_lw",
            "out_dim": 64,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {"shrink": True},
        },
        "projector": "identity",
    },
    "nested_mmse_q_auto": {
        "recipe": "lejepa",
        "loss_name": "frozen_orth",
        "loss_kwargs": {
            "base_loss": "nested_mmse_lw",
            "out_dim": "auto",
            "num_heads": 6,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {
                "shrink": True,
                "prefix_weighting": "trace",
                "shared_shrinkage": True,
                "per_block_target": True,
            },
        },
        "projector": "identity",
    },
    "nested_mmse_q_auto_qswap": {
        "recipe": "lejepa",
        "loss_name": "frozen_orth",
        "loss_kwargs": {
            "base_loss": "nested_mmse_lw",
            "out_dim": "auto",
            "num_heads": 6,
            "nested_basis": True,
            "basis_seed": "swap_seed",
            "base_kwargs": {
                "shrink": True,
                "prefix_weighting": "trace",
                "shared_shrinkage": True,
                "per_block_target": True,
            },
        },
        "projector": "identity",
    },
    "mmse_lw_q_auto": {
        "recipe": "lejepa",
        "loss_name": "frozen_orth",
        "loss_kwargs": {
            "base_loss": "mmse_lw",
            "out_dim": "auto",
            "num_heads": 6,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {"shrink": True},
        },
        "projector": "identity",
    },
    "mmse_q64_unshrunk": {
        "recipe": "lejepa",
        "loss_name": "frozen_orth",
        "loss_kwargs": {
            "base_loss": "mmse_lw",
            "out_dim": 64,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {"shrink": False},
        },
        "projector": "identity",
    },
    "clpr_full": {
        "recipe": "lejepa",
        "loss_name": "clpr",
        "loss_kwargs": {},
        "projector": "identity",
    },
    "clpr_q_auto": {
        "recipe": "lejepa",
        "loss_name": "frozen_orth",
        "loss_kwargs": {
            "base_loss": "clpr",
            "out_dim": "auto",
            "num_heads": 6,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {},
        },
        "projector": "identity",
    },
    "pl_lmi_p05": {
        "recipe": "lejepa",
        "loss_name": "pl_lmi",
        "loss_kwargs": {"power": 0.5, "pre_center": True},
        "projector": "identity",
    },
    "pl_lmi_p10": {
        "recipe": "lejepa",
        "loss_name": "pl_lmi",
        "loss_kwargs": {"power": 1.0, "pre_center": True},
        "projector": "identity",
    },
    "kb_ifr": {
        "recipe": "lejepa",
        "loss_name": "kb_ifr",
        "loss_kwargs": {},
        "projector": "identity",
    },
    "kb_erhd": {
        "recipe": "lejepa",
        "loss_name": "kb_erhd",
        "loss_kwargs": {},
        "projector": "identity",
    },
    "kb_erhd_no_mask": {
        "recipe": "lejepa",
        "loss_name": "kb_erhd",
        "loss_kwargs": {"use_support_mask": False},
        "projector": "identity",
    },
    "kb_erhd_mode_w": {
        "recipe": "lejepa",
        "loss_name": "kb_erhd",
        "loss_kwargs": {"mode_noise_weight": True},
        "projector": "identity",
    },
    # Direct projector-free baseline + classic projected anchors
    "mmse_lw_direct": {
        "recipe": "lejepa",
        "loss_name": "mmse_lw",
        "loss_kwargs": {"shrink": True},
        "projector": "identity",
    },
    "mmse_lw_ln_mlp": {
        "recipe": "lejepa",
        "loss_name": "mmse_lw",
        "loss_kwargs": {"shrink": True},
        "projector": "ln_mlp",
    },
    "sigreg_ln_mlp": {
        "recipe": "lejepa",
        "loss_name": "sigreg",
        # n_global is injected dynamically from num_views by build_ecg_model
        "loss_kwargs": {"lamb": 0.02, "num_slices": 256},
        "projector": "ln_mlp",
    },
    "shared_gauss_ln_mlp": {
        "recipe": "lejepa",
        "loss_name": "shared_gaussianization",
        "loss_kwargs": {"center_views": True, "num_slices": 256},
        "projector": "ln_mlp",
    },
}

DEFAULT_PILOT_ARMS: tuple[str, ...] = (
    "split_camr_half",
    "xfit_rel_sg",
    "dual_spectral_camr",
    "mmse_lw_direct",
    "mmse_lw_ln_mlp",
    "sigreg_ln_mlp",
)


def _git_sha(path: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _atomic_save_safetensors(path: Path, state_dict: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    clean = {k: v.detach().cpu().contiguous().clone() for k, v in state_dict.items()}
    save_safetensors(clean, str(tmp))
    os.replace(tmp, path)


def _atomic_save_npz(path: Path, arrays: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _restrict_manifest_for_split(manifest: PTBXLManifest, eval_split: str) -> PTBXLManifest:
    """Drop Fold 10 completely before loading any waveforms/labels when eval_split == 'val'."""
    if eval_split == "test":
        return manifest
    keep = manifest.train_mask | manifest.val_mask
    df_sub = manifest.df.loc[keep].reset_index(drop=True)
    folds = df_sub["strat_fold"].to_numpy(dtype=np.int64)
    return PTBXLManifest(
        df=df_sub,
        train_mask=(folds >= 1) & (folds <= 8),
        val_mask=(folds == 9),
        test_mask=np.zeros(len(df_sub), dtype=bool),
        deduplicate_patients=manifest.deduplicate_patients,
        human_validated_only=manifest.human_validated_only,
        split_sha256={"train": manifest.split_sha256["train"], "val": manifest.split_sha256["val"]},
    )


def load_ptbxl_waveforms_parallel(
    manifest: PTBXLManifest,
    ptbxl_dir: Path,
    *,
    dst_fs: int = 125,
    io_workers: int = 16,
    cache_path: Path | None = None,
) -> np.ndarray:
    """Load & causally decimate PTB-XL records in exact manifest order with verified cache."""
    rel_paths = [str(p) for p in manifest.df["filename_hr"].tolist()]
    db_stat = (ptbxl_dir / "ptbxl_database.csv").stat()
    key = hashlib.sha256(
        (
            f"{SCHEMA_VERSION}|{json.dumps(manifest.split_sha256, sort_keys=True)}|"
            f"dst_fs={dst_fs}|n={len(rel_paths)}|db_size={db_stat.st_size}|"
            f"first={rel_paths[0] if rel_paths else ''}|last={rel_paths[-1] if rel_paths else ''}"
        ).encode()
    ).hexdigest()[:20]

    if cache_path is not None and cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                if str(cached["key"]) == key and cached["x_mv"].shape[0] == len(rel_paths):
                    return np.array(cached["x_mv"], dtype=np.float32, copy=True)
        except Exception as exc:
            print(f"[ecg] cache load failed ({exc}), rebuilding waveforms", flush=True)

    def _load_one(rel: str) -> np.ndarray:
        sig_tc, leads, src_fs = read_wfdb_record_16(ptbxl_dir / rel)
        sig_cl = reorder_leads(sig_tc, leads, PTBXL_LEADS)
        return decimate_ecg_causal(sig_cl, src_fs=src_fs, dst_fs=dst_fs)

    workers = max(1, int(io_workers))
    if workers == 1:
        rows = [_load_one(r) for r in rel_paths]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_load_one, rel_paths))
    x_mv = np.stack(rows, axis=0).astype(np.float32)

    if cache_path is not None:
        _atomic_save_npz(cache_path, {"key": np.asarray(key), "x_mv": x_mv})
    return x_mv


def compute_geometry_fp64(z: np.ndarray) -> dict[str, float]:
    """Compute scale-invariant centered RankMe (rankme_c) and centered PR (pr_c) in fp64."""
    x = np.asarray(z, dtype=np.float64)
    if not np.isfinite(x).all():
        return {"rankme_c": float("nan"), "pr_c": float("nan"), "top1_var_share": float("nan")}
    xc = x - x.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(xc, compute_uv=False)
    if len(sv) == 0 or sv[0] <= 0.0:
        return {"rankme_c": 0.0, "pr_c": 0.0, "top1_var_share": 1.0}
    sv_pos = sv[sv > 1e-12 * sv[0]]
    p = sv_pos / sv_pos.sum()
    rankme_c = float(np.exp(-np.sum(p * np.log(p))))
    ev = sv_pos**2
    ev_sum = float(ev.sum())
    pr_c = float((ev_sum**2) / float(np.sum(ev**2))) if ev_sum > 0 else 0.0
    top1 = float(ev[0] / ev_sum) if ev_sum > 0 else 1.0
    return {"rankme_c": rankme_c, "pr_c": pr_c, "top1_var_share": top1}


def _macro_auroc_auprc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    class_names: tuple[str, ...],
    *,
    train_valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute per-class and macro AUROC/AUPRC over classes with both pos & neg examples."""
    aurocs: dict[str, float] = {}
    auprcs: dict[str, float] = {}
    pos_counts: dict[str, int] = {}
    skipped: list[str] = []
    for j, cname in enumerate(class_names):
        yt = y_true[:, j]
        ys = y_score[:, j]
        n_pos = int((yt == 1).sum())
        pos_counts[cname] = n_pos
        if train_valid_mask is not None and not bool(train_valid_mask[j]):
            skipped.append(cname)
            continue
        if n_pos == 0 or n_pos == len(yt) or not np.isfinite(ys).all():
            skipped.append(cname)
            continue
        aurocs[cname] = float(roc_auc_score(yt, ys))
        auprcs[cname] = float(average_precision_score(yt, ys))
    macro_auroc = float(np.mean(list(aurocs.values()))) if aurocs else float("nan")
    macro_auprc = float(np.mean(list(auprcs.values()))) if auprcs else float("nan")
    return {
        "macro_auroc": macro_auroc,
        "macro_auprc": macro_auprc,
        "n_eligible_classes": len(aurocs),
        "n_total_classes": len(class_names),
        "skipped_classes": skipped,
        "per_class_auroc": aurocs,
        "per_class_auprc": auprcs,
        "eval_pos_counts": pos_counts,
    }


def _fit_multilabel_l2_logreg(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    c_val: float,
    device: torch.device,
    tol: float = 1e-7,
    max_newton_iters: int = 30,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact converged per-class fp64 damped Newton-IRLS L2 logistic regression.

    Minimizes per-class ``(1/N) * sum BCE(w^T x + b, y) + (1 / (2 * C * N)) * ||w||^2``,
    matching ``sklearn.linear_model.LogisticRegression(C=c_val)`` to machine precision.
    Constant training columns (0 or N positives) are masked out explicitly.
    """
    xtr_64 = np.asarray(x_tr, dtype=np.float64)
    xev_64 = np.asarray(x_ev, dtype=np.float64)
    if not np.isfinite(xtr_64).all() or not np.isfinite(xev_64).all():
        n_ev, n_c = xev_64.shape[0], y_tr.shape[1]
        return np.full((n_ev, n_c), np.nan, dtype=np.float64), {
            "converged": False,
            "max_grad_inf": float("nan"),
            "max_iters": 0,
            "constant_classes": n_c,
        }

    mean = xtr_64.mean(axis=0, keepdims=True)
    std = np.maximum(xtr_64.std(axis=0, keepdims=True), 1e-6)
    xtr_std = (xtr_64 - mean) / std
    xev_std = (xev_64 - mean) / std

    n_samples, d_in = xtr_std.shape
    n_classes = y_tr.shape[1]
    reg = 1.0 / (float(c_val) * float(n_samples))

    # Augment design matrix with intercept column [N, D+1] in fp64 on target device
    x_aug = torch.ones((n_samples, d_in + 1), dtype=torch.float64, device=device)
    x_aug[:, :d_in] = torch.from_numpy(xtr_std).to(device)
    xev_aug = torch.ones((xev_std.shape[0], d_in + 1), dtype=torch.float64, device=device)
    xev_aug[:, :d_in] = torch.from_numpy(xev_std).to(device)

    reg_diag = torch.full((d_in + 1,), reg, dtype=torch.float64, device=device)
    reg_diag[-1] = 1e-12  # unregularized intercept with tiny numerical jitter
    reg_mat = torch.diag(reg_diag)

    probs_out = np.empty((xev_std.shape[0], n_classes), dtype=np.float64)
    max_grad_inf = 0.0
    max_iters_used = 0
    all_converged = True
    n_const = 0

    with torch.no_grad():
        for j in range(n_classes):
            yj_np = y_tr[:, j]
            n_pos = int((yj_np == 1).sum())
            if n_pos == 0 or n_pos == n_samples:
                probs_out[:, j] = 1.0 if n_pos == n_samples else 0.0
                n_const += 1
                continue

            yj = torch.from_numpy(yj_np.astype(np.float64)).to(device)
            p0 = float(n_pos) / float(n_samples)
            theta = torch.zeros((d_in + 1,), dtype=torch.float64, device=device)
            theta[-1] = math.log(p0 / (1.0 - p0))

            def _obj(th: torch.Tensor, y_target: torch.Tensor = yj) -> torch.Tensor:
                z = x_aug @ th
                bce = torch.nn.functional.softplus(z).mean() - (y_target * z).mean()
                return bce + 0.5 * reg * (th[:-1] * th[:-1]).sum()

            cur_obj = _obj(theta)
            converged = False
            grad_inf = float("inf")
            it_used = 0

            for it in range(1, max_newton_iters + 1):
                it_used = it
                z = x_aug @ theta
                p = torch.sigmoid(z)
                diff = p - yj
                grad = (x_aug.T @ diff) / float(n_samples)
                grad[:-1] += reg * theta[:-1]
                grad_inf = float(grad.abs().max().item())
                if grad_inf <= tol:
                    converged = True
                    break

                w_diag = (p * (1.0 - p)).clamp_min(1e-12) / float(n_samples)
                hess = x_aug.T @ (x_aug * w_diag.unsqueeze(1)) + reg_mat
                try:
                    chol = torch.linalg.cholesky(hess)
                    step_dir = -torch.cholesky_solve(grad.unsqueeze(1), chol).squeeze(1)
                except RuntimeError:
                    step_dir = -torch.linalg.lstsq(hess, grad.unsqueeze(1)).solution.squeeze(1)

                # Armijo backtracking line search guarantees monotonic decrease
                slope = float((grad * step_dir).sum().item())
                alpha = 1.0
                accepted = False
                for _ in range(15):
                    cand = theta + alpha * step_dir
                    cand_obj = _obj(cand)
                    if torch.isfinite(cand_obj) and cand_obj <= cur_obj + 1e-4 * alpha * slope:
                        theta = cand
                        cur_obj = cand_obj
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    break

            # Check final gradient norm after last accepted step
            if not converged:
                p_fin = torch.sigmoid(x_aug @ theta)
                g_fin = (x_aug.T @ (p_fin - yj)) / float(n_samples)
                g_fin[:-1] += reg * theta[:-1]
                grad_inf = float(g_fin.abs().max().item())
                converged = grad_inf <= max(tol * 10.0, 1e-6)

            all_converged = all_converged and converged
            max_grad_inf = max(max_grad_inf, grad_inf)
            max_iters_used = max(max_iters_used, it_used)
            probs_out[:, j] = torch.sigmoid(xev_aug @ theta).cpu().numpy()

    return probs_out, {
        "converged": bool(all_converged),
        "max_grad_inf": float(max_grad_inf),
        "max_iters": int(max_iters_used),
        "constant_classes": int(n_const),
    }


def _precompute_centered_cosine_topk(
    x_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    max_k: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute top-K train-mean-centered cosine similarities once across all (k, tau) choices."""
    xtr_64 = np.asarray(x_tr, dtype=np.float64)
    xev_64 = np.asarray(x_ev, dtype=np.float64)
    mean = xtr_64.mean(axis=0, keepdims=True)
    xtr = torch.from_numpy((xtr_64 - mean).astype(np.float32)).to(device)
    xev = torch.from_numpy((xev_64 - mean).astype(np.float32)).to(device)
    xtr = torch.nn.functional.normalize(xtr, dim=-1, eps=1e-8)
    xev = torch.nn.functional.normalize(xev, dim=-1, eps=1e-8)

    k_eff = min(int(max_k), int(xtr.shape[0]))
    top_sims: list[torch.Tensor] = []
    top_idxs: list[torch.Tensor] = []
    chunk = 512
    with torch.no_grad():
        for start in range(0, xev.shape[0], chunk):
            end = min(start + chunk, xev.shape[0])
            sim = xev[start:end] @ xtr.T
            ts, ti = torch.topk(sim, k=k_eff, dim=-1)
            top_sims.append(ts)
            top_idxs.append(ti)
    return torch.cat(top_sims, dim=0), torch.cat(top_idxs, dim=0)


def _scores_from_topk(
    top_sim: torch.Tensor,
    top_idx: torch.Tensor,
    y_tr: np.ndarray,
    *,
    k: int,
    tau: float,
    device: torch.device,
) -> np.ndarray:
    """Continuous weighted multi-label k-NN scores from precomputed top-K similarities."""
    k_eff = min(int(k), int(top_sim.shape[1]))
    ytr = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    with torch.no_grad():
        w = torch.softmax(top_sim[:, :k_eff] / float(tau), dim=-1)  # [N_ev, k]
        neigh_y = ytr[top_idx[:, :k_eff]]  # [N_ev, k, C]
        return (w.unsqueeze(-1) * neigh_y).sum(dim=1).cpu().numpy()


def evaluate_features_leak_free(
    feats_all: np.ndarray,
    *,
    folds: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    tasks: dict[str, tuple[np.ndarray, tuple[str, ...]]],
    device: torch.device,
    c_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4),
    knn_k_grid: tuple[int, ...] = (10, 20, 50),
    knn_tau_grid: tuple[float, ...] = (0.05, 0.1, 0.2),
    smoke: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Tune C and (k, tau) strictly on inner Fold 8 (fit Folds 1-7), refit 1-8, score eval_mask."""
    inner_tr = train_mask & (folds != 8)
    inner_va = train_mask & (folds == 8)
    if not inner_tr.any() or not inner_va.any():
        if not smoke:
            raise ValueError(
                "Inner Fold-8 split is empty in non-smoke mode; expected Folds 1-7 and Fold 8."
            )
        tr_idx = np.flatnonzero(train_mask)
        cut = max(1, int(0.8 * len(tr_idx)))
        inner_tr = np.zeros_like(train_mask, dtype=bool)
        inner_va = np.zeros_like(train_mask, dtype=bool)
        inner_tr[tr_idx[:cut]] = True
        inner_va[tr_idx[cut:]] = True

    x_tr_inner = feats_all[inner_tr]
    x_va_inner = feats_all[inner_va]
    x_tr_full = feats_all[train_mask]
    x_ev = feats_all[eval_mask]

    out: dict[str, Any] = {"geometry_eval": compute_geometry_fp64(x_ev)}
    preds: dict[str, np.ndarray] = {}

    if not np.isfinite(x_tr_full).all() or not np.isfinite(x_ev).all():
        out["status"] = "nonfinite_features"
        return out, preds

    # Precompute top-K cosine neighbors once for inner Fold 8 and once for eval split
    max_k = max(knn_k_grid)
    inner_sim, inner_idx = _precompute_centered_cosine_topk(
        x_tr_inner, x_va_inner, max_k=max_k, device=device
    )
    eval_sim, eval_idx = _precompute_centered_cosine_topk(
        x_tr_full, x_ev, max_k=max_k, device=device
    )

    for tname, (y_all, cnames) in tasks.items():
        y_in_tr = y_all[inner_tr]
        y_in_va = y_all[inner_va]
        y_tr_full = y_all[train_mask]
        y_ev = y_all[eval_mask]

        in_tr_valid = (y_in_tr.sum(axis=0) > 0) & (y_in_tr.sum(axis=0) < len(y_in_tr))
        full_tr_valid = (y_tr_full.sum(axis=0) > 0) & (y_tr_full.sum(axis=0) < len(y_tr_full))

        # 1. Select C strictly on inner Fold 8
        best_c: float | None = None
        best_c_score = -1.0
        for c_val in c_grid:
            p_va, _ = _fit_multilabel_l2_logreg(
                x_tr_inner, y_in_tr, x_va_inner, c_val=c_val, device=device
            )
            sc = _macro_auroc_auprc(y_in_va, p_va, cnames, train_valid_mask=in_tr_valid)[
                "macro_auroc"
            ]
            if not math.isnan(sc) and sc > best_c_score:
                best_c_score = sc
                best_c = c_val
        if best_c is None:
            if not smoke:
                raise RuntimeError(
                    f"Inner Fold-8 linear AUROC was undefined across all C for task={tname!r}"
                )
            best_c = c_grid[0]

        p_ev_lin, conv_info = _fit_multilabel_l2_logreg(
            x_tr_full, y_tr_full, x_ev, c_val=best_c, device=device
        )
        lin_res = _macro_auroc_auprc(y_ev, p_ev_lin, cnames, train_valid_mask=full_tr_valid)
        lin_res["selected_C_inner_fold8"] = float(best_c)
        lin_res["inner_fold8_macro_auroc"] = float(best_c_score)
        lin_res["solver_convergence"] = conv_info

        # 2. Select (k, tau) strictly on inner Fold 8 using precomputed similarities
        best_kt: tuple[int, float] | None = None
        best_kt_score = -1.0
        for k_val in knn_k_grid:
            for tau_val in knn_tau_grid:
                p_va_k = _scores_from_topk(
                    inner_sim, inner_idx, y_in_tr, k=k_val, tau=tau_val, device=device
                )
                sc_k = _macro_auroc_auprc(y_in_va, p_va_k, cnames, train_valid_mask=in_tr_valid)[
                    "macro_auroc"
                ]
                if not math.isnan(sc_k) and sc_k > best_kt_score:
                    best_kt_score = sc_k
                    best_kt = (k_val, tau_val)
        if best_kt is None:
            if not smoke:
                raise RuntimeError(
                    f"Inner Fold-8 k-NN AUROC was undefined across all (k, tau) for task={tname!r}"
                )
            best_kt = (knn_k_grid[0], knn_tau_grid[0])

        p_ev_knn = _scores_from_topk(
            eval_sim, eval_idx, y_tr_full, k=best_kt[0], tau=best_kt[1], device=device
        )
        knn_res = _macro_auroc_auprc(y_ev, p_ev_knn, cnames, train_valid_mask=full_tr_valid)
        knn_res["selected_k_inner_fold8"] = int(best_kt[0])
        knn_res["selected_tau_inner_fold8"] = float(best_kt[1])
        knn_res["inner_fold8_macro_auroc"] = float(best_kt_score)
        knn_res["centered_cosine"] = True

        out[tname] = {"linear_l2": lin_res, "knn_cosine": knn_res}
        preds[f"{tname}__linear_l2"] = p_ev_lin.astype(np.float32)
        preds[f"{tname}__knn_cosine"] = p_ev_knn.astype(np.float32)
    return out, preds


@torch.no_grad()
def extract_multilayer_embeddings_and_spikes(
    model: torch.nn.Module,
    x_scaled: np.ndarray,
    *,
    eval_mask: np.ndarray,
    layers: tuple[int, ...],
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float | int]]]:
    """Single-pass extraction of multi-layer embeddings + exact pre-LN spikes on eval_mask.

    Note on layer normalization convention: ``L{depth}`` embeddings apply final LayerNorm
    (``apply_norm=True``), while intermediate layers ``L2/L4/L6`` are residual-stream
    pre-LN tokens (``output_norm="none"``). Pre-LN spike ratios always use ``apply_norm=False``.
    """
    was_training = model.training
    model.eval()
    n = x_scaled.shape[0]
    dim = int(model.config.dim)
    last_l = max(layers)
    embs: dict[str, np.ndarray] = {f"L{k}_mean": np.empty((n, dim), dtype=np.float32) for k in layers}
    embs[f"L{last_l}_max_abs_dev"] = np.empty((n, dim), dtype=np.float32)
    all_ratios: dict[int, list[np.ndarray]] = {k: [] for k in layers}

    try:
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = torch.from_numpy(x_scaled[start:end]).to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                vit_layers, _ = model.encoder.forward_vit_layers(xb)
            ev_slice = eval_mask[start:end]
            ev_idx = np.flatnonzero(ev_slice)
            for k in layers:
                # Pooled features
                tok = vit_layers.patch_tokens(k, apply_norm=(k == last_l)).float()
                mean_tok = tok.mean(dim=1)
                embs[f"L{k}_mean"][start:end] = mean_tok.cpu().numpy()
                if k == last_l:
                    dev = (tok - mean_tok.unsqueeze(1)).abs().max(dim=1).values
                    embs[f"L{last_l}_max_abs_dev"][start:end] = dev.cpu().numpy()
                # Strictly pre-LN spike ratios on eval_mask rows only
                if len(ev_idx) > 0:
                    pre_tok = vit_layers.patch_tokens(k, apply_norm=False)[ev_idx].float()
                    norms = pre_tok.norm(dim=-1)
                    p50 = norms.median(dim=-1).values.clamp_min(1e-12)
                    all_ratios[k].append((norms.max(dim=-1).values / p50).cpu().numpy())
    finally:
        if was_training:
            model.train()

    pre_ln_spikes: dict[str, dict[str, float | int]] = {}
    for k in layers:
        r = np.concatenate(all_ratios[k], axis=0) if all_ratios[k] else np.asarray([float("nan")])
        pre_ln_spikes[f"L{k}"] = {
            "mean_max_over_p50": float(r.mean()),
            "p99_max_over_p50": float(np.quantile(r, 0.99)),
            "max_max_over_p50": float(r.max()),
            "gt_3x_count": int((r > 3.0).sum()),
            "gt_3x_frac": float((r > 3.0).mean()),
        }
    return embs, pre_ln_spikes


def _lr_for_step(step: int, total_steps: int, base_lr: float, min_lr: float = 1e-6) -> float:
    """Linear warmup (5%) followed by cosine decay reaching exact min_lr at final step."""
    if total_steps <= 1:
        return base_lr
    warmup = max(1, int(0.05 * total_steps))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    denom = max(1, total_steps - 1 - warmup)
    prog = float(step - warmup) / float(denom)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _batch_indices_without_replacement(
    seed: int, step: int, batch_size: int, n_train: int, perm_cache: dict[int, np.ndarray]
) -> np.ndarray:
    """Deterministic stateless mini-batch sampling without replacement (drop_last per epoch)."""
    if batch_size > n_train:
        return np.random.default_rng(seed * 1_000_003 + step).integers(0, n_train, size=batch_size)
    steps_per_epoch = n_train // batch_size
    epoch = step // steps_per_epoch
    slot = step % steps_per_epoch
    if epoch not in perm_cache:
        perm_cache.clear()
        perm_cache[epoch] = np.random.default_rng(seed * 999_983 + epoch).permutation(n_train)
    start = slot * batch_size
    return perm_cache[epoch][start : start + batch_size]


def train_one_arm(
    arm_name: str,
    x_train_scaled: np.ndarray,
    *,
    seed: int,
    steps: int,
    batch_size: int,
    dim: int,
    depth: int,
    num_heads: int,
    proj_dim: int,
    lr: float,
    weight_decay: float,
    num_views: int,
    min_crop_patches: int,
    max_crop_patches: int,
    norm_mode: str,
    device: torch.device,
    resume_path: Path | None,
    fingerprint: dict[str, Any],
    checkpoint_every: int = 500,
    stop_at_step: int | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Train one 12-lead ECG arm with without-replacement batching and full-RNG atomic resume."""
    spec = ARM_DEFS[arm_name]
    length = int(x_train_scaled.shape[-1])
    patch_size = 16
    num_patches = length // patch_size
    view_norm_mode = "visible_shape_only" if norm_mode == "visible_shape_only" else "none"

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    resolved_lkw = dict(spec["loss_kwargs"])
    if resolved_lkw.get("basis_seed") == "per_seed":
        resolved_lkw["basis_seed"] = 10000 + int(seed)
    elif resolved_lkw.get("basis_seed") == "swap_seed":
        resolved_lkw["basis_seed"] = 10000 + (43 if int(seed) == 42 else 42)

    model = build_ecg_model(
        spec["recipe"],
        spec["loss_name"],
        length=length,
        patch_size=patch_size,
        dim=dim,
        depth=depth,
        num_heads=num_heads,
        batch_size=batch_size,
        steps=steps,
        num_views=num_views,
        num_views_global=num_views,
        projector=spec["projector"],
        proj_dim=proj_dim,
        proj_hidden_dim=dim * 2,
        learning_rate=lr,
        weight_decay=weight_decay,
        loss_kwargs=resolved_lkw,
    ).to(device)

    optimizer = model.get_optimizer(fused=(device.type == "cuda"))

    start_step = 0
    updates_completed = 0
    clipped_steps = 0
    nonfinite_steps = 0
    consecutive_nonfinite = 0
    breakdown_hits = 0
    nonconverged_hits = 0
    grad_norms: list[float] = []
    loss_history: list[dict[str, Any]] = []
    wall_prev = 0.0

    if resume_path is not None and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if ckpt.get("_fp") != fingerprint:
            raise RuntimeError(
                f"Resume checkpoint fingerprint mismatch at {resume_path}; "
                "refusing to mix incompatible configs/steps."
            )
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_state_all" in ckpt:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_state_all"]])
        start_step = int(ckpt["step"])
        updates_completed = int(ckpt.get("updates_completed", start_step))
        clipped_steps = int(ckpt.get("clipped_steps", 0))
        nonfinite_steps = int(ckpt.get("nonfinite_steps", 0))
        consecutive_nonfinite = int(ckpt.get("consecutive_nonfinite", 0))
        breakdown_hits = int(ckpt.get("breakdown_hits", 0))
        nonconverged_hits = int(ckpt.get("nonconverged_hits", 0))
        grad_norms = list(ckpt.get("grad_norms", []))
        loss_history = list(ckpt.get("loss_history", []))
        wall_prev = float(ckpt.get("wall_sec", 0.0))
        print(f"[ecg:{arm_name}] resumed from step {start_step}/{steps}", flush=True)

    target_end = steps if stop_at_step is None else min(steps, int(stop_at_step))
    n_train = x_train_scaled.shape[0]
    perm_cache: dict[int, np.ndarray] = {}
    log_every = max(1, min(100, steps // 5))
    t0 = time.perf_counter()
    model.train()
    aborted = False

    def _save_resume(cur_step: int) -> None:
        if resume_path is None:
            return
        payload: dict[str, Any] = {
            "_fp": fingerprint,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "step": int(cur_step),
            "updates_completed": int(updates_completed),
            "clipped_steps": int(clipped_steps),
            "nonfinite_steps": int(nonfinite_steps),
            "consecutive_nonfinite": int(consecutive_nonfinite),
            "breakdown_hits": int(breakdown_hits),
            "nonconverged_hits": int(nonconverged_hits),
            "grad_norms": grad_norms,
            "loss_history": loss_history,
            "wall_sec": wall_prev + (time.perf_counter() - t0),
        }
        if device.type == "cuda":
            payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
        _atomic_torch_save(resume_path, payload)

    for step in range(start_step, target_end):
        cur_lr = _lr_for_step(step, steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        b_idx = _batch_indices_without_replacement(seed, step, batch_size, n_train, perm_cache)
        crop_rng = np.random.default_rng(seed * 1_000_003 + step)
        xb = torch.from_numpy(x_train_scaled[b_idx]).to(device, non_blocking=True)
        pos = sample_contiguous_positions(
            batch_size,
            num_views,
            num_patches,
            min_crop_patches,
            max_crop_patches,
            rng=crop_rng,
            device=device,
        )

        is_log = (step + 1) % log_every == 0 or step == 0 or step == target_end - 1
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            out = model(xb, positions=pos, norm_mode=view_norm_mode, return_metrics=is_log)
            loss = out["loss"]

        metrics = out.get("metrics") or {}
        if is_log and metrics:
            if float(metrics.get("breakdown_flag", 0.0)) > 0.5:
                breakdown_hits += 1
            if float(metrics.get("nonconverged_flag", 0.0)) > 0.5:
                nonconverged_hits += 1

        step_ok = bool(torch.isfinite(loss))
        gn = float("nan")
        if step_ok:
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if math.isfinite(gn):
                grad_norms.append(gn)
                if gn > 1.0:
                    clipped_steps += 1
                optimizer.step()
                updates_completed += 1
                consecutive_nonfinite = 0
            else:
                step_ok = False
                optimizer.zero_grad(set_to_none=True)

        if not step_ok:
            nonfinite_steps += 1
            consecutive_nonfinite += 1
            print(
                f"[ecg:{arm_name}] WARNING non-finite step {step + 1} "
                f"(consecutive={consecutive_nonfinite})",
                flush=True,
            )

        if is_log:
            elapsed = wall_prev + (time.perf_counter() - t0)
            entry: dict[str, Any] = {
                "step": int(step + 1),
                "loss": float(loss.detach().item()) if torch.isfinite(loss) else float("nan"),
                "grad_norm": gn,
                "lr": cur_lr,
                "wall_sec": round(elapsed, 2),
            }
            if metrics:
                entry["loss_metrics"] = {
                    k: float(v.detach().item()) if isinstance(v, torch.Tensor) else float(v)
                    for k, v in metrics.items()
                    if isinstance(v, (int, float, torch.Tensor))
                }
            loss_history.append(entry)
            print(
                f"[ecg:{arm_name}] step {step + 1:4d}/{steps} | loss={entry['loss']:.4f} | "
                f"gn={gn:.3f} | clip={clipped_steps}/{max(1, updates_completed)} | {elapsed:.1f}s",
                flush=True,
            )

        del out, loss

        if checkpoint_every > 0 and (step + 1) % checkpoint_every == 0:
            _save_resume(step + 1)

        if consecutive_nonfinite >= 5:
            aborted = True
            print(f"[ecg:{arm_name}] ABORTED after 5 consecutive non-finite steps", flush=True)
            _save_resume(step + 1)
            break

    if resume_path is not None and not aborted and target_end > start_step:
        if checkpoint_every <= 0 or target_end % checkpoint_every != 0:
            _save_resume(target_end)

    wall_total = wall_prev + (time.perf_counter() - t0)
    gn_arr = np.asarray(grad_norms, dtype=np.float64) if grad_norms else np.asarray([0.0])
    if aborted:
        status = "diverged"
    elif nonfinite_steps > 0:
        status = "nonfinite_seen"
    elif breakdown_hits > 0 or nonconverged_hits > 0:
        status = "loss_flag_seen"
    else:
        status = "ok"

    train_summary = {
        "status": status,
        "steps_scheduled": int(steps),
        "steps_executed": int(target_end),
        "updates_completed": int(updates_completed),
        "wall_sec": round(wall_total, 2),
        "steps_per_sec": round(max(1, target_end) / max(wall_total, 1e-6), 2),
        "clip_rate": float(clipped_steps / max(1, updates_completed)),
        "clipped_steps": int(clipped_steps),
        "nonfinite_steps": int(nonfinite_steps),
        "breakdown_log_hits": int(breakdown_hits),
        "nonconverged_log_hits": int(nonconverged_hits),
        "grad_norm_p50": float(np.median(gn_arr)),
        "grad_norm_p95": float(np.quantile(gn_arr, 0.95)),
        "grad_norm_max": float(gn_arr.max()),
        "final_loss": float(loss_history[-1]["loss"]) if loss_history else float("nan"),
        "loss_history": loss_history,
    }
    return model, train_summary


def run_ecg_benchmark(
    *,
    ptbxl_dir: Path,
    out_dir: Path,
    arms: list[str],
    seed: int = 42,
    steps: int = 2500,
    batch_size: int = 256,
    dim: int = 384,
    depth: int = 8,
    num_heads: int = 6,
    proj_dim: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    num_views: int = 4,
    min_crop_patches: int = 32,
    max_crop_patches: int = 48,
    norm_mode: str = "train_fold_scale",
    eval_split: str = "val",
    io_workers: int = 16,
    waveform_cache: Path | None = None,
    device_str: str | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run real 12-lead PTB-XL SSL benchmark (controls + trained arms) with strict isolation."""
    if eval_split not in ("val", "test"):
        raise ValueError(f"eval_split must be 'val' or 'test', got {eval_split!r}")
    if norm_mode not in ("train_fold_scale", "visible_shape_only"):
        raise ValueError(
            f"norm_mode must be 'train_fold_scale' or 'visible_shape_only', got {norm_mode!r}"
        )
    unknown = sorted(set(arms) - set(ARM_DEFS))
    if unknown:
        raise ValueError(f"Unknown arms {unknown}; valid: {sorted(ARM_DEFS)}")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(
        device_str if device_str is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    t_load0 = time.perf_counter()

    # Build manifest and drop Fold 10 BEFORE touching any waveform or label when eval_split=='val'
    full_manifest = build_ptbxl_manifest(
        ptbxl_dir, deduplicate_patients=True, human_validated_only=False
    )
    manifest = _restrict_manifest_for_split(full_manifest, eval_split)
    x_mv = load_ptbxl_waveforms_parallel(
        manifest, ptbxl_dir, dst_fs=125, io_workers=io_workers, cache_path=waveform_cache
    )
    folds = manifest.df["strat_fold"].to_numpy(dtype=np.int64)
    train_mask = manifest.train_mask
    eval_mask = manifest.val_mask if eval_split == "val" else manifest.test_mask
    eval_ecg_ids = manifest.df.loc[eval_mask, "ecg_id"].to_numpy(dtype=np.int64)
    eval_patient_ids = manifest.df.loc[eval_mask, "patient_id"].to_numpy(dtype=np.int64)

    # Train-fold-only scaling (zero +/-5 hard clipping)
    lead_mean, lead_std = fit_train_lead_stats(x_mv[train_mask])
    x_scaled = apply_train_fold_scale(x_mv, lead_mean, lead_std)

    # Compute voltage-only control features before freeing raw x_mv (~1.1 GB RAM)
    volt_f = extract_voltage_features(x_mv)
    del x_mv

    # 3-state clinical labels derived strictly from Folds 1-8; ambiguous_mask counts logged
    lbl_super = build_ptbxl_labels(manifest, ptbxl_dir, task="superdiagnostic", likelihood_threshold=50.0)
    lbl_diag = build_ptbxl_labels(manifest, ptbxl_dir, task="diagnostic", likelihood_threshold=50.0)
    lbl_rhythm = build_ptbxl_labels(manifest, ptbxl_dir, task="rhythm", likelihood_threshold=50.0)
    tasks: dict[str, tuple[np.ndarray, tuple[str, ...]]] = {
        "super5": (lbl_super.y, lbl_super.class_names),
        "diag44": (lbl_diag.y, lbl_diag.class_names),
        "rhythm": (lbl_rhythm.y, lbl_rhythm.class_names),
    }
    def _lbl_sha(lbl: Any) -> str:
        payload = json.dumps(
            {"task": lbl.task, "classes": list(lbl.class_names), "train_pos": lbl.train_pos_counts},
            sort_keys=True,
        ).encode()
        return hashlib.sha256(payload).hexdigest()[:16]

    label_meta = {
        "likelihood_threshold": 50.0,
        "ambiguous_policy": "0 < v < 50 mapped to 0 in primary y (counts recorded in ambiguous_cells)",
        "schema_sha256": {
            "super5": _lbl_sha(lbl_super),
            "diag44": _lbl_sha(lbl_diag),
            "rhythm": _lbl_sha(lbl_rhythm),
        },
        "ambiguous_cells_eval": {
            "super5": int(lbl_super.ambiguous_mask[eval_mask].sum()),
            "diag44": int(lbl_diag.ambiguous_mask[eval_mask].sum()),
            "rhythm": int(lbl_rhythm.ambiguous_mask[eval_mask].sum()),
        },
    }
    load_sec = time.perf_counter() - t_load0
    print(
        f"[ecg] loaded PTB-XL ({eval_split}-isolated) shape={x_scaled.shape} in {load_sec:.1f}s | "
        f"train={int(train_mask.sum())} eval({eval_split})={int(eval_mask.sum())} | "
        f"tasks={{super5:{len(lbl_super.class_names)}, diag:{len(lbl_diag.class_names)}, "
        f"rhythm:{len(lbl_rhythm.class_names)}}}",
        flush=True,
    )

    eval_layers = tuple(sorted({k for k in (2, 4, 6, depth) if 1 <= k <= depth}))
    eval_bs = 128 if device.type == "cuda" else 32
    stable_ssl_root = Path(__file__).resolve().parents[2]
    import models.stable_ssl as _ms

    lenepa_root = Path(_ms.__file__).resolve().parents[1]

    base_fp: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "smoke": bool(smoke),
        "eval_split": eval_split,
        "split_sha256": dict(manifest.split_sha256),
        "label_schema_sha256": label_meta["schema_sha256"],
        "seed": int(seed),
        "dim": int(dim),
        "depth": int(depth),
        "num_heads": int(num_heads),
        "norm_mode": norm_mode,
        "linear_c_grid": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4],
    }

    results: dict[str, Any] = {
        "meta": {
            "schema": SCHEMA_VERSION,
            "ptbxl_dir": str(ptbxl_dir),
            "stable_ssl_git_sha": _git_sha(stable_ssl_root),
            "lenepa_git_sha": _git_sha(lenepa_root),
            "split_sha256": dict(manifest.split_sha256),
            "labels": label_meta,
            "n_loaded_patients": int(len(manifest.df)),
            "n_train": int(train_mask.sum()),
            "n_eval": int(eval_mask.sum()),
            "eval_split": eval_split,
            "seed": int(seed),
            "steps": int(steps),
            "batch_size": int(batch_size),
            "dim": int(dim),
            "depth": int(depth),
            "num_heads": int(num_heads),
            "proj_dim": int(proj_dim),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "num_views": int(num_views),
            "crop_patches": [int(min_crop_patches), int(max_crop_patches)],
            "norm_mode": norm_mode,
            "layer_norm_convention": f"L{depth} post-LN; intermediate layers pre-LN residual stream",
            "device": str(device),
            "load_sec": round(load_sec, 2),
        },
        "controls": {},
        "arms": {},
    }

    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    # Save eval ground truth & patient IDs once for paired patient-level bootstrap
    gt_arrays: dict[str, Any] = {"ecg_id": eval_ecg_ids, "patient_id": eval_patient_ids}
    for tname, (y_all, cnames) in tasks.items():
        gt_arrays[f"y_{tname}"] = y_all[eval_mask].astype(np.int8)
        gt_arrays[f"classes_{tname}"] = np.asarray(cnames)
    _atomic_save_npz(preds_dir / f"eval_ground_truth_{eval_split}.npz", gt_arrays)

    # 1. Mandatory Controls (FFT, voltage-only, full multi-layer architecture-matched random_init)
    ctrl_path = out_dir / f"controls_s{seed}_{eval_split}.json"
    if ctrl_path.is_file():
        prior_ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))
        if prior_ctrl.get("_fp") != base_fp:
            raise RuntimeError(
                f"Controls fingerprint mismatch in {ctrl_path}; use a clean output directory."
            )
        results["controls"] = prior_ctrl
        print("[ecg] loaded verified cached controls", flush=True)
    else:
        print("[ecg] evaluating mandatory controls (fft, voltage_only, random_init)...", flush=True)
        fft_f = extract_fft_features(x_scaled, fs_hz=125, n_bins=64)
        fft_eval, fft_preds = evaluate_features_leak_free(
            fft_f, folds=folds, train_mask=train_mask, eval_mask=eval_mask,
            tasks=tasks, device=device, smoke=smoke,
        )
        _atomic_save_npz(preds_dir / f"ctrl_fft_{eval_split}.npz", fft_preds)
        volt_eval, volt_preds = evaluate_features_leak_free(
            volt_f, folds=folds, train_mask=train_mask, eval_mask=eval_mask,
            tasks=tasks, device=device, smoke=smoke,
        )
        _atomic_save_npz(preds_dir / f"ctrl_voltage_{eval_split}.npz", volt_preds)

        torch.manual_seed(seed)
        rand_model = build_ecg_model(
            "lejepa",
            "mmse_lw",
            length=x_scaled.shape[-1],
            patch_size=16,
            dim=dim,
            depth=depth,
            num_heads=num_heads,
            batch_size=batch_size,
            projector="identity",
        ).to(device)
        rand_emb, rand_spikes = extract_multilayer_embeddings_and_spikes(
            rand_model, x_scaled, eval_mask=eval_mask, layers=eval_layers,
            batch_size=eval_bs, device=device,
        )
        rand_layers: dict[str, Any] = {}
        rand_preds_all: dict[str, np.ndarray] = {}
        for k, v in rand_emb.items():
            ev_k, pr_k = evaluate_features_leak_free(
                v, folds=folds, train_mask=train_mask, eval_mask=eval_mask,
                tasks=tasks, device=device, smoke=smoke,
            )
            rand_layers[k] = ev_k
            for pk, pv in pr_k.items():
                rand_preds_all[f"{k}__{pk}"] = pv
        _atomic_save_npz(preds_dir / f"ctrl_random_init_s{seed}_{eval_split}.npz", rand_preds_all)
        del rand_model, rand_emb

        ctrl_payload = {
            "_fp": base_fp,
            "fft": fft_eval,
            "voltage_only": volt_eval,
            "random_init": {"pre_ln_spikes_eval": rand_spikes, "layers": rand_layers},
        }
        _atomic_write_json(ctrl_path, ctrl_payload)
        results["controls"] = ctrl_payload

    # 2. Train & evaluate each requested arm (strict fingerprint check + atomic persistence)
    for arm in arms:
        spec_for_fp = dict(ARM_DEFS[arm])
        lkw_fp = dict(spec_for_fp["loss_kwargs"])
        if lkw_fp.get("basis_seed") == "per_seed":
            lkw_fp["basis_seed"] = 10000 + int(seed)
        elif lkw_fp.get("basis_seed") == "swap_seed":
            lkw_fp["basis_seed"] = 10000 + (43 if int(seed) == 42 else 42)
        spec_for_fp["loss_kwargs"] = lkw_fp
        arm_fp = {
            **base_fp,
            "arm": arm,
            "spec": spec_for_fp,
            "steps": int(steps),
            "batch_size": int(batch_size),
            "proj_dim": int(proj_dim),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "num_views": int(num_views),
            "crop_patches": [int(min_crop_patches), int(max_crop_patches)],
        }
        arm_json = out_dir / f"s{seed}_st{steps}_{arm}_{eval_split}.json"
        if arm_json.is_file():
            prior = json.loads(arm_json.read_text(encoding="utf-8"))
            if prior.get("_fp") != arm_fp:
                raise RuntimeError(
                    f"Arm result fingerprint mismatch in {arm_json}; use a clean output directory."
                )
            results["arms"][arm] = prior
            print(f"[ecg] skip verified completed {arm} (status={prior['training']['status']})", flush=True)
            continue

        print(f"\n=== [ecg] Training arm={arm} (seed={seed}, steps={steps}) ===", flush=True)
        resume_file = None if smoke else out_dir / "resume" / f"s{seed}_st{steps}_{arm}.pt"
        model, train_summary = train_one_arm(
            arm,
            x_scaled[train_mask],
            seed=seed,
            steps=steps,
            batch_size=batch_size,
            dim=dim,
            depth=depth,
            num_heads=num_heads,
            proj_dim=proj_dim,
            lr=lr,
            weight_decay=weight_decay,
            num_views=num_views,
            min_crop_patches=min_crop_patches,
            max_crop_patches=max_crop_patches,
            norm_mode=norm_mode,
            device=device,
            resume_path=resume_file,
            fingerprint=arm_fp,
            checkpoint_every=500,
        )

        # Atomic safetensors export (even in smoke mode so export path is tested!)
        ckpt_path = out_dir / "checkpoints" / f"s{seed}_st{steps}_{arm}.safetensors"
        _atomic_save_safetensors(ckpt_path, model.state_dict())

        # Single-pass multi-layer embedding + pre-LN spike extraction
        embs, pre_ln_spikes = extract_multilayer_embeddings_and_spikes(
            model, x_scaled, eval_mask=eval_mask, layers=eval_layers,
            batch_size=eval_bs, device=device,
        )

        layer_evals: dict[str, Any] = {}
        arm_preds: dict[str, np.ndarray] = {}
        for feat_key, feat_arr in embs.items():
            ev_f, pr_f = evaluate_features_leak_free(
                feat_arr, folds=folds, train_mask=train_mask, eval_mask=eval_mask,
                tasks=tasks, device=device, smoke=smoke,
            )
            layer_evals[feat_key] = ev_f
            for pk, pv in pr_f.items():
                arm_preds[f"{feat_key}__{pk}"] = pv
        _atomic_save_npz(preds_dir / f"s{seed}_st{steps}_{arm}_{eval_split}.npz", arm_preds)

        arm_payload = {
            "_fp": arm_fp,
            "arm": arm,
            "spec": spec_for_fp,
            "seed": int(seed),
            "eval_split": eval_split,
            "training": train_summary,
            "pre_ln_spikes_eval": pre_ln_spikes,
            "layers": layer_evals,
        }
        _atomic_write_json(arm_json, arm_payload)
        results["arms"][arm] = arm_payload

        l_last = layer_evals[f"L{depth}_mean"]
        if l_last.get("status") != "nonfinite_features":
            s5_lin = l_last["super5"]["linear_l2"]["macro_auroc"]
            s5_knn = l_last["super5"]["knn_cosine"]["macro_auroc"]
            d44_lin = l_last["diag44"]["linear_l2"]["macro_auroc"]
            afib_lin = l_last["rhythm"]["linear_l2"]["per_class_auroc"].get("AFIB", float("nan"))
            pr_c = l_last["geometry_eval"]["pr_c"]
            sp_max = pre_ln_spikes[f"L{depth}"]["gt_3x_count"]
            print(
                f"[ecg:{arm}] DONE ({train_summary['status']}) | L{depth} Super5 L2={s5_lin:.4f} "
                f"kNN={s5_knn:.4f} | Diag44 L2={d44_lin:.4f} | AFIB L2={afib_lin:.4f} | "
                f"PR_c={pr_c:.1f} | L{depth}_spikes>3x={sp_max}",
                flush=True,
            )
        else:
            print(f"[ecg:{arm}] DONE ({train_summary['status']}) | NONFINITE FEATURES", flush=True)

        del model, embs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _atomic_write_json(out_dir / f"summary_s{seed}_st{steps}_{eval_split}.json", results)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptbxl-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=list(DEFAULT_PILOT_ARMS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--num-heads", type=int, default=6)
    p.add_argument("--proj-dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--num-views", type=int, default=4)
    p.add_argument("--min-crop-patches", type=int, default=32)
    p.add_argument("--max-crop-patches", type=int, default=48)
    p.add_argument(
        "--norm-mode",
        choices=("train_fold_scale", "visible_shape_only"),
        default="train_fold_scale",
    )
    p.add_argument("--eval-split", choices=("val", "test"), default="val")
    p.add_argument("--io-workers", type=int, default=16)
    p.add_argument("--waveform-cache", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.smoke:
        args.steps = min(args.steps, 4)
        args.batch_size = min(args.batch_size, 8)
        args.dim = 32
        args.depth = 2
        args.num_heads = 4
        args.proj_dim = 16
        args.min_crop_patches = 16
        args.max_crop_patches = 24
    run_ecg_benchmark(
        ptbxl_dir=args.ptbxl_dir,
        out_dir=args.output,
        arms=args.arms,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        dim=args.dim,
        depth=args.depth,
        num_heads=args.num_heads,
        proj_dim=args.proj_dim,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_views=args.num_views,
        min_crop_patches=args.min_crop_patches,
        max_crop_patches=args.max_crop_patches,
        norm_mode=args.norm_mode,
        eval_split=args.eval_split,
        io_workers=args.io_workers,
        waveform_cache=args.waveform_cache,
        device_str=args.device,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
