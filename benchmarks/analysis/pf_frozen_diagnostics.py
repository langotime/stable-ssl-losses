"""Frozen-checkpoint zero-retraining diagnostics for the 3-modality projector-free SSL tournament.

Runs targeted causal disambiguation probes directly on saved Round-1 / Round-2 checkpoints and
extracted P0 features (zero backbone retraining). Each suite saves its JSON incrementally after
every target so Spot preemption preserves completed diagnostics:

  - ``--suite ecg``: Decouples ECG L8 linear burnout into (pre-LN vs post-LN), (Z-score vs
    scaled L2-row-norm vs raw vs mild Tikhonov ZCA), and (linear vs RBF-Nyström vs 1-hidden-layer
    MLP) across saved Fold-10 checkpoints (plus same-fold Fold-9 controls alongside Fold-9 kb_lmi).
    Inner C selection uses Fold 8 with preprocessing fitted strictly on Folds 1-7; AFIB C is tuned
    independently of Super-5.
  - ``--suite text``: Evaluates saved BERT checkpoints on an extended ridge grid
    ``(0.1, ..., 1000.0, 0.01, ..., 1e-6)`` (appended to preserve tie-breaking, both technical and
    plain registers) and measures per-pair within-view variance separating same-source duplicates
    from distinct-source global-local pairs.
  - ``--suite vision``: Evaluates saved ImageNette trajectory checkpoints (epochs 50, 100, 200,
    400) for full L12/Last-4 L2, raw/Z k-NN, singular-value centered vs uncentered RankMe, DC
    share, pre-LN spikes, and ep400 un-standardized top-k PCA truncation (k in {16..384}).
  - ``--suite p0``: Measures uniform-sampled training-pool transient spike prevalence vs Rare test
    positives/negatives, summarizes Rare layerwise + event-pooling F1/AP across Round-1/Round-2
    arms, and audits group-balanced BOOM MAE tails (mean, median, trimmed, leave-worst-1-group-out)
    across both seeds and random controls.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

BERT_PINNED_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _centered_and_uncentered_geometry(x: np.ndarray) -> dict[str, float]:
    """Compute canonical singular-value RankMe (Garrido et al. 2023) and eigenvalue PR."""
    x64 = np.asarray(x, dtype=np.float64)
    raw_e = float(np.sum(x64 * x64))
    mu = x64.mean(axis=0, keepdims=True)
    dc_e = float(x64.shape[0] * np.sum(mu * mu))
    xc = x64 - mu

    def _eff_rank(mat: np.ndarray) -> tuple[float, float]:
        s = np.linalg.svd(mat, compute_uv=False)
        s_sum = float(s.sum())
        if s_sum <= 1e-30:
            return 0.0, 0.0
        p_s = s / s_sum
        p_nz = p_s[p_s > 1e-15]
        rankme = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
        ev = s * s
        tot = float(ev.sum())
        pr = float((tot * tot) / max(float(np.sum(ev * ev)), 1e-30))
        return rankme, pr

    rm_unc, pr_unc = _eff_rank(x64)
    rm_cen, pr_cen = _eff_rank(xc)
    norms = np.linalg.norm(x64, axis=1)
    stds = x64.std(axis=0)
    return {
        "rankme_uncentered": rm_unc,
        "rankme_centered": rm_cen,
        "pr_uncentered": pr_unc,
        "pr_centered": pr_cen,
        "dc_share": dc_e / max(raw_e, 1e-30),
        "norm_p50": float(np.quantile(norms, 0.50)),
        "norm_p99": float(np.quantile(norms, 0.99)),
        "norm_max": float(norms.max()),
        "coord_std_min": float(stds.min()),
        "coord_std_p50": float(np.median(stds)),
        "coord_std_max": float(stds.max()),
    }


def _preprocess_features(
    x_tr: np.ndarray, x_ev: np.ndarray, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Fit preprocessor strictly on x_tr and transform (x_tr, x_ev) at matched feature norm scale."""
    xtr = np.asarray(x_tr, dtype=np.float64)
    xev = np.asarray(x_ev, dtype=np.float64)
    mu = xtr.mean(axis=0, keepdims=True)
    xtr_c = xtr - mu
    xev_c = xev - mu
    d_in = xtr_c.shape[1]
    if mode == "zscore":
        std = np.maximum(xtr_c.std(axis=0, keepdims=True), 1e-6)
        return xtr_c / std, xev_c / std
    if mode == "l2_row":
        # Multiply by sqrt(D) so row norm^2 == D, matching z-score regularization scale.
        scale = math.sqrt(float(d_in))
        ntr = np.maximum(np.linalg.norm(xtr_c, axis=1, keepdims=True), 1e-12)
        nev = np.maximum(np.linalg.norm(xev_c, axis=1, keepdims=True), 1e-12)
        return scale * (xtr_c / ntr), scale * (xev_c / nev)
    if mode == "raw_centered":
        sc = max(float(np.sqrt(np.mean(xtr_c * xtr_c))), 1e-6)
        return xtr_c / sc, xev_c / sc
    if mode == "zca_tikhonov_0.5":
        cov = (xtr_c.T @ xtr_c) / float(xtr_c.shape[0])
        ev, vec = np.linalg.eigh(0.5 * (cov + cov.T))
        ev = np.maximum(ev, 0.0)
        lam_reg = 0.5 * float(np.mean(ev)) + 1e-12
        inv_sqrt = 1.0 / np.sqrt(ev + lam_reg)
        w = (vec * inv_sqrt[None, :]) @ vec.T
        return xtr_c @ w, xev_c @ w
    raise ValueError(f"Unknown preprocess mode: {mode}")


def _fit_multilabel_newton_no_rescaling(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    c_val: float,
    device: torch.device,
    tol: float = 1e-7,
    max_newton_iters: int = 30,
) -> np.ndarray:
    """Exact fp64 damped Newton-IRLS L2 logistic regression on already-preprocessed inputs."""
    n_samples, d_in = x_tr.shape
    n_classes = y_tr.shape[1]
    reg = 1.0 / (float(c_val) * float(n_samples))

    x_aug = torch.ones((n_samples, d_in + 1), dtype=torch.float64, device=device)
    x_aug[:, :d_in] = torch.from_numpy(x_tr).to(device)
    xev_aug = torch.ones((x_ev.shape[0], d_in + 1), dtype=torch.float64, device=device)
    xev_aug[:, :d_in] = torch.from_numpy(x_ev).to(device)

    reg_diag = torch.full((d_in + 1,), reg, dtype=torch.float64, device=device)
    reg_diag[-1] = 1e-12
    reg_mat = torch.diag(reg_diag)

    probs = np.empty((x_ev.shape[0], n_classes), dtype=np.float64)
    with torch.no_grad():
        for j in range(n_classes):
            yj_np = y_tr[:, j]
            n_pos = int((yj_np == 1).sum())
            if n_pos == 0 or n_pos == n_samples:
                probs[:, j] = 1.0 if n_pos == n_samples else 0.0
                continue
            yj = torch.from_numpy(yj_np.astype(np.float64)).to(device)
            p0 = float(n_pos) / float(n_samples)
            theta = torch.zeros((d_in + 1,), dtype=torch.float64, device=device)
            theta[-1] = math.log(p0 / (1.0 - p0))

            def _obj(th: torch.Tensor, y_t: torch.Tensor = yj) -> torch.Tensor:
                z = x_aug @ th
                return (
                    torch.nn.functional.softplus(z).mean()
                    - (y_t * z).mean()
                    + 0.5 * reg * (th[:-1] * th[:-1]).sum()
                )

            cur_obj = _obj(theta)
            for _ in range(max_newton_iters):
                z = x_aug @ theta
                p = torch.sigmoid(z)
                grad = (x_aug.T @ (p - yj)) / float(n_samples)
                grad[:-1] += reg * theta[:-1]
                if float(grad.abs().max().item()) <= tol:
                    break
                w_diag = (p * (1.0 - p)).clamp_min(1e-12) / float(n_samples)
                hess = x_aug.T @ (x_aug * w_diag.unsqueeze(1)) + reg_mat
                try:
                    chol = torch.linalg.cholesky(hess)
                    step = -torch.cholesky_solve(grad.unsqueeze(1), chol).squeeze(1)
                except RuntimeError:
                    step = -torch.linalg.lstsq(hess, grad.unsqueeze(1)).solution.squeeze(1)
                slope = float((grad * step).sum().item())
                alpha = 1.0
                for _ in range(15):
                    cand = theta + alpha * step
                    c_obj = _obj(cand)
                    if torch.isfinite(c_obj) and c_obj <= cur_obj + 1e-4 * alpha * slope:
                        theta, cur_obj = cand, c_obj
                        break
                    alpha *= 0.5
            probs[:, j] = torch.sigmoid(xev_aug @ theta).cpu().numpy()
    return probs


def _macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    vals = []
    for j in range(y_true.shape[1]):
        yt = y_true[:, j]
        if 0 < int(yt.sum()) < len(yt) and np.isfinite(y_score[:, j]).all():
            vals.append(float(roc_auc_score(yt, y_score[:, j])))
    return float(np.mean(vals)) if vals else float("nan")


def _fit_mlp_multilabel(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    it_idx: np.ndarray,
    iv_idx: np.ndarray,
    device: torch.device,
    seed: int = 42,
    hidden: int = 128,
    epochs: int = 40,
) -> np.ndarray:
    """Deterministic 1-hidden-layer MLP probe with Fold-8 early stopping & leak-free scaling."""
    x_it, x_iv = _preprocess_features(x_tr[it_idx], x_tr[iv_idx], "zscore")
    _, xev_s = _preprocess_features(x_tr[it_idx], x_ev, "zscore")

    x_i = torch.from_numpy(x_it.astype(np.float32)).to(device)
    y_i = torch.from_numpy(y_tr[it_idx].astype(np.float32)).to(device)
    x_v = torch.from_numpy(x_iv.astype(np.float32)).to(device)
    y_v = y_tr[iv_idx]
    x_e = torch.from_numpy(xev_s.astype(np.float32)).to(device)

    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(x_tr.shape[1], hidden),
        torch.nn.GELU(),
        torch.nn.Dropout(0.1),
        torch.nn.Linear(hidden, y_tr.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best_auc, best_state = -1.0, None
    bsz = 256
    for _ in range(epochs):
        net.train()
        order = torch.randperm(x_i.shape[0], device=device)
        for s in range(0, x_i.shape[0], bsz):
            idx = order[s : s + bsz]
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x_i[idx]), y_i[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vp = torch.sigmoid(net(x_v)).cpu().numpy()
        auc = _macro_auroc(y_v, vp)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(x_e)).cpu().numpy()


def _build_rbf_nystrom_features(
    x_fit: np.ndarray,
    x_other: np.ndarray,
    *,
    seed: int = 42,
    n_components: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Nyström RBF basis strictly on x_fit (median bandwidth on unit-normalized rows)."""
    xf_s, xo_s = _preprocess_features(x_fit, x_other, "l2_row")
    d_scale = math.sqrt(float(xf_s.shape[1]))
    xf_u = xf_s / d_scale
    xo_u = xo_s / d_scale

    rng = np.random.default_rng(seed)
    n = xf_u.shape[0]
    m = min(n_components, n)
    anchors = xf_u[rng.choice(n, size=m, replace=False)]

    sub = xf_u[rng.choice(n, size=min(1024, n), replace=False)]
    d2_sub = np.maximum(
        np.sum(sub * sub, axis=1, keepdims=True)
        + np.sum(sub * sub, axis=1)[None, :]
        - 2.0 * (sub @ sub.T),
        0.0,
    )
    med_d2 = float(np.median(d2_sub[d2_sub > 1e-12])) if np.any(d2_sub > 1e-12) else 1.0
    gamma = 1.0 / max(med_d2, 1e-6)

    def _rbf(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d2 = np.maximum(
            np.sum(a * a, axis=1, keepdims=True) + np.sum(b * b, axis=1)[None, :] - 2.0 * (a @ b.T),
            0.0,
        )
        return np.exp(-gamma * d2)

    k_mm = _rbf(anchors, anchors)
    ev, vec = np.linalg.eigh(0.5 * (k_mm + k_mm.T))
    keep = ev > 1e-8 * float(ev.max())
    proj = vec[:, keep] * (1.0 / np.sqrt(ev[keep]))[None, :]
    return _rbf(xf_u, anchors) @ proj, _rbf(xo_u, anchors) @ proj


def _fit_tuned_rbf_nystrom(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    *,
    it_idx: np.ndarray,
    iv_idx: np.ndarray,
    device: torch.device,
    seed: int = 42,
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
) -> tuple[np.ndarray, float]:
    """Fold-8 tuned Nyström RBF probe refit on full train folds."""
    z_it, z_iv = _build_rbf_nystrom_features(x_tr[it_idx], x_tr[iv_idx], seed=seed)
    best_c, best_auc = c_grid[0], -1.0
    for cv in c_grid:
        vp = _fit_multilabel_newton_no_rescaling(z_it, y_tr[it_idx], z_iv, c_val=cv, device=device)
        sc = _macro_auroc(y_tr[iv_idx], vp)
        if sc > best_auc:
            best_auc, best_c = sc, cv
    z_tr, z_ev = _build_rbf_nystrom_features(x_tr, x_ev, seed=seed)
    probs = _fit_multilabel_newton_no_rescaling(z_tr, y_tr, z_ev, c_val=best_c, device=device)
    return probs, float(best_c)


def run_ecg_diagnostics(
    *,
    shared_root: Path,
    ptbxl_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Decouple ECG L8 linear burnout on saved Fold-10 checkpoints + same-fold Fold-9 controls."""
    from data.ptbxl import (
        apply_train_fold_scale,
        build_ptbxl_labels,
        build_ptbxl_manifest,
        fit_train_lead_stats,
    )
    from models.stable_ssl import build_ecg_model
    from safetensors.torch import load_file as load_safetensors

    from benchmarks.ecg.train_and_eval import (
        ARM_DEFS,
        _precompute_centered_cosine_topk,
        _restrict_manifest_for_split,
        _scores_from_topk,
        load_ptbxl_waveforms_parallel,
    )

    manifest_full = build_ptbxl_manifest(
        ptbxl_dir, deduplicate_patients=True, human_validated_only=False
    )
    v1_root = shared_root / "runs/pf-tourn-v1/ecg"
    v2_root = shared_root / "runs/pf-tourn-v2/ecg"
    targets: list[tuple[str, Path | None, str, str, int]] = []
    for seed in (42, 43):
        targets.extend(
            [
                # Fold-10 (test) paired comparison
                (f"s{seed}_random_init_f10", None, "test", "mmse_lw_direct", seed),
                (f"s{seed}_mmse_lw_ln_mlp_f10", v1_root / f"test-5k-s{seed}/resume/s{seed}_st5000_mmse_lw_ln_mlp.pt", "test", "mmse_lw_ln_mlp", seed),
                (f"s{seed}_mmse_lw_direct_f10", v1_root / f"test-5k-s{seed}/resume/s{seed}_st5000_mmse_lw_direct.pt", "test", "mmse_lw_direct", seed),
                (f"s{seed}_xfit_rel_rank_f10", v1_root / f"test-5k-s{seed}/resume/s{seed}_st5000_xfit_rel_rank.pt", "test", "xfit_rel_rank", seed),
                (f"s{seed}_split_camr_quarter_f10", v1_root / f"test-5k-s{seed}/resume/s{seed}_st5000_split_camr_quarter.pt", "test", "split_camr_quarter", seed),
                (f"s{seed}_split_camr_unsplit_f10", v2_root / f"test-5k-s{seed}/resume/s{seed}_st5000_split_camr_unsplit.pt", "test", "split_camr_unsplit", seed),
                (f"s{seed}_kb_ifr_f10", v2_root / f"test-5k-s{seed}/resume/s{seed}_st5000_kb_ifr.pt", "test", "kb_ifr", seed),
                (f"s{seed}_kb_erhd_f10", v2_root / f"test-5k-s{seed}/resume/s{seed}_st5000_kb_erhd.pt", "test", "kb_erhd", seed),
                # Same-fold Fold-9 (val) comparison for kb_lmi
                (f"s{seed}_random_init_f9", None, "val", "mmse_lw_direct", seed),
                (f"s{seed}_mmse_lw_direct_f9", v1_root / f"val-5k-s{seed}/resume/s{seed}_st5000_mmse_lw_direct.pt", "val", "mmse_lw_direct", seed),
                (f"s{seed}_kb_lmi_f9", v2_root / f"val-5k-s{seed}/resume/s{seed}_st5000_kb_lmi.pt", "val", "kb_lmi", seed),
            ]
        )

    cache_by_split: dict[str, tuple[Any, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]] = {}
    for split in ("test", "val"):
        man = _restrict_manifest_for_split(manifest_full, split)
        x_mv = load_ptbxl_waveforms_parallel(
            man, ptbxl_dir, dst_fs=125, io_workers=16, cache_path=Path(f"/tmp/ptbxl_{split}_125hz.npz")
        )
        mean_l, std_l = fit_train_lead_stats(x_mv[man.train_mask])
        x_scaled = apply_train_fold_scale(x_mv, mean_l, std_l)
        del x_mv
        lbl_s5 = build_ptbxl_labels(man, ptbxl_dir, task="superdiagnostic", likelihood_threshold=50.0)
        lbl_rh = build_ptbxl_labels(man, ptbxl_dir, task="rhythm", likelihood_threshold=50.0)
        cache_by_split[split] = (man, x_scaled, lbl_s5.y, lbl_rh.y, lbl_rh.class_names)

    out_path = out_dir / "diag_ecg.json"
    results: dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}
    missing: list[str] = []

    for label, ckpt_path, split, arm_key, seed in targets:
        if label in results:
            print(f"[diag:ecg] skip completed {label}", flush=True)
            continue
        man, x_scaled, y_sup5_all, y_rhythm_all, rhythm_names = cache_by_split[split]
        folds = man.df["strat_fold"].to_numpy(dtype=np.int64)
        tr_mask = man.train_mask
        ev_mask = man.test_mask if split == "test" else man.val_mask

        # Fold 8 inner selection strictly inside Folds 1-8 (matching official ECG eval protocol)
        tr_folds = folds[tr_mask]
        it_idx = np.flatnonzero(tr_folds <= 7)
        iv_idx = np.flatnonzero(tr_folds == 8)

        y_sup5_tr, y_sup5_ev = y_sup5_all[tr_mask], y_sup5_all[ev_mask]
        afib_idx = rhythm_names.index("AFIB")
        y_afib_tr = y_rhythm_all[tr_mask, afib_idx : afib_idx + 1]
        y_afib_ev = y_rhythm_all[ev_mask, afib_idx : afib_idx + 1]

        spec = ARM_DEFS[arm_key]
        torch.manual_seed(seed)
        model = build_ecg_model(
            recipe=spec["recipe"],
            loss_name=spec["loss_name"],
            loss_kwargs=spec["loss_kwargs"],
            projector=spec["projector"],
            length=1248,
            patch_size=16,
            dim=384,
            depth=8,
            num_heads=6,
            proj_dim=64,
            num_views=4,
            num_views_global=4,
        ).to(device)
        ckpt_step: int | None = 0
        if ckpt_path is not None:
            st_fallback = ckpt_path.parent.parent / "checkpoints" / (ckpt_path.stem + ".safetensors")
            if ckpt_path.is_file():
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                ckpt_step = int(ck.get("step", -1))
                if ckpt_step != 5000:
                    raise RuntimeError(f"Expected step=5000 for {label}, got {ckpt_step} in {ckpt_path}")
                model.load_state_dict(ck["model"], strict=True)
            elif st_fallback.is_file():
                ckpt_step = 5000
                model.load_state_dict(load_safetensors(str(st_fallback)), strict=True)
            else:
                missing.append(f"{label}: {ckpt_path}")
                continue
        model.eval()

        n = x_scaled.shape[0]
        feats: dict[str, np.ndarray] = {
            "L6_preLN": np.empty((n, 384), dtype=np.float32),
            "L8_preLN": np.empty((n, 384), dtype=np.float32),
            "L8_postLN": np.empty((n, 384), dtype=np.float32),
            "L8_event": np.empty((n, 384), dtype=np.float32),
        }
        with torch.no_grad():
            for s in range(0, n, 256):
                e = min(s + 256, n)
                xb = torch.from_numpy(x_scaled[s:e]).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    vl, _ = model.encoder.forward_vit_layers(xb)
                t6 = vl.patch_tokens(6, apply_norm=False).float()
                t8_pre = vl.patch_tokens(8, apply_norm=False).float()
                t8_post = vl.patch_tokens(8, apply_norm=True).float()
                m8 = t8_post.mean(dim=1)
                feats["L6_preLN"][s:e] = t6.mean(dim=1).cpu().numpy()
                feats["L8_preLN"][s:e] = t8_pre.mean(dim=1).cpu().numpy()
                feats["L8_postLN"][s:e] = m8.cpu().numpy()
                feats["L8_event"][s:e] = (t8_post - m8.unsqueeze(1)).abs().max(dim=1).values.cpu().numpy()

        arm_res: dict[str, Any] = {"split": split, "step": ckpt_step, "layers": {}}
        c_grid = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0)
        for lname, arr in feats.items():
            xtr_raw, xev_raw = arr[tr_mask], arr[ev_mask]
            l_res: dict[str, Any] = {"geometry_eval": _centered_and_uncentered_geometry(xev_raw)}
            tsim, tidx = _precompute_centered_cosine_topk(xtr_raw, xev_raw, max_k=20, device=device)
            knn_p = _scores_from_topk(tsim, tidx, y_sup5_tr, k=20, tau=0.07, device=device)
            l_res["knn_sup5"] = _macro_auroc(y_sup5_ev, knn_p)

            lin_modes = (
                ("zscore", "l2_row", "raw_centered", "zca_tikhonov_0.5")
                if lname != "L8_event"
                else ("zscore", "l2_row")
            )
            l_res["linear"] = {}
            for pmode in lin_modes:
                # Fit preprocessor strictly on Folds 1-7 during Fold-8 C selection
                x_it, x_iv = _preprocess_features(xtr_raw[it_idx], xtr_raw[iv_idx], pmode)
                best_c_s5, best_iv_s5 = c_grid[0], -1.0
                best_c_af, best_iv_af = c_grid[0], -1.0
                for cv in c_grid:
                    vp_s5 = _fit_multilabel_newton_no_rescaling(x_it, y_sup5_tr[it_idx], x_iv, c_val=cv, device=device)
                    sc_s5 = _macro_auroc(y_sup5_tr[iv_idx], vp_s5)
                    if sc_s5 > best_iv_s5:
                        best_iv_s5, best_c_s5 = sc_s5, cv
                    vp_af = _fit_multilabel_newton_no_rescaling(x_it, y_afib_tr[it_idx], x_iv, c_val=cv, device=device)
                    sc_af = _macro_auroc(y_afib_tr[iv_idx], vp_af)
                    if sc_af > best_iv_af:
                        best_iv_af, best_c_af = sc_af, cv
                xtr_p, xev_p = _preprocess_features(xtr_raw, xev_raw, pmode)
                p_sup5 = _fit_multilabel_newton_no_rescaling(xtr_p, y_sup5_tr, xev_p, c_val=best_c_s5, device=device)
                p_afib = _fit_multilabel_newton_no_rescaling(xtr_p, y_afib_tr, xev_p, c_val=best_c_af, device=device)
                l_res["linear"][pmode] = {
                    "sup5_auroc": _macro_auroc(y_sup5_ev, p_sup5),
                    "sup5_c": float(best_c_s5),
                    "sup5_bound": "low" if best_c_s5 == c_grid[0] else ("high" if best_c_s5 == c_grid[-1] else "none"),
                    "afib_auroc": _macro_auroc(y_afib_ev, p_afib),
                    "afib_c": float(best_c_af),
                }

            if lname in ("L6_preLN", "L8_postLN", "L8_preLN"):
                p_mlp_s5 = _fit_mlp_multilabel(
                    xtr_raw, y_sup5_tr, xev_raw, it_idx=it_idx, iv_idx=iv_idx, device=device, seed=seed
                )
                p_mlp_af = _fit_mlp_multilabel(
                    xtr_raw, y_afib_tr, xev_raw, it_idx=it_idx, iv_idx=iv_idx, device=device, seed=seed
                )
                p_rbf_s5, c_rbf_s5 = _fit_tuned_rbf_nystrom(
                    xtr_raw, y_sup5_tr, xev_raw, it_idx=it_idx, iv_idx=iv_idx, device=device, seed=seed
                )
                p_rbf_af, c_rbf_af = _fit_tuned_rbf_nystrom(
                    xtr_raw, y_afib_tr, xev_raw, it_idx=it_idx, iv_idx=iv_idx, device=device, seed=seed
                )
                l_res["nonlinear"] = {
                    "mlp_sup5_auroc": _macro_auroc(y_sup5_ev, p_mlp_s5),
                    "mlp_afib_auroc": _macro_auroc(y_afib_ev, p_mlp_af),
                    "rbf_sup5_auroc": _macro_auroc(y_sup5_ev, p_rbf_s5),
                    "rbf_sup5_c": c_rbf_s5,
                    "rbf_afib_auroc": _macro_auroc(y_afib_ev, p_rbf_af),
                    "rbf_afib_c": c_rbf_af,
                }
            arm_res["layers"][lname] = l_res

        results[label] = arm_res
        _atomic_write_json(out_path, results)
        l8 = arm_res["layers"]["L8_postLN"]
        l8p = arm_res["layers"]["L8_preLN"]
        print(
            f"[diag:ecg] {label:28s} | L8_post z={l8['linear']['zscore']['sup5_auroc']:.4f} "
            f"l2={l8['linear']['l2_row']['sup5_auroc']:.4f} raw={l8['linear']['raw_centered']['sup5_auroc']:.4f} "
            f"zca={l8['linear']['zca_tikhonov_0.5']['sup5_auroc']:.4f} "
            f"mlp={l8['nonlinear']['mlp_sup5_auroc']:.4f} rbf={l8['nonlinear']['rbf_sup5_auroc']:.4f} "
            f"| L8_pre z={l8p['linear']['zscore']['sup5_auroc']:.4f}",
            flush=True,
        )

    if missing:
        raise FileNotFoundError(f"Missing required ECG checkpoints: {missing}")
    return results


def run_text_diagnostics(
    *,
    shared_root: Path,
    text_dataset_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Extended ridge grid + same-source vs diff-source 8-view variance on saved BERT checkpoints."""
    from transformers import AutoTokenizer

    from benchmarks.text.dataset import load_dataset
    from benchmarks.text.model import load_text_encoder_safetensors
    from benchmarks.text.paired import _l2_normalize, recall
    from benchmarks.text.train_and_eval import (
        _encode_texts,
        _sample_cropped_token_views,
    )

    groups, anchors = load_dataset(text_dataset_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        "google-bert/bert-base-uncased", revision=BERT_PINNED_REVISION, local_files_only=True
    )

    v1_ck = shared_root / "runs/pf-tourn-v1/text/test/checkpoints"
    v2_ck = shared_root / "runs/pf-tourn-v2/text/test/checkpoints"
    targets: list[tuple[str, Path]] = []
    for seed in (42, 43):
        targets.extend(
            [
                (f"s{seed}_mmse_lw_bn_mlp", v1_ck / f"s{seed}_st1000_mmse_lw_bn_mlp"),
                (f"s{seed}_xfit_rel_rank", v1_ck / f"s{seed}_st1000_xfit_rel_rank"),
                (f"s{seed}_mmse_lw_direct", v1_ck / f"s{seed}_st1000_mmse_lw_direct"),
                (f"s{seed}_kb_lmi", v2_ck / f"s{seed}_st1000_kb_lmi"),
                (f"s{seed}_kb_ifr", v2_ck / f"s{seed}_st1000_kb_ifr"),
                (f"s{seed}_kb_erhd", v2_ck / f"s{seed}_st1000_kb_erhd"),
            ]
        )

    ssl_rows = groups["ssl"][:256]
    tok_ssl = [
        [tokenizer.encode(v, add_special_tokens=False, truncation=True, max_length=128) for v in r["views"]]
        for r in ssl_rows
    ]
    g_rng = np.random.default_rng(42)
    ids_8, mask_8 = _sample_cropped_token_views(
        tok_ssl,
        np.arange(len(tok_ssl), dtype=np.int64),
        n_views=8,
        n_global=2,
        gscale=(0.5, 1.0),
        lscale=(0.15, 0.5),
        mask_ratio=0.15,
        cls_id=int(tokenizer.cls_token_id),
        sep_id=int(tokenizer.sep_token_id),
        pad_id=int(tokenizer.pad_token_id),
        mask_id=int(tokenizer.mask_token_id),
        max_length=128,
        rng=g_rng,
    )

    grid_orig = (0.1, 1.0, 10.0, 100.0, 1000.0)
    # Append smaller alphas after original grid to preserve exact tie-breaking (matching paired.py)
    grid_ext = grid_orig + (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
    val_scopes = [r["scope"] for r in groups["val"]]
    test_scopes = [r["scope"] for r in groups["test"]]

    out_path = out_dir / "diag_text.json"
    results: dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}
    missing: list[str] = []

    for label, ck_dir in targets:
        if label in results:
            print(f"[diag:text] skip completed {label}", flush=True)
            continue
        if not (ck_dir / "model.safetensors").is_file():
            missing.append(f"{label}: {ck_dir}")
            continue
        enc = load_text_encoder_safetensors(ck_dir, device=device)
        enc.eval()

        def _enc(texts: list[str], e_mod: Any = enc) -> np.ndarray:
            return _encode_texts(
                e_mod, texts, tokenizer=tokenizer, device=device, max_length=128, use_bf16=(device.type == "cuda")
            )

        raw = {s: [_enc([r["views"][i] for r in groups[s]]) for i in range(2)] for s in ("fit", "val", "test")}
        x = {s: [_l2_normalize(v) for v in vv] for s, vv in raw.items()}

        arm_res: dict[str, Any] = {"geometry_test_tech": _centered_and_uncentered_geometry(raw["test"][0])}
        for anchor in ("mantis", "fft"):
            y = {s: _l2_normalize(anchors[s + "_" + anchor]) for s in ("fit", "val", "test")}
            for i, style in enumerate(("technical", "plain")):
                for gname, grid in (("orig", grid_orig), ("ext", grid_ext)):
                    best_v, best_m = -1.0, None
                    for alpha in grid:
                        reg = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky").fit(x["fit"][i], y["fit"])
                        sc = recall(reg.predict(x["val"][i]), y["val"], val_scopes)["r_at_10"]
                        if sc > best_v:
                            best_v, best_m = sc, reg
                    assert best_m is not None
                    te_rec = recall(best_m.predict(x["test"][i]), y["test"], test_scopes, details=True)
                    arm_res[f"{style}_to_{anchor}_{gname}"] = {
                        "alpha": float(best_m.alpha),
                        "val_r10": float(best_v),
                        "test_r10": float(te_rec["r_at_10"]),
                        "test_fam_r10": float(te_rec["familiar"]["r_at_10"]),
                        "test_nov_r10": float(te_rec["novel"]["r_at_10"]),
                    }

        # Exact 8-view pair-type variance audit (separating same-source duplicates (0,6),(1,7))
        embs_8 = []
        with torch.no_grad():
            for s in range(0, ids_8.shape[0], 256):
                ii = ids_8[s : s + 256].to(device)
                mm = mask_8[s : s + 256].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    eb = enc.encode_backbone(ii, mm).float()
                embs_8.append(eb.cpu().numpy())
        v8 = np.concatenate(embs_8, axis=0).reshape(8, 256, -1).astype(np.float64)
        v8 = v8 - v8.mean(axis=(0, 1), keepdims=True)
        tot_var = float(np.mean(np.sum(v8 * v8, axis=-1)))
        gg, gl_diff, gl_same, ll = [], [], [], []
        for u in range(8):
            for v in range(u + 1, 8):
                d2 = float(0.5 * np.mean(np.sum((v8[u] - v8[v]) ** 2, axis=-1))) / max(tot_var, 1e-30)
                if u < 2 and v < 2:
                    gg.append(d2)
                elif u < 2 or v < 2:
                    if (u == 0 and v == 6) or (u == 1 and v == 7):
                        gl_same.append(d2)
                    else:
                        gl_diff.append(d2)
                else:
                    ll.append(d2)
        arm_res["view_pair_norm_var"] = {
            "global_global": float(np.mean(gg)),
            "global_local_diff_src": float(np.mean(gl_diff)),
            "global_local_same_src": float(np.mean(gl_same)),
            "local_local": float(np.mean(ll)),
            "empirical_ll_over_gg": float(np.mean(ll) / max(np.mean(gg), 1e-12)),
        }
        results[label] = arm_res
        _atomic_write_json(out_path, results)
        tm_o = 0.5 * (arm_res["technical_to_mantis_orig"]["test_r10"] + arm_res["plain_to_mantis_orig"]["test_r10"])
        tm_e = 0.5 * (arm_res["technical_to_mantis_ext"]["test_r10"] + arm_res["plain_to_mantis_ext"]["test_r10"])
        print(
            f"[diag:text] {label:22s} | Mantis orig={tm_o*100:.2f}% (a={arm_res['technical_to_mantis_orig']['alpha']}) "
            f"ext={tm_e*100:.2f}% (a={arm_res['technical_to_mantis_ext']['alpha']}) | "
            f"gg={arm_res['view_pair_norm_var']['global_global']:.3f} "
            f"gl_diff={arm_res['view_pair_norm_var']['global_local_diff_src']:.3f} "
            f"gl_same={arm_res['view_pair_norm_var']['global_local_same_src']:.3f} "
            f"ll={arm_res['view_pair_norm_var']['local_local']:.3f}",
            flush=True,
        )
    if missing:
        raise FileNotFoundError(f"Missing required Text checkpoints: {missing}")
    return results


def _fit_unscaled_logistic(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    *,
    itr: np.ndarray,
    ival: np.ndarray,
    c_grid: tuple[float, ...],
    seed: int = 42,
) -> dict[str, float]:
    """Fit L2 logistic probe WITHOUT per-coordinate StandardScaler (preserves PCA spectrum)."""
    best_c, best_val = c_grid[0], -1.0
    for cv in c_grid:
        clf = LogisticRegression(C=cv, max_iter=500, random_state=seed)
        clf.fit(x_tr[itr], y_tr[itr])
        acc = float(accuracy_score(y_tr[ival], clf.predict(x_tr[ival])))
        if acc > best_val:
            best_val, best_c = acc, cv
    final = LogisticRegression(C=best_c, max_iter=500, random_state=seed)
    final.fit(x_tr, y_tr)
    return {
        "acc": float(accuracy_score(y_te, final.predict(x_te))),
        "selected_c": float(best_c),
    }


def run_vision_diagnostics(
    *,
    shared_root: Path,
    cache_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Trajectory autopsy (ep50, 100, 200, 400) + un-standardized ep400 top-k PCA truncation."""
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder

    from benchmarks.vision.data import build_eval_transform, ensure_vision_dataset
    from benchmarks.vision.forensics import (
        _cosine_knn_acc,
        _extract_features_and_outliers,
        _fit_tuned_logistic,
    )
    from benchmarks.vision.model import load_encoder_safetensors

    train_dir, val_dir = ensure_vision_dataset("imagenette", cache_dir=cache_dir, offline=True)
    eval_tf = build_eval_transform(img_size=128)
    train_eval_ds = ImageFolder(str(train_dir), transform=eval_tf)
    test_eval_ds = ImageFolder(str(val_dir), transform=eval_tf)
    # num_workers=0 avoids fork() + threaded BLAS deadlock on Linux
    tr_loader = DataLoader(train_eval_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
    te_loader = DataLoader(test_eval_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

    v1_ck = shared_root / "runs/pf-tourn-v1/vision/full/checkpoints"
    v2_ck = shared_root / "runs/pf-tourn-v2/vision/full/checkpoints"
    arm_roots: list[tuple[str, Path, tuple[int, ...]]] = [
        ("s42_split_camr_half", v1_ck / "s42_ep400_split_camr_half", (50, 100, 200, 400)),
        ("s42_mmse_lw_direct", v1_ck / "s42_ep400_mmse_lw_direct", (50, 100, 200, 400)),
        ("s42_xfit_rel_rank", v1_ck / "s42_ep400_xfit_rel_rank", (50, 100, 200, 400)),
        ("s42_kb_lmi", v2_ck / "s42_ep400_kb_lmi", (50, 100, 200, 400)),
        ("s42_kb_erhd", v2_ck / "s42_ep400_kb_erhd", (50, 100, 200, 400)),
        ("s43_kb_lmi", v2_ck / "s43_ep400_kb_lmi", (400,)),
    ]
    ext_grid = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
    out_path = out_dir / "diag_vision.json"
    results: dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}
    missing: list[str] = []

    for label, root, epochs in arm_roots:
        if label in results:
            print(f"[diag:vision] skip completed {label}", flush=True)
            continue
        if not root.is_dir():
            missing.append(f"{label}: {root}")
            continue
        arm_res: dict[str, Any] = {"trajectory": {}, "ep400_pca_unscaled": {}}
        for ep in epochs:
            cdir = root if ep == 400 else (root / "trajectory" / f"ep{ep:04d}")
            if not (cdir / "model.safetensors").is_file():
                continue
            enc = load_encoder_safetensors(cdir, device=device)
            tr = _extract_features_and_outliers(enc, tr_loader, device=device, use_bf16=(device.type == "cuda"))
            te = _extract_features_and_outliers(enc, te_loader, device=device, use_bf16=(device.type == "cuda"))
            y_tr, y_te = tr["labels"], te["labels"]
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
            itr, ival = next(splitter.split(tr["last4"], y_tr))

            l4_res, _ = _fit_tuned_logistic(
                tr["last4"], y_tr, te["last4"], y_te,
                inner_tr_idx=itr, inner_val_idx=ival, c_grid=ext_grid, max_iter=500, seed=42,
            )
            l12_res, _ = _fit_tuned_logistic(
                tr["l12"], y_tr, te["l12"], y_te,
                inner_tr_idx=itr, inner_val_idx=ival, c_grid=ext_grid, max_iter=500, seed=42,
            )
            knn_raw = _cosine_knn_acc(tr["l12"], y_tr, te["l12"], y_te)
            sc = StandardScaler()
            knn_z = _cosine_knn_acc(sc.fit_transform(tr["l12"]), y_tr, sc.transform(te["l12"]), y_te)
            geom = _centered_and_uncentered_geometry(te["l12"])
            arm_res["trajectory"][str(ep)] = {
                "last4_l2_acc": l4_res["acc"],
                "l12_l2_acc": l12_res["acc"],
                "l12_knn_raw": knn_raw,
                "l12_knn_z": knn_z,
                "l12_z_lift": knn_z - knn_raw,
                "pre_ln_gt3x_frac": te["pre_ln_images_gt_3x"] / max(te["n_images"], 1),
                **geom,
            }
            print(
                f"[diag:vision] {label:20s} ep={ep:3d} | L4={l4_res['acc']*100:.2f}% L12={l12_res['acc']*100:.2f}% "
                f"kNN={knn_raw*100:.2f}% (Z={knn_z*100:.2f}%) | PR_c={geom['pr_centered']:.1f} "
                f"RM_c={geom['rankme_centered']:.1f} RM_u={geom['rankme_uncentered']:.1f} "
                f"DC={geom['dc_share']:.3f} spk={te['pre_ln_images_gt_3x']}/{te['n_images']}",
                flush=True,
            )
            if ep == 400:
                # Fit inner PCA on itr for C selection, refit on full train; no per-PC whitening!
                mu_in = tr["l12"][itr].astype(np.float64).mean(axis=0, keepdims=True)
                _, _, vt_in = np.linalg.svd(tr["l12"][itr].astype(np.float64) - mu_in, full_matrices=False)
                mu_all = tr["l12"].astype(np.float64).mean(axis=0, keepdims=True)
                xtr_c = tr["l12"].astype(np.float64) - mu_all
                xte_c = te["l12"].astype(np.float64) - mu_all
                _, _, vt_all = np.linalg.svd(xtr_c, full_matrices=False)
                rms_scale = max(float(np.sqrt(np.mean(xtr_c * xtr_c))), 1e-6)
                for k_pca in (16, 32, 64, 128, 256, 384):
                    if k_pca > vt_all.shape[0]:
                        continue
                    # Inner C selection using inner PCA
                    zi_tr = ((tr["l12"][itr].astype(np.float64) - mu_in) @ vt_in[:k_pca].T) / rms_scale
                    zi_val = ((tr["l12"][ival].astype(np.float64) - mu_in) @ vt_in[:k_pca].T) / rms_scale
                    best_c, best_v = ext_grid[0], -1.0
                    for cv in ext_grid:
                        clf = LogisticRegression(C=cv, max_iter=500, random_state=42).fit(zi_tr, y_tr[itr])
                        acc = float(accuracy_score(y_tr[ival], clf.predict(zi_val)))
                        if acc > best_v:
                            best_v, best_c = acc, cv
                    ztr_k = ((xtr_c @ vt_all[:k_pca].T) / rms_scale).astype(np.float32)
                    zte_k = ((xte_c @ vt_all[:k_pca].T) / rms_scale).astype(np.float32)
                    final_clf = LogisticRegression(C=best_c, max_iter=500, random_state=42).fit(ztr_k, y_tr)
                    p_knn = _cosine_knn_acc(ztr_k, y_tr, zte_k, y_te)
                    arm_res["ep400_pca_unscaled"][str(k_pca)] = {
                        "l2_acc": float(accuracy_score(y_te, final_clf.predict(zte_k))),
                        "selected_c": float(best_c),
                        "knn_raw": p_knn,
                    }
        results[label] = arm_res
        _atomic_write_json(out_path, results)
    if missing:
        raise FileNotFoundError(f"Missing required Vision checkpoints: {missing}")
    return results


def _robust_max_z(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, 0, :]
    med = np.median(arr, axis=-1, keepdims=True)
    mad = np.median(np.abs(arr - med), axis=-1, keepdims=True) + 1e-6
    return np.max(np.abs(arr - med) / (1.4826 * mad), axis=-1)


def _summarize_z(max_z: np.ndarray) -> dict[str, float]:
    return {
        "n": int(len(max_z)),
        "frac_gt_5mad": float(np.mean(max_z > 5.0)),
        "frac_gt_8mad": float(np.mean(max_z > 8.0)),
        "frac_gt_12mad": float(np.mean(max_z > 12.0)),
        "max_z_p50": float(np.quantile(max_z, 0.50)),
        "max_z_p95": float(np.quantile(max_z, 0.95)),
    }


def run_p0_diagnostics(
    *,
    shared_root: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Audit P0 training-pool spike prevalence vs Rare inputs, Rare layer/event F1/AP, and BOOM groups."""
    train_dir = shared_root / "runs/p0-668c-pool1/train"
    tasks_dir = shared_root / "runs/p0-668c-tasks1/tasks"
    results: dict[str, Any] = {"train_pool_spikes": {}, "rare_layer_event": {}, "boom_audit": {}}

    rng = np.random.default_rng(42)
    for stem in ("cauker", "aiono", "boom"):
        p = train_dir / f"{stem}.npy"
        if not p.is_file():
            raise FileNotFoundError(f"Missing P0 training pool: {p}")
        arr = np.load(p, mmap_mode="r")
        n_total = len(arr)
        n_take = min(n_total, 20000)
        idx = np.sort(rng.choice(n_total, size=n_take, replace=False)) if n_take < n_total else np.arange(n_total)
        results["train_pool_spikes"][stem] = _summarize_z(_robust_max_z(arr[idx]))

    rare_npz = tasks_dir / "rare.test.npz"
    rare_keep_p = tasks_dir / "rare.test.keep.npy"
    if rare_npz.is_file():
        with np.load(rare_npz) as rz:
            keep = np.load(rare_keep_p).astype(bool) if rare_keep_p.is_file() else None
            x_key = "x" if "x" in rz else ("X" if "X" in rz else None)
            y_key = "y" if "y" in rz else ("labels" if "labels" in rz else None)
            if x_key is not None and y_key is not None:
                xr, yr = rz[x_key], rz[y_key]
                if keep is not None and len(keep) == len(yr):
                    xr, yr = xr[keep], yr[keep]
                zr = _robust_max_z(xr)
                results["train_pool_spikes"]["rare_test_pos_frac"] = float(np.mean(yr == 1))
                results["train_pool_spikes"]["rare_test_pos"] = _summarize_z(zr[yr == 1])
                results["train_pool_spikes"]["rare_test_neg"] = _summarize_z(zr[yr == 0])

    # Aggregate Rare layerwise + event pooling across Round 1 (results/) & Round 2 (results_final/)
    r_dirs = [
        ("v1_final", shared_root / "runs/pf-tourn-v1/timeseries/results"),
        ("v2_final", shared_root / "runs/pf-tourn-v2/timeseries/results_final"),
    ]
    for tag, rdir in r_dirs:
        if not rdir.is_dir():
            raise FileNotFoundError(f"Missing P0 results directory: {rdir}")
        by_arm: dict[str, dict[str, list[float]]] = {}
        for p in sorted(rdir.glob("*/scores.json")):
            dname = p.parent.name
            if not (dname.startswith("42-") or dname.startswith("43-") or dname.startswith("random-")):
                continue
            if dname.endswith("-real") or dname.endswith("-synthetic") or "-2500" in dname:
                continue
            parts = dname.split("-")
            arm_key = "random" if dname.startswith("random-") else "-".join(parts[1:])
            sc = json.loads(p.read_text()).get("scores", {})
            rare = sc.get("rare", {})
            bucket = by_arm.setdefault(arm_key, {})
            for lk in ("L0", "L2", "L4", "L6", "L8", "event", "last", "recent"):
                if lk in rare and isinstance(rare[lk], dict):
                    bucket.setdefault(f"{lk}_f1", []).append(float(rare[lk].get("macro_f1", float("nan"))))
                    bucket.setdefault(f"{lk}_ap", []).append(float(rare[lk].get("ap", float("nan"))))
        results["rare_layer_event"][tag] = {
            arm: {k: float(np.mean(v)) for k, v in metrics.items()}
            for arm, metrics in sorted(by_arm.items())
        }

    # Official group-balanced BOOM MAE audit across both seeds + random controls
    for tag, rdir in r_dirs:
        for arm_dir in sorted(rdir.iterdir()):
            dname = arm_dir.name
            if not (dname.startswith("42-") or dname.startswith("43-") or dname.startswith("random-")):
                continue
            if dname.endswith("-real") or dname.endswith("-synthetic") or "-2500" in dname:
                continue
            bf = arm_dir / "boom.pred.npz"
            if not bf.is_file():
                continue
            with np.load(bf) as z:
                y_key = "true" if "true" in z else ("y" if "y" in z else None)
                if y_key is None or "groups" not in z:
                    continue
                y = z[y_key].astype(np.float64)
                groups = z["groups"]
                uniq_g = np.unique(groups)
                arm_b: dict[str, Any] = {"n_groups": int(len(uniq_g)), "n_rows": int(len(y))}
                for lk in ("L0", "L8", "last", "recent"):
                    if lk not in z:
                        continue
                    pred = z[lk].astype(np.float64)
                    per_row = np.mean(np.abs(pred - y), axis=tuple(range(1, y.ndim)))
                    g_means = np.array([float(np.mean(per_row[groups == g])) for g in uniq_g], dtype=np.float64)
                    s_g = np.sort(g_means)
                    arm_b[lk] = {
                        "group_mean_mae": float(np.mean(g_means)),
                        "group_median_mae": float(np.median(g_means)),
                        "group_trimmed_10_mae": float(np.mean(s_g[: max(1, int(0.9 * len(s_g)))])),
                        "leave_worst_1_group_mae": float(np.mean(s_g[:-1])) if len(s_g) > 1 else float("nan"),
                        "worst_1_group_share": float(s_g[-1] / max(float(np.sum(g_means)), 1e-30)),
                    }
                results["boom_audit"][f"{tag}/{dname}"] = arm_b
    _atomic_write_json(out_dir / "diag_p0.json", results)
    print(f"[diag:p0] wrote {out_dir / 'diag_p0.json'}", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["ecg", "text", "vision", "p0"], required=True)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ptbxl-dir", type=Path, default=None)
    parser.add_argument("--text-dataset", type=Path, default=None)
    parser.add_argument("--vision-cache-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.suite == "ecg":
        assert args.ptbxl_dir is not None, "--ptbxl-dir required for ecg"
        run_ecg_diagnostics(shared_root=args.shared_root, ptbxl_dir=args.ptbxl_dir, out_dir=args.out_dir, device=device)
    elif args.suite == "text":
        assert args.text_dataset is not None, "--text-dataset required for text"
        run_text_diagnostics(
            shared_root=args.shared_root, text_dataset_dir=args.text_dataset, out_dir=args.out_dir, device=device
        )
    elif args.suite == "vision":
        assert args.vision_cache_dir is not None, "--vision-cache-dir required for vision"
        run_vision_diagnostics(
            shared_root=args.shared_root, cache_dir=args.vision_cache_dir, out_dir=args.out_dir, device=device
        )
    elif args.suite == "p0":
        run_p0_diagnostics(shared_root=args.shared_root, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
