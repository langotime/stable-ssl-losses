"""Zero-PyTorch CPU unimodal alignment proxy library & correlation suite.

All operations run in strict float64 NumPy / SciPy (zero PyTorch, zero pandas) on
published SHA-256-verified embedding banks. Preprocessing transforms are always fit
exclusively on unimodal ``fit`` views (zero labels, zero cross-modal pairs).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from scipy.stats import kendalltau, spearmanr

from benchmarks.analysis.task_vs_modality import (
    NORM_FLOOR,
    TIE_TOL,
    l2_normalize_rows,
)

# Exact published grids & tie-breaking order from benchmarks/text/paired.py
PUBLISHED_ORIG_RIDGE_ALPHA_GRID: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)
PUBLISHED_EXT_RIDGE_ALPHA_GRID: tuple[float, ...] = (
    0.1,
    1.0,
    10.0,
    100.0,
    1000.0,
    0.01,
    0.001,
    0.0001,
    0.00001,
    0.000001,
)
ORIG_RIDGE_ALPHA_GRID = PUBLISHED_ORIG_RIDGE_ALPHA_GRID

PreprocessingMode = Literal["raw", "centered", "tikhonov_zca", "cw_whiten"]


def _validate_chunk_size(chunk_size: int) -> int:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer)):
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    c = int(chunk_size)
    if c < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}")
    return c


def _validate_views(views: np.ndarray, name: str = "views") -> np.ndarray:
    arr = np.asarray(views, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"{name} must have shape (V, N, D), got {arr.shape}")
    v, n, d = arr.shape
    if v < 2 or n < 2 or d < 1:
        raise ValueError(f"{name} requires V>=2, N>=2, D>=1, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


# ---------------------------------------------------------------------------
# Strictly fit-only unimodal preprocessing transforms (float64)
# ---------------------------------------------------------------------------


def fit_tikhonov_zca(
    x_fit: np.ndarray, *, eta: float = 0.7
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit ``(Sigma + eta * mu * I)^{-1/2}`` in float64 (matching platonic-labeler cross_modal.py)."""
    eta_val = float(eta)
    if not np.isfinite(eta_val) or eta_val <= 0.0:
        raise ValueError(f"Expected finite eta > 0, got {eta!r}")
    x = np.asarray(x_fit, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D x_fit with N>=2, got {x.shape}")
    n, d = x.shape
    mu = x.mean(axis=0, dtype=np.float64)
    xc = x - mu[None, :]
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    c_all = (s * s) / float(n)
    tr_c = float(np.sum(c_all))
    mu_target = max(tr_c / float(d), 1e-30)
    damp = max(eta_val * mu_target, 1e-30)
    inv_sqrt = 1.0 / np.sqrt(c_all + damp)
    k = len(c_all)
    vk = vt[:k].T
    if k == d:
        w = (vk * inv_sqrt[None, :]) @ vk.T
    else:
        base = 1.0 / math.sqrt(damp)
        delta = inv_sqrt - base
        w = base * np.eye(d, dtype=np.float64) + (vk * delta[None, :]) @ vk.T
    return mu, w, mu_target


def fit_multiview_cw_whitener(
    views_fit: np.ndarray, *, eps_rel: float = 1e-3
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit object-clustered Ledoit-Wolf shrunk within-view whitener ``C_w^{-1/2}`` for ``V >= 2``.

    Reduces identically to ``task_vs_modality.fit_cw_whitener`` when ``V == 2``.
    """
    arr = _validate_views(views_fit, "views_fit")
    v, n, d = arr.shape
    mean = arr.mean(axis=(0, 1), dtype=np.float64)
    obj_means = arr.mean(axis=0, keepdims=True)  # (1, N, D)
    resid = arr - obj_means  # (V, N, D)

    # Pooled unbiased within-object scatter: SW = (1 / (N * (V - 1))) sum_{v,i} r_{v,i} r_{v,i}^T
    resid_flat = resid.reshape(v * n, d)
    cw = (resid_flat.T @ resid_flat) / float(n * (v - 1))
    mu = float(np.trace(cw) / d)
    if mu <= 1e-15:
        return mean, np.eye(d, dtype=np.float64), 1.0, mu

    # Per-object scatter Frobenius norm squared: ||W_i||_F^2 = ||R_i R_i^T||_F^2 / (V-1)^2
    # where R_i has shape (V, D) -> compute via (N, V, V) small Gram matrices (O(N V^2 D))
    r_nv = np.transpose(resid, (1, 0, 2))  # (N, V, D)
    gram_v = np.matmul(r_nv, np.transpose(r_nv, (0, 2, 1)))  # (N, V, V)
    wi_frob_sq = np.sum(gram_v * gram_v, axis=(1, 2)) / float((v - 1) ** 2)
    cw_frob_sq = float(np.sum(cw * cw))
    pi_hat = max(float(np.mean(wi_frob_sq) - cw_frob_sq) / max(n - 1, 1), 0.0)
    delta_sq = max(cw_frob_sq - float(d) * mu * mu, 1e-12)
    alpha = float(np.clip(pi_hat / delta_sq, 0.0, 1.0))

    cw_shrunk = (1.0 - alpha) * cw + alpha * mu * np.eye(d, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cw_shrunk)
    floor = max(mu * eps_rel, 1e-8)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, floor))
    whitener = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    return mean, whitener, alpha, mu


def apply_unimodal_preprocessing(
    eval_views: np.ndarray,
    *,
    preprocessing: PreprocessingMode = "centered",
    fit_views: np.ndarray | None = None,
    zca_eta: float = 0.7,
    cw_eps_rel: float = 1e-3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply strictly fit-only unimodal preprocessing to ``eval_views`` of shape ``(V, N, D)``."""
    ev = _validate_views(eval_views, "eval_views")
    if preprocessing == "raw":
        if fit_views is not None:
            fv = _validate_views(fit_views, "fit_views")
            if fv.shape[2] != ev.shape[2]:
                raise ValueError(
                    f"Dimension mismatch between fit_views {fv.shape} and eval_views {ev.shape}"
                )
        return ev.copy(), {"preprocessing": "raw"}
    if fit_views is None:
        raise ValueError(
            f"preprocessing={preprocessing!r} requires explicit fit_views to avoid transductive fitting"
        )
    fv = _validate_views(fit_views, "fit_views")
    if fv.shape[2] != ev.shape[2]:
        raise ValueError(f"Dimension mismatch between fit_views {fv.shape} and eval_views {ev.shape}")

    v_f, n_f, d = fv.shape
    meta: dict[str, Any] = {"preprocessing": preprocessing, "fit_n": n_f, "fit_v": v_f}
    if preprocessing == "centered":
        mu = fv.mean(axis=(0, 1), dtype=np.float64)
        return ev - mu[None, None, :], meta
    if preprocessing == "tikhonov_zca":
        mu, w, mu_tr = fit_tikhonov_zca(fv.reshape(v_f * n_f, d), eta=zca_eta)
        meta["zca_eta"] = float(zca_eta)
        meta["zca_mu"] = float(mu_tr)
        return np.matmul(ev - mu[None, None, :], w), meta
    if preprocessing == "cw_whiten":
        mu, w, alpha, mu_w = fit_multiview_cw_whitener(fv, eps_rel=cw_eps_rel)
        meta["cw_alpha_lw"] = float(alpha)
        meta["cw_mu_w"] = float(mu_w)
        meta["cw_eps_rel"] = float(cw_eps_rel)
        return np.matmul(ev - mu[None, None, :], w), meta
    raise ValueError(f"Unknown preprocessing mode: {preprocessing!r}")


# ---------------------------------------------------------------------------
# Unimodal alignment & quality proxies (chunked float64)
# ---------------------------------------------------------------------------


def _normalize_views_spherical(views: np.ndarray) -> tuple[np.ndarray, float]:
    """L2-normalize every row in (V, N, D); returns (unit_views, zero_row_frac)."""
    v, n, d = views.shape
    flat = views.reshape(v * n, d)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    valid = norms[:, 0] > NORM_FLOOR
    zero_frac = float(1.0 - np.mean(valid))
    out = np.zeros_like(flat)
    out[valid] = flat[valid] / norms[valid]
    return out.reshape(v, n, d), zero_frac


def unimodal_infonce_proxy(
    views: np.ndarray,
    *,
    tau: float = 0.1,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Chunked exact multi-positive InfoNCE (float64) on L2-normalized ``(V, N, D)`` views.

    Returns ``loss`` (lower is better), ``excess_loss = loss - log(V - 1)``,
    ``gain_over_uniform = log(V * N - 1) - loss`` (higher is better), and ``zero_row_frac``.
    """
    arr = _validate_views(views)
    tau_val = float(tau)
    if not np.isfinite(tau_val) or tau_val <= 0.0:
        raise ValueError(f"tau must be finite and > 0, got {tau!r}")
    csize = _validate_chunk_size(chunk_size)
    v, n, d = arr.shape
    u_views, zero_frac = _normalize_views_spherical(arr)
    if zero_frac > 0.5:
        return {
            "loss": float("nan"),
            "excess_loss": float("nan"),
            "gain_over_uniform": float("nan"),
            "zero_row_frac": zero_frac,
            "is_degenerate": True,
            "tau": tau_val,
            "n_samples": n,
            "n_views": v,
            "dim": d,
        }

    total = v * n
    u_flat = u_views.reshape(total, d)
    inv_tau = 1.0 / tau_val
    row_losses = np.empty(total, dtype=np.float64)

    for start in range(0, total, csize):
        end = min(start + csize, total)
        logits = (u_flat[start:end] @ u_flat.T) * inv_tau  # (C, V*N)
        rows = np.arange(start, end)
        logits[np.arange(end - start), rows] = -np.inf
        row_max = np.max(logits, axis=1, keepdims=True)
        lse = row_max[:, 0] + np.log(np.sum(np.exp(logits - row_max), axis=1))

        # Mean positive logit across the (V - 1) other views of the same object index b = row % n
        b_idx = rows % n
        v_idx = rows // n
        pos_sum = np.zeros(end - start, dtype=np.float64)
        for v_other in range(v):
            col_idx = v_other * n + b_idx
            mask = v_idx != v_other
            pos_sum[mask] += logits[np.arange(end - start)[mask], col_idx[mask]]
        row_losses[start:end] = lse - pos_sum / float(v - 1)

    loss = float(np.mean(row_losses))
    uniform_ref = math.log(float(total - 1))
    floor_ref = math.log(float(v - 1))
    return {
        "loss": loss,
        "excess_loss": loss - floor_ref,
        "gain_over_uniform": uniform_ref - loss,
        "zero_row_frac": zero_frac,
        "is_degenerate": not math.isfinite(loss),
        "tau": tau_val,
        "n_samples": n,
        "n_views": v,
        "dim": d,
    }


def unimodal_mmse_lw_proxy(
    views: np.ndarray,
    *,
    chol_floor_rel: float = 1e-12,
    chol_floor_abs: float = 1e-30,
    max_chol_retries: int = 8,
) -> dict[str, Any]:
    """Object-clustered Ledoit-Wolf Pillai trace ``tr((S_W_shrunk + S_B)^{-1} S_W_shrunk) / D``.

    Matches ``losses.covariance_snr.MMSELWLoss`` scale-relative shrinkage tolerance and
    Cholesky jitter schedule in float64 (no L2 normalization).
    Lower is better (signal-to-total-variance ratio ``1 - mmse_lw`` is higher is better).
    """
    arr = _validate_views(views)
    v, n, d = arr.shape
    obj_means = arr.mean(axis=0)  # (N, D)
    mc = obj_means - obj_means.mean(axis=0, keepdims=True)
    sb = (mc.T @ mc) / float(n)

    resid = arr - obj_means[None, :, :]  # (V, N, D)
    resid_flat = resid.reshape(v * n, d)
    sw = (resid_flat.T @ resid_flat) / float(n * (v - 1))
    mu_w = float(np.trace(sw) / d)
    mu_b = float(np.trace(sb) / d)
    if mu_w <= chol_floor_abs and mu_b <= chol_floor_abs:
        return {
            "mmse_lw": float("nan"),
            "pillai_signal": float("nan"),
            "alpha_lw": float("nan"),
            "mu_w": mu_w,
            "is_degenerate": True,
            "n_samples": n,
            "n_views": v,
            "dim": d,
        }

    r_nv = np.transpose(resid, (1, 0, 2))
    gram_v = np.matmul(r_nv, np.transpose(r_nv, (0, 2, 1)))
    wi_frob_sq = np.sum(gram_v * gram_v, axis=(1, 2)) / float((v - 1) ** 2)
    sw_frob_sq = float(np.sum(sw * sw))
    pi_hat = max(float(np.mean(wi_frob_sq) - sw_frob_sq) / max(n - 1, 1), 0.0)
    delta_sq = max(sw_frob_sq - float(d) * mu_w * mu_w, 0.0)
    delta_tol = max(1e-24 * float(d) * mu_w * mu_w, 1e-60)
    if delta_sq <= delta_tol or mu_w <= chol_floor_abs:
        alpha = 1.0
    else:
        alpha = float(np.clip(pi_hat / max(delta_sq, 1e-60), 0.0, 1.0))

    eye_d = np.eye(d, dtype=np.float64)
    sw_base = (1.0 - alpha) * sw + (alpha * mu_w) * eye_d
    eps_scale = max(mu_w, chol_floor_abs)
    mmse = float("nan")
    for retry in range(max_chol_retries + 1):
        jitter = (chol_floor_rel * (10.0**retry)) * eps_scale
        sw_j = sw_base + jitter * eye_d
        st_j = sw_j + sb
        try:
            chol = np.linalg.cholesky(st_j)
            # tr(S_T^{-1} S_W) = tr(L^{-1} S_W L^{-T}) via triangular solves
            y = np.linalg.solve(chol, sw_j)
            sol = np.linalg.solve(chol.T, y)
            mmse = float(np.trace(sol) / d)
            break
        except np.linalg.LinAlgError:
            continue
    return {
        "mmse_lw": mmse,
        "pillai_signal": 1.0 - mmse if math.isfinite(mmse) else float("nan"),
        "alpha_lw": alpha,
        "mu_w": mu_w,
        "is_degenerate": not math.isfinite(mmse),
        "n_samples": n,
        "n_views": v,
        "dim": d,
    }


def unimodal_ccpr_proxy(
    views: np.ndarray,
    *,
    p: float = 0.5,
    floor: Literal["exact_b1", "inv_d"] = "exact_b1",
) -> dict[str, Any]:
    """Coherence-Coupled Participation Ratio (CC-PR) on L2-normalized ``(V, N, D)`` views.

    Returns ``NaN`` and ``is_degenerate=True`` when embeddings collapse to zero norm.
    """
    arr = _validate_views(views)
    p_val = float(p)
    if not np.isfinite(p_val) or p_val < 0.0:
        raise ValueError(f"p must be finite and >= 0, got {p!r}")
    if floor not in ("exact_b1", "inv_d"):
        raise ValueError(f"floor must be 'exact_b1' or 'inv_d', got {floor!r}")
    v, n, d = arr.shape
    u, zero_frac = _normalize_views_spherical(arr)
    if zero_frac > 0.5:
        return {
            "ccpr": float("nan"),
            "i_inv": float("nan"),
            "m2_mean": float("nan"),
            "zero_row_frac": zero_frac,
            "is_degenerate": True,
            "n_samples": n,
            "n_views": v,
            "dim": d,
        }

    # Exact all-ordered-pairs coherence (1 + mean_{v != v'} <u_v, u_{v'}>) / 2
    sum_views = np.sum(u, axis=0)  # (N, D)
    sq_sum = float(np.sum(sum_views * sum_views))
    self_sum = float(np.sum(u * u))
    mean_pos_cos = (sq_sum - self_sum) / float(n * v * (v - 1))
    i_inv = 0.5 * (1.0 + mean_pos_cos)

    # Exact feature-space M_2 = (||U^T U||_F^2 - sum ||u_i||^4) / (N (N - 1)) -> O(N D^2)
    f_val = (1.0 / float(n - 1)) if floor == "exact_b1" else (1.0 / float(d))
    m2_list = []
    log_m2_list = []
    for vi in range(v):
        uv = u[vi]
        cov = uv.T @ uv
        row_sq = np.sum(uv * uv, axis=1)
        m2_v = max(float(np.sum(cov * cov) - np.sum(row_sq * row_sq)) / float(n * (n - 1)), 0.0)
        m2_list.append(m2_v)
        log_m2_list.append(math.log(max(m2_v + f_val, 1e-12)))
    ccpr = float(-math.log(max(i_inv, 1e-6)) + p_val * float(np.mean(log_m2_list)))
    return {
        "ccpr": ccpr,
        "i_inv": float(i_inv),
        "m2_mean": float(np.mean(m2_list)),
        "zero_row_frac": zero_frac,
        "is_degenerate": not math.isfinite(ccpr),
        "n_samples": n,
        "n_views": v,
        "dim": d,
    }


def unimodal_aug_gap_proxy(
    views: np.ndarray,
    *,
    omega: float = 1.0,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Chunked chordal RBF augmentation gap ``Delta_X = A_hat - S_hat``, scale ``sigma_X``,
    and normalized ratio ``Delta_X / sigma_X`` (= ``chi * cos(theta_X)`` in Mashiah et al.).

    Uses shifted kernel ``g_ij = expm1(-0.5 * omega * ||u_i - u_j||^2)`` (equals ``k_ij - 1``)
    and a two-pass chunked accumulation of ``doubleCenter(g)`` to prevent catastrophic
    cancellation even at tiny ``omega``, preserving ``sigma_X <= (1 - exp(-2 * omega)) / 2``.
    """
    arr = _validate_views(views)
    om = float(omega)
    if not np.isfinite(om) or om <= 0.0:
        raise ValueError(f"omega must be finite and > 0, got {omega!r}")
    csize = _validate_chunk_size(chunk_size)
    v, n, d = arr.shape
    u, zero_frac = _normalize_views_spherical(arr)
    ceiling = -0.5 * math.expm1(-2.0 * om)

    # Positive-pair shifted chordal RBF average: g_pos = expm1(-0.5 * om * ||u_v - u_v'||^2)
    g_pos_vals = []
    for v1 in range(v):
        for v2 in range(v1 + 1, v):
            diff_sq = np.sum((u[v1] - u[v2]) ** 2, axis=1)
            g_pos_vals.append(float(np.mean(np.expm1(-0.5 * om * diff_sq))))
    g_pos_mean = float(np.mean(g_pos_vals))
    a_hat = 1.0 + g_pos_mean

    # Two-pass chunked double-centering on g_ij = k_ij - 1 (exact & cancellation-free)
    g_indep_means = []
    sigmas = []
    for vi in range(v):
        uv = u[vi]
        sq_norms = np.sum(uv * uv, axis=1)
        row_means = np.empty(n, dtype=np.float64)
        for start in range(0, n, csize):
            end = min(start + csize, n)
            dist_sq = np.maximum(
                sq_norms[start:end, None] + sq_norms[None, :] - 2.0 * (uv[start:end] @ uv.T),
                0.0,
            )
            g_blk = np.expm1(-0.5 * om * dist_sq)
            row_means[start:end] = np.mean(g_blk, axis=1)
        g_bar = float(np.mean(row_means))
        g_indep_means.append(g_bar)

        frob_kc_sq = 0.0
        for start in range(0, n, csize):
            end = min(start + csize, n)
            dist_sq = np.maximum(
                sq_norms[start:end, None] + sq_norms[None, :] - 2.0 * (uv[start:end] @ uv.T),
                0.0,
            )
            g_blk = np.expm1(-0.5 * om * dist_sq)
            gc_blk = g_blk - row_means[start:end, None] - row_means[None, :] + g_bar
            frob_kc_sq += float(np.sum(gc_blk * gc_blk))
        sigmas.append(math.sqrt(max(frob_kc_sq, 0.0)) / float(n))

    g_indep_mean = float(np.mean(g_indep_means))
    s_hat = 1.0 + g_indep_mean
    sigma_x = float(np.mean(sigmas))
    delta_x = g_pos_mean - g_indep_mean
    is_deg = sigma_x <= max(1e-12 * ceiling, 1e-30) or zero_frac > 0.5
    ratio = float("nan") if is_deg else float(delta_x / sigma_x)
    return {
        "aug_gap_ratio": ratio,
        "delta_x": delta_x,
        "a_hat": a_hat,
        "s_hat": s_hat,
        "sigma_x": sigma_x,
        "sigma_x_ceiling": ceiling,
        "zero_row_frac": zero_frac,
        "is_degenerate": is_deg,
        "omega": om,
        "n_samples": n,
        "n_views": v,
        "dim": d,
    }


def unimodal_trivial_baselines(views: np.ndarray) -> dict[str, float]:
    """Simple zero-pair baselines: RankMe (singular values, matching runtime.py), centered RankMe,
    centered Participation Ratio (PR_c), and raw positive cosine.
    """
    arr = _validate_views(views)
    v, n, d = arr.shape
    x0 = arr[0]

    # Exact RankMe on raw singular values (matches benchmarks/common/runtime.py:compute_rankme_and_pr)
    s_raw = np.linalg.svd(x0, full_matrices=False, compute_uv=False)
    s_sum = float(np.sum(s_raw))
    if s_sum <= 1e-12:
        rankme = float("nan")
    else:
        p_raw = s_raw / s_sum
        p_raw = p_raw[p_raw > 1e-12]
        rankme = float(math.exp(-float(np.sum(p_raw * np.log(p_raw)))))

    xc = x0 - x0.mean(axis=0, keepdims=True)
    sc = np.linalg.svd(xc, full_matrices=False, compute_uv=False)
    sc_sum = float(np.sum(sc))
    if sc_sum <= 1e-12:
        rankme_cent = float("nan")
    else:
        pc = sc / sc_sum
        pc = pc[pc > 1e-12]
        rankme_cent = float(math.exp(-float(np.sum(pc * np.log(pc)))))

    eig = sc * sc
    e_sum = float(np.sum(eig))
    e_sq = float(np.sum(eig * eig))
    pr = float((e_sum * e_sum) / e_sq) if e_sq > 1e-24 else float("nan")

    u, _ = _normalize_views_spherical(arr)
    sum_u = np.sum(u, axis=0)
    pos_cos = float((np.sum(sum_u * sum_u) - np.sum(u * u)) / float(n * v * (v - 1)))
    return {
        "rankme": rankme,
        "rankme_cent": rankme_cent,
        "pr": pr,
        "pos_cos_mean": pos_cos,
    }


# ---------------------------------------------------------------------------
# Cross-modal alignment targets (Ridge R@10, mkNN, CKA-RBF, unbiased linear CKA)
# ---------------------------------------------------------------------------


def _apply_csls(sim: np.ndarray, k: int = 10) -> np.ndarray:
    n_q, n_t = sim.shape
    kt = min(max(int(k), 1), n_t)
    kq = min(max(int(k), 1), n_q)
    rt = np.mean(np.partition(sim, n_t - kt, axis=1)[:, -kt:], axis=1) if kt < n_t else sim.mean(1)
    rq = np.mean(np.partition(sim, n_q - kq, axis=0)[-kq:, :], axis=0) if kq < n_q else sim.mean(0)
    return 2.0 * sim - rt[:, None] - rq[None, :]


def _exact_diag_r_at_k(sim: np.ndarray, k: int = 10, tie_tol: float = TIE_TOL) -> np.ndarray:
    """Exact tie-aware per-query Recall@k for 1-to-1 diagonal matching."""
    n = sim.shape[0]
    diag = np.diag(sim)[:, None]
    n_gt = np.sum(sim > diag + tie_tol, axis=1)
    n_eq = np.sum(np.abs(sim - diag) <= tie_tol, axis=1)  # includes self (>= 1)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        g = int(n_gt[i])
        t = int(n_eq[i])
        if g >= k:
            out[i] = 0.0
        elif g + t <= k:
            out[i] = 1.0
        else:
            out[i] = float(k - g) / float(t)
    return out


def fit_eval_ridge_retrieval(
    x_fit: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    y_fit: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    *,
    alpha_grid: tuple[float, ...] = PUBLISHED_ORIG_RIDGE_ALPHA_GRID,
    scopes_test: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact published Ridge retrieval scorer matching ``benchmarks/text/paired.py``.

    L2-normalizes input and target rows, fits ``Ridge(alpha, fit_intercept=True)`` on ``fit``
    (via single SVD of centered L2-normalized inputs, adding back the intercept), selects ``alpha``
    on ``val`` via CSLS-10 tie-averaged Recall@10 (earlier grid entry wins exact ties), and
    evaluates predictions (with intercept) against L2-normalized ``test`` targets.
    """
    xf = l2_normalize_rows(np.asarray(x_fit, dtype=np.float64))
    xv = l2_normalize_rows(np.asarray(x_val, dtype=np.float64))
    xt = l2_normalize_rows(np.asarray(x_test, dtype=np.float64))
    yf = l2_normalize_rows(np.asarray(y_fit, dtype=np.float64))
    yv = l2_normalize_rows(np.asarray(y_val, dtype=np.float64))
    yt = l2_normalize_rows(np.asarray(y_test, dtype=np.float64))

    mu_x = xf.mean(axis=0, keepdims=True)
    mu_y = yf.mean(axis=0, keepdims=True)
    xf_c = xf - mu_x
    yf_c = yf - mu_y

    # Single SVD solves Ridge(fit_intercept=True) for all alphas identically to Cholesky Ridge
    u, s, vt = np.linalg.svd(xf_c, full_matrices=False)
    uty = u.T @ yf_c

    best_alpha = float(alpha_grid[0])
    best_val = -1.0
    best_w = None
    best_b = None
    for alpha in alpha_grid:
        filt = s / (s * s + float(alpha))
        w = (vt.T * filt[None, :]) @ uty
        b = mu_y - mu_x @ w
        pred_v = l2_normalize_rows(xv @ w + b)
        sim_v = _apply_csls(pred_v @ yv.T, k=10)
        score_v = float(np.mean(_exact_diag_r_at_k(sim_v, k=10, tie_tol=0.0)))
        if score_v > best_val:
            best_val = score_v
            best_alpha = float(alpha)
            best_w = w
            best_b = b

    assert best_w is not None and best_b is not None
    pred_t = l2_normalize_rows(xt @ best_w + best_b)
    sim_t = _apply_csls(pred_t @ yt.T, k=10)
    per_q = _exact_diag_r_at_k(sim_t, k=10, tie_tol=0.0)
    res: dict[str, Any] = {
        "r10_all": float(np.mean(per_q)),
        "val_r10": best_val,
        "best_alpha": best_alpha,
        "per_query_r10": per_q,
    }
    if scopes_test is not None:
        fam_mask = scopes_test == "familiar"
        nov_mask = scopes_test == "novel"
        res["r10_fam"] = float(np.mean(per_q[fam_mask])) if np.any(fam_mask) else float("nan")
        res["r10_nov"] = float(np.mean(per_q[nov_mask])) if np.any(nov_mask) else float("nan")
    return res


def mutual_knn_with_tie_diag(
    x: np.ndarray, y: np.ndarray, *, k: int = 50, tie_tol: float = TIE_TOL
) -> tuple[float, float]:
    """Compute mutual k-NN overlap (chance k/(N-1)) plus fraction of tied k-th boundaries."""
    xn = l2_normalize_rows(x)
    yn = l2_normalize_rows(y)
    n = len(xn)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be an integer, got {k!r}")
    k_val = int(k)
    if k_val < 1 or k_val >= n:
        raise ValueError(f"k must satisfy 1 <= k < N ({n}), got k={k_val}")
    if float(np.max(np.std(xn, axis=0))) < 1e-10 or float(np.max(np.std(yn, axis=0))) < 1e-10:
        return float("nan"), 1.0
    sx = xn @ xn.T
    sy = yn @ yn.T
    np.fill_diagonal(sx, -np.inf)
    np.fill_diagonal(sy, -np.inf)
    ord_x = np.argsort(-sx, axis=1, kind="mergesort")
    ord_y = np.argsort(-sy, axis=1, kind="mergesort")
    sx_s = np.take_along_axis(sx, ord_x, axis=1)
    sy_s = np.take_along_axis(sy, ord_y, axis=1)
    ties = (
        np.mean((sx_s[:, k_val - 1] - sx_s[:, k_val]) <= tie_tol)
        + np.mean((sy_s[:, k_val - 1] - sy_s[:, k_val]) <= tie_tol)
    ) * 0.5
    nx = ord_x[:, :k_val]
    ny = ord_y[:, :k_val]
    ov = sum(len(set(nx[i].tolist()).intersection(ny[i].tolist())) / k_val for i in range(n)) / n
    return float(ov), float(ties)


def cka_rbf_fixed_omega(x: np.ndarray, y: np.ndarray, *, omega: float = 1.0) -> float:
    """Biased V-stat chordal RBF CKA at fixed bandwidth ``omega`` (matching Proxies.lean)."""
    xn = l2_normalize_rows(x)
    yn = l2_normalize_rows(y)
    dx = np.maximum(
        np.sum(xn * xn, axis=1, keepdims=True) + np.sum(xn * xn, axis=1)[None, :] - 2.0 * (xn @ xn.T),
        0.0,
    )
    dy = np.maximum(
        np.sum(yn * yn, axis=1, keepdims=True) + np.sum(yn * yn, axis=1)[None, :] - 2.0 * (yn @ yn.T),
        0.0,
    )
    kx = np.exp(-0.5 * omega * dx)
    ky = np.exp(-0.5 * omega * dy)
    kcx = kx - kx.mean(axis=1, keepdims=True) - kx.mean(axis=0, keepdims=True) + kx.mean()
    kcy = ky - ky.mean(axis=1, keepdims=True) - ky.mean(axis=0, keepdims=True) + ky.mean()
    denom = math.sqrt(max(float(np.sum(kcx * kcx)) * float(np.sum(kcy * kcy)), 0.0))
    if denom <= 1e-18:
        return float("nan")
    return float(np.clip(float(np.sum(kcx * kcy)) / denom, -1.0, 1.0))


def unbiased_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Song et al. (2012) unbiased linear CKA with zeroed diagonals."""
    xn = l2_normalize_rows(x)
    yn = l2_normalize_rows(y)
    n = len(xn)
    if n < 4 or float(np.max(np.std(xn, axis=0))) < 1e-10 or float(np.max(np.std(yn, axis=0))) < 1e-10:
        return float("nan")
    gx = xn @ xn.T
    gy = yn @ yn.T
    np.fill_diagonal(gx, 0.0)
    np.fill_diagonal(gy, 0.0)

    def _hsic(a: np.ndarray, b: np.ndarray) -> float:
        t1 = float(np.sum(a * b))
        t2 = (float(np.sum(a)) * float(np.sum(b))) / float((n - 1) * (n - 2))
        t3 = (2.0 / float(n - 2)) * float(np.sum(np.sum(a, axis=1) * np.sum(b, axis=1)))
        return (t1 + t2 - t3) / float(n * (n - 3))

    hxy = _hsic(gx, gy)
    hxx = _hsic(gx, gx)
    hyy = _hsic(gy, gy)
    denom = math.sqrt(max(hxx, 0.0) * max(hyy, 0.0))
    if denom <= 1e-12:
        return float("nan")
    return float(np.clip(hxy / denom, -1.0, 1.0))


# ---------------------------------------------------------------------------
# Arm-level rank correlation & uncertainty helpers
# ---------------------------------------------------------------------------


def _snap_ties(vals: np.ndarray, tol: float = TIE_TOL) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64).copy()
    order = np.argsort(arr)
    for i in range(1, len(order)):
        if abs(arr[order[i]] - arr[order[i - 1]]) <= tol:
            arr[order[i]] = arr[order[i - 1]]
    return arr


def rank_agreement_stats(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    bootstrap_min_n: int = 10,
) -> dict[str, Any]:
    """Compute Spearman rho, Kendall tau_b, exact C/D/T, LOO [min, max], and arm-level bootstrap CI."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[valid], yv[valid]
    n = len(xv)
    if n < 3 or np.all(xv == xv[0]) or np.all(yv == yv[0]):
        return {
            "n": n,
            "spearman": float("nan"),
            "kendall": float("nan"),
            "concordant": 0,
            "discordant": 0,
            "tied": 0,
            "loo_min": float("nan"),
            "loo_max": float("nan"),
            "boot_ci_lo": float("nan"),
            "boot_ci_hi": float("nan"),
            "boot_degenerate_frac": float("nan"),
        }

    xs = _snap_ties(xv)
    ys = _snap_ties(yv)
    rho = float(spearmanr(xs, ys).statistic)
    tau_b = float(kendalltau(xs, ys).statistic)

    c = d = t = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0.0 or dy == 0.0:
                t += 1
            elif dx * dy > 0.0:
                c += 1
            else:
                d += 1

    loo = []
    if n >= 4:
        for i in range(n):
            xm = np.delete(xs, i)
            ym = np.delete(ys, i)
            if not (np.all(xm == xm[0]) or np.all(ym == ym[0])):
                loo.append(float(spearmanr(xm, ym).statistic))
    loo_min = float(min(loo)) if loo else float("nan")
    loo_max = float(max(loo)) if loo else float("nan")

    ci_lo = ci_hi = deg_frac = float("nan")
    if n >= bootstrap_min_n and n_boot > 0:
        rng = np.random.default_rng(seed)
        boots = []
        deg = 0
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            xb, yb = xs[idx], ys[idx]
            if np.all(xb == xb[0]) or np.all(yb == yb[0]):
                deg += 1
                continue
            r = float(spearmanr(xb, yb).statistic)
            if math.isfinite(r):
                boots.append(r)
            else:
                deg += 1
        deg_frac = deg / float(n_boot)
        if boots:
            ci_lo = float(np.percentile(boots, 2.5))
            ci_hi = float(np.percentile(boots, 97.5))

    return {
        "n": n,
        "spearman": rho,
        "kendall": tau_b,
        "concordant": c,
        "discordant": d,
        "tied": t,
        "loo_min": loo_min,
        "loo_max": loo_max,
        "boot_ci_lo": ci_lo,
        "boot_ci_hi": ci_hi,
        "boot_degenerate_frac": deg_frac,
    }


__all__ = [
    "ORIG_RIDGE_ALPHA_GRID",
    "PUBLISHED_EXT_RIDGE_ALPHA_GRID",
    "PUBLISHED_ORIG_RIDGE_ALPHA_GRID",
    "PreprocessingMode",
    "apply_unimodal_preprocessing",
    "cka_rbf_fixed_omega",
    "fit_eval_ridge_retrieval",
    "fit_multiview_cw_whitener",
    "fit_tikhonov_zca",
    "mutual_knn_with_tie_diag",
    "rank_agreement_stats",
    "unbiased_linear_cka",
    "unimodal_aug_gap_proxy",
    "unimodal_ccpr_proxy",
    "unimodal_infonce_proxy",
    "unimodal_mmse_lw_proxy",
    "unimodal_trivial_baselines",
]
