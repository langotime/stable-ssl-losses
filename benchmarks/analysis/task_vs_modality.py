"""Zero-PyTorch CPU analysis comparing SSL loss rankings across task type and modality.

All operations run strictly in NumPy / SciPy / scikit-learn (zero PyTorch, zero pandas,
zero pyarrow) on already-published, SHA-256-verified Hugging Face fp32 embedding banks.
"""

from __future__ import annotations

import inspect
import warnings
from collections import Counter
from typing import Any

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedShuffleSplit

FACTOR_AXES: tuple[str, ...] = (
    "trend",
    "oscillation",
    "event",
    "volatility",
    "background",
)

DEFAULT_C_GRID: tuple[float, ...] = (
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
    1e2,
    1e3,
    1e4,
    1e5,
)

DEFAULT_RIDGE_ALPHA_GRID: tuple[float, ...] = (
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
    1e2,
    1e3,
    1e4,
    1e5,
    1e6,
)

STD_FLOOR: float = 1e-7
NORM_FLOOR: float = 1e-12
TIE_TOL: float = 1e-12


# ---------------------------------------------------------------------------
# Feature normalization & readout transforms (strictly fit-only, float64)
# ---------------------------------------------------------------------------


def l2_normalize_rows(x: np.ndarray, *, eps: float = NORM_FLOOR) -> np.ndarray:
    """L2-normalize rows in float64; zero-norm rows stay exact zeros."""
    x64 = np.asarray(x, dtype=np.float64)
    if x64.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {x64.shape}")
    if not np.isfinite(x64).all():
        raise ValueError("Non-finite values in feature matrix")
    norms = np.linalg.norm(x64, axis=1, keepdims=True)
    out = np.zeros_like(x64)
    valid = (norms[:, 0] > eps)
    out[valid] = x64[valid] / norms[valid]
    return out


def fit_standard_scaler(
    x_fit: np.ndarray, *, std_floor: float = STD_FLOOR
) -> tuple[np.ndarray, np.ndarray]:
    """Fit float64 StandardScaler with an explicit zero-variance floor."""
    x64 = np.asarray(x_fit, dtype=np.float64)
    if x64.ndim != 2 or x64.shape[0] < 2:
        raise ValueError(f"Expected 2D array with >=2 rows, got shape {x64.shape}")
    mean = x64.mean(axis=0, dtype=np.float64)
    var = np.mean((x64 - mean[None, :]) ** 2, axis=0, dtype=np.float64)
    std = np.sqrt(np.maximum(var, 0.0))
    scale = np.where(std >= std_floor, std, 1.0)
    return mean, scale


def transform_standard_scaler(
    x: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """Apply a pre-fitted float64 StandardScaler."""
    return (np.asarray(x, dtype=np.float64) - mean[None, :]) / scale[None, :]


def fit_cw_whitener(
    h1_fit: np.ndarray,
    h2_fit: np.ndarray,
    *,
    center_mean: np.ndarray | None = None,
    eps_rel: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit Ledoit-Wolf shrunk 2-view augmentation-noise whitener C_w^{-1/2} in float64.

    Matches ``benchmarks/vision/forensics.py:_fit_cw_whitener`` (eps_rel=1e-3,
    floor=max(mu*eps_rel, 1e-8)) with zero PyTorch dependency. If ``center_mean``
    is supplied, uses it as the centering vector (for consistency when transforming
    single-view core features); otherwise uses the pooled two-view mean.
    """
    h1 = np.asarray(h1_fit, dtype=np.float64)
    h2 = np.asarray(h2_fit, dtype=np.float64)
    if h1.shape != h2.shape or h1.ndim != 2:
        raise ValueError(f"Mismatched two-view shapes: {h1.shape} vs {h2.shape}")
    n, d = h1.shape
    if center_mean is not None:
        mean = np.asarray(center_mean, dtype=np.float64).reshape(d)
    else:
        mean = 0.5 * (h1.mean(axis=0) + h2.mean(axis=0))

    diff = h1 - h2
    cw = (diff.T @ diff) / (2.0 * max(n, 1))
    mu = float(np.trace(cw) / d)
    if mu <= 1e-15:
        return mean, np.eye(d, dtype=np.float64), 1.0, mu

    sq_norms = np.sum(diff * diff, axis=1)
    pi_hat = max(float(np.mean(sq_norms * sq_norms) / 4.0 - np.sum(cw * cw)) / max(n - 1, 1), 0.0)
    delta_sq = max(float(np.sum(cw * cw) - d * mu * mu), 1e-12)
    alpha = float(np.clip(pi_hat / delta_sq, 0.0, 1.0))
    cw_shrunk = (1.0 - alpha) * cw + alpha * mu * np.eye(d, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cw_shrunk)
    floor = max(mu * eps_rel, 1e-8)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, floor))
    whitener = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    return mean, whitener, alpha, mu


def build_readout_views(
    x_fit: np.ndarray,
    *extras: np.ndarray,
    h1_fit: np.ndarray | None = None,
    h2_fit: np.ndarray | None = None,
    cw_use_fit_mean: bool = True,
) -> tuple[dict[str, tuple[np.ndarray, ...]], dict[str, float]]:
    """Build L2-normalized feature tuples for raw, centered, z_std, and optional C_w.

    All transform parameters are fit strictly on ``x_fit`` (and ``h1_fit, h2_fit``).
    """
    all_mats = (np.asarray(x_fit, dtype=np.float64),) + tuple(
        np.asarray(m, dtype=np.float64) for m in extras
    )
    mean, scale = fit_standard_scaler(all_mats[0])

    out: dict[str, tuple[np.ndarray, ...]] = {
        "raw": tuple(l2_normalize_rows(m) for m in all_mats),
        "centered": tuple(l2_normalize_rows(m - mean[None, :]) for m in all_mats),
        "z_std": tuple(
            l2_normalize_rows(transform_standard_scaler(m, mean, scale)) for m in all_mats
        ),
    }
    std_raw = np.sqrt(
        np.maximum(np.mean((all_mats[0] - mean[None, :]) ** 2, axis=0, dtype=np.float64), 0.0)
    )
    diag: dict[str, float] = {
        "zero_var_dims": float(np.sum(std_raw < STD_FLOOR)),
    }

    if h1_fit is not None and h2_fit is not None:
        crop_mean = 0.5 * (
            np.asarray(h1_fit, dtype=np.float64).mean(axis=0)
            + np.asarray(h2_fit, dtype=np.float64).mean(axis=0)
        )
        center = mean if cw_use_fit_mean else crop_mean
        cw_mean, whitener, alpha_lw, mu_w = fit_cw_whitener(
            h1_fit, h2_fit, center_mean=center
        )
        out["cw"] = tuple(
            l2_normalize_rows((m - cw_mean[None, :]) @ whitener) for m in all_mats
        )
        diag["cw_alpha_lw"] = alpha_lw
        diag["cw_mu_w"] = mu_w
        diag["cw_mean_shift_l2"] = float(np.linalg.norm(mean - crop_mean))

    return out, diag


# ---------------------------------------------------------------------------
# Exact tie-aware retrieval metrics (McSherry & Najork 2008 closed forms)
# ---------------------------------------------------------------------------


def _hypergeom_hit_prob(n: int, m: int, slots: int) -> float:
    """Exact probability of >=1 positive in ``slots`` draws without replacement."""
    if m <= 0 or slots <= 0:
        return 0.0
    if slots > n - m:
        return 1.0
    # Compute P(0 hits) = prod_{i=0}^{slots-1} (n - m - i) / (n - i) stably
    p_miss = 1.0
    for i in range(slots):
        p_miss *= (n - m - i) / (n - i)
    return float(max(0.0, min(1.0, 1.0 - p_miss)))


def _score_row_multi_positive_exact(
    scores: np.ndarray,
    rel: np.ndarray,
    *,
    k: int,
    tie_tol: float,
) -> tuple[float, float, float, float]:
    """Exact tie-aware (hit1, hit_at_k, p_at_k, ap_at_k) for a single query row."""
    n_tot = len(scores)
    total_pos = int(rel.sum())
    if n_tot == 0 or total_pos == 0:
        return 0.0, 0.0, 0.0, 0.0

    k_eff = min(k, n_tot)
    denom_ap = float(min(k_eff, total_pos))

    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    r_sorted = rel[order]

    # Fast path: strictly distinct top-(k_eff+1) scores (no tie touches top-k)
    if k_eff < n_tot:
        top_diffs = s_sorted[:k_eff] - s_sorted[1 : k_eff + 1]
    else:
        top_diffs = s_sorted[: k_eff - 1] - s_sorted[1:k_eff]
    if top_diffs.size == 0 or bool(np.all(top_diffs > tie_tol)):
        r_top = r_sorted[:k_eff].astype(np.float64)
        hit1 = float(r_top[0])
        hits_sum = float(r_top.sum())
        hit_k = 1.0 if hits_sum > 0.0 else 0.0
        p_k = hits_sum / float(k_eff)
        cum_rel = np.cumsum(r_top)
        ranks = np.arange(1, k_eff + 1, dtype=np.float64)
        ap_k = float(np.sum((cum_rel / ranks) * r_top) / denom_ap)
        return hit1, hit_k, p_k, ap_k

    # General exact tie-group path (McSherry & Najork 2008)
    b_above = 0
    p_above = 0
    hit1 = 0.0
    hit_k = 0.0
    p_k_num = 0.0
    ap_num = 0.0
    found_hit_strictly_before = False

    idx = 0
    while idx < n_tot and b_above < k_eff:
        anchor = s_sorted[idx]
        end = idx + 1
        while end < n_tot and (anchor - s_sorted[end]) <= tie_tol:
            end += 1
        n_g = end - idx
        m_g = int(r_sorted[idx:end].sum())
        slots = min(n_g, k_eff - b_above)

        if b_above == 0:
            hit1 = m_g / n_g

        p_k_num += slots * (m_g / n_g)

        if not found_hit_strictly_before:
            if b_above + n_g <= k_eff:
                if m_g > 0:
                    hit_k = 1.0
                    found_hit_strictly_before = True
            else:
                hit_k = _hypergeom_hit_prob(n_g, m_g, slots)

        if m_g > 0:
            p_single = m_g / n_g
            p_pair = (m_g * (m_g - 1)) / (n_g * (n_g - 1)) if n_g > 1 else 0.0
            for j in range(1, slots + 1):
                rank = b_above + j
                exp_prec_r = ((p_above + 1.0) * p_single + (j - 1.0) * p_pair) / float(rank)
                ap_num += exp_prec_r

        b_above += n_g
        p_above += m_g
        idx = end

    return float(hit1), float(hit_k), float(p_k_num / k_eff), float(ap_num / denom_ap)


def score_multi_positive_retrieval(
    queries: np.ndarray,
    gallery: np.ndarray,
    q_labels: np.ndarray,
    g_labels: np.ndarray,
    *,
    k: int = 10,
    exclude_diagonal: bool = False,
    tie_tol: float = TIE_TOL,
    chunk_size: int = 512,
    classes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact tie-aware Hit@1, Hit@K, P@K, and mAP@K (micro & macro).

    Expects already-L2-normalized (or raw) float arrays; applies ``l2_normalize_rows``
    internally so zero vectors yield all-zero similarities.
    """
    q_emb = l2_normalize_rows(queries)
    g_emb = l2_normalize_rows(gallery)
    ql = np.asarray(q_labels)
    gl = np.asarray(g_labels)
    nq, ng = q_emb.shape[0], g_emb.shape[0]
    if len(ql) != nq or len(gl) != ng:
        raise ValueError("Query/gallery label length mismatch")
    if exclude_diagonal and nq != ng:
        raise ValueError("exclude_diagonal=True requires square query-gallery matrix")

    hit1 = np.zeros(nq, dtype=np.float64)
    hit_k = np.zeros(nq, dtype=np.float64)
    p_k = np.zeros(nq, dtype=np.float64)
    ap_k = np.zeros(nq, dtype=np.float64)
    has_pos = np.zeros(nq, dtype=bool)

    g_t = g_emb.T
    for start in range(0, nq, chunk_size):
        end = min(nq, start + chunk_size)
        sims_chunk = q_emb[start:end] @ g_t
        if not np.isfinite(sims_chunk).all():
            raise ValueError("Non-finite similarity scores")
        for local_i in range(end - start):
            qi = start + local_i
            row_s = sims_chunk[local_i]
            row_rel = (gl == ql[qi])
            if exclude_diagonal:
                mask = np.ones(ng, dtype=bool)
                mask[qi] = False
                row_s = row_s[mask]
                row_rel = row_rel[mask]
            n_pos = int(row_rel.sum())
            if n_pos == 0:
                continue
            has_pos[qi] = True

            # Vectorized fast-check via argpartition before full sort
            k_eff = min(k, len(row_s))
            if k_eff + 1 < len(row_s):
                part = np.argpartition(-row_s, kth=k_eff)[: k_eff + 1]
                sub_s = row_s[part]
                sub_ord = np.argsort(-sub_s, kind="mergesort")
                s_top = sub_s[sub_ord]
                if bool(np.all((s_top[:-1] - s_top[1:]) > tie_tol)):
                    r_top = row_rel[part[sub_ord[:k_eff]]].astype(np.float64)
                    hit1[qi] = float(r_top[0])
                    hs = float(r_top.sum())
                    hit_k[qi] = 1.0 if hs > 0.0 else 0.0
                    p_k[qi] = hs / float(k_eff)
                    cum_r = np.cumsum(r_top)
                    ranks = np.arange(1, k_eff + 1, dtype=np.float64)
                    ap_k[qi] = float(np.sum((cum_r / ranks) * r_top) / float(min(k_eff, n_pos)))
                    continue

            h1, hk, pk, apk = _score_row_multi_positive_exact(
                row_s, row_rel, k=k, tie_tol=tie_tol
            )
            hit1[qi], hit_k[qi], p_k[qi], ap_k[qi] = h1, hk, pk, apk

    valid_idx = has_pos
    uniq_classes = np.unique(ql[valid_idx]) if classes is None else np.asarray(classes)
    present_classes = [c for c in uniq_classes if np.any((ql == c) & valid_idx)]

    def _macro(arr: np.ndarray) -> float:
        if not present_classes:
            return float("nan")
        return float(np.mean([arr[(ql == c) & valid_idx].mean() for c in present_classes]))

    return {
        "hit1": float(hit1[valid_idx].mean()) if valid_idx.any() else float("nan"),
        f"hit_at_{k}": float(hit_k[valid_idx].mean()) if valid_idx.any() else float("nan"),
        f"p_at_{k}": float(p_k[valid_idx].mean()) if valid_idx.any() else float("nan"),
        f"map_at_{k}": float(ap_k[valid_idx].mean()) if valid_idx.any() else float("nan"),
        "macro_hit1": _macro(hit1),
        f"macro_hit_at_{k}": _macro(hit_k),
        f"macro_p_at_{k}": _macro(p_k),
        f"macro_map_at_{k}": _macro(ap_k),
        "per_query_hit1": hit1,
        f"per_query_hit_at_{k}": hit_k,
        f"per_query_p_at_{k}": p_k,
        f"per_query_ap_at_{k}": ap_k,
        "valid_mask": valid_idx,
    }


def _harmonic_table(n: int) -> np.ndarray:
    """Precompute H[0..n] where H[0] = 0 and H[m] = sum_{i=1}^m 1/i in float64."""
    h = np.zeros(n + 1, dtype=np.float64)
    if n > 0:
        h[1:] = np.cumsum(1.0 / np.arange(1, n + 1, dtype=np.float64))
    return h


def _csls_matrix(q_emb: np.ndarray, g_emb: np.ndarray, *, csls_k: int = 10) -> np.ndarray:
    """Compute exact float64 CSLS similarity matrix between L2-normalized rows."""
    sims = q_emb @ g_emb.T
    k_q = min(csls_k, sims.shape[1])
    k_g = min(csls_k, sims.shape[0])
    r_q = np.partition(sims, sims.shape[1] - k_q, axis=1)[:, -k_q:].mean(axis=1, keepdims=True)
    r_g = np.partition(sims, sims.shape[0] - k_g, axis=0)[-k_g:, :].mean(axis=0, keepdims=True)
    return 2.0 * sims - r_q - r_g


def _single_positive_b_and_t_grouped(
    scores_row: np.ndarray, target_idx: int, *, tie_tol: float
) -> tuple[int, int]:
    """Deterministic tie-grouped (b_strictly_above, t_tied) matching multi-positive grouping."""
    order = np.argsort(-scores_row, kind="mergesort")
    s_sorted = scores_row[order]
    n = len(s_sorted)
    idx = 0
    while idx < n:
        anchor = s_sorted[idx]
        end = idx + 1
        while end < n and (anchor - s_sorted[end]) <= tie_tol:
            end += 1
        if target_idx in order[idx:end]:
            return idx, end - idx
        idx = end
    raise RuntimeError("Target index missing from ranking")


def score_single_positive_retrieval(
    queries: np.ndarray,
    gallery: np.ndarray,
    *,
    k_values: tuple[int, ...] = (1, 10),
    csls_k: int | None = None,
    tie_tol: float = TIE_TOL,
    chunk_size: int = 1024,
) -> dict[str, Any]:
    """Exact tie-aware single-positive retrieval (target of row i is column i).

    Returns R@K = clip((K - b) / t, 0, 1) and MRR = (H[b+t] - H[b]) / t.
    Uses identical top-down anchor tie-grouping as ``score_multi_positive_retrieval``
    whenever any candidate falls within ``tie_tol`` of the target score.
    """
    q_emb = l2_normalize_rows(queries)
    g_emb = l2_normalize_rows(gallery)
    n = q_emb.shape[0]
    if g_emb.shape[0] != n:
        raise ValueError(f"Expected matched 1-to-1 sizes, got {n} vs {g_emb.shape[0]}")

    h_tab = _harmonic_table(n)
    b_arr = np.zeros(n, dtype=np.int64)
    t_arr = np.zeros(n, dtype=np.int64)

    def _fill_chunk(sims: np.ndarray, start_row: int) -> None:
        m = sims.shape[0]
        idx = np.arange(start_row, start_row + m)
        diag = sims[np.arange(m), idx][:, None]
        b_raw = (sims > diag + tie_tol).sum(axis=1)
        t_raw = (np.abs(sims - diag) <= tie_tol).sum(axis=1)
        b_arr[start_row : start_row + m] = b_raw
        t_arr[start_row : start_row + m] = t_raw
        # For any row with non-trivial near-ties, apply exact top-down tie grouping
        # so single-positive and multi-positive metrics agree on chained near-ties.
        near_tied = np.where(t_raw > 1)[0]
        for li in near_tied:
            b_g, t_g = _single_positive_b_and_t_grouped(
                sims[li], int(start_row + li), tie_tol=tie_tol
            )
            b_arr[start_row + li] = b_g
            t_arr[start_row + li] = t_g

    if csls_k is not None:
        scores_full = _csls_matrix(q_emb, g_emb, csls_k=csls_k)
        if not np.isfinite(scores_full).all():
            raise ValueError("Non-finite CSLS scores")
        _fill_chunk(scores_full, 0)
    else:
        g_t = g_emb.T
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            sims = q_emb[start:end] @ g_t
            if not np.isfinite(sims).all():
                raise ValueError("Non-finite cosine scores")
            _fill_chunk(sims, start)

    mrr = (h_tab[b_arr + t_arr] - h_tab[b_arr]) / t_arr
    out: dict[str, Any] = {
        "mrr": float(mrr.mean()),
        "per_query_mrr": mrr,
        "gallery_size": n,
    }
    for k in k_values:
        rk = np.clip((float(k) - b_arr) / t_arr, 0.0, 1.0)
        out[f"r_at_{k}"] = float(rk.mean())
        out[f"per_query_r_at_{k}"] = rk
    return out


def score_within_class_single_positive(
    queries: np.ndarray,
    gallery: np.ndarray,
    labels: np.ndarray,
    *,
    k_values: tuple[int, ...] = (1, 10),
    tie_tol: float = TIE_TOL,
) -> dict[str, Any]:
    """Exact tie-aware single-positive retrieval restricted to same-class gallery."""
    q_emb = l2_normalize_rows(queries)
    g_emb = l2_normalize_rows(gallery)
    y = np.asarray(labels)
    n = len(y)
    if q_emb.shape[0] != n or g_emb.shape[0] != n:
        raise ValueError("Mismatched shapes in within-class retrieval")

    mrr = np.zeros(n, dtype=np.float64)
    rk_map = {k: np.zeros(n, dtype=np.float64) for k in k_values}
    uniq = np.unique(y)
    per_class_chance: dict[int, float] = {}

    for c in uniq:
        idx = np.where(y == c)[0]
        per_class_chance[int(c)] = 1.0 / float(len(idx))
        res = score_single_positive_retrieval(
            q_emb[idx], g_emb[idx], k_values=k_values, tie_tol=tie_tol
        )
        mrr[idx] = res["per_query_mrr"]
        for k in k_values:
            rk_map[k][idx] = res[f"per_query_r_at_{k}"]

    out: dict[str, Any] = {
        "mrr": float(mrr.mean()),
        "macro_mrr": float(np.mean([mrr[y == c].mean() for c in uniq])),
        "per_query_mrr": mrr,
        "per_class_chance_r1": per_class_chance,
    }
    for k in k_values:
        out[f"r_at_{k}"] = float(rk_map[k].mean())
        out[f"macro_r_at_{k}"] = float(np.mean([rk_map[k][y == c].mean() for c in uniq]))
        out[f"per_query_r_at_{k}"] = rk_map[k]
    return out


# ---------------------------------------------------------------------------
# Linear classification probe with unclipped C grid & hygiene logging
# ---------------------------------------------------------------------------


_LR_USE_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _make_lr(
    c_val: float, *, max_iter: int, warm_start: bool, seed: int
) -> LogisticRegression:
    if _LR_USE_ALPHA:
        return LogisticRegression(
            alpha=1.0 / float(c_val),
            solver="lbfgs",
            max_iter=max_iter,
            tol=1e-4,
            warm_start=warm_start,
            random_state=seed,
        )
    return LogisticRegression(
        C=float(c_val),
        solver="lbfgs",
        max_iter=max_iter,
        tol=1e-4,
        warm_start=warm_start,
        random_state=seed,
    )


def _set_lr_c(clf: LogisticRegression, c_val: float) -> None:
    if _LR_USE_ALPHA:
        clf.set_params(alpha=1.0 / float(c_val))
    else:
        clf.set_params(C=float(c_val))


def fit_multiclass_probe_grid(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    c_grid: tuple[float, ...] = DEFAULT_C_GRID,
    classes: np.ndarray | None = None,
    extra_test_xs: dict[str, np.ndarray] | None = None,
    max_iter: int = 1000,
    warm_start: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit L2 multinomial logistic regression across a wide C grid, selecting strictly on val.

    Tie-breaking on validation accuracy: lower validation log-loss, then smaller C.
    Also records log-loss-selected C as a sensitivity check, convergence warnings,
    and whether boundary hits are plateaus vs. rising curves.
    """
    c_sorted = tuple(sorted(float(c) for c in c_grid))
    all_classes = (
        np.unique(y_fit) if classes is None else np.asarray(classes, dtype=np.int64)
    )
    if not set(np.unique(y_val).tolist()).issubset(set(np.unique(y_fit).tolist())):
        raise ValueError("Validation split contains classes absent from fit split")

    val_accs: list[float] = []
    val_losses: list[float] = []
    models: list[tuple[np.ndarray, np.ndarray]] = []  # store (coef, intercept)
    max_iters_hit: list[bool] = []

    clf = _make_lr(c_sorted[0], max_iter=max_iter, warm_start=warm_start, seed=seed)

    best_idx = 0
    best_key = (-1.0, float("inf"))  # (val_acc, -val_logloss) maximized -> use (-acc, ll)
    best_ll_idx = 0
    best_ll = float("inf")

    for i, c_val in enumerate(c_sorted):
        if warm_start:
            _set_lr_c(clf, c_val)
        else:
            clf = _make_lr(c_val, max_iter=max_iter, warm_start=False, seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            clf.fit(x_fit, y_fit)
        n_it = int(np.max(clf.n_iter_)) if hasattr(clf, "n_iter_") else 0
        max_iters_hit.append(n_it >= max_iter)

        val_prob = clf.predict_proba(x_val)
        val_pred = clf.classes_[np.argmax(val_prob, axis=1)]
        v_acc = float(accuracy_score(y_val, val_pred))
        v_ll = float(log_loss(y_val, val_prob, labels=clf.classes_))
        val_accs.append(v_acc)
        val_losses.append(v_ll)
        models.append((clf.coef_.copy(), clf.intercept_.copy()))

        key = (v_acc, -v_ll)
        if i == 0 or key > best_key:
            best_key = key
            best_idx = i
        if v_ll < best_ll:
            best_ll = v_ll
            best_ll_idx = i

    def _eval_stored(idx: int, x_ev: np.ndarray, y_ev: np.ndarray) -> dict[str, Any]:
        coef, intercept = models[idx]
        clf.coef_ = coef
        clf.intercept_ = intercept
        probs = clf.predict_proba(x_ev)
        preds = clf.classes_[np.argmax(probs, axis=1)]
        return {
            "acc": float(accuracy_score(y_ev, preds)),
            "macro_f1": float(
                f1_score(y_ev, preds, labels=all_classes, average="macro", zero_division=0.0)
            ),
            "log_loss": float(log_loss(y_ev, probs, labels=clf.classes_)),
            "preds": preds.astype(np.int64),
        }

    test_res = _eval_stored(best_idx, x_test, y_test)
    ll_test_res = _eval_stored(best_ll_idx, x_test, y_test)

    extra_preds: dict[str, dict[str, Any]] = {}
    if extra_test_xs:
        for name, x_ex in extra_test_xs.items():
            extra_preds[name] = _eval_stored(best_idx, x_ex, y_test)

    hit_low = best_idx == 0
    hit_high = best_idx == (len(c_sorted) - 1)
    # Plateau vs strictly rising boundary check on validation accuracy
    plateau_at_bound = False
    if hit_low and len(c_sorted) > 1:
        plateau_at_bound = abs(val_accs[0] - val_accs[1]) <= 1e-12
    elif hit_high and len(c_sorted) > 1:
        plateau_at_bound = abs(val_accs[-1] - val_accs[-2]) <= 1e-12

    return {
        "best_c": c_sorted[best_idx],
        "best_val_acc": val_accs[best_idx],
        "best_val_logloss": val_losses[best_idx],
        "test_acc": test_res["acc"],
        "test_macro_f1": test_res["macro_f1"],
        "test_logloss": test_res["log_loss"],
        "test_preds": test_res["preds"],
        "ll_best_c": c_sorted[best_ll_idx],
        "ll_test_acc": ll_test_res["acc"],
        "ll_test_macro_f1": ll_test_res["macro_f1"],
        "ll_test_logloss": ll_test_res["log_loss"],
        "hit_low_bound": hit_low,
        "hit_high_bound": hit_high,
        "hit_any_bound": hit_low or hit_high,
        "plateau_at_bound": plateau_at_bound,
        "selected_max_iter_hit": max_iters_hit[best_idx],
        "any_max_iter_hit": any(max_iters_hit),
        "val_accs": val_accs,
        "val_losses": val_losses,
        "extra_test": extra_preds,
    }


# ---------------------------------------------------------------------------
# Fast SVD Ridge regression for ordinal targets
# ---------------------------------------------------------------------------


def fit_ridge_ordinal_grid(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    alpha_grid: tuple[float, ...] = DEFAULT_RIDGE_ALPHA_GRID,
) -> dict[str, Any]:
    """Closed-form float64 SVD Ridge regression with intercept over a wide alpha grid."""
    alphas = tuple(sorted(float(a) for a in alpha_grid))
    xf = np.asarray(x_fit, dtype=np.float64)
    yf = np.asarray(y_fit, dtype=np.float64)
    xv = np.asarray(x_val, dtype=np.float64)
    yv = np.asarray(y_val, dtype=np.float64)
    xt = np.asarray(x_test, dtype=np.float64)
    yt = np.asarray(y_test, dtype=np.float64)

    x_mean = xf.mean(axis=0)
    y_mean = float(yf.mean())
    xc = xf - x_mean[None, :]
    yc = yf - y_mean
    xvc = xv - x_mean[None, :]
    xtc = xt - x_mean[None, :]

    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    uty = u.T @ yc
    s2 = s * s

    best_idx = 0
    best_mse = float("inf")
    best_w = np.zeros(xf.shape[1], dtype=np.float64)

    for i, a in enumerate(alphas):
        w = vt.T @ ((s / (s2 + a)) * uty)
        pred_v = xvc @ w + y_mean
        mse_v = float(np.mean((pred_v - yv) ** 2))
        if mse_v < best_mse:
            best_mse = mse_v
            best_idx = i
            best_w = w

    pred_t = xtc @ best_w + y_mean
    mse_t = float(np.mean((pred_t - yt) ** 2))
    mae_t = float(np.mean(np.abs(pred_t - yt)))
    var_t = float(np.mean((yt - yt.mean()) ** 2))
    r2_t = float(1.0 - mse_t / var_t) if var_t > 0 else float("nan")

    if np.std(pred_t) <= 1e-12:
        rho_t = float("nan")
    else:
        rho_t = float(spearmanr(pred_t, yt).statistic)

    # Split-specific oracle Spearman ceiling for a continuous prediction against tied discrete yt
    oracle_cont = yt + np.linspace(0.0, 1e-6, len(yt))
    rho_ceiling = float(spearmanr(oracle_cont, yt).statistic)

    return {
        "best_alpha": alphas[best_idx],
        "val_mse": best_mse,
        "test_mse": mse_t,
        "test_mae": mae_t,
        "test_r2": r2_t,
        "test_spearman": rho_t,
        "oracle_spearman_ceiling": rho_ceiling,
        "hit_low_bound": best_idx == 0,
        "hit_high_bound": best_idx == (len(alphas) - 1),
        "test_preds": pred_t,
        "n_test": int(len(yt)),
    }


# ---------------------------------------------------------------------------
# Synthetic text benchmark factor & ordinal parsing
# ---------------------------------------------------------------------------


def parse_text_factors(
    rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Parse 5 discrete factor axes + 3 ordinal sub-targets from synthetic text rows."""
    vocabs: dict[str, list[str]] = {}
    labels: dict[str, dict[str, np.ndarray]] = {}
    majority_class: dict[str, int] = {}

    for ax_i, ax_name in enumerate(FACTOR_AXES):
        fit_vals = [r["facts"].split()[ax_i] for r in rows["fit"]]
        vocab = sorted(set(fit_vals))
        v2i = {v: idx for idx, v in enumerate(vocab)}
        vocabs[ax_name] = vocab
        labels[ax_name] = {}
        for split in ("fit", "val", "test"):
            vals = [r["facts"].split()[ax_i] for r in rows[split]]
            missing = set(vals) - set(v2i)
            if missing:
                raise ValueError(f"Split {split} has unseen classes on {ax_name}: {missing}")
            labels[ax_name][split] = np.array([v2i[v] for v in vals], dtype=np.int64)
        maj_str = Counter(fit_vals).most_common(1)[0][0]
        majority_class[ax_name] = v2i[maj_str]

    # Ordinal targets (subset masks + integer levels 0, 1, 2)
    ordinal: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        "osc_freq": {},
        "event_third": {},
        "vol_third": {},
    }
    freq_map = {"l": 0.0, "m": 1.0, "h": 2.0}
    third_map = {"1": 0.0, "2": 1.0, "3": 2.0}

    for split in ("fit", "val", "test"):
        n = len(rows[split])
        osc_mask = np.zeros(n, dtype=bool)
        osc_y = np.full(n, np.nan, dtype=np.float64)
        ev_mask = np.zeros(n, dtype=bool)
        ev_y = np.full(n, np.nan, dtype=np.float64)
        vol_mask = np.zeros(n, dtype=bool)
        vol_y = np.full(n, np.nan, dtype=np.float64)

        for i, r in enumerate(rows[split]):
            parts = r["facts"].split()
            osc, ev, vol = parts[1], parts[2], parts[3]
            if len(osc) == 2 and osc[0] in "swtdg" and osc[1] in freq_map:
                osc_mask[i] = True
                osc_y[i] = freq_map[osc[1]]
            if len(ev) == 2 and ev[1] in third_map:
                ev_mask[i] = True
                ev_y[i] = third_map[ev[1]]
            if vol in third_map:
                vol_mask[i] = True
                vol_y[i] = third_map[vol]

        ordinal["osc_freq"][split] = (osc_mask, osc_y)
        ordinal["event_third"][split] = (ev_mask, ev_y)
        ordinal["vol_third"][split] = (vol_mask, vol_y)

    scopes = {
        split: np.array([r["scope"] for r in rows[split]]) for split in ("val", "test")
    }
    blocks = {
        split: np.array([int(r["block"]) for r in rows[split]], dtype=np.int64)
        for split in ("val", "test")
    }
    return {
        "vocabs": vocabs,
        "labels": labels,
        "majority_class": majority_class,
        "ordinal": ordinal,
        "scopes": scopes,
        "blocks": blocks,
    }


def summarize_five_axis_predictions(
    y_true_by_axis: dict[str, np.ndarray],
    y_pred_by_axis: dict[str, np.ndarray],
    vocabs: dict[str, list[str]],
    scopes: np.ndarray,
) -> dict[str, Any]:
    """Compute all/familiar/novel 5-axis accuracy, Macro-F1, active-only, and exact-5."""
    n = len(scopes)
    correct_mat = np.zeros((len(FACTOR_AXES), n), dtype=np.float64)
    active_mat = np.zeros((len(FACTOR_AXES), n), dtype=bool)
    out: dict[str, Any] = {}

    for ax_i, ax_name in enumerate(FACTOR_AXES):
        yt = y_true_by_axis[ax_name]
        yp = y_pred_by_axis[ax_name]
        correct_mat[ax_i] = (yt == yp).astype(np.float64)
        dash_idx = vocabs[ax_name].index("-") if "-" in vocabs[ax_name] else -1
        active_mat[ax_i] = yt != dash_idx

    per_row_mean_acc = correct_mat.mean(axis=0)
    per_row_exact5 = (correct_mat.sum(axis=0) == len(FACTOR_AXES)).astype(np.float64)

    for scope_name in ("all", "familiar", "novel"):
        mask = np.ones(n, dtype=bool) if scope_name == "all" else (scopes == scope_name)
        ax_accs = {}
        ax_f1s = {}
        ax_active_accs = {}
        for ax_i, ax_name in enumerate(FACTOR_AXES):
            yt = y_true_by_axis[ax_name][mask]
            yp = y_pred_by_axis[ax_name][mask]
            all_cls = np.arange(len(vocabs[ax_name]), dtype=np.int64)
            ax_accs[ax_name] = float(accuracy_score(yt, yp))
            ax_f1s[ax_name] = float(
                f1_score(yt, yp, labels=all_cls, average="macro", zero_division=0.0)
            )
            act = active_mat[ax_i][mask]
            ax_active_accs[ax_name] = float(correct_mat[ax_i][mask][act].mean()) if act.any() else float("nan")

        out[scope_name] = {
            "mean_5axis_acc": float(per_row_mean_acc[mask].mean()),
            "mean_5axis_macro_f1": float(np.mean(list(ax_f1s.values()))),
            "mean_5axis_active_acc": float(np.nanmean(list(ax_active_accs.values()))),
            "exact_5_match": float(per_row_exact5[mask].mean()),
            "per_axis_acc": ax_accs,
            "per_axis_macro_f1": ax_f1s,
        }

    out["per_row_mean_acc"] = per_row_mean_acc
    out["per_row_exact5"] = per_row_exact5
    return out


def fit_tfidf_features(
    rows: dict[str, list[dict[str, Any]]],
    *,
    include_fit_in_vocab: bool = False,
    max_features: int = 4096,
) -> dict[str, np.ndarray]:
    """Fit TF-IDF strictly on SSL (or SSL+fit) texts, returning dense float64 view matrices."""
    corpus_texts = [t for r in rows["ssl"] for t in r["views"]]
    if include_fit_in_vocab:
        corpus_texts.extend(t for r in rows["fit"] for t in r["views"])
    vec = TfidfVectorizer(max_features=max_features)
    vec.fit(corpus_texts)

    feats: dict[str, np.ndarray] = {}
    for split in ("fit", "val", "test"):
        for view_i in (0, 1):
            feats[f"{split}.{view_i}"] = vec.transform(
                [r["views"][view_i] for r in rows[split]]
            ).toarray().astype(np.float64)
    return feats


# ---------------------------------------------------------------------------
# Deterministic leak-free Vision splits & evaluation
# ---------------------------------------------------------------------------


def make_stratified_half_split(
    labels: np.ndarray, *, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified 50/50 split of canonical train indices (pairs kept intact)."""
    y = np.asarray(labels, dtype=np.int64)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    fit_idx, eval_idx = next(splitter.split(np.zeros((len(y), 1)), y))
    return np.sort(fit_idx), np.sort(eval_idx)


def fit_vision_linear_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    c_grid: tuple[float, ...] = DEFAULT_C_GRID,
    preprocess: str = "z_std",
    seed: int = 42,
    max_iter: int = 1000,
) -> dict[str, Any]:
    """Leak-free Vision L2 linear probe: inner 85/15 split on train for C, then refit on train."""
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_ev = np.asarray(y_eval, dtype=np.int64)
    all_classes = np.unique(y_tr)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    itr_idx, ival_idx = next(splitter.split(x_train, y_tr))

    def _prep(x_f: np.ndarray, x_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if preprocess == "z_std":
            m, s = fit_standard_scaler(x_f)
            return transform_standard_scaler(x_f, m, s), transform_standard_scaler(x_t, m, s)
        if preprocess == "l2":
            return l2_normalize_rows(x_f), l2_normalize_rows(x_t)
        raise ValueError(f"Unsupported preprocess={preprocess!r}")

    # 1. Select C strictly inside train (inner 85 -> inner 15)
    x_itr, x_ival = _prep(x_train[itr_idx], x_train[ival_idx])
    inner_res = fit_multiclass_probe_grid(
        x_itr,
        y_tr[itr_idx],
        x_ival,
        y_tr[ival_idx],
        x_ival,
        y_tr[ival_idx],
        c_grid=c_grid,
        classes=all_classes,
        max_iter=max_iter,
        warm_start=True,
        seed=seed,
    )
    best_c = float(inner_res["best_c"])

    # 2. Refit scaler + LogisticRegression on full train with selected C, score eval
    x_tr_full, x_ev_full = _prep(x_train, x_eval)
    clf = _make_lr(best_c, max_iter=max_iter, warm_start=False, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        clf.fit(x_tr_full, y_tr)
    probs = clf.predict_proba(x_ev_full)
    preds = clf.classes_[np.argmax(probs, axis=1)].astype(np.int64)
    n_it = int(np.max(clf.n_iter_)) if hasattr(clf, "n_iter_") else 0

    return {
        "best_c": best_c,
        "inner_val_acc": float(inner_res["best_val_acc"]),
        "acc": float(accuracy_score(y_ev, preds)),
        "macro_f1": float(
            f1_score(y_ev, preds, labels=all_classes, average="macro", zero_division=0.0)
        ),
        "log_loss": float(log_loss(y_ev, probs, labels=clf.classes_)),
        "hit_low_bound": bool(inner_res["hit_low_bound"]),
        "hit_high_bound": bool(inner_res["hit_high_bound"]),
        "hit_any_bound": bool(inner_res["hit_any_bound"]),
        "plateau_at_bound": bool(inner_res["plateau_at_bound"]),
        "final_max_iter_hit": n_it >= max_iter,
        "preds": preds,
    }


# ---------------------------------------------------------------------------
# Bootstrap inference & cross-task rank agreement
# ---------------------------------------------------------------------------


def block_bootstrap_contrast(
    blocks: np.ndarray,
    scopes: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 42,
    scale: float = 100.0,
) -> dict[str, Any]:
    """Paired cluster bootstrap over matched text evaluation blocks (fixed or variable-size).

    ``score_a`` and ``score_b`` have shape ``(N,)`` or ``(n_seeds, N)``; within-seed
    differences are averaged over seeds before resampling matched block IDs.
    """
    a2 = np.atleast_2d(np.asarray(score_a, dtype=np.float64))
    b2 = np.atleast_2d(np.asarray(score_b, dtype=np.float64))
    if a2.shape != b2.shape or a2.shape[1] != len(blocks):
        raise ValueError(f"Unmatched shapes: {a2.shape} vs {b2.shape} vs blocks={len(blocks)}")
    delta = a2 - b2
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
    else:
        m = np.ones(len(blocks), dtype=bool)

    uniq_blocks = np.unique(blocks)
    draw = np.random.default_rng(seed).integers(len(uniq_blocks), size=(n_boot, len(uniq_blocks)))
    out: dict[str, Any] = {}

    for scope_key in ("all", "familiar", "novel"):
        sel = m if scope_key == "all" else (m & (scopes == scope_key))
        if not sel.any():
            out[scope_key] = {"diff": float("nan"), "ci95": [float("nan"), float("nan")], "by_seed": []}
            continue

        # Aggregate weighted sums and counts per block (handles both fixed 4-row and filtered blocks)
        b_sums = np.zeros(len(uniq_blocks), dtype=np.float64)
        b_cnts = np.zeros(len(uniq_blocks), dtype=np.float64)
        mean_delta_row = delta.mean(axis=0)
        for bi, blk_id in enumerate(uniq_blocks):
            idx = sel & (blocks == blk_id)
            if idx.any():
                b_sums[bi] = mean_delta_row[idx].sum()
                b_cnts[bi] = float(idx.sum())

        point = float((b_sums.sum() / b_cnts.sum()) * scale)
        boot_sums = b_sums[draw].sum(axis=1)
        boot_cnts = b_cnts[draw].sum(axis=1)
        valid = boot_cnts > 0
        boot_vals = (boot_sums[valid] / boot_cnts[valid]) * scale
        ci95 = np.quantile(boot_vals, [0.025, 0.975]).tolist()
        by_seed = (delta[:, sel].mean(axis=1) * scale).tolist()
        out[scope_key] = {"diff": point, "ci95": ci95, "by_seed": by_seed, "n_rows": int(sel.sum())}
    return out


def block_bootstrap_macro_f1_contrast(
    blocks: np.ndarray,
    scopes: np.ndarray,
    y_true_axes: list[np.ndarray],
    pred_a_axes: list[np.ndarray],
    pred_b_axes: list[np.ndarray],
    n_classes_axes: list[int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    scale: float = 100.0,
) -> dict[str, Any]:
    """Paired 256-block bootstrap recomputing exact mean 5-axis Macro-F1 inside each draw.

    ``pred_a_axes`` and ``pred_b_axes`` are lists (per axis) of shape ``(n_seeds, N)`` or ``(N,)``.
    """
    uniq_blocks = np.unique(blocks)
    n_b = len(uniq_blocks)
    draw = np.random.default_rng(seed).integers(n_b, size=(n_boot, n_b))
    out: dict[str, Any] = {}

    for scope_key in ("all", "familiar", "novel"):
        sel = np.ones(len(blocks), dtype=bool) if scope_key == "all" else (scopes == scope_key)
        n_seeds = np.atleast_2d(pred_a_axes[0]).shape[0]
        boot_diffs = np.zeros(n_boot, dtype=np.float64)
        seed_diffs = np.zeros(n_seeds, dtype=np.float64)

        for yt, pa_raw, pb_raw, n_cls in zip(
            y_true_axes, pred_a_axes, pred_b_axes, n_classes_axes, strict=True
        ):
            pa = np.atleast_2d(np.asarray(pa_raw, dtype=np.int64))
            pb = np.atleast_2d(np.asarray(pb_raw, dtype=np.int64))
            for s_i in range(n_seeds):
                tp_a = np.zeros((n_b, n_cls), dtype=np.float64)
                fp_a = np.zeros((n_b, n_cls), dtype=np.float64)
                fn_a = np.zeros((n_b, n_cls), dtype=np.float64)
                tp_b = np.zeros((n_b, n_cls), dtype=np.float64)
                fp_b = np.zeros((n_b, n_cls), dtype=np.float64)
                fn_b = np.zeros((n_b, n_cls), dtype=np.float64)
                for bi, blk_id in enumerate(uniq_blocks):
                    idx = sel & (blocks == blk_id)
                    if not idx.any():
                        continue
                    y_sub = yt[idx]
                    a_sub = pa[s_i, idx]
                    b_sub = pb[s_i, idx]
                    for c in range(n_cls):
                        yt_c = y_sub == c
                        pa_c = a_sub == c
                        pb_c = b_sub == c
                        tp_a[bi, c] = np.sum(yt_c & pa_c)
                        fp_a[bi, c] = np.sum((~yt_c) & pa_c)
                        fn_a[bi, c] = np.sum(yt_c & (~pa_c))
                        tp_b[bi, c] = np.sum(yt_c & pb_c)
                        fp_b[bi, c] = np.sum((~yt_c) & pb_c)
                        fn_b[bi, c] = np.sum(yt_c & (~pb_c))

                # Point estimate
                def _mf1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
                    denom = 2.0 * tp + fp + fn
                    f1 = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
                    return f1.mean(axis=-1)

                f1_a_pt = float(_mf1(tp_a.sum(0), fp_a.sum(0), fn_a.sum(0)))
                f1_b_pt = float(_mf1(tp_b.sum(0), fp_b.sum(0), fn_b.sum(0)))
                seed_diffs[s_i] += (f1_a_pt - f1_b_pt) / len(y_true_axes)

                # Bootstrap draws: sum per-block counts
                f1_a_boot = _mf1(tp_a[draw].sum(1), fp_a[draw].sum(1), fn_a[draw].sum(1))
                f1_b_boot = _mf1(tp_b[draw].sum(1), fp_b[draw].sum(1), fn_b[draw].sum(1))
                boot_diffs += (f1_a_boot - f1_b_boot) / (len(y_true_axes) * n_seeds)

        out[scope_key] = {
            "diff": float(seed_diffs.mean() * scale),
            "ci95": np.quantile(boot_diffs * scale, [0.025, 0.975]).tolist(),
            "by_seed": (seed_diffs * scale).tolist(),
        }
    return out


def query_bootstrap_contrast(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    *,
    stratified: bool = False,
    macro: bool = False,
    n_boot: int = 2000,
    seed: int = 42,
    scale: float = 100.0,
) -> dict[str, Any]:
    """Paired query-level bootstrap (unstratified or class-stratified for macro metrics)."""
    a2 = np.atleast_2d(np.asarray(score_a, dtype=np.float64))
    b2 = np.atleast_2d(np.asarray(score_b, dtype=np.float64))
    y = np.asarray(y_true, dtype=np.int64)
    if a2.shape != b2.shape or a2.shape[1] != len(y):
        raise ValueError("Unmatched shapes in query_bootstrap_contrast")
    delta = a2 - b2
    mean_delta = delta.mean(axis=0)
    rng = np.random.default_rng(seed)
    uniq = np.unique(y)

    if macro or stratified:
        class_indices = [np.where(y == c)[0] for c in uniq]
        boot_vals = np.zeros(n_boot, dtype=np.float64)
        for idxs in class_indices:
            draws_c = rng.integers(len(idxs), size=(n_boot, len(idxs)))
            class_means = mean_delta[idxs][draws_c].mean(axis=1)
            weight = (1.0 / len(uniq)) if macro else (len(idxs) / float(len(y)))
            boot_vals += weight * class_means
        if macro:
            point = float(np.mean([mean_delta[idxs].mean() for idxs in class_indices]) * scale)
            by_seed = [
                float(np.mean([delta[s, idxs].mean() for idxs in class_indices]) * scale)
                for s in range(delta.shape[0])
            ]
        else:
            point = float(mean_delta.mean() * scale)
            by_seed = (delta.mean(axis=1) * scale).tolist()
    else:
        draws = rng.integers(len(y), size=(n_boot, len(y)))
        boot_vals = mean_delta[draws].mean(axis=1)
        point = float(mean_delta.mean() * scale)
        by_seed = (delta.mean(axis=1) * scale).tolist()

    return {
        "diff": point,
        "ci95": np.quantile(boot_vals * scale, [0.025, 0.975]).tolist(),
        "by_seed": by_seed,
        "n_queries": int(len(y)),
    }


def vision_macro_f1_bootstrap_contrast(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_classes: int,
    *,
    stratified: bool = True,
    n_boot: int = 2000,
    seed: int = 42,
    scale: float = 100.0,
) -> dict[str, Any]:
    """Paired bootstrap recomputing Vision Macro-F1 inside each resample."""
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.atleast_2d(np.asarray(pred_a, dtype=np.int64))
    pb = np.atleast_2d(np.asarray(pred_b, dtype=np.int64))
    if pa.shape != pb.shape or pa.shape[1] != len(y):
        raise ValueError("Unmatched shapes in vision_macro_f1_bootstrap_contrast")

    n_seeds = pa.shape[0]
    rng = np.random.default_rng(seed)
    uniq = np.unique(y)
    if stratified:
        parts = [
            np.where(y == c)[0][rng.integers(int(np.sum(y == c)), size=(n_boot, int(np.sum(y == c))))]
            for c in uniq
        ]
        draws = np.concatenate(parts, axis=1)
    else:
        draws = rng.integers(len(y), size=(n_boot, len(y)))

    seed_diffs = np.zeros(n_seeds, dtype=np.float64)
    boot_diffs = np.zeros(n_boot, dtype=np.float64)
    all_cls = np.arange(n_classes, dtype=np.int64)

    for s_i in range(n_seeds):
        f1_a = float(f1_score(y, pa[s_i], labels=all_cls, average="macro", zero_division=0.0))
        f1_b = float(f1_score(y, pb[s_i], labels=all_cls, average="macro", zero_division=0.0))
        seed_diffs[s_i] = f1_a - f1_b

        y_d = y[draws]
        a_d = pa[s_i][draws]
        b_d = pb[s_i][draws]
        f1_a_b = np.zeros(n_boot, dtype=np.float64)
        f1_b_b = np.zeros(n_boot, dtype=np.float64)
        for c in range(n_classes):
            yc = y_d == c
            ac = a_d == c
            bc = b_d == c
            tp_a = np.sum(yc & ac, axis=1)
            den_a = np.sum(yc, axis=1) + np.sum(ac, axis=1)
            f1_a_b += np.where(den_a > 0, (2.0 * tp_a) / np.maximum(den_a, 1), 0.0) / n_classes
            tp_b = np.sum(yc & bc, axis=1)
            den_b = np.sum(yc, axis=1) + np.sum(bc, axis=1)
            f1_b_b += np.where(den_b > 0, (2.0 * tp_b) / np.maximum(den_b, 1), 0.0) / n_classes
        boot_diffs += (f1_a_b - f1_b_b) / n_seeds

    return {
        "diff": float(seed_diffs.mean() * scale),
        "ci95": np.quantile(boot_diffs * scale, [0.025, 0.975]).tolist(),
        "by_seed": (seed_diffs * scale).tolist(),
        "n_queries": int(len(y)),
    }


def _snap_near_ties(values: np.ndarray, tol: float) -> np.ndarray:
    """Snap values within ``tol`` (chained in sorted order) to exact equality.

    Prevents IEEE-754 1-ULP rounding artifacts (e.g. ``1.4e-14`` at scale 100)
    from artificially breaking exact rational ties in rank correlations.
    """
    arr = np.asarray(values, dtype=np.float64).copy()
    if len(arr) < 2 or tol <= 0.0:
        return arr
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    n = len(sorted_vals)
    i = 0
    while i < n:
        j = i + 1
        while j < n and (sorted_vals[j] - sorted_vals[j - 1]) <= tol:
            j += 1
        if j - i > 1:
            arr[order[i:j]] = float(np.mean(sorted_vals[i:j]))
        i = j
    return arr


def rank_agreement(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    tie_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute Spearman rho, Kendall tau-b, concordant/discordant pairs, and LOO range."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = _snap_near_ties(a[mask], tie_tol), _snap_near_ties(b[mask], tie_tol)
    n = len(a)
    if n < 2 or np.ptp(a) <= tie_tol or np.ptp(b) <= tie_tol:
        return {
            "n": int(n),
            "spearman_rho": float("nan"),
            "kendall_tau_b": float("nan"),
            "concordant": 0,
            "discordant": 0,
            "ties": int(n * (n - 1) // 2),
            "loo_spearman_min": float("nan"),
            "loo_spearman_max": float("nan"),
            "loo_kendall_min": float("nan"),
            "loo_kendall_max": float("nan"),
        }

    rho = float(spearmanr(a, b).statistic)
    tau = float(kendalltau(a, b, variant="b").statistic)
    conc = disc = ties = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = a[i] - a[j]
            db = b[i] - b[j]
            prod = da * db
            if abs(da) <= tie_tol or abs(db) <= tie_tol:
                ties += 1
            elif prod > 0:
                conc += 1
            else:
                disc += 1

    loo_rhos: list[float] = []
    loo_taus: list[float] = []
    if n >= 4:
        for drop in range(n):
            keep = np.arange(n) != drop
            if np.ptp(a[keep]) > tie_tol and np.ptp(b[keep]) > tie_tol:
                loo_rhos.append(float(spearmanr(a[keep], b[keep]).statistic))
                loo_taus.append(float(kendalltau(a[keep], b[keep], variant="b").statistic))

    return {
        "n": int(n),
        "spearman_rho": rho,
        "kendall_tau_b": tau,
        "concordant": int(conc),
        "discordant": int(disc),
        "ties": int(ties),
        "loo_spearman_min": float(min(loo_rhos)) if loo_rhos else float("nan"),
        "loo_spearman_max": float(max(loo_rhos)) if loo_rhos else float("nan"),
        "loo_kendall_min": float(min(loo_taus)) if loo_taus else float("nan"),
        "loo_kendall_max": float(max(loo_taus)) if loo_taus else float("nan"),
    }


def chance_multi_positive_map(class_counts: dict[int, int], *, k: int = 10) -> dict[str, float]:
    """Compute exact random-ranking expected micro and macro mAP@K under uniform ties."""
    total = sum(class_counts.values())
    if total == 0:
        return {"micro_map": float("nan"), "macro_map": float("nan")}
    per_class: dict[int, float] = {}
    for c, m in class_counts.items():
        if m <= 0:
            continue
        k_eff = min(k, total)
        denom = float(min(k_eff, m))
        p_single = m / total
        p_pair = (m * (m - 1)) / (total * (total - 1)) if total > 1 else 0.0
        ap = sum((p_single + (j - 1.0) * p_pair) / float(j) for j in range(1, k_eff + 1)) / denom
        per_class[c] = float(ap)
    macro = float(np.mean(list(per_class.values())))
    micro = float(sum(per_class[c] * class_counts[c] for c in per_class) / total)
    return {"micro_map": micro, "macro_map": macro}
