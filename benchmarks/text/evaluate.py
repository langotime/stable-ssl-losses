"""Pure-text and frozen-anchor cross-modal evaluation for Multi-View Text SSL."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from benchmarks.common.runtime import compute_rankme_and_pr


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return x64 / np.maximum(np.linalg.norm(x64, axis=1, keepdims=True), eps)


def _csls_scores(queries: np.ndarray, gallery: np.ndarray, *, csls_k: int) -> np.ndarray:
    q = _l2_normalize(queries)
    g = _l2_normalize(gallery)
    n_q, n_g = q.shape[0], g.shape[0]
    if n_q != n_g:
        raise ValueError(f"Expected 1-to-1 matched query/gallery rows, got {n_q} vs {n_g}")

    sims = q @ g.T  # (N, N)
    k_csls = min(int(csls_k), n_g)
    r_q = np.partition(sims, kth=n_g - k_csls, axis=1)[:, -k_csls:].mean(axis=1, keepdims=True)
    r_g = np.partition(sims, kth=n_q - k_csls, axis=0)[-k_csls:, :].mean(axis=0, keepdims=True)
    return 2.0 * sims - r_q - r_g


def compute_csls_r10(
    queries: np.ndarray,
    gallery: np.ndarray,
    *,
    csls_k: int = 10,
    top_k: int = 10,
) -> dict[str, float]:
    """Compute CSLS Recall@10 and exact chance rate (top_k / N_gallery)."""
    csls = _csls_scores(queries, gallery, csls_k=csls_k)
    n_q, n_g = csls.shape
    k_eff = min(int(top_k), n_g)
    topk = np.argpartition(-csls, kth=k_eff - 1, axis=1)[:, :k_eff]
    targets = np.arange(n_q)[:, None]
    r_at_k = float((topk == targets).any(axis=1).mean())
    r_at_1 = float((csls.argmax(axis=1) == np.arange(n_q)).mean())
    return {
        f"r_at_{k_eff}": r_at_k,
        "r_at_1": r_at_1,
        "gallery_size": int(n_g),
        f"chance_r_at_{k_eff}": float(k_eff / max(n_g, 1)),
    }


def evaluate_pure_text(
    emb_view_a: np.ndarray,
    emb_view_b: np.ndarray,
    *,
    texts_a: list[str] | None = None,
    texts_b: list[str] | None = None,
) -> dict[str, Any]:
    """Pure text-only evaluation (zero time-series anchors required).

    Measures cross-register / paraphrase retrieval R@10 (with explicit chance rate),
    representation geometry (RankMe, PR_c), and optional Bag-of-Words TF-IDF control.
    """
    ret = compute_csls_r10(emb_view_a, emb_view_b)
    geom = compute_rankme_and_pr(emb_view_a)
    out: dict[str, Any] = {
        "text_to_text_retrieval": ret,
        "geometry": geom,
    }
    if texts_a is not None and texts_b is not None:
        vec = TfidfVectorizer(max_features=4096)
        vec.fit(texts_a + texts_b)
        bow_a = vec.transform(texts_a).toarray()
        bow_b = vec.transform(texts_b).toarray()
        out["control_bow_tfidf"] = compute_csls_r10(bow_a, bow_b)
    return out


def _fit_orthogonal_procrustes(x_src: np.ndarray, y_tgt: np.ndarray) -> np.ndarray:
    """Solve min_Q ||X Q - Y||_F s.t. Q^T Q = I in float64."""
    m = x_src.T @ y_tgt
    u, _, vt = np.linalg.svd(m, full_matrices=False)
    return u @ vt


def evaluate_crossmodal_r10(
    *,
    text_fit: np.ndarray,
    anchor_fit: np.ndarray,
    text_val: np.ndarray,
    anchor_val: np.ndarray,
    text_test: np.ndarray,
    anchor_test: np.ndarray,
    map_type: str = "ridge",
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
) -> dict[str, Any]:
    """Fit a linear map on paired fit splits, select alpha on val, score locked test R@10.

    Explicitly records pair budgets, map type, gallery size, and exact chance rate so
    cross-modal alignment pairs are never conflated with zero-pair encoder training.
    """
    x_fit = _l2_normalize(text_fit)
    y_fit = _l2_normalize(anchor_fit)
    x_val = _l2_normalize(text_val)
    y_val = _l2_normalize(anchor_val)
    x_test = _l2_normalize(text_test)
    y_test = _l2_normalize(anchor_test)

    if map_type == "procrustes":
        if x_fit.shape[1] != y_fit.shape[1]:
            raise ValueError(
                f"Procrustes requires matched dims; got text={x_fit.shape[1]} vs anchor={y_fit.shape[1]}"
            )
        q = _fit_orthogonal_procrustes(x_fit, y_fit)
        pred_test = x_test @ q
        selected_alpha: float | None = None
    elif map_type == "ridge":
        best_alpha, best_val_r10 = alphas[0], -1.0
        for alpha in alphas:
            reg = Ridge(alpha=float(alpha), fit_intercept=True)
            reg.fit(x_fit, y_fit)
            val_scores = compute_csls_r10(reg.predict(x_val), y_val)
            score = next(v for k, v in val_scores.items() if k.startswith("r_at_") and k != "r_at_1")
            if score > best_val_r10:
                best_val_r10 = score
                best_alpha = float(alpha)
        final_reg = Ridge(alpha=best_alpha, fit_intercept=True)
        final_reg.fit(x_fit, y_fit)
        pred_test = final_reg.predict(x_test)
        selected_alpha = best_alpha
    else:
        raise ValueError(f"Unsupported map_type={map_type!r}; expected 'ridge' or 'procrustes'")

    test_ret = compute_csls_r10(pred_test, y_test)
    return {
        "map_type": map_type,
        "selected_alpha": selected_alpha,
        "pair_budget": {
            "fit_pairs": int(x_fit.shape[0]),
            "val_pairs": int(x_val.shape[0]),
            "test_gallery": int(x_test.shape[0]),
        },
        **test_ret,
    }
