"""Unit & regression tests for Vision-P0 spectral audit (zero HF downloads, pure synthetic CPU)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.covariance import LedoitWolf

from benchmarks.vision.p0_spectral_audit import (
    _within_class_permutation,
    build_transform_specs,
    compute_spectrum_stats,
    eval_cross_model_alignment,
    eval_knn_joint,
    eval_nearest_centroid,
    eval_ridge_classifier_gcv,
    fit_cw_ledoit_wolf,
    fit_ledoit_wolf_zca,
    fit_tikhonov_zca,
    paired_bootstrap_ci,
    paired_bootstrap_f1_delta_ci,
    score_retrieval_fp64,
)


def test_tikhonov_zca_exact_formula_and_inverse() -> None:
    rng = np.random.default_rng(123)
    x = rng.standard_normal((256, 32)) * np.linspace(0.2, 5.0, 32)
    mu, w, w_inv, rho = fit_tikhonov_zca(x, eta=0.7)
    assert mu.shape == (1, 32)
    assert w.shape == (32, 32)
    assert np.isclose(rho, 0.7 / 1.7)
    np.testing.assert_allclose(w, w.T, atol=1e-12)
    np.testing.assert_allclose(w @ w_inv, np.eye(32), atol=1e-11)

    xc = x - mu
    cov = (xc.T @ xc) / len(x)
    mu_iso = float(np.trace(cov) / 32)
    lhs = (w @ w) @ (cov + 0.7 * mu_iso * np.eye(32))
    np.testing.assert_allclose(lhs, np.eye(32), atol=1e-10)


def test_ledoit_wolf_matches_sklearn_exact_parity() -> None:
    rng = np.random.default_rng(456)
    x = rng.standard_normal((160, 24)) * np.linspace(0.5, 3.0, 24) + 2.5
    mu, w, w_inv, alpha = fit_ledoit_wolf_zca(x)
    lw = LedoitWolf(assume_centered=False).fit(x)
    assert np.isclose(alpha, float(lw.shrinkage_), atol=1e-12)
    np.testing.assert_allclose(w @ w_inv, np.eye(24), atol=1e-11)
    # Check W^{-2} == lw.covariance_
    np.testing.assert_allclose(w_inv @ w_inv, lw.covariance_, atol=1e-10)


def test_cw_uses_clean_train_mean_not_shifted_crop_mean() -> None:
    rng = np.random.default_rng(789)
    h_clean = rng.standard_normal((200, 16)) + 1.0
    # Crops systematically shifted by +5.0 relative to clean embeddings
    h1 = h_clean + 5.0 + 0.1 * rng.standard_normal(h_clean.shape)
    h2 = h_clean + 5.0 + 0.1 * rng.standard_normal(h_clean.shape)
    mu_c, w_cw, w_cw_inv, alpha_cw, diff_rel = fit_cw_ledoit_wolf(h_clean, h1, h2)
    assert 0.0 <= alpha_cw <= 1.0
    assert diff_rel < 0.25
    np.testing.assert_allclose(w_cw @ w_cw_inv, np.eye(16), atol=1e-10)
    z_clean = (h_clean - mu_c) @ w_cw
    # Clean embeddings MUST remain zero-mean after whitening!
    np.testing.assert_allclose(z_clean.mean(axis=0), np.zeros(16), atol=1e-12)


def test_retrieval_tie_safe_collapsed_zero_and_nan() -> None:
    # All-zero or constant collapsed embeddings must yield 1/N (chance), NEVER 1.0
    zeros = np.zeros((25, 16), dtype=np.float64)
    m_z, _ = score_retrieval_fp64(zeros, zeros)
    assert np.isclose(m_z["r1"], 1.0 / 25.0, atol=1e-5)
    assert np.isclose(m_z["r10"], 10.0 / 25.0, atol=1e-5)
    assert m_z["tie_rate"] == 1.0
    assert m_z["zero_norm_pred"] == 25

    const = np.ones((20, 8), dtype=np.float64)
    m_c, _ = score_retrieval_fp64(const, const)
    assert np.isclose(m_c["r1"], 1.0 / 20.0, atol=1e-5)

    # Non-finite input must fail closed
    bad = np.ones((10, 4), dtype=np.float64)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        score_retrieval_fp64(bad, np.ones((10, 4)))


def test_ridge_gcv_scale_invariance_and_noncontiguous_labels() -> None:
    rng = np.random.default_rng(101)
    # Noncontiguous class labels {10, 20, 50}
    classes = np.array([10, 20, 50], dtype=np.int64)
    centers = rng.standard_normal((3, 20)) * 3.0
    y_tr = np.repeat(classes, 40)
    y_ev = np.repeat(classes, 15)
    x_tr = centers[np.repeat(np.arange(3), 40)] + 0.5 * rng.standard_normal((120, 20))
    x_ev = centers[np.repeat(np.arange(3), 15)] + 0.5 * rng.standard_normal((45, 20))

    m1 = eval_ridge_classifier_gcv(x_tr, y_tr, x_ev, y_ev, classes=classes, minority_class=50)
    m_small = eval_ridge_classifier_gcv(x_tr * 1e-4, y_tr, x_ev * 1e-4, y_ev, classes=classes, minority_class=50)
    m_large = eval_ridge_classifier_gcv(x_tr * 1e4, y_tr, x_ev * 1e4, y_ev, classes=classes, minority_class=50)
    assert m1["acc"] == m_small["acc"] == m_large["acc"]
    assert not m1["alpha_at_boundary"]
    assert m1["minority_recall"] > 0.9

    knn_res, p_k = eval_knn_joint(x_tr, y_tr, x_ev, y_ev, classes=classes, k=10, minority_class=50)
    cent_m, p_c = eval_nearest_centroid(x_tr, y_tr, x_ev, y_ev, classes=classes, minority_class=50)
    assert knn_res["knn20"]["acc"] > 0.95 and knn_res["knn1"]["acc"] > 0.95
    assert cent_m["minority_f1"] > 0.9
    ci_acc = paired_bootstrap_ci((p_k == y_ev).astype(float) - (p_c == y_ev).astype(float), n_boot=200)
    assert ci_acc["ci95_lo"] <= ci_acc["mean"] <= ci_acc["ci95_hi"]
    ci_f1 = paired_bootstrap_f1_delta_ci(y_ev, p_k, p_c, classes=classes, minority_class=50, n_boot=100)
    assert "delta_minority_f1" in ci_f1


def test_alignment_square_rectangular_shuffled_null_and_eval_isolation() -> None:
    rng = np.random.default_rng(202)
    n_cls, per_cls, d = 5, 40, 24
    centers = rng.standard_normal((n_cls, d)) * 3.0
    y_tr = np.repeat(np.arange(n_cls), per_cls)
    y_ev = np.repeat(np.arange(n_cls), 16)
    x_tr = centers[y_tr] + 0.4 * rng.standard_normal((len(y_tr), d))
    x_ev = centers[y_ev] + 0.4 * rng.standard_normal((len(y_ev), d))

    # 1. Square orthogonal rotation + shared-gallery back-projection
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    y_tr_emb = x_tr @ q + 1.5
    y_ev_emb = x_ev @ q + 1.5
    al1 = eval_cross_model_alignment(
        x_tr, x_ev, y_tr_emb, y_ev_emb,
        y_tr_labels=y_tr, y_ev_labels=y_ev,
        anchor_idx=np.arange(len(x_tr)),
        return_fit_params=True,
    )
    assert al1["procrustes"]["r1"] == 1.0
    assert al1["procrustes"]["mean_cos"] > 0.9999
    assert not al1["nonunique_procrustes"]

    # 2. Strict eval-mutation isolation: changing x_ev & y_ev MUST NOT alter Q or W_ridge
    al2 = eval_cross_model_alignment(
        x_tr, x_ev * 99.0 + 7.0, y_tr_emb, y_ev_emb * -3.0,
        y_tr_labels=y_tr, y_ev_labels=y_ev,
        anchor_idx=np.arange(len(x_tr)),
        return_fit_params=True,
    )
    np.testing.assert_allclose(al1["_fit_params"]["Q"], al2["_fit_params"]["Q"], atol=1e-12)
    np.testing.assert_allclose(al1["_fit_params"]["W_ridge"], al2["_fit_params"]["W_ridge"], atol=1e-12)
    assert al1["_fit_params"]["best_alpha"] == al2["_fit_params"]["best_alpha"]

    # 3. Rectangular 16 -> 24 Procrustes (like 256d Z_head -> 384d H)
    q_rect, _ = np.linalg.qr(rng.standard_normal((24, 16)))  # (24, 16) -> q_rect.T is (16, 24)
    x_tr_16 = x_tr[:, :16]
    x_ev_16 = x_ev[:, :16]
    y_tr_24 = x_tr_16 @ q_rect.T
    y_ev_24 = x_ev_16 @ q_rect.T
    al_rect = eval_cross_model_alignment(
        x_tr_16, x_ev_16, y_tr_24, y_ev_24,
        y_tr_labels=y_tr, y_ev_labels=y_ev, anchor_idx=np.arange(len(x_tr)),
    )
    assert al_rect["d_source"] == 16 and al_rect["d_target"] == 24
    assert al_rect["procrustes"]["r1"] == 1.0

    # 4. Global shuffled-anchor null drops near chance
    perm = rng.permutation(len(x_tr))
    al_null = eval_cross_model_alignment(
        x_tr, x_ev, y_tr_emb, y_ev_emb,
        y_tr_labels=y_tr, y_ev_labels=y_ev,
        anchor_idx=np.arange(len(x_tr)), anchor_target_perm=perm,
    )
    assert al_null["procrustes"]["r1"] < 0.15

    # 5. Within-class shuffle preserves class labels on every position
    wperm = _within_class_permutation(y_tr, rng)
    np.testing.assert_array_equal(y_tr[wperm], y_tr)


def test_zero_variance_spectrum_and_shared_transform_specs() -> None:
    zero_spec = compute_spectrum_stats(np.ones((20, 8), dtype=np.float64))
    assert zero_spec["zero_variance"] is True
    assert zero_spec["top1_eig_share"] is None

    rng = np.random.default_rng(303)
    h_tr = rng.standard_normal((120, 32))
    z_tr = rng.standard_normal((120, 16))
    specs, meta = build_transform_specs(h_tr, z_tr=z_tr)
    assert "H_pca256_centered" in specs and "Z_head_tikh_eta0p7" in specs
    assert meta["d_h"] == 32 and meta["d_z"] == 16
    assert specs["H_pca256_centered"].apply(h_tr).shape == (120, 16)
