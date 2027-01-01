"""Fast CPU tests for benchmarks/analysis/unimodal_proxies.py."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from sklearn.linear_model import Ridge

from benchmarks.analysis.task_vs_modality import fit_cw_whitener, l2_normalize_rows
from benchmarks.analysis.unimodal_proxies import (
    PUBLISHED_EXT_RIDGE_ALPHA_GRID,
    PUBLISHED_ORIG_RIDGE_ALPHA_GRID,
    apply_unimodal_preprocessing,
    cka_rbf_fixed_omega,
    fit_eval_ridge_retrieval,
    fit_multiview_cw_whitener,
    fit_tikhonov_zca,
    mutual_knn_with_tie_diag,
    rank_agreement_stats,
    unbiased_linear_cka,
    unimodal_aug_gap_proxy,
    unimodal_ccpr_proxy,
    unimodal_infonce_proxy,
    unimodal_mmse_lw_proxy,
    unimodal_trivial_baselines,
)
from benchmarks.common.runtime import compute_rankme_and_pr
from benchmarks.examples.unimodal_proxies import _nan_safe_pick
from benchmarks.text.paired import recall as paired_recall
from losses import CCPRLoss, InfoNCELoss, MMSELWLoss


def test_cw_whitener_v2_matches_task_vs_modality() -> None:
    rng = np.random.default_rng(7)
    x0 = rng.normal(size=(64, 16))
    x1 = x0 + 0.25 * rng.normal(size=(64, 16))
    m1, w1, a1, mu1 = fit_cw_whitener(x0, x1)
    m2, w2, a2, mu2 = fit_multiview_cw_whitener(np.stack([x0, x1], axis=0))
    assert np.allclose(m1, m2, atol=1e-12)
    assert np.allclose(w1, w2, atol=1e-10)
    assert math.isclose(a1, a2, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(mu1, mu2, rel_tol=1e-12, abs_tol=1e-12)


def test_chunked_infonce_and_aug_gap_match_torch_and_dense() -> None:
    rng = np.random.default_rng(42)
    views = rng.normal(size=(3, 40, 12))
    views[1] = views[0] + 0.1 * rng.normal(size=(40, 12))
    views[2] = views[0] + 0.1 * rng.normal(size=(40, 12))

    # InfoNCE exact parity with PyTorch InfoNCELoss across chunk sizes
    res_small = unimodal_infonce_proxy(views, tau=0.1, chunk_size=7)
    res_large = unimodal_infonce_proxy(views, tau=0.1, chunk_size=256)
    torch_loss = float(InfoNCELoss(temperature=0.1)(torch.tensor(views, dtype=torch.float32)).item())
    assert math.isclose(res_small["loss"], res_large["loss"], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res_small["loss"], torch_loss, rel_tol=1e-5, abs_tol=1e-5)

    # CCPR exact parity with PyTorch CCPRLoss
    res_ccpr = unimodal_ccpr_proxy(views, floor="exact_b1")
    torch_ccpr = float(
        CCPRLoss(floor="exact_b1", p=0.5)(torch.tensor(views, dtype=torch.float32)).item()
    )
    assert math.isclose(res_ccpr["ccpr"], torch_ccpr, rel_tol=1e-5, abs_tol=1e-5)

    # MMSE-LW exact parity with PyTorch MMSELWLoss
    res_mmse = unimodal_mmse_lw_proxy(views)
    torch_mmse = float(MMSELWLoss(shrink=True)(torch.tensor(views, dtype=torch.float32)).item())
    assert math.isclose(res_mmse["mmse_lw"], torch_mmse, rel_tol=1e-4, abs_tol=1e-4)

    # Aug gap exact parity across chunk sizes + exact ceiling
    g1 = unimodal_aug_gap_proxy(views, omega=1.0, chunk_size=9)
    g2 = unimodal_aug_gap_proxy(views, omega=1.0, chunk_size=256)
    assert math.isclose(g1["aug_gap_ratio"], g2["aug_gap_ratio"], rel_tol=1e-12)
    assert math.isclose(g1["sigma_x"], g2["sigma_x"], rel_tol=1e-12)
    assert g1["sigma_x"] <= g1["sigma_x_ceiling"] + 1e-12


def test_fit_views_required_for_non_raw_preprocessing() -> None:
    rng = np.random.default_rng(1)
    v = rng.normal(size=(2, 20, 8))
    for mode in ("centered", "tikhonov_zca", "cw_whiten"):
        with pytest.raises(ValueError, match="fit_views"):
            apply_unimodal_preprocessing(v, preprocessing=mode, fit_views=None)


def test_constant_collapse_returns_nan_and_degenerate_flag() -> None:
    const = np.ones((2, 16, 8), dtype=np.float64) * 3.0
    cent, _ = apply_unimodal_preprocessing(const, preprocessing="centered", fit_views=const)
    assert unimodal_infonce_proxy(cent)["is_degenerate"] is True
    assert math.isnan(unimodal_infonce_proxy(cent)["loss"])
    assert unimodal_ccpr_proxy(cent)["is_degenerate"] is True
    assert unimodal_mmse_lw_proxy(cent)["is_degenerate"] is True
    assert unimodal_aug_gap_proxy(cent)["is_degenerate"] is True


def test_tikhonov_zca_tall_and_wide_match() -> None:
    rng = np.random.default_rng(9)
    x_wide = rng.normal(size=(10, 24))
    mu, w, _ = fit_tikhonov_zca(x_wide, eta=0.7)
    assert w.shape == (24, 24)
    assert np.allclose(w, w.T, atol=1e-12)
    xc = x_wide - mu[None, :]
    cov = (xc.T @ xc) / len(x_wide)
    mu_t = np.trace(cov) / 24.0
    evals, evecs = np.linalg.eigh(cov + 0.7 * mu_t * np.eye(24))
    w_ref = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
    assert np.allclose(w, w_ref, atol=1e-10)


def test_cross_modal_and_rank_helpers() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 10))
    q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
    y = x @ q
    mknn, ties = mutual_knn_with_tie_diag(x, y, k=10)
    assert math.isclose(mknn, 1.0, abs_tol=1e-12)
    assert ties == 0.0
    assert math.isclose(cka_rbf_fixed_omega(x, y, omega=1.0), 1.0, abs_tol=1e-12)
    assert math.isclose(unbiased_linear_cka(x, y), 1.0, abs_tol=1e-12)

    st = rank_agreement_stats(np.arange(12.0), np.arange(12.0), n_boot=200)
    assert math.isclose(st["spearman"], 1.0)
    assert st["concordant"] == 66 and st["discordant"] == 0


def test_published_ridge_retrieval_exact_parity_with_paired_py() -> None:
    rng = np.random.default_rng(123)
    x_fit = rng.normal(size=(80, 16)) + 2.5
    x_val = rng.normal(size=(40, 16)) + 2.5
    x_test = rng.normal(size=(40, 16)) + 2.5
    w_true = rng.normal(size=(16, 12))
    y_fit = x_fit @ w_true + 0.3 * rng.normal(size=(80, 12)) - 1.2
    y_val = x_val @ w_true + 0.3 * rng.normal(size=(40, 12)) - 1.2
    y_test = x_test @ w_true + 0.3 * rng.normal(size=(40, 12)) - 1.2
    scopes = ["familiar"] * 20 + ["novel"] * 20

    res = fit_eval_ridge_retrieval(
        x_fit,
        x_val,
        x_test,
        y_fit,
        y_val,
        y_test,
        alpha_grid=PUBLISHED_EXT_RIDGE_ALPHA_GRID,
        scopes_test=np.asarray(scopes, dtype=object),
    )

    xf_n, xv_n, xt_n = map(l2_normalize_rows, (x_fit, x_val, x_test))
    yf_n, yv_n, yt_n = map(l2_normalize_rows, (y_fit, y_val, y_test))
    best_s = -1.0
    best_m = None
    for a in PUBLISHED_EXT_RIDGE_ALPHA_GRID:
        m = Ridge(alpha=a, fit_intercept=True, solver="cholesky").fit(xf_n, yf_n)
        s = paired_recall(m.predict(xv_n), yv_n, scopes)["r_at_10"]
        if s > best_s:
            best_s = s
            best_m = m
    assert best_m is not None
    ref = paired_recall(best_m.predict(xt_n), yt_n, scopes)
    assert res["best_alpha"] == best_m.alpha
    assert math.isclose(res["val_r10"], best_s, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res["r10_all"], ref["r_at_10"], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res["r10_fam"], ref["familiar"]["r_at_10"], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res["r10_nov"], ref["novel"]["r_at_10"], rel_tol=1e-12, abs_tol=1e-12)
    assert PUBLISHED_ORIG_RIDGE_ALPHA_GRID == (0.1, 1.0, 10.0, 100.0, 1000.0)


def test_rankme_matches_runtime_singular_value_definition() -> None:
    rng = np.random.default_rng(19)
    views = rng.normal(size=(2, 64, 16))
    views[0] = views[0] @ np.diag(np.geomspace(10.0, 0.05, 16)) + 3.0
    triv = unimodal_trivial_baselines(views)
    ref = compute_rankme_and_pr(views[0])
    assert math.isclose(triv["rankme"], ref["rankme"], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(triv["pr"], ref["pr_c"], rel_tol=1e-12, abs_tol=1e-12)


def test_mmse_lw_small_scale_invariance_and_torch_parity() -> None:
    rng = np.random.default_rng(31)
    views = rng.normal(size=(2, 20, 8))
    r1 = unimodal_mmse_lw_proxy(views)
    r_small = unimodal_mmse_lw_proxy(views * 1e-4)
    torch_ref = float(MMSELWLoss(shrink=True)(torch.tensor(views * 1e-4, dtype=torch.float64)).item())
    assert math.isclose(r1["mmse_lw"], r_small["mmse_lw"], rel_tol=1e-10, abs_tol=1e-10)
    assert math.isclose(r1["alpha_lw"], r_small["alpha_lw"], rel_tol=1e-10, abs_tol=1e-10)
    # MMSELWLoss returns a float32 scalar (~1e-7 rounding vs fp64)
    assert math.isclose(r_small["mmse_lw"], torch_ref, rel_tol=1e-6, abs_tol=1e-6)


def test_aug_gap_tiny_omega_cancellation_free() -> None:
    u = np.array([np.eye(2), np.eye(2)], dtype=np.float64)
    res = unimodal_aug_gap_proxy(u, omega=1e-9, chunk_size=1)
    assert not res["is_degenerate"]
    assert res["sigma_x"] <= res["sigma_x_ceiling"] + 1e-18
    assert math.isclose(res["aug_gap_ratio"], 1.0, rel_tol=1e-6, abs_tol=1e-6)


def test_input_validation_and_nan_safe_layer_pick() -> None:
    v = np.random.default_rng(5).normal(size=(2, 10, 4))
    for bad_c in (0, -4, True):
        with pytest.raises(ValueError, match="chunk_size"):
            unimodal_infonce_proxy(v, chunk_size=bad_c)
        with pytest.raises(ValueError, match="chunk_size"):
            unimodal_aug_gap_proxy(v, chunk_size=bad_c)
    with pytest.raises(ValueError, match="floor"):
        unimodal_ccpr_proxy(v, floor="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1 <= k < N"):
        mutual_knn_with_tie_diag(v[0], v[1], k=10)

    ld = {
        "layer4": {"val_infonce_cw": float("nan")},
        "layer8": {"val_infonce_cw": 2.5},
        "layer12": {"val_infonce_cw": 1.2},
    }
    pick, tied = _nan_safe_pick(ld, "val_infonce_cw", mode="min")
    assert pick == "layer12" and not tied
    ld_all_nan = {k: {"val_infonce_cw": float("nan")} for k in ("layer4", "layer8", "layer12")}
    assert _nan_safe_pick(ld_all_nan, "val_infonce_cw", mode="min") == (None, False)
