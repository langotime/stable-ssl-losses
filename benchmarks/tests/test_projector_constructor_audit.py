"""CPU unit tests for reconciled Stage 1 projector constructor audit primitives."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from benchmarks.text.gradient_gallery import gallery as hard_gallery
from benchmarks.text.projector_constructor_audit import (
    apply_center_only,
    apply_centered_ridge,
    apply_common_rank_procrustes,
    apply_zca,
    centered_trace_gram,
    compute_catch22_fft_features,
    compute_random_init_ts_features,
    exact_tie_aware_mrr,
    fit_center_only,
    fit_centered_cv_ridge,
    fit_common_rank_procrustes,
    fit_contrastive_probe,
    fit_zca_ledoit_wolf,
    mutual_knn,
    reconstruct_head_from_state_dict,
    score_hard_gallery_directional,
    stratified_block_bootstrap,
    unbiased_cka,
    verify_gallery_foils,
)


def test_gallery_foil_factor_order_exact() -> None:
    h_dev = verify_gallery_foils(hard_gallery("dev"))
    h_held = verify_gallery_foils(hard_gallery("heldout"))
    assert len(h_dev) == 64 and h_dev != h_held


def test_exact_tie_aware_mrr() -> None:
    # Two tied for first place -> expected reciprocal rank = (1/1 + 1/2)/2 = 0.75
    mrr = exact_tie_aware_mrr(np.array([0, 1, 0]), np.array([2, 2, 1]))
    np.testing.assert_allclose(mrr, [0.75, (1 / 2 + 1 / 3) / 2, 1.0], atol=1e-12)


def test_center_and_zca_ledoit_wolf() -> None:
    rng = np.random.default_rng(74)
    x = rng.normal(size=(128, 16)) @ np.diag(np.linspace(0.2, 5.0, 16)) + 3.0
    mu_c = fit_center_only(x)
    xc = apply_center_only(x, mu_c)
    assert np.allclose(xc.mean(axis=0), 0.0, atol=1e-5)

    mu, w, shrink = fit_zca_ledoit_wolf(x)
    assert np.allclose(w, w.T, atol=1e-6)
    assert 0.0 <= shrink <= 1.0
    z = apply_zca(x, mu, w)
    assert z.shape == (128, 16) and np.isfinite(z).all()


def test_common_rank_procrustes_rectangular_exact_orthogonal() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(96, 20))
    # Embed into 12-dim subspace via random orthonormal columns
    q_sub, _ = np.linalg.qr(rng.normal(size=(20, 12)))
    y = x @ q_sub
    proc = fit_common_rank_procrustes(x, y)
    assert proc["retained_rank"] == 12
    # Q must be strictly square orthogonal
    q = proc["q"]
    assert q.shape == (12, 12)
    np.testing.assert_allclose(q.T @ q, np.eye(12), atol=1e-10)
    px, py = apply_common_rank_procrustes(x, y, proc)
    assert px.shape == (96, 12) and py.shape == (96, 12)


def test_centered_cv_ridge_extended_grid_and_boundary_flags() -> None:
    rng = np.random.default_rng(13)
    x = rng.normal(size=(60, 12))
    y = x + 0.01 * rng.normal(size=(60, 12))
    groups = [f"g{i // 2}" for i in range(60)]
    pack = fit_centered_cv_ridge(x, y, groups, select_k=1)
    assert "at_lower_bound" in pack and "at_upper_bound" in pack
    pc, pu = apply_centered_ridge(x, pack)
    assert pc.shape == y.shape and pu.shape == y.shape


def test_head_reconstruction_strict_and_fails_closed() -> None:
    with pytest.raises(ValueError, match="empty head_state"):
        reconstruct_head_from_state_dict("mlp_raw", {})

    mlp = nn.Sequential(
        nn.Linear(16, 32, bias=False),
        nn.LayerNorm(32),
        nn.GELU(),
        nn.Linear(32, 32, bias=False),
        nn.LayerNorm(32),
        nn.GELU(),
        nn.Linear(32, 8),
    ).eval()
    rebuilt = reconstruct_head_from_state_dict("mlp_raw", mlp.state_dict())
    x = torch.randn(5, 16)
    torch.testing.assert_close(mlp(x), rebuilt(x))

    bn_mlp = nn.Sequential(
        nn.Linear(16, 24, bias=False),
        nn.BatchNorm1d(24),
        nn.GELU(),
        nn.Linear(24, 8),
    ).eval()
    rebuilt_bn = reconstruct_head_from_state_dict("mlp_bn", bn_mlp.state_dict())
    torch.testing.assert_close(bn_mlp(x), rebuilt_bn(x))


def test_matched_contrastive_probes_and_ts_controls() -> None:
    rng = np.random.default_rng(42)
    a = rng.normal(size=(40, 16))
    b = a + 0.05 * rng.normal(size=(40, 16))
    groups = [f"g{i // 2}" for i in range(40)]

    lin_t2p, lin_p2t = fit_contrastive_probe(a, b, groups, kind="linear", max_epochs=3)
    mlp_t2p, mlp_p2t = fit_contrastive_probe(
        a, b, groups, kind="mlp", max_epochs=3, hidden_dim=16
    )
    t_in = torch.as_tensor(a, dtype=torch.float32)
    assert lin_t2p(t_in).shape == (40, 16) and lin_p2t(t_in).shape == (40, 16)
    assert mlp_t2p(t_in).shape == (40, 16) and mlp_p2t(t_in).shape == (40, 16)

    sig = rng.normal(size=(16, 512)).astype(np.float32)
    c22, meta = compute_catch22_fft_features(sig, require_pycatch22=False)
    rnd = compute_random_init_ts_features(sig)
    assert c22.shape[0] == 16 and meta["feature_dim"] == c22.shape[1]
    assert rnd.shape == (16, 256) and np.isfinite(rnd).all()

    foils = [[(i ^ (1 << bit)) % 40 for bit in range(5)] for i in range(40)]
    blocks = [i // 8 for i in range(40)]
    sim = (a / np.linalg.norm(a, axis=1, keepdims=True)) @ (
        b / np.linalg.norm(b, axis=1, keepdims=True)
    ).T
    out = score_hard_gallery_directional(sim, sim.T, foils, blocks)
    assert out["r_at_1"] > 0.9 and out["foil_acc_overall"] > 0.9

    ci = stratified_block_bootstrap(
        out["_per_row_r1"], np.asarray(blocks), np.zeros(40, dtype=np.int64)
    )
    assert ci["ci95_lo"] <= ci["mean"] <= ci["ci95_hi"]
    assert unbiased_cka(a, b) > 0.9 and mutual_knn(a, b, k=5) > 0.5
    kh = centered_trace_gram(a)
    np.testing.assert_allclose(np.trace(kh), 1.0, atol=1e-10)
