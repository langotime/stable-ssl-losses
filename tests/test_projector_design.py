"""Numerical verification of Lean ConstructorLaws and unit tests for design_projector."""

from __future__ import annotations

import math

import pytest
import torch

from losses import (
    LOSS_REGISTRY,
    LogDetSNRLoss,
    MMSELWLoss,
    OrthonormalProjection,
    SIGRegLoss,
    build_projector,
    design_projector,
)

# ---------------------------------------------------------------------------
# 1. Numerical checks matching lean/StableSSL/Projectors/ConstructorLaws.lean
# ---------------------------------------------------------------------------


def test_mmse_centroid_slope_bound_numerical() -> None:
    """Verify |d/da MMSE(N, N + a^2 S)|_{a=1} <= min(D, B - 1) / (2D) across (B, D)."""
    torch.manual_seed(0)
    crit = MMSELWLoss(shrink=True)
    for bsz, dim in [(16, 64), (32, 128), (64, 256), (32, 16)]:
        views = torch.randn(4, bsz, dim, dtype=torch.float64)
        z_bar = views.mean(dim=0, keepdim=True)
        z_grand = z_bar.mean(dim=1, keepdim=True)
        c = z_bar - z_grand
        a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        scaled = views + (a - 1.0) * c
        loss = crit(scaled)
        (slope,) = torch.autograd.grad(loss, a)
        bound = float(min(dim, bsz - 1)) / (2.0 * float(dim))
        assert slope.item() <= 0.0 + 1e-6
        assert abs(slope.item()) <= bound + 1e-5


def test_norm_budget_deficit_numerical() -> None:
    """Verify norm_budget_average_variance & norm_budget_deficit on semi-orthogonal projections."""
    torch.manual_seed(1)
    bsz, d_in, d_out = 64, 128, 96
    h = torch.randn(bsz, d_in, dtype=torch.float64)
    h = h / h.norm(dim=-1, keepdim=True) * math.sqrt(48.0)
    proj = OrthonormalProjection(d_in, d_out, seed=7)
    w = proj.weight.double()
    torch.testing.assert_close(w.T @ w, torch.eye(d_out, dtype=torch.float64), atol=1e-6, rtol=1e-6)

    z = h @ w
    var_avg = z.var(dim=0, unbiased=False).mean().item()
    mean_sq_avg = z.mean(dim=0).square().mean().item()
    rsq = h.square().sum(dim=-1).mean().item()
    assert var_avg + mean_sq_avg <= rsq / d_out + 1e-6
    assert var_avg <= rsq / d_out + 1e-6
    assert (z.var(dim=0, unbiased=False) < 1.0).any()


def test_lw_euclidean_similarity_invariance() -> None:
    """Verify lw_shift_invariant, lw_alpha_orth_scale_invariant, and lw_orth_scale_invariant."""
    torch.manual_seed(2)
    views = torch.randn(4, 32, 24, dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(24, 24, dtype=torch.float64))
    scale = 3.7
    shift = torch.randn(1, 1, 24, dtype=torch.float64) * 5.0
    transformed = scale * (views @ q) + shift

    for crit in (MMSELWLoss(shrink=True), LogDetSNRLoss(shrink=True)):
        loss_a, m_a = crit(views, return_metrics=True)
        loss_b, m_b = crit(transformed, return_metrics=True)
        torch.testing.assert_close(loss_a, loss_b, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(m_a["alpha_lw"], m_b["alpha_lw"], atol=1e-5, rtol=1e-5)


def test_ln_nonconstant_fixed_point_vs_bn_and_sigreg() -> None:
    """Verify ln_nonconstant_fixed_point_vs_bn and collapsed ln_fixed_point_fails_gaussian_targets."""
    x34 = torch.tensor(
        [[-1.0, 1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, -1.0]],
        dtype=torch.float32,
    )
    ln = torch.nn.LayerNorm(4, eps=0.0, elementwise_affine=False)
    torch.testing.assert_close(ln(x34), x34, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x34.var(dim=0, unbiased=False), torch.full((4,), 8.0 / 9.0), atol=1e-6, rtol=1e-6)
    assert (x34.mean(dim=0).abs() > 0.3).all()

    bn = torch.nn.BatchNorm1d(4, eps=1e-12, affine=False, track_running_stats=False)
    y_bn = bn(x34)
    torch.testing.assert_close(y_bn.mean(dim=0), torch.zeros(4), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_bn.var(dim=0, unbiased=False), torch.ones(4), atol=1e-5, rtol=1e-5)

    # Collapsed witness pays strictly positive SIGReg penalty
    x_col = torch.tensor([-1.0, 1.0], dtype=torch.float32).repeat(32, 1)
    views = torch.stack([x_col, x_col], dim=0)
    crit = SIGRegLoss(lamb=0.5, num_slices=64, n_global=None)
    _, metrics = crit(views, generator=torch.Generator().manual_seed(11), return_metrics=True)
    assert metrics["inv_mse"].item() == 0.0
    assert metrics["sigreg"].item() > 1.0


# ---------------------------------------------------------------------------
# 2. design_projector & build_projector functional & edge-case tests
# ---------------------------------------------------------------------------


def test_design_projector_all_registered_losses_and_3d_views() -> None:
    """Every loss in LOSS_REGISTRY builds cleanly and supports both 2D (N, D) and 3D (V, B, D)."""
    for loss_name in sorted(LOSS_REGISTRY):
        spec = design_projector(loss_name, d_encoder=768, batch_size=128, n_views=8)
        assert spec.loss == loss_name
        if spec.use_projector:
            assert 1 <= spec.d_out < 768
        else:
            assert spec.d_out == 768 and spec.head_class == "identity"
        assert spec.evidence_tier == ("tested" if loss_name in ("mmse_lw", "sigreg") else "extrapolated")
        head = build_projector(spec, seed=42)
        # Verify 3D (V, B, D) passes safely through BatchNorm1d without axis confusion
        out3d = head(torch.randn(4, 8, 768))
        assert out3d.shape == (4, 8, spec.d_out)
        head.eval()
        out2d = head(torch.randn(4, 768))
        assert out2d.shape == (4, spec.d_out)


def test_build_projector_deterministic_seed_and_zero_global_rng_leak() -> None:
    """build_projector honors seed deterministically for trainable heads without touching global RNG."""
    spec = design_projector("mmse_lw", d_encoder=64, batch_size=32, n_views=4)
    torch.manual_seed(999)
    ref_next = torch.randn(4)

    torch.manual_seed(999)
    h1 = build_projector(spec, seed=123)
    after_next = torch.randn(4)
    torch.testing.assert_close(ref_next, after_next)

    h2 = build_projector(spec, seed=123)
    h3 = build_projector(spec, seed=124)
    for p1, p2, p3 in zip(h1.parameters(), h2.parameters(), h3.parameters(), strict=True):
        torch.testing.assert_close(p1, p2)
        if p1.ndim == 2:
            assert not torch.allclose(p1, p3)


def test_design_projector_sigreg_norm_and_no_batch_mixing_switch() -> None:
    spec_bn = design_projector("sigreg", d_encoder=768, batch_size=128, n_views=8, allow_batch_mixing=True)
    assert spec_bn.head_class == "mlp"
    assert spec_bn.norm == "batch"
    assert spec_bn.deploy_layer == "encoder_H"
    assert spec_bn.d_out == 256
    assert spec_bn.hidden_dim == 2048
    assert spec_bn.recommended_loss is None
    assert spec_bn.evidence_tier == "tested"

    # Untested 1024d width and B=64 MLP must be flagged extrapolated!
    spec_bge = design_projector("sigreg", d_encoder=1024, batch_size=128, n_views=8, allow_batch_mixing=True)
    assert spec_bge.evidence_tier == "extrapolated"
    spec_b64 = design_projector("mmse_lw", d_encoder=768, batch_size=64, n_views=8)
    assert spec_b64.evidence_tier == "extrapolated"

    # Switch 1 for SIGReg & SharedGaussianization: advise switching loss to mmse_lw (and mark extrapolated)
    spec_no_bn = design_projector("sigreg", d_encoder=768, batch_size=128, n_views=8, allow_batch_mixing=False)
    assert spec_no_bn.head_class == "rand_orth"
    assert spec_no_bn.norm == "none"
    assert spec_no_bn.recommended_loss == "mmse_lw"
    assert spec_no_bn.evidence_tier == "extrapolated"
    assert any("mmse_lw" in w and "BatchNorm" in w for w in spec_no_bn.warnings)

    spec_sg_no_bn = design_projector(
        "shared_gaussianization", d_encoder=768, batch_size=128, n_views=8, allow_batch_mixing=False
    )
    assert spec_sg_no_bn.norm == "none"
    assert spec_sg_no_bn.recommended_loss == "mmse_lw"
    assert spec_sg_no_bn.evidence_tier == "extrapolated"
    assert any("mmse_lw" in w for w in spec_sg_no_bn.warnings)


def test_design_projector_two_switches_and_capacity() -> None:
    # Switch 1 (no batch mixing in head) under scale-invariant MMSE-LW -> norm="none"
    no_bn = design_projector("mmse_lw", d_encoder=768, batch_size=128, n_views=8, allow_batch_mixing=False)
    assert no_bn.head_class == "mlp"
    assert no_bn.norm == "none"
    assert no_bn.activation == "gelu"
    assert no_bn.deploy_layer == "encoder_H"
    assert no_bn.recommended_loss is None
    assert no_bn.evidence_tier == "tested"

    # Small batch B=32 doc example picks d_out=64 cleanly without self-warning on B*V-1<=d_out
    small_nobn = design_projector("mmse_lw", d_encoder=768, batch_size=32, allow_batch_mixing=False)
    assert small_nobn.d_out == 64
    assert not any("4*(B-1)" in w for w in small_nobn.warnings)

    # Switch 2 (preserve rigid encoder_H geometry) -> wide_linear
    geom = design_projector("mmse_lw", d_encoder=768, batch_size=128, n_views=8, preserve_encoder_geometry=True)
    assert geom.head_class == "wide_linear"
    assert geom.norm == "none"
    assert geom.activation == "none"
    assert geom.deploy_layer == "encoder_H"
    assert geom.evidence_tier == "tested"

    # Procrustes alias -> wide_linear + H (matches docs!); Ridge alias -> default MLP + H
    prh_proc = design_projector(
        "mmse_lw", d_encoder=768, batch_size=128, n_views=8,
        deployment_target="cross_modal_prh", aligner="procrustes",
    )
    assert prh_proc.head_class == "wide_linear"
    assert prh_proc.deploy_layer == "encoder_H"
    assert any("head_Z" in r for r in prh_proc.rationale)

    prh_ridge = design_projector(
        "mmse_lw", d_encoder=768, batch_size=128, n_views=8,
        deployment_target="cross_modal_prh", aligner="ridge",
    )
    assert prh_ridge.head_class == "mlp"
    assert prh_ridge.deploy_layer == "encoder_H"

    # wide_linear must stay overparameterized even for d_encoder > 2048
    prh_big = design_projector("mmse_lw", d_encoder=4096, batch_size=128, n_views=8, preserve_encoder_geometry=True)
    assert prh_big.hidden_dim is not None and prh_big.hidden_dim >= 4096

    # prefer_depth_2=True tested ONLY for mmse_lw 2-hidden LN, ignored with warning on SIGReg
    d2_mmse = design_projector("mmse_lw", d_encoder=768, batch_size=128, n_views=8, prefer_depth_2=True)
    assert d2_mmse.n_hidden == 2 and d2_mmse.norm == "layer" and d2_mmse.evidence_tier == "tested"
    d2_sigreg = design_projector("sigreg", d_encoder=768, batch_size=128, n_views=8, prefer_depth_2=True)
    assert d2_sigreg.n_hidden == 1 and any("prefer_depth_2" in w for w in d2_sigreg.warnings)

    # No arbitrary hidden-width cliff at d < 768 under capacity="standard" vs "compact"
    std_384 = design_projector("mmse_lw", d_encoder=384, batch_size=256, n_views=4)
    assert std_384.hidden_dim == 2048
    assert std_384.d_out == 192
    cmp_384 = design_projector("mmse_lw", d_encoder=384, batch_size=256, n_views=4, capacity="compact")
    assert cmp_384.hidden_dim == 768
    assert cmp_384.d_out == 192

    # n_hidden=2 BN+GELU is extrapolated; n_hidden=3 rejected; ignored n_hidden on wide_linear warns
    deep_vis = design_projector("mmse_lw", d_encoder=384, batch_size=256, n_views=4, n_hidden=2)
    assert deep_vis.n_hidden == 2 and deep_vis.norm == "batch" and deep_vis.evidence_tier == "extrapolated"
    wl_d2 = design_projector("mmse_lw", d_encoder=768, batch_size=128, n_views=8, preserve_encoder_geometry=True, n_hidden=2)
    assert wl_d2.n_hidden == 1 and any("n_hidden=2 ignored" in w for w in wl_d2.warnings)
    with pytest.raises(ValueError, match="n_hidden"):
        design_projector("mmse_lw", d_encoder=768, batch_size=128, n_hidden=3)
    with pytest.raises(ValueError, match="n_hidden"):
        design_projector("mmse_lw", d_encoder=768, batch_size=128, n_hidden=1.9)  # type: ignore[arg-type]


def test_design_projector_edge_cases_and_validation() -> None:
    # Small/medium d_encoder (16..63) uses uniform d // 2 cap
    spec_32 = design_projector("mmse_lw", d_encoder=32, batch_size=8, n_views=8)
    assert spec_32.d_out == 16
    spec_63 = design_projector("mmse_lw", d_encoder=63, batch_size=128, n_views=8)
    assert spec_63.d_out <= 31

    # Huge batch B=512 with small encoder d=128 clamps safely
    spec_small = design_projector("mmse_lw", d_encoder=128, batch_size=512, n_views=4)
    assert 1 <= spec_small.d_out <= 64

    # Tiny encoder d=8 uses identity with recomputed slope bound (not stale d=7!)
    spec_tiny = design_projector("mmse_lw", d_encoder=8, batch_size=4, n_views=2)
    assert not spec_tiny.use_projector
    assert spec_tiny.head_class == "identity"
    assert spec_tiny.d_out == 8
    assert spec_tiny.mmse_slope_ceiling == pytest.approx(3.0 / 16.0)
    assert any("== d_encoder=8" in r for r in spec_tiny.rationale)

    # Hidden-dim or rank overrides downgrade evidence_tier to extrapolated
    spec_override = design_projector("mmse_lw", d_encoder=768, batch_size=128, n_views=8, hidden_dim=1024)
    assert spec_override.evidence_tier == "extrapolated"
    spec_rank_ov = design_projector("mmse_lw", d_encoder=768, batch_size=128, n_views=8, encoder_effective_rank=128.0)
    assert spec_rank_ov.evidence_tier == "extrapolated"

    # LogDetSNR must NOT report MMSE-specific slope ceiling
    spec_ld = design_projector("logdet_snr", d_encoder=768, batch_size=128, n_views=8)
    assert spec_ld.mmse_slope_ceiling is None

    # Norm-budget ratio only populated for identity/rand_orth, never MLPs
    spec_mlp = design_projector("sigreg", d_encoder=768, batch_size=128, n_views=8, encoder_mean_sq_norm=160.0)
    assert spec_mlp.norm_budget_ratio is None

    # Norm-budget cap snaps d_out first, downgrades evidence_tier, and warns if deficit persists
    spec_cap = design_projector(
        "sigreg", d_encoder=768, batch_size=128, n_views=8,
        allow_batch_mixing=False, encoder_mean_sq_norm=160.0,
    )
    assert spec_cap.d_out <= 128
    assert spec_cap.evidence_tier == "extrapolated"
    assert spec_cap.norm_budget_ratio is not None and spec_cap.norm_budget_ratio >= 1.0

    spec_tiny_energy = design_projector(
        "sigreg", d_encoder=768, batch_size=128, n_views=8,
        allow_batch_mixing=False, encoder_mean_sq_norm=1.0,
    )
    assert any("learned scalar gain" in w for w in spec_tiny_energy.warnings)

    # Input validation catches typos and invalid values
    with pytest.raises(ValueError):
        design_projector("nonexistent_loss", d_encoder=768, batch_size=128)
    with pytest.raises(ValueError):
        design_projector("mmse_lw", d_encoder=768, batch_size=128, deployment_target="typo")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        design_projector("mmse_lw", d_encoder=768, batch_size=128, aligner="typo")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        design_projector("mmse_lw", d_encoder=768, batch_size=128, hidden_dim=0)
    with pytest.raises(ValueError):
        design_projector("mmse_lw", d_encoder=768, batch_size=128, encoder_mean_sq_norm=float("nan"))
