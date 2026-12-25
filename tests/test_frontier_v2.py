"""CPU verification tests for Frontier-v2 losses (Row-Space Shrunk Woodbury, RandBlock-MMSE-LW, Centered SG)."""

from __future__ import annotations

import pytest
import torch

from losses import (
    MMSELWLoss,
    RandBlockMMSELWLoss,
    SharedGaussianizationLoss,
    build_loss,
)
from losses.covariance_snr import _build_helmert_matrix, _fwht_ortho, _random_ortho_mix


def test_helmert_vectorized_orthonormal_and_projector() -> None:
    for n in (2, 4, 8, 32):
        q = _build_helmert_matrix(n, device=torch.device("cpu"), dtype=torch.float64)
        assert q.shape == (n, n - 1)
        assert torch.allclose(q.T @ q, torch.eye(n - 1, dtype=torch.float64), atol=1e-13)
        proj = torch.eye(n, dtype=torch.float64) - torch.ones((n, n), dtype=torch.float64) / float(n)
        assert torch.allclose(q @ q.T, proj, atol=1e-13)


@pytest.mark.parametrize(
    ("v", "b", "d", "shrink"),
    [
        (4, 16, 128, True),
        (2, 32, 256, True),
        (4, 12, 64, False),
        (3, 8, 48, True),
    ],
)
def test_shrunk_woodbury_matches_dense_value_and_grad(v: int, b: int, d: int, shrink: bool) -> None:
    torch.manual_seed(42 + v + b + d)
    base = torch.randn(1, b, d, dtype=torch.float32) * 1.5 + torch.randn(v, b, d, dtype=torch.float32) * 0.4
    x_dense = base.clone().requires_grad_(True)
    x_row = base.clone().requires_grad_(True)

    loss_dense, m_dense = MMSELWLoss(shrink=shrink, solver="dense")(x_dense, return_metrics=True)
    loss_row, m_row = MMSELWLoss(shrink=shrink, solver="row")(x_row, return_metrics=True)

    assert torch.allclose(loss_dense, loss_row, atol=1e-6, rtol=1e-6)
    assert torch.allclose(m_dense["mu_w"], m_row["mu_w"], atol=1e-6, rtol=1e-5)
    assert torch.allclose(m_dense["alpha_lw"], m_row["alpha_lw"], atol=1e-6, rtol=1e-5)

    loss_dense.backward()
    loss_row.backward()
    assert x_dense.grad is not None and x_row.grad is not None
    assert torch.allclose(x_dense.grad, x_row.grad, atol=1e-5, rtol=1e-5)


def test_shrunk_woodbury_full_shrink_alpha_one_and_collapse_and_create_graph() -> None:
    torch.manual_seed(7)
    # Isotropic noise at high D / small B drives alpha_lw = 1.0 (fast (B-1)x(B-1) branch).
    base = torch.randn(1, 16, 128) * 1.2 + torch.randn(4, 16, 128) * 0.3
    x_dense = base.clone().requires_grad_(True)
    x_row = base.clone().requires_grad_(True)
    ld, md = MMSELWLoss(shrink=True, solver="dense")(x_dense, return_metrics=True)
    lr, mr = MMSELWLoss(shrink=True, solver="row")(x_row, return_metrics=True)
    assert float(mr["alpha_lw"]) == pytest.approx(1.0, abs=1e-6)
    assert torch.allclose(ld, lr, atol=1e-6, rtol=1e-6)
    ld.backward()
    lr.backward()
    assert torch.allclose(x_dense.grad, x_row.grad, atol=1e-5, rtol=1e-5)

    # Exact coincident-centroid collapse C = 0 returns exact 1.0 and zero gradient.
    shared_c = torch.randn(1, 1, 64)
    z_col = (shared_c + torch.randn(4, 12, 64) * 0.1)
    z_col = z_col - z_col.mean(dim=0, keepdim=True) + shared_c
    z_col = z_col.clone().requires_grad_(True)
    l_col = MMSELWLoss(shrink=True, solver="row")(z_col)
    assert float(l_col.detach()) == pytest.approx(1.0, abs=1e-6)
    l_col.backward()
    assert torch.allclose(z_col.grad, torch.zeros_like(z_col.grad), atol=1e-6)

    # Zero-noise (identical views across V): row-space succeeds with 0 retries (no nullspace failure).
    z_zero_noise = torch.randn(1, 8, 64).expand(4, 8, 64).clone().requires_grad_(True)
    l_zn, m_zn = MMSELWLoss(shrink=True, solver="row")(z_zero_noise, return_metrics=True)
    assert torch.isfinite(l_zn)
    assert float(m_zn["chol_retry_count"]) == 0.0
    l_zn.backward()
    assert torch.isfinite(z_zero_noise.grad).all()

    # Second-order create_graph=True support.
    z_2nd = (torch.randn(1, 8, 32) + torch.randn(3, 8, 32) * 0.5).requires_grad_(True)
    l2 = MMSELWLoss(shrink=True, solver="row")(z_2nd)
    g1 = torch.autograd.grad(l2, z_2nd, create_graph=True)[0]
    g2 = torch.autograd.grad((g1 * g1).sum(), z_2nd)[0]
    assert torch.isfinite(g2).all()


def test_randblock_orthogonality_one_block_parity_and_floor_escape() -> None:
    torch.manual_seed(11)
    x = torch.randn(3, 8, 64, dtype=torch.float64)
    y = _fwht_ortho(x)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-12)
    gen = torch.Generator().manual_seed(99)
    z_mix = _random_ortho_mix(x, mix="hadamard", generator=gen)
    assert torch.allclose(x.norm(dim=-1), z_mix.norm(dim=-1), atol=1e-12)

    # Single block (D <= block_dim) reproduces full MMSELWLoss identically.
    v = (torch.randn(1, 16, 32) * 1.5 + torch.randn(4, 16, 32) * 0.3)
    v1 = v.clone().requires_grad_(True)
    v2 = v.clone().requires_grad_(True)
    l_full = MMSELWLoss()(v1)
    l_rb, m_rb = build_loss("randblock_mmse_lw", block_dim=32)(v2, return_metrics=True)
    assert float(m_rb["n_blocks"]) == 1.0
    assert torch.allclose(l_full, l_rb, atol=1e-6, rtol=1e-6)
    l_full.backward()
    l_rb.backward()
    assert torch.allclose(v1.grad, v2.grad, atol=1e-5, rtol=1e-5)

    # Small batch B=16, wide D=128: escapes full-width floor 1 - 15/128 = 0.8828.
    vw = (torch.randn(1, 16, 128) * 2.0 + torch.randn(4, 16, 128) * 0.1).requires_grad_(True)
    l_wide_full = MMSELWLoss()(vw.detach())
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    crit_rb = RandBlockMMSELWLoss(block_dim=16, n_rotations=1)
    l_rb1, m1 = crit_rb(vw, generator=g1, return_metrics=True)
    l_rb2 = crit_rb(vw.detach(), generator=g2)
    assert float(l_wide_full) > 0.88
    assert float(l_rb1.detach()) < 0.20
    assert torch.allclose(l_rb1, l_rb2, atol=0.0)
    assert float(m1["n_blocks"]) == 8.0
    l_rb1.backward()
    assert vw.grad is not None and torch.isfinite(vw.grad).all()

    # Non-power-of-2 QR fallback & divisibility error check.
    v_np2 = (torch.randn(1, 12, 48) + torch.randn(3, 12, 48) * 0.3).requires_grad_(True)
    l_np2 = RandBlockMMSELWLoss(block_dim=16, mix="auto")(v_np2, generator=torch.Generator().manual_seed(5))
    assert torch.isfinite(l_np2)
    l_np2.backward()
    assert torch.isfinite(v_np2.grad).all()
    with pytest.raises(ValueError, match="divisible"):
        RandBlockMMSELWLoss(block_dim=16)(torch.randn(3, 12, 50))


def test_shared_gaussianization_center_views_shift_invariance_and_collapse_guard() -> None:
    torch.manual_seed(21)
    z = torch.randn(4, 16, 32, dtype=torch.float64)
    shift = torch.randn(1, 1, 32, dtype=torch.float64) * 1e4  # large offset to test pre-shift cancellation
    crit = SharedGaussianizationLoss(num_slices=64, center_views=True)

    l1, m1 = crit(
        z,
        radius_generator=torch.Generator().manual_seed(1),
        slice_generator=torch.Generator().manual_seed(2),
        return_metrics=True,
    )
    l2, m2 = crit(
        z + shift,
        radius_generator=torch.Generator().manual_seed(1),
        slice_generator=torch.Generator().manual_seed(2),
        return_metrics=True,
    )
    assert set(m1.keys()) == {"centroid_norm_mean", "neg_batch_flag"}
    assert torch.allclose(l1, l2, atol=1e-6, rtol=1e-6)
    assert torch.allclose(m1["centroid_norm_mean"], m2["centroid_norm_mean"], atol=1e-6)

    # Constant large-offset collapse must produce finite loss, zero centroid norm, and finite zero grad.
    z_const = torch.full((4, 16, 32), 1e7, requires_grad=True)
    lc, mc = crit(
        z_const,
        radius_generator=torch.Generator().manual_seed(1),
        slice_generator=torch.Generator().manual_seed(2),
        return_metrics=True,
    )
    assert torch.isfinite(lc)
    assert float(mc["centroid_norm_mean"]) == pytest.approx(0.0, abs=1e-7)
    lc.backward()
    assert z_const.grad is not None and torch.isfinite(z_const.grad).all()
    assert float(z_const.grad.abs().max()) == pytest.approx(0.0, abs=1e-6)


def test_shrunk_woodbury_rank_deficient_zero_noise_exact() -> None:
    """Zero-noise rank-deficient batch (V*B-1 < D with duplicated sample) must not absorb zero pivots."""
    torch.manual_seed(33)
    # Identical views => exact zero within-class noise (beta = 0, full_shrink = True)
    # Duplicated sample => rank-deficient B-1 Gram matrix (singular eigenvalue 0)
    x = torch.randn(1, 6, 32, dtype=torch.float64)
    x[:, 1] = x[:, 0]
    z = x.repeat(2, 1, 1)

    z_d = z.clone().requires_grad_(True)
    z_r = z.clone().requires_grad_(True)
    ld = MMSELWLoss(shrink=True, solver="dense")(z_d)
    lr = MMSELWLoss(shrink=True, solver="row")(z_r)
    assert torch.isfinite(ld) and torch.isfinite(lr)
    assert torch.allclose(ld, lr, atol=1e-8, rtol=1e-7), f"dense={ld.item()} row={lr.item()}"
    ld.backward()
    lr.backward()
    assert z_d.grad is not None and z_r.grad is not None
    assert torch.isfinite(z_r.grad).all()
    assert torch.allclose(z_d.grad, z_r.grad, atol=1e-7, rtol=1e-6)


def test_randblock_partial_retry_no_nan_grad() -> None:
    """When one block triggers Cholesky jitter retry while another succeeds, gradients must stay finite."""
    torch.manual_seed(44)
    # Direct batched-block test: block 0 is full-rank (attempt 0 succeeds),
    # block 1 is strictly rank-deficient (requires retry escalation).
    z_blocks = torch.zeros(2, 20, 2, 16, dtype=torch.float64)
    z_blocks[:, :, 0, :] = torch.randn(2, 20, 16, dtype=torch.float64)
    z_blocks[:, :, 1, :2] = torch.randn(2, 20, 2, dtype=torch.float64)
    z_blocks.requires_grad_(True)
    crit = RandBlockMMSELWLoss(block_dim=16, shrink=False, chol_floor_rel=0.0, chol_floor_abs=0.0)
    loss_b, _, _, _ = crit._batched_block_mmse(z_blocks)
    loss_mean = loss_b.mean()
    assert torch.isfinite(loss_mean)
    loss_mean.backward()
    assert z_blocks.grad is not None and torch.isfinite(z_blocks.grad).all()
    assert float(z_blocks.grad[:, :, 0, :].abs().max()) > 0.0

    # End-to-end forward/backward on low-rank input with shrink=False
    z = torch.zeros(2, 4, 32, dtype=torch.float64)
    z[:, :, :4] = torch.randn(2, 4, 4, dtype=torch.float64)
    z.requires_grad_(True)
    loss = crit(z, generator=torch.Generator().manual_seed(7))
    assert torch.isfinite(loss)
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_shrunk_woodbury_near_collapse_duplicated_object_matches_dense() -> None:
    """Duplicated object with tiny (1e-7) view noise must match dense fp64 value & nonzero grad."""
    torch.manual_seed(55)
    c = torch.randn(1, 6, 32, dtype=torch.float64)
    c[:, 1] = c[:, 0]
    z = c.repeat(2, 1, 1) + 1e-7 * torch.randn(2, 6, 32, dtype=torch.float64)

    z_d = z.clone().requires_grad_(True)
    z_r = z.clone().requires_grad_(True)
    ld = MMSELWLoss(shrink=True, solver="dense")(z_d)
    lr = MMSELWLoss(shrink=True, solver="row")(z_r)
    # Must NOT collapse to the rank-floor value 1 - 4/32 = 0.875 with zero gradient.
    assert abs(float(lr.detach()) - 0.875) > 1e-2
    # At kappa ~ 1e14, fp64 Cholesky agrees to ~1e-4 on loss and >0.99 cosine on gradient.
    assert torch.allclose(ld, lr, atol=1e-4, rtol=1e-4), f"dense={ld.item()} row={lr.item()}"
    ld.backward()
    lr.backward()
    assert z_d.grad is not None and z_r.grad is not None
    assert float(z_r.grad.norm()) > 1.0
    cos = torch.nn.functional.cosine_similarity(z_d.grad.reshape(-1), z_r.grad.reshape(-1), dim=0)
    assert float(cos) > 0.99, f"grad cosine={cos.item()}"
    assert abs(float(z_r.grad.norm()) / float(z_d.grad.norm()) - 1.0) < 0.05


