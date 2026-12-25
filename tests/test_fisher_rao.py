"""CPU unit tests for Track A: SimplicialHellingerProjector, BlockL2Projector, and diagnostics."""

from __future__ import annotations

import math

import pytest
import torch

from losses import (
    BlockL2Projector,
    MMSELWLoss,
    SimplicialHellingerProjector,
    compute_simplicial_diagnostics,
)


def test_hellinger_norm_positivity_and_chordal_identity() -> None:
    torch.manual_seed(0)
    proj = SimplicialHellingerProjector(
        d_in=32, num_blocks=4, block_dim=8, hidden_dim=64, n_hidden=1, norm="batch", tau=1.0, seed=7
    )
    x = torch.randn(16, 32)
    z = proj(x)
    assert z.shape == (16, 32)
    assert (z >= 0.0).all()

    z_blk = z.reshape(16, 4, 8)
    # Each block lies on sphere of radius 2 => squared norm == 4; total == 4*L == 16
    assert torch.allclose(z_blk.square().sum(dim=-1), torch.full((16, 4), 4.0), atol=1e-5)
    assert torch.allclose(z.square().sum(dim=-1), torch.full((16,), 16.0), atol=1e-5)

    # Verify algebraic identity 2*sqrt(softmax(a/tau)) == 2*BlockL2(exp(a/(2*tau)))
    logits = proj.forward_logits(x).reshape(16, 4, 8).float()
    a_c = logits - logits.max(dim=-1, keepdim=True).values
    exp_half = torch.exp(a_c / (2.0 * proj.tau))
    z_block_l2_exp = 2.0 * torch.nn.functional.normalize(exp_half, p=2, dim=-1)
    assert torch.allclose(z_blk, z_block_l2_exp, atol=1e-5)

    # Chordal Hellinger identity: ||psi(p) - psi(q)||^2 == 8 * (1 - sum sqrt(p_k q_k))
    p = torch.softmax(logits[0, 0], dim=-1)
    q = torch.softmax(logits[1, 0], dim=-1)
    chord_sq = (z_blk[0, 0] - z_blk[1, 0]).square().sum()
    hellinger_sq = 1.0 - torch.sqrt(p * q).sum()
    assert torch.allclose(chord_sq, 8.0 * hellinger_sq, atol=1e-5)


def test_hellinger_extreme_logits_no_nan_gradient() -> None:
    # Extreme logits that would produce p == 0 and NaN gradient under naive sqrt(softmax(a))
    proj = SimplicialHellingerProjector(
        d_in=16, num_blocks=2, block_dim=8, hidden_dim=32, n_hidden=1, norm="none", tau=0.1, seed=1
    )
    a = torch.tensor(
        [[1000.0, -1000.0, -500.0, 0.0, -1000.0, -1000.0, -1000.0, -1000.0] * 2,
         [-1000.0, 1000.0, -500.0, 0.0, -1000.0, -1000.0, -1000.0, -1000.0] * 2],
        dtype=torch.float32,
        requires_grad=True,
    )
    z = proj.map_logits(a)
    assert torch.isfinite(z).all()
    loss = z.square().sum()
    loss.backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()

    # Diagnostics must also stay NaN-free under extreme saturation
    diag = compute_simplicial_diagnostics(a.detach(), num_blocks=2, tau=0.1, mode="hellinger")
    for k, v in diag.items():
        assert math.isfinite(v), f"Non-finite diagnostic {k}={v}"
    assert diag["corner_frac_gt99"] == pytest.approx(1.0)
    assert diag["norm_entropy_cond"] < 1e-6
    assert diag["jacobian_frob_sq_mean"] < 1e-6


def test_simplicial_jacobian_norm_matches_autograd() -> None:
    torch.manual_seed(13)
    for mode in ("hellinger", "softmax"):
        tau = 0.7
        a = torch.randn(4, 6, dtype=torch.float64)
        exact_frob_sq = []
        for i in range(4):
            ai = a[i].clone().requires_grad_(True)

            def _fn(x: torch.Tensor, _tau: float = tau, _mode: str = mode) -> torch.Tensor:
                lp = torch.nn.functional.log_softmax(x / _tau, dim=-1)
                return 2.0 * torch.exp(0.5 * lp) if _mode == "hellinger" else torch.exp(lp)

            jac = torch.autograd.functional.jacobian(_fn, ai)
            exact_frob_sq.append(float(jac.square().sum().item()))
        diag = compute_simplicial_diagnostics(a, num_blocks=1, tau=tau, mode=mode)
        assert diag["jacobian_frob_sq_mean"] == pytest.approx(sum(exact_frob_sq) / 4.0, rel=1e-5)


def test_block_l2_and_simplicial_share_exact_trunk_init_and_roundtrip() -> None:
    sem = SimplicialHellingerProjector(
        d_in=24, num_blocks=3, block_dim=8, hidden_dim=48, n_hidden=2, norm="batch", seed=42
    )
    sem_sm = SimplicialHellingerProjector(
        d_in=24, num_blocks=3, block_dim=8, hidden_dim=48, n_hidden=2, norm="batch", mode="softmax", seed=42
    )
    blk = BlockL2Projector(
        d_in=24, num_blocks=3, block_dim=8, hidden_dim=48, n_hidden=2, norm="batch", seed=42
    )
    for p1, p2, p3 in zip(sem.parameters(), sem_sm.parameters(), blk.parameters(), strict=True):
        assert torch.equal(p1, p2)
        assert torch.equal(p1, p3)

    # 3D (V, B, D) input works cleanly with BatchNorm1d + MMSELWLoss under bf16 autocast
    views = torch.randn(4, 16, 24, requires_grad=True)
    crit = MMSELWLoss(shrink=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        z_sem = sem(views)
        z_blk = blk(views)
        loss_sem = crit(z_sem)
        loss_blk = crit(z_blk)
    assert z_sem.shape == (4, 16, 24)
    assert z_blk.shape == (4, 16, 24)
    assert torch.allclose(z_blk.reshape(4, 16, 3, 8).norm(dim=-1), torch.ones(4, 16, 3), atol=1e-5)
    assert torch.isfinite(loss_sem) and torch.isfinite(loss_blk)
    (loss_sem + loss_blk).backward()
    assert views.grad is not None and torch.isfinite(views.grad).all()

    # Config round-trip serialization
    sem2 = SimplicialHellingerProjector.from_config(sem.to_config())
    sem2.load_state_dict(sem.state_dict())
    blk2 = BlockL2Projector.from_config(blk.to_config())
    blk2.load_state_dict(blk.state_dict())
    sem.eval()
    sem2.eval()
    blk.eval()
    blk2.eval()
    x_eval = torch.randn(5, 24)
    assert torch.allclose(sem(x_eval), sem2(x_eval), atol=1e-6)
    assert torch.allclose(blk(x_eval), blk2(x_eval), atol=1e-6)


def test_diagnostics_catch_same_corner_collapse_vs_diverse_codes() -> None:
    # All samples pick the exact same corner => marginal entropy == 0, MI == 0
    same_corner = torch.zeros(32, 16)
    same_corner[:, 0] = 20.0
    same_corner[:, 8] = 20.0
    d_same = compute_simplicial_diagnostics(same_corner, num_blocks=2, tau=1.0)
    assert d_same["norm_entropy_cond"] < 1e-4
    assert d_same["norm_entropy_marg"] < 1e-4
    assert d_same["code_diversity_mi_nats"] < 1e-4
    assert d_same["block_sum_var_mean"] < 1e-6

    # Diverse sharp one-hot codes across samples => high marginal entropy & MI, still flagged by corner_frac
    diverse = torch.zeros(32, 16)
    for i in range(32):
        diverse[i, i % 8] = 20.0
        diverse[i, 8 + ((i * 3) % 8)] = 20.0
    d_div = compute_simplicial_diagnostics(diverse, num_blocks=2, tau=1.0)
    assert d_div["norm_entropy_marg"] > 0.99
    assert d_div["code_diversity_mi_norm"] > 0.99
    assert d_div["corner_frac_gt99"] == pytest.approx(1.0)
    assert d_div["block_sum_var_mean"] < 1e-6
