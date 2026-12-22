"""Analytic decoder and principal-angle cost at fixed signal gain."""

import math

import pytest
import torch

DT = torch.float64


@pytest.mark.parametrize("theta", [math.pi / 2, 0.4, 1e-5])
def test_minimal_decoder_and_worst_direction(theta: float) -> None:
    basis = torch.eye(5, dtype=DT)
    n = basis[:, :2]
    s = torch.stack([basis[:, 2], math.cos(theta) * basis[:, 0] + math.sin(theta) * basis[:, 3]], 1)
    q = torch.eye(5, dtype=DT) - n @ n.T
    a = q @ s
    sigma = torch.linalg.svdvals(a).min()
    torch.testing.assert_close(sigma, torch.tensor(math.sin(theta), dtype=DT), rtol=1e-10, atol=0)
    r = torch.linalg.pinv(a) @ q
    torch.testing.assert_close(r @ s, torch.eye(2, dtype=DT))
    torch.testing.assert_close(r @ n, torch.zeros(2, 2, dtype=DT))
    torch.testing.assert_close(torch.linalg.matrix_norm(r, 2), sigma.reciprocal())
    # Worst perturbation and matching dual gradient, independent of nuisance.
    coeff = torch.tensor([2.0, -1.0], dtype=DT)
    e = (0.01 * basis[:, 3]).requires_grad_()
    estimate = r @ (s @ coeff + n @ coeff + e)
    torch.testing.assert_close((estimate - coeff).norm() * sigma, e.norm())
    (grad,) = torch.autograd.grad(estimate[1], (e,))
    torch.testing.assert_close(grad * sigma, basis[:, 3])
    assert torch.autograd.gradcheck(lambda x: r @ x, (e,))
    if theta < 1e-4:
        # Numerical truncation can undo an exact theorem.
        truncated = torch.linalg.pinv(a, rtol=1e-4) @ q
        assert torch.linalg.matrix_rank(truncated @ s) == 1


def test_intersection_and_rank_loss() -> None:
    q = torch.diag(torch.tensor([0.0, 1.0, 1.0], dtype=DT))
    s = torch.eye(3, dtype=DT)[:, :2]
    assert torch.linalg.matrix_rank(q @ s) == 1
    # No hidden expansion after the bottleneck restores the missing direction.
    expansion = torch.eye(16, 3, dtype=DT)
    assert torch.linalg.matrix_rank(expansion @ q @ s) == 1
    # Remove the nuisance entirely. Only the width-one bottleneck remains.
    narrow = torch.tensor([[1.0, 2.0, 0.0]], dtype=DT) @ s
    assert torch.linalg.svdvals(narrow).min() > 0
    assert torch.linalg.matrix_rank(torch.ones(16, 1, dtype=DT) @ narrow) == 1
    # Trivial nuisance gives cost one when width is adequate.
    a = torch.eye(3, dtype=DT) @ s
    torch.testing.assert_close(torch.linalg.pinv(a), s.T)
    assert torch.linalg.svdvals(a).min() == torch.linalg.matrix_norm(torch.linalg.pinv(a), 2) == 1
    samples = s @ torch.ones(2, 4, dtype=DT)
    assert torch.linalg.matrix_rank(samples) == 1
    torch.testing.assert_close(a.T @ samples, torch.ones(2, 4, dtype=DT))
    assert torch.linalg.pinv(s[:, :0]).shape == (0, 3)


def test_rotated_subspaces_and_cost_of_alternative_decoders() -> None:
    gen = torch.Generator().manual_seed(111)
    frame = torch.linalg.qr(torch.randn(8, 8, generator=gen, dtype=DT)).Q
    n = frame[:, :3]
    s = torch.linalg.qr(torch.randn(8, 2, generator=gen, dtype=DT)).Q
    q = torch.eye(8, dtype=DT) - n @ n.T
    a = q @ s
    sigma = torch.linalg.svdvals(a).min()
    torch.testing.assert_close(sigma, (1 - torch.linalg.matrix_norm(n.T @ s, 2).square()).sqrt())
    r = torch.linalg.pinv(a) @ q
    # Add components invisible on both S and N. Every such map still decodes.
    for _ in range(4):
        w = r + torch.randn(2, 8, generator=gen, dtype=DT) @ (q - a @ r)
        torch.testing.assert_close(w @ n, torch.zeros(2, 3, dtype=DT))
        torch.testing.assert_close(w @ s, torch.eye(2, dtype=DT))
        assert sigma * torch.linalg.matrix_norm(w, 2) >= 1 - 1e-12
        wide = torch.cat([w, (q - a @ r)[:3]])
        torch.testing.assert_close(torch.linalg.svdvals(wide @ s), torch.ones(2, dtype=DT))
        torch.testing.assert_close(wide @ n, torch.zeros(5, 3, dtype=DT))
        assert sigma * torch.linalg.matrix_norm(wide, 2) >= 1 - 1e-12
