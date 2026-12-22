"""Direct fixed-pair solve, then refitting through the actual estimator."""

import pytest
import torch

from losses import MMSELWLoss

DT = torch.float64


def _cost(n: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    return torch.linalg.solve(p.T @ (n + s) @ p, p.T @ n @ p).trace() / p.size(1)


@pytest.mark.parametrize("tie", [False, True])
def test_rectangular_minimum(tie: bool) -> None:
    gen = torch.Generator().manual_seed(37)

    def draw(d: int) -> torch.Tensor:
        return torch.randn(6, d, generator=gen, dtype=DT)

    m = draw(6)
    n = m @ m.T + torch.eye(6, dtype=DT)
    v = draw(4)
    s = 3 * n if tie else v @ v.T
    left = torch.linalg.cholesky(n)
    inv = torch.linalg.inv(left)
    gamma, u = torch.linalg.eigh(inv @ s @ inv.T)
    gamma, u = gamma.flip(0), u.flip(1)
    fractions = (1 + gamma).reciprocal()
    c = inv.T @ u * fractions.sqrt()
    torch.testing.assert_close(s @ c, (n @ c) * gamma)
    torch.testing.assert_close(c.T @ (n + s) @ c, torch.eye(6, dtype=DT))
    torch.testing.assert_close(c.T @ n @ c, fractions.diag())
    for d in range(1, 7):
        p = c[:, :d].clone().requires_grad_()
        best = _cost(n, s, p)
        torch.testing.assert_close(best, fractions[:d].mean())
        grad = torch.autograd.grad(best, p)[0]
        torch.testing.assert_close(grad, torch.zeros_like(p))
        if d < 6:
            increment = (fractions[d] - best) / (d + 1)
            assert increment >= -1e-12
            torch.testing.assert_close(_cost(n, s, c[:, : d + 1]) - best, increment)
        basis = torch.eye(d, dtype=DT) + torch.triu(draw(d)[:d], diagonal=1)
        torch.testing.assert_close(_cost(n, s, p @ basis), best)
        if not tie and d == 5:  # rank-four signal, swap the two zero modes
            torch.testing.assert_close(_cost(n, s, c[:, [0, 1, 2, 3, 5]]), best)
        for k in range(5):
            alt = draw(d) if k % 2 else torch.linalg.qr(draw(d)).Q
            val = _cost(n, s, alt)
            assert val >= best - 1e-12
            a = torch.linalg.solve(c, alt)
            b = a @ torch.linalg.solve(a.T @ a, a.T)
            torch.testing.assert_close(b @ b, b)
            torch.testing.assert_close(val, fractions @ b.diag() / d)
            if tie or d == 6:
                torch.testing.assert_close(val, best)
    assert torch.autograd.gradcheck(
        lambda w: _cost(n, s, w), (draw(3).requires_grad_(),)
    )


@pytest.mark.parametrize(
    ("shrink", "jitter"), [(False, 0.0), (True, 0.0), (False, 0.1), (True, 0.1)]
)
def test_refitting_after_basis_change(shrink: bool, jitter: float) -> None:
    means = torch.tensor([[1.0, 0], [-1.0, 0]], dtype=DT)
    delta = torch.eye(2, dtype=DT)
    z = torch.stack((means + delta, means - delta))
    loss = MMSELWLoss(shrink=shrink, chol_floor_rel=jitter)
    before, info = loss(z, return_metrics=True)
    scale = torch.tensor(2.0, dtype=DT, requires_grad=True)
    after, info2 = loss(
        z * torch.stack((scale, scale.new_ones(()))), return_metrics=True
    )
    assert info["alpha_lw"] == info2["alpha_lw"] == float(shrink)
    assert info["chol_retry_count"] == info2["chol_retry_count"] == 0
    mu = (scale.square() + 1) / 2
    u = (mu if shrink else scale.square()) + jitter * mu
    expected = (u / (u + scale.square()) + 1) / 2
    torch.testing.assert_close(
        before, z.new_tensor(((1 + jitter) / (2 + jitter) + 1) / 2).float()
    )
    torch.testing.assert_close(after, expected.float())
    grad = torch.autograd.grad(after, scale)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, scale)[0])
    if shrink or jitter:
        assert after < before
    else:
        assert before == after == 0.75
        torch.testing.assert_close(grad, torch.zeros_like(scale))


def test_interior_shrinkage_changes_with_coordinates() -> None:
    signs = torch.tensor([1.0, -1.0] * 4, dtype=DT)
    ones = torch.ones_like(signs)
    means = torch.stack((signs, 0 * signs), dim=1)
    delta = torch.stack((ones, signs), dim=1) / 2**0.5
    z = torch.stack((means + delta, means - delta))
    loss = MMSELWLoss(chol_floor_rel=0)
    for scale in (2.0, 3.0):
        # Object scatters have diagonal (scale², 1) and off-diagonal ±scale.
        t = z.new_tensor(scale, requires_grad=True)
        value, info = loss(z * torch.stack((t, t.new_ones(()))), return_metrics=True)
        a = t.square()
        alpha = ((2 * a / 7) / ((a - 1) ** 2 / 2)).detach()
        assert 0 < alpha < 1
        torch.testing.assert_close(info["alpha_lw"], alpha.float())
        u = (1 - alpha) * a + alpha * (a + 1) / 2
        expected = (u / (u + a) + 1) / 2
        torch.testing.assert_close(value, expected.float())
        # Only the returned scalar is fp32. The solve and its backward are fp64.
        torch.testing.assert_close(
            torch.autograd.grad(value, t)[0], torch.autograd.grad(expected, t)[0]
        )
