"""Test the distinction between fitting a head and selecting a feasible class."""

import torch
from torch.nn.functional import relu


def test_fixed_task_and_uniform_scales() -> None:
    x, y, z = torch.tensor([[0, 0], [1, 0], [0, 1]], dtype=torch.float64)
    for u, v, projector in ((y, z, z), (z, y, y)):
        assert (x - u) @ projector == 0
        assert abs((x - v) @ projector) == 1
        # A gain applied equally to both directions leaves both distances equal.
        for gain in (0.0, 0.01, 1.0, -4.0):
            pos = (gain * (x - u)).norm()
            assert pos == (gain * (x - v)).norm()
            assert not (pos <= 0.1 and (gain * (x - 0.25 * v)).norm() >= 1)


def test_linear_margin_and_tightness() -> None:
    u = torch.tensor([[1, 0], [0, 1]], dtype=torch.float64)
    coeff = torch.tensor([-3, 2], dtype=u.dtype)
    for w in (u, torch.tensor([[-1.0], [1.0]], dtype=u.dtype)):
        eps = (u @ w).norm(dim=1).max()
        achieved = (coeff @ u @ w).norm()
        assert achieved <= coeff.abs().sum() * eps
        if w.shape[1] == 1:
            assert achieved == coeff.abs().sum() * eps


def test_affine_boundary_and_nonlinear_witness() -> None:
    x = torch.tensor([[1.0], [-1.0], [0.0]], dtype=torch.float64)
    for d in (1, 3, 8):
        weight = torch.arange(1, d + 1, dtype=x.dtype).unsqueeze(0)
        p, q, z = x @ weight + 7
        torch.testing.assert_close(p.dist(q), 2 * p.dist(z))
    w = torch.tensor([[3.0, 4.0]], dtype=x.dtype, requires_grad=True)
    b = torch.tensor([5.0, -2.0], dtype=x.dtype, requires_grad=True)
    p, q, anchor = x @ w + b
    eps, margin = p.dist(q), p.dist(anchor)
    assert eps == 2 * margin
    dw, db = torch.autograd.grad(eps - 2 * margin, (w, b))
    torch.testing.assert_close(dw, torch.zeros_like(w))
    torch.testing.assert_close(db, torch.zeros_like(b))

    def fold(t: torch.Tensor) -> torch.Tensor:
        return relu(t) + relu(-t)

    f = fold(x)
    assert f[0].dist(f[1]) == 0 and f[0].dist(f[2]) == 1
    # Exclude the ReLU kink only for the derivative check.
    t = x[:2].clone().requires_grad_()
    assert torch.autograd.gradcheck(fold, (t,))
    torch.testing.assert_close(torch.autograd.grad(fold(t).sum(), t)[0], t.sign())
    grid = torch.linspace(-3, 7, 41, dtype=x.dtype).view(-1, 1)
    assert (torch.pdist(fold(grid)) <= torch.pdist(grid)).all()
    scaled = 3 * fold(x)
    assert scaled[0].dist(scaled[1]) == 0 and scaled[0].dist(scaled[2]) == 3


def test_small_residual_can_carry_the_entire_contrast() -> None:
    u = torch.tensor([1.0, 0.0], dtype=torch.float64)
    r = torch.tensor([0.0, 1e-6], dtype=u.dtype)
    w = torch.tensor([0.0, 1e6], dtype=u.dtype)
    assert u @ w == 0
    torch.testing.assert_close((u + r) @ w, r.norm() * w.norm())
    assert (u + r) @ w == 1
