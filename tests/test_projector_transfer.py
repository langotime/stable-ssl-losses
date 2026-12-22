"""Finite matched states. No paired training or estimation of a map."""

import torch

DT = torch.float64


def _gram(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(0)
    return x @ x.T


def test_signed_transfer_and_gradients() -> None:
    gen = torch.Generator().manual_seed(17)
    a, b = (torch.randn(7, d, dtype=DT, generator=gen, requires_grad=True) for d in (4, 5))
    u, v = a[:, :2].square(), b[:, :3].tanh()
    center = torch.eye(len(a), dtype=DT) - torch.ones(len(a), len(a), dtype=DT) / len(a)
    gap = center @ (a @ a.T - b @ b.T) @ center
    output = _gram(u) - _gram(v)
    residual = (_gram(a) - _gram(u)) - (_gram(b) - _gram(v))
    torch.testing.assert_close(gap, residual + output)
    assert abs(gap.norm() - residual.norm()) <= output.norm()
    assert (torch.cdist(a, a).square() - torch.cdist(b, b).square()).abs().max() <= 2 * gap.norm()
    # The equality must also hold through both nonlinear heads.
    direct = torch.autograd.grad(gap.square().sum(), (a, b))
    indirect = torch.autograd.grad((output + residual).square().sum(), (a, b))
    for x, y in zip(direct, indirect, strict=True):
        torch.testing.assert_close(x, y)
    assert torch.autograd.gradcheck(lambda x, y: _gram(x.square()) - _gram(y.tanh()), (a, b))


def test_unequal_widths_and_sharp_bounds() -> None:
    x = torch.tensor([[-1.0], [1.0]], dtype=DT)
    y = torch.cat([x * 0.6, x * 0.8, x * 0], 1)
    torch.testing.assert_close(_gram(x), _gram(y))
    gap = _gram(x) - _gram(2 * y)
    projected = _gram(x / 2) - _gram(y)
    torch.testing.assert_close(gap.norm(), (gap - projected).norm() + projected.norm())
    torch.testing.assert_close((x[0].dist(x[1]).square() - (2 * y[0]).dist(2 * y[1]).square()).abs(), 2 * gap.norm())


def test_partial_isometry_and_hidden_disagreement() -> None:
    x = torch.tensor([[1, 2, 3], [0, -4, 5], [2, 3, -1]], dtype=DT)
    w = torch.tensor([[0.6, 0], [0.8, 0], [0, 0]], dtype=DT)
    hidden = x - x @ w @ w.T
    torch.testing.assert_close(_gram(x) - _gram(x @ w), _gram(hidden))
    y = x + hidden
    torch.testing.assert_close(_gram(x @ w), _gram(y @ w))
    assert not torch.allclose(_gram(x), _gram(y))
    # Equally large, identical distortions cancel.
    reflected = x - 2 * hidden
    assert not torch.allclose(reflected, x)
    torch.testing.assert_close(_gram(reflected), _gram(x))
    torch.testing.assert_close(_gram(reflected @ w), _gram(x @ w))
    distortion = _gram(reflected) - _gram(reflected @ w)
    assert distortion.norm() > 0
    torch.testing.assert_close(distortion, _gram(x) - _gram(x @ w))
    z = torch.tensor([[-1.0], [1.0]], dtype=DT)
    assert not torch.equal(_gram(z), _gram(2 * z))
    assert torch.equal(_gram(z.square()), _gram((2 * z).square()))
    a, b = (torch.cat((u.square(), z), dim=1) for u in (z, 2 * z))
    torch.testing.assert_close(_gram(a), _gram(b))
    assert _gram(a).norm() > 0
    assert not torch.equal(_gram(torch.cat((z, z), 1)), _gram(torch.cat((2 * z, z), 1)))
    assert torch.equal(_gram(2 * z / 2), _gram(z))
    assert torch.linalg.eigvalsh(_gram(z) - _gram(2 * z)).min() < 0


def test_nonlinear_order_and_indefinite_distortion() -> None:
    x = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=DT)
    eig = torch.linalg.eigvalsh(_gram(x) - _gram(x * torch.tensor([0.5, 2.0])))
    assert eig.min() < 0 < eig.max()
    shifted = x + 3
    torch.testing.assert_close(_gram(x), _gram(shifted))
    assert not torch.allclose(_gram(shifted.square()), _gram(x.square()))
