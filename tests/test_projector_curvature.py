"""Curvature is directional. Use double precision and avoid activation kinks."""

import pytest
import torch
import torch.nn.functional as F
from torch.autograd.functional import hessian, jacobian

DT = torch.float64


@pytest.mark.parametrize("activation", [F.relu, F.gelu, torch.tanh])
def test_pullback_and_interaction(activation) -> None:
    gen = torch.Generator().manual_seed(2026)
    a = torch.randn(3, 5, dtype=DT, generator=gen)
    b = torch.randn(4, 3, dtype=DT, generator=gen)
    bias = torch.tensor([-1.2, 0.3, 1.6], dtype=DT)
    x = torch.full((5,), 0.01, dtype=DT, requires_grad=True)
    target = torch.randn(4, dtype=DT, generator=gen)

    def head(t: torch.Tensor) -> torch.Tensor:
        return b @ activation(a @ t + bias)

    def loss(z: torch.Tensor) -> torch.Tensor:
        return (z - target).square().sum() / 2

    y = head(x)
    pre = a @ x + bias
    assert pre.abs().min() > 0.05
    slopes = jacobian(activation, pre)
    j = jacobian(head, x)
    torch.testing.assert_close(j, b @ slopes @ a)
    assert torch.linalg.matrix_rank(j) <= torch.count_nonzero(slopes.diagonal())
    gram = j.T @ j
    eig = torch.linalg.eigvalsh(gram)
    assert (eig > 1e-10).sum() == torch.linalg.matrix_rank(j)
    assert eig.min() >= -1e-12
    torch.testing.assert_close(eig[-4:], torch.linalg.svdvals(j).square().flip(0))
    pull = j.T @ hessian(loss, y) @ j
    residual = (y - target).detach()
    interaction = hessian(lambda t: residual @ head(t), x)
    second = hessian(lambda p: activation(p).sum(), pre).diagonal()
    torch.testing.assert_close(interaction, a.T @ torch.diag((b.T @ residual) * second) @ a)
    torch.testing.assert_close(hessian(lambda t: -residual @ head(t), x), -interaction)
    total = hessian(lambda t: loss(head(t)), x)
    torch.testing.assert_close(total, pull + interaction)
    assert torch.autograd.gradgradcheck(lambda t: loss(head(t)), (x,))
    if activation is F.relu:
        assert interaction.norm() == 0
    else:
        assert interaction.norm() > 0


@pytest.mark.parametrize("k", [-2.0, 0.0, 3.0])
def test_residual_can_give_either_sign(k: float) -> None:
    t = torch.tensor(0.0, dtype=DT, requires_grad=True)

    def objective(u: torch.Tensor) -> torch.Tensor:
        return (1 + k * u.square() / 2).square() / 2

    assert jacobian(objective, t) == 0
    assert hessian(objective, t) == k
    assert hessian(lambda u: (k * u.square()).square(), t) == 0


def test_stationarity_and_reachability() -> None:
    t = torch.tensor(0.0, dtype=DT)

    def outer(z: torch.Tensor) -> torch.Tensor:
        return z - z.square() / 2

    def encoder(u: torch.Tensor) -> torch.Tensor:
        return u + u.square()

    # Surjectivity alone cannot remove the gradient times acceleration.
    assert jacobian(encoder, t) == 1 and jacobian(outer, t) == 1
    assert hessian(outer, t) == -1
    assert hessian(lambda u: outer(encoder(u)), t) == 1
    assert jacobian(lambda z: (1 + z).square() / 2, t) == 1
    # PSD at a point does not imply a local minimum.
    assert hessian(lambda u: -u**4, t) == 0
    assert -((t + 0.01) ** 4) < 0


def test_smooth_head_with_kernel_and_negative_curvature() -> None:
    def head(t: torch.Tensor) -> torch.Tensor:
        return F.gelu(t) + F.gelu(-t)

    t = torch.tensor(0.0, dtype=DT)
    assert jacobian(head, t) == 0
    assert hessian(lambda u: (head(u) - 1).square() / 2, t) < 0


def test_open_positive_ball_and_kernel_direction() -> None:
    gen = torch.Generator().manual_seed(76)
    for d in (2, 9, 32):
        x = torch.randn(d, d, generator=gen, dtype=DT)
        perturb = x + x.T
        perturb = perturb / torch.linalg.matrix_norm(perturb, 2) * 0.99
        h = torch.eye(d, dtype=DT) + perturb
        pull = torch.diag(torch.arange(d, dtype=DT))
        assert torch.linalg.eigvalsh(h + pull).min() > 0
        v = torch.eye(d, dtype=DT)[:, 0]
        assert v @ (pull - h) @ v < 0
        nonsymmetric = torch.eye(d, dtype=DT) + 0.9 * x / torch.linalg.matrix_norm(x, 2)
        assert v @ nonsymmetric @ v > 0


def test_nonzero_velocity_in_kernel_of_outer_hessian() -> None:
    t = torch.tensor(0.0, dtype=DT)

    def head(u: torch.Tensor) -> torch.Tensor:
        return torch.stack((u, u.square() / 2))

    def loss(z: torch.Tensor) -> torch.Tensor:
        return z[0] ** 4 - z[1]

    v = jacobian(head, t)
    assert v.norm() == 1
    assert v @ hessian(loss, head(t)) @ v == 0
    assert hessian(lambda u: loss(head(u)), t) == -1


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_nonidentity_loss_and_lifting(sign: float) -> None:
    x = torch.tensor([0.0, 0.0], dtype=DT)
    a = torch.tensor([[1.0, 2], [0.5, -0.1]], dtype=DT)
    h = torch.diag(torch.tensor([2.0, sign], dtype=DT))

    def objective(z: torch.Tensor) -> torch.Tensor:
        return (z @ h @ z) / 2

    def encode(t: torch.Tensor) -> torch.Tensor:
        return a @ t + t.square()

    assert jacobian(objective, x).norm() == 0
    total = hessian(lambda t: objective(encode(t)), x)
    torch.testing.assert_close(total, a.T @ h @ a)
    v = torch.linalg.solve(a, torch.tensor([0.0, 1.0], dtype=DT))
    torch.testing.assert_close(v @ total @ v, h[1, 1])
