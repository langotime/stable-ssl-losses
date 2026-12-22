"""Distinguish free features, shared parameters and simultaneous gradient steps."""

import pytest
import torch

DT = torch.float64


@pytest.mark.parametrize("eta", [-0.2, 0.0, 0.25, 0.5, 0.9, 1.0, 1.1])
def test_free_step(eta: float) -> None:
    x = torch.tensor([2.0, 3.0], dtype=DT, requires_grad=True)
    y = torch.tensor([-2.0, 7.0], dtype=DT, requires_grad=True)
    p = torch.diag(torch.tensor([1.0, 0.0], dtype=DT))
    loss = (p @ (x - y)).square().sum() / 2
    dx, dy = torch.autograd.grad(loss, (x, y))
    a, b = x - eta * dx, y - eta * dy
    torch.testing.assert_close(a + b, x + y)
    torch.testing.assert_close(p @ (a - b), (1 - 2 * eta) * p @ (x - y))
    torch.testing.assert_close((a - b)[1], (x - y)[1])
    assert bool((p @ (a - b)).norm() < (p @ (x - y)).norm()) == (0 < eta < 1)


@pytest.mark.parametrize("coupled", [False, True])
def test_affine_bias_family(coupled: bool) -> None:
    a = torch.tensor([[1, 0], [int(coupled), 1]], dtype=DT)
    p = torch.diag(torch.tensor([1.0, 0.0], dtype=DT))
    q = torch.eye(2, dtype=DT) - p
    theta = torch.tensor([1.5, -0.8], dtype=DT, requires_grad=True)
    eta = 0.1
    assert bool((q @ a @ a.T @ p).norm() > 0) == coupled
    transfer = q @ a @ a.T @ p
    fixed = torch.tensor([0.3, 0.4], dtype=DT)
    # Subtracting the zero-parameter case removes a single fixed bias.
    columns = [transfer @ (a @ e + fixed) - transfer @ fixed for e in torch.eye(2, dtype=DT)]
    torch.testing.assert_close(torch.stack(columns, 1) @ a.T @ q.T, transfer @ transfer.T)
    drifts = []
    for x in (torch.zeros_like(theta), *torch.eye(2, dtype=DT)):
        x.requires_grad_()
        d = a @ x + fixed
        (grad,) = torch.autograd.grad((p @ d).square().sum() / 2, (x,))
        drifts.append((q @ (a @ (x - eta * grad) + fixed - d)).norm().item())
    assert (max(drifts) > 1e-12) == coupled
    for target in torch.eye(2, dtype=DT):
        b = target - a @ theta.detach()
        d = a @ theta + b
        (g,) = torch.autograd.grad((p @ d).square().sum() / 2, (theta,))
        new = a @ (theta - eta * g) + b
        torch.testing.assert_close(new, d - eta * a @ a.T @ p @ d)
        torch.testing.assert_close(q @ (new - d), -eta * q @ a @ a.T @ p @ d)
        assert bool((q @ (new - d)).norm() > 1e-12) == (coupled and target[0] == 1)


@pytest.mark.parametrize("coupled", [False, True])
def test_fixed_bias_on_proper_affine_image(coupled: bool) -> None:
    frame = torch.tensor([[0.6, -0.8], [0.8, 0.6]], dtype=DT)
    p = frame[:, :1] @ frame[:, :1].T
    q = torch.eye(2, dtype=DT) - p
    a = frame @ torch.tensor([[1], [int(coupled)]], dtype=DT)
    b = -a[:, 0]
    drifts = []
    for value in (0.0, 1.0):
        theta = torch.tensor([value], dtype=DT, requires_grad=True)
        d = a @ theta + b
        (g,) = torch.autograd.grad((p @ d).square().sum() / 2, theta)
        drifts.append(q @ (a @ (theta - 0.2 * g) + b - d))
    torch.testing.assert_close(drifts[1], torch.zeros_like(b))
    torch.testing.assert_close(drifts[1] - drifts[0], (-0.2 * q @ a @ a.T @ p @ a).flatten())
    assert bool(drifts[0].norm() > 1e-12) == coupled


def test_nonlinear_remainder_is_real() -> None:
    theta = torch.tensor(1.0, dtype=DT, requires_grad=True)
    # The derivative of the hidden coordinate vanishes at one.
    def difference(t: torch.Tensor) -> torch.Tensor:
        return torch.stack([t, (t - 1).square()])

    a = torch.autograd.functional.jacobian(difference, theta)
    (g,) = torch.autograd.grad(difference(theta)[0].square() / 2, (theta,))
    for eta in (0.25, 0.125):
        err = difference(theta - eta * g) - (difference(theta) - eta * a * g)
        torch.testing.assert_close(err, torch.tensor([0.0, eta**2], dtype=DT))


def test_simultaneous_balance_and_product() -> None:
    gen = torch.Generator().manual_seed(46)
    w, u, target = (torch.randn(*size, dtype=DT, generator=gen, requires_grad=True)
                    for size in [(4, 3), (3, 5), (4, 5)])
    eta = 0.03
    z = w @ u
    g, dw, du = torch.autograd.grad((z - target).square().sum() / 2, (z, w, u))
    torch.testing.assert_close(dw, g @ u.T)
    torch.testing.assert_close(du, w.T @ g)
    v, h = w - eta * dw, u - eta * du
    drift = eta**2 * (dw.T @ dw - du @ du.T)
    assert drift.norm() > 0
    torch.testing.assert_close(v.T @ v - h @ h.T, w.T @ w - u @ u.T + drift)
    torch.testing.assert_close(v @ h, z - eta * (w @ w.T @ g + g @ u.T @ u) + eta**2 * dw @ du)


def test_one_step_breaks_exact_balance() -> None:
    w = torch.eye(2, dtype=DT, requires_grad=True)
    u = w.detach().clone().requires_grad_()
    target = torch.tensor([[1.0, -1.0], [0.0, 1.0]], dtype=DT)
    dw, du = torch.autograd.grad((w @ u - target).square().sum() / 2, (w, u))
    for eta in (0.25, 0.5):
        v, h = w - eta * dw, u - eta * du
        torch.testing.assert_close(v.T @ v - h @ h.T, eta**2 * torch.diag(torch.tensor([-1.0, 1.0], dtype=DT)))


def test_same_product_does_not_guarantee_progressive_weighting() -> None:
    u = torch.diag(torch.tensor([2.0, 0.5], dtype=DT))
    w = torch.flip(u, dims=[0])
    z = w @ u
    torch.testing.assert_close(w.T @ w, u @ u.T)
    torch.testing.assert_close(z.T @ z, (u.T @ u).matrix_power(2))
    # Same end-to-end map with a flat first spectrum.
    eye = torch.eye(2, dtype=DT)
    torch.testing.assert_close(z @ eye, z)
    assert not torch.allclose(z.T @ z, eye @ eye.T)
    assert not torch.allclose(z.T @ z, (eye.T @ eye).matrix_power(2))


def test_rotated_rectangular_and_cross_pair_coupling() -> None:
    frame = torch.tensor([[0.6, -0.8], [0.8, 0.6]], dtype=DT)
    p = frame[:, :1] @ frame[:, :1].T
    q = torch.eye(2, dtype=DT) - p
    a = frame @ torch.tensor([[2.0, 0, 0], [0, 3.0, 1.0]], dtype=DT)
    b = a.flip(1)
    for j in (a, b):
        torch.testing.assert_close(q @ j @ j.T @ p, torch.zeros_like(p))
    assert (q @ a @ b.T @ p).norm() > 0
    t = torch.ones(3, dtype=DT, requires_grad=True)
    loss = ((p @ a @ t).square().sum() + (p @ b @ t).square().sum()) / 2
    (g,) = torch.autograd.grad(loss, (t,))
    torch.testing.assert_close(q @ a @ g, q @ a @ b.T @ p @ b @ t)
