"""CPU checks for task gradients, reachable velocities and finite-step risk changes."""

import torch

DT = torch.float64


def test_opposite_tasks_share_unlabeled_batch() -> None:
    inputs = torch.tensor([-1.0, 1.0], dtype=DT)
    v = torch.tensor([-1.0, 0.0, 1.0], dtype=DT)
    for orientation in (-1.0, 1.0):
        labels = orientation * inputs
        t = torch.zeros_like(v, requires_grad=True)
        prediction = (-t * v)[:, None] * inputs
        risks = (prediction - labels).square().mean(dim=1) / 2
        (slopes,) = torch.autograd.grad(risks.sum(), t)
        torch.testing.assert_close(slopes, orientation * v)
        assert v[slopes.argmin()] == -orientation


def _train_features(x: torch.Tensor) -> torch.Tensor:
    return torch.stack((x[0] * x[1], x[1].sin()))


def _measurements(x: torch.Tensor) -> torch.Tensor:
    return torch.stack((x[0] + x[1], x[0].square(), x[1].exp()))


def test_target_uses_transpose_and_parameter_gradient() -> None:
    x = torch.tensor([0.4, -0.6, 0.7], dtype=DT, requires_grad=True)
    p = torch.tensor([[1, 2, 0], [0, 1, 0], [0, 0, 1]], dtype=DT)
    j = torch.autograd.functional.jacobian(_train_features, x)
    features = _train_features(x)
    v, train_grad = torch.autograd.grad(features.sin().sum(), (features, x))

    def risk(z: torch.Tensor) -> torch.Tensor:
        return _measurements(z).square().sum() / 2

    (g,) = torch.autograd.grad(risk(x), x)
    q = j @ p.T @ g
    assert not torch.allclose(q, j @ p @ g)
    t = torch.tensor(0.0, dtype=DT, requires_grad=True)
    decrease = risk(x) - risk(x - t * (p @ train_grad))
    (slope,) = torch.autograd.grad(decrease, t)
    torch.testing.assert_close(slope, v @ q)
    torch.testing.assert_close((q / q.norm()) @ q, q.norm())

    # The third parameter is invisible to the training features.
    (g_null,) = torch.autograd.grad(x[2].square(), x)
    assert g_null.norm() > 0
    torch.testing.assert_close(j @ p.T @ g_null, torch.zeros_like(q))


def test_measurement_velocity_and_unreachable_residual() -> None:
    x = torch.tensor([0.4, -0.6, 0.7], dtype=DT)
    p = torch.tensor([[1, 2, 0], [0, 1, 0], [0, 0, 1]], dtype=DT)
    j = torch.autograd.functional.jacobian(_train_features, x)
    a = torch.autograd.functional.jacobian(_measurements, x)
    velocity = -a @ p @ j.T
    target = torch.tensor([0.5, 0.3, 1.5], dtype=DT)
    fit = torch.linalg.pinv(velocity) @ target
    residual = target - velocity @ fit
    assert residual.norm() > 0.1
    torch.testing.assert_close(velocity.T @ residual, torch.zeros_like(fit))
    for v in (fit, *torch.eye(2, dtype=DT)):
        _, actual = torch.autograd.functional.jvp(_measurements, x, -p @ j.T @ v)
        torch.testing.assert_close(actual, velocity @ v)
        torch.testing.assert_close(
            (target - actual).square().sum(),
            residual.square().sum() + (velocity @ (fit - v)).square().sum(),
        )


def test_quadratic_trajectory_bound_is_sharp() -> None:
    # For R(x) = ||x||² / 2 the gradient has Lipschitz constant one.
    def summarize(points: list[float]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.tensor(points, dtype=DT, requires_grad=True)
        risk = x.square() / 2
        (g,) = torch.autograd.grad(risk.sum(), x)
        displacement = x.diff()
        predicted = -(g[:-1] @ displacement)
        bound = displacement.square().sum() / 2
        torch.testing.assert_close(predicted - (risk[0] - risk[-1]), bound)
        return risk[-1], predicted, bound

    good, a, ea = summarize([1.0, 0.75, 0.5])
    bad, b, eb = summarize([1.0, 1.25, 1.5])
    assert b < -eb and bad > 0.5
    assert a - b > ea + eb and good < bad
    # A large displacement can reverse even a strictly positive linear score.
    overshoot, c, ec = summarize([1.0, -2.0])
    assert 0 < c < ec and overshoot > 0.5
