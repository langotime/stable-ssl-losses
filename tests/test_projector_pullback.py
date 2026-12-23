"""Fixed output probes at one snapshot. No optimizer or training trajectory."""

import pytest
import torch
import torch.nn.functional as F

DT = torch.float64


def test_best_shared_pullback_and_bottleneck() -> None:
    # Columns 0 and 2 conflict. The last output direction is unobserved.
    u = torch.tensor([[1, 0, 1], [0, 1, 0], [0, 0, 0]], dtype=DT)
    v = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]], dtype=DT)
    t = v @ torch.linalg.pinv(u)
    q = torch.eye(3, dtype=DT) - torch.linalg.pinv(u) @ u

    def norm(a: torch.Tensor) -> torch.Tensor:
        return torch.linalg.matrix_norm(a, ord=2)

    torch.testing.assert_close(v - t @ u, v @ q)
    torch.testing.assert_close(norm(v @ q), norm(v[:, 0:1] - v[:, 2:3]) / 2**0.5)
    assert norm(v - (t + 1) @ u) > norm(v @ q)
    # Two zero probes force both responses to zero, even for equal targets.
    zeros = torch.zeros_like(u[:, :2])
    repeated = v[:, [0, 0]]
    q0 = torch.eye(2, dtype=DT) - torch.linalg.pinv(zeros) @ zeros
    torch.testing.assert_close(repeated - t @ zeros, repeated @ q0)
    torch.testing.assert_close(norm(repeated @ q0), v.new_tensor(2**0.5))
    # Independent probes admit arbitrary responses with width rank(V).
    u, v = u[:, :2], v[:, :2]
    t = v @ torch.linalg.pinv(u)
    left, s, right = torch.linalg.svd(t, full_matrices=False)
    r = int(torch.linalg.matrix_rank(v))
    assert r == 2
    torch.testing.assert_close((left[:, :r] * s[:r]) @ right[:r] @ u, v)
    error = norm(v - (left[:, :1] * s[:1]) @ right[:1] @ u)
    torch.testing.assert_close(error, s[1])
    torch.testing.assert_close(error, v.new_tensor(1.0))


def test_equal_scale_layer_norm_and_fixed_whitening() -> None:
    x = torch.tensor([[1, -1, 1, -1], [1, 1, -1, -1]], dtype=DT, requires_grad=True)
    eps = 0.125
    for gamma in (1.0, -2.0, 0.0):
        y = F.layer_norm(x, (4,), torch.full((4,), gamma, dtype=DT), eps=eps)
        (v,) = torch.autograd.grad(y[:, 0].sum(), x)
        torch.testing.assert_close(
            v[0] @ x[0], x.new_tensor(gamma * eps / (1 + eps) ** 1.5)
        )
        torch.testing.assert_close(v[1] @ x[0], x.new_tensor(gamma / (1 + eps) ** 0.5))
        torch.testing.assert_close(
            (v[1] - v[0]) @ x[0], x.new_tensor(gamma / (1 + eps) ** 1.5)
        )
    # A frozen diagonal whitener followed by a fixed linear readout.
    w = torch.diag(x.new_tensor([0.2, 1, 2, 3]))
    z = ((x - 0.25) @ w) @ x.new_tensor([1, 0, -1, 1])
    (v,) = torch.autograd.grad(z.sum(), x)
    torch.testing.assert_close(v[0], v[1])


@pytest.mark.parametrize("kind", ["relu", "gelu"])
def test_one_hidden_layer_attains_first_width(kind: str) -> None:
    k = 5
    eye = torch.eye(k, dtype=DT)
    if kind == "relu":
        x = (2 * eye - 1).requires_grad_()
        y = F.relu(x)
        alpha, beta = 1.0, 0.0
    else:
        x = eye.clone().requires_grad_()
        y = F.gelu(x)
        normal = torch.distributions.Normal(x.new_zeros(()), x.new_ones(()))
        one = x.new_ones(())
        alpha, beta = normal.cdf(one) + normal.log_prob(one).exp(), 0.5
    (v,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(v, (alpha - beta) * eye + beta)
    expected = x.new_full((k,), alpha - beta)
    expected[0] = alpha + (k - 1) * beta
    torch.testing.assert_close(torch.linalg.svdvals(v), expected)
    assert int(torch.linalg.matrix_rank(v)) == k


@pytest.mark.parametrize("kind", ["ln", "bn", "fixed_bn"])
@pytest.mark.parametrize("constant", [False, True])
def test_mlp_normalization_pullback(kind: str, constant: bool) -> None:
    # Linear -> normalization -> GELU -> linear. Test the entire backward path.
    x = torch.tensor([[1, 2], [2, -2], [0, 1], [-1, 2]], dtype=DT)
    if constant:
        x.zero_()
    x.requires_grad_()
    a = x.new_tensor([[1, 0, -1], [-2, 0.5, 1]])
    h = x @ a
    gamma, beta = x.new_tensor([1, -2, 0.3]), x.new_tensor([0.1, 0.5, -0.2])
    eps = 0.03
    if kind == "ln":
        z = F.layer_norm(h, (3,), gamma, beta, eps)
    elif kind == "bn":
        z = F.batch_norm(h, None, None, gamma, beta, training=True, eps=eps)
    else:
        mean = x.new_tensor([0.1, -2, 1])
        var = x.new_tensor([1, 3, 2])
        z = F.batch_norm(h, mean, var, gamma, beta, training=False, eps=eps)
        torch.testing.assert_close(z, (h - mean) * gamma / (var + eps).sqrt() + beta)
    w = x.new_tensor([0.2, 1, -2])
    y = F.gelu(z) @ w
    # A single row's output is the probe. Only live BN can reach other rows.
    dh, dx = torch.autograd.grad(y[0], (h, x))
    normal = torch.distributions.Normal(x.new_zeros(()), x.new_ones(()))
    u = torch.zeros_like(z)
    u[0] = w * (normal.cdf(z[0]) + z[0] * normal.log_prob(z[0]).exp())
    g = u * gamma
    if kind == "fixed_bn":
        manual = g / (var + eps).sqrt()
    else:
        axis = 0 if kind == "bn" else 1
        c = h - h.mean(axis, keepdim=True)
        r = (c.square().mean(axis, keepdim=True) + eps).sqrt()
        manual = (g - g.mean(axis, keepdim=True)) / r - c * (c * g).mean(
            axis, keepdim=True
        ) / r**3
        torch.testing.assert_close(dh.sum(axis), torch.zeros_like(dh.sum(axis)))
    torch.testing.assert_close(dh, manual)
    torch.testing.assert_close(dx, manual @ a.T)
    assert bool(dx[1:].count_nonzero()) == (kind == "bn")


def test_one_readout_for_all_hidden_jacobians() -> None:
    # The hidden ReLU gates realize one shared readout. Repeating the first
    # gate instead preserves individual feasibility but breaks joint feasibility.
    x = torch.tensor([[1, -1], [-1, 1]], dtype=DT)
    j = torch.stack([torch.autograd.functional.jacobian(F.relu, row) for row in x])
    w = x.new_tensor([3, -2])
    targets = j.mT @ w
    torch.testing.assert_close(targets, torch.diag(w))
    design = torch.cat([j[0].T, j[0].T])
    desired = torch.cat([targets[0], -targets[0]])
    residual = desired - design @ torch.linalg.pinv(design) @ desired
    torch.testing.assert_close(residual, desired)


@pytest.mark.parametrize("kind", ["bn", "ln"])
def test_normalization_rank_at_first_affine_input(kind: str) -> None:
    # Deliberately vary all output probes to exercise the whole gradient matrix.
    rng = torch.Generator().manual_seed(74)
    b, m = (4, 6) if kind == "bn" else (6, 4)
    x = torch.randn(b, 7, dtype=DT, generator=rng, requires_grad=True)
    a = torch.randn(m, 7, dtype=DT, generator=rng)
    h = F.linear(x, a)
    u = torch.randn(b, m, dtype=DT, generator=rng)
    z = (
        F.batch_norm(h, None, None, training=True, eps=0.125)
        if kind == "bn"
        else F.layer_norm(h, (m,), eps=0.125)
    )
    g, v = torch.autograd.grad(z, (h, x), u)
    torch.testing.assert_close(v, g @ a)
    if kind == "bn":
        torch.testing.assert_close(v.sum(0), torch.zeros_like(v[0]))
        assert int(torch.linalg.matrix_rank(v)) == b - 1
    else:
        torch.testing.assert_close(g.sum(1), torch.zeros_like(g[:, 0]))
        assert int(torch.linalg.matrix_rank(v)) == m - 1
