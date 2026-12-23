"""Cross-check the real-valued MMSE-LW formula against the public backward."""

import pytest
import torch

from losses.covariance_snr import MMSELWLoss


@pytest.mark.parametrize("floor", [1e-30, 1e5])
def test_stopped_shrinkage(floor):
    v, b, d = 4, 13, 5
    gen = torch.Generator().manual_seed(83)
    x = torch.randn(v, b, 8, generator=gen, dtype=torch.double, requires_grad=True)
    p = torch.randn(8, d, generator=gen, dtype=torch.double) * torch.arange(1, d + 1)
    z = x @ p + 0.35
    j = 0.03
    loss, info = MMSELWLoss(chol_floor_abs=floor, chol_floor_rel=j)(
        z, return_metrics=True
    )
    assert info["chol_retry_count"] == 0
    dz, dx = torch.autograd.grad(loss, (z, x))
    eye = torch.eye(d, dtype=torch.double)

    def cov(y):
        c = y.mean(0)
        e = (y - c).transpose(0, 1)
        c = c - c.mean(0)
        return e, c, e.mT @ e / (v - 1), c.T @ c / b

    e, c, wb, s = cov(z.detach())
    w = wb.mean(0)
    mu = w.trace() / d
    # Independent object-wise estimate, without the implementation's Gram shortcut.
    alpha = (wb - w).square().sum() / (b * (b - 1) * (w - mu * eye).square().sum())
    if mu < floor:
        alpha = torch.ones_like(mu)
    else:
        assert 0 < alpha < 1
    torch.testing.assert_close(info["alpha_lw"], alpha.float())

    def noise(w):
        m = w.trace() / d
        return (1 - alpha) * w + (alpha * m + j * m.clamp_min(floor)) * eye

    n = noise(w)
    r = torch.linalg.inv(n + s)
    a = r @ s @ r / d
    h = -r @ n @ r / d
    g = (1 - alpha) * a + (alpha + (j if mu > floor else 0)) * a.trace() / d * eye
    expected = 2 * e.transpose(0, 1) @ g / (b * (v - 1)) + 2 * c @ h / (b * v)
    torch.testing.assert_close(dz, expected, atol=1e-12, rtol=1e-9)
    torch.testing.assert_close(dx, expected @ p.T, atol=1e-12, rtol=1e-9)
    assert dz.sum((0, 1)).abs().max() < 1e-12

    def differences(y):
        return y[:, None] - y[None, :]

    for y, grad in ((x.detach(), dx), (z.detach(), dz)):
        assert (differences(y) * differences(grad)).sum(-1).min() >= -1e-12
        means, gm = y.mean(0), grad.mean(0)
        assert (differences(means) * differences(gm)).sum(-1).max() <= 1e-12
        before = differences(means).square().sum(-1)
        after = differences(means - 10 * gm).square().sum(-1)
        assert (after - before).min() >= -1e-12

    def frozen(y):
        _, _, per_object, signal = cov(y)
        matrix = noise(per_object.mean(0))
        return torch.linalg.solve(matrix + signal, matrix).trace() / d

    u = torch.randn(z.shape, generator=gen, dtype=torch.double)
    delta = 1e-5 * u
    slope = (frozen(z.detach() + delta) - frozen(z.detach() - delta)) / 2e-5
    torch.testing.assert_close(slope, (u * dz).sum(), atol=1e-9, rtol=1e-6)
