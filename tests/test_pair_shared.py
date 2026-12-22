"""Independent finite-sample and backward checks for shared matching."""

from statistics import NormalDist

import pytest
import torch
import torch.nn.functional as F

from losses import build_loss


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("name", ["pair_sg", "shared_swd", "pair_shared_swd"])
@pytest.mark.parametrize("v", [2, 8])
def test_shared_reference(name: str, v: int) -> None:
    z = torch.randn(v, 5, 7, generator=gen(10), requires_grad=True)
    ep = name == "pair_sg"
    pair = name.startswith("pair")
    dtype = torch.float64 if ep else torch.float32
    criterion = build_loss(name, num_slices=11).bfloat16()

    def run():
        return criterion(
            z,
            edge_generator=gen(12),
            radius_generator=gen(13),
            slice_generator=gen(14),
            return_metrics=True,
        )

    actual, metrics = run()
    assert torch.equal(actual, run()[0])
    idx = (
        torch.randperm(v, generator=gen(12))[:2] if pair and v > 2 else torch.arange(v)
    )
    centroid = F.normalize(z[idx].to(dtype), dim=-1, eps=1e-8).mean(0)
    radii = torch.randn(5, 7, dtype=dtype, generator=gen(13)).norm(dim=1)
    w = F.normalize(torch.randn(7, 11, dtype=dtype, generator=gen(14)), dim=0)
    x = (centroid @ w) * radii[:, None]
    if ep:
        t = torch.linspace(-3, 3, 33, dtype=dtype)
        phi = (-t.square() / 2).exp()
        off = ~torch.eye(5, dtype=torch.bool)
        u = (((x[:, None] - x[None, :])[off, :, None] * t).cos()).mean(0)
        integrand = (
            u - 2 * (x[..., None] * t).cos().mean(0) * phi + phi.square()
        ) * phi
        expected = torch.trapezoid(integrand, t).mean()
    else:
        q = torch.tensor([NormalDist().inv_cdf(i / 6) for i in range(1, 6)])
        expected = (x.T.sort().values - q).square().mean()
    torch.testing.assert_close(actual, expected.float())
    torch.testing.assert_close(
        metrics["centroid_norm_mean"], centroid.norm(dim=1).mean().float()
    )
    grad = torch.autograd.grad(actual, z)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, z)[0])
    if pair and v > 2:
        assert (grad.flatten(1).norm(dim=1) > 0).sum() == 2


@pytest.mark.parametrize("name", ["pair_sg", "shared_swd", "pair_shared_swd"])
def test_opposite_and_short_rows(name: str) -> None:
    z = torch.randn(6, 4, generator=gen(22))
    z[0].zero_()
    views = torch.stack((z, -z)).requires_grad_()
    loss, metrics = build_loss(name)(views, return_metrics=True)
    loss.backward()
    assert metrics["centroid_norm_mean"] == 0
    assert torch.isfinite(views.grad).all()
    if name == "pair_sg":
        assert views.grad.count_nonzero() == 0


@pytest.mark.parametrize("v", [2, 8])
def test_centroid_pullback(v: int) -> None:
    from losses.gaussian import _shared_draw

    z = torch.randn(v, 3, 7, dtype=torch.float64, generator=gen(8))
    z[:, 0] = 0
    z[:, 0, 0] = 1
    u = F.normalize(z, dim=-1, eps=1e-8)
    c, _ = _shared_draw(z.requires_grad_(), z.dtype, False, None, gen(10))
    g = torch.randn(c.shape, dtype=c.dtype, generator=gen(9))
    g[0] = z[0, 0].detach()
    dz = torch.autograd.grad(c, z, g)[0]
    assert dz[:, 0].count_nonzero() == 0
    energy = g.square().sum(-1) - (u * g).sum(-1).square()
    torch.testing.assert_close(
        dz.square().sum(-1), energy / (v * z.norm(dim=-1)).square()
    )


def test_swd_finite_grid_prefers_shorter_scale() -> None:
    # B=2, a fixed unit-RMS slice. The quantiles are strictly inside [-1,1].
    from losses._common import sliced_wasserstein_2

    x = torch.tensor([[-1.0], [1.0]])
    assert sliced_wasserstein_2(x * NormalDist().inv_cdf(2 / 3)) < sliced_wasserstein_2(
        x
    )


def test_sort_backward_at_zero_cannot_encode_both_descent_rays() -> None:
    from losses._common import sliced_wasserstein_2

    def cost(x):
        return sliced_wasserstein_2(x, num_slices=1, generator=gen(33))

    zero = torch.zeros(2, 1, requires_grad=True)
    base = cost(zero)
    grad = torch.autograd.grad(base, zero)[0]
    # At the all-tied input PyTorch uses a single assignment. Even its
    # nominal uphill direction decreases the re-sorted cost at small scale.
    assert grad.norm() > 0
    for sign in (-1, 1):
        assert cost(sign * 1e-3 * grad) < base
