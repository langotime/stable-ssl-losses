"""Backpropagate every public loss through hidden normalization and a raw linear output."""

import pytest
import torch
import torch.nn.functional as F

from losses import LOSS_REGISTRY, build_loss

DIRECTIONAL = {
    "infonce",
    "cc_pr",
    "angular_log_mmd",
    "shared_gaussianization",
    "spherical_log_sigreg",
    "spherical_log_swd",
}
COVARIANCE = {"mmse_lw", "nested_mmse_lw", "randblock_mmse_lw", "logdet_snr"}
PROJECTOR_FREE = {
    "split_camr",
    "split_soft_nsr",
    "dual_spectral_camr",
    "xfit_reliability",
    "split_ai_camr",
    "kb_lmi",
    "kb_ifr",
    "kb_erhd",
    "frozen_orth",
    "pl_lmi",
    "clpr",
}
GAUSSIAN = {"sigreg", "visreg"}
SLICED = GAUSSIAN | {"spherical_log_sigreg", "spherical_log_swd"}


def _value(name: str, z: torch.Tensor, n_global: int | None = None) -> torch.Tensor:
    options = {}
    if name in SLICED or name in {"angular_log_mmd", "cc_pr"}:
        options["n_global"] = z.shape[0] if n_global is None else n_global
    if name in SLICED:
        return build_loss(name, num_slices=64, **options)(
            z, generator=torch.Generator().manual_seed(317)
        )
    if name == "shared_gaussianization":
        return build_loss(name, num_slices=64)(
            z,
            radius_generator=torch.Generator().manual_seed(719),
            slice_generator=torch.Generator().manual_seed(831),
        )
    if name == "randblock_mmse_lw":
        return build_loss(name, block_dim=2)(z, generator=torch.Generator().manual_seed(317))
    return build_loss(name, **options)(z)


@pytest.mark.parametrize("name", [*sorted(LOSS_REGISTRY), "sigreg_two_anchors"])
@pytest.mark.parametrize("axis", ["batch", "layer"])
def test_head_pullback(name: str, axis: str) -> None:
    gen = torch.Generator().manual_seed(276)
    eps = 0.01
    two = name == "sigreg_two_anchors"
    views = 8 if two else 3
    x = torch.randn(
        views * 9, 7, generator=gen, dtype=torch.float64, requires_grad=True
    )
    w = torch.randn(7, 4, generator=gen, dtype=x.dtype)
    dim = 0 if axis == "batch" else 1
    y = (
        F.batch_norm(x, None, None, training=True, eps=eps)
        if dim == 0
        else F.layer_norm(x, (7,), eps=eps)
    )
    z = (y.tanh() @ w).reshape(views, 9, 4)
    assert z.norm(dim=-1).min() > 1e-6
    if two:
        name = "sigreg"
    loss = _value(name, z, 2 if two else None)
    gx, gz = torch.autograd.grad(loss, (x, z))
    assert torch.isfinite(loss) and gx.norm() > 0 and gz.norm() > 0
    # J^T times the actual loss gradient, including the off-diagonal terms of train BN.
    v = (gz.reshape(-1, 4) @ w.T) * (1 - y.tanh().square())
    r = (x.var(dim, correction=0, keepdim=True) + eps).sqrt()
    expected = (v - v.mean(dim, keepdim=True) - y * (v * y).mean(dim, keepdim=True)) / r
    torch.testing.assert_close(gx, expected, rtol=1e-8, atol=1e-10)
    radial = (z * gz).sum(-1)
    relative = radial.norm() / (z.norm() * gz.norm())
    if name in DIRECTIONAL:
        assert relative < 1e-6
        denom = z.norm(dim=-1) * gz.norm(dim=-1)
        assert (radial.abs() / denom.clamp_min(1e-15)).max() < 2e-6
        scales = 0.5 + torch.rand(views, 9, 1, generator=gen, dtype=x.dtype)
        assert (scales * z).norm(dim=-1).min() > 1e-6
        torch.testing.assert_close(loss, _value(name, scales * z), rtol=2e-5, atol=2e-6)
    elif name in COVARIANCE:
        assert relative > 1e-6
        assert radial.sum().abs() < 1e-9 * z.norm() * gz.norm()
        torch.testing.assert_close(loss, _value(name, 2 * z))
    elif name in PROJECTOR_FREE:
        # Global scale invariance holds exactly; m* in Diff-KB is detached, so
        # sum(z * gz) reflects the small detached-center offset rather than 0.
        torch.testing.assert_close(loss, _value(name, 2 * z), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(loss, _value(name, 0.5 * z), rtol=1e-4, atol=1e-5)
    else:
        assert name in GAUSSIAN
        assert radial.sum().abs() > 1e-6 * z.norm() * gz.norm()
        assert relative > 1e-6
        assert not torch.isclose(loss, _value(name, 2 * z, 2 if two else None))


def test_signed_agreement_and_energy_budget() -> None:
    g, h = torch.tensor([1.0, 1]), torch.tensor([2.0, -1.5])
    j = torch.diag(torch.tensor([1.0, 3]))
    assert g @ (g + h) > 0 and (j.T @ g) @ (j.T @ (g + h)) < 0
    rect = torch.tensor([[1.0, 2, 3], [0, 2, -1]])
    torch.testing.assert_close((rect.T @ g) @ (rect.T @ h), g @ (rect @ rect.T) @ h)
    mild = torch.diag(torch.tensor([1.0, 1.1]))
    r = g + h
    residual = mild @ mild.T @ r - r
    assert 0 < g.norm() * residual.norm() < g @ r
    assert (mild.T @ g) @ (mild.T @ r) > 0
    x = F.normalize(torch.tensor([[1.0, 3], [-2.0, -1], [1.0, -2]]))
    torch.testing.assert_close(
        x.var(0, correction=0).sum() + x.mean(0).square().sum(), x.new_tensor(1.0)
    )
    x[0].zero_()
    assert x.var(0, correction=0).sum() + x.mean(0).square().sum() < 1


@pytest.mark.parametrize("axis", ["batch", "layer"])
def test_gradient_inner_product(axis: str) -> None:
    gen = torch.Generator().manual_seed(432)
    x = torch.randn(7, 5, generator=gen, dtype=torch.float64, requires_grad=True)
    w = torch.randn(5, 3, generator=gen, dtype=x.dtype)

    def head(t: torch.Tensor) -> torch.Tensor:
        y = (
            F.batch_norm(t, None, None, training=True)
            if axis == "batch"
            else F.layer_norm(t, (5,))
        )
        return y.tanh() @ w

    z = head(x)
    r = torch.randn(z.shape, generator=gen, dtype=x.dtype)
    g = r + 0.01 * torch.randn(z.shape, generator=gen, dtype=x.dtype)
    jr = torch.autograd.grad(z, x, r, retain_graph=True)[0]
    jg = torch.autograd.grad(z, x, g)[0]
    _, u = torch.autograd.functional.jvp(head, x, jr)
    torch.testing.assert_close((jg * jr).sum(), (g * u).sum())
    c = u.square().sum() / (u * r).sum()
    assert c > 0 and 0 < g.norm() * (u - c * r).norm() < c * (g * r).sum()
    assert (jg * jr).sum() > 0
