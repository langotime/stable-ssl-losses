"""CPU smoke & mathematical invariant tests for all SSL anti-collapse losses."""

from __future__ import annotations

import pytest
import torch
from losses import (
    LOSS_REGISTRY,
    AngularLogMMDLoss,
    CCPRLoss,
    InfoNCELoss,
    MMSELWLoss,
    SharedGaussianizationLoss,
    SIGRegLoss,
    SphericalLogSIGRegLoss,
    SphericalLogSWDLoss,
    VISRegLoss,
    build_loss,
)

ALL_LOSS_NAMES = list(LOSS_REGISTRY.keys())


def _make_views(v: int = 4, b: int = 16, d: int = 32, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(1, b, d, generator=g)
    noise = 0.25 * torch.randn(v, b, d, generator=g)
    return (base + noise).requires_grad_(True)


def _fast_kwargs(name: str) -> dict:
    if name in ("spherical_log_swd", "spherical_log_sigreg", "shared_gaussianization", "sigreg", "visreg"):
        return {"num_slices": 64}
    return {}


@pytest.mark.parametrize("name", ALL_LOSS_NAMES)
def test_forward_backward_and_metrics(name: str) -> None:
    views = _make_views(v=4, b=16, d=32, seed=42)
    criterion = build_loss(name, **_fast_kwargs(name))
    loss, metrics = criterion(views, return_metrics=True)

    assert loss.ndim == 0
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    assert isinstance(metrics, dict) and len(metrics) >= 1

    loss.backward()
    assert views.grad is not None
    assert torch.isfinite(views.grad).all()
    assert views.grad.norm().item() > 0.0


@pytest.mark.parametrize("name", ALL_LOSS_NAMES)
def test_bf16_autocast_returns_fp32_finite(name: str) -> None:
    views = _make_views(v=2, b=12, d=24, seed=7)
    criterion = build_loss(name, **_fast_kwargs(name))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = criterion(views)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert views.grad is not None and torch.isfinite(views.grad).all()


@pytest.mark.parametrize(
    "name",
    ["mmse_lw", "logdet_snr", "cc_pr", "angular_log_mmd", "infonce"],
)
def test_deterministic_global_scale_invariance(name: str) -> None:
    z1 = _make_views(v=4, b=16, d=24, seed=11).detach()
    z2 = z1 * 7.5
    criterion = build_loss(name)
    l1 = criterion(z1)
    l2 = criterion(z2)
    assert torch.allclose(l1, l2, rtol=1e-4, atol=1e-5), f"{name}: {l1.item()} vs {l2.item()}"


@pytest.mark.parametrize(
    "criterion",
    [
        CCPRLoss(),
        SphericalLogSWDLoss(num_slices=64),
        SphericalLogSIGRegLoss(num_slices=64),
        AngularLogMMDLoss(),
        SharedGaussianizationLoss(num_slices=64),
        InfoNCELoss(),
    ],
)
def test_zero_per_sample_radial_gradient(criterion: torch.nn.Module) -> None:
    views = _make_views(v=4, b=16, d=24, seed=19)
    loss = criterion(views)
    grad = torch.autograd.grad(loss, views)[0].double()
    z = views.detach().double()
    u = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    g_rad = (grad * u).sum(dim=-1, keepdim=True) * u
    rad_frac = float(g_rad.square().sum() / grad.square().sum().clamp_min(1e-30))
    assert rad_frac < 1e-10, f"{criterion.__class__.__name__} leaked radial gradient: {rad_frac}"


def test_mmse_lw_rescues_small_batch_singularity() -> None:
    # B*V - 1 = 31 < D = 64: unshrunk zero-jitter MMSE hits constant 1 - (B-1)/D = 1 - 7/64
    z_shrunk = _make_views(v=4, b=8, d=64, seed=3)
    z_unshrunk = z_shrunk.detach().clone().requires_grad_(True)

    loss_lw, m_lw = MMSELWLoss(shrink=True)(z_shrunk, return_metrics=True)
    loss_raw, _ = MMSELWLoss(shrink=False)(z_unshrunk, return_metrics=True)

    loss_lw.backward()
    loss_raw.backward()

    expected_const = 1.0 - (8.0 - 1.0) / 64.0
    assert abs(loss_raw.item() - expected_const) < 1e-5
    assert z_unshrunk.grad is not None
    assert z_shrunk.grad is not None
    assert z_shrunk.grad.norm().item() > 100.0 * z_unshrunk.grad.norm().item()
    assert m_lw["alpha_lw"].item() > 0.5


@pytest.mark.parametrize("floor", ["exact_b1", "inv_min_bd", "inv_sqrt_bd", "const_tan_bd", "inv_d", 0.01])
def test_ccpr_floor_modes(floor: str | float) -> None:
    views = _make_views(v=4, b=12, d=32, seed=5)
    loss, metrics = CCPRLoss(floor=floor)(views, return_metrics=True)
    assert torch.isfinite(loss)
    assert metrics["floor"].item() > 0.0
    loss.backward()
    assert views.grad is not None and torch.isfinite(views.grad).all()


def test_visreg_stop_grad_scale_shape_center() -> None:
    views = _make_views(v=4, b=24, d=32, seed=9)
    loss, metrics = VISRegLoss(num_slices=64, lamb=0.6)(views, return_metrics=True)
    assert torch.isfinite(loss)
    for key in ("inv_mse", "visreg_scale", "visreg_shape", "visreg_center"):
        assert key in metrics and torch.isfinite(metrics[key])
    loss.backward()
    assert views.grad is not None and torch.isfinite(views.grad).all()


def test_sigreg_n_global_and_symmetric_quadrature() -> None:
    views = _make_views(v=4, b=24, d=32, seed=13)
    loss, metrics = SIGRegLoss(num_slices=64, lamb=0.02, n_global=2)(views, return_metrics=True)
    assert torch.isfinite(loss)
    assert metrics["sigreg"].item() >= 0.0
    loss.backward()
    assert views.grad is not None and torch.isfinite(views.grad).all()


def test_shared_gaussianization_reproducible_with_generators() -> None:
    views = _make_views(v=4, b=16, d=24, seed=21).detach()
    crit = SharedGaussianizationLoss(num_slices=64)
    l1 = crit(
        views,
        radius_generator=torch.Generator().manual_seed(101),
        slice_generator=torch.Generator().manual_seed(202),
    )
    l2 = crit(
        views,
        radius_generator=torch.Generator().manual_seed(101),
        slice_generator=torch.Generator().manual_seed(202),
    )
    assert torch.allclose(l1, l2, atol=1e-7)
