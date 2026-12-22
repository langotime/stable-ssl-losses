"""CPU smoke & mathematical invariant regression tests for all SSL anti-collapse losses."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from losses import (
    LOSS_REGISTRY,
    AngularLogMMDLoss,
    CCPRLoss,
    InfoNCELoss,
    LogDetSNRLoss,
    MMSELWLoss,
    SharedGaussianizationLoss,
    SIGRegLoss,
    SphericalLogSIGRegLoss,
    SphericalLogSWDLoss,
    VISRegLoss,
    build_loss,
)
from losses._common import spherical_positive_coherence
from losses.covariance_snr import _cluster_lw_anova_cholesky
from losses.spherical import (
    _spherical_gaussian_uniform_expectation,
    _unbiased_m2_per_view,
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
    for val in metrics.values():
        assert val.dtype == torch.float32
        assert torch.isfinite(val)

    loss.backward()
    assert views.grad is not None
    assert torch.isfinite(views.grad).all()
    assert views.grad.norm().item() > 0.0


@pytest.mark.parametrize("name", ALL_LOSS_NAMES)
def test_bf16_autocast_returns_fp32_finite(name: str) -> None:
    views = _make_views(v=2, b=12, d=24, seed=7)
    criterion = build_loss(name, **_fast_kwargs(name))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss, metrics = criterion(views, return_metrics=True)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    for val in metrics.values():
        assert val.dtype == torch.float32
    loss.backward()
    assert views.grad is not None and torch.isfinite(views.grad).all()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SIGRegLoss(num_slices=32),
        lambda: SharedGaussianizationLoss(num_slices=32),
        lambda: SphericalLogSIGRegLoss(num_slices=32),
    ],
)
def test_module_bfloat16_cast_preserves_quadrature_precision(factory) -> None:
    # Calling .bfloat16() on the criterion must not crash or corrupt quadrature constants
    views = _make_views(v=2, b=12, d=16, seed=33).detach()
    c_ref = factory()
    c_cast = factory().bfloat16()

    g1 = torch.Generator().manual_seed(77)
    g2 = torch.Generator().manual_seed(77)
    if isinstance(c_ref, SharedGaussianizationLoss):
        l_ref = c_ref(views, radius_generator=torch.Generator().manual_seed(11), slice_generator=g1)
        l_cast = c_cast(views, radius_generator=torch.Generator().manual_seed(11), slice_generator=g2)
    else:
        l_ref = c_ref(views, generator=g1)
        l_cast = c_cast(views, generator=g2)

    assert l_cast.dtype == torch.float32
    assert torch.allclose(l_ref, l_cast, atol=1e-6, rtol=1e-5)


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


def test_mmse_lw_rescues_small_batch_singularity_and_edge_cases() -> None:
    # 1. Strict inequality B*V - 1 = 31 < D = 64
    z_shrunk = _make_views(v=4, b=8, d=64, seed=3)
    z_unshrunk = z_shrunk.detach().clone().requires_grad_(True)

    loss_lw, m_lw = MMSELWLoss(shrink=True)(z_shrunk, return_metrics=True)
    loss_raw, _ = MMSELWLoss(shrink=False)(z_unshrunk, return_metrics=True)
    loss_lw.backward()
    loss_raw.backward()

    expected_const = 1.0 - (8.0 - 1.0) / 64.0
    assert abs(loss_raw.item() - expected_const) < 1e-5
    assert z_unshrunk.grad is not None and z_shrunk.grad is not None
    assert z_shrunk.grad.norm().item() > 100.0 * z_unshrunk.grad.norm().item()
    assert m_lw["alpha_lw"].item() > 0.5

    # 2. Equality boundary B*V - 1 = D (B=2, V=2, D=3): generic full-rank R -> ~2/3; zeros -> 1.0
    z_eq = _make_views(v=2, b=2, d=3, seed=99).detach()
    l_eq = MMSELWLoss(shrink=False)(z_eq)
    assert abs(l_eq.item() - (1.0 - 1.0 / 3.0)) < 1e-4
    l_zero = MMSELWLoss(shrink=False)(torch.zeros(2, 2, 3))
    assert abs(l_zero.item() - 1.0) < 1e-5


def test_logdet_snr_matches_independent_slogdet() -> None:
    views = _make_views(v=4, b=16, d=20, seed=17).detach()
    loss = LogDetSNRLoss()(views)
    cov = _cluster_lw_anova_cholesky(views, shrink=True)
    sigma_w_tilde = cov["l_w"] @ cov["l_w"].T
    sigma_t_tilde = cov["l_t"] @ cov["l_t"].T
    _, logdet_w = torch.linalg.slogdet(sigma_w_tilde)
    _, logdet_t = torch.linalg.slogdet(sigma_t_tilde)
    expected = ((logdet_w - logdet_t) / (2.0 * 20.0)).to(torch.float32)
    assert torch.allclose(loss, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("floor", ["exact_b1", "inv_min_bd", "inv_sqrt_bd", "const_tan_bd", "inv_d", 0.01])
@pytest.mark.parametrize(("b", "d"), [(12, 32), (32, 12)])
def test_ccpr_floor_modes(floor: str | float, b: int, d: int) -> None:
    views = _make_views(v=3, b=b, d=d, seed=5)
    loss, metrics = CCPRLoss(floor=floor)(views, return_metrics=True)
    assert torch.isfinite(loss)
    assert metrics["floor"].item() > 0.0
    loss.backward()
    assert views.grad is not None and torch.isfinite(views.grad).all()


def _coherence_reference(z: torch.Tensor, n_global: int | None) -> torch.Tensor:
    anchors = range(n_global or len(z))
    pairs = [(z[v] * z[u]).sum(-1) for u in anchors for v in range(len(z)) if v != u]
    return (1 + torch.stack(pairs).mean()) / 2


@pytest.mark.parametrize(("b", "d"), [(2, 3), (4, 4), (5, 3)])
@pytest.mark.parametrize("tiny_rows", [False, True])
def test_ccpr_pair_sum_and_diagonal(b: int, d: int, tiny_rows: bool) -> None:
    views = _make_views(v=3, b=b, d=d).detach()
    if tiny_rows:
        views[:, :2] = 0
        views[:, 1, 0] = 5e-7
    views.requires_grad_()
    z = F.normalize(views, dim=-1, eps=1e-6)
    # Independent ordered-pair reference for both optimized branches.
    pairs = [(z[:, i] * z[:, j]).sum(-1).square() for i in range(b) for j in range(b) if i != j]
    m2 = _unbiased_m2_per_view(z)
    reference = torch.stack(pairs).mean(0)
    torch.testing.assert_close(m2, reference)

    loss, metrics = CCPRLoss(n_global=2)(views, return_metrics=True)
    torch.testing.assert_close(metrics["m2_mean"], m2.mean())
    torch.testing.assert_close(metrics["floor"], torch.tensor(1 / (b - 1)))
    second_moment = z.transpose(1, 2) @ z / b
    full = b / (b - 1) * second_moment.square().sum((1, 2))
    diagonal = z.square().sum(-1).square().sum(-1) / (b * (b - 1))
    torch.testing.assert_close(m2 + diagonal, full)
    if tiny_rows:
        assert (m2 + metrics["floor"] > full).all()
    else:
        torch.testing.assert_close(m2 + metrics["floor"], full)

    inv = _coherence_reference(z, 2).clamp_min(1e-6)
    expected = -inv.log() + 0.5 * (reference + 1 / (b - 1)).log().mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, views)[0], torch.autograd.grad(expected, views)[0])


@pytest.mark.parametrize("d", [1, 2])
def test_ccpr_zero_rows(d: int) -> None:
    # Both branches have M2 = 0 and full second moment zero, but the floor is 1.
    _, metrics = CCPRLoss()(torch.zeros(2, 2, d), return_metrics=True)
    assert metrics["m2_mean"] == 0
    assert metrics["floor"] == 1


@pytest.mark.parametrize("n_global", [1, 2, None])
def test_coherence_matches_ordered_pairs(n_global: int | None) -> None:
    views = _make_views(v=4, b=3, d=5).detach()
    views[0, :2] = 0
    views[0, 1, 0] = 5e-7
    z = F.normalize(views, dim=-1, eps=1e-6)
    expected = _coherence_reference(z, n_global)
    safe, raw = spherical_positive_coherence(z, n_global=n_global)
    torch.testing.assert_close(raw, expected)
    torch.testing.assert_close(safe, expected.clamp_min(1e-6))


def test_coherence_antipodal_views() -> None:
    views = torch.stack([torch.eye(2), -torch.eye(2)])
    safe, raw = spherical_positive_coherence(views)
    assert raw.item() == 0
    assert safe.item() == pytest.approx(1e-6)
    # Orthogonal rows give M2 = 0 and B = 2 gives floor = 1.
    torch.testing.assert_close(CCPRLoss()(views), -safe.log())


def test_visreg_stop_grad_differs_from_unstopped_std() -> None:
    views = _make_views(v=4, b=24, d=32, seed=9)
    gen = torch.Generator().manual_seed(123)
    loss, metrics = VISRegLoss(num_slices=64, lamb=0.6)(views, generator=gen, return_metrics=True)
    for key in ("inv_mse", "visreg_scale", "visreg_shape", "visreg_center"):
        assert key in metrics and torch.isfinite(metrics[key])
    grad_detached = torch.autograd.grad(loss, views)[0]

    # Compare against a version where std is NOT detached inside SWD
    views2 = views.detach().clone().requires_grad_(True)
    zf = views2.float()
    inv_loss = (zf - zf.mean(dim=0, keepdim=True)).square().mean()
    mu = zf.mean(dim=1, keepdim=True)
    z_c = zf - mu
    std = z_c.norm(dim=1).div(math.sqrt(24.0)).clamp_min(1e-6)
    z_norm_unstopped = z_c / std.unsqueeze(1)
    dirs = F.normalize(torch.randn(32, 64, generator=torch.Generator().manual_seed(123)), p=2, dim=0, eps=1e-8)
    q = torch.linspace(1, 24, 24) / 25.0
    target = (torch.erfinv(2.0 * q - 1.0) * math.sqrt(2.0)).view(1, 24, 1)
    shape_unstopped = ((z_norm_unstopped @ dirs).sort(dim=1).values - target).square().mean()
    loss_unstopped = 0.4 * inv_loss + 0.6 * ((std - 1.0).square().mean() + shape_unstopped + mu.square().mean())
    grad_unstopped = torch.autograd.grad(loss_unstopped, views2)[0]

    assert not torch.allclose(grad_detached, grad_unstopped, atol=1e-4)


def test_sigreg_symmetric_quadrature_matches_explicit_33_knot_trapezoid() -> None:
    views = _make_views(v=3, b=20, d=16, seed=13).detach()
    crit = SIGRegLoss(num_slices=32, num_knots=17, t_max=3.0, lamb=0.02, n_global=2)
    _, metrics = crit(views, generator=torch.Generator().manual_seed(55), return_metrics=True)

    # Explicit 33-knot trapezoid over [-3, 3]
    t_full = torch.linspace(-3.0, 3.0, 33, dtype=torch.float32)
    phi_full = torch.exp(-0.5 * t_full.square())
    dirs = F.normalize(torch.randn(16, 32, generator=torch.Generator().manual_seed(55)), p=2, dim=0, eps=1e-8)
    stats = []
    for v_idx in range(3):
        x_t = (views[v_idx].float() @ dirs).unsqueeze(-1) * t_full.view(1, 1, -1)
        err = (x_t.cos().mean(dim=0) - phi_full).square() + x_t.sin().mean(dim=0).square()
        integral = torch.trapezoid(err * phi_full, t_full, dim=-1) * 20.0
        stats.append(integral.mean())
    expected_sigreg = torch.stack(stats).mean()
    assert torch.allclose(metrics["sigreg"], expected_sigreg, atol=1e-5, rtol=1e-5)


def test_angular_log_mmd_expectation_and_convergence_guard() -> None:
    # For D=2, E[exp(kappa * (cos theta - 1))] = exp(-kappa) * I_0(kappa)
    kappa = 4.0 / 3.0
    eu = _spherical_gaussian_uniform_expectation(2, kappa)
    i0_ref = float(torch.special.i0(torch.tensor(kappa, dtype=torch.float64)).item())
    assert abs(eu - math.exp(-kappa) * i0_ref) < 1e-12

    # Non-positive t_kernel rejected; extreme t_kernel fails loudly instead of silent truncation
    with pytest.raises(ValueError):
        AngularLogMMDLoss(t_kernel=0.0)
    with pytest.raises((OverflowError, RuntimeError)):
        _spherical_gaussian_uniform_expectation(2, 1000.0)


def test_infonce_matches_independent_reference() -> None:
    views = _make_views(v=3, b=6, d=12, seed=41).detach()
    tau = 0.2
    loss = InfoNCELoss(temperature=tau)(views)

    z = F.normalize(views.float(), p=2, dim=-1, eps=1e-6).reshape(18, 12)
    sim = (z @ z.T) / tau
    terms = []
    for i in range(18):
        obj_i = i % 6
        denom = torch.logsumexp(torch.tensor([sim[i, j] for j in range(18) if j != i]), dim=0)
        for j in range(18):
            if j != i and (j % 6) == obj_i:
                terms.append(-(sim[i, j] - denom))
    expected = torch.stack(terms).mean()
    assert torch.allclose(loss, expected, atol=1e-5)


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
