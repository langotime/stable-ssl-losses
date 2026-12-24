"""CPU smoke & mathematical invariant regression tests for all SSL anti-collapse losses."""

from __future__ import annotations

import math
from itertools import permutations, product
from statistics import NormalDist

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
from losses._common import (
    ep_u_statistic,
    sliced_wasserstein_2,
    spherical_positive_coherence,
)
from losses.covariance_snr import (
    _build_helmert_matrix,
    _cluster_lw_anova_cholesky,
    _NoiseFraction,
)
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


@pytest.mark.parametrize("n", [1, 2, 3, 8, 17])
def test_helmert_centering(n: int) -> None:
    z = torch.randn(n, 5, generator=torch.Generator().manual_seed(31), dtype=torch.float64, requires_grad=True)
    q = _build_helmert_matrix(n, device=z.device, dtype=z.dtype)
    assert q.shape == (n, n - 1)
    # The Gram alone would not detect a change of signs or column order.
    k = torch.arange(1, n, dtype=z.dtype)[:, None]
    rows = q.T @ z
    torch.testing.assert_close(rows, (z.cumsum(0)[:-1] - k * z[1:]) / (k * (k + 1)).sqrt())
    centered = z - z.mean(0)
    gram = rows.T @ rows
    direct = centered.T @ centered
    torch.testing.assert_close(gram, direct)
    _check_value_and_grad(gram.square().sum(), direct.square().sum(), z)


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


@pytest.mark.parametrize("criterion", [MMSELWLoss, LogDetSNRLoss])
@pytest.mark.parametrize(
    ("shrink", "b", "d", "rel"),
    [(True, 16, 5, 1e-3), (True, 3, 8, 0.0), (False, 3, 8, 1e-3), (False, 4, 12, 1e-3)],
)
def test_covariance_ratios(criterion: type[torch.nn.Module], shrink: bool, b: int, d: int, rel: float) -> None:
    # Direct object scatters and deviations, independent of the flattened and Gram shortcuts.
    v = 3
    views = _make_views(v=v, b=b, d=d, seed=17).detach()
    views[..., 0] *= 4
    views.requires_grad_()
    z = views.double()
    means = z.mean(0)
    residuals = (z - means).transpose(0, 1)
    clusters = residuals.mT @ residuals / (v - 1)
    w = clusters.mean(0)
    c = means - means.mean(0)
    signal = c.T @ c / b
    eye = torch.eye(d, dtype=z.dtype)
    mu = w.trace() / d
    delta = (w - mu * eye).square().sum()
    dispersion = (clusters - w).square().sum() / (b * (b - 1))
    alpha = (dispersion / delta).detach() if shrink else 0.0
    if shrink:
        assert 0 < alpha < 1  # Test the stop-gradient away from clipping and degeneracy.
    # At D = BV - 1, shrinkage alone suffices. Use positive jitter for unshrunk solves.
    noise = (1 - alpha) * w + (alpha + rel) * mu * eye
    total = noise + signal
    if criterion is MMSELWLoss:
        expected = torch.linalg.solve(total, noise).trace() / d
    else:
        expected = (torch.linalg.slogdet(noise)[1] - torch.linalg.slogdet(total)[1]) / (2 * d)
    actual, metrics = criterion(shrink=shrink, chol_floor_rel=rel)(views, return_metrics=True)
    assert metrics["chol_retry_count"] == 0
    assert metrics["alpha_lw"].item() == pytest.approx(float(alpha))
    _check_value_and_grad(actual, expected.float(), views)


@pytest.mark.parametrize(
    ("b", "d", "signal", "shrink", "dependent"),
    [
        # Low-rank (B <= D) path, including B == D and unshrunk (BV - 1 > D)
        (6, 10, 2.0, True, False),
        (6, 10, 20.0, True, False),
        (6, 10, 0.0, True, False),
        (6, 10, 2.0, True, True),
        (6, 10, 2.0, False, False),
        (6, 6, 2.0, True, False),
        # Large-batch (B > D) path
        (12, 6, 2.0, True, False),
        (12, 6, 1e4, True, False),
        (12, 6, 1e6, True, False),
        (12, 6, 0.0, True, False),
        (12, 6, 2.0, True, True),
        (12, 6, 2.0, False, True),
    ],
)
def test_mmse_backward_matches_two_cholesky_autograd(
    b: int, d: int, signal: float, shrink: bool, dependent: bool
) -> None:
    generator = torch.Generator().manual_seed(0)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    views = signal * randn(1, b, d) + randn(4, b, d)
    if dependent:
        r = d // 2
        views[..., r:] = views[..., :r] @ randn(r, d - r)
    views.requires_grad_()
    l_w, _, _, l_t, _ = _cluster_lw_anova_cholesky(views, factor_noise=True, shrink=shrink)
    expected = torch.linalg.solve_triangular(l_t, l_w, upper=False).square().sum() / d
    want = torch.autograd.grad(expected, views)[0]
    actual, metrics = MMSELWLoss(shrink=shrink)(views, return_metrics=True)
    got = torch.autograd.grad(actual, views)[0]
    assert metrics["chol_retry_count"] == 0
    if dependent and not shrink:
        assert torch.isfinite(got).all()
        # Two-Cholesky loses ~1e-4 on rank-deficient unshrunk T (cond ~1e12).
        assert actual.item() == pytest.approx(expected.item(), rel=1e-3)
        assert (got - want).norm() <= 2e-2 * want.norm()
    else:
        assert actual.item() == pytest.approx(expected.item(), rel=1e-6)
        assert (got - want).norm() <= 1e-8 * want.norm()


@pytest.mark.parametrize("regime", ["high_snr", "near_collapse"])
def test_mmse_backward_no_cancellation_extremes(regime: str) -> None:
    """Verify _NoiseFraction avoids high-SNR and near-collapse cancellation."""
    g = torch.Generator().manual_seed(7)
    b, d = 8, 6  # Full-rank S_B (B > D)
    noise_base = torch.randn(10, d, generator=g, dtype=torch.float64)
    n_mat = noise_base.T @ noise_base / 10.0 + 0.1 * torch.eye(d, dtype=torch.float64)
    c_raw = torch.randn(b, d, generator=g, dtype=torch.float64)
    c_raw = c_raw - c_raw.mean(0, keepdim=True)
    scale = 1e6 if regime == "high_snr" else 1e-6
    c_mat = scale * c_raw
    s_mat = (c_mat.T @ c_mat) / float(b)

    l_t = torch.linalg.cholesky((n_mat + s_mat).detach())
    n1, c1 = n_mat.clone().requires_grad_(), c_mat.clone().requires_grad_()
    loss_nf = _NoiseFraction.apply(n1, c1, l_t)
    gn_nf, gc_nf = torch.autograd.grad(loss_nf, (n1, c1))

    n3, c3 = n_mat.clone().requires_grad_(), c_mat.clone().requires_grad_()
    lw3 = torch.linalg.cholesky(n3)
    lt3 = torch.linalg.cholesky(n3 + (c3.T @ c3) / float(b))
    loss_two = torch.linalg.solve_triangular(lt3, lw3, upper=False).square().sum() / float(d)
    gn_two, gc_two = torch.autograd.grad(loss_two, (n3, c3))

    assert loss_nf.item() == pytest.approx(loss_two.item(), rel=1e-11, abs=0.0)
    assert (gc_nf - gc_two).norm() <= 1e-11 * gc_two.norm()
    if regime == "high_snr":
        assert (gn_nf - gn_two).norm() <= 1e-11 * gn_two.norm()
        # Rank-deficient high-SNR (B <= D): Pillai lower bound 1 - (B-1)/D holds tightly and grads are finite.
        c_rd = 1e6 * torch.randn(5, 10, generator=g, dtype=torch.float64)
        c_rd = c_rd - c_rd.mean(0, keepdim=True)
        n_10 = torch.eye(10, dtype=torch.float64).requires_grad_()
        c_rd_req = c_rd.clone().requires_grad_()
        lt_10 = torch.linalg.cholesky((n_10 + (c_rd_req.T @ c_rd_req) / 5.0).detach())
        loss_rd = _NoiseFraction.apply(n_10, c_rd_req, lt_10)
        gn_rd, gc_rd = torch.autograd.grad(loss_rd, (n_10, c_rd_req))
        assert loss_rd.item() >= 1.0 - 4.0 / 10.0 - 1e-14
        assert loss_rd.item() == pytest.approx(0.6, abs=1e-10)
        assert torch.isfinite(gn_rd).all() and torch.isfinite(gc_rd).all()
    else:
        # Exact diagonal near-collapse check (where two-Cholesky loses digits in dL/dN).
        diag_n = torch.eye(d, dtype=torch.float64)
        diag_c = 1e-7 * torch.eye(d, dtype=torch.float64)
        diag_s = (diag_c.T @ diag_c) / float(d)
        lt_diag = torch.linalg.cholesky(diag_n + diag_s)
        dn_in, dc_in = diag_n.clone().requires_grad_(), diag_c.clone().requires_grad_()
        gn_exact = torch.diag(torch.diagonal(diag_s) / ((1.0 + torch.diagonal(diag_s)).square() * d))
        gn_nf_d = torch.autograd.grad(_NoiseFraction.apply(dn_in, dc_in, lt_diag), dn_in)[0]
        assert (gn_nf_d - gn_exact).norm() <= 1e-14 * gn_exact.norm()


def test_mmse_ill_conditioned_large_batch_regressions() -> None:
    """Regressions for B > D ill-conditioned noise: upper bound at S_B=0 and near-null residual grad."""
    # Case 1 (coincident centroids, B=3 > D=2, rank-1 anisotropic noise with default jitter):
    # Loss must equal 1.0 exactly (never > 1.0) with zero gradient.
    views_zero = torch.stack(
        [torch.ones(3, 2, dtype=torch.float64), -torch.ones(3, 2, dtype=torch.float64)]
    ).requires_grad_()
    loss_zero, metrics_zero = MMSELWLoss()(views_zero, return_metrics=True)
    grad_zero = torch.autograd.grad(loss_zero, views_zero)[0]
    assert metrics_zero["chol_retry_count"] == 0
    assert loss_zero.item() == 1.0
    assert grad_zero.norm().item() == 0.0

    # Case 2 (V=2, B=4 > D=2, rank-1 centroids + tiny orthogonal residual perturbation t=2^-20):
    # Exact dL/dt is ~2.35e-19; squared-S_B dense solves blow up to ~-0.15.
    y = torch.tensor([1.0, 6.0], dtype=torch.float64)
    u = torch.tensor([-6.0, 1.0], dtype=torch.float64)
    s = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
    t = torch.tensor(2.0**-20, dtype=torch.float64, requires_grad=True)
    centers = torch.stack([y, -y, y, -y])
    residuals = y.unsqueeze(0) + (s * t).unsqueeze(1) * u.unsqueeze(0)
    loss_ill = MMSELWLoss()(torch.stack([centers + residuals, centers - residuals]))
    dldt = torch.autograd.grad(loss_ill, t)[0].item()
    assert abs(dldt) < 1e-12


def test_mmse_second_derivatives_and_hvp() -> None:
    generator = torch.Generator().manual_seed(1)
    for b, d in [(4, 4), (7, 4)]:  # Both B <= D and B > D branches
        noise = torch.randn(9, d, generator=generator, dtype=torch.float64).requires_grad_()
        centroids = torch.randn(b, d, generator=generator, dtype=torch.float64).requires_grad_()

        def nf(e: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            n = e.T @ e
            lt = torch.linalg.cholesky((n + c.T @ c / c.shape[0]).detach())
            return _NoiseFraction.apply(n, c, lt)

        assert torch.autograd.gradcheck(nf, (noise, centroids))
        assert torch.autograd.gradgradcheck(nf, (noise, centroids))

    # End-to-end Hessian-vector product match vs two-Cholesky for both B <= D and B > D.
    g2 = torch.Generator().manual_seed(2)
    for b, d in [(4, 6), (8, 4)]:
        views = 2.0 * torch.randn(1, b, d, generator=g2, dtype=torch.float64) + torch.randn(
            3, b, d, generator=g2, dtype=torch.float64
        )
        tangent = torch.randn_like(views)
        v_ref = views.clone().requires_grad_()
        l_w, _, _, l_t, _ = _cluster_lw_anova_cholesky(v_ref, factor_noise=True, shrink=True)
        g_ref = torch.autograd.grad(
            torch.linalg.solve_triangular(l_t, l_w, upper=False).square().sum() / float(d),
            v_ref,
            create_graph=True,
        )[0]
        hvp_ref = torch.autograd.grad((g_ref * tangent).sum(), v_ref)[0]

        v_got = views.clone().requires_grad_()
        g_got = torch.autograd.grad(MMSELWLoss()(v_got), v_got, create_graph=True)[0]
        hvp_got = torch.autograd.grad((g_got * tangent).sum(), v_got)[0]
        assert (hvp_got - hvp_ref).norm() <= 1e-8 * hvp_ref.norm()

    # create_graph=True first-order accuracy on linearly dependent features without shrinkage.
    g3 = torch.Generator().manual_seed(0)
    views_dep = 2.0 * torch.randn(1, 12, 6, generator=g3, dtype=torch.float64) + torch.randn(
        3, 12, 6, generator=g3, dtype=torch.float64
    )
    views_dep[..., 3:] = views_dep[..., :3] @ torch.randn(3, 3, generator=g3, dtype=torch.float64)
    v_ref_d = views_dep.clone().requires_grad_()
    l_w, _, _, l_t, _ = _cluster_lw_anova_cholesky(v_ref_d, factor_noise=True, shrink=False)
    want = torch.autograd.grad(
        torch.linalg.solve_triangular(l_t, l_w, upper=False).square().sum() / 6.0,
        v_ref_d,
        create_graph=True,
    )[0]
    v_got_d = views_dep.clone().requires_grad_()
    got = torch.autograd.grad(MMSELWLoss(shrink=False)(v_got_d), v_got_d, create_graph=True)[0]
    assert (got.detach() - want.detach()).norm() <= 2e-2 * want.detach().norm()


def test_covariance_cholesky_retry_and_fallback() -> None:
    """Verify positive chol_retry_count on near-singular unshrunk inputs for both losses."""
    # Rank-deficient residuals + zero relative jitter force the fallback jitter branch.
    views = torch.tensor([-1.0, 1.0], dtype=torch.float64)[:, None, None].expand(2, 4, 3).clone()
    views[:, :, 1] = 0.0
    views[:, :, 2] = 0.0
    for criterion in (MMSELWLoss, LogDetSNRLoss):
        v = views.clone().requires_grad_()
        loss, metrics = criterion(shrink=False, chol_floor_rel=0.0, max_chol_retries=2)(v, return_metrics=True)
        grad = torch.autograd.grad(loss, v)[0]
        assert metrics["chol_retry_count"].item() == 3.0
        assert torch.isfinite(loss) and torch.isfinite(grad).all()


def test_mmse_pure_noise_baseline() -> None:
    """Population pure noise approaches V/(V+1); default shrunk finite B <= D sits above it."""
    g = torch.Generator().manual_seed(123)
    z_pop = torch.randn(4, 2048, 16, generator=g)
    assert MMSELWLoss()(z_pop).item() == pytest.approx(4.0 / 5.0, abs=0.01)
    z_small = torch.randn(8, 32, 256, generator=g)
    assert MMSELWLoss()(z_small).item() > 8.0 / 9.0 + 0.03


@pytest.mark.parametrize("gain", [0, 1, 2])
@pytest.mark.parametrize("eps", [1e-2, 1e-6])
def test_unshrunk_rank_gain(gain: int, eps: float) -> None:
    # Same V=2, B=3, D=5. Place the two centroid contrasts inside or outside
    # the first three coordinates occupied by the within-object noise.
    d = 5
    residual = torch.eye(3, d, dtype=torch.float64)
    centers = torch.zeros_like(residual)
    axes = [(0, 1), (0, 3), (3, 4)][gain]
    centers[:, axes[0]] = torch.tensor([1, -1, 0])
    centers[:, axes[1]] = torch.tensor([1, 1, -2])
    views = torch.stack([centers + residual, centers - residual])
    # Both raw covariances are diagonal. Evaluate without Helmert or Cholesky.
    w = [2 / 3] * 3 + [0.0, 0.0]
    t = w.copy()
    t[axes[0]] += 2 / 3
    t[axes[1]] += 2
    rel = eps / (sum(w) / d)
    mmse, metrics = MMSELWLoss(shrink=False, chol_floor_rel=rel)(views, return_metrics=True)
    logdet, logs = LogDetSNRLoss(shrink=False, chol_floor_rel=rel)(views, return_metrics=True)
    assert metrics["chol_retry_count"] == logs["chol_retry_count"] == 0
    fractions = [(x + eps) / (y + eps) for x, y in zip(w, t, strict=True)]
    assert mmse.item() == pytest.approx(sum(fractions) / d)
    assert mmse.item() > 1 - 2 / d
    assert logdet.item() == pytest.approx(sum(map(math.log, fractions)) / (2 * d))

    # Remove the divergent term and check the finite part.
    finite = (sum(math.log(x) for x in w if x) - sum(math.log(x) for x in t if x)) / (2 * d)
    assert logdet.item() - gain * math.log(eps) / (2 * d) == pytest.approx(finite, abs=eps)
    assert mmse.item() == pytest.approx([0.75, 0.7, 0.6][gain], abs=eps)


@pytest.mark.parametrize("amplitude", [0.0, 1.0])
def test_covariance_no_signal(amplitude: float) -> None:
    # Identical centroids, possibly nonzero within-object noise, BV - 1 = D.
    views = torch.tensor([-amplitude, amplitude])[:, None, None].expand(2, 2, 3).requires_grad_()
    for criterion, expected in [(MMSELWLoss, 1.0), (LogDetSNRLoss, 0.0)]:
        loss, metrics = criterion(chol_floor_rel=1e-3)(views, return_metrics=True)
        # Zero noise triggers the fallback. Identical anisotropic scatters have zero dispersion.
        assert metrics["alpha_lw"] == (1 if amplitude == 0 else 0)
        assert loss == expected
        grad = torch.autograd.grad(loss, views)[0]
        torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-6, rtol=0)
        assert criterion(shrink=False, chol_floor_rel=1e-3)(views) == expected


@pytest.mark.parametrize(
    ("offsets", "mu", "alpha"),
    [
        ([[0, 0, 0], [0, 0, 0]], 0.0, 1.0),  # duplicate views
        ([[0, 1, 0], [0, 1, 0]], 2 / 3, 0.0),  # identical anisotropic scatters
        ([[0, 1, 0], [0, 0, 1]], 2 / 3, 1.0),  # dispersion clips the ratio to one
    ],
)
def test_shrunk_centroid_expansion(offsets: list[list[int]], mu: float, alpha: float) -> None:
    # S(s) = diag(s², 0, 0) at s = 1. Only shrinkage and jitter supply noise on this axis.
    centers = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0]], dtype=torch.float64)
    residual = torch.tensor(offsets)
    views = torch.stack([centers + residual, centers - residual]).requires_grad_()
    eps = 1e-3 * max(mu, 0.1)
    g = 1 / (alpha * mu + eps)
    for criterion, expected, slope in [
        (MMSELWLoss, 1 - g / (3 * (1 + g)), -2 * g / (3 * (1 + g) ** 2)),
        (LogDetSNRLoss, -math.log1p(g) / 6, -g / (3 * (1 + g))),
    ]:
        loss, metrics = criterion(chol_floor_rel=1e-3, chol_floor_abs=0.1)(views, return_metrics=True)
        assert metrics["alpha_lw"] == alpha
        assert metrics["mu_w"].item() == pytest.approx(mu)
        assert metrics["chol_retry_count"] == 0
        assert loss.item() == pytest.approx(expected)
        grad = torch.autograd.grad(loss, views)[0]
        assert (grad * centers).sum().item() == pytest.approx(slope)


def test_logdet_diagonal_floor() -> None:
    # L_W = 1e-31 and L_T = sqrt(5) * 1e-31. Both are clamped to 1e-30.
    views = torch.tensor([[-2e-31], [2e-31]], dtype=torch.float64).expand(2, 2, 1)
    loss = LogDetSNRLoss(chol_floor_abs=1e-60, chol_floor_rel=1e-2)(views)
    assert loss == 0
    assert MMSELWLoss(chol_floor_abs=1e-60, chol_floor_rel=1e-2)(views).item() == pytest.approx(0.2)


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
    _check_value_and_grad(loss, expected, views)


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


def test_visreg_scale_and_frozen_shape_gradient() -> None:
    # In 1D either direction sorts the standardized batch to [-1, 1].
    views = torch.tensor([[[-1.0], [1.0]]]).repeat(2, 1, 1)
    shape = VISRegLoss(num_slices=1, lamb=1.0, scale_weight=0.0, center_weight=0.0)
    a = torch.tensor(1.0, requires_grad=True)
    gen = torch.Generator().manual_seed(123)
    loss, metrics = shape(a * views, generator=gen, return_metrics=True)
    assert {"inv_mse", "visreg_scale", "visreg_shape", "visreg_center"} <= metrics.keys()
    q = NormalDist().inv_cdf(2 / 3)
    assert loss.item() == pytest.approx((1 - q) ** 2)
    assert shape(2 * views, generator=gen).item() == pytest.approx(loss.item())
    # Recomputing std cancels the rescaling in forward. Backward holds std fixed.
    assert torch.autograd.grad(loss, a)[0].item() == pytest.approx(2 * (1 - q))

    # Below the std floor, the scale term alone cannot restore variance.
    scale = VISRegLoss(num_slices=1, lamb=1.0, shape_weight=0.0, center_weight=0.0)
    tiny = torch.tensor(1e-7, requires_grad=True)
    assert torch.autograd.grad(scale(tiny * views, generator=gen), tiny)[0] == 0


def test_visreg_shape_pullback() -> None:
    z = _make_views(v=2, b=16, d=5)
    shape = VISRegLoss(num_slices=32, lamb=1.0, scale_weight=0.0, center_weight=0.0)
    gen = torch.Generator()
    frozen = shape(z, generator=gen.manual_seed(123))
    x = z - z.mean(1, keepdim=True)
    std = x.norm(dim=1, keepdim=True) / math.sqrt(z.size(1))
    assert (std > 1e-6).all()
    live = sliced_wasserstein_2(x / std, num_slices=32, generator=gen.manual_seed(123))
    torch.testing.assert_close(frozen, live)
    d = torch.autograd.grad(frozen, z)[0]
    col_proj = x * ((x * d).sum(1, keepdim=True) / x.square().sum(1, keepdim=True))
    assert col_proj.norm() > 0
    torch.testing.assert_close(torch.autograd.grad(live, z)[0], d - col_proj, atol=1e-7, rtol=1e-5)


def _check_value_and_grad(actual: torch.Tensor, expected: torch.Tensor, x: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])


@pytest.mark.parametrize(("knots", "n_global"), [(2, None), (6, 1), (17, 2)])
def test_sigreg_full_grid_and_anchor(knots: int, n_global: int | None) -> None:
    views = _make_views(v=3, b=20, d=16, seed=13)
    crit = SIGRegLoss(num_slices=32, num_knots=knots, n_global=n_global)
    loss, metrics = crit(views, generator=torch.Generator().manual_seed(55), return_metrics=True)
    # Use complex exponentials and the full grid, without folding or hand-written weights.
    t = torch.linspace(-3.0, 3.0, 2 * knots - 1)
    phi = torch.exp(-0.5 * t.square())
    dirs = F.normalize(torch.randn(16, 32, generator=torch.Generator().manual_seed(55)), dim=0)
    ecf = torch.exp(1j * (views @ dirs).unsqueeze(-1) * t).mean(dim=1)
    integrand = (ecf - phi).abs().square() * phi * views.shape[1]
    full = torch.trapezoid(integrand, t).mean()
    mean = views.mean(0)
    mse = (views - mean).square().mean() + (views[:n_global].mean(0) - mean).square().mean()
    torch.testing.assert_close(metrics["inv_mse"], mse)
    torch.testing.assert_close(metrics["sigreg"], full)
    expected = (1 - crit.lamb) * mse + crit.lamb * full
    _check_value_and_grad(loss, expected, views)


@pytest.mark.parametrize("factory", [SIGRegLoss, SharedGaussianizationLoss, SphericalLogSIGRegLoss])
def test_ep_grid_requires_an_interval(factory) -> None:
    with pytest.raises(ValueError, match="num_knots"):
        factory(num_knots=1)
    for limit in [0, -1, math.inf, math.nan]:
        with pytest.raises(ValueError, match="t_max"):
            factory(t_max=limit)


def test_ep_u_statistic_matches_ordered_pairs() -> None:
    x = _make_views(v=5, b=3, d=4)
    phi = torch.linspace(1.0, 0.1, 4)
    pairs = [(x[i] - x[j]).cos() for i, j in permutations(range(len(x)), 2)]
    expected = torch.stack(pairs).mean(0) - 2 * x.cos().mean(0) * phi + phi.square()
    actual = ep_u_statistic(x, phi)
    torch.testing.assert_close(actual, expected)
    _check_value_and_grad(actual.sum(), expected.sum(), x)


def test_ep_finite_law_and_negative_contribution() -> None:
    # Two independent fair draws from {0, pi}. Both population moments vanish.
    phases = torch.tensor(list(product([0.0, math.pi], repeat=2)), dtype=torch.float64).T
    phi = torch.tensor(math.exp(-0.5), dtype=torch.float64)
    raw = ep_u_statistic(phases, phi)
    torch.testing.assert_close(raw.mean(), phi.square())
    torch.testing.assert_close(raw[1], phi.square() - 1)
    assert raw.clamp_min(0).mean() > raw.mean()


def test_ep_full_and_half_range_clamping() -> None:
    # In one dimension the random direction only flips the signs of both phases.
    generator = torch.Generator().manual_seed(13)
    x = torch.tensor([[0.0], [math.pi]])
    spherical = SphericalLogSIGRegLoss(num_slices=1, num_knots=2, t_max=1.0)
    y = (x / 2).requires_grad_()
    value, clamped = spherical._ep_unbiased_single(y, generator=generator)
    assert value == 0 and clamped == 1
    assert torch.autograd.grad(value, y)[0].count_nonzero() == 0
    raw = ep_u_statistic(y, torch.tensor(math.exp(-0.5)))
    assert raw < 0 and torch.autograd.grad(raw.sum(), y)[0].count_nonzero() > 0

    # Mixed signs distinguish clamping after quadrature from clamping each knot.
    grid = SphericalLogSIGRegLoss(num_slices=1, num_knots=3, t_max=2.0)
    val, _ = grid._ep_unbiased_single(x, generator=generator)
    phi1, phi2 = math.exp(-0.5), math.exp(-2.0)
    expected = (phi1**2 - 1) * phi1 + 0.5 * (1 - phi2)**2 * phi2
    assert expected < 0 and val == 0
    positive, _ = grid._ep_unbiased_single(torch.zeros_like(x), generator=generator)
    assert positive.item() == pytest.approx((1 - phi1)**2 * phi1 + 0.5 * (1 - phi2)**2 * phi2)

    # Force phases (0, 0) and (0, pi) on the two slices at t = 1.
    dirs = F.normalize(torch.randn(2, 2, generator=torch.Generator().manual_seed(2)), dim=0)
    points = torch.linalg.solve(dirs.T, torch.diag(torch.tensor([0.0, math.pi]))).T
    two = SphericalLogSIGRegLoss(num_slices=2, num_knots=2, t_max=1.0)
    avg, clipped = two._ep_unbiased_single(points, generator=torch.Generator().manual_seed(2))
    assert avg == 0 and clipped == 1


def test_shared_gaussianization_preserves_negative_estimate() -> None:
    shared = SharedGaussianizationLoss(num_slices=1, num_knots=2, t_max=1.0)
    views = torch.tensor([[[1.0], [-1.0]]]).repeat(2, 1, 1)
    seed = 0
    loss = shared(
        views, radius_generator=torch.Generator().manual_seed(seed), slice_generator=torch.Generator().manual_seed(1)
    )
    r = torch.randn(2, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)).abs()
    phi = math.exp(-0.5)
    expected = (r.sum().cos() - phi * r.cos().sum() + phi**2) * phi
    assert expected < 0
    torch.testing.assert_close(loss, expected.float())


def test_swd_matches_best_quantile_assignment() -> None:
    x = _make_views(v=2, b=4, d=3)
    actual = sliced_wasserstein_2(x, num_slices=5, generator=torch.Generator().manual_seed(11))
    dirs = F.normalize(torch.randn(3, 5, generator=torch.Generator().manual_seed(11)), dim=0)
    q = [NormalDist().inv_cdf(i / 5) for i in range(1, 5)]
    targets = torch.tensor(list(permutations(q))).view(24, 1, 4, 1)
    costs = ((x @ dirs) - targets).square().mean(2)
    _check_value_and_grad(actual, costs.amin(0).mean(), x)
    # One-dimensional symmetric quantiles match exactly up to rounding, for either sign.
    exact = sliced_wasserstein_2(torch.tensor(q).view(4, 1), num_slices=2, generator=torch.Generator().manual_seed(0))
    assert exact < 1e-12


@pytest.mark.parametrize(("t", "n_global"), [(2 / 3, None), (0.25, 1), (1.75, 2)])
def test_angular_mmd_chordal_value_and_gradient(t: float, n_global: int | None) -> None:
    # On S² a uniform point's projection onto any fixed direction is uniform on [-1, 1].
    views = _make_views(v=3, b=6, d=3, seed=77)
    criterion = AngularLogMMDLoss(t_kernel=t, p=0.7, log_eps=0.02, n_global=n_global)
    actual, metrics = criterion(views, return_metrics=True)
    u = F.normalize(views.double(), dim=-1)
    coherence = _coherence_reference(u.float(), n_global)
    baseline = -math.expm1(-4 * t) / (4 * t)
    torch.testing.assert_close(_spherical_gaussian_uniform_expectation(3, 2 * t), baseline, atol=1e-14, rtol=0)
    dist2 = (u[:, :, None] - u[:, None, :]).square().sum(-1)
    raw = (-t * dist2).exp().mean((1, 2)) - baseline
    assert (raw > 0).all()
    expected = -coherence.log() + 0.7 * (raw.float() + 0.02).log().mean()
    torch.testing.assert_close(metrics["mmd2_mean"], raw.float().mean())
    torch.testing.assert_close(metrics["i_inv"], coherence)
    _check_value_and_grad(actual, expected, views)


def test_angular_gradient_balance_with_correlated_views() -> None:
    # Two orthogonal objects. Within each, four views share a direction and have cosine 3/4.
    axes = torch.eye(10, dtype=torch.float64).view(2, 5, 10)
    u = ((math.sqrt(3) * axes[:, :1] + axes[:, 1:]) / 2).transpose(0, 1).requires_grad_()
    inv = torch.autograd.grad(AngularLogMMDLoss(n_global=2, p=0)(u), u)[0]
    full = torch.autograd.grad(AngularLogMMDLoss(n_global=2)(u), u)[0]
    # The two global rows have weights (2,1,1), the two local rows (1,1,0).
    rho, kappa = 0.75, 4 / 3
    inv_rms = math.sqrt((1 - rho) * (4 + rho * 10)) / (2 * 2 * 3 * (1 + rho))
    raw = (1 + math.exp(-kappa)) / 2 - _spherical_gaussian_uniform_expectation(10, kappa)
    reg_rms = (0.5 / 4) * (kappa / 2) * math.exp(-kappa) / (raw + 0.01)
    assert (inv.norm() / math.sqrt(8)).item() == pytest.approx(inv_rms)
    assert ((full - inv).norm() / math.sqrt(8)).item() == pytest.approx(reg_rms)


def test_angular_mmd_second_moment_and_floor() -> None:
    # Four compass points have the uniform second moment despite nonzero off-diagonal M2.
    axes = torch.eye(2, dtype=torch.float64)
    u = torch.cat([axes, -axes])
    gram = u @ u.T
    assert gram.square().mean() == 1 / 2
    assert gram.square()[~torch.eye(4, dtype=torch.bool)].mean().item() == pytest.approx(1 / 3)
    kappa = 4 / 3
    baseline = math.exp(-kappa) * torch.special.i0(u.new_tensor(kappa)).item()
    raw = ((1 + math.exp(-kappa)) / 2) ** 2 - baseline
    assert math.exp(-kappa) < baseline and raw > 0

    # The all-zero view is inside the normalization floor. Clamp before averaging logs.
    views = torch.stack([u, torch.zeros_like(u)]).requires_grad_()
    actual, metrics = AngularLogMMDLoss()(views, return_metrics=True)
    assert metrics["mmd2_mean"].item() == pytest.approx(raw / 2)
    assert actual.item() == pytest.approx(-math.log(0.5) + 0.25 * (math.log(raw + 0.01) + math.log(0.01)))
    assert torch.isfinite(torch.autograd.grad(actual, views)[0]).all()


def test_angular_log_mmd_expectation_and_convergence_guard() -> None:
    # For D=2, E[exp(kappa * (cos theta - 1))] = exp(-kappa) * I_0(kappa)
    kappa = 4.0 / 3.0
    eu = _spherical_gaussian_uniform_expectation(2, kappa)
    i0_ref = float(torch.special.i0(torch.tensor(kappa, dtype=torch.float64)).item())
    assert abs(eu - math.exp(-kappa) * i0_ref) < 1e-12

    # Circle quadrature for two independent rows: fix the first and vary the relative angle.
    theta = torch.arange(32, dtype=torch.float64) * (2 * math.pi / 32)
    circle = torch.stack([theta.cos(), theta.sin()], dim=1)
    pairs = torch.stack([circle[:1].expand_as(circle), circle], dim=1)
    _, metrics = AngularLogMMDLoss()(pairs, return_metrics=True)
    assert metrics["mmd2_mean"].item() == pytest.approx((1 - eu) / 2)

    # Non-positive t_kernel rejected; extreme t_kernel fails loudly instead of silent truncation
    with pytest.raises(ValueError):
        AngularLogMMDLoss(t_kernel=0.0)
    with pytest.raises((OverflowError, RuntimeError)):
        _spherical_gaussian_uniform_expectation(2, 1000.0)


@pytest.mark.parametrize("v", [2, 3, 5])
def test_infonce_matches_independent_reference(v: int) -> None:
    b, tau = 4, 0.2
    views = _make_views(v=v, b=b, d=8, seed=41)
    criterion = InfoNCELoss(temperature=tau)
    z = F.normalize(views, dim=-1, eps=1e-6)
    rows, divergences, penalties, imbalances = [], [], [], []
    for i, j in product(range(v), range(b)):
        logits = (z @ z[i, j]) / tau
        indices = [(k, obj) for k, obj in product(range(v), range(b)) if (k, obj) != (i, j)]
        candidates = torch.stack([logits[k, obj] for k, obj in indices])
        positives = torch.stack([logits[k, j] for k in range(v) if k != i])
        rows.append(candidates.logsumexp(0) - positives.mean())
        target = torch.tensor([obj == j for _, obj in indices], dtype=torch.float64) / (v - 1)
        log_probs = candidates.detach().double().log_softmax(0)
        divergences.append(F.kl_div(log_probs, target, reduction="sum"))
        weights = log_probs[target > 0].exp()
        mass = weights.sum()
        penalties.append(-mass.log())
        imbalances.append(F.kl_div((weights / mass).log(), target[target > 0], reduction="sum"))
    loss, metrics = criterion(views, return_metrics=True)
    _check_value_and_grad(loss, torch.stack(rows).mean(), views)
    for name, values in (
        ("excess_loss", divergences),
        ("negative_penalty", penalties),
        ("positive_imbalance", imbalances),
    ):
        assert not metrics[name].requires_grad
        torch.testing.assert_close(metrics[name], torch.stack(values).mean().float())
    if v == 2:
        assert metrics["positive_imbalance"] == 0
    assert criterion(torch.zeros_like(views)).item() == pytest.approx(math.log(v * b - 1))


@pytest.mark.parametrize("v", [2, 3, 4])
def test_infonce_logit_grad_metrics(v: int) -> None:
    b, tau = 2, 0.2
    views = _make_views(v=v, b=b, d=8, seed=51)
    if v == 4:
        # Two identical pairs per object. A strong positive crowds out the two others.
        views = torch.eye(4).view(2, b, 4).repeat_interleave(2, 0).requires_grad_()
    criterion = InfoNCELoss(temperature=tau)
    loss, metrics = criterion(views, return_metrics=True, logit_grad_metrics=True)
    reference, ordinary = criterion(views, return_metrics=True)
    _check_value_and_grad(loss, reference, views)
    assert not any(name.startswith("logit_") for name in ordinary)

    # Independent coordinates, including both orders of each pair but excluding self.
    z = F.normalize(views.detach().double(), dim=-1).flatten(0, 1)
    other = ~torch.eye(v * b, dtype=torch.bool)
    logits = ((z @ z.T)[other].view(v * b, -1) / tau).requires_grad_()
    labels = torch.arange(b).repeat(v)
    pos = (labels[:, None] == labels)[other].view_as(logits)
    w = logits.softmax(1)[pos].view(v * b, v - 1)
    mass = w.sum(1)
    penalty = -mass.log().mean()
    imbalance = -((v - 1) * w / mass[:, None]).log().mean()
    a, b_grad, g = [
        torch.autograd.grad(t, logits, retain_graph=True)[0].flatten()
        for t in (penalty, imbalance, -w.log().mean())
    ]
    torch.testing.assert_close(a + b_grad, g)
    if v == 2:
        b_grad = torch.zeros_like(b_grad)  # The conditional distribution is a point mass.
    expected = {
        "logit_neg_norm": a.norm(),
        "logit_imb_norm": b_grad.norm(),
        "logit_grad_ratio": b_grad.norm() / a.norm(),
        "logit_grad_cos": a.dot(b_grad) / (a.norm() * b_grad.norm()),
        "logit_neg_descent": g.dot(a) / a.dot(a),
        "logit_imb_descent": g.dot(b_grad) / b_grad.dot(b_grad),
    }
    for key, value in expected.items():
        assert not metrics[key].requires_grad
        torch.testing.assert_close(metrics[key], value.float(), equal_nan=True)
    if v == 4:
        assert metrics["logit_neg_descent"] < 0

        # Four equal negatives per row. Their probabilities survive float32, their squares do not.
        _, cold = InfoNCELoss(temperature=0.015)(views, return_metrics=True, logit_grad_metrics=True)
        assert cold["logit_neg_norm"] > 0
        assert cold["logit_grad_cos"].item() == pytest.approx(-math.sqrt(8 / 15))
        assert torch.isfinite(cold["logit_neg_descent"])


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


@pytest.mark.parametrize("name", ["spherical_log_swd", "spherical_log_sigreg"])
def test_single_group_spread_matches_full_loss_without_agreement(name):
    criterion = build_loss(name, num_slices=16)
    views = _make_views(v=3, b=11, d=8)
    g = torch.Generator().manual_seed(12)
    full = criterion(views, generator=g)
    g.manual_seed(12)
    grouped = torch.stack([criterion.spread(v, generator=g) for v in views])
    z = F.normalize(views, dim=-1)
    # Pairwise coherence averaged over all unordered view pairs and samples.
    cos = torch.stack([(z[i] * z[j]).sum(-1) for i, j in [(0, 1), (0, 2), (1, 2)]]).mean()
    expected = -torch.log((1 + cos) / 2) + 0.5 * (grouped + 0.01).log().mean()
    torch.testing.assert_close(full, expected)
    torch.testing.assert_close(torch.autograd.grad(full, views)[0], torch.autograd.grad(expected, views)[0])
    with pytest.raises(ValueError, match="samples"):
        criterion.spread(views[:1])


def test_sigreg_zero_stationarity_and_local_minimum() -> None:
    # 1. Exact stationarity at Z = 0 and along centered dispersion at any constant c != 0.
    zeros = torch.zeros(2, 16, 8, requires_grad=True)
    crit = SIGRegLoss(lamb=0.02, num_slices=32)
    loss0 = crit(zeros, generator=torch.Generator().manual_seed(7))
    grad0 = torch.autograd.grad(loss0, zeros)[0]
    torch.testing.assert_close(grad0, torch.zeros_like(grad0), atol=0.0, rtol=0.0)

    c = torch.full((2, 16, 8), 0.5)
    delta = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(8))
    delta = delta - delta.mean(dim=1, keepdim=True)
    a_disp = torch.tensor(0.0, requires_grad=True)
    loss_c = crit(c + a_disp * delta, generator=torch.Generator().manual_seed(7))
    assert abs(torch.autograd.grad(loss_c, a_disp)[0].item()) < 1e-6

    # 2. Exact second-order curvature at a = 0: small B & unaligned views turn 0 into a local min,
    #    whereas larger lamb*B turns 0 into a saddle that pushes norms outward.
    g = torch.Generator().manual_seed(12)
    z_unaligned = torch.randn(4, 16, 16, generator=g)
    z_unaligned = z_unaligned - z_unaligned.mean(dim=1, keepdim=True)

    crit_trap = SIGRegLoss(lamb=0.02, num_slices=64, n_global=2)
    a_small = torch.tensor(1e-2, requires_grad=True)
    l_at_0 = crit_trap(torch.zeros_like(z_unaligned), generator=torch.Generator().manual_seed(5))
    l_at_a = crit_trap(a_small * z_unaligned, generator=torch.Generator().manual_seed(5))
    slope_trap = torch.autograd.grad(l_at_a, a_small)[0].item()
    assert l_at_a.item() > l_at_0.item()
    assert slope_trap > 0.0  # Gradient pushes a -> 0 (attracting zero-norm basin).

    # Exact analytical curvature formula matches (L(a) - L(0)) / a^2 for small a.
    dirs = F.normalize(torch.randn(16, 64, generator=torch.Generator().manual_seed(5)), dim=0)
    t = torch.linspace(0.0, 3.0, 17)
    phi = torch.exp(-0.5 * t.square())
    step = 3.0 / 16.0
    w_full = torch.full_like(t, 2.0 * step)
    w_full[0] *= 0.5
    w_full[-1] *= 0.5
    proj = z_unaligned @ dirs  # (V, B, M)
    mu = proj.mean(dim=1)
    vx = (proj - mu.unsqueeze(1)).square().mean(dim=1)
    c_mean = (t.square() * phi.square() * w_full).sum()
    c_var = (t.square() * (1.0 - phi) * phi * w_full).sum()
    c_inv = (z_unaligned - z_unaligned[:2].mean(dim=0, keepdim=True)).square().mean()
    expected_quad = (1.0 - 0.02) * c_inv + 0.02 * 16.0 * (c_mean * mu.square().mean() - c_var * vx.mean())
    assert expected_quad.item() > 0.0
    assert (l_at_a.item() - l_at_0.item()) / (1e-2**2) == pytest.approx(expected_quad.item(), rel=1e-2)

    # Stronger lamb*B flips curvature negative so a = 0 repels along the ray.
    crit_escape = SIGRegLoss(lamb=0.25, num_slices=64, n_global=2)
    a_esc = torch.tensor(1e-2, requires_grad=True)
    l0_esc = crit_escape(torch.zeros_like(z_unaligned), generator=torch.Generator().manual_seed(5))
    la_esc = crit_escape(a_esc * z_unaligned, generator=torch.Generator().manual_seed(5))
    assert la_esc.item() < l0_esc.item()
    assert torch.autograd.grad(la_esc, a_esc)[0].item() < 0.0


def test_swd_linear_escape_from_zero_vs_mse() -> None:
    # SWD^2(a * X) = c0 - 2*a*c1 + a^2*c2 for a >= 0 with strictly positive c1.
    g = torch.Generator().manual_seed(19)
    views = torch.randn(4, 16, 12, generator=g)
    dirs = F.normalize(torch.randn(12, 32, generator=torch.Generator().manual_seed(23)), dim=0)
    q = torch.tensor([NormalDist().inv_cdf(i / 17) for i in range(1, 17)], dtype=torch.float32)
    y = (views @ dirs).sort(dim=1).values
    c0 = q.square().mean().item()
    c1 = (q[None, :, None] * y).mean().item()
    c2 = y.square().mean().item()
    assert c1 > 0.0

    for scale in (0.0, 1e-4, 0.05, 0.5):
        val = sliced_wasserstein_2(scale * views, num_slices=32, generator=torch.Generator().manual_seed(23)).item()
        assert val == pytest.approx(c0 - 2.0 * scale * c1 + (scale**2) * c2, abs=1e-5)

    # Even with tiny lamb = 1e-3 and unaligned views (where SIGReg collapses), SWD^2 pulls away from 0.
    lamb = 1e-3
    a = torch.tensor(1e-4, requires_grad=True)
    anchor = views[:2].mean(dim=0, keepdim=True)
    inv_a = (a * (views - anchor)).square().mean()
    swd_a = sliced_wasserstein_2(a * views, num_slices=32, generator=torch.Generator().manual_seed(23))
    loss_a = (1.0 - lamb) * inv_a + lamb * swd_a
    loss_0 = lamb * c0
    assert loss_a.item() < loss_0
    slope = torch.autograd.grad(loss_a, a)[0].item()
    expected_slope = 2.0 * (1.0 - lamb) * (views - anchor).square().mean().item() * 1e-4 + lamb * (
        -2.0 * c1 + 2.0 * 1e-4 * c2
    )
    assert slope < 0.0
    assert slope == pytest.approx(expected_slope, rel=1e-3)

    # Even strictly inside the 1e-6 normalization floor, SphericalLogSWDLoss retains a negative radial slope.
    a_floor = torch.tensor(1e-8, requires_grad=True)
    sph_swd = SphericalLogSWDLoss(num_slices=32)
    l_floor = sph_swd(a_floor * views, generator=torch.Generator().manual_seed(23))
    assert torch.autograd.grad(l_floor, a_floor)[0].item() < 0.0
