"""Numerical checks synchronizing lean/StableSSL/Proxies.lean with PyTorch / float64 behavior."""

from __future__ import annotations

import math

import torch

from losses import MMSELWLoss


def _double_center(K: torch.Tensor) -> torch.Tensor:
    row_mean = K.mean(dim=1, keepdim=True)
    col_mean = K.mean(dim=0, keepdim=True)
    return K - row_mean - col_mean + K.mean()


def _rbf_kernel(X: torch.Tensor, omega: float) -> torch.Tensor:
    return torch.exp(omega * (X @ X.T - 1.0))


def _kernel_scale(K: torch.Tensor) -> float:
    Kc = _double_center(K)
    return float(torch.sqrt(torch.mean(Kc * Kc)).item())


def test_rbf_centered_scale_ceiling_and_antipodal_sharpness() -> None:
    """Matches StableSSL.Proxies.rbf_centered_scale_le & rbf_centered_scale_antipodal_attained."""
    g = torch.Generator().manual_seed(42)
    for omega in (0.25, 0.5, 1.0, 2.0, 5.0):
        ceiling = 0.5 * (1.0 - math.exp(-2.0 * omega))
        assert ceiling < 0.5

        # Random unit-sphere configurations stay strictly below ceiling
        for n, d in ((8, 4), (32, 16), (64, 64)):
            X = torch.randn(n, d, generator=g, dtype=torch.float64)
            X = X / X.norm(dim=1, keepdim=True)
            sig = _kernel_scale(_rbf_kernel(X, omega))
            assert sig <= ceiling + 1e-12

        # Balanced antipodal two-point support attains the ceiling exactly
        X_anti = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
        sig_anti = _kernel_scale(_rbf_kernel(X_anti, omega))
        assert math.isclose(sig_anti, ceiling, rel_tol=1e-12, abs_tol=1e-12)


def test_ccpr_quadratic_and_scale_bounds() -> None:
    """Matches ccpr_independent_kernel_upper, rbf_scale_le_m2, mmd_gap_lower_bound & bhatia_davis."""
    g = torch.Generator().manual_seed(123)
    N, D = 40, 12
    X = torch.randn(N, D, generator=g, dtype=torch.float64)
    X = X / X.norm(dim=1, keepdim=True)
    Xpos = X + 0.15 * torch.randn(N, D, generator=g, dtype=torch.float64)
    Xpos = Xpos / Xpos.norm(dim=1, keepdim=True)

    mean_sq = float((X.mean(dim=0) ** 2).sum().item())
    G = X @ X.T
    m2_u = float(((G * G).sum() - N).item() / (N * (N - 1)))
    m2_v = 1.0 / N + ((N - 1.0) / N) * m2_u
    A_x = float((X * Xpos).sum(dim=1).mean().item())

    for omega in (0.5, 1.0, 2.0):
        K = _rbf_kernel(X, omega)
        S_hat = float(K.mean().item())
        A_hat = float(torch.exp(omega * ((X * Xpos).sum(dim=1) - 1.0)).mean().item())
        sig = _kernel_scale(K)

        # Hermite-at-0 quadratic upper bound on S_hat
        s_upper = math.exp(-omega) * (
            1.0 + omega * mean_sq + (math.exp(omega) - 1.0 - omega) * m2_v
        )
        assert S_hat <= s_upper + 1e-12

        # Direct CC-PR scale bound
        sig_upper_m2 = (1.0 - math.exp(-omega)) * math.sqrt(m2_v)
        assert sig <= sig_upper_m2 + 1e-12

        # Jensen gap lower bound & Bhatia-Davis variance bound
        jensen_a = math.exp(omega * (A_x - 1.0))
        assert jensen_a <= A_hat + 1e-12
        assert (jensen_a - S_hat) <= (A_hat - S_hat) + 1e-12
        bd_var = (1.0 - S_hat) * (S_hat - math.exp(-2.0 * omega))
        assert sig * sig <= bd_var + 1e-12


def test_view_mismatch_triangle_and_wraparound_guard() -> None:
    """Matches StableSSL.Proxies.view_mismatch_triangle including > pi clamping."""
    # Wrap-around stress case: u=e1, wX=e2, wY=e3, v=-e1 -> theta sum = 3*pi/2 > pi
    e1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    e2 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    e3 = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    u, wX, wY, v = e1, e2, e3, -e1
    theta_sum = (
        math.acos(float((u @ wX).item()))
        + math.acos(float((wX @ wY).item()))
        + math.acos(float((wY @ v).item()))
    )
    assert theta_sum > math.pi
    # Without min(pi, ...) cos(3*pi/2) = 0 > -1 would be false; with min(pi, ...) it holds.
    assert math.cos(min(math.pi, theta_sum)) <= float((u @ v).item()) + 1e-12

    # Random unit vectors in R^16
    g = torch.Generator().manual_seed(7)
    for _ in range(50):
        vecs = torch.randn(4, 16, generator=g, dtype=torch.float64)
        vecs = vecs / vecs.norm(dim=1, keepdim=True)
        a, wx, wy, b = vecs
        ts = (
            math.acos(max(-1.0, min(1.0, float((a @ wx).item()))))
            + math.acos(max(-1.0, min(1.0, float((wx @ wy).item()))))
            + math.acos(max(-1.0, min(1.0, float((wy @ b).item()))))
        )
        assert math.cos(min(math.pi, ts)) <= float((a @ b).item()) + 1e-12


def test_infeasibility_lower_root_matches_quadratic() -> None:
    """Matches StableSSL.Proxies.infeasibility_lower_root."""
    for tau, omega, chi in ((0.1, 1.0, 1.0), (0.3, 1.0, 0.5), (0.1, 1.0, 32.0)):
        R = 2.0 / tau + math.log(math.cosh(1.0 / tau))
        a = math.exp(-omega) * math.sinh(omega)
        b = (omega + a) * tau * R
        D = (1.0 - math.exp(-omega)) ** 2 * (1.0 + 4.0 / math.log(2.0)) * tau * R
        l1_stable = (2.0 * a / (math.sqrt(chi * chi * D + 4.0 * a * b) + chi * math.sqrt(D))) ** 2
        # Verify exact equality a - b * L1 == chi * sqrt(D * L1)
        assert math.isclose(
            a - b * l1_stable, chi * math.sqrt(D * l1_stable), rel_tol=1e-11, abs_tol=1e-14
        )
        # Any L < L1 violates a - b L <= chi sqrt(D L)
        l_below = 0.5 * l1_stable
        assert a - b * l_below > chi * math.sqrt(D * l_below)


def test_unshrunk_mmse_vs_linear_cka_and_refitted_mmse_lw() -> None:
    """Matches unshrunk_mmse_gl_vs_linear_cka and shows finite-sample LW shrinkage breaks GL(D)."""
    s = 20.0
    P = torch.diag(torch.tensor([s, 1.0], dtype=torch.float64))
    Q = torch.diag(torch.tensor([1.0, s], dtype=torch.float64))
    N_mat = torch.eye(2, dtype=torch.float64)
    T_mat = 2.0 * torch.eye(2, dtype=torch.float64)

    mmse_base = float(torch.trace(torch.linalg.solve(T_mat, N_mat)).item() / 2.0)
    mmse_scaled = float(
        torch.trace(torch.linalg.solve(P @ T_mat @ P.T, P @ N_mat @ P.T)).item() / 2.0
    )
    assert math.isclose(mmse_base, mmse_scaled, rel_tol=1e-12)

    # Unwhitened linear CKA between P and Q equals 2 s^2 / (s^4 + 1) -> 0
    cka_pq = float(
        ((P.T @ Q).pow(2).sum())
        / (torch.sqrt((P.T @ P).pow(2).sum()) * torch.sqrt((Q.T @ Q).pow(2).sum()))
    )
    assert math.isclose(cka_pq, 2.0 * s * s / (s**4 + 1.0), rel_tol=1e-12)
    assert cka_pq < 0.01

    # Finite-sample refitted MMSE-LW is NOT GL(D)-invariant (isotropic shrinkage breaks diagonal scaling)
    g = torch.Generator().manual_seed(0)
    views = torch.randn(2, 32, 4, generator=g, dtype=torch.float32)
    views[1] = views[0] + 0.3 * torch.randn(32, 4, generator=g, dtype=torch.float32)
    scale_vec = torch.tensor([10.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    crit = MMSELWLoss(shrink=True)
    loss_base = float(crit(views).item())
    loss_stretched = float(crit(views * scale_vec).item())
    assert abs(loss_stretched - loss_base) > 1e-3


def test_mean_offset_l2_cosine_distortion() -> None:
    """Matches StableSSL.Proxies.mean_offset_l2_cosine."""
    for c in (0.0, 1.0, 5.0, 20.0):
        u = torch.tensor([1.0 + c, c], dtype=torch.float64)
        v = torch.tensor([c, 1.0 + c], dtype=torch.float64)
        cos_val = float((u @ v) / (u.norm() * v.norm()))
        expected = (2.0 * c * c + 2.0 * c) / (2.0 * c * c + 2.0 * c + 1.0)
        assert math.isclose(cos_val, expected, rel_tol=1e-12)
    assert expected > 0.99
