"""CPU unit tests and 6 mandatory negative/diagnostic controls for PredPillaiLWLoss."""

from __future__ import annotations

import math

import pytest
import torch

from losses import PREDICTIVE_LOSS_REGISTRY, PredPillaiLWLoss, build_predictive_loss


def _dense_reference_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha_frozen: float,
    target_cov_mode: str = "within",
    eps_rel: float = 1e-6,
    chol_floor_abs: float = 1e-12,
    detach_target: bool = False,
) -> torch.Tensor:
    """Explicit dense tr(T^-1 N) / D reference with fixed shrinkage alpha for exact autograd checks."""
    p64 = pred.to(torch.float64)
    y64 = target.detach().to(torch.float64) if detach_target else target.to(torch.float64)
    n_win, n_traj, dim = p64.shape
    e = (p64 - y64).reshape(-1, dim)
    sigma_pred = (e.T @ e) / float(n_win * n_traj)
    mu_pred = torch.diagonal(sigma_pred).mean()
    eye = torch.eye(dim, dtype=torch.float64, device=p64.device)
    sigma_shrunk = (1.0 - alpha_frozen) * sigma_pred + alpha_frozen * mu_pred * eye

    if target_cov_mode == "within":
        yc = (y64 - y64.mean(dim=0, keepdim=True)).reshape(-1, dim)
        s_mat = (yc.T @ yc) / float(n_traj * (n_win - 1))
    else:
        ybar = y64.mean(dim=0)
        yc = ybar - ybar.mean(dim=0, keepdim=True)
        s_mat = (yc.T @ yc) / float(n_traj - 1)
    mu_s = torch.diagonal(s_mat).mean()
    eps = eps_rel * torch.clamp(mu_pred + mu_s, min=chol_floor_abs)
    n_mat = sigma_shrunk + eps * eye
    t_mat = n_mat + s_mat
    return torch.linalg.solve(t_mat, n_mat).trace() / float(dim)


# ---------------------------------------------------------------------------
# Control 1: Static trajectory ID (y_{i,m} === c_i) => L = 1.0, exact zero grad
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_win", [2, 3, 4])
@pytest.mark.parametrize("perfect_pred", [True, False])
def test_control1_static_trajectory_id_ceiling(n_win: int, perfect_pred: bool) -> None:
    torch.manual_seed(101)
    n_traj, dim = 32, 16
    traj_id = torch.randn(1, n_traj, dim, dtype=torch.float64) * 5.0 + 100.0
    target = traj_id.expand(n_win, n_traj, dim).clone().requires_grad_(True)
    if perfect_pred:
        pred = traj_id.expand(n_win, n_traj, dim).clone().requires_grad_(True)
    else:
        pred = (traj_id + 0.5 * torch.randn(n_win, n_traj, dim, dtype=torch.float64)).requires_grad_(True)

    crit = PredPillaiLWLoss(shrink=True, shrink_mode="iid", detach_target=False)
    loss, metrics = crit(pred, target, return_metrics=True)
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx(1.0, abs=1e-6)
    assert metrics["mu_target_cov"].item() == pytest.approx(0.0, abs=1e-12)

    loss.backward()
    assert pred.grad is not None and target.grad is not None
    assert pred.grad.abs().max().item() < 1e-6
    assert target.grad.abs().max().item() < 1e-6


# ---------------------------------------------------------------------------
# Control 2: Independent white noise (rho = 0) => population 0.5 (zero pred),
#            2/3 (persistence), plus matched finite-batch calibration
# ---------------------------------------------------------------------------
def test_control2_white_noise_population_and_finite_batch() -> None:
    g = torch.Generator().manual_seed(202)
    # Large-N_T convergence toward population 0.500 (zero pred) and 2/3 (persistence)
    n_win, n_traj, dim = 4, 2048, 8
    y = torch.randn(n_win, n_traj, dim, generator=g)
    pred_zero = torch.zeros_like(y)
    pred_persist = torch.roll(y, shifts=1, dims=0)  # independent white-noise neighbor

    crit = PredPillaiLWLoss(shrink=True, shrink_mode="iid")
    loss_zero = crit(pred_zero, y).item()
    loss_persist = crit(pred_persist, y).item()
    assert loss_zero == pytest.approx(0.5, abs=0.015)
    assert loss_persist == pytest.approx(2.0 / 3.0, abs=0.015)
    assert loss_persist > loss_zero

    # Matched finite-batch calibration at training dimensions (N_T=64, M=4, D=64)
    # Marchenko-Pastur / Jensen shift lifts finite-batch mean above 0.500 (~0.542)
    vals_zero, vals_persist = [], []
    for trial in range(16):
        gt = torch.Generator().manual_seed(1000 + trial)
        yt = torch.randn(4, 64, 64, generator=gt)
        vals_zero.append(crit(torch.zeros_like(yt), yt).item())
        vals_persist.append(crit(torch.roll(yt, shifts=1, dims=0), yt).item())
    mean_zero = sum(vals_zero) / len(vals_zero)
    mean_persist = sum(vals_persist) / len(vals_persist)
    assert 0.51 < mean_zero < 0.58
    assert 0.65 < mean_persist < 0.73


# ---------------------------------------------------------------------------
# Control 3: Permuted future blocks (derangement) degrades loss to >= null
# ---------------------------------------------------------------------------
def test_control3_permuted_future_blocks_derangement() -> None:
    g = torch.Generator().manual_seed(303)
    n_win, n_traj, dim = 4, 256, 16
    rho = 0.92
    # Well-separated predictable pairs sharing trajectory offset c_i
    c_i = torch.randn(1, n_traj, dim, generator=g) * 3.0
    x_ctx = torch.randn(n_win, n_traj, dim, generator=g)
    eps = torch.randn(n_win, n_traj, dim, generator=g)
    y_true = c_i + rho * x_ctx + math.sqrt(1.0 - rho * rho) * eps
    y_hat = c_i + rho * x_ctx

    crit = PredPillaiLWLoss(shrink=True, shrink_mode="iid")
    loss_aligned = crit(y_hat, y_true).item()

    # Exact derangement across trajectories (no fixed point)
    perm = torch.roll(torch.arange(n_traj), shifts=1)
    y_perm_traj = y_true[:, perm, :]
    loss_perm_traj = crit(y_hat, y_perm_traj).item()

    # Exact derangement across windows within each trajectory
    y_perm_win = torch.roll(y_true, shifts=1, dims=0)
    loss_perm_win = crit(y_hat, y_perm_win).item()

    assert loss_aligned < 0.25
    assert loss_perm_traj > 0.50
    assert loss_perm_win > 0.50
    assert loss_perm_win > loss_aligned + 0.35


# ---------------------------------------------------------------------------
# Control 4: Delayed encoding & strict raw-index receptive-field separation
# ---------------------------------------------------------------------------
def test_control4_delayed_encoding_and_receptive_field_separation() -> None:
    g = torch.Generator().manual_seed(404)
    n_traj, n_win, ctx_len, fut_len = 64, 4, 64, 16
    seq_len = n_win * (ctx_len + fut_len) + 64
    raw = torch.randn(n_traj, seq_len, generator=g)

    def _slice_strict_disjoint(series: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctxs, futs = [], []
        stride = ctx_len + fut_len
        for m in range(n_win):
            c0 = m * stride
            c1 = c0 + ctx_len
            f0 = c1
            f1 = f0 + fut_len
            assert f0 >= c1, "Future must not overlap context"
            if m > 0:
                assert c0 >= (m - 1) * stride + ctx_len + fut_len
            ctxs.append(series[:, c0:c1])
            futs.append(series[:, f0:f1])
        return torch.stack(ctxs, dim=0), torch.stack(futs, dim=0)

    ctx_disjoint, fut_disjoint = _slice_strict_disjoint(raw)

    # Receptive-field invariance: perturbing future does not touch context and vice versa
    raw_mod_fut = raw.clone()
    raw_mod_fut[:, ctx_len : ctx_len + fut_len] += 999.0
    ctx_mod, _ = _slice_strict_disjoint(raw_mod_fut)
    assert torch.equal(ctx_disjoint, ctx_mod)

    # Negative control: strictly disjoint slices on white noise — delayed copy of context
    # cannot beat the white-noise baseline (~0.54 at finite batch, >> 0.5)
    crit = PredPillaiLWLoss(shrink=True, shrink_mode="iid")
    pred_delay = ctx_disjoint[:, :, -fut_len:]
    loss_disjoint = crit(pred_delay, fut_disjoint).item()
    assert loss_disjoint > 0.50

    # Positive leakage control: intentionally overlapping shifted windows (fut starts 1 step
    # after ctx start) let a delayed encoder copy the target with ~0 loss
    ctxs_ov, futs_ov = [], []
    for m in range(n_win):
        c0 = m * (ctx_len + fut_len)
        ctxs_ov.append(raw[:, c0 : c0 + ctx_len])
        futs_ov.append(raw[:, c0 + 1 : c0 + 1 + fut_len])
    ctx_ov = torch.stack(ctxs_ov, dim=0)
    fut_ov = torch.stack(futs_ov, dim=0)
    loss_overlap_cheat = crit(ctx_ov[:, :, 1 : 1 + fut_len], fut_ov).item()
    assert loss_overlap_cheat < 1e-4


# ---------------------------------------------------------------------------
# Control 5: Smooth predictable dynamics (well-separated AR(rho) + finite-M
#            consecutive AR attenuation + alternating target 1/3 counterexample)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rho", [0.90, -0.90, 0.95, -0.95])
def test_control5_smooth_predictable_dynamics_population_formula(rho: float) -> None:
    g = torch.Generator().manual_seed(505)
    n_win, n_traj, dim = 4, 2048, 8
    c_i = torch.randn(1, n_traj, dim, generator=g) * 4.0
    x = torch.randn(n_win, n_traj, dim, generator=g)
    eps = torch.randn(n_win, n_traj, dim, generator=g)
    y = c_i + rho * x + math.sqrt(1.0 - rho * rho) * eps
    y_hat = c_i + rho * x

    expected = (1.0 - rho * rho) / (2.0 - rho * rho)
    crit = PredPillaiLWLoss(shrink=True, shrink_mode="iid")
    loss = crit(y_hat, y).item()
    assert loss == pytest.approx(expected, abs=0.012)
    assert loss < 0.20


def test_control5_finite_m_consecutive_ar_attenuation_and_alternating_counterexample() -> None:
    # 1. Exact alternating counterexample (M=2, D=1): targets (a, -a), zero pred => L = 1/3
    y_alt = torch.tensor([[[3.0]], [[-3.0]]], dtype=torch.float64)
    p_zero = torch.zeros_like(y_alt)
    crit_unshrunk = PredPillaiLWLoss(shrink=False, eps_rel=1e-12)
    assert crit_unshrunk(p_zero, y_alt).item() == pytest.approx(1.0 / 3.0, abs=1e-6)

    # 2. Consecutive M=4 AR(+0.95) steps have attenuated within-trajectory variance -> L > 0.50
    g = torch.Generator().manual_seed(506)
    n_traj, dim = 2048, 4
    rho = 0.95
    ys = [torch.randn(n_traj, dim, generator=g)]
    for _ in range(4):
        ys.append(rho * ys[-1] + math.sqrt(1.0 - rho * rho) * torch.randn(n_traj, dim, generator=g))
    y_consec = torch.stack(ys[1:], dim=0)  # (4, N_T, D)
    p_opt = rho * torch.stack(ys[:-1], dim=0)
    loss_consec = PredPillaiLWLoss(shrink=True, shrink_mode="iid")(p_opt, y_consec).item()
    # Theoretical expected-matrix value is ~0.5454 > 0.50 (explaining why BOOM sampler spreads blocks!)
    assert loss_consec > 0.52


# ---------------------------------------------------------------------------
# Control 6: Heavy-tailed i.i.d. Student-t / impulse noise through causal
#            normalization + scaled asinh(s=5)
# ---------------------------------------------------------------------------
def test_control6_heavy_tailed_iid_causal_norm_asinh_linear_features() -> None:
    # Student-t (df=3) i.i.d. series passed through causal context norm + 5*asinh(x/5)
    g = torch.Generator().manual_seed(606)
    n_traj, n_win, ctx_len, fut_len = 128, 4, 128, 16
    stride = ctx_len + fut_len
    total = n_win * stride
    # Student-t df=3 = Z / sqrt(chi2_3 / 3)
    z_norm = torch.randn(n_traj, total, generator=g)
    chi2_3 = torch.randn(n_traj, total, 3, generator=g).square().sum(dim=-1)
    raw = z_norm / torch.sqrt(chi2_3 / 3.0)

    def _normalize_pairs(series: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctxs, futs = [], []
        for m in range(n_win):
            c = series[:, m * stride : m * stride + ctx_len]
            f = series[:, m * stride + ctx_len : (m + 1) * stride]
            mu = c.mean(dim=-1, keepdim=True)
            sd = c.std(dim=-1, keepdim=True).clamp_min(1e-6)
            ctxs.append((c - mu) / sd)
            futs.append(5.0 * torch.asinh(((f - mu) / sd) / 5.0))
        return torch.stack(ctxs, dim=0), torch.stack(futs, dim=0)

    ctx_n, fut_n = _normalize_pairs(raw)
    # Fixed signed linear projection (no temporal dependence => must stay near/above 0.50 null)
    w_ctx = torch.randn(ctx_len, 8, generator=g) / math.sqrt(ctx_len)
    w_fut = torch.randn(fut_len, 8, generator=g) / math.sqrt(fut_len)
    pred_lin = ctx_n @ w_ctx
    targ_lin = fut_n @ w_fut

    crit = PredPillaiLWLoss(shrink=True, shrink_mode="iid")
    loss_real = crit(pred_lin, targ_lin).item()
    # Permute future across trajectories
    perm = torch.roll(torch.arange(n_traj), shifts=1)
    loss_perm = crit(pred_lin, targ_lin[:, perm, :]).item()
    assert loss_real > 0.50
    assert abs(loss_real - loss_perm) < 0.08


# ---------------------------------------------------------------------------
# API, Autograd, Between-Mode, Cluster-LW, Constant-Bias, Invariance, BF16
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("target_cov_mode", ["within", "between"])
@pytest.mark.parametrize("shrink_mode", ["iid", "cluster"])
@pytest.mark.parametrize("detach_target", [False, True])
def test_exact_value_and_gradients_against_dense_reference(
    target_cov_mode: str, shrink_mode: str, detach_target: bool
) -> None:
    torch.manual_seed(707)
    pred = torch.randn(4, 12, 10, dtype=torch.float64, requires_grad=True)
    target = torch.randn(4, 12, 10, dtype=torch.float64, requires_grad=True)

    crit = PredPillaiLWLoss(
        shrink=True,
        shrink_mode=shrink_mode,
        target_cov_mode=target_cov_mode,
        detach_target=detach_target,
    )
    loss, metrics = crit(pred, target, return_metrics=True)
    loss.backward()
    grad_p = pred.grad.clone()
    grad_y = None if target.grad is None else target.grad.clone()

    pred2 = pred.detach().clone().requires_grad_(True)
    target2 = target.detach().clone().requires_grad_(True)
    ref_loss = _dense_reference_loss(
        pred2,
        target2,
        alpha_frozen=float(metrics["alpha_lw"].item()),
        target_cov_mode=target_cov_mode,
        detach_target=detach_target,
    )
    ref_loss.backward()

    assert loss.item() == pytest.approx(ref_loss.item(), rel=1e-5, abs=1e-6)
    assert torch.allclose(grad_p, pred2.grad, rtol=1e-4, atol=1e-5)
    if detach_target:
        assert grad_y is None
    else:
        assert grad_y is not None
        assert torch.allclose(grad_y, target2.grad, rtol=1e-4, atol=1e-5)


def test_constant_prediction_bias_is_penalized() -> None:
    torch.manual_seed(808)
    y = torch.randn(4, 64, 8)
    p_exact = y.clone()
    p_biased = y + 2.0  # rank-1 constant shift b = 2*1_D adds ~(1/D)*||b||^2/(||b||^2+1) ~= 0.121
    crit = PredPillaiLWLoss(shrink=True, shrink_mode="iid")
    l_exact = crit(p_exact, y).item()
    l_biased = crit(p_biased, y).item()
    assert l_exact < 1e-4
    assert l_biased > 0.10  # centered residuals would give ~1e-6 instead of ~1/D = 0.125


def test_joint_orthogonal_and_scale_invariance() -> None:
    torch.manual_seed(909)
    pred = torch.randn(4, 24, 12)
    target = torch.randn(4, 24, 12)
    q, _ = torch.linalg.qr(torch.randn(12, 12))
    scale = 4.5
    for smode in ("iid", "cluster"):
        for tmode in ("within", "between"):
            crit = PredPillaiLWLoss(shrink=True, shrink_mode=smode, target_cov_mode=tmode)
            l1, m1 = crit(pred, target, return_metrics=True)
            l2, m2 = crit(scale * (pred @ q), scale * (target @ q), return_metrics=True)
            assert l1.item() == pytest.approx(l2.item(), rel=1e-5, abs=1e-6)
            assert m1["alpha_lw"].item() == pytest.approx(m2["alpha_lw"].item(), rel=1e-5, abs=1e-6)


def test_bf16_autocast_registry_and_validation() -> None:
    assert "pred_pillai_lw" in PREDICTIVE_LOSS_REGISTRY
    crit = build_predictive_loss("pred_pillai_lw", shrink_mode="iid", detach_target=False)
    p = torch.randn(4, 8, 12, requires_grad=True)
    y = torch.randn(4, 8, 12, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss, metrics = crit(p, y, return_metrics=True)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    assert all(v.dtype == torch.float32 and torch.isfinite(v) for v in metrics.values())
    loss.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()
    assert y.grad is not None and torch.isfinite(y.grad).all()

    with pytest.raises(ValueError, match="M >= 2"):
        crit(torch.randn(1, 4, 8), torch.randn(1, 4, 8))
    with pytest.raises(ValueError, match="N_traj >= 2"):
        PredPillaiLWLoss(target_cov_mode="between")(torch.randn(4, 1, 8), torch.randn(4, 1, 8))
    with pytest.raises(ValueError, match="N_traj >= 2"):
        PredPillaiLWLoss(shrink_mode="cluster")(torch.randn(4, 1, 8), torch.randn(4, 1, 8))
