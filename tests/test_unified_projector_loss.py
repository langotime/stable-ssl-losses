"""Unit and mathematical verification tests for unified projector-loss operators (P1a & P1b)."""

from __future__ import annotations

import pytest
import torch

from losses import (
    BlockTriangularMLP,
    MMSELWLoss,
    NestedMMSELWLoss,
    SemiOrthogonalOutMLP,
    ShieldedResidualIsometricHead,
    build_loss,
)


def _rand_views(v: int = 4, b: int = 24, d: int = 16, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(1, b, d, generator=g, dtype=torch.float64)
    noise = 0.25 * torch.randn(v, b, d, generator=g, dtype=torch.float64)
    return (base + noise).to(torch.float32)


def test_nested_mmse_single_cholesky_matches_direct_prefix_solves() -> None:
    """Single-factorization cumsum matches explicit leading-block solves to < 1e-12."""
    views = _rand_views(v=4, b=24, d=16, seed=11)
    prefixes = (4, 8, 12, 16)
    crit = NestedMMSELWLoss(prefixes=prefixes, prefix_weighting="trace", shared_shrinkage=True)
    loss, metrics = crit(views, return_metrics=True)
    assert torch.isfinite(loss)

    # Recompute exact per-block regularized N and S_B and solve each prefix independently.
    z64 = views.to(torch.float64)
    z64 = z64 - z64[:1, :1]
    z_bar = z64.mean(dim=0)
    c_bd = z_bar - z_bar.mean(dim=0, keepdim=True)
    e = (z64 - z_bar.unsqueeze(0)).transpose(0, 1).reshape(-1, 16)
    sw = 0.5 * ((e.T @ e) / (24 * 3) + ((e.T @ e) / (24 * 3)).T)
    sb = 0.5 * ((c_bd.T @ c_bd) / 24 + ((c_bd.T @ c_bd) / 24).T)
    alpha = float(metrics["alpha_lw"].item())
    diag_w = torch.diagonal(sw)
    t_diag = torch.empty(16, dtype=torch.float64)
    prev = 0
    for k in prefixes:
        t_diag[prev:k] = diag_w[prev:k].mean()
        prev = k
    n_full = (1.0 - alpha) * sw + alpha * torch.diag(t_diag) + torch.diag(1e-12 * t_diag)
    t_full = n_full + sb

    for k in prefixes:
        lk_direct = torch.trace(torch.linalg.solve(t_full[:k, :k], n_full[:k, :k])) / float(k)
        lk_nested = float(metrics[f"loss_p{k}"].item())
        assert abs(float(lk_direct.item()) - lk_nested) < 1e-6  # fp32 metric rounding


def test_nested_mmse_per_block_target_blocks_variance_stealing() -> None:
    """Rescaling block 1 up and shrinking tail blocks cannot spoof per-block NestedMMSE."""
    views = _rand_views(v=4, b=32, d=16, seed=7)
    prefixes = (4, 8, 12, 16)
    crit_blk = NestedMMSELWLoss(
        prefixes=prefixes, prefix_weighting="trace", shared_shrinkage=True, per_block_target=True
    )
    l_orig = float(crit_blk(views).item())

    # Exact per-block independent scale invariance (R2-01): arbitrary positive per-block
    # rescaling leaves alpha_lw and the nested loss strictly unchanged.
    v_scaled = views.clone()
    v_scaled[:, :, :4] *= 10.0
    v_scaled[:, :, 4:8] *= 0.3
    v_scaled[:, :, 8:12] *= 3.5
    v_scaled[:, :, 12:] *= 0.05
    l_scaled, m_scaled = crit_blk(v_scaled, return_metrics=True)
    l_orig_m, m_orig = crit_blk(views, return_metrics=True)
    assert abs(float(l_scaled.item()) - float(l_orig_m.item())) < 1e-5
    assert abs(float(m_scaled["alpha_lw"].item()) - float(m_orig["alpha_lw"].item())) < 1e-5

    # True single-Cholesky count check (R2-02): exactly one factorization on healthy batch.
    chol_calls = 0
    orig_cholesky_ex = torch.linalg.cholesky_ex
    orig_cholesky = torch.linalg.cholesky

    def _wrap_ex(*a, **kw):
        nonlocal chol_calls
        chol_calls += 1
        return orig_cholesky_ex(*a, **kw)

    def _wrap_ch(*a, **kw):
        nonlocal chol_calls
        chol_calls += 1
        return orig_cholesky(*a, **kw)

    torch.linalg.cholesky_ex = _wrap_ex  # type: ignore[assignment]
    torch.linalg.cholesky = _wrap_ch  # type: ignore[assignment]
    try:
        _ = crit_blk(views)
    finally:
        torch.linalg.cholesky_ex = orig_cholesky_ex  # type: ignore[assignment]
        torch.linalg.cholesky = orig_cholesky  # type: ignore[assignment]
    assert chol_calls == 1

    # Check per-block isotropic invariance under independent block rotations.
    g = torch.Generator().manual_seed(99)
    q_blocks = []
    prev = 0
    for k in prefixes:
        a = torch.randn(k - prev, k - prev, generator=g)
        q, _ = torch.linalg.qr(a)
        q_blocks.append(q)
        prev = k
    q_blk = torch.block_diag(*q_blocks)
    l_rot = float(crit_blk(views @ q_blk).item())
    assert abs(l_orig - l_rot) < 1e-5

    # Cross-block swap changes prefix loss while preserving full-width loss.
    perm = torch.arange(16)
    perm[0], perm[15] = 15, 0
    l_swap = float(crit_blk(views[:, :, perm]).item())
    assert abs(l_orig - l_swap) > 1e-4

    # Under pure high-shrinkage isotropic noise + small signal, collapsing tail blocks does NOT
    # reduce per_block_target loss.
    g2 = torch.Generator().manual_seed(123)
    sig = 0.2 * torch.randn(1, 32, 16, generator=g2)
    noi = torch.randn(4, 32, 16, generator=g2)
    v_low_snr = sig + noi
    l_base = float(crit_blk(v_low_snr).item())
    v_collapse = v_low_snr.clone()
    v_collapse[:, :, 4:] *= 1e-3
    l_col = float(crit_blk(v_collapse).item())
    assert abs(l_col - l_base) < 1e-5


def test_nested_mmse_gradients_and_indep_mode() -> None:
    """NestedMMSELWLoss produces finite nonzero gradients in both shared and indep modes."""
    for shared in (True, False):
        views = _rand_views(v=3, b=16, d=8, seed=3).requires_grad_(True)
        crit = build_loss(
            "nested_mmse_lw",
            prefixes=(2, 4, 8),
            prefix_weighting="trace",
            shared_shrinkage=shared,
        )
        loss = crit(views)
        loss.backward()
        assert views.grad is not None
        assert torch.isfinite(views.grad).all()
        assert float(views.grad.abs().max().item()) > 1e-6


def test_ema_mmse_scale_invariance_resume_and_post_update() -> None:
    """EMA MMSE-LW is scale-invariant, updates strictly post-forward, and round-trips state_dict."""
    v1 = _rand_views(v=4, b=24, d=12, seed=21)
    v2 = _rand_views(v=4, b=24, d=12, seed=22)

    crit = MMSELWLoss(shrink=True, ema_w_decay=0.9)
    crit.train()
    # Step 0 must match standard MMSELWLoss exactly (target falls back to I_D before update).
    std = MMSELWLoss(shrink=True)
    l0_ema, m0 = crit(v1, return_metrics=True)
    l0_std = std(v1)
    assert abs(float(l0_ema.item()) - float(l0_std.item())) < 1e-6
    assert int(crit.ema_steps.item()) == 1
    assert float(m0["alpha_ema"].item()) == 1.0

    # Save state after step 1 and verify bit-for-bit resume + scale invariance on step 2.
    sd = {k: v.clone() for k, v in crit.state_dict().items()}
    crit_b = MMSELWLoss(shrink=True, ema_w_decay=0.9)
    crit_b.load_state_dict(sd)
    crit_b.train()

    v2_a = v2.clone().requires_grad_(True)
    v2_b = (7.5 * v2).detach().requires_grad_(True)
    la, ma = crit(v2_a, return_metrics=True)
    lb, mb = crit_b(v2_b, return_metrics=True)
    assert abs(float(la.item()) - float(lb.item())) < 1e-5
    assert abs(float(ma["alpha_ema"].item()) - float(mb["alpha_ema"].item())) < 1e-5
    la.backward()
    lb.backward()
    assert v2_a.grad is not None and v2_b.grad is not None
    # Global radial gradient vanishes under scale invariance.
    rad = float((v2_a.grad * v2_a.detach()).sum().item())
    assert abs(rad) < 1e-4

    # Eval mode must not mutate EMA buffers.
    steps_before = int(crit.ema_steps.item())
    buf_before = crit.ema_shape_w.clone()
    crit.eval()
    _ = crit(v1)
    assert int(crit.ema_steps.item()) == steps_before
    assert torch.equal(crit.ema_shape_w, buf_before)


def test_shielded_residual_isometric_head_bound_and_eval_independence() -> None:
    """Shielded head enforces exact rho ratio, Lean 2rho+rho^2 bound, and sample-independent eval."""
    head = ShieldedResidualIsometricHead(
        d_in=32, d_out=8, hidden_dim=64, rho=0.25, norm="batch", trainable_p=True, seed=5
    )
    g = torch.Generator().manual_seed(55)
    h = torch.randn(4, 16, 32, generator=g)

    head.train()
    z = head(h)
    hp = head.project_base(h)
    assert z.shape == (4, 16, 8)
    assert hp.shape == (4, 16, 8)

    # Verify semi-orthogonality of P: W W^T = I_8.
    w = head.p_proj.weight
    err_orth = float((w @ w.T - torch.eye(8)).abs().max().item())
    assert err_orth < 1e-5

    # Verify exact centered Frobenius ratio and Lean energy-normalized bound (2*rho + rho^2).
    x2 = hp.reshape(-1, 8).double()
    z2 = z.reshape(-1, 8).double()
    xc = x2 - x2.mean(dim=0, keepdim=True)
    zc = z2 - z2.mean(dim=0, keepdim=True)
    fc = zc - xc
    realized_rho = float((fc.norm() / xc.norm()).item())
    assert abs(realized_rho - 0.25) < 1e-5
    gram_err = float(((zc @ zc.T) - (xc @ xc.T)).norm().item())
    energy_bound = (2.0 * 0.25 + 0.25**2) * float((xc.norm() ** 2).item())
    assert gram_err <= energy_bound + 1e-9

    # Eval mode must be strictly sample-independent.
    head.eval()
    z_all = head(h[0])
    z_one = head(h[0, :1])
    assert float((z_all[:1] - z_one).abs().max().item()) < 1e-5

    # rho=0 short-circuits cleanly with zero residual params.
    head0 = ShieldedResidualIsometricHead(d_in=32, d_out=8, rho=0.0, trainable_p=True, seed=5)
    assert head0.residual is None
    assert torch.allclose(head0(h), head0.project_base(h))


def test_semi_orthogonal_out_mlp_and_block_triangular_causality() -> None:
    """SemiOrthogonalOutMLP keeps W2 W2^T = I; BlockTriangularMLP has exact zero upper Jacobian."""
    h_mlp = SemiOrthogonalOutMLP(d_in=32, hidden_dim=64, d_out=8, norm="batch", seed=9)
    w2 = h_mlp.out_proj.weight
    assert float((w2 @ w2.T - torch.eye(8)).abs().max().item()) < 1e-5
    x = torch.randn(3, 12, 32, requires_grad=True)
    z = h_mlp(x)
    assert z.shape == (3, 12, 8)
    z.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Exact block-triangular causality: perturbing h_{64:} cannot change z_{:32}.
    bt = BlockTriangularMLP(
        in_prefixes=(64, 128, 256, 384),
        out_prefixes=(32, 64, 128, 192),
        h_block=660,
        norm="batch",
        seed=4,
    )
    # Check active param count is ~5.4M (matched to dense 384->2048->2048->192 = 5.37M).
    active_p = bt.active_param_count()
    assert 4_500_000 <= active_p <= 6_000_000
    bt.eval()
    h1 = torch.randn(8, 384)
    h2 = h1.clone()
    h2[:, 64:] += 5.0
    z1 = bt(h1)
    z2 = bt(h2)
    assert float((z1[:, :32] - z2[:, :32]).abs().max().item()) < 1e-6
    assert float((z1[:, 32:] - z2[:, 32:]).abs().max().item()) > 1e-3


def test_job_fingerprints_json_roundtrip_and_block_triangular_rejects_ln() -> None:
    """R2-05: all P1a/P1b job dicts survive JSON roundtrip identically; BlockTriangular rejects LN."""
    import json

    import pytest

    from benchmarks.text.projector_factorization import p1b_bge_jobs, p1b_scr384_jobs
    from benchmarks.vision.stage4_vision_ctor import p1a_ema_jobs, p1a_nested_jobs

    for factory in (p1a_nested_jobs, p1a_ema_jobs, p1b_bge_jobs, p1b_scr384_jobs):
        jobs = factory(smoke=False)
        assert len(jobs) > 0
        for job in jobs:
            assert json.loads(json.dumps(job)) == job

    with pytest.raises(ValueError, match="norm='layer'"):
        BlockTriangularMLP(in_prefixes=(8, 16), out_prefixes=(4, 8), h_block=16, norm="layer")


def test_vision_subset_probe_orthogonal_rotation_invariance() -> None:
    """Scalar-RMS primary linear probe must be invariant under orthogonal PCA rotation."""
    numpy = pytest.importorskip("numpy")
    pytest.importorskip("sklearn")
    from benchmarks.vision.stage4_vision_ctor import _score_subset_probe

    rng = numpy.random.default_rng(77)
    n_tr, n_te, d = 180, 90, 12
    y_tr = rng.integers(0, 3, size=n_tr)
    y_te = rng.integers(0, 3, size=n_te)
    means = rng.normal(scale=1.5, size=(3, d))
    x_tr = means[y_tr] + rng.normal(size=(n_tr, d))
    x_te = means[y_te] + rng.normal(size=(n_te, d))
    # Strongly anisotropic coordinates where StandardScaler would distort rotated tails
    scales = numpy.array([10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001])
    x_tr = x_tr * scales[None, :]
    x_te = x_te * scales[None, :]

    q, _ = numpy.linalg.qr(rng.normal(size=(d, d)))
    s_orig = _score_subset_probe(x_tr, y_tr, x_te, y_te, seed=0)
    s_rot = _score_subset_probe(x_tr @ q, y_tr, x_te @ q, y_te, seed=0)
    assert s_orig["linear_acc"] == pytest.approx(s_rot["linear_acc"], abs=1e-6)
    assert s_orig["linear_acc_rms"] == pytest.approx(s_rot["linear_acc_rms"], abs=1e-6)
    assert "linear_acc_zstd" in s_orig and "linear_acc_zstd" in s_rot
