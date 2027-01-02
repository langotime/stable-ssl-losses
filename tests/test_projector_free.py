"""CPU verification suite for projector-free and d1-free losses in losses/projector_free.py."""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from losses import LOSS_REGISTRY, build_loss
from losses.projector_free import (
    CrossFitReliabilityLoss,
    DualSpectralCAMRLoss,
    KBERHDLoss,
    KBIFRLoss,
    KBLMILoss,
    SplitAICAMRLoss,
    SplitCAMRLoss,
    SplitSoftNSRLoss,
    _xview_cos_diversity,
)

PROJECTOR_FREE_CASES = [
    ("split_camr_half", "split_camr", {"split_ratio": 0.5, "diversity": "jamr"}),
    ("split_camr_quarter", "split_camr", {"split_ratio": 0.25, "diversity": "jamr"}),
    ("split_camr_unsplit", "split_camr", {"split_ratio": 1.0, "diversity": "jamr"}),
    ("split_camr_xview", "split_camr", {"split_ratio": 0.5, "diversity": "xview_cos"}),
    ("split_soft_nsr_half", "split_soft_nsr", {"split_ratio": 0.5, "rank_normalize": True}),
    ("split_soft_nsr_quarter", "split_soft_nsr", {"split_ratio": 0.25, "rank_normalize": True}),
    ("dual_spectral_camr", "dual_spectral_camr", {}),
    ("xfit_rel_sg", "xfit_reliability", {"weighting": "sg"}),
    ("xfit_rel_rank", "xfit_reliability", {"weighting": "rank"}),
    ("split_ai_camr_quarter", "split_ai_camr", {"split_ratio": 0.25, "pair_radii": False}),
    ("split_ai_camr_radii", "split_ai_camr", {"split_ratio": 0.5, "pair_radii": True}),
    ("kb_lmi", "kb_lmi", {}),
    ("kb_ifr", "kb_ifr", {}),
    ("kb_erhd", "kb_erhd", {}),
]


class _NoDxDMode(TorchDispatchMode):
    def __init__(self, d_thresh: int) -> None:
        super().__init__()
        self.d_thresh = d_thresh
        self.violated = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        tensors = (
            [out]
            if isinstance(out, torch.Tensor)
            else ([t for t in out if isinstance(t, torch.Tensor)] if isinstance(out, (tuple, list)) else [])
        )
        for t in tensors:
            if t.ndim >= 2 and int(t.shape[-2]) >= self.d_thresh and int(t.shape[-1]) >= self.d_thresh:
                self.violated = True
        return out


def test_registry_contains_projector_free_losses() -> None:
    for key in (
        "split_camr",
        "split_soft_nsr",
        "dual_spectral_camr",
        "xfit_reliability",
        "split_ai_camr",
        "kb_lmi",
        "kb_ifr",
        "kb_erhd",
    ):
        assert key in LOSS_REGISTRY


@pytest.mark.parametrize("case_id,name,kwargs", PROJECTOR_FREE_CASES)
@pytest.mark.parametrize("n_views", [2, 3, 4, 8])
def test_forward_backward_all_view_counts_and_bf16(
    case_id: str, name: str, kwargs: dict, n_views: int
) -> None:
    torch.manual_seed(42)
    base = torch.randn(1, 10, 32)
    views = (base + 0.35 * torch.randn(n_views, 10, 32)).requires_grad_(True)
    crit = build_loss(name, **kwargs)
    loss, metrics = crit(views, return_metrics=True)
    assert loss.dtype == torch.float32
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert metrics["breakdown_flag"] == 0.0
    loss.backward()
    assert views.grad is not None and torch.isfinite(views.grad).all()
    assert float(views.grad.norm().item()) > 0.0

    # Verify bf16 input safety
    views_bf16 = views.detach().to(torch.bfloat16).requires_grad_(True)
    loss_bf16 = crit(views_bf16)
    assert loss_bf16.dtype == torch.float32 and torch.isfinite(loss_bf16)
    loss_bf16.backward()
    assert views_bf16.grad is not None and torch.isfinite(views_bf16.grad).all()


@pytest.mark.parametrize("case_id,name,kwargs", PROJECTOR_FREE_CASES)
def test_scale_invariance(case_id: str, name: str, kwargs: dict) -> None:
    torch.manual_seed(7)
    base = torch.randn(1, 12, 32)
    views = base + 0.3 * torch.randn(4, 12, 32)
    crit = build_loss(name, **kwargs)
    v1 = float(crit(views).item())
    v2 = float(crit(views * 1e3).item())
    v3 = float(crit(views * 1e-3).item())
    assert abs(v1 - v2) < 1e-4, f"{case_id}: {v1} vs {v2}"
    assert abs(v1 - v3) < 1e-4, f"{case_id}: {v1} vs {v3}"


def test_quarter_telemetry_uses_actual_split_dim() -> None:
    torch.manual_seed(11)
    views = torch.randn(4, 16, 64)
    crit = SplitCAMRLoss(split_ratio=0.25)
    _, metrics = crit(views, return_metrics=True)
    assert metrics["d_inv"] == 16.0
    assert abs((metrics["h1_energy_frac"] + metrics["h2_energy_frac"]) - 1.0) < 1e-5


def test_xview_cos_diversity_gradcheck_and_bounds() -> None:
    torch.manual_seed(123)
    base = torch.randn(1, 6, 12, dtype=torch.float64)
    z = (base + 0.3 * torch.randn(4, 6, 12, dtype=torch.float64)).requires_grad_(True)
    val = _xview_cos_diversity(z)
    assert 0.0 <= float(val.item()) <= 2.0
    assert torch.autograd.gradcheck(_xview_cos_diversity, (z,), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_zero_dxd_on_wide_features() -> None:
    torch.manual_seed(19)
    views = (torch.randn(1, 12, 512) + 0.4 * torch.randn(4, 12, 512)).requires_grad_(True)
    for crit in (
        SplitCAMRLoss(split_ratio=0.5, diversity="xview_cos"),
        SplitSoftNSRLoss(split_ratio=0.5, rank_normalize=True),
        DualSpectralCAMRLoss(),
        CrossFitReliabilityLoss(weighting="sg"),
        CrossFitReliabilityLoss(weighting="rank"),
        SplitAICAMRLoss(split_ratio=0.25, pair_radii=False),
        KBLMILoss(),
        KBIFRLoss(),
        KBERHDLoss(),
    ):
        mode = _NoDxDMode(d_thresh=512)
        with mode:
            loss = crit(views)
            loss.backward()
        views.grad = None
        assert not mode.violated, f"{crit.__class__.__name__} materialized a D×D matrix"


@pytest.mark.parametrize("n_views,bsz,dim", [(2, 8, 12), (3, 8, 12), (4, 8, 6), (4, 8, 32), (4, 16, 256)])
def test_unified_resolvent_primal_dual_exact_equivalence(n_views: int, bsz: int, dim: int) -> None:
    torch.manual_seed(31)
    base = torch.randn(1, bsz, dim)
    views = base + 0.35 * torch.randn(n_views, bsz, dim)
    for cls in (KBLMILoss, KBIFRLoss):
        v_p = views.clone().requires_grad_(True)
        v_d = views.clone().requires_grad_(True)
        lp = cls(solver="primal")(v_p)
        ld = cls(solver="dual")(v_d)
        assert abs(float(lp.item()) - float(ld.item())) < 1e-6
        lp.backward()
        ld.backward()
        assert v_p.grad is not None and v_d.grad is not None
        assert torch.allclose(v_p.grad, v_d.grad, atol=1e-5, rtol=1e-4)


def test_unified_edge_cases_b2_anticorr_v3_and_opposite_constants() -> None:
    torch.manual_seed(99)
    # 1. B = 2 finite forward & backward for all 3 unified losses
    z_b2 = (torch.randn(1, 2, 16) + 0.4 * torch.randn(4, 2, 16)).requires_grad_(True)
    for crit in (KBLMILoss(), KBIFRLoss(), KBERHDLoss()):
        loss = crit(z_b2)
        assert torch.isfinite(loss)
        loss.backward()
        assert z_b2.grad is not None and torch.isfinite(z_b2.grad).all()
        z_b2.grad = None

    # 2. Opposite-constant half-views (V=2, B=2, view0=+e1, view1=-e1): backward must NOT crash!
    z_opp = torch.zeros(2, 2, 4)
    z_opp[0, :, 0] = 1.0
    z_opp[1, :, 0] = -1.0
    for crit in (KBERHDLoss(), CrossFitReliabilityLoss(weighting="rank"), KBLMILoss(), KBIFRLoss()):
        inp = z_opp.clone().requires_grad_(True)
        loss = crit(inp)
        assert torch.isfinite(loss)
        loss.backward()
        assert inp.grad is not None and torch.isfinite(inp.grad).all()

    # 3. Anti-aligned views (views[1] = -views[0]): KBIFRLoss must penalize (L > 1), KBERHDLoss must not deadlock!
    z0 = torch.randn(1, 12, 16)
    z_anti = torch.cat([z0, -z0], dim=0)
    for crit, min_loss in ((KBIFRLoss(), 1.1), (KBLMILoss(), 1.05), (KBERHDLoss(), 1.0)):
        inp = z_anti.clone().requires_grad_(True)
        loss = crit(inp)
        assert float(loss.item()) > min_loss, f"{crit.__class__.__name__} gave {float(loss.item())}"
        loss.backward()
        assert inp.grad is not None and float(inp.grad.norm().item()) > 1e-6

    # 4. V = 3 exact view invariance: KBIFRLoss has zero view-discrepancy gradient!
    zc = torch.randn(16, 8)
    zc = zc - zc.mean(0, keepdim=True)
    u, _, vh = torch.linalg.svd(zc, full_matrices=False)
    z_v3 = (u @ vh).unsqueeze(0).repeat(3, 1, 1).requires_grad_(True)
    l_v3 = KBIFRLoss()(z_v3)
    l_v3.backward()
    assert z_v3.grad is not None
    diff_norm = float((z_v3.grad - z_v3.grad.mean(dim=0, keepdim=True)).norm().item())
    assert diff_norm < 1e-6, f"Nonzero view-discrepancy gradient at V=3 invariance: {diff_norm}"


def test_kb_lmi_precenter_zero_dc_gradient() -> None:
    """pre_center=True preserves forward value identically and zeros backward DC drift."""
    torch.manual_seed(7)
    z = torch.randn(4, 32, 24, dtype=torch.float64)
    z[:, :2, :] *= 8.0
    z[:, 2:, :] += 3.0
    l_raw = KBLMILoss(pre_center=False)(z)
    z_pc = z.clone().requires_grad_(True)
    l_pc = KBLMILoss(pre_center=True)(z_pc)
    l_pc.backward()
    assert abs(float(l_raw.item()) - float(l_pc.item())) < 1e-6
    g = z_pc.grad.reshape(-1, z.shape[-1])
    dc_frac = float(g.mean(dim=0).norm().item()) * (g.shape[0] ** 0.5) / (float(g.norm().item()) + 1e-30)
    assert dc_frac < 1e-12, f"Expected zero DC gradient with pre_center=True, got {dc_frac}"


def test_kb_lmi_max_modes_primal_dual_and_nuisance_bypass() -> None:
    """Symmetric top-k subspace projection preserves primal==dual parity and nuisance bypass."""
    torch.manual_seed(11)
    for v, b, d, k in [(4, 32, 24, 8), (4, 12, 48, 6)]:
        z = torch.randn(v, b, d, dtype=torch.float64)
        lp = KBLMILoss(solver="primal", pre_center=True, max_modes=k)(z)
        ld = KBLMILoss(solver="dual", pre_center=True, max_modes=k)(z)
        assert abs(float(lp.item()) - float(ld.item())) < 1e-6
        z_clean = z[0:1].expand(v, b, d).clone()
        lc = KBLMILoss(pre_center=True, max_modes=k)(z_clean)
        assert float(lc.item()) >= -1e-6
    # Pure isotropic noise: symmetric top-k keeps loss <= 1 (MI >= 0, nuisance bypass preserved)
    z_noise = torch.randn(4, 128, 64, dtype=torch.float64)
    l_noise = float(KBLMILoss(pre_center=True, max_modes=16)(z_noise).item())
    assert 0.90 <= l_noise <= 1.02, f"Pure-noise top-k KB-LMI violated nuisance bypass: {l_noise}"


def test_kb_lmi_heteroscedastic_view_weights_unbiased() -> None:
    """Per-group heteroscedastic W keeps E[T] - E[W] = 0 on pure noise and primal == dual."""
    torch.manual_seed(13)
    # 2 global (var=1) + 6 local (var=3.8), zero shared signal
    zg = torch.randn(2, 256, 32, dtype=torch.float64)
    zl = torch.randn(6, 256, 32, dtype=torch.float64) * (3.8**0.5)
    z_het = torch.cat([zg, zl], dim=0)
    l_het = float(KBLMILoss(n_global_views=2, global_weight=3.8)(z_het).item())
    assert 0.96 <= l_het <= 1.02, f"Heteroscedastic pure noise biased: {l_het}"
    z_sm = torch.randn(8, 12, 32, dtype=torch.float64)
    lp = KBLMILoss(solver="primal", n_global_views=2, global_weight=3.8)(z_sm)
    ld = KBLMILoss(solver="dual", n_global_views=2, global_weight=3.8)(z_sm)
    assert abs(float(lp.item()) - float(ld.item())) < 1e-6


def test_kb_erhd_nomask_antialigned_and_concave_mode_weight() -> None:
    """use_support_mask=False keeps non-zero grad on anti-aligned views; mode_noise_weight stays concave."""
    torch.manual_seed(19)
    z_base = torch.randn(16, 12, dtype=torch.float64)
    z_anti = torch.stack([z_base, -z_base, z_base, -z_base], dim=0).requires_grad_(True)
    loss = KBERHDLoss(use_support_mask=False)(z_anti)
    loss.backward()
    assert float(z_anti.grad.norm().item()) > 1e-4, "Zero-gradient deadlock on anti-aligned views!"

    # Concave weak-mode descent check: 10 strong modes + 1 weak persistent mode
    # Loss must decrease (dL/ds_weak < 0) as weak signal grows
    sa = torch.tensor([1.0] * 10 + [0.05], dtype=torch.float64, requires_grad=True)
    wa = torch.tensor([0.05] * 10 + [0.5], dtype=torch.float64)
    h = (sa + wa).mean()
    l_mw = 1.0 - (2.0 * sa / (sa + wa + h)).mean()
    l_mw.backward()
    assert float(sa.grad[-1].item()) < 0.0, f"Weak mode pushed to zero: {sa.grad[-1].item()}"
    # Clean w=0 exact parity with standard KBERHDLoss
    z_clean = torch.randn(1, 24, 16, dtype=torch.float64).expand(4, 24, 16).clone()
    l_std = float(KBERHDLoss()(z_clean).item())
    l_mode = float(KBERHDLoss(mode_noise_weight=True)(z_clean).item())
    assert abs(l_std - l_mode) < 1e-6


def test_kb_lmi_factorial_decoupled_ridge_subspace_and_group_shift() -> None:
    """Verify decoupled ridge_modes/norm_modes, fixed/batch rand_orth, and between-group W penalty."""
    torch.manual_seed(29)
    z = torch.randn(4, 32, 24, dtype=torch.float64)
    # 1. Primal == dual for decoupled ridge_modes & norm_modes
    for kw in [
        {"pre_center": True, "ridge_modes": 8, "norm_modes": 24},
        {"pre_center": True, "max_modes": 8, "ridge_modes": 24, "norm_modes": 24},
        {"pre_center": True, "max_modes": 8, "ridge_modes": 8, "norm_modes": 24},
    ]:
        lp = KBLMILoss(solver="primal", **kw)(z)
        ld = KBLMILoss(solver="dual", **kw)(z)
        assert abs(float(lp.item()) - float(ld.item())) < 1e-6
        z1 = z.clone().requires_grad_(True)
        KBLMILoss(**kw)(z1).backward()
        assert torch.isfinite(z1.grad).all()
        # Zero DC gradient preserved across all factorial cells
        g = z1.grad.reshape(-1, z.shape[-1])
        dc = float(g.mean(dim=0).norm().item()) * (g.shape[0] ** 0.5) / (float(g.norm().item()) + 1e-30)
        assert dc < 1e-12

    # 2. Exact ridge_modes / norm_modes overrides & subspace activation
    z_a = z.clone().requires_grad_(True)
    l_n8, m_n8 = KBLMILoss(pre_center=True, max_modes=8, ridge_modes=8, norm_modes=8)(z_a, return_metrics=True)
    l_n8.backward()
    z_b = z.clone().requires_grad_(True)
    l_n24, m_n24 = KBLMILoss(pre_center=True, max_modes=8, ridge_modes=8, norm_modes=24)(z_b, return_metrics=True)
    l_n24.backward()
    assert abs(float(m_n8["nu"].item()) - 1.0 / 16.0) < 1e-12
    assert float(m_n24["k_eff"].item()) == 8.0 and float(m_n24["norm_modes"].item()) == 24.0
    assert 0.0 < float(m_n24["subspace_energy_frac"].item()) < 1.0
    assert torch.allclose(z_a.grad, z_b.grad * 3.0, rtol=1e-5, atol=1e-7)

    # 3. Fixed & batch random orthogonal projections: orthonormal, empty state_dict, redraws on batch mode
    f_loss = KBLMILoss(pre_center=True, max_modes=8, subspace_mode="fixed_rand_orth", ridge_modes=8, norm_modes=24)
    assert f_loss.state_dict() == {}
    q_fix = f_loss._get_fixed_rand_orth(24, 8, device=z.device)
    assert torch.allclose(q_fix.T @ q_fix, torch.eye(8, dtype=torch.float64), atol=1e-12)
    assert abs(float(f_loss(z).item()) - float(f_loss(z).item())) == 0.0
    b_loss = KBLMILoss(pre_center=True, max_modes=8, subspace_mode="batch_rand_orth", ridge_modes=8, norm_modes=24)
    lb1 = float(b_loss(z).item())
    lb2 = float(b_loss(z).item())
    assert abs(lb1 - lb2) > 1e-6, "batch_rand_orth did not redraw subspace across calls"
    z2 = z.clone().requires_grad_(True)
    b_loss(z2).backward()
    assert torch.isfinite(z2.grad).all()

    # 4. Weighted views with systematic global-local mean shift + singleton-group fallback unbiasedness
    base_sig = torch.randn(64, 16, dtype=torch.float64)
    shift_vec = torch.randn(1, 16, dtype=torch.float64) * 2.0
    zg = base_sig.unsqueeze(0).expand(2, 64, 16) + 0.1 * torch.randn(2, 64, 16, dtype=torch.float64)
    zl_aligned = base_sig.unsqueeze(0).expand(6, 64, 16) + 0.1 * torch.randn(6, 64, 16, dtype=torch.float64)
    zl_shifted = zl_aligned + shift_vec.unsqueeze(0)
    crit = KBLMILoss(pre_center=True, n_global_views=2, global_weight=3.8)
    l_aligned = float(crit(torch.cat([zg, zl_aligned], dim=0)).item())
    l_shifted = float(crit(torch.cat([zg, zl_shifted], dim=0)).item())
    assert l_shifted > l_aligned, f"Global-local shift was rewarded! aligned={l_aligned}, shifted={l_shifted}"
    # Singleton global view fallback with homoscedastic noise must stay near 1.0 (unbiased Bessel)
    z_hom = torch.randn(4, 256, 16, dtype=torch.float64)
    l_s1 = float(KBLMILoss(n_global_views=1, global_weight=3.8)(z_hom).item())
    assert 0.96 <= l_s1 <= 1.03, f"Singleton-global weighted fallback biased: {l_s1}"


def test_frozen_orthogonal_head_loss_true_bypass_and_seed_pairing() -> None:
    """Verify exact zero complement gradient, fp64 gradcheck, and per-seed Q pairing."""
    from losses import FrozenOrthogonalHeadLoss, KBLMILoss, build_loss

    torch.manual_seed(77)
    base = torch.randn(20, 24, dtype=torch.float64)
    z = base.unsqueeze(0).expand(4, 20, 24) + 0.15 * torch.randn(4, 20, 24, dtype=torch.float64)

    for b_name, b_kw in [("kb_lmi", {"pre_center": True}), ("mmse_lw", {"shrink": True})]:
        crit = build_loss(
            "frozen_orth",
            base_loss=b_name,
            out_dim=8,
            basis_seed=10042,
            base_kwargs=b_kw,
        )
        assert isinstance(crit, FrozenOrthogonalHeadLoss)
        q = crit._get_orth(24, 8, device=z.device)
        p_perp = torch.eye(24, dtype=torch.float64) - q @ q.T

        # 1. Exact zero complement gradient: nabla_H L @ (I - Q Q^T) == 0
        z_in = z.clone().requires_grad_(True)
        loss, metrics = crit(z_in, return_metrics=True)
        loss.backward()
        assert z_in.grad is not None and torch.isfinite(z_in.grad).all()
        perp_grad_max = float((z_in.grad @ p_perp).abs().max().item())
        assert perp_grad_max < 1e-12, f"{b_name} leaked gradient into Q_perp: {perp_grad_max}"
        assert float((z_in.grad @ q).norm().item()) > 1e-5
        assert 0.0 < float(metrics["subspace_energy_frac"].item()) < 1.0
        assert abs(
            float(metrics["subspace_energy_frac"].item())
            + float(metrics["complement_energy_frac"].item())
            - 1.0
        ) < 1e-6

        # 2. Exact complement perturbation invariance: L(H + delta_perp) == L(H)
        delta_perp = torch.randn_like(z) @ p_perp * 10.0
        l_orig = float(crit(z).item())
        l_pert = float(crit(z + delta_perp).item())
        assert abs(l_orig - l_pert) < 1e-6, f"{b_name} not invariant to Q_perp: {l_orig} vs {l_pert}"

    # 3. Contrast: post-DiffKB KBLMILoss DOES leak radial gradient into Q_perp
    post_crit = KBLMILoss(
        pre_center=True,
        max_modes=8,
        subspace_mode="fixed_rand_orth",
        ridge_modes=8,
        norm_modes=24,
        basis_seed=10042,
    )
    q_post = post_crit._get_fixed_rand_orth(24, 8, device=z.device)
    q_kb = FrozenOrthogonalHeadLoss(base_loss="kb_lmi", out_dim=8, basis_seed=10042)._get_orth(
        24, 8, device=z.device
    )
    q_mmse = FrozenOrthogonalHeadLoss(base_loss="mmse_lw", out_dim=8, basis_seed=10042)._get_orth(
        24, 8, device=z.device
    )
    q_s43 = FrozenOrthogonalHeadLoss(base_loss="kb_lmi", out_dim=8, basis_seed=10043)._get_orth(
        24, 8, device=z.device
    )
    assert torch.allclose(q_kb, q_mmse, atol=1e-15), "Paired bases must match identically"
    assert torch.allclose(q_kb, q_post, atol=1e-15), "Post/Pre KB bases with same basis_seed must match"
    assert not torch.allclose(q_kb, q_s43, atol=1e-3), "Different seeds must produce distinct bases"

    z_post = z.clone().requires_grad_(True)
    post_crit(z_post).backward()
    assert z_post.grad is not None
    p_perp_post = torch.eye(24, dtype=torch.float64) - q_post @ q_post.T
    assert float((z_post.grad @ p_perp_post).abs().max().item()) > 1e-6

    # 4. Directional finite-difference gradient check (accounts for float32 loss return cast)
    z_sm = (
        torch.randn(8, 12, dtype=torch.float64).unsqueeze(0).expand(3, 8, 12)
        + 0.2 * torch.randn(3, 8, 12, dtype=torch.float64)
    )
    c_kb = FrozenOrthogonalHeadLoss(base_loss="kb_lmi", out_dim=4, basis_seed=10042, base_kwargs={"pre_center": True})
    c_mm = FrozenOrthogonalHeadLoss(base_loss="mmse_lw", out_dim=4, basis_seed=10042, base_kwargs={"shrink": True})
    for crit in (c_kb, c_mm):
        zt = z_sm.clone().requires_grad_(True)
        crit(zt).backward()
        assert zt.grad is not None
        direction = torch.randn_like(z_sm)
        direction = direction / direction.norm()
        eps = 1e-3
        num_dd = (float(crit(z_sm + eps * direction).item()) - float(crit(z_sm - eps * direction).item())) / (2.0 * eps)
        ana_dd = float((zt.grad * direction).sum().item())
        assert abs(num_dd - ana_dd) <= 1e-3 + 1e-2 * abs(ana_dd), f"FD mismatch: {num_dd} vs {ana_dd}"


def test_power_law_kb_lmi_invariance_bounds_gradcheck_and_degeneracy() -> None:
    """Verify PL-LMI: p=0 identity with KBLMILoss, L>=0, O(D)/scale/shift invariance, gradcheck, degeneracy."""
    from losses import KBLMILoss, PowerLawKBLMILoss, build_loss

    torch.manual_seed(99)
    sig = torch.randn(20, 16, dtype=torch.float64)
    z = sig.unsqueeze(0).expand(4, 20, 16) + 0.12 * torch.randn(4, 20, 16, dtype=torch.float64)

    # 1. Exact identity with KBLMILoss at power=0.0 (forward + backward)
    pl0 = build_loss("pl_lmi", power=0.0, pre_center=True)
    kb0 = KBLMILoss(pre_center=True)
    assert isinstance(pl0, PowerLawKBLMILoss)
    za = z.clone().requires_grad_(True)
    zb = z.clone().requires_grad_(True)
    la = pl0(za)
    lb = kb0(zb)
    la.backward()
    lb.backward()
    assert abs(float(la.item()) - float(lb.item())) < 1e-6
    assert za.grad is not None and zb.grad is not None
    assert torch.allclose(za.grad, zb.grad, rtol=1e-4, atol=1e-5)

    # 2. O(D), translation, and positive-scale invariance + L >= 0 across regimes
    q_rot, _ = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64))
    shift = torch.randn(1, 1, 16, dtype=torch.float64) * 5.0
    for pwr in (0.5, 1.0):
        crit = PowerLawKBLMILoss(power=pwr, pre_center=True)
        l_ref, m_ref = crit(z, return_metrics=True)
        l_rot = crit(z @ q_rot)
        l_sh = crit(z + shift)
        l_sc = crit(z * 1e3)
        assert float(l_ref.item()) >= -1e-6
        assert abs(float(l_ref.item()) - float(l_rot.item())) < 1e-5
        assert abs(float(l_ref.item()) - float(l_sh.item())) < 1e-5
        assert abs(float(l_ref.item()) - float(l_sc.item())) < 1e-4
        assert float(m_ref["power"].item()) == pwr

        # Rank-deficient regime (B - 1 < D): L >= 0 still holds strictly!
        z_rd = torch.randn(6, 24, dtype=torch.float64).unsqueeze(0).expand(4, 6, 24)
        assert float(crit(z_rd).item()) >= -1e-6

        # Pure noise (collapse): L near 1.0
        z_noise = torch.randn(4, 64, 16, dtype=torch.float64)
        assert 0.90 <= float(crit(z_noise).item()) <= 1.15

        # Degenerate repeated eigenvalues (exact isotropic + exact zero-noise collapse): finite grads!
        z_iso = torch.eye(16, dtype=torch.float64).unsqueeze(0).expand(4, 16, 16).clone().requires_grad_(True)
        l_iso = crit(z_iso)
        l_iso.backward()
        assert z_iso.grad is not None and torch.isfinite(z_iso.grad).all()

    # 3. Exact fp64 autograd gradcheck on the generalized-SNR eigvalsh spectral core
    z_sm = (
        torch.randn(10, 8, dtype=torch.float64).unsqueeze(0).expand(3, 10, 8)
        + 0.25 * torch.randn(3, 10, 8, dtype=torch.float64)
    ).requires_grad_(True)
    for pwr in (0.5, 1.0):
        crit = PowerLawKBLMILoss(power=pwr, pre_center=True)
        assert torch.autograd.gradcheck(
            lambda t, c=crit: c._spectral_loss_fp64(t)[0], (z_sm,), eps=1e-6, atol=1e-6, rtol=1e-5
        )


def test_frozen_orthogonal_matryoshka_auto_prefixes_and_nested_basis() -> None:
    """Verify analytical Matryoshka prefixes, nested Haar prefix slicing, and exact zero Q_perp grad."""
    from losses import FrozenOrthogonalHeadLoss, build_loss

    # 1. Exact analytical prefix formulas across all 4 benchmark geometries + smoke
    assert FrozenOrthogonalHeadLoss.resolve_auto_prefixes(768, 128, 12) == (64, 96, 127)
    assert FrozenOrthogonalHeadLoss.resolve_auto_prefixes(384, 256, 6) == (64, 128, 192)
    assert FrozenOrthogonalHeadLoss.resolve_auto_prefixes(256, 256, 4) == (64, 96, 128)
    assert FrozenOrthogonalHeadLoss.resolve_auto_prefixes(32, 16, 4) == (8, 12, 15)

    # 2. Nested Haar prefix property: Q_k is strictly the first k columns of Q_full
    c64 = FrozenOrthogonalHeadLoss(
        base_loss="mmse_lw", out_dim=64, basis_seed=10042, nested_basis=True
    )
    c_auto = FrozenOrthogonalHeadLoss(
        base_loss="nested_mmse_lw", out_dim="auto", num_heads=6, basis_seed=10042, nested_basis=True
    )
    q64 = c64._get_orth(384, 64, device=torch.device("cpu"))
    q128 = c_auto._get_orth(384, 128, device=torch.device("cpu"))
    q192 = c_auto._get_orth(384, 192, device=torch.device("cpu"))
    assert torch.allclose(q64, q128[:, :64], atol=1e-15)
    assert torch.allclose(q128, q192[:, :128], atol=1e-15)
    assert torch.allclose(q192.T @ q192, torch.eye(192, dtype=torch.float64), atol=1e-12)

    # 3. Exact zero complement gradient + finite-diff check + core_ef <= subspace_ef
    torch.manual_seed(123)
    sig = torch.randn(16, 32, dtype=torch.float64)
    z = sig.unsqueeze(0).expand(3, 16, 32) + 0.15 * torch.randn(3, 16, 32, dtype=torch.float64)
    crit = build_loss(
        "frozen_orth",
        base_loss="nested_mmse_lw",
        out_dim="auto",
        num_heads=4,
        basis_seed=10042,
        nested_basis=True,
        base_kwargs={"shrink": True},
    )
    assert isinstance(crit, FrozenOrthogonalHeadLoss)
    q_max = crit._get_orth(32, 15, device=z.device)
    p_perp = torch.eye(32, dtype=torch.float64) - q_max @ q_max.T
    z_in = z.clone().requires_grad_(True)
    loss, metrics = crit(z_in, return_metrics=True)
    loss.backward()
    assert z_in.grad is not None and torch.isfinite(z_in.grad).all()
    assert float((z_in.grad @ p_perp).abs().max().item()) < 1e-12
    assert float((z_in.grad @ q_max).norm().item()) > 1e-5
    assert float(metrics["k_min"].item()) == 8.0 and float(metrics["k_max"].item()) == 15.0
    assert float(metrics["n_prefixes"].item()) == 3.0
    assert 0.0 < float(metrics["core_energy_frac"].item()) <= float(metrics["subspace_energy_frac"].item()) < 1.0
    assert "loss_p8" in metrics and "loss_p12" in metrics and "loss_p15" in metrics

    # Directional finite-difference check
    direction = torch.randn_like(z)
    direction = direction / direction.norm()
    eps = 1e-3
    num_dd = (float(crit(z + eps * direction).item()) - float(crit(z - eps * direction).item())) / (2.0 * eps)
    ana_dd = float((z_in.grad * direction).sum().item())
    assert abs(num_dd - ana_dd) <= 1e-3 + 1e-2 * abs(ana_dd), f"FD mismatch: {num_dd} vs {ana_dd}"


def test_clpr_invariances_bounds_and_wrapper() -> None:
    import math

    torch.manual_seed(7)
    crit = build_loss("clpr")
    for shape in ((4, 12, 24), (4, 24, 12)):
        z = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
        loss, m = crit(z, return_metrics=True)
        assert torch.isfinite(loss) and float(loss.item()) >= -1e-6
        assert all(torch.isfinite(v) for v in m.values())
        loss.backward()
        assert z.grad is not None and torch.isfinite(z.grad).all()
        base = float(loss.item())
        with torch.no_grad():
            shift = torch.randn(1, 1, shape[2]) * 1e2
            assert abs(float(crit(z + shift).item()) - base) < 1e-4
            assert abs(float(crit(z * 1e3).item()) - base) < 1e-4
            q, _ = torch.linalg.qr(torch.randn(shape[2], shape[2]))
            assert abs(float(crit(z @ q).item()) - base) < 1e-4

    # Rank-1 clean lower bound: >= 1 - 1 / (1 + log m)
    r1 = torch.randn(1, 16, 1).expand(4, 16, 32).clone()
    assert float(crit(r1).item()) >= 1.0 - 1.0 / (1.0 + math.log(15.0)) - 1e-5

    # Degenerate constant & collapsed centroids remain finite with finite gradients
    for deg in (
        torch.full((4, 16, 32), 3.0),
        (x := torch.randn(4, 16, 32)) - x.mean(dim=0, keepdim=True),
    ):
        t = deg.detach().clone().requires_grad_(True)
        l_deg = crit(t)
        l_deg.backward()
        assert torch.isfinite(l_deg) and t.grad is not None and torch.isfinite(t.grad).all()

    # FrozenOrthogonalHeadLoss wrapper with base_loss="clpr" and exact zero complement gradient
    wrap = build_loss(
        "frozen_orth",
        base_loss="clpr",
        out_dim="auto",
        num_heads=4,
        nested_basis=True,
        basis_seed=10042,
    )
    h = torch.randn(4, 32, 64, dtype=torch.float32, requires_grad=True)
    lw, mw = wrap(h, return_metrics=True)
    lw.backward()
    assert torch.isfinite(lw) and h.grad is not None and torch.isfinite(h.grad).all()
    q_full = wrap._get_orth(64, 64, device=torch.device("cpu")).float()
    q_perp = q_full[:, int(mw["out_dim"].item()) :]
    assert float((h.grad @ q_perp).abs().max().item()) < 1e-6
