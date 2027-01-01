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
