"""Projector-free and split-representation multi-view SSL objectives.

All losses in this module are ``[Our formulation]`` complete multi-view objectives
operating directly on backbone or projector views ``(V, B, D)`` without requiring
a separate trainable MLP projection head:

- ``SplitCAMRLoss`` (``split_camr``): Coordinate-split Diff-KB Centroid Angular
  Moment Ratio with either Diff-KB centroid diversity (``diversity="jamr"``) or
  debiased cross-view smooth cosine diversity (``diversity="xview_cos"``).
- ``SplitSoftNSRLoss`` (``split_soft_nsr``): Coordinate-split smooth Soft-Thresholded
  Nuclear Signal Ratio with exact rank-normalized denominator ``min(d_inv, B - 1)``.
- ``DualSpectralCAMRLoss`` (``dual_spectral_camr``): ``d_1``-free, zero-``D×D``
  cross-fitted centroid-span spectral CAMR.
- ``CrossFitReliabilityLoss`` (``xfit_reliability``): ``d_1``-free, zero-``D×D``
  cross-fitted signal-weighted reliability loss (``weighting="sg"`` or ``"rank"``)
  providing a Lean-verified per-mode scalar derivative structure (non-positive
  in ``s_k`` and quadratically vanishing in noise at ``s_k = 0``; full training
  dynamics also depend on the paired Diff-KB diversity term and ``V=3`` fallback).
- ``SplitAICAMRLoss`` (``split_ai_camr``): Coordinate-split (or ``SO(2)`` pair-radii)
  SSR Angular-Interference CCI loss.
- ``KBLMILoss`` (``kb_lmi``), ``KBIFRLoss`` (``kb_ifr``), ``KBERHDLoss`` (``kb_erhd``):
  Unified Diff-KB global-floor spectral objectives (log-mutual-information, information-
  filtered Rayleigh, and effective-rank harmonic divergence).
- ``PowerLawKBLMILoss`` (``pl_lmi``): Power-law generalized-SNR ``KB-LMI`` weighting.
- ``FrozenOrthogonalHeadLoss`` (``frozen_orth``): Frozen Haar-orthonormal subspace wrapper
  (``Y = H @ Q`` in ``float64``) around ``mmse_lw``, ``nested_mmse_lw``, ``kb_lmi``, or ``clpr``.
- ``CLPRLoss`` (``clpr``): Single-ratio Centroid Log-PR Debiased Signal Ratio objective.

Precision policy: runs in ``float64`` with AMP autocast and ``torch.compile``
disabled (following ``SKILL.md`` rules for Cholesky / implicit geometric-median
kernels) and returns a differentiable ``float32`` scalar.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from ._common import autocast_device_type, compiler_disable, validate_views

_HELMERT_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
_ADAPTIVE_FLOOR_SQ_EPS: float = 1e-60


def _tensor_metrics(raw: dict[str, float], device: torch.device) -> dict[str, torch.Tensor]:
    """Convert scalar diagnostic dictionary to 0-D float32 tensors per repo contract."""
    return {k: torch.tensor(float(v), device=device, dtype=torch.float32) for k, v in raw.items()}


def _get_helmert(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (int(n), str(device), dtype)
    cached = _HELMERT_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        q = torch.zeros((n, n - 1), device=device, dtype=dtype)
        for k in range(1, n):
            scale = 1.0 / math.sqrt(float(k * (k + 1)))
            q[:k, k - 1] = scale
            q[k, k - 1] = -float(k) * scale
    _HELMERT_CACHE[key] = q
    return q


def _safe_cholesky(mat: torch.Tensor) -> tuple[torch.Tensor, int]:
    dim = mat.shape[-1]
    eye = torch.eye(dim, device=mat.device, dtype=mat.dtype)
    base = 0.5 * (mat + mat.T)
    diag_scale = float(torch.diagonal(base).abs().mean().detach().item())
    jitter_base = max(diag_scale * 1e-12, 1e-15)
    for retry in range(8):
        jit = 0.0 if retry == 0 else jitter_base * (10.0 ** (retry - 1))
        cand = base if retry == 0 else base + jit * eye
        chol, info = torch.linalg.cholesky_ex(cand)
        if int(info.item()) == 0 and torch.isfinite(chol).all():
            return chol, retry
    ev, vec = torch.linalg.eigh(base)
    ev = ev.clamp_min(max(diag_scale * 1e-9, 1e-12))
    repaired = (vec * ev.unsqueeze(0)) @ vec.T
    repaired = 0.5 * (repaired + repaired.T)
    return torch.linalg.cholesky(repaired), 8


def _exact_view_residuals(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(mu_g [D], c_b [B, D], e_bvd [B, V, D])`` from ``x: (V, B, D)``."""
    x_bv = x.transpose(0, 1)  # (B, V, D)
    mu_g = x_bv.mean(dim=(0, 1))
    x_bar_b = x_bv.mean(dim=1)
    c_b = x_bar_b - mu_g.unsqueeze(0)
    e_bvd = x_bv - x_bar_b.unsqueeze(1)
    return mu_g, c_b, e_bvd


def _interleaved_view_halves(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``(V, B, D)`` into two balanced halves via interleaving ``[0::2]`` and ``[1::2]``.

    Interleaving keeps heterogeneous view prefixes balanced across halves (e.g., for
    2 global + 6 local crops, half A receives 1 global + 3 local and half B receives
    1 global + 3 local; for ``V=3``, half A gets views ``[0, 2]`` and half B gets ``[1]``).
    """
    return x[0::2], x[1::2]


def _smooth_1hom_pair_radii(z: torch.Tensor, c_floor: float = 1e-4) -> torch.Tensor:
    """1-homogeneous smooth ``SO(2)`` pairwise radii on ``z: (V, B, 2K) -> (V, B, K)``."""
    n_views, bsz, d2 = z.shape
    if d2 % 2 != 0:
        raise ValueError(f"Pairwise radii require even feature width, got {d2}")
    pairs = z.to(torch.float64).reshape(n_views, bsz, d2 // 2, 2)
    r_sq = pairs.square().sum(dim=-1)
    rms_sq = r_sq.mean().detach().clamp_min(1e-30)
    eps_sq = (c_floor * c_floor) * rms_sq
    return torch.sqrt(r_sq + eps_sq)


def _solve_weiszfeld_gm_and_scale(
    z_nd: torch.Tensor,
    *,
    max_iter: int = 80,
    tol: float = 1e-9,
    rel_disp_tol: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Weiszfeld geometric median + implicit 1D scale ``s*`` on ``z_nd: (N, D)``."""
    n_pts = z_nd.shape[0]
    with torch.no_grad():
        mu = z_nd.mean(dim=0)
        diffs0 = z_nd - mu.unsqueeze(0)
        d0_sq = diffs0.square().sum(dim=-1)
        rms = float(torch.sqrt(d0_sq.mean().clamp_min(0.0)).item())
        max_abs = float(z_nd.abs().max().item()) if z_nd.numel() > 0 else 0.0
        if rms <= 1e-30 or (rel_disp_tol is not None and rms <= rel_disp_tol * max(max_abs, 1.0)):
            return mu, torch.ones((), device=z_nd.device, dtype=torch.float64), {
                "ok": 0.0,
                "res1": 0.0,
                "nonconv": 0.0,
                "breakdown": 1.0,
            }
        eps_r = 1e-6 * rms
        eps_r_sq = eps_r * eps_r
        m = mu.clone()
        converged = False
        for _ in range(max_iter):
            df = z_nd - m.unsqueeze(0)
            dist = torch.sqrt(df.square().sum(dim=-1) + eps_r_sq)
            inv_d = 1.0 / dist
            m_next = (inv_d.unsqueeze(-1) * z_nd).sum(dim=0) / inv_d.sum().clamp_min(1e-30)
            step = float(torch.linalg.vector_norm(m_next - m).item())
            m = m_next
            if step <= tol * rms:
                converged = True
                break
        df = z_nd - m.unsqueeze(0)
        r_sq = df.square().sum(dim=-1)
        r_med = float(torch.sqrt(r_sq.median().clamp_min(eps_r_sq)).item())
        s = max(r_med, eps_r)
        s_conv = False
        for _ in range(max_iter):
            s_sq = s * s
            w = 1.0 / (s_sq + r_sq)
            f_val = float((s_sq * w).mean().item()) - 0.5
            if abs(f_val) <= tol:
                s_conv = True
                break
            df_ds = 2.0 * s * float((r_sq * w * w).mean().item())
            if df_ds <= 1e-30:
                break
            s_next = s - f_val / df_ds
            if not math.isfinite(s_next) or s_next <= 0.1 * s:
                s_next = 0.5 * s
            elif s_next > 10.0 * s:
                s_next = 2.0 * s
            s = s_next
        s_t = torch.tensor(s, device=z_nd.device, dtype=torch.float64)
        w_f = 1.0 / (s_t * s_t + r_sq)
        res1 = abs(float(((s_t * s_t) * w_f).mean().item()) - 0.5)
        ok = 1.0 if (converged and s_conv and math.isfinite(s) and s > 0.0) else 0.0
        return m, s_t, {
            "ok": ok,
            "res1": res1,
            "nonconv": 0.0 if (converged and s_conv) else 1.0,
            "breakdown": 0.0 if (math.isfinite(s) and s > 0.0 and n_pts >= 2) else 1.0,
        }


def _diff_kb_coords(
    views: torch.Tensor, *, rel_disp_tol: float | None = None, pre_center: bool = False
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable Klein–Beltrami bounded coordinates ``x = (z - m*) / sqrt(s*^2 + ||z - m*||^2)``.

    Uses exact 1-step implicit differentiation for ``s*`` and detached ``m*`` for the
    Weiszfeld geometric median (exact scale invariance and bounded influence).
    When ``pre_center=True``, subtracts the differentiable batch mean before applying the
    detached median transform: this leaves forward values identical while projecting the
    backward pass onto the exact zero-sum (zero DC-drift) subspace.
    """
    n_views, bsz, dim = views.shape
    z64 = views.to(torch.float64)
    if pre_center:
        z64 = z64 - z64.mean(dim=(0, 1), keepdim=True)
    z_nd = z64.reshape(n_views * bsz, dim)
    m_star, s_star, st = _solve_weiszfeld_gm_and_scale(z_nd.detach(), rel_disp_tol=rel_disp_tol)
    if st["breakdown"] > 0.5:
        return z64 * 0.0, st

    # 1-step implicit Newton update on s* so gradients flow smoothly through scale
    df = z_nd - m_star.unsqueeze(0)
    r_sq = df.square().sum(dim=-1)
    s0_sq = s_star * s_star
    w0 = 1.0 / (s0_sq + r_sq)
    num_f = (s0_sq * w0).mean() - 0.5
    den_f = (2.0 * s_star * (r_sq.detach() * w0.detach() * w0.detach()).mean()).clamp_min(1e-30)
    s_diff = (s_star - num_f / den_f).clamp_min(1e-15 * s_star)

    denom = torch.sqrt(s_diff * s_diff + r_sq + 1e-30).unsqueeze(-1)
    x_nd = df / denom
    return x_nd.reshape(n_views, bsz, dim), st


def _ssr_coords(
    views: torch.Tensor, *, rel_disp_tol: float | None = None
) -> tuple[torch.Tensor, float]:
    """Scale-invariant Self-Normalized Spherical-Radial (SSR) coordinates."""
    n_views, bsz, dim = views.shape
    z64 = views.to(torch.float64)
    mu = z64.mean(dim=(0, 1), keepdim=True)
    zc = z64 - mu
    r_sq = zc.square().sum(dim=-1, keepdim=True)
    rms_sq = r_sq.mean()
    max_abs = float(z64.detach().abs().max().item()) if z64.numel() > 0 else 0.0
    rms_val = float(torch.sqrt(rms_sq.detach().clamp_min(0.0)).item())
    if rms_val <= 1e-30 or (rel_disp_tol is not None and rms_val <= rel_disp_tol * max(max_abs, 1.0)):
        return z64 * 0.0, 0.0
    x = zc / torch.sqrt(rms_sq + r_sq + 1e-30)
    return x, 1.0


def _centroid_amr_diversity(x: torch.Tensor) -> torch.Tensor:
    """Bounded Centroid Angular Moment Ratio diversity on ``x: (V, B, D)``."""
    _, bsz, _ = x.shape
    _, c_b_raw, _ = _exact_view_residuals(x)
    sc = float(torch.linalg.vector_norm(c_b_raw.detach().reshape(-1)).item())
    if sc <= 0.0:
        return x.sum() * 0.0 + 1.0
    c_b = c_b_raw / sc
    q = c_b.square().sum(dim=-1)
    s_tot = q.sum()
    if float(s_tot.detach().item()) <= 0.0:
        return x.sum() * 0.0 + 1.0
    delta = 1e-6 * s_tot
    eps_q = 1e-24 * s_tot
    r_b = torch.sqrt(q + eps_q)
    cos_m = ((c_b @ c_b.T) / (r_b.unsqueeze(1) * r_b.unsqueeze(0))).clamp(-1.0, 1.0)
    kappa = cos_m.square() / (2.0 - cos_m)
    off = 1.0 - torch.eye(bsz, device=x.device, dtype=torch.float64)
    gap = (q.unsqueeze(1) * q.unsqueeze(0) * off * (1.0 - kappa)).sum()
    return 1.0 - gap / (s_tot + delta).square()


def _amr_invariance_from_coords(x: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Diff-KB Angular Moment Ratio invariance + angular uniformity on ``x: (V, B, D)``."""
    n_views, bsz, _ = x.shape
    _, c_b_raw, e_bvd_raw = _exact_view_residuals(x)
    sc = float(
        torch.linalg.vector_norm(
            torch.cat([c_b_raw.detach().reshape(-1), e_bvd_raw.detach().reshape(-1)])
        ).item()
    )
    if sc <= 0.0:
        return x.sum() * 0.0 + 1.0, 0.0
    c_b = c_b_raw / sc
    e_bvd = e_bvd_raw / sc
    w_b = c_b.square().sum(dim=-1)
    s0 = w_b.sum()
    w0 = e_bvd.square().sum() / float(n_views)
    e_tot = s0 + w0
    if float(e_tot.detach().item()) <= 0.0 or float(s0.detach().item()) <= 0.0:
        return x.sum() * 0.0 + 1.0, 0.0
    delta = 1e-8 * e_tot
    eps_q = 1e-24 * s0
    r_b = torch.sqrt(w_b + eps_q)
    cos_m = ((c_b @ c_b.T) / (r_b.unsqueeze(1) * r_b.unsqueeze(0))).clamp(-1.0, 1.0)
    kappa = cos_m.square() / (2.0 - cos_m)
    off = 1.0 - torch.eye(bsz, device=x.device, dtype=torch.float64)
    num = ((w_b.unsqueeze(1) * w_b.unsqueeze(0)) * (1.0 - kappa) * off).sum()
    loss = 1.0 - num / ((s0 + delta) * e_tot)
    return loss, float((s0 / (e_tot + 1e-30)).detach().item())


def _xview_cos_diversity(x: torch.Tensor) -> torch.Tensor:
    """Debiased cross-view smooth cosine diversity via ``B × B`` Grams (zero ``D × D``).

    Splits views via interleaving ``A = x[0::2]``, ``B = x[1::2]`` so global/local view
    mixtures remain balanced across halves. In exact arithmetic,
    ``0 <= 1 - tr(C_AB) / sqrt(r * ||C_AB||_F^2) <= 2`` with ``r = min(D, B - 1)``.
    """
    _, bsz, dim = x.shape
    xa, xb = _interleaved_view_halves(x)
    ca = xa.mean(dim=0)
    ca = ca - ca.mean(dim=0, keepdim=True)
    cb = xb.mean(dim=0)
    cb = cb - cb.mean(dim=0, keepdim=True)
    r = float(min(dim, bsz - 1))
    tr_ab = (ca * cb).sum() / float(bsz)
    ga = ca @ ca.T
    gb = cb @ cb.T
    frob_sq = (ga * gb).sum() / float(bsz * bsz)
    e_scale = (ca.square().sum() + cb.square().sum()).detach() / float(2 * bsz)
    eps = 1e-12 * e_scale.square().clamp_min(1e-24)
    return 1.0 - tr_ab / torch.sqrt(r * frob_sq.clamp_min(0.0) + eps)


def _block_telemetry(views: torch.Tensor, d_inv: int) -> dict[str, float]:
    """Compute exact split-aware ``h1 / h2`` energy, DC-share, and within-view diagnostics."""
    n_views, bsz, dim = views.shape
    with torch.no_grad():
        z32 = views.detach().float()
        if 0 < d_inv < dim:
            h1 = z32[..., :d_inv]
            h2 = z32[..., d_inv:]
            h1_c = h1 - h1.mean(dim=(0, 1), keepdim=True)
            h2_c = h2 - h2.mean(dim=(0, 1), keepdim=True)
            e1 = float(h1_c.square().sum().item())
            e2 = float(h2_c.square().sum().item())
            etot = max(e1 + e2, 1e-30)
            w1 = float((h1 - h1.mean(dim=0, keepdim=True)).square().sum().item())
            w2 = float((h2 - h2.mean(dim=0, keepdim=True)).square().sum().item())
            h1_dc = float(h1.mean(dim=(0, 1)).square().sum().item()) * float(n_views * bsz)
            h1_raw = max(float(h1.square().sum().item()), 1e-30)
            w2_frac = w2 / max(e2, 1e-30)
            h2_persist = 1.0 - w2_frac * float(n_views) / float(n_views - 1)
            return {
                "d_inv": float(d_inv),
                "h1_energy_frac": e1 / etot,
                "h2_energy_frac": e2 / etot,
                "h1_dc_share": h1_dc / h1_raw,
                "h1_within_frac": w1 / max(e1, 1e-30),
                "h2_within_frac": w2_frac,
                "h2_persistent_share": h2_persist,
            }
        zc = z32 - z32.mean(dim=(0, 1), keepdim=True)
        etot = max(float(zc.square().sum().item()), 1e-30)
        wtot = float((z32 - z32.mean(dim=0, keepdim=True)).square().sum().item())
        dc = float(z32.mean(dim=(0, 1)).square().sum().item()) * float(n_views * bsz)
        raw = max(float(z32.square().sum().item()), 1e-30)
        w_frac = wtot / etot
        return {
            "d_inv": float(dim),
            "h1_energy_frac": 1.0,
            "h2_energy_frac": 0.0,
            "h1_dc_share": dc / raw,
            "h1_within_frac": w_frac,
            "h2_within_frac": w_frac,
            "h2_persistent_share": 1.0 - w_frac * float(n_views) / float(n_views - 1),
        }


def _resolve_d_inv(dim: int, split_ratio: float) -> int:
    if not (0.0 < split_ratio <= 1.0):
        raise ValueError(f"split_ratio must be in (0, 1], got {split_ratio}")
    if split_ratio >= 1.0:
        return dim
    d_inv = int(round(dim * split_ratio))
    return max(2, min(dim - 1, d_inv))


class SplitCAMRLoss(nn.Module):
    """[Our formulation] Projector-free coordinate-split Diff-KB Centroid Angular Moment Ratio.

    Applies scale-invariant Diff-KB Angular Moment Ratio invariance on ``views[..., :d_inv]``
    and full-vector diversity on ``views`` (either Diff-KB Centroid AMR ``diversity="jamr"``
    or debiased cross-view smooth cosine ``diversity="xview_cos"``). Setting
    ``split_ratio=1.0`` disables the free nuisance buffer (unsplit control).
    """

    def __init__(self, *, split_ratio: float = 0.5, diversity: str = "jamr") -> None:
        super().__init__()
        if not (0.0 < float(split_ratio) <= 1.0):
            raise ValueError(f"split_ratio must be in (0, 1], got {split_ratio}")
        div_key = str(diversity).strip().lower()
        if div_key not in ("jamr", "xview_cos"):
            raise ValueError(f"diversity must be 'jamr' or 'xview_cos', got {diversity!r}")
        self.split_ratio = float(split_ratio)
        self.diversity = div_key

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, _, dim = validate_views(views, min_dim=4)
        d_inv = _resolve_d_inv(dim, self.split_ratio)
        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            x64 = views.to(torch.float64)
            nonconv = 0.0
            breakdown = 0.0
            if d_inv == dim:
                xf, st_inv = _diff_kb_coords(x64)
                nonconv += st_inv["nonconv"]
                breakdown += st_inv["breakdown"]
                l_inv, _ = _amr_invariance_from_coords(xf)
                l_div = _centroid_amr_diversity(xf) if self.diversity == "jamr" else _xview_cos_diversity(x64)
            else:
                xh, st_inv = _diff_kb_coords(x64[..., :d_inv])
                nonconv += st_inv["nonconv"]
                breakdown += st_inv["breakdown"]
                l_inv, _ = _amr_invariance_from_coords(xh)
                if self.diversity == "jamr":
                    xf, st_div = _diff_kb_coords(x64)
                    nonconv += st_div["nonconv"]
                    breakdown += st_div["breakdown"]
                    l_div = _centroid_amr_diversity(xf)
                else:
                    l_div = _xview_cos_diversity(x64)
            loss = (0.5 * (l_inv + l_div)).to(dtype=torch.float32)

        if not return_metrics:
            return loss
        metrics = _block_telemetry(views, d_inv)
        metrics.update(
            {
                "l_inv": float(l_inv.detach().item()),
                "l_div": float(l_div.detach().item()),
                "nonconverged_flag": 1.0 if nonconv > 0.0 else 0.0,
                "breakdown_flag": 1.0 if breakdown > 0.0 else 0.0,
            }
        )
        return loss, _tensor_metrics(metrics, views.device)


class SplitSoftNSRLoss(nn.Module):
    """[Our formulation] Coordinate-split C^1-smooth Soft-Thresholded Nuclear Signal Ratio.

    Applies Diff-KB coordinates + Soft-NSR invariance on ``views[..., :d_inv]`` with
    Lean-verified rank-normalized denominator ``min(d_inv, B - 1)`` (eliminating dead
    eigenvalue dilution when ``d_inv > B - 1``) paired with full-vector Diff-KB CAMR
    diversity.
    """

    def __init__(self, *, split_ratio: float = 0.5, rank_normalize: bool = True) -> None:
        super().__init__()
        if not (0.0 < float(split_ratio) <= 1.0):
            raise ValueError(f"split_ratio must be in (0, 1], got {split_ratio}")
        self.split_ratio = float(split_ratio)
        self.rank_normalize = bool(rank_normalize)

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        n_views, bsz, dim = validate_views(views, min_dim=4)
        d_inv = _resolve_d_inv(dim, self.split_ratio)
        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            x64 = views.to(torch.float64)
            xh, st_inv = _diff_kb_coords(x64[..., :d_inv])
            _, c_b, e_bvd = _exact_view_residuals(xh)
            s_tot = c_b.square().sum() / float(bsz)
            w_tot = e_bvd.square().sum() / float(bsz * n_views)
            t_tot = s_tot + w_tot
            if float(t_tot.detach().item()) <= 0.0:
                l_inv = xh.sum() * 0.0 + 1.0
                n_active = 0.0
            else:
                sc = torch.sqrt(t_tot)
                c_u = c_b / (sc * math.sqrt(float(bsz)))
                w_u = w_tot / t_tot
                t_u = s_tot / t_tot + w_u
                gram = (c_u @ c_u.T) if (bsz <= d_inv) else (c_u.T @ c_u)
                evals = torch.linalg.eigvalsh(0.5 * (gram + gram.T)).clamp_min(0.0)
                m_rank = min(d_inv, bsz - 1)
                lam_rank = w_u / (float(m_rank) * float(n_views - 1)) + 1e-12
                exc = (evals - lam_rank).clamp_min(0.0)
                g_vals = exc.square() / torch.pow(evals + 1e-18, 1.5)
                denom_m = float(m_rank) if self.rank_normalize else float(d_inv)
                l_inv = 1.0 - g_vals.sum() / torch.sqrt(denom_m * t_u + 1e-24)
                n_active = float((evals.detach() > float(lam_rank.detach().item())).sum().item())

            xf, st_div = _diff_kb_coords(x64)
            l_div = _centroid_amr_diversity(xf)
            loss = (0.5 * (l_inv + l_div)).to(dtype=torch.float32)

        if not return_metrics:
            return loss
        metrics = _block_telemetry(views, d_inv)
        metrics.update(
            {
                "l_inv": float(l_inv.detach().item()),
                "l_div": float(l_div.detach().item()),
                "inv_n_active": n_active,
                "nonconverged_flag": 1.0 if (st_inv["nonconv"] + st_div["nonconv"]) > 0.0 else 0.0,
                "breakdown_flag": 1.0 if (st_inv["breakdown"] + st_div["breakdown"]) > 0.0 else 0.0,
            }
        )
        return loss, _tensor_metrics(metrics, views.device)


class DualSpectralCAMRLoss(nn.Module):
    """[Our formulation] ``d_1``-free, zero-``D×D`` cross-fitted dual spectral CAMR.

    Eliminates any fixed coordinate split ``d_1``: constructs an orthonormal basis ``Q_A``
    of view-half ``A`` centroids via the ``B × B`` Gram matrix, estimates debiased
    persistent signal ``A_xfit = 0.5 * Q_A^T (C_AB + C_BA) Q_A`` against independent
    view-half ``B`` (symmetrized ``A <-> B``), gates modes softly into ``[0, 1]``, applies
    Diff-KB CAMR invariance to the projected subspace, and retains full-vector Diff-KB
    CAMR diversity (leaving the orthogonal complement free as a nuisance bypass).
    """

    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    @torch.no_grad()
    def _xfit_projection(xa: torch.Tensor, xb: torch.Tensor) -> tuple[torch.Tensor | None, float]:
        bsz = xa.shape[1]
        ca = xa.mean(dim=0)
        ca = ca - ca.mean(dim=0, keepdim=True)
        cb = xb.mean(dim=0)
        cb = cb - cb.mean(dim=0, keepdim=True)
        fa = ca / math.sqrt(float(bsz))
        ga = fa @ fa.T
        ga = 0.5 * (ga + ga.T)
        ev, vec = torch.linalg.eigh(ga)
        max_ev = float(ev.max().item())
        if max_ev <= 1e-24:
            return None, 0.0
        keep = ev > (1e-10 * max_ev)
        if not bool(keep.any()):
            return None, 0.0
        q_a = (fa.T @ vec[:, keep]) * ev[keep].rsqrt().unsqueeze(0)  # (D, r)
        ca_q = ca @ q_a
        cb_q = cb @ q_a
        c_ab_q = (ca_q.T @ cb_q) / float(bsz)
        a_xfit = 0.5 * (c_ab_q + c_ab_q.T)
        lam, u_mat = torch.linalg.eigh(a_xfit)
        xb_q = torch.einsum("vbd,dr->vbr", xb, q_a)
        xb_qc = xb_q - xb_q.mean(dim=(0, 1), keepdim=True)
        xb_u = xb_qc @ u_mat
        t_b_diag = xb_u.square().mean(dim=(0, 1))
        g_gate = torch.where(
            t_b_diag > 1e-24,
            (lam.clamp_min(0.0) / t_b_diag.clamp_min(1e-24)).clamp(0.0, 1.0),
            torch.zeros_like(lam),
        )
        n_eff = float(g_gate.sum().item())
        if n_eff <= 1e-8:
            return None, 0.0
        proj = (q_a @ u_mat) * torch.sqrt(g_gate).unsqueeze(0)
        return proj, n_eff

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, _, dim = validate_views(views, min_dim=4)
        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            x64 = views.to(torch.float64)
            xa, xb = _interleaved_view_halves(x64)
            p_ab, n_ab = self._xfit_projection(xa.detach(), xb.detach())
            p_ba, n_ba = self._xfit_projection(xb.detach(), xa.detach())

            xf, st_div = _diff_kb_coords(x64)
            l_div = _centroid_amr_diversity(xf)
            nonconv = st_div["nonconv"]
            breakdown = st_div["breakdown"]

            def _inv_proj(proj: torch.Tensor | None) -> torch.Tensor:
                nonlocal nonconv, breakdown
                if proj is None:
                    li, _ = _amr_invariance_from_coords(xf)
                    return li
                xp = torch.einsum("vbd,dr->vbr", x64, proj)
                xk, st_i = _diff_kb_coords(xp)
                nonconv += st_i["nonconv"]
                breakdown += st_i["breakdown"]
                li, _ = _amr_invariance_from_coords(xk)
                return li

            l_inv = 0.5 * (_inv_proj(p_ab) + _inv_proj(p_ba))
            loss = (0.5 * (l_inv + l_div)).to(dtype=torch.float32)

        if not return_metrics:
            return loss
        metrics = _block_telemetry(views, dim)
        metrics.update(
            {
                "l_inv": float(l_inv.detach().item()),
                "l_div": float(l_div.detach().item()),
                "d_eff": 0.5 * (n_ab + n_ba),
                "nonconverged_flag": 1.0 if nonconv > 0.0 else 0.0,
                "breakdown_flag": 1.0 if breakdown > 0.0 else 0.0,
            }
        )
        return loss, _tensor_metrics(metrics, views.device)


class CrossFitReliabilityLoss(nn.Module):
    """[Our formulation] ``d_1``-free, zero-``D×D`` cross-fitted mode reliability loss.

    Computes an orthonormal basis ``U_A`` from view-half ``A`` centroids via the ``B × B``
    Gram matrix, measures cross-view persistent signal ``s_k = (u_k^T C_AB u_k)_+`` and
    within-view noise ``omega_k``, and optimizes either:
      - ``weighting="sg"``: ``sum sg(s_k / sum s) * (1 - r_k)``, or
      - ``weighting="rank"``: ``1 - (1 / min(D, B - 1)) * sum r_k^2``,
    where ``r_k = s_k / (s_k + omega_k + eps)``. Both variants are Lean-verified to have
    non-positive derivative in ``s_k`` (eliminating winner-take-all spectral collapse)
    and exact zero noise derivative at ``s_k = 0`` (automatic nuisance bypass without ``d_1``),
    paired with full-vector Diff-KB CAMR diversity.
    """

    def __init__(self, *, weighting: str = "sg") -> None:
        super().__init__()
        key = str(weighting).strip().lower()
        if key not in ("sg", "rank"):
            raise ValueError(f"weighting must be 'sg' or 'rank', got {weighting!r}")
        self.weighting = key

    def _one_way(self, xa: torch.Tensor, xb: torch.Tensor, x_all: torch.Tensor) -> tuple[torch.Tensor, float]:
        n_all, bsz, dim = x_all.shape
        vb = xb.shape[0]
        ca = xa.mean(dim=0)
        ca = ca - ca.mean(dim=0, keepdim=True)
        cb = xb.mean(dim=0)
        cb = cb - cb.mean(dim=0, keepdim=True)

        u_a: torch.Tensor | None = None
        with torch.no_grad():
            fa = ca.detach() / math.sqrt(float(bsz))
            ga = fa @ fa.T
            ga = 0.5 * (ga + ga.T)
            ev, vec = torch.linalg.eigh(ga)
            max_ev = float(ev.max().item())
            if max_ev > 1e-24:
                keep = ev > (1e-10 * max_ev)
                if bool(keep.any()):
                    u_a = (fa.T @ vec[:, keep]) * ev[keep].rsqrt().unsqueeze(0)
        if u_a is None:
            return x_all.sum() * 0.0 + 1.0, 0.0

        ca_u = ca @ u_a
        cb_u = cb @ u_a
        s_raw = (ca_u * cb_u).sum(dim=0) / float(bsz)
        s_k = s_raw.clamp_min(0.0)

        # Use strictly independent half B for within-view noise when V_B >= 2;
        # fall back to all views when V_B == 1 (e.g. V == 2 or V == 3).
        if vb >= 2:
            xb_u = torch.einsum("vbd,dr->vbr", xb, u_a)
            eb_u = xb_u - xb_u.mean(dim=0, keepdim=True)
            omega_k = eb_u.square().sum(dim=(0, 1)) / float(bsz * (vb - 1))
        else:
            x_u = torch.einsum("vbd,dr->vbr", x_all, u_a)
            e_u = x_u - x_u.mean(dim=0, keepdim=True)
            omega_k = e_u.square().sum(dim=(0, 1)) / float(bsz * (n_all - 1))

        e_ref = (ca_u.square().sum() + cb_u.square().sum()).detach() / float(2 * bsz)
        eps = 1e-12 * e_ref.clamp_min(1e-24)
        r_k = s_k / (s_k + omega_k + eps)
        d_eff = float(r_k.detach().square().sum().item())

        s_tot = s_k.sum()
        if float(s_tot.detach().item()) <= 1e-24:
            return 1.0 - s_raw.sum() / (e_ref + 1e-12), 0.0
        if self.weighting == "sg":
            p_sg = (s_k / (s_tot + eps)).detach()
            return (p_sg * (1.0 - r_k)).sum(), d_eff
        m = float(min(dim, bsz - 1))
        return 1.0 - r_k.square().sum() / m, d_eff

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, _, dim = validate_views(views, min_dim=4)
        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            x64 = views.to(torch.float64)
            xa, xb = _interleaved_view_halves(x64)
            la, da = self._one_way(xa, xb, x64)
            lb, db = self._one_way(xb, xa, x64)
            l_inv = 0.5 * (la + lb)
            xf, st_div = _diff_kb_coords(x64)
            l_div = _centroid_amr_diversity(xf)
            loss = (0.5 * (l_inv + l_div)).to(dtype=torch.float32)

        if not return_metrics:
            return loss
        metrics = _block_telemetry(views, dim)
        metrics.update(
            {
                "l_inv": float(l_inv.detach().item()),
                "l_div": float(l_div.detach().item()),
                "d_eff": 0.5 * (da + db),
                "nonconverged_flag": 1.0 if st_div["nonconv"] > 0.0 else 0.0,
                "breakdown_flag": 1.0 if st_div["breakdown"] > 0.0 else 0.0,
            }
        )
        return loss, _tensor_metrics(metrics, views.device)


class SplitAICAMRLoss(nn.Module):
    """[Our formulation] Coordinate-split (or ``SO(2)`` pair-radii) SSR Angular-Interference CCI.

    Uses exact dual zero-``D×D`` Cholesky when ``B * V < d_eff`` and exact rank-normalized
    denominator ``min(d_eff, B - 1)`` (when ``rank_normalize=True``) paired with full-vector
    Diff-KB CAMR diversity.
    """

    def __init__(
        self,
        *,
        split_ratio: float = 0.25,
        pair_radii: bool = False,
        rank_normalize: bool = True,
    ) -> None:
        super().__init__()
        if not (0.0 < float(split_ratio) <= 1.0):
            raise ValueError(f"split_ratio must be in (0, 1], got {split_ratio}")
        self.split_ratio = float(split_ratio)
        self.pair_radii = bool(pair_radii)
        self.rank_normalize = bool(rank_normalize)

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        n_views, bsz, dim = validate_views(views, min_dim=4)
        d_inv = _resolve_d_inv(dim, self.split_ratio)
        if self.pair_radii and d_inv % 2 != 0:
            d_inv = max(2, d_inv - 1)
        orig_dtype = views.dtype
        rel_tol = 1e-2 if (self.pair_radii and orig_dtype == torch.bfloat16) else (
            1e-5 if (self.pair_radii and orig_dtype == torch.float32) else None
        )

        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            x64 = views.to(torch.float64)
            sub = _smooth_1hom_pair_radii(x64[..., :d_inv]) if self.pair_radii else x64[..., :d_inv]
            d_eff = sub.shape[-1]
            x_ssr, ssr_ok = _ssr_coords(sub, rel_disp_tol=rel_tol)
            _, c_b, e_bvd = _exact_view_residuals(x_ssr)
            t_b = e_bvd.square().sum(dim=(1, 2)) / float(n_views)
            mu_w = t_b.sum() / float(bsz * d_eff)
            gram_b = torch.bmm(e_bvd, e_bvd.transpose(1, 2))
            mean_ub2 = (gram_b * gram_b).sum(dim=(1, 2)).mean() / float(n_views * n_views)
            h_ad = torch.sqrt(mean_ub2 / float(bsz * d_eff) + _ADAPTIVE_FLOOR_SQ_EPS)

            w_b = c_b.square().sum(dim=-1)
            s0 = w_b.sum()
            if float(s0.detach().item()) <= 1e-60 or ssr_ok < 0.5:
                l_inv = (s0 + mu_w) * 0.0 + 1.0
            else:
                p_b = w_b / s0
                nz_w = w_b > 1e-30
                safe_w = torch.where(nz_w, w_b, torch.ones_like(w_b))
                norms = torch.sqrt(safe_w) * nz_w.to(dtype=w_b.dtype)
                safe_n = torch.where(nz_w, norms, torch.ones_like(norms))
                u_b = torch.where(nz_w.unsqueeze(-1), c_b / safe_n.unsqueeze(-1), c_b * 0.0)
                cm = (u_b @ u_b.T).clamp(-1.0, 1.0)
                k_ang = cm.square() / (2.0 - cm)
                nz_p = p_b > 0.0
                sp = torch.sqrt(torch.where(nz_p, p_b, torch.ones_like(p_b))) * nz_p.to(dtype=p_b.dtype)
                g_ang = (sp.unsqueeze(1) * sp.unsqueeze(0)) * k_ang
                f0 = c_b / math.sqrt(float(bsz))

                if bsz * n_views >= d_eff:
                    w_m = torch.einsum("bvd,bve->de", e_bvd, e_bvd) / float(bsz * n_views)
                    w_m = 0.5 * (w_m + w_m.T)
                    s_m = 0.5 * (f0.T @ f0 + (f0.T @ f0).T)
                    h_m = 0.5 * (f0.T @ g_ang @ f0 + (f0.T @ g_ang @ f0).T)
                    a_star = w_m + h_ad * torch.eye(d_eff, device=x64.device, dtype=torch.float64) + h_m
                    l_t, _ = _safe_cholesky(a_star + s_m)
                    l_r, _ = _safe_cholesky(a_star + s_m / float(bsz))
                    diff = 2.0 * (torch.log(torch.diagonal(l_t)).sum() - torch.log(torch.diagonal(l_r)).sum())
                else:
                    q_v = _get_helmert(n_views, device=x64.device, dtype=torch.float64)
                    m_w = bsz * (n_views - 1)
                    e_rows = torch.einsum("vk,bvd->bkd", q_v, e_bvd).reshape(m_w, d_eff) / math.sqrt(
                        float(bsz * n_views)
                    )
                    pe = e_rows @ e_rows.T + h_ad * torch.eye(m_w, device=x64.device, dtype=torch.float64)
                    l_e, _ = _safe_cholesky(pe)
                    j_e = torch.cholesky_solve(e_rows @ f0.T, l_e)
                    n_f = f0 - j_e.T @ e_rows
                    p_mat = (n_f @ n_f.T) / h_ad + j_e.T @ j_e
                    p_mat = 0.5 * (p_mat + p_mat.T)
                    eye_b = torch.eye(bsz, device=x64.device, dtype=torch.float64)
                    r_1, _ = _safe_cholesky(g_ang + eye_b)
                    r_b, _ = _safe_cholesky(g_ang + eye_b / float(bsz))
                    l_1, _ = _safe_cholesky(eye_b + r_1.T @ p_mat @ r_1)
                    l_b, _ = _safe_cholesky(eye_b + r_b.T @ p_mat @ r_b)
                    diff = 2.0 * (torch.log(torch.diagonal(l_1)).sum() - torch.log(torch.diagonal(l_b)).sum())

                denom_d = float(min(d_eff, bsz - 1)) if self.rank_normalize else float(d_eff)
                l_inv = 1.0 - diff / (denom_d * math.log(float(bsz)))

            xf, st_div = _diff_kb_coords(x64)
            l_div = _centroid_amr_diversity(xf)
            loss = (0.5 * (l_inv + l_div)).to(dtype=torch.float32)

        if not return_metrics:
            return loss
        metrics = _block_telemetry(views, d_inv)
        metrics.update(
            {
                "l_inv": float(l_inv.detach().item()),
                "l_div": float(l_div.detach().item()),
                "inv_ssr_ok": ssr_ok,
                "nonconverged_flag": 1.0 if st_div["nonconv"] > 0.0 else 0.0,
                "breakdown_flag": 1.0 if (st_div["breakdown"] > 0.0 or ssr_ok < 0.5) else 0.0,
            }
        )
        return loss, _tensor_metrics(metrics, views.device)


class KBLMILoss(nn.Module):
    """[Our formulation] Diff-KB Log-Det Mutual Information (parameter-free, ``d_1``-free).

    Maps views ``(V, B, D)`` into outlier-bounded, scale/shift-invariant Diff-KB
    coordinates ``X`` obeying the exact Weiszfeld conservation law ``mean(||X||^2) = 1/2``
    (Lean-verified: ``diffkb_trace_budget``), setting the parameter-free macroscopic ridge
    ``nu = 1 / (2 * m)`` with ``m = min(D, B - 1)``. Computes the exact rate-reduction
    mutual information:

        ``L = 1 - (logdet(I + T / nu) - logdet(I + W / nu)) / (m * log 2)``

    via automatic primal (``D <= V * B``) or exact Sylvester dual (``V * B < D``, zero
    ``D×D`` allocation, Lean-verified: ``kb_lmi_sylvester_dual``). Exact for all ``V >= 2``
    with uniform noise-derivative bound ``<= 2 / log 2`` (zero ``1/s_k`` blowup) and exact
    population nuisance bypass at ``s_k = 0``.
    """

    def __init__(
        self,
        *,
        solver: str = "auto",
        pre_center: bool = False,
        max_modes: int | None = None,
        subspace_mode: str = "top_k",
        ridge_modes: int | None = None,
        norm_modes: int | None = None,
        basis_seed: int | None = None,
        n_global_views: int | None = None,
        global_weight: float = 1.0,
    ) -> None:
        super().__init__()
        key = str(solver).strip().lower()
        if key not in ("auto", "primal", "dual"):
            raise ValueError(f"solver must be 'auto', 'primal', or 'dual', got {solver!r}")
        sub_key = str(subspace_mode).strip().lower()
        if sub_key not in ("top_k", "fixed_rand_orth", "batch_rand_orth"):
            raise ValueError(
                f"subspace_mode must be 'top_k', 'fixed_rand_orth', or 'batch_rand_orth', got {subspace_mode!r}"
            )
        if max_modes is not None and int(max_modes) < 1:
            raise ValueError(f"max_modes must be >= 1 or None, got {max_modes}")
        if ridge_modes is not None and int(ridge_modes) < 1:
            raise ValueError(f"ridge_modes must be >= 1 or None, got {ridge_modes}")
        if norm_modes is not None and int(norm_modes) < 1:
            raise ValueError(f"norm_modes must be >= 1 or None, got {norm_modes}")
        if n_global_views is not None and int(n_global_views) < 1:
            raise ValueError(f"n_global_views must be >= 1 or None, got {n_global_views}")
        if float(global_weight) <= 0.0:
            raise ValueError(f"global_weight must be > 0, got {global_weight}")
        self.solver = key
        self.pre_center = bool(pre_center)
        self.max_modes = None if max_modes is None else int(max_modes)
        self.subspace_mode = sub_key
        self.ridge_modes = None if ridge_modes is None else int(ridge_modes)
        self.norm_modes = None if norm_modes is None else int(norm_modes)
        self.basis_seed = None if basis_seed is None else int(basis_seed)
        self.n_global_views = None if n_global_views is None else int(n_global_views)
        self.global_weight = float(global_weight)
        self._fixed_orth_cache: dict[tuple[int, int, str], torch.Tensor] = {}

    @staticmethod
    def _sample_haar_orth(
        dim: int, k: int, *, device: torch.device, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Sample a Haar-uniform orthonormal ``(dim, k)`` matrix in float64 via sign-fixed QR."""
        g = torch.randn((dim, k), device=device, dtype=torch.float64, generator=generator)
        q, r = torch.linalg.qr(g, mode="reduced")
        diag = torch.diagonal(r)
        signs = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
        return q * signs.unsqueeze(0)

    def _get_fixed_rand_orth(self, dim: int, k: int, *, device: torch.device) -> torch.Tensor:
        key = (int(dim), int(k), str(device))
        cached = self._fixed_orth_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            seed_val = (
                12345 + 997 * int(dim) + int(k)
                if self.basis_seed is None
                else int(self.basis_seed) * 1000003 + 997 * int(dim) + int(k)
            )
            gen = torch.Generator(device="cpu").manual_seed(seed_val)
            q = self._sample_haar_orth(dim, k, device=torch.device("cpu"), generator=gen).to(device)
        self._fixed_orth_cache[key] = q
        return q

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        n_views, bsz, dim = validate_views(views, min_dim=4)
        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            x64 = views.to(torch.float64)
            x_kb, st = _diff_kb_coords(x64, pre_center=self.pre_center)
            m_full = min(dim, bsz - 1)
            k_int = m_full if self.max_modes is None else min(self.max_modes, m_full)
            r_int = k_int if self.ridge_modes is None else min(self.ridge_modes, m_full)
            n_int = k_int if self.norm_modes is None else min(self.norm_modes, m_full)
            k_eff = float(k_int)
            nu = 1.0 / (2.0 * float(r_int))
            used_dual = 0.0
            if st["breakdown"] > 0.5:
                loss64 = x_kb.sum() * 0.0 + 1.0
                subspace_energy_frac = 0.0
            else:
                use_weighted = (
                    self.n_global_views is not None
                    and self.n_global_views < n_views
                    and abs(self.global_weight - 1.0) > 1e-12
                )
                if use_weighted:
                    n_g = self.n_global_views
                    assert n_g is not None
                    n_l = n_views - n_g
                    w_raw = torch.ones(n_views, device=x_kb.device, dtype=torch.float64)
                    w_raw[:n_g] = self.global_weight
                    a_v = w_raw / w_raw.sum()
                    sqrt_a = torch.sqrt(a_v).view(n_views, 1, 1)
                    x_bar_b = torch.einsum("v,vbd->bd", a_v, x_kb)
                    mu_a = x_bar_b.mean(dim=0)
                    z_mat = (
                        (x_kb - mu_a.view(1, 1, dim)) * sqrt_a
                    ).reshape(n_views * bsz, dim) / math.sqrt(float(bsz))
                    if n_g >= 2 and n_l >= 2:
                        # Exact heteroscedastic within-group noise + between-group mean discrepancy
                        # so W never omits (x_bar_g - x_bar_l) and never rewards group separation.
                        w_g_tot = float(a_v[:n_g].sum().item())
                        w_l_tot = float(a_v[n_g:].sum().item())
                        qg = _get_helmert(n_g, device=x_kb.device, dtype=torch.float64)
                        ql = _get_helmert(n_l, device=x_kb.device, dtype=torch.float64)
                        xg_bv = x_kb[:n_g].transpose(0, 1)
                        xl_bv = x_kb[n_g:].transpose(0, 1)
                        xbar_g = xg_bv.mean(dim=1)
                        xbar_l = xl_bv.mean(dim=1)
                        eg_bvd = xg_bv - xbar_g.unsqueeze(1)
                        el_bvd = xl_bv - xbar_l.unsqueeze(1)
                        eg_rot = torch.einsum("vk,bvd->bkd", qg, eg_bvd).reshape(
                            bsz * (n_g - 1), dim
                        ) * math.sqrt(w_g_tot * (1.0 - w_l_tot / float(n_g)) / float(bsz * (n_g - 1)))
                        el_rot = torch.einsum("vk,bvd->bkd", ql, el_bvd).reshape(
                            bsz * (n_l - 1), dim
                        ) * math.sqrt(w_l_tot * (1.0 - w_g_tot / float(n_l)) / float(bsz * (n_l - 1)))
                        between_gl = (xbar_g - xbar_l) * math.sqrt(
                            (w_g_tot * w_l_tot) / float(bsz)
                        )
                        e_rot = torch.cat([eg_rot, el_rot, between_gl], dim=0)
                    else:
                        bessel = float((1.0 - (a_v * a_v).sum()).clamp_min(1e-12).item())
                        e_rot = (
                            (x_kb - x_bar_b.unsqueeze(0)) * sqrt_a
                        ).reshape(n_views * bsz, dim) / math.sqrt(float(bsz) * bessel)
                else:
                    _, _, e_bvd = _exact_view_residuals(x_kb)
                    zc = x_kb - x_kb.mean(dim=(0, 1), keepdim=True)
                    z_mat = zc.reshape(n_views * bsz, dim) / math.sqrt(float(n_views * bsz))
                    q_v = _get_helmert(n_views, device=x_kb.device, dtype=torch.float64)
                    e_rot = torch.einsum("vk,bvd->bkd", q_v, e_bvd).reshape(
                        bsz * (n_views - 1), dim
                    ) / math.sqrt(float(bsz * (n_views - 1)))

                use_dual = (
                    (n_views * bsz < dim) if self.solver == "auto" else (self.solver == "dual")
                )
                subspace_energy_frac = 1.0
                if self.max_modes is not None and k_int < m_full:
                    # Symmetric k-dim subspace projection: project BOTH T and W onto U_k.
                    with torch.no_grad():
                        if self.subspace_mode == "fixed_rand_orth":
                            u_k = self._get_fixed_rand_orth(dim, k_int, device=x_kb.device)
                        elif self.subspace_mode == "batch_rand_orth":
                            u_k = self._sample_haar_orth(dim, k_int, device=x_kb.device)
                        else:
                            z_det = z_mat.detach()
                            if use_dual:
                                used_dual = 1.0
                                g_det = z_det @ z_det.T
                                g_det = 0.5 * (g_det + g_det.T)
                                ev_d, vec_d = torch.linalg.eigh(g_det)
                                top_ev = ev_d[-k_int:].clamp_min(1e-24)
                                u_k = (z_det.T @ vec_d[:, -k_int:]) * top_ev.rsqrt().unsqueeze(0)
                            else:
                                t_det = z_det.T @ z_det
                                t_det = 0.5 * (t_det + t_det.T)
                                _, vec_d = torch.linalg.eigh(t_det)
                                u_k = vec_d[:, -k_int:]
                    z_proj = z_mat @ u_k  # (VB, k)
                    e_proj = e_rot @ u_k  # (M_w, k)
                    subspace_energy_frac = float(
                        (
                            z_proj.detach().square().sum()
                            / z_mat.detach().square().sum().clamp_min(1e-30)
                        ).item()
                    )
                    eye_k = torch.eye(k_int, device=x_kb.device, dtype=torch.float64)
                    g_tot = (z_proj.T @ z_proj) / nu + eye_k
                    g_w = (e_proj.T @ e_proj) / nu + eye_k
                elif use_dual:
                    used_dual = 1.0
                    g_tot = (z_mat @ z_mat.T) / nu + torch.eye(
                        z_mat.shape[0], device=x_kb.device, dtype=torch.float64
                    )
                    g_w = (e_rot @ e_rot.T) / nu + torch.eye(
                        e_rot.shape[0], device=x_kb.device, dtype=torch.float64
                    )
                else:
                    eye_d = torch.eye(dim, device=x_kb.device, dtype=torch.float64)
                    g_tot = (z_mat.T @ z_mat) / nu + eye_d
                    g_w = (e_rot.T @ e_rot) / nu + eye_d

                l_tot, _ = _safe_cholesky(g_tot)
                l_w, _ = _safe_cholesky(g_w)
                logdet_tot = 2.0 * torch.log(torch.diagonal(l_tot)).sum()
                logdet_w = 2.0 * torch.log(torch.diagonal(l_w)).sum()
                loss64 = 1.0 - (logdet_tot - logdet_w) / (float(n_int) * math.log(2.0))
            loss = loss64.to(dtype=torch.float32)

        if not return_metrics:
            return loss
        metrics = _block_telemetry(views, dim)
        metrics.update(
            {
                "l_inv": float(loss64.detach().item()),
                "l_div": 0.0,
                "nu": nu,
                "k_eff": k_eff,
                "ridge_modes": float(r_int),
                "norm_modes": float(n_int),
                "subspace_energy_frac": subspace_energy_frac,
                "used_dual": used_dual,
                "nonconverged_flag": st["nonconv"],
                "breakdown_flag": st["breakdown"],
            }
        )
        return loss, _tensor_metrics(metrics, views.device)


class KBIFRLoss(nn.Module):
    """[Our formulation] Diff-KB Isotropic-Floor Resolvent (parameter-free, ``d_1``-free).

    Single-term unified objective combining Diff-KB outlier-bounded coordinates with the
    all-views symmetric debiased resolvent operator at the global energy floor
    ``nu = tr(T) / m`` (``m = min(D, B - 1)``):

        ``S_deb = A - W / V = (1 / (B V (V - 1))) sum_{u != v} Z_{c,u}^T Z_{c,v}``
        ``K = (T + nu I_D)^{-1/2} S_deb (T + nu I_D)^{-1/2}``
        ``L = 1 - (4 / m) * sum_k lambda_k(K) * |lambda_k(K)|``

    Using the ``C^1``-smooth signed-squared spectral map ``lambda * |lambda|`` on the
    exact all-views symmetric ``S_deb`` simultaneously:
      - penalizes anti-correlated views (``lambda_k < 0`` increases ``L`` above ``1``),
      - stays exact and symmetric for all ``V >= 2`` (including ``V = 3``, with exact
        zero view-discrepancy gradient at view invariance),
      - switches automatically between primal (``D <= V * B``) and exact zero-``D×D``
        dual ``K_dual = M_G^{1/2} K_V M_G^{1/2}`` (``V * B < D``),
      - preserves the commuting-spectrum Lean guarantees (``0 <= L`` on nonnegative
        modes, ``0 <= dL/dw_k <= 64 / (27 * T)``, and clean-tail separatrix).
    """

    def __init__(self, *, solver: str = "auto") -> None:
        super().__init__()
        key = str(solver).strip().lower()
        if key not in ("auto", "primal", "dual"):
            raise ValueError(f"solver must be 'auto', 'primal', or 'dual', got {solver!r}")
        self.solver = key

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        n_views, bsz, dim = validate_views(views, min_dim=4)
        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            x64 = views.to(torch.float64)
            x_kb, st = _diff_kb_coords(x64)
            m = float(min(dim, bsz - 1))
            used_dual = 0.0
            nu_val = 0.0
            lam_pos_cnt = 0.0
            lam_neg_cnt = 0.0
            if st["breakdown"] > 0.5:
                loss64 = x_kb.sum() * 0.0 + 1.0
            else:
                _, c_b, e_bvd = _exact_view_residuals(x_kb)
                zc = x_kb - x_kb.mean(dim=(0, 1), keepdim=True)
                # Order as (B, V, D) so intra-sample off-diagonal operator K_V is block-diagonal.
                z_mat = zc.transpose(0, 1).reshape(bsz * n_views, dim) / math.sqrt(
                    float(n_views * bsz)
                )
                t_tot = z_mat.square().sum()
                if float(t_tot.detach().item()) <= 1e-24:
                    loss64 = x_kb.sum() * 0.0 + 1.0
                else:
                    nu = t_tot / m
                    nu_val = float(nu.detach().item())
                    use_dual = (
                        (n_views * bsz < dim) if self.solver == "auto" else (self.solver == "dual")
                    )
                    if use_dual:
                        used_dual = 1.0
                        eye_bv = torch.eye(
                            bsz * n_views, device=x_kb.device, dtype=torch.float64
                        )
                        g_reg = z_mat @ z_mat.T + nu * eye_bv
                        l_g, _ = _safe_cholesky(g_reg)
                        m_g = eye_bv - nu * torch.cholesky_inverse(l_g)
                        m_g = 0.5 * (m_g + m_g.T)
                        ev_m, u_m = torch.linalg.eigh(m_g)
                        m_sqrt = (u_m * torch.sqrt(ev_m.clamp_min(0.0)).unsqueeze(0)) @ u_m.T
                        ms_3 = m_sqrt.reshape(bsz, n_views, bsz * n_views)
                        kv_ms = (
                            (ms_3.sum(dim=1, keepdim=True) - ms_3) / float(n_views - 1)
                        ).reshape(bsz * n_views, bsz * n_views)
                        k_mat = m_sqrt @ kv_ms
                        k_mat = 0.5 * (k_mat + k_mat.T)
                    else:
                        t_reg = z_mat.T @ z_mat + nu * torch.eye(
                            dim, device=x_kb.device, dtype=torch.float64
                        )
                        l_t, _ = _safe_cholesky(t_reg)
                        a_m = (c_b.T @ c_b) / float(bsz)
                        q_v = _get_helmert(n_views, device=x_kb.device, dtype=torch.float64)
                        e_rot = torch.einsum("vk,bvd->bkd", q_v, e_bvd).reshape(
                            bsz * (n_views - 1), dim
                        )
                        w_m = (e_rot.T @ e_rot) / float(bsz * (n_views - 1))
                        s_deb = a_m - w_m / float(n_views)
                        s_deb = 0.5 * (s_deb + s_deb.T)
                        y_mat = torch.linalg.solve_triangular(l_t, s_deb, upper=False)
                        k_mat = torch.linalg.solve_triangular(l_t, y_mat.T, upper=False).T
                        k_mat = 0.5 * (k_mat + k_mat.T)
                    lam = torch.linalg.eigvalsh(k_mat)
                    lam_pos_cnt = float((lam.detach() > 1e-9).sum().item())
                    lam_neg_cnt = float((lam.detach() < -1e-9).sum().item())
                    loss64 = 1.0 - (4.0 / m) * (lam * lam.abs()).sum()
            loss = loss64.to(dtype=torch.float32)

        if not return_metrics:
            return loss
        metrics = _block_telemetry(views, dim)
        metrics.update(
            {
                "l_inv": float(loss64.detach().item()),
                "l_div": 0.0,
                "nu": nu_val,
                "used_dual": used_dual,
                "lam_pos_cnt": lam_pos_cnt,
                "lam_neg_cnt": lam_neg_cnt,
                "nonconverged_flag": st["nonconv"],
                "breakdown_flag": st["breakdown"],
            }
        )
        return loss, _tensor_metrics(metrics, views.device)


class KBERHDLoss(nn.Module):
    """[Our formulation] Diff-KB Evidence-Restricted Harmonic Diversity (parameter-free, ``d_1``-free).

    Single-term unified objective operating in zero-``D×D`` row space via interleaved
    cross-fitted orthonormal bases ``U_A`` (symmetrized ``A <-> B``) on Diff-KB bounded
    coordinates. Detects statistically credible persistent modes above the one-null-RMS
    correspondence-permutation floor ``max(E, sqrt(A_k B_k)) / sqrt(B - 1)``, pools
    active energy ``h = mean_{k in A}(s_k + w_k)``, and minimizes:

        ``L = 1 - (2 / |A|) * sum_{k in A} s_k / (s_k + h)``

    with Energy-Gated Reliability (``EGR``) fallback when ``|A| < 2`` (including ``B = 2``),
    and a smooth linear ``s_raw`` alignment fallback when all clamped ``s_k == 0``.
    Lean-verified in ``StableSSL.Unified`` on a fixed active set ``|A| = n >= 1``:
    ``0 <= L <= 1`` (``erhd_bounds``), ``L = 0`` iff ``w_k = 0`` and all active ``s_k = h``
    (``erhd_zero_iff``), strict weak-mode descent for ``0 <= s_k < h``
    (``erhd_weak_signal_descent``), and uniform noise bound ``<= 1 / (2 * n * h)``
    (``erhd_noise_bound``). Because normalizing by ``|A|`` makes any clean rank ``>= 2``
    attain ``L = 0``, monitor ``RankMe`` / ``PR_c`` and ``n_active`` rather than loss alone.
    """

    def __init__(
        self,
        *,
        pre_center: bool = False,
        use_support_mask: bool = True,
        mode_noise_weight: bool = False,
    ) -> None:
        super().__init__()
        self.pre_center = bool(pre_center)
        self.use_support_mask = bool(use_support_mask)
        self.mode_noise_weight = bool(mode_noise_weight)

    def _one_way(
        self, xa: torch.Tensor, xb: torch.Tensor, x_all: torch.Tensor
    ) -> tuple[torch.Tensor, float, float]:
        n_views, bsz, dim = x_all.shape
        ca = xa.mean(dim=0)
        ca = ca - ca.mean(dim=0, keepdim=True)
        cb = xb.mean(dim=0)
        cb = cb - cb.mean(dim=0, keepdim=True)
        u_a: torch.Tensor | None = None
        with torch.no_grad():
            fa = ca.detach() / math.sqrt(float(bsz))
            ga = fa @ fa.T
            ga = 0.5 * (ga + ga.T)
            ev, vec = torch.linalg.eigh(ga)
            max_ev = float(ev.max().item())
            if max_ev > 1e-24:
                keep = ev > (1e-10 * max_ev)
                if bool(keep.any()):
                    u_a = (fa.T @ vec[:, keep]) * ev[keep].rsqrt().unsqueeze(0)
        if u_a is None:
            return x_all.sum() * 0.0 + 1.0, 0.0, 1.0

        a_proj = ca @ u_a
        b_proj = cb @ u_a
        s_raw = (a_proj * b_proj).sum(dim=0) / float(bsz)
        s_k = s_raw.clamp_min(0.0)
        x_u = torch.einsum("vbd,dr->vbr", x_all, u_a)
        e_u = x_u - x_u.mean(dim=0, keepdim=True)
        w_k = e_u.square().sum(dim=(0, 1)) / float(bsz * (n_views - 1))

        m = float(min(dim, bsz - 1))
        xc = x_all - x_all.mean(dim=(0, 1), keepdim=True)
        e_ref = (xc.square().sum() / float(n_views * bsz * m)).detach().clamp_min(1e-24)
        if self.use_support_mask:
            a_k = (a_proj.square().sum(dim=0) / float(bsz)).detach()
            b_k = (b_proj.square().sum(dim=0) / float(bsz)).detach()
            thresh = torch.maximum(e_ref, torch.sqrt((a_k * b_k).clamp_min(0.0))) / math.sqrt(
                float(bsz - 1)
            )
            mask = s_k.detach() > thresh
        else:
            mask = torch.ones_like(s_k, dtype=torch.bool)
        if float(s_k.detach().sum().item()) <= 1e-24:
            return 1.0 - s_raw.sum() / (m * e_ref + 1e-24), 0.0, 1.0
        n_active = int(mask.sum().item())
        if n_active < 2:
            g_gate = s_k.detach().square() / (s_k.detach().square() + e_ref.square())
            r_k = s_k / (s_k + w_k + 1e-12 * e_ref)
            return 1.0 - (g_gate * r_k.square()).sum() / m, float(n_active), 1.0
        sa = s_k[mask]
        wa = w_k[mask]
        h = (sa + wa).mean().clamp_min(1e-24)
        if self.mode_noise_weight:
            return 1.0 - (2.0 * sa / (sa + wa + h)).mean(), float(n_active), 0.0
        return 1.0 - 2.0 * (sa / (sa + h)).mean(), float(n_active), 0.0

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, _, dim = validate_views(views, min_dim=4)
        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            x64 = views.to(torch.float64)
            x_kb, st = _diff_kb_coords(x64, pre_center=self.pre_center)
            if st["breakdown"] > 0.5:
                loss64 = x_kb.sum() * 0.0 + 1.0
                n_act = 0.0
                fb_flag = 1.0
            else:
                xa, xb = _interleaved_view_halves(x_kb)
                la, na, fba = self._one_way(xa, xb, x_kb)
                lb, nb, fbb = self._one_way(xb, xa, x_kb)
                loss64 = 0.5 * (la + lb)
                n_act = 0.5 * (na + nb)
                fb_flag = 0.5 * (fba + fbb)
            loss = loss64.to(dtype=torch.float32)

        if not return_metrics:
            return loss
        metrics = _block_telemetry(views, dim)
        metrics.update(
            {
                "l_inv": float(loss64.detach().item()),
                "l_div": 0.0,
                "n_active": n_act,
                "fallback_flag": fb_flag,
                "nonconverged_flag": st["nonconv"],
                "breakdown_flag": st["breakdown"],
            }
        )
        return loss, _tensor_metrics(metrics, views.device)


def _waterfill_max(m: int, nu: float, power: float) -> float:
    """Exact KKT maximum of ``sum_{j=1}^m j^{-p} log(1 + s_j / nu)`` over ``s >= 0, sum s = 1/2``.

    At ``power == 0.0`` this equals ``m * log(1 + 1/(2 * m * nu))`` (i.e. ``m * log 2`` for
    ``nu = 1 / (2 * m)``), ensuring exact equivalence with ``KBLMILoss``.
    """
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    if power == 0.0:
        return float(m) * math.log1p(0.5 / (float(m) * nu))
    alpha = [float(j) ** (-power) for j in range(1, m + 1)]
    prefix = 0.0
    s_opt = [0.0] * m
    # Active set is 1..k_act because alpha_j is strictly decreasing for power > 0.
    prefix_sums = [0.0] * (m + 1)
    for idx in range(m):
        prefix += alpha[idx]
        prefix_sums[idx + 1] = prefix
    k_act = 1
    c_opt = prefix_sums[1] / (0.5 + nu)
    for k in range(m, 0, -1):
        c_try = prefix_sums[k] / (0.5 + float(k) * nu)
        if alpha[k - 1] / c_try - nu > 0.0 and (k == m or alpha[k] / c_try - nu <= 1e-15):
            k_act = k
            c_opt = c_try
            break
    for j in range(k_act):
        s_opt[j] = max(0.0, alpha[j] / c_opt - nu)
    return float(sum(a * math.log1p(s / nu) for a, s in zip(alpha, s_opt, strict=True)))


class FrozenOrthogonalHeadLoss(nn.Module):
    """``[Our formulation]`` Frozen Haar-orthonormal pre-projection wrapper (loss-level bypass).

    Computes ``Y = H @ Q`` strictly in ``float64`` (outside ``bf16`` autocast) *before*
    normalization and covariance estimation inside ``base_loss`` (``"kb_lmi"``,
    ``"mmse_lw"``, ``"nested_mmse_lw"``, or ``"clpr"``). Because ``Y`` depends only on ``H @ Q``,
    the orthogonal complement receives identically zero direct loss gradient in ``fp64``:

        ``nabla_H L @ (I - Q Q^T) = 0``.

    Supports two width modes:
      - Explicit integer ``out_dim >= 4`` (e.g. ``out_dim=64``).
      - Analytical zero-sweep mode ``out_dim="auto"`` with declared ``num_heads = H_a``:
        sets ``k_max = min(D // 2, B - 1)``, ``k_min = min(max(1, D // H_a), k_max)``,
        and 3-step Matryoshka prefixes ``sorted({k_min, (k_min + k_max + 1) // 2, k_max})``.

    When ``nested_basis=True``, draws one full ``(D, D)`` Haar-orthonormal matrix seeded
    solely on ``(basis_seed, D)`` and slices ``Q[:, :k]`` so all widths share strictly
    nested subspaces. Keeps ``state_dict()`` free of extra projection parameters.
    """

    def __init__(
        self,
        *,
        base_loss: str = "kb_lmi",
        out_dim: int | str = 64,
        num_heads: int | None = None,
        basis_seed: int = 10042,
        nested_basis: bool = False,
        base_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if isinstance(out_dim, str):
            if out_dim.strip().lower() != "auto":
                raise ValueError(f"out_dim must be int >= 4 or 'auto', got {out_dim!r}")
            if num_heads is None or int(num_heads) < 1:
                raise ValueError(f"num_heads >= 1 is required when out_dim='auto', got {num_heads}")
            self.out_dim_auto = True
            self.out_dim: int | None = None
            self.num_heads: int | None = int(num_heads)
        else:
            if int(out_dim) < 4:
                raise ValueError(f"out_dim must be >= 4, got {out_dim}")
            self.out_dim_auto = False
            self.out_dim = int(out_dim)
            self.num_heads = None if num_heads is None else int(num_heads)
        bkey = str(base_loss).strip().lower()
        kw = dict(base_kwargs or {})
        if bkey == "kb_lmi":
            self.base: nn.Module = KBLMILoss(**kw)
        elif bkey == "mmse_lw":
            from .covariance_snr import MMSELWLoss

            self.base = MMSELWLoss(**kw)
        elif bkey == "nested_mmse_lw":
            from .covariance_snr import NestedMMSELWLoss

            self.base = NestedMMSELWLoss(**kw)
        elif bkey == "clpr":
            self.base = CLPRLoss(**kw)
        else:
            raise ValueError(
                f"base_loss must be 'kb_lmi', 'mmse_lw', 'nested_mmse_lw', or 'clpr', got {base_loss!r}"
            )
        self.base_loss = bkey
        self.basis_seed = int(basis_seed)
        self.nested_basis = bool(nested_basis)
        self._orth_cache: dict[tuple[int, int, str], torch.Tensor] = {}
        self._full_orth_cache: dict[tuple[int, str], torch.Tensor] = {}

    @staticmethod
    def resolve_auto_prefixes(dim: int, bsz: int, num_heads: int) -> tuple[int, ...]:
        """Analytical Matryoshka prefixes between ``D // H_a`` and ``min(D // 2, B - 1)``."""
        k_max = max(1, min(int(dim) // 2, int(bsz) - 1))
        k_min = min(max(1, int(dim) // int(num_heads)), k_max)
        k_mid = (k_min + k_max + 1) // 2
        return tuple(sorted({k_min, k_mid, k_max}))

    def _get_orth(self, dim: int, k: int, *, device: torch.device) -> torch.Tensor:
        if self.nested_basis:
            fkey = (int(dim), str(device))
            q_full = self._full_orth_cache.get(fkey)
            if q_full is None:
                with torch.inference_mode(False), torch.no_grad():
                    seed_val = int(self.basis_seed) * 1000003 + 997 * int(dim)
                    gen = torch.Generator(device="cpu").manual_seed(seed_val)
                    q_full = KBLMILoss._sample_haar_orth(
                        dim, dim, device=torch.device("cpu"), generator=gen
                    ).to(device)
                self._full_orth_cache[fkey] = q_full
            return q_full[:, : int(k)]
        key = (int(dim), int(k), str(device))
        cached = self._orth_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            seed_val = int(self.basis_seed) * 1000003 + 997 * int(dim) + int(k)
            gen = torch.Generator(device="cpu").manual_seed(seed_val)
            q = KBLMILoss._sample_haar_orth(
                dim, k, device=torch.device("cpu"), generator=gen
            ).to(device)
        self._orth_cache[key] = q
        return q

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, bsz, dim = validate_views(views, min_dim=4)
        prefixes: tuple[int, ...] | None = None
        if self.out_dim_auto:
            assert self.num_heads is not None
            prefixes = self.resolve_auto_prefixes(dim, bsz, self.num_heads)
            k = prefixes[-1]
            k_min = prefixes[0]
        else:
            assert self.out_dim is not None
            k = min(self.out_dim, dim)
            k_min = k
        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            h64 = views.to(torch.float64)
            q = self._get_orth(dim, k, device=h64.device)
            y64 = h64 @ q
            if self.base_loss == "nested_mmse_lw" and prefixes is not None:
                out = self.base(y64, return_metrics=return_metrics, prefixes_override=prefixes)
            else:
                out = self.base(y64, return_metrics=return_metrics)

        if not return_metrics:
            return out
        loss, base_metrics = out
        with torch.no_grad():
            h_det = h64.detach()
            y_det = h_det @ q
            hc = h_det - h_det.mean(dim=(0, 1), keepdim=True)
            yc = hc @ q
            hc_sq = hc.square().sum().clamp_min(1e-30)
            c_ef = float((yc.square().sum() / hc_sq).item())
            core_ef = float((yc[..., :k_min].square().sum() / hc_sq).item())
            r_ef = float((y_det.square().sum() / h_det.square().sum().clamp_min(1e-30)).item())
        merged = dict(base_metrics)
        extra = _tensor_metrics(
            {
                "subspace_energy_frac": c_ef,
                "core_energy_frac": core_ef,
                "raw_subspace_energy_frac": r_ef,
                "complement_energy_frac": 1.0 - c_ef,
                "out_dim": float(k),
                "k_min": float(k_min),
                "k_max": float(k),
                "n_prefixes": float(
                    len(prefixes)
                    if (self.base_loss == "nested_mmse_lw" and prefixes is not None)
                    else 1
                ),
                "basis_seed": float(self.basis_seed),
            },
            views.device,
        )
        merged.update(extra)
        return loss, merged


class PowerLawKBLMILoss(nn.Module):
    """``[Our formulation]`` Power-Law Generalized-SNR KB-LMI (``PL-LMI`` / ``Zipf-LMI``).

    ``k``-free, ``O(D)``-invariant, zero-detached-eigenvector generalization of ``KBLMILoss``
    that breaks uniform full-rank whitening via power-law weights ``alpha_j = j^{-p}`` on the
    descending eigenvalues of the symmetric generalized-SNR operator:

        ``M = L_W^{-1} (T / nu + I_D) L_W^{-T}``,   ``L_W L_W^T = W / nu + I_D``,

    with canonical ridge ``nu = 1 / (2 * m)``, ``m = min(D, B - 1)``, and exact KKT
    water-filling normalizer ``Z_max(m, nu, p)`` so that:
      - ``L = 1 - (sum_{j=1}^D j^{-p} log lambda_j(M)) / Z_max(m, nu, p) >= 0`` unconditionally,
      - ``L = 0`` is uniquely attained at the noiseless power-law water-filling spectrum
        ``s_j^* = max(0, j^{-p}/c - nu)``, keeping a heavy-tailed spectrum without a hard ``k`` cliff,
      - at ``power = 0.0``, ``L`` is mathematically equivalent to ``KBLMILoss``.
    """

    def __init__(self, *, power: float = 0.5, pre_center: bool = True) -> None:
        super().__init__()
        if float(power) < 0.0:
            raise ValueError(f"power must be >= 0, got {power}")
        self.power = float(power)
        self.pre_center = bool(pre_center)
        self._zmax_cache: dict[tuple[int, float, float], float] = {}

    def _get_zmax(self, m: int, nu: float) -> float:
        key = (int(m), float(nu), self.power)
        cached = self._zmax_cache.get(key)
        if cached is not None:
            return cached
        val = _waterfill_max(m, nu, self.power)
        self._zmax_cache[key] = val
        return val

    def _spectral_loss_fp64(self, x_kb: torch.Tensor) -> tuple[torch.Tensor, float, float, float, int, float]:
        n_views, bsz, dim = x_kb.shape
        m = min(dim, bsz - 1)
        nu = 1.0 / (2.0 * float(m))
        z_max = self._get_zmax(m, nu)
        _, _, e_bvd = _exact_view_residuals(x_kb)
        zc = x_kb - x_kb.mean(dim=(0, 1), keepdim=True)
        z_mat = zc.reshape(n_views * bsz, dim) / math.sqrt(float(n_views * bsz))
        q_v = _get_helmert(n_views, device=x_kb.device, dtype=torch.float64)
        e_rot = torch.einsum("vk,bvd->bkd", q_v, e_bvd).reshape(
            bsz * (n_views - 1), dim
        ) / math.sqrt(float(bsz * (n_views - 1)))

        eye_d = torch.eye(dim, device=x_kb.device, dtype=torch.float64)
        g_tot = (z_mat.T @ z_mat) / nu + eye_d
        g_w = (e_rot.T @ e_rot) / nu + eye_d
        l_w, _ = _safe_cholesky(g_w)
        u = torch.linalg.solve_triangular(l_w, g_tot, upper=False)
        m_mat = torch.linalg.solve_triangular(l_w, u.T, upper=False)
        m_sym = 0.5 * (m_mat + m_mat.T)
        ev = torch.linalg.eigvalsh(m_sym).flip(0).clamp_min(1e-12)
        alpha = torch.arange(1, dim + 1, device=ev.device, dtype=torch.float64).pow(-self.power)
        loss64 = 1.0 - (alpha * torch.log(ev)).sum() / z_max
        return (
            loss64,
            float(ev[0].detach().item()),
            float(ev[-1].detach().item()),
            nu,
            m,
            z_max,
        )

    def _forward_fp64(self, views: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        _, bsz, dim = validate_views(views, min_dim=4)
        x64 = views.to(torch.float64)
        x_kb, st = _diff_kb_coords(x64, pre_center=self.pre_center)
        m = min(dim, bsz - 1)
        nu = 1.0 / (2.0 * float(m))
        z_max = self._get_zmax(m, nu)
        if st["breakdown"] > 0.5:
            loss64 = x_kb.sum() * 0.0 + 1.0
            ev_top1 = 1.0
            ev_min = 1.0
        else:
            loss64, ev_top1, ev_min, nu, m, z_max = self._spectral_loss_fp64(x_kb)
        info = {
            "l_inv": float(loss64.detach().item()),
            "l_div": 0.0,
            "power": self.power,
            "nu": nu,
            "m_eff": float(m),
            "z_max": z_max,
            "ev_top1": ev_top1,
            "ev_min": ev_min,
            "nonconverged_flag": st["nonconv"],
            "breakdown_flag": st["breakdown"],
        }
        return loss64, info

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, _, dim = validate_views(views, min_dim=4)
        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            loss64, info = self._forward_fp64(views)
            loss = loss64.to(dtype=torch.float32)

        if not return_metrics:
            return loss
        metrics = _block_telemetry(views, dim)
        metrics.update(info)
        return loss, _tensor_metrics(metrics, views.device)


class CLPRLoss(nn.Module):
    """``[Our formulation]`` Centroid Log-PR Debiased Signal Ratio (``CLPR``).

    Single-principle, zero-hyperparameter, zero-Cholesky multi-view SSL objective:

        ``L_CLPR(Z) = 1 - (tr(S_deb) / tr(T)) * (1 + log PR(S_B)) / (1 + log m)``,

    where ``S_B = C^T C / B`` is the centered centroid covariance, ``Sigma_W`` is the
    within-view covariance (divisor ``B (V - 1)``), ``T = S_B + ((V - 1) / V) Sigma_W`` is
    total centered covariance, ``S_deb = T - Sigma_W = S_B - (1 / V) Sigma_W`` is the
    exact algebraic cross-view trace difference for all ``V >= 2``, ``PR(S_B) = (tr S_B)^2 / ||S_B||_F^2``,
    and ``m = min(D, B - 1)``.

    Mathematical properties (scalar & derivative theorems verified in ``lean/StableSSL/CLPR.lean``):
      - Exact shift, global-scale (above the ``1e-30`` zero-variance guard), and ``O(D)``
        invariance; ``O(min(B, D)^2 max(B, D) + B V D)``.
      - Global lower bound ``L_CLPR >= 0`` for ``R_deb <= 1, 1 <= PR <= m``, attained iff
        ``R_deb = 1`` and ``PR = m``.
      - Rank-1 loss floor ``L_CLPR >= 1 - 1 / (1 + log m)`` and strictly negative
        ``dL / dR_deb <= -1 / (1 + log m) < 0`` at fixed ``PR`` (note: when ``R_deb < 0``,
        ``dL / dPR > 0`` temporarily favors lower ``PR`` while ``R_deb`` is pushed upward).
      - White-noise penalty: from a clean rank-1 base (``R_deb = 1, V = 2``), any orthogonal
        white-noise variance ``eps > 0`` strictly increases ``L_CLPR``; more generally, local
        white-noise addition cannot lower ``L_CLPR`` whenever ``PR >= e`` (``1 + log PR >= 2``).
      - Infinitesimal mode-entry derivative ``d/da [R(a) (1 + log PR(a))]|_{a=0}`` yields the
        cutoff ``log PR / (log PR + 2)``, strictly below ``AMR``'s ``1 - 2 / PR`` whenever
        ``log PR + 2 < PR`` (e.g., ``PR >= 4``).
    """

    def __init__(self) -> None:
        super().__init__()

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        n_views, bsz, dim = validate_views(views, min_dim=1)
        m_eff = max(1, min(int(dim), int(bsz) - 1))
        log_norm = 1.0 + math.log(float(m_eff))

        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            z64 = views.to(torch.float64)
            # Shift by detached reference element so constant nonzero tensors cancel identically.
            z64 = z64 - z64[:1, :1].detach()
            z_bar = z64.mean(dim=0)  # (B, D)
            c_b = z_bar - z_bar.mean(dim=0, keepdim=True)  # (B, D)
            e_vbd = z64 - z_bar.unsqueeze(0)  # (V, B, D)

            tr_sb = c_b.square().sum() / float(bsz)
            tr_w = e_vbd.square().sum() / float(bsz * (n_views - 1))
            tr_t = tr_sb + (float(n_views - 1) / float(n_views)) * tr_w
            tr_s_deb = tr_t - tr_w

            tr_t_val = float(tr_t.detach().item())
            if tr_t_val <= 1e-30:
                loss64 = z64.sum() * 0.0 + 1.0
                r_deb_val = 0.0
                pr_sb_val = 1.0
                log_fac_val = 1.0 / log_norm
            else:
                if bsz <= dim:
                    gram = c_b @ c_b.T
                    frob_sb_sq = gram.square().sum() / float(bsz * bsz)
                else:
                    sb = c_b.T @ c_b
                    frob_sb_sq = sb.square().sum() / float(bsz * bsz)
                # Differentiably scale-homogeneous floor (1e-24 * tr_t^2) preserves exact
                # scale invariance in both forward and backward passes while preventing 0/0 at c_b=0.
                eps_sq = 1e-24 * tr_t.square()
                pr_sb = (tr_sb.square() + eps_sq) / (frob_sb_sq + eps_sq)
                pr_sb = pr_sb.clamp(min=1.0, max=float(m_eff))
                r_deb = tr_s_deb / tr_t
                log_factor = (1.0 + torch.log(pr_sb)) / log_norm
                loss64 = 1.0 - r_deb * log_factor
                r_deb_val = float(r_deb.detach().item())
                pr_sb_val = float(pr_sb.detach().item())
                log_fac_val = float(log_factor.detach().item())
            loss = loss64.to(dtype=torch.float32)

        if not return_metrics:
            return loss
        metrics = _block_telemetry(views, dim)
        metrics.update(
            {
                "l_inv": float(loss64.detach().item()),
                "l_div": 0.0,
                "r_deb": r_deb_val,
                "pr_sb": pr_sb_val,
                "log_factor": log_fac_val,
                "tr_sb": float(tr_sb.detach().item()),
                "tr_w": float(tr_w.detach().item()),
                "tr_t": tr_t_val,
                "m_eff": float(m_eff),
            }
        )
        return loss, _tensor_metrics(metrics, views.device)


__all__ = [
    "CLPRLoss",
    "CrossFitReliabilityLoss",
    "DualSpectralCAMRLoss",
    "FrozenOrthogonalHeadLoss",
    "KBERHDLoss",
    "KBIFRLoss",
    "KBLMILoss",
    "PowerLawKBLMILoss",
    "SplitAICAMRLoss",
    "SplitCAMRLoss",
    "SplitSoftNSRLoss",
]
