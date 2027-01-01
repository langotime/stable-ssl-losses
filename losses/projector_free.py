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

Precision policy: runs in ``float64`` with AMP autocast and ``torch.compile``
disabled (following ``SKILL.md`` rules for Cholesky / implicit geometric-median
kernels) and returns a differentiable ``float32`` scalar.
"""

from __future__ import annotations

import math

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
    views: torch.Tensor, *, rel_disp_tol: float | None = None
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable Klein–Beltrami bounded coordinates ``x = (z - m*) / sqrt(s*^2 + ||z - m*||^2)``.

    Uses exact 1-step implicit differentiation for ``s*`` and detached ``m*`` for the
    Weiszfeld geometric median (exact scale invariance and bounded influence).
    """
    n_views, bsz, dim = views.shape
    z64 = views.to(torch.float64)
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
            nu = 1.0 / (2.0 * m)
            used_dual = 0.0
            if st["breakdown"] > 0.5:
                loss64 = x_kb.sum() * 0.0 + 1.0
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
                if use_dual:
                    used_dual = 1.0
                    g_tot = (z_mat @ z_mat.T) / nu + torch.eye(
                        n_views * bsz, device=x_kb.device, dtype=torch.float64
                    )
                    g_w = (e_rot @ e_rot.T) / nu + torch.eye(
                        bsz * (n_views - 1), device=x_kb.device, dtype=torch.float64
                    )
                else:
                    eye_d = torch.eye(dim, device=x_kb.device, dtype=torch.float64)
                    g_tot = (z_mat.T @ z_mat) / nu + eye_d
                    g_w = (e_rot.T @ e_rot) / nu + eye_d
                l_tot, _ = _safe_cholesky(g_tot)
                l_w, _ = _safe_cholesky(g_w)
                logdet_tot = 2.0 * torch.log(torch.diagonal(l_tot)).sum()
                logdet_w = 2.0 * torch.log(torch.diagonal(l_w)).sum()
                loss64 = 1.0 - (logdet_tot - logdet_w) / (m * math.log(2.0))
            loss = loss64.to(dtype=torch.float32)

        if not return_metrics:
            return loss
        metrics = _block_telemetry(views, dim)
        metrics.update(
            {
                "l_inv": float(loss64.detach().item()),
                "l_div": 0.0,
                "nu": nu,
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

    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    def _one_way(
        xa: torch.Tensor, xb: torch.Tensor, x_all: torch.Tensor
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
        a_k = (a_proj.square().sum(dim=0) / float(bsz)).detach()
        b_k = (b_proj.square().sum(dim=0) / float(bsz)).detach()
        thresh = torch.maximum(e_ref, torch.sqrt((a_k * b_k).clamp_min(0.0))) / math.sqrt(
            float(bsz - 1)
        )
        mask = s_k.detach() > thresh
        n_active = int(mask.sum().item())
        if n_active < 2:
            if float(s_k.detach().sum().item()) <= 1e-24:
                return 1.0 - s_raw.sum() / (m * e_ref + 1e-24), 0.0, 1.0
            g_gate = s_k.detach().square() / (s_k.detach().square() + e_ref.square())
            r_k = s_k / (s_k + w_k + 1e-12 * e_ref)
            return 1.0 - (g_gate * r_k.square()).sum() / m, float(n_active), 1.0
        sa = s_k[mask]
        wa = w_k[mask]
        h = (sa + wa).mean().clamp_min(1e-24)
        return 1.0 - 2.0 * (sa / (sa + h)).mean(), float(n_active), 0.0

    @compiler_disable
    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, _, dim = validate_views(views, min_dim=4)
        with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
            x64 = views.to(torch.float64)
            x_kb, st = _diff_kb_coords(x64)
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


__all__ = [
    "CrossFitReliabilityLoss",
    "DualSpectralCAMRLoss",
    "KBERHDLoss",
    "KBIFRLoss",
    "KBLMILoss",
    "SplitAICAMRLoss",
    "SplitCAMRLoss",
    "SplitSoftNSRLoss",
]
