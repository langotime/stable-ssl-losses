"""Family 1 — Covariance SNR multi-view SSL losses (fp64 Cholesky core).

Implements:
  - ``MMSELWLoss``   [Our formulation]: Bounded Pillai-trace noise-fraction SNR
    with object-clustered Ledoit-Wolf shrinkage on the within-view covariance.
  - ``LogDetSNRLoss`` [Our formulation]: Normalized log Wilks' Lambda SNR with
    the same object-clustered Ledoit-Wolf shrinkage.

Classical & literature lineage:
  - Pillai (1955), MANOVA trace; Wilks (1932), Wilks' Lambda
  - Ledoit & Wolf (2004), well-conditioned linear covariance shrinkage
  - Dorfer, Kelz & Widmer (ICLR 2016), DeepLDA
  - Ermolov et al. (2021), W-MSE (arXiv:2007.06346)
  - Ozsoy et al. (2022), CorInfoMax (arXiv:2209.07999)
  - Wu et al. (2026), Fisher Contrastive Learning (arXiv:2610.40162)

Precision & performance notes:
  - Runs strictly in ``float64`` with AMP autocast and ``torch.compile`` disabled
    for numerical stability of the ``D x D`` Cholesky factorizations.
  - Complexity: dense ``O(B V D^2 + B V^2 D + D^3)``, or exact **Row-Space Shrunk
    Woodbury** ``O((B V)^2 D + (B V)^3)`` (zero ``D x D`` allocation) automatically
    selected by ``MMSELWLoss(solver="auto")`` whenever ``ema_w_decay == 0`` and
    ``V * B - 1 <= D // 2`` (plus DDP bandwidth check). On 1x H100 80GB (``B in {32,128},
    V in {2,4}, sync_dist=False``, fwd+bwd), ``MMSELWLoss(solver="auto")`` runs in
    ``2.0–3.2 ms`` flat across ``D = 256..8192`` for tested ``V * B - 1 <= 511``.
    Note that Woodbury removes the ``O(D^3)`` compute bottleneck, not the statistical
    rank floor ``1 - (B - 1) / D`` when ``B << D``; when both ``D >= 1024`` and
    ``V * B - 1 > D // 2`` (especially on consumer GPUs with 1/64 ``fp64``), dense
    fallback emits a one-time ``RuntimeWarning`` (or switch to ``CCPRLoss`` / sliced losses).
  - Optional ``sync_dist=True`` synchronizes exact global covariances and cluster
    shrinkage across DDP ranks with forward-only collectives (first-order autograd).
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from ._common import autocast_device_type, compiler_disable, validate_views


def _dist_state(sync_dist: bool, process_group: Any | None) -> tuple[int, int, Any | None]:
    """Return ``(world_size, rank, group)`` when distributed sync is active, else ``(1, 0, None)``."""
    if not sync_dist or not dist.is_available() or not dist.is_initialized():
        return 1, 0, None
    world_size = dist.get_world_size(group=process_group)
    if world_size < 0:
        raise ValueError("Current rank is not a member of the supplied process_group")
    if world_size <= 1:
        return 1, 0, None
    return world_size, dist.get_rank(group=process_group), process_group


_SOLVER_CODES: dict[str, int] = {"auto": 0, "dense": 1, "row": 2}


def _gather_and_validate_dist_meta(
    views: torch.Tensor,
    *,
    shrink: bool,
    solver: str = "auto",
    group: Any | None,
    world_size: int,
) -> tuple[int, list[int], int]:
    """Exchange fixed-size metadata across all ranks before raising any shape/config errors.

    Prevents rank-local validation failures (e.g., ``B_loc == 0`` on one rank) from
    stranding peer ranks inside the collective.
    """
    ndim = views.ndim
    if ndim == 3:
        n_views, bsz_loc, dim = int(views.shape[0]), int(views.shape[1]), int(views.shape[2])
    else:
        n_views, bsz_loc, dim = 0, 0, 0

    solver_code = _SOLVER_CODES.get(solver, -1)
    local_meta = torch.tensor(
        [[ndim, n_views, bsz_loc, dim, int(shrink), solver_code]], device=views.device, dtype=torch.int64
    )
    all_meta = torch.empty((world_size, 6), device=views.device, dtype=torch.int64)
    dist.all_gather_into_tensor(all_meta, local_meta, group=group)
    rows = all_meta.tolist()

    for r, (nd_r, v_r, b_r, d_r, _, _) in enumerate(rows):
        if nd_r != 3:
            raise ValueError(f"Expected 3D tensor (V, B, D) on rank {r}, got ndim={nd_r}")
        if v_r < 2:
            raise ValueError(f"Multi-view SSL losses require V >= 2 views, got V={v_r} on rank {r}")
        if b_r < 1:
            raise ValueError(
                f"Distributed covariance sync requires B_loc >= 1 on every rank, got B={b_r} on rank {r}"
            )
        if d_r < 1:
            raise ValueError(f"Expected projector dim D >= 1, got D={d_r} on rank {r}")

    ref_v, ref_d, ref_shrink, ref_solver = int(rows[0][1]), int(rows[0][3]), int(rows[0][4]), int(rows[0][5])
    for r, (_, v_r, _, d_r, sh_r, slv_r) in enumerate(rows):
        if v_r != ref_v or d_r != ref_d:
            raise ValueError(
                f"Distributed covariance sync requires matching (V, D) across ranks; "
                f"rank {r} has (V={v_r}, D={d_r}) vs rank 0 (V={ref_v}, D={ref_d})"
            )
        if sh_r != ref_shrink:
            raise ValueError(
                f"Distributed covariance sync requires matching shrink across ranks; "
                f"rank {r} has shrink={bool(sh_r)} vs rank 0 shrink={bool(ref_shrink)}"
            )
        if slv_r != ref_solver:
            raise ValueError(
                f"Distributed covariance sync requires matching solver across ranks; "
                f"rank {r} has solver code {slv_r} vs rank 0 {ref_solver}"
            )

    b_sizes = [int(row[2]) for row in rows]
    if sum(b_sizes) < 2:
        raise ValueError(f"Multi-view SSL losses require global B >= 2 examples, got B_glob={sum(b_sizes)}")
    return ref_v, b_sizes, ref_d


def _triu_indices(dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.inference_mode(False), torch.no_grad():
        idx = torch.triu_indices(dim, dim, offset=0, device=device)
    return idx[0], idx[1]


def _unpack_sym_upper(
    packed: torch.Tensor, dim: int, row_idx: torch.Tensor, col_idx: torch.Tensor
) -> torch.Tensor:
    out = packed.new_zeros((dim, dim))
    out = out.index_put((row_idx, col_idx), packed)
    return out + out.triu(diagonal=1).mT


class _DistAllReduceSum(torch.autograd.Function):
    """Forward-only SUM all-reduce with local ``world_size * grad`` backward.

    Under standard DDP (identical global loss weight across all ``W`` ranks,
    followed by DDP's ``1/W`` parameter gradient averaging), every rank receives
    the identical ``grad_output`` so scaling locally by ``W`` matches
    differentiable SUM reduction with zero backward communication.
    First-order differentiation only (raises ``RuntimeError`` if ``create_graph=True``).
    """

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, group: Any | None, world_size: int) -> torch.Tensor:
        out = tensor.detach().contiguous().clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
        ctx.world_size = world_size
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "Higher-order differentiation (create_graph=True) is not supported when sync_dist=True."
            )
        return grad_output * float(ctx.world_size), None, None


class _DistAllGatherCat(torch.autograd.Function):
    """Forward-only dim-0 all-gather (equal or unequal sizes) with local sliced backward.

    Matches DDP parameter gradients with zero backward reduce-scatter when all
    ranks evaluate the same global loss with equal weight. For unequal local
    batch sizes, pads each rank to ``max(b_sizes)`` before gathering (transferring
    ``W * max(b_sizes)`` rows) and slices back to ``sum(b_sizes)``.
    First-order differentiation only (raises ``RuntimeError`` if ``create_graph=True``).
    """

    @staticmethod
    def forward(
        ctx,
        tensor: torch.Tensor,
        b_sizes: tuple[int, ...],
        rank: int,
        group: Any | None,
    ) -> torch.Tensor:
        world_size = len(b_sizes)
        local_c = tensor.detach().contiguous()
        tail_shape = local_c.shape[1:]
        if all(b == b_sizes[0] for b in b_sizes):
            gathered = torch.empty((world_size * b_sizes[0], *tail_shape), device=local_c.device, dtype=local_c.dtype)
            dist.all_gather_into_tensor(gathered, local_c, group=group)
            out = gathered
        else:
            max_b = max(b_sizes)
            if local_c.shape[0] < max_b:
                pad = local_c.new_zeros((max_b - local_c.shape[0], *tail_shape))
                padded = torch.cat([local_c, pad], dim=0)
            else:
                padded = local_c
            buf = torch.empty((world_size * max_b, *tail_shape), device=local_c.device, dtype=local_c.dtype)
            dist.all_gather_into_tensor(buf, padded, group=group)
            buf = buf.view(world_size, max_b, *tail_shape)
            out = torch.cat([buf[r, :b_r] for r, b_r in enumerate(b_sizes)], dim=0)
        start = sum(b_sizes[:rank])
        ctx.start = start
        ctx.end = start + b_sizes[rank]
        ctx.world_size = world_size
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "Higher-order differentiation (create_graph=True) is not supported when sync_dist=True."
            )
        return grad_output[ctx.start : ctx.end] * float(ctx.world_size), None, None, None


_HELMERT_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _build_helmert_matrix(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build and cache the (n, n-1) Helmert basis Q for n >= 1 (vectorized).

    Column k-1 contrasts the first k rows with row k (zero-based). Over the
    reals, Q.T @ Q = I and Q @ Q.T projects away the mean. Thus Q.T @ Z
    has the same feature Gram as Z - Z.mean(0), up to numerical roundoff.
    """
    key = (int(n), str(device), dtype)
    cached = _HELMERT_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        if n <= 1:
            q = torch.zeros((n, 0), device=device, dtype=dtype)
        else:
            k = torch.arange(1, n, device=device, dtype=dtype)
            inv_denom = torch.rsqrt(k * (k + 1.0))
            rows = torch.arange(n, device=device).unsqueeze(1)
            cols = torch.arange(n - 1, device=device).unsqueeze(0)
            zero = torch.zeros((), device=device, dtype=dtype)
            q = torch.where(rows <= cols, inv_denom.unsqueeze(0), zero)
            q = torch.where(rows == (cols + 1), -(k * inv_denom).unsqueeze(0), q)
    if len(_HELMERT_CACHE) >= 64:
        _HELMERT_CACHE.clear()
    _HELMERT_CACHE[key] = q
    return q


def _finalize_lw_shrinkage(
    sigma_w: torch.Tensor,
    mean_wb_frob_sq: torch.Tensor | None,
    *,
    bsz_total: int,
    shrink: bool,
    chol_floor_abs: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute shrunk within-view covariance before jitter, jitter scale, and metrics."""
    dim = sigma_w.shape[0]
    mu_w = torch.diagonal(sigma_w).mean()

    if shrink:
        assert mean_wb_frob_sq is not None
        mu_det = mu_w.detach()
        w_frob_sq = sigma_w.detach().square().sum()
        delta_sq = (w_frob_sq - float(dim) * mu_det.square()).clamp_min(0.0)
        pi_cluster = (mean_wb_frob_sq - w_frob_sq).clamp_min(0.0) / float(bsz_total - 1)

        delta_tol = (1e-24 * float(dim) * mu_det.square()).clamp_min(1e-60)
        deg_mask = (delta_sq <= delta_tol) | (mu_det <= chol_floor_abs)
        alpha_lw = torch.where(
            deg_mask,
            torch.ones((), device=sigma_w.device, dtype=torch.float64),
            (pi_cluster / delta_sq.clamp_min(1e-60)).clamp(0.0, 1.0),
        )
    else:
        alpha_lw = torch.zeros((), device=sigma_w.device, dtype=torch.float64)

    eye_d = torch.eye(dim, device=sigma_w.device, dtype=torch.float64)
    sigma_w_base = (1.0 - alpha_lw) * sigma_w + alpha_lw * mu_w * eye_d
    eps_scale = torch.clamp(mu_w, min=float(chol_floor_abs))
    return sigma_w_base, eps_scale, {
        "mu_w": mu_w.detach().to(dtype=torch.float32),
        "alpha_lw": alpha_lw.detach().to(dtype=torch.float32),
    }


def _cluster_lw_covariances(
    views: torch.Tensor,
    *,
    shrink: bool,
    chol_floor_abs: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Return shrunk noise before jitter, centered centroids C, S_B, jitter scale, and metrics.

    With W_b the per-object scatter and W its mean, the Gram shortcut computes
    sum_b ||W_b - W||_F² / (B (B - 1)). The denominator for shrinkage is
    ||W - mu_w I||_F². Degenerate estimates use full shrinkage when enabled.
    """
    n_views, bsz, dim = views.shape
    z64 = views.to(dtype=torch.float64)
    # Shift by a detached reference view so constant nonzero inputs cancel identically before reductions.
    z64 = z64 - z64[:1, :1].detach()
    z_bar = z64.mean(dim=0)  # (B, D)
    z_grand = z_bar.mean(dim=0, keepdim=True)  # (1, D)

    e_vbd = z64 - z_bar.unsqueeze(0)  # (V, B, D)
    e_bvd = e_vbd.transpose(0, 1).contiguous()  # (B, V, D)
    e_flat = e_bvd.reshape(bsz * n_views, dim)  # (B*V, D)

    n_dof = float(bsz * (n_views - 1))
    sigma_w = (e_flat.T @ e_flat) / n_dof
    sigma_w = 0.5 * (sigma_w + sigma_w.T)

    c_bd = z_bar - z_grand  # (B, D)
    s_b = (c_bd.T @ c_bd) / float(bsz)
    s_b = 0.5 * (s_b + s_b.T)

    mean_wb_frob_sq: torch.Tensor | None = None
    if shrink:
        e_det = e_bvd.detach()
        gram_b = torch.bmm(e_det, e_det.transpose(1, 2))  # (B, V, V)
        mean_wb_frob_sq = (gram_b * gram_b).sum(dim=(1, 2)).mean() / float((n_views - 1) ** 2)

    sigma_w_base, eps_scale, metrics = _finalize_lw_shrinkage(
        sigma_w, mean_wb_frob_sq, bsz_total=bsz, shrink=shrink, chol_floor_abs=chol_floor_abs
    )
    return sigma_w_base, c_bd, s_b, eps_scale, metrics


def _cluster_lw_covariances_dist(
    views: torch.Tensor,
    *,
    b_sizes: list[int],
    rank: int,
    group: Any | None,
    gather_centroids: bool,
    shrink: bool,
    chol_floor_abs: float,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Distributed exact global covariances and cluster Ledoit-Wolf shrinkage.

    All ``V`` views of each object reside on the same rank.
    - When ``gather_centroids=True`` (used by ``MMSELWLoss`` for all ``B_glob``):
      fuses packed upper-triangle ``sum_b E_b^T E_b`` + detached ``sum_b ||W_b||_F^2``
      into one forward-only SUM all-reduce (``D(D+1)/2 + 1`` fp64 scalars), and
      all-gathers centroids ``z_bar`` (``B_glob * D`` retained, padded to
      ``W * max(b_sizes) * D`` for unequal local batches) so ``_NoiseFraction``
      retains exact un-squared centroid factors and single-Cholesky execution.
    - When ``gather_centroids=False`` (used by ``LogDetSNRLoss``):
      broadcasts a detached reference centroid from group rank 0 to shift
      ``z_bar`` before local centering (preserving exact ``S_B = 0`` on constant
      nonzero inputs), fuses packed ``sum_b E_b^T E_b``, packed locally-centered
      ``M_r``, and detached ``sum_b ||W_b||_F^2`` into one forward-only SUM
      all-reduce (``D(D+1) + 1`` fp64), and all-gathers shifted rank means
      ``mu_r`` (``W * D`` fp64) to form ``S_B`` via Chan's parallel covariance
      identity (PSD up to rounding, exact for unequal local batches including
      ``B_loc = 1``).
    """
    n_views, bsz_loc, dim = views.shape
    world_size = len(b_sizes)
    b_glob = sum(b_sizes)
    z64 = views.to(dtype=torch.float64)
    # Shift all views by a shared detached reference from group rank 0 BEFORE any mean
    # reduction so constant nonzero inputs cancel identically to zero across SIMD widths.
    ref = z64[:1, :1].detach().clone().contiguous()
    src_rank = dist.get_global_rank(group, 0) if group is not None else 0
    dist.broadcast(ref, src=src_rank, group=group)
    z64 = z64 - ref
    z_bar_loc = z64.mean(dim=0)  # (B_loc, D)

    e_vbd = z64 - z_bar_loc.unsqueeze(0)  # (V, B_loc, D)
    e_bvd = e_vbd.transpose(0, 1).contiguous()  # (B_loc, V, D)
    e_flat = e_bvd.reshape(bsz_loc * n_views, dim)  # (B_loc*V, D)
    sum_ee_loc = e_flat.T @ e_flat
    sum_ee_loc = 0.5 * (sum_ee_loc + sum_ee_loc.T)

    if shrink:
        e_det = e_bvd.detach()
        gram_b = torch.bmm(e_det, e_det.transpose(1, 2))  # (B_loc, V, V)
        sum_wb_frob_loc = (gram_b * gram_b).sum() / float((n_views - 1) ** 2)
    else:
        sum_wb_frob_loc = z64.new_zeros(())

    row_idx, col_idx = _triu_indices(dim, z64.device)
    n_triu = int(row_idx.numel())
    packed_ee = sum_ee_loc[row_idx, col_idx]

    if gather_centroids:
        buf_loc = torch.cat([packed_ee, sum_wb_frob_loc.reshape(1)], dim=0)
        buf_glob = _DistAllReduceSum.apply(buf_loc, group, world_size)
        sum_ee_glob = _unpack_sym_upper(buf_glob[:n_triu], dim, row_idx, col_idx)
        sum_wb_frob_glob = buf_glob[n_triu].detach()

        z_bar_glob = _DistAllGatherCat.apply(z_bar_loc, tuple(b_sizes), rank, group)
        c_bd_glob: torch.Tensor | None = z_bar_glob - z_bar_glob.mean(dim=0, keepdim=True)
        s_b = (c_bd_glob.T @ c_bd_glob) / float(b_glob)
        s_b = 0.5 * (s_b + s_b.T)
    else:
        mu_loc = z_bar_loc.mean(dim=0, keepdim=True)  # (1, D)
        c_loc = z_bar_loc - mu_loc  # (B_loc, D)
        m_loc = c_loc.T @ c_loc
        m_loc = 0.5 * (m_loc + m_loc.T)
        packed_m = m_loc[row_idx, col_idx]

        buf_loc = torch.cat([packed_ee, packed_m, sum_wb_frob_loc.reshape(1)], dim=0)
        buf_glob = _DistAllReduceSum.apply(buf_loc, group, world_size)
        sum_ee_glob = _unpack_sym_upper(buf_glob[:n_triu], dim, row_idx, col_idx)
        m_glob = _unpack_sym_upper(buf_glob[n_triu : 2 * n_triu], dim, row_idx, col_idx)
        sum_wb_frob_glob = buf_glob[2 * n_triu].detach()

        mu_all = _DistAllGatherCat.apply(mu_loc, (1,) * world_size, rank, group)  # (W, D)
        b_weights = torch.tensor(b_sizes, device=z64.device, dtype=torch.float64)
        z_grand = (b_weights[:, None] * mu_all).sum(dim=0, keepdim=True) / float(b_glob)
        delta_wd = mu_all - z_grand
        between_ranks = (delta_wd * b_weights[:, None]).T @ delta_wd
        s_b = (m_glob + between_ranks) / float(b_glob)
        s_b = 0.5 * (s_b + s_b.T)
        c_bd_glob = None

    sigma_w = sum_ee_glob / float(b_glob * (n_views - 1))
    sigma_w = 0.5 * (sigma_w + sigma_w.T)
    mean_wb_frob_sq = (sum_wb_frob_glob / float(b_glob)) if shrink else None
    sigma_w_base, eps_scale, metrics = _finalize_lw_shrinkage(
        sigma_w, mean_wb_frob_sq, bsz_total=b_glob, shrink=shrink, chol_floor_abs=chol_floor_abs
    )
    return sigma_w_base, c_bd_glob, s_b, eps_scale, metrics


def _factor_anova_cholesky(
    sigma_w_base: torch.Tensor,
    s_b: torch.Tensor,
    eps_scale: torch.Tensor,
    metrics: dict[str, torch.Tensor],
    *,
    factor_noise: bool,
    chol_floor_rel: float,
    max_chol_retries: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Factor total T = N + S_B (and optionally N) under the shared jitter retry ladder."""
    eye_d = torch.eye(s_b.shape[0], device=s_b.device, dtype=s_b.dtype)
    jitter_rel = float(chol_floor_rel)
    n_tries = int(max_chol_retries) + 1

    for attempt in range(n_tries + 1):
        last = attempt == n_tries
        eps = 1e-4 * eps_scale + 1e-6 if last else jitter_rel * eps_scale
        noise = sigma_w_base + eps * eye_d
        total = noise + s_b
        # The last fallback raises if the matrix still cannot be factored.
        l_t, info = torch.linalg.cholesky_ex(total if factor_noise else total.detach(), check_errors=last)
        failed = info != 0
        if factor_noise:
            noise, info_w = torch.linalg.cholesky_ex(noise, check_errors=last)
            failed = failed | (info_w != 0)
        if not bool(failed.item()):
            break
        jitter_rel *= 10.0

    metrics["chol_retry_count"] = torch.tensor(float(attempt), device=s_b.device, dtype=torch.float32)
    return noise, l_t, metrics


def _cluster_lw_anova_cholesky(
    views: torch.Tensor,
    *,
    factor_noise: bool = True,
    shrink: bool = True,
    chol_floor_rel: float = 1e-12,
    chol_floor_abs: float = 1e-30,
    max_chol_retries: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Factor total T = N + S_B under the shared jitter schedule (single-process helper).

    Returns ``(noise_or_lw, c_bd, s_b, l_t, metrics)``. With ``factor_noise=True``
    the first entry is the differentiable Cholesky factor ``L_W`` (for Log-Det SNR).
    Otherwise it is regularized ``N`` itself and ``L_T`` is detached because MMSE-LW
    uses a closed-form backward.
    """
    sigma_w_base, c_bd, s_b, eps_scale, metrics = _cluster_lw_covariances(
        views, shrink=shrink, chol_floor_abs=chol_floor_abs
    )
    noise, l_t, metrics = _factor_anova_cholesky(
        sigma_w_base,
        s_b,
        eps_scale,
        metrics,
        factor_noise=factor_noise,
        chol_floor_rel=chol_floor_rel,
        max_chol_retries=max_chol_retries,
    )
    return noise, c_bd, s_b, l_t, metrics


def _sym_cholesky(mat: torch.Tensor) -> torch.Tensor:
    return torch.linalg.cholesky(0.5 * (mat + mat.mT))


def _congruence_upper(l_t: torch.Tensor, inner: torch.Tensor) -> torch.Tensor:
    """Compute ``L_T^{-T} inner L_T^{-1}`` via two upper-triangular solves."""
    half = torch.linalg.solve_triangular(l_t.mT, inner, upper=True)
    return torch.linalg.solve_triangular(l_t.mT, half.mT, upper=True)


def _congruence_lower(l_t: torch.Tensor, inner: torch.Tensor) -> torch.Tensor:
    """Compute ``L_T^{-1} inner L_T^{-T}`` via two lower-triangular solves."""
    half = torch.linalg.solve_triangular(l_t, inner, upper=False)
    return torch.linalg.solve_triangular(l_t, half.mT, upper=False)


class _NoiseFraction(torch.autograd.Function):
    """tr(T^-1 N) / D for T = N + (C^T C)/B = L_T L_T^T with one Cholesky factor.

    Forward evaluates the Pillai identity ``1 - ||L_T^-1 C^T||_F^2 / (B D)``
    (exact ``1.0`` when ``C = 0`` even for ill-conditioned ``N``), falling back
    to the symmetric PSD trace ``tr(L_T^-1 N L_T^-T) / D`` only when the centered
    rank floor ``1 - (B - 1) / D`` is below ``2e-3`` (or ``B > D``) and the Pillai
    value drops below ``1e-3``.

    Closed-form backward uses the un-squared centroid factor ``U = T^-1 C^T``:
      - ``dL/dN = (U U^T) / (B D)`` (avoids ``I - F`` cancellation and roundoff
        amplification from squared ``S_B``),
      - ``dL/dC = -(2 / (B D)) (T^-1 N U)^T`` for ``B <= D`` (``O(B D^2)``, no
        ``D x D`` factorization in first-order backward) or
        ``(2 / B) C (-L_T^-T (L_T^-1 N L_T^-T) L_T^-1 / D)`` for ``B > D``.
    Under ``create_graph=True``, ``L_T`` is refactored differentiably from the
    symmetrized total covariance. Note: ``setup_context`` and ``jvp`` are not
    implemented, so ``torch.func`` transforms and forward-mode AD are unsupported
    on this path (reverse-mode and reverse-over-reverse are supported).
    """

    @staticmethod
    def forward(ctx, noise: torch.Tensor, c_bd: torch.Tensor, l_t: torch.Tensor) -> torch.Tensor:
        bsz, dim = c_bd.shape
        y_db = torch.linalg.solve_triangular(l_t, c_bd.mT, upper=False)
        pillai = 1.0 - (y_db * y_db).sum() / float(bsz * dim)
        # Skip the host sync whenever the rank floor 1 - (B - 1) / D exceeds 2e-3.
        can_be_tiny = (bsz > dim) or (float(dim - (bsz - 1)) < 2e-3 * float(dim))
        if can_be_tiny and pillai.item() < 1e-3:
            loss = _congruence_lower(l_t, noise).trace() / float(dim)
        else:
            loss = pillai
        ctx.save_for_backward(noise, c_bd, l_t, y_db)
        return loss

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        noise, c_bd, l_t, y_db = ctx.saved_tensors
        bsz, dim = c_bd.shape
        denom = float(bsz * dim)
        if torch.is_grad_enabled():
            s_b = (c_bd.mT @ c_bd) / float(bsz)
            s_b = 0.5 * (s_b + s_b.mT)
            l_t_diff = _sym_cholesky(noise + s_b)
            u_db = torch.cholesky_solve(c_bd.mT, l_t_diff, upper=False)
            grad_n = (u_db @ u_db.mT) / denom
            if bsz <= dim:
                w_db = torch.cholesky_solve(noise @ u_db, l_t_diff, upper=False)
                grad_c = (-2.0 / denom) * w_db.mT
            else:
                grad_sb = -_congruence_upper(l_t_diff, _congruence_lower(l_t_diff, noise)) / float(dim)
                grad_c = (2.0 / float(bsz)) * (c_bd @ grad_sb)
        else:
            u_db = torch.linalg.solve_triangular(l_t.mT, y_db, upper=True)
            grad_n = (u_db @ u_db.mT) / denom
            if bsz <= dim:
                w_db = torch.cholesky_solve(noise @ u_db, l_t, upper=False)
                grad_c = (-2.0 / denom) * w_db.mT
            else:
                grad_sb = -_congruence_upper(l_t, _congruence_lower(l_t, noise)) / float(dim)
                grad_c = (2.0 / float(bsz)) * (c_bd @ grad_sb)
        return grad * grad_n, grad * grad_c, None


def _shrunk_mmse_woodbury(
    views: torch.Tensor,
    *,
    shrink: bool = True,
    chol_floor_rel: float = 1e-12,
    chol_floor_abs: float = 1e-30,
    max_chol_retries: int = 8,
    max_alpha_lw: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Row-space MMSE-LW in the Helmert contrast basis (zero D x D matrices).

    Computes cluster Ledoit-Wolf shrinkage via ``||Sigma_W||_F^2 = ||X X^T||_F^2``
    and solves the reduced Woodbury Gram system ``G = R R^T + beta I`` with
    ``R = [sqrt(1 - alpha_lw) * X; Y]`` and ``beta = alpha_lw * mu_w + eps``.
    When ``alpha_lw == 1`` (common late in training or on degenerate inputs),
    ``R`` reduces to ``Y`` alone, requiring only a ``(B - 1) x (B - 1)`` Cholesky.
    """
    n_views, bsz, dim = views.shape
    z64 = views.to(dtype=torch.float64)
    z64 = z64 - z64[:1, :1].detach()

    q_v = _build_helmert_matrix(n_views, device=z64.device, dtype=torch.float64)
    q_b = _build_helmert_matrix(bsz, device=z64.device, dtype=torch.float64)

    n_w = bsz * (n_views - 1)
    n_b = bsz - 1
    u_wb = torch.einsum("vk,vbd->bkd", q_v, z64) / math.sqrt(float(n_w))  # (B, V-1, D)
    u_w = u_wb.reshape(n_w, dim)
    z_bar = z64.mean(dim=0)
    u_b = (q_b.T @ z_bar) / math.sqrt(float(bsz))  # (B-1, D)

    mu_w = (u_w * u_w).sum() / float(dim)
    mu_det = mu_w.detach()
    eps_scale = torch.clamp(mu_w, min=float(chol_floor_abs))

    g_ww: torch.Tensor | None = None
    if shrink:
        g_ww = u_w @ u_w.T  # computed once and reused in the non-full-shrink Gram block
        w_frob_sq = g_ww.detach().square().sum()
        u_wb_det = u_wb.detach()
        gram_b = torch.bmm(u_wb_det, u_wb_det.transpose(1, 2))  # (B, V-1, V-1)
        mean_wb_frob_sq = float(bsz) * gram_b.square().sum()

        delta_sq = (w_frob_sq - float(dim) * mu_det.square()).clamp_min(0.0)
        pi_cluster = (mean_wb_frob_sq - w_frob_sq).clamp_min(0.0) / float(bsz - 1)
        delta_tol = (1e-24 * float(dim) * mu_det.square()).clamp_min(1e-60)
        deg_mask = (delta_sq <= delta_tol) | (mu_det <= chol_floor_abs)
        alpha_lw = torch.where(
            deg_mask,
            torch.ones((), device=z64.device, dtype=torch.float64),
            (pi_cluster / delta_sq.clamp_min(1e-60)).clamp(0.0, 1.0),
        )
        if max_alpha_lw is not None:
            alpha_lw = alpha_lw.clamp_max(float(max_alpha_lw))
    else:
        alpha_lw = torch.zeros((), device=z64.device, dtype=torch.float64)

    full_shrink = bool((alpha_lw >= 1.0).item())
    if full_shrink:
        gram = u_b @ u_b.T
        n_rows = n_b
        sel_offset = 0
    else:
        if g_ww is None:
            g_ww = u_w @ u_w.T
        one_minus_a = (1.0 - alpha_lw).clamp_min(0.0)
        w_scale = torch.sqrt(one_minus_a)
        g_wb = w_scale * (u_w @ u_b.T)
        g_bb = u_b @ u_b.T
        gram = torch.cat(
            [
                torch.cat([one_minus_a * g_ww, g_wb], dim=1),
                torch.cat([g_wb.T, g_bb], dim=1),
            ],
            dim=0,
        )
        n_rows = n_w + n_b
        sel_offset = n_w
    gram = 0.5 * (gram + gram.T)
    eye_n = torch.eye(n_rows, device=z64.device, dtype=torch.float64)

    jitter_rel = float(chol_floor_rel)
    n_tries = int(max_chol_retries) + 1
    beta = alpha_lw * mu_w + jitter_rel * eps_scale
    gram_max_diag = float(torch.diagonal(gram.detach()).max().clamp_min(0.0).item())
    # Guard against silent fp64 pivot absorption ONLY when beta is at/below fp64 roundoff
    # of gram (e.g. exact zero noise mu_w = 0, beta = 1e-42 << 2.2e-16 * max_diag(Y Y^T));
    # when beta > 1e-15 * gram_max_diag (e.g. 1e-7 view noise), Cholesky resolves beta cleanly.
    if full_shrink and gram_max_diag > 0.0 and float(beta.detach().item()) <= 1e-15 * gram_max_diag:
        eigs = torch.linalg.eigvalsh(gram)
        eigs_clean = torch.where(eigs > 1e-14 * gram_max_diag, eigs, torch.zeros_like(eigs))
        tr_term = (beta / (eigs_clean + beta)).sum()
        loss64 = 1.0 - float(n_b) / float(dim) + tr_term / float(dim)
        metrics = {
            "mu_w": mu_det.to(dtype=torch.float32),
            "alpha_lw": alpha_lw.detach().to(dtype=torch.float32),
            "chol_retry_count": torch.zeros((), device=z64.device, dtype=torch.float32),
        }
        return loss64.to(dtype=torch.float32), metrics

    l_g = eye_n
    retry_count = 0
    for attempt in range(n_tries + 1):
        last = attempt == n_tries
        eps = 1e-4 * eps_scale + 1e-6 if last else jitter_rel * eps_scale
        beta = alpha_lw * mu_w + eps
        l_g, info_g = torch.linalg.cholesky_ex(gram + beta * eye_n, check_errors=last)
        if not bool((info_g != 0).item()):
            retry_count = attempt
            break
        jitter_rel *= 10.0

    e_b_sel = eye_n[:, sel_offset:]
    sol_b = torch.linalg.solve_triangular(l_g, e_b_sel, upper=False)
    tr_bb = (sol_b * sol_b).sum()
    loss64 = 1.0 - float(n_b) / float(dim) + (beta / float(dim)) * tr_bb

    metrics = {
        "mu_w": mu_det.to(dtype=torch.float32),
        "alpha_lw": alpha_lw.detach().to(dtype=torch.float32),
        "chol_retry_count": torch.tensor(float(retry_count), device=z64.device, dtype=torch.float32),
    }
    return loss64.to(dtype=torch.float32), metrics


def _unshrunk_mmse_woodbury(
    views: torch.Tensor,
    *,
    chol_floor_rel: float = 1e-12,
    chol_floor_abs: float = 1e-30,
    max_chol_retries: int = 8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Unshrunk MMSE in the Helmert contrast basis when ``B * V - 1 <= D``."""
    return _shrunk_mmse_woodbury(
        views,
        shrink=False,
        chol_floor_rel=chol_floor_rel,
        chol_floor_abs=chol_floor_abs,
        max_chol_retries=max_chol_retries,
    )


class MMSELWLoss(nn.Module):
    """MMSE-LW: Zero-sweep covariance-SNR loss (Pillai's trace + cluster Ledoit-Wolf shrinkage).

    Provenance: ``[Our formulation]`` combining classical MANOVA Pillai's trace
    (Pillai 1955; DeepLDA, Dorfer et al. ICLR 2016) with object-clustered
    Ledoit-Wolf (2004) shrinkage on the within-view covariance ``Sigma_W`` only.

    Minimizes the bounded noise-to-total-variance fraction across dimensions:
      ``L = (1 / D) * tr((Sigma_W_tilde + S_B)^{-1} Sigma_W_tilde) in (0, 1]``
    with no balance weight ``lambda``. Both covariance ratios are scale invariant
    when noise and total scale together. Absolute floors can break this.
    MMSE is at least 1 - rank(S_B) / D, with rank(S_B) <= B - 1 even with shrinkage.
    Identical centroids give MMSE 1, Log-Det SNR 0 and zero first derivatives
    on a smooth branch with inactive log clamps.
    Positive alpha_lw * mu_w makes the noise positive definite even without jitter.

    Optional experimental controls (defaults keep legacy behavior bit-for-bit):
      - ``ema_w_decay`` (float in ``[0, 1)``, default ``0.0``): when positive, tracks a
        detached scale-normalized EMA of ``Sigma_W / mu_W`` (updated *after* each
        training forward pass to avoid same-batch noise contamination) and shrinks
        ``Sigma_W`` toward the EMA anisotropic noise shape blended with a finite-step
        variance-scaled isotropic floor ``alpha_ema``.
      - ``max_alpha_lw`` (optional float in ``[0, 1]``): upper clamp on ``alpha_lw``
        for diagnostic comparisons against EMA anisotropic memory.

    What we changed & why (hyperparameters removed):
      - Replaced additive invariance + covariance penalties (which need a balance
        weight ``lambda``) with a single dimensionless SNR ratio in ``(0, 1]`` so
        easy high-SNR directions saturate naturally without tuning ``lambda``.
      - Added analytical object-clustered Ledoit-Wolf-style shrinkage on ``Sigma_W``
        only (detached ``alpha_lw``, differentiable ``mu_w``) to eliminate tuning a
        statistical ridge penalty. Keep jitter since ``shrink=True`` still allows
        zero alpha_lw (identical anisotropic scatters) or zero mu_w (duplicate views).

    Solver selection (``solver="auto" | "dense" | "row"``):
      - ``"auto"`` (default): uses exact ``fp64`` Row-Space Shrunk Woodbury (zero ``D x D``
        allocation) when ``ema_w_decay == 0`` and ``(V * B - 1) <= D // 2`` (or ``<= D``
        for ``shrink=False``), falling back to dense ``fp64`` Cholesky otherwise. On H100
        80GB (measured up to ``V * B - 1 <= 511``), Woodbury runs in ``2.00–3.20 ms`` across
        ``D = 256..8192`` (``3.8x–16.4x`` over dense ``fp64`` at ``D = 4096–8192``). When
        ``solver="auto"`` falls back to dense ``O(D^3)`` Cholesky at ``D >= 1024`` and
        ``warn_dense_fallback=True`` (default), a one-time ``RuntimeWarning`` is emitted
        on rank 0 explaining the fallback reason; pass ``solver="dense"`` or
        ``warn_dense_fallback=False`` to silence it.

    Recommended default for:
      - Pretrained / warm-start encoders, tokenized text, ``LayerNorm`` projectors,
        small batches (``B <= 32``), and wide projectors (``D = 1024..8192`` via
        Row-Space Shrunk Woodbury when ``V * B - 1 <= D // 2``).
    """

    warn_dense_fallback: bool = True
    _warned_dense_fallback: bool = False

    def __init__(
        self,
        *,
        shrink: bool = True,
        chol_floor_rel: float = 1e-12,
        chol_floor_abs: float = 1e-30,
        max_chol_retries: int = 8,
        sync_dist: bool = False,
        process_group: Any | None = None,
        ema_w_decay: float = 0.0,
        max_alpha_lw: float | None = None,
        solver: str = "auto",
        warn_dense_fallback: bool = True,
    ) -> None:
        super().__init__()
        if not (0.0 <= float(ema_w_decay) < 1.0):
            raise ValueError(f"ema_w_decay must be in [0, 1), got {ema_w_decay}")
        if max_alpha_lw is not None and not (0.0 <= float(max_alpha_lw) <= 1.0):
            raise ValueError(f"max_alpha_lw must be in [0, 1], got {max_alpha_lw}")
        if float(ema_w_decay) > 0.0 and sync_dist:
            raise ValueError("ema_w_decay > 0 is not supported with sync_dist=True")
        if max_alpha_lw is not None and sync_dist:
            raise ValueError("max_alpha_lw is not supported with sync_dist=True")
        solver_key = str(solver).strip().lower()
        if solver_key not in ("auto", "dense", "row"):
            raise ValueError(f"solver must be 'auto', 'dense', or 'row', got {solver!r}")
        if solver_key == "row" and float(ema_w_decay) > 0.0:
            raise ValueError("solver='row' is not supported with ema_w_decay > 0")
        self.shrink = bool(shrink)
        self.chol_floor_rel = float(chol_floor_rel)
        self.chol_floor_abs = float(chol_floor_abs)
        self.max_chol_retries = int(max_chol_retries)
        self.sync_dist = bool(sync_dist)
        self.process_group = process_group
        self.ema_w_decay = float(ema_w_decay)
        self.max_alpha_lw = None if max_alpha_lw is None else float(max_alpha_lw)
        self.solver = solver_key
        self.warn_dense_fallback = bool(warn_dense_fallback)
        self._warned_dense_fallback = False
        self.register_buffer("ema_shape_w", torch.empty(0, 0, dtype=torch.float64))
        self.register_buffer("ema_steps", torch.zeros((), dtype=torch.long))

    def _maybe_warn_dense_fallback(
        self,
        *,
        n_views: int,
        bsz: int,
        dim: int,
        reason: str,
        is_dist: bool = False,
        rank: int = 0,
    ) -> None:
        """Emit a once-per-instance RuntimeWarning when solver='auto' falls back to dense at D >= 1024."""
        if self.solver != "auto" or not self.warn_dense_fallback or self._warned_dense_fallback:
            return
        if dim < 1024:
            return
        # Gate on rank 0 in both sync_dist=True and initialized DDP sync_dist=False runs.
        if is_dist:
            if rank != 0:
                return
        elif dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return

        vb_m1 = n_views * bsz - 1
        scope = "global " if is_dist else ""
        if reason == "ema":
            detail = f"ema_w_decay={self.ema_w_decay:g} > 0 requires dense D×D EMA tracking"
            advice = (
                "set ema_w_decay=0.0 to allow Row-Space Shrunk Woodbury, or pass "
                "solver='dense' / warn_dense_fallback=False to silence this warning"
            )
        elif reason == "dist_bandwidth":
            detail = (
                f"DDP padded all-gather bandwidth exceeds packed-scatter all-reduce "
                f"(V={n_views}, {scope}B={bsz}, V*B-1={vb_m1}, D={dim})"
            )
            advice = (
                "pass solver='row' to force row-space Woodbury if compute dominates bandwidth, "
                "or pass solver='dense' / warn_dense_fallback=False to silence this warning"
            )
        elif reason == "mid_range":
            detail = (
                f"{scope}V*B-1={vb_m1} exceeds the shrunk auto threshold D//2={dim // 2} "
                f"(V={n_views}, {scope}B={bsz}, D={dim})"
            )
            advice = (
                "you may pass solver='row' to test row-space Woodbury while V*B-1 <= D, "
                "or pass solver='dense' / warn_dense_fallback=False to silence this warning"
            )
        else:
            detail = (
                f"{scope}V*B-1={vb_m1} > D={dim} (V={n_views}, {scope}B={bsz}), so dense O(D^3) "
                "is asymptotically smaller than row-space O((V*B)^3)"
            )
            advice = (
                "reduce projector width D or use an O(D) loss (e.g. CCPRLoss) if step time is "
                "high, or pass solver='dense' / warn_dense_fallback=False to silence this warning"
            )

        self._warned_dense_fallback = True
        warnings.warn(
            f"MMSELWLoss: solver='auto' fell back to dense fp64 O(D^3) Cholesky at D={dim} "
            f"because {detail}; {advice}.",
            RuntimeWarning,
            stacklevel=3,
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        key = prefix + "ema_shape_w"
        if key in state_dict and state_dict[key].shape != self.ema_shape_w.shape:
            self.ema_shape_w = self.ema_shape_w.new_empty(state_dict[key].shape)
        # Backward compatibility when loading legacy MMSELWLoss checkpoints without EMA buffers.
        steps_key = prefix + "ema_steps"
        if key not in state_dict and steps_key not in state_dict:
            state_dict = dict(state_dict)
            state_dict[key] = self.ema_shape_w.detach().clone()
            state_dict[steps_key] = self.ema_steps.detach().clone()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _ema_or_capped_covariances(
        self,
        views: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Scale-equivariant EMA shrinkage target and/or alpha_lw clamp path."""
        n_views, bsz, dim = views.shape
        z64 = views.to(dtype=torch.float64)
        z64 = z64 - z64[:1, :1].detach()
        z_bar = z64.mean(dim=0)
        z_grand = z_bar.mean(dim=0, keepdim=True)

        e_vbd = z64 - z_bar.unsqueeze(0)
        e_bvd = e_vbd.transpose(0, 1).contiguous()
        e_flat = e_bvd.reshape(bsz * n_views, dim)
        sigma_w = (e_flat.T @ e_flat) / float(bsz * (n_views - 1))
        sigma_w = 0.5 * (sigma_w + sigma_w.T)

        c_bd = z_bar - z_grand
        s_b = (c_bd.T @ c_bd) / float(bsz)
        s_b = 0.5 * (s_b + s_b.T)

        mu_w = torch.diagonal(sigma_w).mean()
        mu_det = mu_w.detach()
        eye_d = torch.eye(dim, device=sigma_w.device, dtype=torch.float64)
        eps_scale = torch.clamp(mu_w, min=float(self.chol_floor_abs))

        if self.shrink:
            e_det = e_bvd.detach()
            gram_b = torch.bmm(e_det, e_det.transpose(1, 2))
            mean_wb_frob_sq = (gram_b * gram_b).sum(dim=(1, 2)).mean() / float((n_views - 1) ** 2)
            w_frob_sq = sigma_w.detach().square().sum()
            delta_sq = (w_frob_sq - float(dim) * mu_det.square()).clamp_min(0.0)
            pi_cluster = (mean_wb_frob_sq - w_frob_sq).clamp_min(0.0) / float(bsz - 1)
            delta_tol = (1e-24 * float(dim) * mu_det.square()).clamp_min(1e-60)
            deg_mask = (delta_sq <= delta_tol) | (mu_det <= self.chol_floor_abs)
            alpha_lw = torch.where(
                deg_mask,
                torch.ones((), device=sigma_w.device, dtype=torch.float64),
                (pi_cluster / delta_sq.clamp_min(1e-60)).clamp(0.0, 1.0),
            )
        else:
            pi_cluster = torch.zeros((), device=sigma_w.device, dtype=torch.float64)
            alpha_lw = torch.zeros((), device=sigma_w.device, dtype=torch.float64)

        if self.max_alpha_lw is not None:
            alpha_lw = alpha_lw.clamp_max(self.max_alpha_lw)

        alpha_ema = torch.ones((), device=sigma_w.device, dtype=torch.float64)
        ema_drift = torch.zeros((), device=sigma_w.device, dtype=torch.float64)

        if self.ema_w_decay > 0.0 and self.shrink:
            beta = self.ema_w_decay
            t_prev = int(self.ema_steps.item())
            if t_prev == 0 or self.ema_shape_w.shape != (dim, dim):
                target_shape = eye_d
                alpha_ema = torch.ones((), device=sigma_w.device, dtype=torch.float64)
            else:
                bias_corr = 1.0 - (beta**t_prev)
                s_hat = self.ema_shape_w / bias_corr
                s_hat = 0.5 * (s_hat + s_hat.T)
                r_ema = ((1.0 - beta) / (1.0 + beta)) * ((1.0 + (beta**t_prev)) / bias_corr)
                delta_ema_norm_sq = (s_hat.square().sum() - float(dim)).clamp_min(0.0)
                mu_sq_safe = mu_det.square().clamp_min(1e-60)
                pi_norm = pi_cluster / mu_sq_safe
                ema_deg = (delta_ema_norm_sq <= (1e-24 * float(dim))) | (mu_det <= self.chol_floor_abs)
                alpha_ema = torch.where(
                    ema_deg,
                    torch.ones((), device=sigma_w.device, dtype=torch.float64),
                    (r_ema * pi_norm / delta_ema_norm_sq.clamp_min(1e-60)).clamp(0.0, 1.0),
                )
                target_shape = (1.0 - alpha_ema) * s_hat + alpha_ema * eye_d

            sigma_w_base = (1.0 - alpha_lw) * sigma_w + alpha_lw * mu_w * target_shape

            if self.training and bool((mu_det > self.chol_floor_abs).item()):
                cur_shape = sigma_w.detach() / mu_det
                cur_shape = 0.5 * (cur_shape + cur_shape.T)
                if self.ema_shape_w.shape != (dim, dim) or t_prev == 0:
                    self.ema_shape_w = (1.0 - beta) * cur_shape
                    self.ema_steps.fill_(1)
                else:
                    prev_hat = self.ema_shape_w / (1.0 - (beta**t_prev))
                    self.ema_shape_w.mul_(beta).add_(cur_shape, alpha=(1.0 - beta))
                    self.ema_steps.add_(1)
                    new_hat = self.ema_shape_w / (1.0 - (beta ** int(self.ema_steps.item())))
                    ema_drift = (new_hat - prev_hat).norm() / prev_hat.norm().clamp_min(1e-12)
        else:
            sigma_w_base = (1.0 - alpha_lw) * sigma_w + alpha_lw * mu_w * eye_d

        metrics = {
            "mu_w": mu_w.detach().to(dtype=torch.float32),
            "alpha_lw": alpha_lw.detach().to(dtype=torch.float32),
            "alpha_ema": alpha_ema.detach().to(dtype=torch.float32),
            "ema_drift": ema_drift.detach().to(dtype=torch.float32),
        }
        return sigma_w_base, c_bd, s_b, eps_scale, metrics

    @compiler_disable
    def forward(
        self,
        views: torch.Tensor,
        *,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute MMSE-LW loss on projected views ``(V, B, D)``.

        When ``sync_dist=True`` inside an initialized process group with
        ``world_size > 1`` (and optional ``process_group``), synchronizes global
        within-view scatter, cluster dispersion, and object centroids across ranks
        so every rank evaluates the exact global single-Cholesky ``_NoiseFraction``
        objective (or global row-space Woodbury when ``solver='row'`` or under
        ``solver='auto'`` when ``V * B_glob - 1 <= D`` unshrunk or
        ``V * B_glob - 1 <= D // 2`` shrunk with lower gather bandwidth).
        Assumes all ``V`` views of each object reside on the same rank, standard DDP
        first-order training with identical per-rank loss weights (``create_graph=True``
        is unsupported when ``sync_dist=True``), and ``B_loc >= 1`` with ``B_glob >= 2``.
        """
        world_size, rank, group = _dist_state(self.sync_dist, self.process_group)
        dev_type = autocast_device_type(views)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            if world_size > 1:
                n_views, b_sizes, dim = _gather_and_validate_dist_meta(
                    views, shrink=self.shrink, solver=self.solver, group=group, world_size=world_size
                )
                b_glob = sum(b_sizes)
                use_row_dist = (
                    (self.solver == "row")
                    or (self.solver == "auto" and (not self.shrink) and (n_views * b_glob - 1) <= dim)
                    or (
                        self.solver == "auto"
                        and self.shrink
                        and (n_views * b_glob - 1) <= (dim // 2)
                        and (n_views - 1) * (world_size * max(b_sizes)) < (dim + 1) // 2
                    )
                )
                if use_row_dist:
                    views64_bvd = views.to(dtype=torch.float64).transpose(0, 1)
                    gathered_bvd = _DistAllGatherCat.apply(views64_bvd, tuple(b_sizes), rank, group)
                    loss, metrics = _shrunk_mmse_woodbury(
                        gathered_bvd.transpose(0, 1),
                        shrink=self.shrink,
                        chol_floor_rel=self.chol_floor_rel,
                        chol_floor_abs=self.chol_floor_abs,
                        max_chol_retries=self.max_chol_retries,
                        max_alpha_lw=self.max_alpha_lw,
                    )
                    return (loss, metrics) if return_metrics else loss

                if self.solver == "auto":
                    vb_glob_m1 = n_views * b_glob - 1
                    if self.shrink and vb_glob_m1 <= (dim // 2):
                        dist_reason = "dist_bandwidth"
                    elif self.shrink and vb_glob_m1 <= dim:
                        dist_reason = "mid_range"
                    else:
                        dist_reason = "vb_gt_d"
                    self._maybe_warn_dense_fallback(
                        n_views=n_views,
                        bsz=b_glob,
                        dim=dim,
                        reason=dist_reason,
                        is_dist=True,
                        rank=rank,
                    )

                sigma_w_base, c_bd_glob, s_b, eps_scale, metrics = _cluster_lw_covariances_dist(
                    views,
                    b_sizes=b_sizes,
                    rank=rank,
                    group=group,
                    gather_centroids=True,
                    shrink=self.shrink,
                    chol_floor_abs=self.chol_floor_abs,
                )
                assert c_bd_glob is not None
                noise, l_t, metrics = _factor_anova_cholesky(
                    sigma_w_base,
                    s_b,
                    eps_scale,
                    metrics,
                    factor_noise=False,
                    chol_floor_rel=self.chol_floor_rel,
                    max_chol_retries=self.max_chol_retries,
                )
                loss = _NoiseFraction.apply(noise, c_bd_glob, l_t).to(dtype=torch.float32)
                return (loss, metrics) if return_metrics else loss

            n_views, bsz, dim = validate_views(views)
            use_row_single = self.ema_w_decay == 0.0 and (
                (self.solver == "row")
                or (self.solver == "auto" and (not self.shrink) and (n_views * bsz - 1) <= dim)
                or (self.solver == "auto" and self.shrink and (n_views * bsz - 1) <= (dim // 2))
            )
            if use_row_single:
                loss, metrics = _shrunk_mmse_woodbury(
                    views,
                    shrink=self.shrink,
                    chol_floor_rel=self.chol_floor_rel,
                    chol_floor_abs=self.chol_floor_abs,
                    max_chol_retries=self.max_chol_retries,
                    max_alpha_lw=self.max_alpha_lw,
                )
                return (loss, metrics) if return_metrics else loss

            if self.solver == "auto":
                vb_m1 = n_views * bsz - 1
                if self.ema_w_decay > 0.0:
                    single_reason = "ema"
                elif self.shrink and vb_m1 <= dim:
                    single_reason = "mid_range"
                else:
                    single_reason = "vb_gt_d"
                self._maybe_warn_dense_fallback(
                    n_views=n_views,
                    bsz=bsz,
                    dim=dim,
                    reason=single_reason,
                    is_dist=False,
                    rank=0,
                )

            if self.ema_w_decay > 0.0 or self.max_alpha_lw is not None:
                sigma_w_base, c_bd, s_b, eps_scale, metrics = self._ema_or_capped_covariances(views)
                noise, l_t, metrics = _factor_anova_cholesky(
                    sigma_w_base,
                    s_b,
                    eps_scale,
                    metrics,
                    factor_noise=False,
                    chol_floor_rel=self.chol_floor_rel,
                    max_chol_retries=self.max_chol_retries,
                )
            else:
                noise, c_bd, _, l_t, metrics = _cluster_lw_anova_cholesky(
                    views,
                    factor_noise=False,
                    shrink=self.shrink,
                    chol_floor_rel=self.chol_floor_rel,
                    chol_floor_abs=self.chol_floor_abs,
                    max_chol_retries=self.max_chol_retries,
                )
            loss = _NoiseFraction.apply(noise, c_bd, l_t).to(dtype=torch.float32)

        return (loss, metrics) if return_metrics else loss


class NestedMMSELWLoss(nn.Module):
    """Single-Factorization Nested MMSE-LW with per-block isotropic cluster shrinkage.

    Provenance: ``[Our formulation]`` extending ``MMSELWLoss`` via the leading-principal
    Cholesky prefix identity (mechanically checked in ``lean/StableSSL/NestedMMSE.lean``):
    factoring ``T = N + S_B = L L^T`` once and solving ``Y = L^{-1} C^T`` once yields
    every prefix Pillai loss ``L_k = 1 - ||Y_{1:k}||_F^2 / (B k)`` via ``cumsum``.

    To prevent cross-block variance-stealing collapse, ``shared_shrinkage=True`` uses a
    per-block isotropic target ``T_blk = block_diag(mu_{W,1} I_{d_1}, ..., mu_{W,m} I_{d_m})``
    with exact Pythagorean distance ``delta^2 = ||Sigma_W||_F^2 - sum_b d_b mu_{W,b}^2``,
    preserving single-Cholesky execution and exact block-diagonal orthogonal + per-block
    scale invariance. Setting ``shared_shrinkage=False`` evaluates independent ``MMSELWLoss``
    per prefix (forwarding ``warn_dense_fallback``; when ``shared_shrinkage=True`` the
    shared Cholesky path is always dense, so ``warn_dense_fallback=True`` emits a one-time
    rank-0 warning if the largest prefix satisfies ``d_max >= 1024``).
    """

    warn_dense_fallback: bool = False
    _warned_dense_fallback: bool = False

    def __init__(
        self,
        *,
        prefixes: tuple[int, ...] | None = None,
        prefix_weighting: str = "trace",
        shared_shrinkage: bool = True,
        per_block_target: bool = True,
        shrink: bool = True,
        chol_floor_rel: float = 1e-12,
        chol_floor_abs: float = 1e-30,
        max_chol_retries: int = 8,
        warn_dense_fallback: bool = False,
    ) -> None:
        super().__init__()
        if prefixes is not None:
            if not prefixes:
                raise ValueError("prefixes must be non-empty")
            clean_p: tuple[int, ...] | None = tuple(int(k) for k in prefixes)
            if any(k < 1 for k in clean_p) or any(
                a >= b for a, b in zip(clean_p, clean_p[1:], strict=False)
            ):
                raise ValueError(
                    f"prefixes must be strictly increasing positive ints, got {prefixes}"
                )
        else:
            clean_p = None
        if prefix_weighting not in ("trace", "equal"):
            raise ValueError(
                f"prefix_weighting must be 'trace' or 'equal', got {prefix_weighting!r}"
            )
        self.prefixes = clean_p
        self.prefix_weighting = prefix_weighting
        self.shared_shrinkage = bool(shared_shrinkage)
        self.per_block_target = bool(per_block_target)
        self.shrink = bool(shrink)
        self.chol_floor_rel = float(chol_floor_rel)
        self.chol_floor_abs = float(chol_floor_abs)
        self.max_chol_retries = int(max_chol_retries)
        self.warn_dense_fallback = bool(warn_dense_fallback)
        self._warned_dense_fallback = False
        self._indep_loss = (
            MMSELWLoss(
                shrink=self.shrink,
                chol_floor_rel=self.chol_floor_rel,
                chol_floor_abs=self.chol_floor_abs,
                max_chol_retries=self.max_chol_retries,
                warn_dense_fallback=self.warn_dense_fallback,
            )
            if not self.shared_shrinkage
            else None
        )

    def _resolve_prefixes(self, dim: int) -> tuple[int, ...]:
        if self.prefixes is not None:
            if self.prefixes[-1] > dim:
                raise ValueError(
                    f"Largest prefix {self.prefixes[-1]} exceeds views dim D={dim}"
                )
            return self.prefixes
        raw = sorted({max(1, dim // 4), max(1, dim // 2), dim})
        return tuple(raw)

    def _prefix_weights(self, prefixes: tuple[int, ...]) -> list[float]:
        if self.prefix_weighting == "trace":
            s = float(sum(prefixes))
            return [float(k) / s for k in prefixes]
        inv = 1.0 / float(len(prefixes))
        return [inv for _ in prefixes]

    @compiler_disable
    def forward(
        self,
        views: torch.Tensor,
        *,
        return_metrics: bool = False,
        prefixes_override: tuple[int, ...] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute nested prefix MMSE-LW on ``views`` of shape ``(V, B, D)``."""
        dev_type = autocast_device_type(views)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            n_views, bsz, dim = validate_views(views)
            if prefixes_override is not None:
                clean_ov = tuple(int(k) for k in prefixes_override)
                if (
                    not clean_ov
                    or any(k < 1 for k in clean_ov)
                    or any(a >= b for a, b in zip(clean_ov, clean_ov[1:], strict=False))
                    or clean_ov[-1] > dim
                ):
                    raise ValueError(
                        f"Invalid prefixes_override={prefixes_override} for dim={dim}"
                    )
                prefixes = clean_ov
            else:
                prefixes = self._resolve_prefixes(dim)
            weights = self._prefix_weights(prefixes)
            metrics: dict[str, torch.Tensor] = {}

            if not self.shared_shrinkage:
                assert self._indep_loss is not None
                total_loss = views.new_zeros((), dtype=torch.float32)
                for k, w in zip(prefixes, weights, strict=True):
                    lk, mk = self._indep_loss(views[:, :, :k], return_metrics=True)
                    total_loss = total_loss + float(w) * lk
                    metrics[f"loss_p{k}"] = lk.detach()
                    if k == prefixes[-1]:
                        metrics["alpha_lw"] = mk["alpha_lw"]
                        metrics["mu_w"] = mk["mu_w"]
                        metrics["chol_retry_count"] = mk["chol_retry_count"]
                return (total_loss, metrics) if return_metrics else total_loss

            d_max = prefixes[-1]
            if (
                self.warn_dense_fallback
                and not self._warned_dense_fallback
                and d_max >= 1024
                and (not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0)
            ):
                self._warned_dense_fallback = True
                warnings.warn(
                    f"NestedMMSELWLoss(shared_shrinkage=True) runs dense fp64 O(D^3) Cholesky "
                    f"at largest prefix D={d_max}; pass shared_shrinkage=False to allow per-prefix "
                    "Row-Space Woodbury (when V*B-1 <= D/2) or warn_dense_fallback=False to silence.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            z64 = views[:, :, :d_max].to(dtype=torch.float64)
            z64 = z64 - z64[:1, :1].detach()
            z_bar = z64.mean(dim=0)
            z_grand = z_bar.mean(dim=0, keepdim=True)
            e_vbd = z64 - z_bar.unsqueeze(0)
            e_bvd = e_vbd.transpose(0, 1).contiguous()
            e_flat = e_bvd.reshape(bsz * n_views, d_max)
            sigma_w = (e_flat.T @ e_flat) / float(bsz * (n_views - 1))
            sigma_w = 0.5 * (sigma_w + sigma_w.T)

            c_bd = z_bar - z_grand
            s_b = (c_bd.T @ c_bd) / float(bsz)
            s_b = 0.5 * (s_b + s_b.T)

            diag_w = torch.diagonal(sigma_w)
            mu_w = diag_w.mean()
            mu_det = mu_w.detach()

            block_bounds: list[tuple[int, int]] = []
            prev = 0
            for k in prefixes:
                block_bounds.append((prev, k))
                prev = k

            if self.per_block_target:
                target_diag = torch.empty(d_max, device=sigma_w.device, dtype=torch.float64)
                inv_sqrt_blk = torch.empty(d_max, device=sigma_w.device, dtype=torch.float64)
                min_mu_b_det = torch.tensor(float("inf"), device=sigma_w.device, dtype=torch.float64)
                for b_idx, (lo, hi) in enumerate(block_bounds):
                    mu_b = diag_w[lo:hi].mean()
                    target_diag[lo:hi] = mu_b
                    mu_b_det = mu_b.detach()
                    min_mu_b_det = torch.minimum(min_mu_b_det, mu_b_det)
                    inv_sqrt_blk[lo:hi] = torch.rsqrt(mu_b_det.clamp_min(float(self.chol_floor_abs)))
                    metrics[f"mu_w_blk{b_idx}"] = mu_b_det.to(dtype=torch.float32)
                target_mat = torch.diag(target_diag)
                eps_vec = torch.clamp(target_diag, min=float(self.chol_floor_abs))
            else:
                target_diag = mu_w.expand(d_max)
                inv_sqrt_blk = None
                min_mu_b_det = mu_det
                target_norm_sq_det = float(d_max) * mu_det.square()
                target_mat = torch.diag(target_diag)
                eps_vec = torch.clamp(target_diag, min=float(self.chol_floor_abs))

            if self.shrink:
                if self.per_block_target and inv_sqrt_blk is not None:
                    # Estimate alpha_lw in block-standardized coordinates so independent positive
                    # per-block rescaling leaves alpha_lw and the nested loss strictly invariant.
                    e_det = e_bvd.detach() * inv_sqrt_blk.view(1, 1, d_max)
                    sw_norm = sigma_w.detach() * (inv_sqrt_blk[:, None] * inv_sqrt_blk[None, :])
                    gram_b = torch.bmm(e_det, e_det.transpose(1, 2))
                    mean_wb_frob_sq = (gram_b * gram_b).sum(dim=(1, 2)).mean() / float((n_views - 1) ** 2)
                    w_frob_sq = sw_norm.square().sum()
                    delta_sq = (w_frob_sq - float(d_max)).clamp_min(0.0)
                    pi_cluster = (mean_wb_frob_sq - w_frob_sq).clamp_min(0.0) / float(bsz - 1)
                    delta_tol = max(1e-24 * float(d_max), 1e-60)
                    deg_mask = (delta_sq <= delta_tol) | (min_mu_b_det <= self.chol_floor_abs)
                else:
                    e_det = e_bvd.detach()
                    gram_b = torch.bmm(e_det, e_det.transpose(1, 2))
                    mean_wb_frob_sq = (gram_b * gram_b).sum(dim=(1, 2)).mean() / float((n_views - 1) ** 2)
                    w_frob_sq = sigma_w.detach().square().sum()
                    delta_sq = (w_frob_sq - target_norm_sq_det).clamp_min(0.0)
                    pi_cluster = (mean_wb_frob_sq - w_frob_sq).clamp_min(0.0) / float(bsz - 1)
                    delta_tol = (1e-24 * target_norm_sq_det).clamp_min(1e-60)
                    deg_mask = (delta_sq <= delta_tol) | (mu_det <= self.chol_floor_abs)
                alpha_lw = torch.where(
                    deg_mask,
                    torch.ones((), device=sigma_w.device, dtype=torch.float64),
                    (pi_cluster / delta_sq.clamp_min(1e-60)).clamp(0.0, 1.0),
                )
            else:
                alpha_lw = torch.zeros((), device=sigma_w.device, dtype=torch.float64)

            sigma_w_base = (1.0 - alpha_lw) * sigma_w + alpha_lw * target_mat

            # True single-Cholesky execution: keep the first successful differentiable factor.
            jitter_rel = float(self.chol_floor_rel)
            n_tries = int(self.max_chol_retries) + 1
            used_attempt = 0
            l_t: torch.Tensor | None = None
            for attempt in range(n_tries + 1):
                last = attempt == n_tries
                eps_try = (1e-4 * eps_vec + 1e-6) if last else (jitter_rel * eps_vec)
                total = sigma_w_base + torch.diag(eps_try) + s_b
                l_try, info = torch.linalg.cholesky_ex(
                    0.5 * (total + total.T), check_errors=last
                )
                if int(info.item()) == 0 or last:
                    l_t = l_try
                    used_attempt = attempt
                    break
                jitter_rel *= 10.0

            assert l_t is not None
            y_db = torch.linalg.solve_triangular(l_t, c_bd.mT, upper=False)
            row_energy = (y_db * y_db).sum(dim=1)
            cum_energy = torch.cumsum(row_energy, dim=0)

            loss64 = torch.zeros((), device=sigma_w.device, dtype=torch.float64)
            for k, w in zip(prefixes, weights, strict=True):
                lk = 1.0 - cum_energy[k - 1] / float(bsz * k)
                loss64 = loss64 + float(w) * lk
                metrics[f"loss_p{k}"] = lk.detach().to(dtype=torch.float32)

            metrics["mu_w"] = mu_w.detach().to(dtype=torch.float32)
            metrics["alpha_lw"] = alpha_lw.detach().to(dtype=torch.float32)
            metrics["chol_retry_count"] = torch.tensor(
                float(used_attempt), device=sigma_w.device, dtype=torch.float32
            )
            loss = loss64.to(dtype=torch.float32)

        return (loss, metrics) if return_metrics else loss


class LogDetSNRLoss(nn.Module):
    """Log-Det SNR: Zero-sweep normalized log Wilks' Lambda + cluster Ledoit-Wolf shrinkage.

    Provenance: ``[Our formulation]`` combining classical Wilks' Lambda (Wilks 1932;
    related to W-MSE ``arXiv:2007.06346`` and CorInfoMax ``arXiv:2209.07999``) with
    object-clustered Ledoit-Wolf shrinkage on ``Sigma_W``.

    Minimizes:
      ``L = mean_i(log(max(L_W[ii], c)) - log(max(L_T[ii], c)))``
    with c = 1e-30. When the clamp is inactive this equals
    ``-log(det(T) / det(N)) / (2 D)`` for regularized noise N and total T.
    Without shrinkage, let k be the rank gained by adding S_B to Sigma_W.
    As jitter eps tends to zero, the ideal log ratio has leading term
    k * log(eps) / (2 D) plus a finite remainder, even at deficient rank.
    With shrinkage and identical views per object, the same formula holds for
    k = rank(S_B) since alpha_lw = 1 but mu_w = 0. Fixed jitter and the log
    clamp limit what is observable in PyTorch.
    It continues rewarding high-SNR directions logarithmically (unlike bounded
    ``MMSELWLoss``). Pairs especially well with train-fitted z-scoring or 2-crop
    augmentation-noise whitening for frozen k-NN readouts; watch gradient clipping
    on from-scratch image training.

    What we changed & why (hyperparameters removed):
      - Replaced additive invariance + log-det weights and a tuned statistical
        ridge penalty (as in CorInfoMax; related to W-MSE whitening) with a single
        dimensionless log-ratio + analytical object-clustered Ledoit-Wolf-style
        shrinkage on ``Sigma_W`` (retaining numerical Cholesky safeguards).
    """

    def __init__(
        self,
        *,
        shrink: bool = True,
        chol_floor_rel: float = 1e-12,
        chol_floor_abs: float = 1e-30,
        max_chol_retries: int = 8,
        sync_dist: bool = False,
        process_group: Any | None = None,
    ) -> None:
        super().__init__()
        self.shrink = bool(shrink)
        self.chol_floor_rel = float(chol_floor_rel)
        self.chol_floor_abs = float(chol_floor_abs)
        self.max_chol_retries = int(max_chol_retries)
        self.sync_dist = bool(sync_dist)
        self.process_group = process_group

    @compiler_disable
    def forward(
        self,
        views: torch.Tensor,
        *,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute Log-Det SNR loss on projected views ``(V, B, D)``.

        When ``sync_dist=True`` inside an initialized process group with
        ``world_size > 1`` (and optional ``process_group``), synchronizes packed
        ``Sigma_W``, shifted Chan-centered ``S_B``, and cluster dispersion across
        ranks (first-order DDP training only; ``create_graph=True`` unsupported).
        """
        world_size, rank, group = _dist_state(self.sync_dist, self.process_group)
        dev_type = autocast_device_type(views)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            if world_size > 1:
                _, b_sizes, _ = _gather_and_validate_dist_meta(
                    views, shrink=self.shrink, group=group, world_size=world_size
                )
                sigma_w_base, _, s_b, eps_scale, metrics = _cluster_lw_covariances_dist(
                    views,
                    b_sizes=b_sizes,
                    rank=rank,
                    group=group,
                    gather_centroids=False,
                    shrink=self.shrink,
                    chol_floor_abs=self.chol_floor_abs,
                )
                l_w, l_t, metrics = _factor_anova_cholesky(
                    sigma_w_base,
                    s_b,
                    eps_scale,
                    metrics,
                    factor_noise=True,
                    chol_floor_rel=self.chol_floor_rel,
                    max_chol_retries=self.max_chol_retries,
                )
            else:
                validate_views(views)
                l_w, _, _, l_t, metrics = _cluster_lw_anova_cholesky(
                    views,
                    factor_noise=True,
                    shrink=self.shrink,
                    chol_floor_rel=self.chol_floor_rel,
                    chol_floor_abs=self.chol_floor_abs,
                    max_chol_retries=self.max_chol_retries,
                )
            log_det_t = torch.log(torch.diagonal(l_t).clamp_min(1e-30)).mean()
            log_det_w = torch.log(torch.diagonal(l_w).clamp_min(1e-30)).mean()
            loss = (log_det_w - log_det_t).to(dtype=torch.float32)

        return (loss, metrics) if return_metrics else loss


def _fwht_ortho(x: torch.Tensor) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard transform along the last dimension (power-of-2 D)."""
    dim = int(x.shape[-1])
    if dim < 1 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Walsh-Hadamard transform requires power-of-2 dim, got {dim}")
    y = x
    prefix = x.shape[:-1]
    h = 1
    while h < dim:
        y = y.reshape(*prefix, dim // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*prefix, dim)
        h *= 2
    return y / math.sqrt(float(dim))


def _random_ortho_mix(
    z64: torch.Tensor,
    *,
    mix: str,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Apply an exact orthogonal per-step mixing matrix along the last dimension."""
    dim = int(z64.shape[-1])
    is_pow2 = dim > 0 and (dim & (dim - 1)) == 0
    use_hadamard = (mix == "hadamard") or (mix == "auto" and is_pow2)
    if use_hadamard:
        if not is_pow2:
            raise ValueError(f"mix='hadamard' requires power-of-2 dim, got {dim}")
        signs = (
            torch.randint(0, 2, (dim,), device=z64.device, generator=generator, dtype=torch.int64) * 2 - 1
        ).to(dtype=torch.float64)
        perm = torch.randperm(dim, device=z64.device, generator=generator)
        return _fwht_ortho(z64 * signs)[..., perm]
    # QR fallback for non-power-of-2 widths (O(D^3) per rotation; documented non-accelerated path).
    mat = torch.randn((dim, dim), device=z64.device, dtype=torch.float64, generator=generator)
    q, r = torch.linalg.qr(mat)
    diag = torch.diagonal(r)
    q = q * torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    return z64 @ q


class RandBlockMMSELWLoss(nn.Module):
    """Random-Orthogonal Disjoint-Block MMSE-LW (``fp64`` batched Cholesky core).

    Provenance: ``[Our formulation] [Experimental]`` applying per-step random orthogonal
    mixing (random Rademacher signs -> normalized Walsh-Hadamard -> random permutation,
    ``O(V B D log D)`` for power-of-2 ``D``, or QR fallback) and averaging exact
    cluster-shrunk ``MMSE-LW`` across ``G = D / block_dim`` disjoint blocks.

    Empirical status (``#81``):
      - **Text (``B = 32``, ``D in {256, 1024}``):** substantially worse than exact
        full-width ``MMSELWLoss`` (``-6.5`` to ``-33.0 pp`` novel R@1) with lower
        backbone and projector ``RankMe``.
      - **Vision (``ImageNette``, ``B = 32, D = 256, LN, 100 ep``):** small 2-seed
        linear-probe gain at ``block_dim = 32`` (``+1.08 pp`` ``last4`` / ``+1.32 pp``
        ``L12``) accompanied by lower ``BB/Proj RankMe``, higher early clipping, and
        slower steps.
      - **Recommendation:** for wide-``D`` efficiency, prefer exact
        ``MMSELWLoss(solver="auto")`` (Row-Space Shrunk Woodbury), which is both faster
        and exact up to ``D = 8192`` on H100. Single-process only (raises if
        ``sync_dist=True``).
    """

    def __init__(
        self,
        *,
        block_dim: int = 32,
        n_rotations: int = 1,
        mix: str = "auto",
        shrink: bool = True,
        chol_floor_rel: float = 1e-12,
        chol_floor_abs: float = 1e-30,
        max_chol_retries: int = 8,
    ) -> None:
        super().__init__()
        if int(block_dim) < 1:
            raise ValueError(f"block_dim must be >= 1, got {block_dim}")
        if int(n_rotations) < 1:
            raise ValueError(f"n_rotations must be >= 1, got {n_rotations}")
        mix_key = str(mix).strip().lower()
        if mix_key not in ("auto", "hadamard", "qr"):
            raise ValueError(f"mix must be 'auto', 'hadamard', or 'qr', got {mix!r}")
        self.block_dim = int(block_dim)
        self.n_rotations = int(n_rotations)
        self.mix = mix_key
        self.shrink = bool(shrink)
        self.chol_floor_rel = float(chol_floor_rel)
        self.chol_floor_abs = float(chol_floor_abs)
        self.max_chol_retries = int(max_chol_retries)

    def _batched_block_mmse(
        self, z_vbgd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate exact cluster-shrunk MMSE-LW in parallel over G blocks ``(V, B, G, d_g)``."""
        n_views, bsz, n_blocks, d_g = z_vbgd.shape
        # Shift per block by a detached reference view so constant inputs cancel identically.
        z_g = z_vbgd.permute(2, 0, 1, 3).contiguous()  # (G, V, B, d_g)
        z_g = z_g - z_g[:, :1, :1, :].detach()

        z_bar = z_g.mean(dim=1)  # (G, B, d_g)
        z_grand = z_bar.mean(dim=1, keepdim=True)  # (G, 1, d_g)
        c_g = z_bar - z_grand  # (G, B, d_g)
        s_b = torch.matmul(c_g.transpose(-1, -2), c_g) / float(bsz)  # (G, d_g, d_g)
        s_b = 0.5 * (s_b + s_b.transpose(-1, -2))

        e_g = z_g - z_bar.unsqueeze(1)  # (G, V, B, d_g)
        e_gbvd = e_g.permute(0, 2, 1, 3).contiguous()  # (G, B, V, d_g)
        e_flat = e_gbvd.reshape(n_blocks, bsz * n_views, d_g)
        sigma_w = torch.matmul(e_flat.transpose(-1, -2), e_flat) / float(bsz * (n_views - 1))
        sigma_w = 0.5 * (sigma_w + sigma_w.transpose(-1, -2))

        mu_w = torch.diagonal(sigma_w, dim1=-2, dim2=-1).mean(dim=-1)  # (G,)
        mu_det = mu_w.detach()
        if self.shrink:
            e_det = e_gbvd.detach()
            gram_b = torch.matmul(e_det, e_det.transpose(-1, -2))  # (G, B, V, V)
            mean_wb_frob_sq = gram_b.square().sum(dim=(-2, -1)).mean(dim=-1) / float((n_views - 1) ** 2)
            w_frob_sq = sigma_w.detach().square().sum(dim=(-2, -1))
            delta_sq = (w_frob_sq - float(d_g) * mu_det.square()).clamp_min(0.0)
            pi_cluster = (mean_wb_frob_sq - w_frob_sq).clamp_min(0.0) / float(bsz - 1)
            delta_tol = (1e-24 * float(d_g) * mu_det.square()).clamp_min(1e-60)
            deg_mask = (delta_sq <= delta_tol) | (mu_det <= self.chol_floor_abs)
            alpha_lw = torch.where(
                deg_mask,
                torch.ones_like(mu_det),
                (pi_cluster / delta_sq.clamp_min(1e-60)).clamp(0.0, 1.0),
            )
        else:
            alpha_lw = torch.zeros_like(mu_det)

        eye_g = torch.eye(d_g, device=z_g.device, dtype=torch.float64).unsqueeze(0)  # (1, d_g, d_g)
        alpha_v = alpha_lw.view(n_blocks, 1, 1)
        mu_v = mu_w.view(n_blocks, 1, 1)
        sigma_w_base = (1.0 - alpha_v) * sigma_w + (alpha_v * mu_v) * eye_g
        eps_scale = torch.clamp(mu_w, min=float(self.chol_floor_abs)).view(n_blocks, 1, 1)

        # Fast path attempt 0 differentiably; if any block fails, escalate per-block jitter
        # under no_grad() and factor ONCE cleanly with gradients (never torch.where over failed Cholesky).
        jitter_vec = torch.full((n_blocks, 1, 1), float(self.chol_floor_rel), device=z_g.device, dtype=torch.float64)
        noise = sigma_w_base + (jitter_vec * eps_scale) * eye_g
        l_try, info = torch.linalg.cholesky_ex(noise + s_b, check_errors=False)
        retry_counts = torch.zeros((n_blocks,), device=z_g.device, dtype=torch.float64)
        if bool((info == 0).all().item()):
            l_t = l_try
        else:
            n_tries = int(self.max_chol_retries) + 1
            fallback_mask = torch.zeros((n_blocks, 1, 1), device=z_g.device, dtype=torch.bool)
            active_fail = info != 0
            with torch.no_grad():
                sw_det = sigma_w_base.detach()
                sb_det = s_b.detach()
                es_det = eps_scale.detach()
                for attempt in range(1, n_tries + 1):
                    last = attempt == n_tries
                    if last:
                        fallback_mask = fallback_mask | active_fail.view(n_blocks, 1, 1)
                    else:
                        jitter_vec = torch.where(active_fail.view(n_blocks, 1, 1), jitter_vec * 10.0, jitter_vec)
                    eps_det = torch.where(fallback_mask, 1e-4 * es_det + 1e-6, jitter_vec * es_det)
                    _, info_det = torch.linalg.cholesky_ex(sw_det + eps_det * eye_g + sb_det, check_errors=last)
                    ok = info_det == 0
                    newly_ok = active_fail & ok
                    if bool(newly_ok.any().item()):
                        retry_counts = torch.where(
                            newly_ok, torch.full_like(retry_counts, float(attempt)), retry_counts
                        )
                        active_fail = active_fail & (~ok)
                    if not bool(active_fail.any().item()):
                        break
            eps_final = torch.where(fallback_mask, 1e-4 * eps_scale + 1e-6, jitter_vec * eps_scale)
            noise = sigma_w_base + eps_final * eye_g
            l_t = torch.linalg.cholesky(noise + s_b)

        y_gdb = torch.linalg.solve_triangular(l_t, c_g.transpose(-1, -2), upper=False)
        pillai = 1.0 - y_gdb.square().sum(dim=(-2, -1)) / float(bsz * d_g)  # (G,)

        can_be_tiny = (bsz > d_g) or (float(d_g - (bsz - 1)) < 2e-3 * float(d_g))
        if can_be_tiny and bool((pillai.detach() < 1e-3).any().item()):
            half = torch.linalg.solve_triangular(l_t, noise, upper=False)
            cong = torch.linalg.solve_triangular(l_t, half.transpose(-1, -2), upper=False)
            psd_trace = torch.diagonal(cong, dim1=-2, dim2=-1).sum(dim=-1) / float(d_g)
            block_losses = torch.where(pillai.detach() < 1e-3, psd_trace, pillai)
        else:
            block_losses = pillai

        return block_losses.mean(), mu_det.mean(), alpha_lw.detach().mean(), retry_counts.max()

    @compiler_disable
    def forward(
        self,
        views: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute RandBlock-MMSE-LW loss on projected views ``(V, B, D)``."""
        n_views, bsz, dim = validate_views(views)
        if dim <= self.block_dim:
            eff_block_dim = dim
            n_blocks = 1
        else:
            if dim % self.block_dim != 0:
                raise ValueError(
                    f"RandBlockMMSELWLoss requires D divisible by block_dim={self.block_dim} "
                    f"(or D <= block_dim), got D={dim}"
                )
            eff_block_dim = self.block_dim
            n_blocks = dim // eff_block_dim

        dev_type = autocast_device_type(views)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z64 = views.to(dtype=torch.float64)
            loss_acc = z64.new_zeros(())
            mu_acc = z64.new_zeros(())
            alpha_acc = z64.new_zeros(())
            retry_max = z64.new_zeros(())
            for _ in range(self.n_rotations):
                z_rot = (
                    _random_ortho_mix(z64, mix=self.mix, generator=generator)
                    if n_blocks > 1
                    else z64
                )
                z_blk = z_rot.reshape(n_views, bsz, n_blocks, eff_block_dim)
                l_r, mu_r, alpha_r, ret_r = self._batched_block_mmse(z_blk)
                loss_acc = loss_acc + l_r
                mu_acc = mu_acc + mu_r
                alpha_acc = alpha_acc + alpha_r
                retry_max = torch.maximum(retry_max, ret_r)

            inv_r = 1.0 / float(self.n_rotations)
            loss = (loss_acc * inv_r).to(dtype=torch.float32)

        if return_metrics:
            return loss, {
                "mu_w": (mu_acc * inv_r).detach().to(dtype=torch.float32),
                "alpha_lw": (alpha_acc * inv_r).detach().to(dtype=torch.float32),
                "chol_retry_count": retry_max.detach().to(dtype=torch.float32),
                "n_blocks": torch.tensor(float(n_blocks), device=views.device, dtype=torch.float32),
                "block_dim": torch.tensor(float(eff_block_dim), device=views.device, dtype=torch.float32),
            }
        return loss
