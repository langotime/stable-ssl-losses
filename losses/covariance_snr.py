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
  - Complexity: ``O(B V D^2 + B V^2 D + D^3)``. On full-rate ``fp64`` datacenter
    GPUs (measured on 1x H100 80GB, ``B=128, V=2, sync_dist=False``, fwd+bwd),
    single-Cholesky ``MMSELWLoss`` runs in ``1.90–4.96 ms`` up to ``D = 2048``
    (``11.74 ms`` at ``D = 4096``); on consumer GPUs (1/64 ``fp64``) or when
    keeping ``B`` small, keep ``D <= 512`` or use ``CCPRLoss`` / sliced objectives.
  - Optional ``sync_dist=True`` synchronizes exact global covariances and cluster
    shrinkage across DDP ranks with forward-only collectives (first-order autograd).
"""

from __future__ import annotations

import math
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


def _gather_and_validate_dist_meta(
    views: torch.Tensor,
    *,
    shrink: bool,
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

    local_meta = torch.tensor(
        [[ndim, n_views, bsz_loc, dim, int(shrink)]], device=views.device, dtype=torch.int64
    )
    all_meta = torch.empty((world_size, 5), device=views.device, dtype=torch.int64)
    dist.all_gather_into_tensor(all_meta, local_meta, group=group)
    rows = all_meta.tolist()

    for r, (nd_r, v_r, b_r, d_r, _) in enumerate(rows):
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

    ref_v, ref_d, ref_shrink = int(rows[0][1]), int(rows[0][3]), int(rows[0][4])
    for r, (_, v_r, _, d_r, sh_r) in enumerate(rows):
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


def _build_helmert_matrix(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build the (n, n-1) Helmert basis Q for n >= 1.

    Column k-1 contrasts the first k rows with row k (zero-based). Over the
    reals, Q.T @ Q = I and Q @ Q.T projects away the mean. Thus Q.T @ Z
    has the same feature Gram as Z - Z.mean(0), up to numerical roundoff.
    """
    q = torch.zeros((n, n - 1), device=device, dtype=dtype)
    for j in range(n - 1):
        k = j + 1
        denom = math.sqrt(float(k * (k + 1)))
        q[:k, j] = 1.0 / denom
        q[k, j] = -float(k) / denom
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


def _unshrunk_mmse_woodbury(
    views: torch.Tensor,
    *,
    chol_floor_rel: float = 1e-12,
    chol_floor_abs: float = 1e-30,
    max_chol_retries: int = 8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Unshrunk MMSE in the Helmert contrast basis when ``B * V - 1 <= D``.

    For positive jitter eps and b = B - 1 between-object rows, the correction
    to 1 - b/D is eps/D times the trailing b-by-b trace of (R R^T + eps I)^-1.
    This is positive before rounding at any rank. Full row rank of R makes it
    vanish as eps tends to zero. Dependent rows can leave a nonzero correction.
    """
    n_views, bsz, dim = views.shape
    z64 = views.to(dtype=torch.float64)
    q_v = _build_helmert_matrix(n_views, device=z64.device, dtype=torch.float64)
    q_b = _build_helmert_matrix(bsz, device=z64.device, dtype=torch.float64)

    n_w = bsz * (n_views - 1)
    n_b = bsz - 1
    u_w = torch.einsum("vk,vbd->bkd", q_v, z64).reshape(n_w, dim) / math.sqrt(float(n_w))
    z_bar = z64.mean(dim=0)
    u_b = (q_b.T @ z_bar) / math.sqrt(float(bsz))

    mu_w = (u_w * u_w).sum() / float(dim)
    eps_scale = torch.clamp(mu_w, min=float(chol_floor_abs))
    eps = float(chol_floor_rel) * eps_scale

    r_mat = torch.cat([u_w, u_b], dim=0)  # (BV - 1, D)
    n_rows = n_w + n_b
    gram = r_mat @ r_mat.T
    gram = 0.5 * (gram + gram.T)
    eye_n = torch.eye(n_rows, device=z64.device, dtype=torch.float64)

    l_g, info_g = torch.linalg.cholesky_ex(gram + eps * eye_n)
    retry_count = 0
    if int(info_g.item()) != 0:
        jitter = float(chol_floor_rel) * 10.0
        for attempt in range(1, int(max_chol_retries) + 1):
            l_g, info_g = torch.linalg.cholesky_ex(gram + (jitter * eps_scale) * eye_n)
            if int(info_g.item()) == 0:
                retry_count = attempt
                eps = jitter * eps_scale
                break
            jitter *= 10.0
        if int(info_g.item()) != 0:
            eps = 1e-4 * eps_scale + 1e-6
            l_g = torch.linalg.cholesky(gram + eps * eye_n)
            retry_count = int(max_chol_retries) + 1

    e_b_sel = eye_n[:, n_w:]
    sol_b = torch.linalg.solve_triangular(l_g, e_b_sel, upper=False)
    tr_bb = (sol_b * sol_b).sum()
    loss64 = 1.0 - float(n_b) / float(dim) + (eps / float(dim)) * tr_bb

    metrics = {
        "mu_w": mu_w.detach().to(dtype=torch.float32),
        "alpha_lw": torch.zeros((), device=z64.device, dtype=torch.float32),
        "chol_retry_count": torch.tensor(float(retry_count), device=z64.device, dtype=torch.float32),
    }
    return loss64.to(dtype=torch.float32), metrics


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

    Recommended default for:
      - Pretrained / warm-start encoders, tokenized text, ``LayerNorm`` projectors,
        and small batches (``B <= 32``) whenever projector width ``D <= 512``.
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
        ema_w_decay: float = 0.0,
        max_alpha_lw: float | None = None,
    ) -> None:
        super().__init__()
        if not (0.0 <= float(ema_w_decay) < 1.0):
            raise ValueError(f"ema_w_decay must be in [0, 1), got {ema_w_decay}")
        if max_alpha_lw is not None and not (0.0 <= float(max_alpha_lw) <= 1.0):
            raise ValueError(f"max_alpha_lw must be in [0, 1], got {max_alpha_lw}")
        if float(ema_w_decay) > 0.0 and sync_dist:
            raise ValueError("ema_w_decay > 0 is not supported with sync_dist=True")
        self.shrink = bool(shrink)
        self.chol_floor_rel = float(chol_floor_rel)
        self.chol_floor_abs = float(chol_floor_abs)
        self.max_chol_retries = int(max_chol_retries)
        self.sync_dist = bool(sync_dist)
        self.process_group = process_group
        self.ema_w_decay = float(ema_w_decay)
        self.max_alpha_lw = None if max_alpha_lw is None else float(max_alpha_lw)
        self.register_buffer("ema_shape_w", torch.empty(0, 0, dtype=torch.float64))
        self.register_buffer("ema_steps", torch.zeros((), dtype=torch.long))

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
        objective (or global Woodbury when ``shrink=False`` and ``V * B_glob - 1 <= D``).
        Assumes all ``V`` views of each object reside on the same rank, standard DDP
        first-order training with identical per-rank loss weights (``create_graph=True``
        is unsupported when ``sync_dist=True``), and ``B_loc >= 1`` with ``B_glob >= 2``.
        """
        world_size, rank, group = _dist_state(self.sync_dist, self.process_group)
        dev_type = autocast_device_type(views)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            if world_size > 1:
                n_views, b_sizes, dim = _gather_and_validate_dist_meta(
                    views, shrink=self.shrink, group=group, world_size=world_size
                )
                b_glob = sum(b_sizes)
                if (not self.shrink) and (n_views * b_glob - 1) <= dim:
                    views64_bvd = views.to(dtype=torch.float64).transpose(0, 1)
                    gathered_bvd = _DistAllGatherCat.apply(views64_bvd, tuple(b_sizes), rank, group)
                    loss, metrics = _unshrunk_mmse_woodbury(
                        gathered_bvd.transpose(0, 1),
                        chol_floor_rel=self.chol_floor_rel,
                        chol_floor_abs=self.chol_floor_abs,
                        max_chol_retries=self.max_chol_retries,
                    )
                    return (loss, metrics) if return_metrics else loss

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
            if (not self.shrink) and (n_views * bsz - 1) <= dim:
                loss, metrics = _unshrunk_mmse_woodbury(
                    views,
                    chol_floor_rel=self.chol_floor_rel,
                    chol_floor_abs=self.chol_floor_abs,
                    max_chol_retries=self.max_chol_retries,
                )
                return (loss, metrics) if return_metrics else loss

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
    per prefix.
    """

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
        self._indep_loss = (
            MMSELWLoss(
                shrink=self.shrink,
                chol_floor_rel=self.chol_floor_rel,
                chol_floor_abs=self.chol_floor_abs,
                max_chol_retries=self.max_chol_retries,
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
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute nested prefix MMSE-LW on ``views`` of shape ``(V, B, D)``."""
        dev_type = autocast_device_type(views)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            n_views, bsz, dim = validate_views(views)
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
