"""Predictive anti-collapse SSL losses operating on ``(pred, target)`` trajectory pairs.

Implements:
  - ``PredPillaiLWLoss`` [Our formulation]: Context-normalized / future-exclusive
    within-trajectory Pillai SNR with Ledoit-Wolf shrinkage on uncentered prediction
    residuals.

Classical & literature lineage:
  - Pillai (1955), MANOVA trace
  - Ledoit & Wolf (2004), well-conditioned linear covariance shrinkage
  - Wiskott & Sejnowski (2002), Slow Feature Analysis (SFA)
  - Andrew et al. (2013), Deep Canonical Correlation Analysis (Deep CCA)
  - Mardt et al. (2018), VAMPnets; Clark et al. (2019), Dynamical Components Analysis (DCA)
  - Liu et al. (2026), TC-LeWM (`arXiv:2607.26924`) — contemporary motivation for
    within-trajectory residual regularization (`target_cov_mode="within"`) to prevent
    persistent-identity variance domination in predictive JEPAs

API & precision contract:
  - Separate two-argument predictive objective family registered in
    ``PREDICTIVE_LOSS_REGISTRY`` / ``build_predictive_loss`` (preserving the
    single-argument ``(V, B, D)`` contract of ``LOSS_REGISTRY``).
  - Accepts ``pred`` and ``target`` of shape ``(M, N_traj, D)`` where ``M >= 2``
    is the number of non-overlapping ``(context, future)`` pairs per trajectory and
    ``N_traj >= 1`` is the number of trajectories per batch (``N_traj >= 2`` when
    ``shrink_mode="cluster"`` or ``target_cov_mode="between"``).
  - Runs strictly in ``float64`` with AMP autocast and ``torch.compile`` disabled
    for numerical stability of the ``D x D`` Cholesky factorization, returning a
    ``float32`` scalar (or ``(loss, metrics)`` when ``return_metrics=True``).
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn

from ._common import autocast_device_type, compiler_disable

ShrinkMode = Literal["iid", "cluster"]
TargetCovMode = Literal["within", "between"]


def _sym_cholesky(mat: Tensor) -> Tensor:
    return torch.linalg.cholesky(0.5 * (mat + mat.mT))


def _congruence_upper(l_t: Tensor, inner: Tensor) -> Tensor:
    half = torch.linalg.solve_triangular(l_t.mT, inner, upper=True)
    return torch.linalg.solve_triangular(l_t.mT, half.mT, upper=True)


def _congruence_lower(l_t: Tensor, inner: Tensor) -> Tensor:
    half = torch.linalg.solve_triangular(l_t, inner, upper=False)
    return torch.linalg.solve_triangular(l_t, half.mT, upper=False)


class _PredNoiseFraction(torch.autograd.Function):
    """``tr(T^-1 N) / D`` for ``T = N + (F^T F) / divisor = L_T L_T^T`` with one Cholesky.

    Generalizes ``covariance_snr._NoiseFraction`` to an arbitrary positive scalar ``divisor``
    (e.g. ``N_traj * (M - 1)`` for unbiased within-trajectory covariance or ``N_traj - 1`` for
    between-trajectory covariance), independent of the row count of ``factor_fd``.
    """

    @staticmethod
    def forward(
        ctx,
        noise: Tensor,
        factor_fd: Tensor,
        l_t: Tensor,
        divisor: float,
        max_rank: int,
    ) -> Tensor:
        dim = factor_fd.shape[1]
        y_df = torch.linalg.solve_triangular(l_t, factor_fd.mT, upper=False)
        pillai = 1.0 - (y_df * y_df).sum() / (float(divisor) * float(dim))
        can_be_tiny = (max_rank >= dim) or (float(dim - max_rank) < 2e-3 * float(dim))
        if can_be_tiny and pillai.item() < 1e-3:
            loss = _congruence_lower(l_t, noise).trace() / float(dim)
        else:
            loss = pillai
        ctx.divisor = float(divisor)
        ctx.save_for_backward(noise, factor_fd, l_t, y_df)
        return loss

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor, None, None, None]:
        noise, factor_fd, l_t, y_df = ctx.saved_tensors
        n_rows, dim = factor_fd.shape
        divisor = float(ctx.divisor)
        denom = divisor * float(dim)
        if torch.is_grad_enabled():
            s_mat = (factor_fd.mT @ factor_fd) / divisor
            s_mat = 0.5 * (s_mat + s_mat.mT)
            l_t_diff = _sym_cholesky(noise + s_mat)
            u_df = torch.cholesky_solve(factor_fd.mT, l_t_diff, upper=False)
            grad_n = (u_df @ u_df.mT) / denom
            if n_rows <= dim:
                w_df = torch.cholesky_solve(noise @ u_df, l_t_diff, upper=False)
                grad_f = (-2.0 / denom) * w_df.mT
            else:
                grad_s = -_congruence_upper(l_t_diff, _congruence_lower(l_t_diff, noise)) / float(dim)
                grad_f = (2.0 / divisor) * (factor_fd @ grad_s)
        else:
            u_df = torch.linalg.solve_triangular(l_t.mT, y_df, upper=True)
            grad_n = (u_df @ u_df.mT) / denom
            if n_rows <= dim:
                w_df = torch.cholesky_solve(noise @ u_df, l_t, upper=False)
                grad_f = (-2.0 / denom) * w_df.mT
            else:
                grad_s = -_congruence_upper(l_t, _congruence_lower(l_t, noise)) / float(dim)
                grad_f = (2.0 / divisor) * (factor_fd @ grad_s)
        return grad * grad_n, grad * grad_f, None, None, None


def _compute_lw_alpha(
    sigma: Tensor,
    mean_unit_frob_sq: Tensor,
    n_units: int,
    *,
    chol_floor_abs: float,
) -> Tensor:
    """Analytical Ledoit-Wolf (2004) shrinkage intensity toward isotropic ``mu * I``."""
    dim = sigma.shape[0]
    mu_det = torch.diagonal(sigma).mean().detach()
    sig_frob_sq = sigma.detach().square().sum()
    delta_sq = (sig_frob_sq - float(dim) * mu_det.square()).clamp_min(0.0)
    pi_hat = (mean_unit_frob_sq - sig_frob_sq).clamp_min(0.0) / float(n_units - 1)

    delta_tol = (1e-24 * float(dim) * mu_det.square()).clamp_min(1e-60)
    deg_mask = (delta_sq <= delta_tol) | (mu_det <= chol_floor_abs)
    return torch.where(
        deg_mask,
        torch.ones((), device=sigma.device, dtype=torch.float64),
        (pi_hat / delta_sq.clamp_min(1e-60)).clamp(0.0, 1.0),
    )


def _cholesky_with_retry(
    sigma_pred_base: Tensor,
    s_target: Tensor,
    eps_scale: Tensor,
    *,
    eps_rel: float,
    max_chol_retries: int,
) -> tuple[Tensor, Tensor, int]:
    """Factorize ``T = sigma_pred_base + jitter * I + s_target`` in ``fp64`` with retry escalation."""
    dim = sigma_pred_base.shape[0]
    eye_d = torch.eye(dim, device=sigma_pred_base.device, dtype=torch.float64)
    scale = float(eps_rel)
    for attempt in range(int(max_chol_retries)):
        noise = sigma_pred_base + (scale * eps_scale) * eye_d
        total = noise + s_target
        total_sym = 0.5 * (total + total.mT)
        l_t, info = torch.linalg.cholesky_ex(total_sym.detach())
        if int(info.item()) == 0:
            return noise, l_t, attempt
        scale *= 10.0
    noise = sigma_pred_base + (scale * eps_scale) * eye_d
    total = noise + s_target
    l_t = _sym_cholesky(total.detach())
    return noise, l_t, int(max_chol_retries)


class PredPillaiLWLoss(nn.Module):
    """[Our formulation] Within-Trajectory Predictive Pillai SNR with Ledoit-Wolf shrinkage.

    Computes the bounded normalized Pillai noise fraction:
        ``L = (1 / D) * tr((Sigma_pred_tilde + eps * I + S_target)^{-1} (Sigma_pred_tilde + eps * I))``
    where ``Sigma_pred_tilde`` is the Ledoit-Wolf shrunk uncentered prediction-error second
    moment over ``N = M * N_traj`` non-overlapping ``(context, future)`` pairs and ``S_target``
    is the unbiased within-trajectory covariance of future targets across the ``M >= 2``
    windows per trajectory (or between-trajectory centroid covariance when
    ``target_cov_mode="between"`` for ablation).

    Important behavioral notes:
      - ``detach_target=False`` (default) provides live anti-collapse repulsion through
        ``S_target`` (encouraging full-rank within-trajectory target variance).
      - ``detach_target=True`` stops gradients through ``target`` (metric-reweighted EMA
        regression without intrinsic repulsive anti-collapse pressure).
      - ``shrink_mode="iid"`` (default) uses standard i.i.d. Ledoit-Wolf (2004) shrinkage on
        the ``N`` residual outer products (an i.i.d. approximation when windows within a
        trajectory are serially dependent). ``shrink_mode="cluster"`` clusters outer products
        by trajectory (``N_traj >= 2``). Both ``alpha_lw_iid`` and ``alpha_lw_cluster`` are
        reported in metrics when ``N_traj >= 2``.
    """

    def __init__(
        self,
        *,
        shrink: bool = True,
        shrink_mode: ShrinkMode = "iid",
        detach_target: bool = False,
        target_cov_mode: TargetCovMode = "within",
        eps_rel: float = 1e-6,
        chol_floor_abs: float = 1e-12,
        max_chol_retries: int = 8,
    ) -> None:
        super().__init__()
        if shrink_mode not in ("iid", "cluster"):
            raise ValueError(f"Expected shrink_mode in ('iid', 'cluster'), got {shrink_mode!r}")
        if target_cov_mode not in ("within", "between"):
            raise ValueError(
                f"Expected target_cov_mode in ('within', 'between'), got {target_cov_mode!r}"
            )
        if not (math.isfinite(eps_rel) and eps_rel > 0.0):
            raise ValueError(f"Expected finite eps_rel > 0, got {eps_rel!r}")
        if not (math.isfinite(chol_floor_abs) and chol_floor_abs > 0.0):
            raise ValueError(f"Expected finite chol_floor_abs > 0, got {chol_floor_abs!r}")
        if max_chol_retries < 1:
            raise ValueError(f"Expected max_chol_retries >= 1, got {max_chol_retries}")

        self.shrink = bool(shrink)
        self.shrink_mode: ShrinkMode = shrink_mode
        self.detach_target = bool(detach_target)
        self.target_cov_mode: TargetCovMode = target_cov_mode
        self.eps_rel = float(eps_rel)
        self.chol_floor_abs = float(chol_floor_abs)
        self.max_chol_retries = int(max_chol_retries)

    @compiler_disable
    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        *,
        return_metrics: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        if pred.ndim != 3 or target.ndim != 3:
            raise ValueError(
                f"Expected 3D tensors (M, N_traj, D), got pred={tuple(pred.shape)} "
                f"and target={tuple(target.shape)}"
            )
        if pred.shape != target.shape:
            raise ValueError(
                f"Shape mismatch: pred={tuple(pred.shape)} vs target={tuple(target.shape)}"
            )
        n_win, n_traj, dim = pred.shape
        if n_win < 2:
            raise ValueError(f"PredPillaiLWLoss requires M >= 2 windows per trajectory, got M={n_win}")
        if n_traj < 1:
            raise ValueError(f"Expected N_traj >= 1, got N_traj={n_traj}")
        if dim < 1:
            raise ValueError(f"Expected D >= 1, got D={dim}")
        if self.target_cov_mode == "between" and n_traj < 2:
            raise ValueError(
                f"target_cov_mode='between' requires N_traj >= 2 trajectories, got N_traj={n_traj}"
            )
        if self.shrink and self.shrink_mode == "cluster" and n_traj < 2:
            raise ValueError(
                f"shrink_mode='cluster' requires N_traj >= 2 trajectories, got N_traj={n_traj}"
            )

        dev_type = autocast_device_type(pred)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            p64 = pred.to(dtype=torch.float64)
            y64 = target.detach().to(dtype=torch.float64) if self.detach_target else target.to(
                dtype=torch.float64
            )

            # 1. Uncentered prediction-error second moment Sigma_pred = (E^T E) / N
            e_mnd = p64 - y64  # (M, N_traj, D)
            n_total = n_win * n_traj
            e_flat = e_mnd.reshape(n_total, dim)
            sigma_pred = (e_flat.mT @ e_flat) / float(n_total)
            sigma_pred = 0.5 * (sigma_pred + sigma_pred.mT)
            mu_pred = torch.diagonal(sigma_pred).mean()

            # 2. Analytical i.i.d. and trajectory-clustered Ledoit-Wolf shrinkage intensities
            need_iid = return_metrics or (self.shrink and self.shrink_mode == "iid")
            need_cluster = return_metrics or (self.shrink and self.shrink_mode == "cluster")
            if need_iid:
                e_det = e_flat.detach()
                mean_iid_frob_sq = e_det.square().sum(dim=1).square().mean()
                alpha_iid = _compute_lw_alpha(
                    sigma_pred,
                    mean_iid_frob_sq,
                    n_total,
                    chol_floor_abs=self.chol_floor_abs,
                )
            else:
                alpha_iid = torch.zeros((), device=p64.device, dtype=torch.float64)

            if need_cluster and n_traj >= 2:
                # Trajectory-clustered LW: W_i = (1/M) sum_m e_{i,m} e_{i,m}^T
                # ||W_i||_F^2 = ||E_i E_i^T||_F^2 / M^2 via (N_traj, M, M) Gram shortcut
                e_nmd = e_mnd.detach().transpose(0, 1)  # (N_traj, M, D)
                gram_nmm = torch.bmm(e_nmd, e_nmd.transpose(1, 2))
                mean_cluster_frob_sq = gram_nmm.square().sum(dim=(1, 2)).mean() / float(n_win * n_win)
                alpha_cluster = _compute_lw_alpha(
                    sigma_pred,
                    mean_cluster_frob_sq,
                    n_traj,
                    chol_floor_abs=self.chol_floor_abs,
                )
            else:
                alpha_cluster = alpha_iid

            if self.shrink:
                alpha_lw = alpha_iid if self.shrink_mode == "iid" else alpha_cluster
            else:
                alpha_lw = torch.zeros((), device=p64.device, dtype=torch.float64)

            eye_d = torch.eye(dim, device=p64.device, dtype=torch.float64)
            sigma_pred_base = (1.0 - alpha_lw) * sigma_pred + alpha_lw * mu_pred * eye_d

            # 3. Target scatter S_target with explicit unbiased divisor and cancellation-safe shift
            if self.target_cov_mode == "within":
                # Subtract detached per-trajectory reference so constant trajectories yield exact 0.0
                y_shifted = y64 - y64[:1, :, :].detach()
                y_centered = y_shifted - y_shifted.mean(dim=0, keepdim=True)
                factor_fd = y_centered.reshape(n_total, dim)
                divisor = float(n_traj * (n_win - 1))
                max_rank = int(n_traj * (n_win - 1))
            else:
                # Between-trajectory centroid covariance with global detached reference
                y_shifted = y64 - y64[:1, :1, :].detach()
                y_traj_mean = y_shifted.mean(dim=0)  # (N_traj, D)
                factor_fd = y_traj_mean - y_traj_mean.mean(dim=0, keepdim=True)
                divisor = float(n_traj - 1)
                max_rank = int(n_traj - 1)

            s_target = (factor_fd.mT @ factor_fd) / divisor
            s_target = 0.5 * (s_target + s_target.mT)
            mu_target_cov = torch.diagonal(s_target).mean()

            # 4. Relative jitter (scale-invariant above absolute floor) & single fp64 Cholesky
            eps_scale = torch.clamp(mu_pred + mu_target_cov, min=self.chol_floor_abs)
            noise, l_t, chol_retries = _cholesky_with_retry(
                sigma_pred_base,
                s_target,
                eps_scale,
                eps_rel=self.eps_rel,
                max_chol_retries=self.max_chol_retries,
            )
            loss64 = _PredNoiseFraction.apply(noise, factor_fd, l_t, divisor, max_rank)
            loss = loss64.to(dtype=torch.float32)

        if not return_metrics:
            return loss

        denom_trace = (mu_pred + mu_target_cov).detach()
        trace_ratio = torch.where(
            denom_trace > self.chol_floor_abs,
            mu_pred.detach() / denom_trace.clamp_min(self.chol_floor_abs),
            torch.ones((), device=p64.device, dtype=torch.float64),
        )
        metrics = {
            "mu_pred": mu_pred.detach().to(dtype=torch.float32),
            "mu_target_cov": mu_target_cov.detach().to(dtype=torch.float32),
            "alpha_lw": alpha_lw.detach().to(dtype=torch.float32),
            "alpha_lw_iid": alpha_iid.detach().to(dtype=torch.float32),
            "alpha_lw_cluster": alpha_cluster.detach().to(dtype=torch.float32),
            "trace_ratio": trace_ratio.to(dtype=torch.float32),
            "chol_retries": torch.tensor(float(chol_retries), device=p64.device, dtype=torch.float32),
        }
        return loss, metrics


PREDICTIVE_LOSS_REGISTRY: dict[str, type[nn.Module]] = {
    "pred_pillai_lw": PredPillaiLWLoss,
}


def build_predictive_loss(name: str, **kwargs) -> nn.Module:
    """Instantiate a two-argument predictive SSL loss by canonical name."""
    key = name.strip().lower()
    if key not in PREDICTIVE_LOSS_REGISTRY:
        valid = ", ".join(sorted(PREDICTIVE_LOSS_REGISTRY))
        raise ValueError(f"Unknown predictive loss {name!r}; valid options: {valid}")
    return PREDICTIVE_LOSS_REGISTRY[key](**kwargs)


__all__ = [
    "PREDICTIVE_LOSS_REGISTRY",
    "PredPillaiLWLoss",
    "ShrinkMode",
    "TargetCovMode",
    "build_predictive_loss",
]
