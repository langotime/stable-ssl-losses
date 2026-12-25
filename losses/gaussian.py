"""Family 3 — Gaussian distribution-matching multi-view SSL losses.

Implements:
  - ``SharedGaussianizationLoss`` [Adapted]: Single-term zero-lambda Gaussianization
    of L2-normalized view centroids (Zhao et al., Oct 2026, arXiv:2610.10299).
  - ``SIGRegLoss``                [Paper]:   Official LeJEPA Sketched Isotropic Gaussian
    Regularizer (Balestriero & LeCun, 2025, arXiv:2511.08544).
    Official repo: https://github.com/galilai-group/lejepa
  - ``VISRegLoss``                [Paper]:   Official Variance-Invariance-Sketching
    Regularization (Wu, Balestriero & Levine, 2026, arXiv:2606.02572).
    Official repo: https://github.com/altoslabs/visreg
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ._common import (
    autocast_device_type,
    compiler_disable,
    ep_quadrature,
    ep_u_statistic,
    mse_view_invariance,
    sliced_wasserstein_2,
    validate_views,
)


class SharedGaussianizationLoss(nn.Module):
    """Shared Gaussianization (multi-view unclamped U-statistic Epps-Pulley, ``fp64`` core).

    Provenance: ``[Adapted]`` from Zhao, Chen, Zhang, Zou & Che (Oct 2026),
    *Shared Gaussianization*, https://arxiv.org/abs/2610.10299 (Eq. 10 & Prop. 5).
    No official code repository was published at the time of writing.

    Adaptation notes & hyperparameters removed:
      - Extended Zhao et al. (2026) from 2 views to arbitrary ``V >= 2`` views:
        ``u_bar_b = mean_v(z_{v,b} / max(||z_{v,b}||, 1e-8))``, rescaled by an independent
        chi-distributed radius ``r_b = ||eta_b||_2`` (``eta_b ~ N(0, I_D)``), and
        tested via deterministic symmetric trapezoidal Epps-Pulley quadrature on
        ``[-t_max, t_max]`` with an **unclamped** off-diagonal U-statistic, fixed
        ``batch_scale = 1.0``, and isolated RNG streams.
      - Disagreement shrinks ``||u_bar_b||``, so one test targets alignment and
        spread with **zero ``lambda``**. Finite slices and knots cannot certify
        Gaussianity. Fixed knots and the unclamped U-statistic remove
        frequency-sampling tuning and match
        tuned ``SIGReg`` (``lambda = 0.02``) on balanced from-scratch images untuned.

    Optional loss-side batch centering & experimental per-channel standardization:
      - Default ``center_views=False, standardize_views=False`` preserves the published
        ``arXiv:2610.10299`` formulation and archived ``BatchNorm`` runs.
      - ``center_views=True`` subtracts the shared all-view local batch mean (after
        pre-shifting by a detached reference view for numerical cancellation safety)
        before L2 normalization. Recommended whenever pairing this loss with a
        ``LayerNorm`` or unnormalized (``norm="none"``) projector head: on 400-epoch
        ``ViT-S/8`` ``ImageNette`` (``B = 256``, 2 reused seeds), ``center_views=True``
        reaches ``88.93%`` (``LN``) and ``88.08%`` (``norm="none"``) on extended ``last4``
        L2 — leading ``MMSE-LW (LN)`` (``87.91%``) while trailing ``raw + BN`` (``90.10%``)
        by ``1.17–2.03 pp``; with ``BatchNorm``, ``center_views=True`` (``90.19%``) shows
        no detectable degradation vs. ``raw + BN``.
      - ``standardize_views=True`` (experimental opt-in; implies centering and silently
        overrides ``center_views=False``) further scales each channel by
        ``torch.rsqrt(var + std_eps_rel * var.mean() + 1e-16)`` in ``fp64``
        (default ``std_eps_rel=1e-4``). Because of the ``1e-16`` absolute floor and the
        shared ``var.mean()`` term, global positive scaling is approximately invariant when
        ``var.mean() >> 1e-16`` while independent per-channel scaling changes the shared
        floor (Lean 4's ``standardized_affine_invariant`` covers only the idealized
        zero-epsilon formula); weak-channel gradients are amplified up to the floor. In the
        400-epoch ``ImageNette`` suite (``#93``, inconclusive), ``standardize_views=True``
        accelerated early training (``~+1.5 pp`` at epoch 100) without a reliable 400-epoch
        gain across ``LN`` and ``norm="none"`` readouts, and did not close the remaining
        ``~1.0–1.3 pp`` gap to hidden ``BatchNorm``. Prefer ``center_views=True`` first.
      - Note: both options use **local-rank** batch statistics (coupling samples within the
        local batch and not synchronized across DDP ranks). Small-batch vision, long-tail
        vision, DDP, and long-horizon text remain untested for ``center_views=True``; on
        ``B = 32`` scratch text, ``center_views=True`` prevents collapse but remains far
        behind ``MMSELWLoss``.

    Recommended for:
      - Balanced images from scratch (``B >= 256``): use ``BatchNorm`` (raw or
        ``center_views=True``) for peak ``ImageNette`` accuracy without tuning ``lambda``,
        or pass ``center_views=True`` with ``LayerNorm`` / ``norm="none"`` heads when
        head-level ``BatchNorm`` is undesirable. Keep ``MMSELWLoss`` as the default for
        text, small batches (``B <= 32``), and short training budgets.
    """

    def __init__(
        self,
        *,
        num_slices: int = 1024,
        num_knots: int = 17,
        t_max: float = 3.0,
        slice_chunk_size: int = 256,
        center_views: bool = False,
        standardize_views: bool = False,
        std_eps_rel: float = 1e-4,
    ) -> None:
        super().__init__()
        if not (math.isfinite(float(std_eps_rel)) and float(std_eps_rel) > 0.0):
            raise ValueError(f"std_eps_rel must be finite and > 0, got {std_eps_rel}")
        self.num_slices = int(num_slices)
        self.num_knots = int(num_knots)
        self.t_max = float(t_max)
        self.slice_chunk_size = int(slice_chunk_size)
        self.center_views = bool(center_views)
        self.standardize_views = bool(standardize_views)
        self.std_eps_rel = float(std_eps_rel)
        t, phi, weights = self._build_quadrature(device=None)
        self.register_buffer("_t", t, persistent=False)
        self.register_buffer("_phi", phi, persistent=False)
        self.register_buffer("_weights", weights, persistent=False)

    def _build_quadrature(
        self, *, device: torch.device | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return ep_quadrature(
            self.num_knots, self.t_max, symmetric=True, dtype=torch.float64, device=device
        )

    def _get_quadrature(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Regenerate exact fp64 constants if a caller invoked module.bfloat16() / .half() / .float()
        if self._t.dtype != torch.float64 or self._phi.dtype != torch.float64 or self._weights.dtype != torch.float64:
            return self._build_quadrature(device=device)
        return (
            self._t.to(device=device),
            self._phi.to(device=device),
            self._weights.to(device=device),
        )

    @compiler_disable
    def forward(
        self,
        views: torch.Tensor,
        *,
        radius_generator: torch.Generator | None = None,
        slice_generator: torch.Generator | None = None,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute unclamped Shared Gaussianization loss on projected views ``(V, B, D)``."""
        _, bsz, dim = validate_views(views)
        dev_type = autocast_device_type(views)

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z64 = views.to(dtype=torch.float64)
            if self.center_views or self.standardize_views:
                # Pre-shift by a detached reference view so large constant inputs cancel identically.
                z64 = z64 - z64[:1, :1].detach()
                z64 = z64 - z64.mean(dim=(0, 1), keepdim=True)
            if self.standardize_views:
                # Attached scale-relative variance floor preserves global scale invariance above 1e-16
                # and keeps the backward gradient orthogonal to z64 while capping dead-channel gain.
                var = z64.square().mean(dim=(0, 1), keepdim=True)
                z64 = z64 * torch.rsqrt(var + self.std_eps_rel * var.mean() + 1e-16)
            u_hat = z64 / z64.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            u_bar = u_hat.mean(dim=0)  # (B, D)

            eta = torch.randn((bsz, dim), device=z64.device, dtype=torch.float64, generator=radius_generator)
            r_chi = eta.norm(dim=-1, keepdim=True)  # (B, 1)
            y = r_chi * u_bar  # (B, D)

            t, phi_vec, weights = self._get_quadrature(z64.device)

            dirs_all = F.normalize(
                torch.randn(dim, self.num_slices, device=z64.device, dtype=torch.float64, generator=slice_generator),
                p=2,
                dim=0,
                eps=1e-12,
            )

            acc = torch.zeros((), device=z64.device, dtype=torch.float64)
            for start in range(0, self.num_slices, self.slice_chunk_size):
                end = min(start + self.slice_chunk_size, self.num_slices)
                proj = y @ dirs_all[:, start:end]  # (B, chunk)
                angles = proj.unsqueeze(-1) * t.view(1, 1, -1)  # (B, chunk, K)
                diff_sq = ep_u_statistic(angles, phi_vec)
                acc = acc + (diff_sq @ weights).sum()

            loss = (acc / float(self.num_slices)).to(dtype=torch.float32)

        if return_metrics:
            return loss, {
                "centroid_norm_mean": u_bar.detach().norm(dim=-1).mean().to(dtype=torch.float32),
                "neg_batch_flag": (loss.detach() < 0.0).to(dtype=torch.float32),
            }
        return loss


class SIGRegLoss(nn.Module):
    """Official LeJEPA SIGReg loss (Sketched Isotropic Gaussian Regularizer, ``fp32``).

    Provenance: ``[Paper]`` Balestriero & LeCun (2025), *LeJEPA: Provable and Scalable
    Self-Supervised Learning Without the Heuristics*, https://arxiv.org/abs/2511.08544.

    Official repositories:
      - https://github.com/galilai-group/lejepa (exact reference: ``MINIMAL.md``)
      - https://github.com/galilai-group/stable-pretraining

    Combines Euclidean view invariance with batch-scaled Epps-Pulley Gaussianization
    integrated symmetrically over ``[-t_max, t_max]``:
      ``L = (1 - lamb) * L_inv_mse + lamb * (B * I_EP_sym)``

    Notes:
      - The default anchor averages all views. Match n_global to the global crop count for new runs.
      - Literature default on balanced images (``B = 256, BatchNorm``): ``lamb = 0.02``.
      - Because ``I_EP`` is multiplied by ``B``, optimal ``lamb`` shifts across batch sizes.
      - Watch integration range across codebases: integrating ``[0, 3]`` instead of
        ``[-3, 3]`` shrinks the regularizer by exactly ``2x``.
    """

    def __init__(
        self,
        *,
        lamb: float = 0.02,
        num_slices: int = 1024,
        num_knots: int = 17,
        t_max: float = 3.0,
        n_global: int | None = None,
    ) -> None:
        super().__init__()
        self.lamb = float(lamb)
        self.num_slices = int(num_slices)
        self.num_knots = int(num_knots)
        self.t_max = float(t_max)
        self.n_global = n_global

        # 17 nonnegative knots on [0, t_max], equivalent to a 33-knot symmetric grid on [-t_max, t_max]
        t, phi, weights = self._build_quadrature(device=None)
        self.register_buffer("_t", t, persistent=False)
        self.register_buffer("_phi", phi, persistent=False)
        self.register_buffer("_weights", weights, persistent=False)

    def _build_quadrature(
        self, *, device: torch.device | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return ep_quadrature(
            self.num_knots, self.t_max, symmetric=True, dtype=torch.float32, device=device
        )

    def _get_quadrature(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._t.dtype != torch.float32 or self._phi.dtype != torch.float32 or self._weights.dtype != torch.float32:
            return self._build_quadrature(device=device)
        return (
            self._t.to(device=device),
            self._phi.to(device=device),
            self._weights.to(device=device),
        )

    def forward(
        self,
        views: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute official LeJEPA SIGReg loss on projected views ``(V, B, D)``."""
        n_views, bsz, dim = validate_views(views)
        dev_type = autocast_device_type(views)

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            zf = views.float()
            inv_loss = mse_view_invariance(zf, n_global=self.n_global)

            t, phi_vec, weights = self._get_quadrature(zf.device)
            phi = phi_vec.unsqueeze(0)

            dirs = F.normalize(
                torch.randn(dim, self.num_slices, device=zf.device, dtype=torch.float32, generator=generator),
                p=2,
                dim=0,
                eps=1e-8,
            )
            view_stats = []
            for v in range(n_views):
                x_t = (zf[v] @ dirs).unsqueeze(-1) * t.view(1, 1, -1)  # (B, M, K)
                err = (x_t.cos().mean(dim=0) - phi).square() + x_t.sin().mean(dim=0).square()
                stat = (err @ weights) * float(bsz)
                view_stats.append(stat.mean())
            reg_loss = torch.stack(view_stats).mean()
            loss = (1.0 - self.lamb) * inv_loss + self.lamb * reg_loss

        if return_metrics:
            return loss, {
                "inv_mse": inv_loss.detach(),
                "sigreg": reg_loss.detach(),
            }
        return loss


class VISRegLoss(nn.Module):
    """Official VISReg loss (Variance-Invariance-Sketching Regularization, ``fp32``).

    Provenance: ``[Paper]`` Wu, Balestriero & Levine (2026), *VISReg: Variance-Invariance-
    Sketching Regularization for JEPA*, https://arxiv.org/abs/2606.02572 (Algorithm 1).

    Official repository:
      - https://github.com/altoslabs/visreg (exact reference: ``visreg/losses/visreg.py``)

    Decouples per-dimension scale restoration (``scale``) and centering (``center``) from
    1D Sliced 2-Wasserstein shape matching (``shape``) via mandatory ``stop_grad(std)``:
      ``L = (1 - lamb) * L_inv_mse + lamb * (w_s * L_scale + w_sh * L_shape + w_c * L_center)``

    Notes:
      - Paper presets: ``lamb = 0.6`` with ``(scale, shape, center) = (1, 1, 1)`` (balanced)
        or ``(0.5, 2.0, 0.5)`` (shape-heavy for long-tail images).
      - Above the floor, freezing std retains the shape gradient along each centered batch column.
        Differentiating through std removes this component without changing the forward loss.
      - Monitor online probe accuracy every epoch. Brief dips can disappear between checkpoints.
    """

    def __init__(
        self,
        *,
        lamb: float = 0.6,
        num_slices: int = 1024,
        scale_weight: float = 1.0,
        shape_weight: float = 1.0,
        center_weight: float = 1.0,
        n_global: int | None = None,
    ) -> None:
        super().__init__()
        self.lamb = float(lamb)
        self.num_slices = int(num_slices)
        self.scale_weight = float(scale_weight)
        self.shape_weight = float(shape_weight)
        self.center_weight = float(center_weight)
        self.n_global = n_global

    def forward(
        self,
        views: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute official VISReg loss on projected views ``(V, B, D)``."""
        _, bsz, _ = validate_views(views)
        dev_type = autocast_device_type(views)

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            zf = views.float()
            inv_loss = mse_view_invariance(zf, n_global=self.n_global)

            mu = zf.mean(dim=1, keepdim=True)  # (V, 1, D)
            center_loss = mu.square().mean()

            z_centered = zf - mu
            std = z_centered.norm(dim=1).div(math.sqrt(float(bsz))).clamp_min(1e-6)  # (V, D)
            scale_loss = (std - 1.0).square().mean()

            # Freeze the denominator only for shape. The scale term is flat below the floor.
            z_norm = z_centered / std.detach().unsqueeze(1)
            shape_loss = sliced_wasserstein_2(z_norm, num_slices=self.num_slices, generator=generator)

            reg_loss = (
                self.scale_weight * scale_loss
                + self.shape_weight * shape_loss
                + self.center_weight * center_loss
            )
            loss = (1.0 - self.lamb) * inv_loss + self.lamb * reg_loss

        if return_metrics:
            return loss, {
                "inv_mse": inv_loss.detach(),
                "visreg_scale": scale_loss.detach(),
                "visreg_shape": shape_loss.detach(),
                "visreg_center": center_loss.detach(),
            }
        return loss
