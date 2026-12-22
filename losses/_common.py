"""Shared PyTorch utilities for multi-view SSL anti-collapse losses.

All objectives in this package accept a 3D tensor of projected views
``views`` with shape ``(V, B, D)``:
  - ``V >= 2`` augmented views per example
  - ``B >= 2`` distinct examples in the batch
  - ``D >= 1`` projector output width (typically without a final norm layer)

Every objective disables AMP autocast internally and returns a ``float32``
scalar loss tensor (or ``(loss, metrics)`` when ``return_metrics=True``).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

_SWD_QUANTILE_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def compiler_disable(fn: Any) -> Any:
    """Wrap ``fn`` with ``torch.compiler.disable`` when available (needed for fp64 Cholesky / loops)."""
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    return disable(fn) if disable is not None else fn


def autocast_device_type(tensor: torch.Tensor) -> str:
    """Return a safe device_type string for ``torch.amp.autocast``."""
    return tensor.device.type if tensor.device.type in ("cuda", "cpu") else "cpu"


def validate_views(views: torch.Tensor, *, min_dim: int = 1) -> tuple[int, int, int]:
    """Validate ``views: (V, B, D)`` and return ``(V, B, D)``."""
    if views.ndim != 3:
        raise ValueError(f"Expected 3D tensor (V, B, D), got shape {tuple(views.shape)}")
    n_views, bsz, dim = views.shape
    if n_views < 2:
        raise ValueError(f"Multi-view SSL losses require V >= 2 views, got V={n_views}")
    if bsz < 2:
        raise ValueError(f"Multi-view SSL losses require B >= 2 examples, got B={bsz}")
    if dim < min_dim:
        raise ValueError(f"Expected projector dim D >= {min_dim}, got D={dim}")
    return n_views, bsz, dim


def mse_view_invariance(views: torch.Tensor, n_global: int | None = None) -> torch.Tensor:
    """Euclidean MSE invariance to the mean of global views (LeJEPA / VISReg convention).

    When ``n_global`` is ``None``, all ``V`` views are pooled uniformly.
    When ``1 <= n_global < V`` (e.g., 2 global + local crops), all views are
    pulled toward the mean of the first ``n_global`` views.
    """
    n_views = views.shape[0]
    ng = n_views if n_global is None else int(n_global)
    if not (1 <= ng <= n_views):
        raise ValueError(f"n_global must be in [1, V={n_views}], got {ng}")
    anchor = views[:ng].mean(dim=0, keepdim=True)
    return (views - anchor).square().mean()


def spherical_positive_coherence(
    z_hat: torch.Tensor,
    *,
    n_global: int | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Self-excluded spherical positive coherence on vectors of norm at most one ``z_hat: (V, B, D)``.

    Requires V >= 2, B > 0 and 1 <= n_global <= V (default V).
    Computes the mean dot product (cosine for unit vectors) over cross-view pairs ``(v, u)`` with
    ``u < n_global`` and ``v != u``, mapped linearly from ``[-1, 1]`` to ``[0, 1]``:
      ``I_inv = 0.5 * (1 + mean_{b, u < V_g, v != u} <z_hat_{v,b}, z_hat_{u,b}>)``.

    Returns ``(max(eps, i_inv_raw), i_inv_raw)``. In exact arithmetic the raw value
    lies in ``[0, 1]`` and can be zero for opposite unit views.
    """
    n_views = z_hat.shape[0]
    ng = n_views if n_global is None else int(n_global)
    if not (1 <= ng <= n_views):
        raise ValueError(f"n_global must be in [1, V={n_views}], got {ng}")

    g_sum = z_hat[:ng].sum(dim=0)  # (B, D)
    all_sum = z_hat.sum(dim=0)  # (B, D)
    self_sq = z_hat[:ng].square().sum(dim=-1).sum(dim=0)  # (B,)
    cross_dot = (all_sum * g_sum).sum(dim=-1) - self_sq  # (B,)
    denom_pairs = float(ng * (n_views - 1))
    mean_cos = (cross_dot / denom_pairs).mean()
    i_inv_raw = 0.5 * (1.0 + mean_cos)
    return i_inv_raw.clamp_min(eps), i_inv_raw


def ep_quadrature(
    num_knots: int, t_max: float, *, symmetric: bool, dtype: torch.dtype, device: torch.device | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nonnegative knots, Gaussian target and weighted trapezoids for an even integrand."""
    if num_knots < 2:
        raise ValueError("Epps-Pulley quadrature requires num_knots >= 2")
    if not math.isfinite(t_max) or t_max <= 0:
        raise ValueError("Epps-Pulley quadrature requires finite t_max > 0")
    t = torch.linspace(0.0, t_max, num_knots, device=device, dtype=dtype)
    phi = torch.exp(-0.5 * t.square())
    step = t_max / (num_knots - 1)
    weights = torch.full_like(t, 2.0 * step if symmetric else step)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    return t, phi, weights * phi


def ep_u_statistic(angles: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Raw Epps-Pulley terms per slice and knot, before weighting or clamping.

    The diagonal correction averages cos(angle_i - angle_j) over ordered i != j
    in linear time. The result can be negative even when the target is Gaussian.
    """
    bsz = angles.shape[0]
    if bsz < 2:
        raise ValueError("The off-diagonal U-statistic requires at least two samples")
    re = angles.cos().mean(dim=0)
    im = angles.sin().mean(dim=0)
    u2 = (float(bsz) * (re.square() + im.square()) - 1.0) / float(bsz - 1)
    return u2 - 2.0 * re * phi + phi.square()


def get_standard_normal_quantiles(bsz: int, device: torch.device) -> torch.Tensor:
    """Exact Gaussian quantiles ``Phi^{-1}(i / (B + 1))`` for ``i = 1..B`` (float32)."""
    key = (int(bsz), str(device))
    cached = _SWD_QUANTILE_CACHE.get(key)
    if cached is None:
        with torch.inference_mode(False), torch.no_grad():
            q = torch.linspace(1, int(bsz), int(bsz), device=device, dtype=torch.float32) / float(bsz + 1)
            cached = torch.erfinv(2.0 * q - 1.0).mul_(math.sqrt(2.0))
        _SWD_QUANTILE_CACHE[key] = cached
    return cached


def sliced_wasserstein_2(
    z: torch.Tensor,
    *,
    num_slices: int = 1024,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Mean optimal squared matching cost to a finite Gaussian quantile grid in ``float32``.

    Supports ``z`` of shape ``(B, D)`` or ``(V, B, D)`` for B >= 2.
    Below that minimum, the helper returns a zero sentinel outside the loss contract.
    Reference: Wu, Balestriero & Levine (2026), VISReg Algorithm 1, arXiv:2606.02572.
    """
    dev_type = autocast_device_type(z)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        zf = z.float()
        if zf.ndim == 2:
            zf = zf.unsqueeze(0)
        if zf.ndim != 3:
            raise ValueError(f"Expected 2D (B, D) or 3D (V, B, D) tensor, got shape {tuple(zf.shape)}")
        _, bsz, dim = zf.shape
        if bsz < 2:
            return torch.zeros((), device=zf.device, dtype=torch.float32)

        dirs = F.normalize(
            torch.randn(dim, int(num_slices), device=zf.device, dtype=torch.float32, generator=generator),
            p=2,
            dim=0,
            eps=1e-8,
        )
        proj_sorted = (zf @ dirs).sort(dim=1).values  # (V, B, K)
        target = get_standard_normal_quantiles(bsz, zf.device).view(1, bsz, 1)
        return (proj_sorted - target).square().mean()
