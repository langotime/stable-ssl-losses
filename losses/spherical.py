"""Family 2 — Spherical log-coupled anti-collapse losses (zero radial gradient).

Every loss in this module projects embeddings onto the unit hypersphere
``||u|| = 1`` before computing the objective, so per-sample radial gradients are
identically zero and alignment cannot shrink norms toward zero. Alignment and
spread are coupled in log space (``-log(I_inv) + p * mean_v log(R_v + floor)``),
eliminating unit-dependent additive ``lambda`` tuning.

Implements:
  - ``CCPRLoss``              [Adapted]: Coherence Capital / batch-PR (FroSSL lineage)
  - ``SphericalLogSWDLoss``   [Our formulation]: Log-coupled 1D Sliced-Wasserstein on S^{D-1}
  - ``SphericalLogSIGRegLoss``[Our formulation]: Log-coupled unbiased Epps-Pulley on S^{D-1}
  - ``AngularLogMMDLoss``     [Our formulation]: Deterministic Wang-Isola (t=2/3) Gaussian
    kernel MMD^2 on S^{D-1} with exact closed-form ``_0F_1`` uniform baseline
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ._common import (
    autocast_device_type,
    compiler_disable,
    sliced_wasserstein_2,
    spherical_positive_coherence,
    validate_views,
)

VALID_CC_FLOOR_MODES: tuple[str, ...] = (
    "exact_b1",
    "inv_min_bd",
    "inv_sqrt_bd",
    "const_tan_bd",
    "inv_d",
)


def resolve_cc_floor(floor: float | str, *, batch_size: int, dim: int) -> float:
    """Resolve the additive floor ``f`` for ``CCPRLoss`` given batch size ``B`` and width ``D``.

    Modes:
      - ``"exact_b1"``:     ``1 / (B - 1)`` — exact uncentered batch-PR / FroSSL form
        ``M_2 + 1/(B-1) = (B/(B-1)) ||C_hat||_F^2`` (recommended default).
      - ``"inv_min_bd"``:   ``1 / min(B, D)`` — strong damping when ``B < D``.
      - ``"inv_sqrt_bd"``:  ``1 / sqrt(B * D)`` — balanced isotropic noise scale.
      - ``"const_tan_bd"``: ``max(1/D, 2/sqrt(B*D) - 1/D)`` — conservative drop-in upgrade.
      - ``"inv_d"``:        ``1 / D`` — alternative finite-batch heuristic.
      - ``float > 0``:      fixed constant floor (e.g., ``0.01``).
    """
    if isinstance(floor, (int, float)):
        val = float(floor)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Numeric floor must be finite and > 0, got {floor!r}")
        return val

    mode = str(floor).strip().lower()
    b_f = float(max(batch_size, 1))
    d_f = float(max(dim, 1))
    if mode == "exact_b1":
        if batch_size <= 1:
            raise ValueError(f"floor='exact_b1' requires batch_size > 1, got {batch_size}")
        return 1.0 / float(batch_size - 1)
    if mode == "inv_min_bd":
        return 1.0 / float(min(batch_size, dim))
    if mode == "inv_sqrt_bd":
        return 1.0 / math.sqrt(b_f * d_f)
    if mode == "const_tan_bd":
        return max(1.0 / d_f, (2.0 / math.sqrt(b_f * d_f)) - (1.0 / d_f))
    if mode == "inv_d":
        return 1.0 / d_f
    raise ValueError(f"Unknown floor={floor!r}; expected positive float or one of {VALID_CC_FLOOR_MODES}")


def _unbiased_m2_per_view(z_hat: torch.Tensor) -> torch.Tensor:
    """Exact unbiased nematic 2nd moment ``M_2 = mean_{i != j} <u_i, u_j>^2`` in ``O(V B D min(B, D))``."""
    n_views, bsz, dim = z_hat.shape
    terms = []
    for v in range(n_views):
        zv = z_hat[v]
        if bsz <= dim:
            gram = zv @ zv.T
            mask_off = ~torch.eye(bsz, device=zv.device, dtype=torch.bool)
            terms.append((gram[mask_off].square().sum() / float(bsz * (bsz - 1))).clamp_min(0.0))
        else:
            cov = zv.T @ zv
            frob_sq = (cov * cov).sum()
            diag_sq = zv.square().sum(dim=-1).square().sum()
            terms.append(((frob_sq - diag_sq) / float(bsz * (bsz - 1))).clamp_min(0.0))
    return torch.stack(terms)


class CCPRLoss(nn.Module):
    """CC-PR (Coherence Capital with batch-aware floor): deterministic 2nd-order spherical SSL loss.

    Provenance: ``[Adapted]`` from Sharpe (Dec 2026, non-peer-reviewed manuscript,
    https://coherence.greenloom.org/papers/the-platonic-manifold.pdf; upstream repo:
    https://github.com/project-89/platonic-manifolds) to multi-view SSL.
    Sharpe's Coherence Capital uses the full spectral participation ratio (including
    diagonal terms), which corresponds up to constants to ``floor="exact_b1"``
    (``1 / (B - 1)``), connecting algebraically to FroSSL / 2nd-order matrix Renyi entropy:
      - Related official repo (FroSSL, ECCV 2024): https://github.com/OFSkean/frossl
      - FroSSL paper: https://arxiv.org/abs/2310.02903

    Objective (``fp32``, deterministic, ``O(V B D min(B, D))``):
      ``L = -log(I_inv) + p * mean_v log(M2_unb(u_v) + floor)``

    What we changed & why (hyperparameters removed):
      - Extended Sharpe (2026) to multi-view SSL using self-excluded spherical
        positive coherence ``I_inv`` and per-view log coupling, replacing additive
        ``lambda`` sweeps with a fixed exponent ``p = 0.5`` and analytical floor.
      - Note: log coupling is scale-invariant only when ``M2_unb >> floor``; near
        isotropy, ``floor`` sets the local effective weight ``p * I_inv / (M2 + floor)``.
        Using ``exact_b1`` (or other batch-aware floors) stabilizes gradient scaling
        for ``B < D`` without lowering ``p`` (which weakens the collapse barrier).

    Recommended for:
      - Wide projectors (``D >= 1024``), unknown domains, cheapest deterministic baseline,
        long-horizon from-scratch ``LayerNorm`` text, and generative soft-prefix decoding.
      - Watch-outs: never lower ``p`` below ``0.5`` to calm small-batch noise (raise ``floor``
        instead); avoid ``BatchNorm`` on small scratch batches (``B <= 32``); standardize or
        whiten features for frozen image k-NN readouts.
    """

    def __init__(
        self,
        *,
        p: float = 0.5,
        floor: float | str = "exact_b1",
        n_global: int | None = None,
    ) -> None:
        super().__init__()
        self.p = float(p)
        self.floor = floor
        self.n_global = n_global

    def forward(
        self,
        views: torch.Tensor,
        *,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute CC-PR loss on projected views ``(V, B, D)``."""
        _, bsz, dim = validate_views(views)
        dev_type = autocast_device_type(views)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z_hat = F.normalize(views.float(), p=2, dim=-1, eps=1e-6)
            i_inv_safe, i_inv_raw = spherical_positive_coherence(z_hat, n_global=self.n_global)
            m2 = _unbiased_m2_per_view(z_hat)
            floor_val = resolve_cc_floor(self.floor, batch_size=bsz, dim=dim)
            loss = -torch.log(i_inv_safe) + self.p * torch.log(m2 + floor_val).mean()

        if return_metrics:
            return loss, {
                "i_inv": i_inv_raw.detach(),
                "m2_mean": m2.detach().mean(),
                "floor": torch.tensor(floor_val, device=loss.device, dtype=torch.float32),
            }
        return loss


def _spherical_samples(samples: torch.Tensor) -> torch.Tensor:
    """Prepare one independent sample set for projection onto random directions."""
    if samples.ndim != 2 or samples.size(0) < 2 or samples.size(1) < 1:
        raise ValueError("Expected samples (N,D) with N >= 2 and D >= 1")
    return F.normalize(samples.float(), dim=-1, eps=1e-6) * math.sqrt(samples.size(1))


class SphericalLogSWDLoss(nn.Module):
    """Spherical log-SWD: log-coupled 1D Sliced 2-Wasserstein loss on ``sqrt(D) * S^{D-1}``.

    Provenance: ``[Our formulation]`` combining self-excluded spherical positive coherence
    with 1D Sliced 2-Wasserstein distance (``SWD^2``, Algorithm 1 of VISReg) in log space:
      - Related official repo (VISReg): https://github.com/altoslabs/visreg
      - VISReg paper: https://arxiv.org/abs/2606.02572

    Objective (``fp32``, ``O(V B D M + V M B log B)``, no additive ``lambda``):
      ``L = -log(I_inv) + p * mean_v log(SWD^2(sqrt(D) * u_v) + log_eps)``

    What we changed & why (hyperparameters removed):
      - Compared to Euclidean VISReg (4 weights: ``lamb``, ``scale_weight``,
        ``shape_weight``, ``center_weight``), projecting onto ``sqrt(D) * S^{D-1}``
        removes scale/center weights and blocks radial conflict with ``LayerNorm``.
      - Coupling alignment and ``SWD^2`` in log space eliminates additive ``lambda``,
        collapsing 4 coupled weights down to a fixed ``p = 0.5`` that transferred
        from text to balanced & long-tail images without retuning.

    Recommended for:
      - Imbalanced / long-tail images (strong Macro-F1 & k-NN with zero mid-run crashes),
        and long-horizon stability (``10k-20k`` steps).
      - Caveat: ``p = 0.5`` works across images and warm-start text; on from-scratch ``BatchNorm``
        text, ``p = 0.25`` performed better.
    """

    def __init__(
        self,
        *,
        p: float = 0.5,
        log_eps: float = 0.01,
        num_slices: int = 1024,
        n_global: int | None = None,
    ) -> None:
        super().__init__()
        self.p = float(p)
        self.log_eps = float(log_eps)
        self.num_slices = int(num_slices)
        self.n_global = n_global

    def spread(
        self, samples: torch.Tensor, *, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Return R for one (N,D) group before log, weighting or view agreement."""
        with torch.amp.autocast(device_type=autocast_device_type(samples), enabled=False):
            z = _spherical_samples(samples)
            return sliced_wasserstein_2(z, num_slices=self.num_slices, generator=generator)

    def forward(
        self,
        views: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute Spherical log-SWD loss on projected views ``(V, B, D)``."""
        n_views, _, dim = validate_views(views)
        dev_type = autocast_device_type(views)
        sqrt_d = math.sqrt(float(dim))

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z_hat = F.normalize(views.float(), p=2, dim=-1, eps=1e-6)
            i_inv_safe, i_inv_raw = spherical_positive_coherence(z_hat, n_global=self.n_global)
            swd_per_view = torch.stack(
                [
                    sliced_wasserstein_2(
                        z_hat[v] * sqrt_d,
                        num_slices=self.num_slices,
                        generator=generator,
                    )
                    for v in range(n_views)
                ]
            )
            loss = -torch.log(i_inv_safe) + self.p * torch.log(swd_per_view + self.log_eps).mean()

        if return_metrics:
            return loss, {
                "i_inv": i_inv_raw.detach(),
                "swd2_mean": swd_per_view.detach().mean(),
            }
        return loss


class SphericalLogSIGRegLoss(nn.Module):
    """Spherical log-SIGReg: log-coupled unbiased Epps-Pulley test on ``sqrt(D) * S^{D-1}``.

    Provenance: ``[Our formulation]`` combining self-excluded spherical positive coherence
    with an off-diagonal unbiased U-statistic Epps-Pulley characteristic-function test
    on ``[0, t_max]`` in log space.
      - Related official repo (LeJEPA / SIGReg): https://github.com/galilai-group/lejepa
      - Related papers: Balestriero & LeCun (arXiv:2511.08544), SPHERE-JEPA (arXiv:2605.26900),
        PolarReg (arXiv:2611.31216).

    Objective (``fp32``, ``O(V B D M + V B M K)``, no additive ``lambda``):
      ``L = -log(I_inv) + p * mean_v log(max(EP_unb(sqrt(D) * u_v), 0) + log_eps)``

    What we changed & why (hyperparameters removed):
      - Compared to official SIGReg (Euclidean MSE + ``B``-scaled plug-in EP + ``lamb``),
        we project onto ``sqrt(D) * S^{D-1}`` (zero radial gradient), switch to an
        unbiased off-diagonal U-statistic without the ``B`` multiplier (removing
        batch-size ``lambda`` drift), and couple in log space (removing additive ``lambda``).

    Recommended for:
      - Long-horizon warm-start ``BatchNorm`` training and long-tail images with tight
        seed stability and strong raw k-NN.
      - Caveat: per-view clamping can silence the regularizer late in training on ``LayerNorm``
        scratch runs (prefer ``SphericalLogSWDLoss`` for long ``LN`` scratch runs).
    """

    def __init__(
        self,
        *,
        p: float = 0.5,
        log_eps: float = 0.01,
        num_slices: int = 1024,
        num_knots: int = 17,
        t_max: float = 3.0,
        n_global: int | None = None,
    ) -> None:
        super().__init__()
        self.p = float(p)
        self.log_eps = float(log_eps)
        self.num_slices = int(num_slices)
        self.num_knots = int(num_knots)
        self.t_max = float(t_max)
        self.n_global = n_global

        t, phi, weights = self._build_quadrature(device=None)
        self.register_buffer("_t", t, persistent=False)
        self.register_buffer("_phi", phi, persistent=False)
        self.register_buffer("_weights", weights, persistent=False)

    def _build_quadrature(
        self, *, device: torch.device | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = torch.linspace(0.0, self.t_max, self.num_knots, device=device, dtype=torch.float32)
        dt = self.t_max / max(self.num_knots - 1, 1)
        trap = torch.full((self.num_knots,), dt, device=device, dtype=torch.float32)
        trap[0] *= 0.5
        trap[-1] *= 0.5
        phi = torch.exp(-0.5 * t.square())
        return t, phi, trap * phi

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

    def _ep_unbiased_single(
        self,
        zv: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, dim = zv.shape
        t, phi, weights = self._get_quadrature(zv.device)

        dirs = F.normalize(
            torch.randn(dim, self.num_slices, device=zv.device, dtype=torch.float32, generator=generator),
            p=2,
            dim=0,
            eps=1e-8,
        )
        angles = (zv @ dirs).unsqueeze(-1) * t.view(1, 1, -1)  # (B, M, K)
        ecf_re = angles.cos().mean(dim=0)
        ecf_im = angles.sin().mean(dim=0)
        ecf_sq = ecf_re.square() + ecf_im.square()
        u2 = (float(bsz) * ecf_sq - 1.0) / float(bsz - 1)
        phi_row = phi.unsqueeze(0)
        diff_sq = u2 - 2.0 * ecf_re * phi_row + phi_row.square()
        raw_mean = (diff_sq @ weights).mean()
        was_clamped = (raw_mean.detach() <= 0.0).float()
        return raw_mean.clamp_min(0.0), was_clamped

    def spread(
        self, samples: torch.Tensor, *, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Return R for one (N,D) group before log, weighting or view agreement."""
        with torch.amp.autocast(device_type=autocast_device_type(samples), enabled=False):
            z = _spherical_samples(samples)
            return self._ep_unbiased_single(z, generator=generator)[0]

    def forward(
        self,
        views: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute Spherical log-SIGReg loss on projected views ``(V, B, D)``."""
        n_views, _, dim = validate_views(views)
        dev_type = autocast_device_type(views)
        sqrt_d = math.sqrt(float(dim))

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z_hat = F.normalize(views.float(), p=2, dim=-1, eps=1e-6)
            i_inv_safe, i_inv_raw = spherical_positive_coherence(z_hat, n_global=self.n_global)
            ep_vals = []
            clamps = []
            for v in range(n_views):
                ep_v, cl_v = self._ep_unbiased_single(z_hat[v] * sqrt_d, generator=generator)
                ep_vals.append(ep_v)
                clamps.append(cl_v)
            ep_stack = torch.stack(ep_vals)
            loss = -torch.log(i_inv_safe) + self.p * torch.log(ep_stack + self.log_eps).mean()

        if return_metrics:
            return loss, {
                "i_inv": i_inv_raw.detach(),
                "ep_mean": ep_stack.detach().mean(),
                "ep_clamp_rate": torch.stack(clamps).mean(),
            }
        return loss


def _spherical_gaussian_uniform_expectation(dim: int, kappa: float) -> float:
    """Exact ``E_{u,u' ~ Unif(S^{D-1})}[exp(kappa * (<u, u'> - 1))]`` via ``_0F_1(D/2; kappa^2/4)``.

    For default ``t_kernel = 2/3`` (``kappa = 4/3``) and ``D >= 2``, the series converges to
    full IEEE-754 ``fp64`` precision in <= 32 terms. Raises ``OverflowError``/``RuntimeError``
    if a very large ``kappa`` fails to converge within the iteration cap rather than silently
    returning a truncated value.
    """
    if dim < 2:
        raise ValueError(f"Angular Log-MMD requires dim >= 2, got dim={dim}")
    if not math.isfinite(kappa) or kappa <= 0.0:
        raise ValueError(f"Angular Log-MMD requires finite positive t_kernel, got kappa={kappa!r}")
    y = 0.25 * kappa * kappa
    half_d = 0.5 * float(dim)
    term = 1.0
    total = 1.0
    converged = False
    for m in range(1, 512):
        term *= y / (float(m) * (half_d + float(m - 1)))
        if not math.isfinite(term) or not math.isfinite(total + term):
            raise OverflowError(
                f"_0F_1 series overflowed for dim={dim}, kappa={kappa}; use a smaller t_kernel."
            )
        total += term
        if term <= 1e-18 * total:
            converged = True
            break
    if not converged:
        raise RuntimeError(
            f"_0F_1 series did not converge within 512 terms for dim={dim}, kappa={kappa}."
        )
    return math.exp(-kappa) * total


class AngularLogMMDLoss(nn.Module):
    """Angular Log-MMD: deterministic higher-order spherical uniformity loss (``fp64`` core).

    Provenance: ``[Our formulation]`` using the Wang & Isola (ICML 2020) Gaussian
    uniformity kernel ``k(u, u') = exp(-t * ||u - u'||^2)`` at ``t = 2/3`` (``kappa = 4/3``),
    minus the exact closed-form uniform expectation ``exp(-kappa) * _0F_1(D/2; kappa^2/4)``,
    coupled with spherical positive coherence in log space:
      - Related official repo (Alignment & Uniformity, ICML 2020): https://github.com/SsnL/align_uniform
      - Papers: Wang & Isola (arXiv:2005.10242); Parakhin et al. (arXiv:2605.08749).

    What we changed & why (hyperparameters removed):
      - Compared to full radial+angular Wristband (Parakhin et al. 2026) and additive
        Wang & Isola alignment+uniformity: we dropped the radial branch (which caused
        >99% radial gradient takeover in our 5-image impl., eliminating ``lambda_rad``
        and ``lambda_mom``), subtracted the exact closed-form ``_0F_1`` uniform
        expectation (eliminating Monte Carlo calibration & random slicing), and
        coupled in log space (eliminating additive ``lambda``).

    Complexity: ``O(V B^2 D)`` — deterministic and slice-free for moderate ``BatchNorm``
    batches (``B <= 256``). Avoid under ``LayerNorm``.
    """

    def __init__(
        self,
        *,
        p: float = 0.5,
        t_kernel: float = 2.0 / 3.0,
        log_eps: float = 0.01,
        n_global: int | None = None,
    ) -> None:
        super().__init__()
        t_val = float(t_kernel)
        if not math.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"t_kernel must be finite and > 0, got {t_kernel!r}")
        self.p = float(p)
        self.kappa = 2.0 * t_val  # exp(-t ||u - u'||^2) = exp(2t (<u,u'> - 1))
        self.log_eps = float(log_eps)
        self.n_global = n_global

    @compiler_disable
    def forward(
        self,
        views: torch.Tensor,
        *,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute deterministic Angular Log-MMD loss on projected views ``(V, B, D)``."""
        n_views, _, dim = validate_views(views, min_dim=2)
        dev_type = autocast_device_type(views)
        eu_unif = _spherical_gaussian_uniform_expectation(dim, self.kappa)

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z64 = views.to(dtype=torch.float64)
            u64 = z64 * torch.rsqrt(z64.square().sum(dim=-1, keepdim=True).clamp_min(1e-12))
            i_inv_safe, i_inv_raw = spherical_positive_coherence(
                u64.to(dtype=torch.float32), n_global=self.n_global
            )

            mmd_vals = []
            for v in range(n_views):
                uv = u64[v]
                # Keep Gram matrix unclamped so near-identical pairs retain smooth gradients
                gram = uv @ uv.T
                k_ang = torch.exp(self.kappa * (gram - 1.0))
                mmd2_v = (k_ang.mean() - eu_unif).clamp_min(0.0).to(dtype=torch.float32)
                mmd_vals.append(mmd2_v)
            mmd_stack = torch.stack(mmd_vals)
            loss = -torch.log(i_inv_safe) + self.p * torch.log(mmd_stack + self.log_eps).mean()

        if return_metrics:
            return loss, {
                "i_inv": i_inv_raw.detach(),
                "mmd2_mean": mmd_stack.detach().mean(),
            }
        return loss
