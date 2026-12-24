"""Empirical, label-free-at-inference SSL projector constructor & builder.

Answers four practical design questions without downstream oracle labels:
  1. Whether to use a training projector and which layer to deploy (``encoder_H`` vs ``head_Z``).
  2. Output dimension ``d_out`` jointly with loss family, batch size ``B``, encoder width ``d_encoder``,
     and (optionally) unlabeled encoder energy ``E[||h||^2]``.
  3. Hidden normalization (``batch`` / ``layer`` / ``none``) jointly with the loss operator and
     cross-example mixing constraints.
  4. Head class (``rand_orth`` / ``wide_linear`` / ``mlp``) explicitly separating in-modality
     retrieval from cross-modal Platonic Representation Hypothesis (PRH) alignment.

Mathematical foundations (mechanically checked in ``lean/StableSSL/Projectors/ConstructorLaws.lean``):
  - ``mmse_batch_slope_bound``: centroid-expansion slope magnitude of MMSE (at fixed noise ``N``)
    is at most ``min(D, B - 1) / (2D)`` regardless of SNR.
  - ``norm_budget_deficit``: for semi-orthogonal ``W`` (``W^T W = I_D``) and mean squared encoder
    norm ``R^2 < D``, average coordinate (and expected uniform random slice) variance is at most
    ``R^2 / D < 1``.
  - ``lw_shift_invariant`` / ``lw_alpha_orth_scale_invariant`` / ``lw_orth_scale_invariant``:
    shrunk + relative-jittered MMSE-LW is invariant to Euclidean similarities ``z -> a Q z + b``
    above absolute numerical floors, whereas ``ln_nonconstant_fixed_point_vs_bn`` shows a
    non-collapsed output LayerNorm fixed point where BatchNorm restores mean 0 and variance 1.

Empirical status:
  - ``evidence_tier="tested"`` is assigned ONLY to the exact warm-start BERT-base calibration
    regime (``mmse_lw`` / ``sigreg``, ``d_encoder == 768``, ``batch_size in {64, 128}``,
    ``n_views == 8``, with default hidden width and no rank/energy cap override).
  - All other widths, batch sizes, view counts, from-scratch/vision regimes, overrides, or losses
    are labeled ``evidence_tier="extrapolated"`` and should be treated as principled starting
    heuristics rather than universally optimal recipes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor, nn

DeploymentTarget = Literal["in_modality", "cross_modal_prh"]
AlignerKind = Literal["cosine", "ridge", "procrustes"]
HeadClass = Literal["identity", "rand_orth", "linear", "wide_linear", "mlp"]
NormKind = Literal["none", "batch", "layer"]
ActivationKind = Literal["none", "gelu"]
DeployLayer = Literal["encoder_H", "head_Z"]
EvidenceTier = Literal["tested", "extrapolated"]

_VALID_TARGETS = frozenset({"in_modality", "cross_modal_prh"})
_VALID_ALIGNERS = frozenset({"cosine", "ridge", "procrustes"})
_COVARIANCE_LOSSES = frozenset({"mmse_lw", "logdet_snr"})
_FIXED_GAUSSIAN_LOSSES = frozenset({"sigreg", "visreg"})
_SPHERICAL_OR_NORM_LOSSES = frozenset(
    {
        "shared_gaussianization",
        "cc_pr",
        "spherical_log_swd",
        "spherical_log_sigreg",
        "angular_log_mmd",
        "infonce",
    }
)
_KNOWN_LOSSES = _COVARIANCE_LOSSES | _FIXED_GAUSSIAN_LOSSES | _SPHERICAL_OR_NORM_LOSSES


class OrthonormalProjection(nn.Module):
    """Frozen semi-orthogonal projection ``W`` (``W^T W = I_{d_out}``, scale 1.0)."""

    def __init__(self, d_in: int, d_out: int, *, seed: int = 0) -> None:
        super().__init__()
        if d_out <= 0 or d_out > d_in:
            raise ValueError(f"Expected 1 <= d_out <= d_in, got d_out={d_out}, d_in={d_in}")
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        a = torch.randn(d_in, d_in, generator=gen, dtype=torch.float64)
        q, r = torch.linalg.qr(a, mode="complete")
        signs = torch.sign(torch.diag(r))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q = q * signs.unsqueeze(0)
        self.register_buffer("weight", q[:, :d_out].contiguous().to(torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight


class _ShapePreservingSequential(nn.Module):
    """Sequential projector accepting ``(..., d_in)`` (including ``(N, d_in)`` and ``(V, B, d_in)``).

    Flattens leading batch/view dimensions before applying ``BatchNorm1d`` so 3D view tensors
    ``(V, B, D)`` normalize along the feature axis ``D`` rather than axis 1.
    """

    def __init__(self, *modules: nn.Module) -> None:
        super().__init__()
        self.net = nn.Sequential(*modules)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim <= 2:
            return self.net(x)
        lead = x.shape[:-1]
        y = self.net(x.reshape(-1, x.shape[-1]))
        return y.reshape(*lead, y.shape[-1])


@dataclass(frozen=True)
class ProjectorSpec:
    """Actionable SSL projector design recommendation returned by ``design_projector``."""

    loss: str
    d_encoder: int
    batch_size: int
    n_views: int
    deployment_target: DeploymentTarget
    aligner: AlignerKind
    use_projector: bool
    head_class: HeadClass
    d_out: int
    hidden_dim: int | None
    n_hidden: int
    norm: NormKind
    activation: ActivationKind
    deploy_layer: DeployLayer
    evidence_tier: EvidenceTier
    mmse_slope_ceiling: float | None = None
    norm_budget_ratio: float | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    rationale: tuple[str, ...] = field(default_factory=tuple)


def _round_nice_dim(raw: int, lo: int, hi: int) -> int:
    """Clamp to ``[lo, hi]`` and snap to nearby hardware-friendly width when feasible."""
    clamped = max(lo, min(hi, int(raw)))
    candidates = (16, 32, 64, 96, 128, 192, 256, 384, 512)
    feasible = [c for c in candidates if lo <= c <= hi]
    if not feasible:
        return clamped
    return min(feasible, key=lambda c: (abs(c - clamped), -c))


def design_projector(
    loss: str,
    *,
    d_encoder: int,
    batch_size: int,
    n_views: int = 2,
    deployment_target: DeploymentTarget = "in_modality",
    aligner: AlignerKind = "cosine",
    encoder_has_final_ln: bool = True,
    encoder_mean_sq_norm: float | None = None,
    encoder_effective_rank: float | None = None,
    allow_batch_mixing: bool = True,
    hidden_dim: int | None = None,
    prefer_depth_2: bool = False,
) -> ProjectorSpec:
    """Design an SSL training projector strictly without downstream labels.

    Args:
        loss: Canonical loss key from ``LOSS_REGISTRY`` (e.g. ``"mmse_lw"``, ``"sigreg"``).
        d_encoder: Backbone output feature dimension ``d``.
        batch_size: Distinct objects ``B`` per training step (not ``B * V``).
        n_views: Augmented views ``V`` per object (default 2).
        deployment_target: ``"in_modality"`` (e.g. text->text retrieval) or
            ``"cross_modal_prh"`` (e.g. frozen alignment to another modality).
        aligner: Downstream readout geometry (``"cosine"``, ``"ridge"``, or ``"procrustes"``).
        encoder_has_final_ln: Whether the encoder ends with LayerNorm / RMSNorm.
        encoder_mean_sq_norm: Optional unlabeled estimate of ``E[||h||_2^2]`` from a forward pass
            (used to check ``norm_budget_deficit`` for unscaled frozen orthonormal heads).
        encoder_effective_rank: Optional unlabeled pretrained encoder RankMe estimate (do not pass
            a collapsed random-init rank; used only as a soft upper cap when shrinking ``d_out``).
        allow_batch_mixing: Set ``False`` if cross-example BatchNorm coupling is disallowed.
        hidden_dim: Override hidden layer width for ``wide_linear`` / ``mlp`` heads.
        prefer_depth_2: For ``mmse_lw`` in-modality, opt into the 2-hidden-layer LN+GELU recipe.
    """
    loss_key = loss.strip().lower()
    if loss_key not in _KNOWN_LOSSES:
        valid = ", ".join(sorted(_KNOWN_LOSSES))
        raise ValueError(f"Unknown loss {loss!r}; valid options: {valid}")
    if deployment_target not in _VALID_TARGETS:
        raise ValueError(
            f"Unknown deployment_target {deployment_target!r}; valid: {sorted(_VALID_TARGETS)}"
        )
    if aligner not in _VALID_ALIGNERS:
        raise ValueError(f"Unknown aligner {aligner!r}; valid: {sorted(_VALID_ALIGNERS)}")
    if d_encoder < 2:
        raise ValueError(f"d_encoder must be >= 2, got {d_encoder}")
    if batch_size < 2:
        raise ValueError(f"batch_size must be >= 2, got {batch_size}")
    if n_views < 2:
        raise ValueError(f"n_views must be >= 2, got {n_views}")
    if hidden_dim is not None and hidden_dim < 1:
        raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
    if encoder_mean_sq_norm is not None and (
        not math.isfinite(encoder_mean_sq_norm) or encoder_mean_sq_norm <= 0.0
    ):
        raise ValueError(
            f"encoder_mean_sq_norm must be finite and > 0, got {encoder_mean_sq_norm}"
        )
    if encoder_effective_rank is not None and (
        not math.isfinite(encoder_effective_rank) or encoder_effective_rank <= 0.0
    ):
        raise ValueError(
            f"encoder_effective_rank must be finite and > 0, got {encoder_effective_rank}"
        )

    is_exact_tested_regime = (
        loss_key in ("mmse_lw", "sigreg")
        and d_encoder == 768
        and batch_size in (64, 128)
        and n_views == 8
        and hidden_dim is None
        and encoder_effective_rank is None
    )
    evidence_tier: EvidenceTier = "tested" if is_exact_tested_regime else "extrapolated"
    warnings: list[str] = []
    rationale: list[str] = []

    if not is_exact_tested_regime:
        warnings.append(
            f"Configuration (loss={loss_key!r}, d_encoder={d_encoder}, B={batch_size}, V={n_views}) "
            "is outside the warm-start BERT-base calibration regime (d=768, B in {64,128}, V=8, "
            "default width); treat as an extrapolated starting heuristic (for small from-scratch "
            "vision encoders such as ViT-S/8, also compare the wider 2-hidden 2048->2048->256 BN "
            "reference head)."
        )
    if prefer_depth_2 and not (loss_key in _COVARIANCE_LOSSES and deployment_target == "in_modality"):
        warnings.append(
            "prefer_depth_2=True only applies to in-modality covariance-loss recipes; ignored here."
        )

    # ------------------------------------------------------------------
    # Q1: Projector necessity & safe width bounds (uniform d // 2 cap)
    # ------------------------------------------------------------------
    use_projector = d_encoder >= 16
    max_safe_d = max(1, d_encoder // 2)
    min_safe_d = min(64, max(1, d_encoder // 4))
    if encoder_has_final_ln and not use_projector:
        warnings.append(
            "Tiny d_encoder < 16 with final LayerNorm leaves minimal nullspace for shielding."
        )

    # ------------------------------------------------------------------
    # Q2: Output width d_out
    # ------------------------------------------------------------------
    if not use_projector:
        d_out = int(d_encoder)
    elif loss_key in _COVARIANCE_LOSSES:
        cov_hi = min(max_safe_d, 512)
        cov_lo = min(min_safe_d, cov_hi)
        target_raw = (
            max(128, min(256, 2 * (batch_size - 1)))
            if cov_hi >= 128
            else 2 * (batch_size - 1)
        )
        if encoder_effective_rank is not None:
            # Soft cap to avoid requesting far more output dims than an already-trained encoder's rank
            rank_cap = int(round(min(cov_hi, max(cov_lo, encoder_effective_rank))))
            target_raw = min(target_raw, rank_cap)
        d_out = _round_nice_dim(target_raw, cov_lo, cov_hi)
    elif loss_key in _FIXED_GAUSSIAN_LOSSES:
        g_hi = min(max_safe_d, 256)
        g_lo = min(min_safe_d, g_hi)
        d_out = _round_nice_dim(256, g_lo, g_hi)
    else:
        s_hi = min(max_safe_d, 256)
        s_lo = min(min_safe_d, s_hi)
        d_out = _round_nice_dim(256, s_lo, s_hi)

    # ------------------------------------------------------------------
    # Q3 & Q4: Normalization, Head Class, and Deploy Layer
    # ------------------------------------------------------------------
    default_hidden = (
        max(2048, 2 * d_encoder)
        if d_encoder >= 768
        else max(256, 2 * d_encoder)
    )
    h_width: int | None = int(hidden_dim) if hidden_dim is not None else int(default_hidden)

    head_class: HeadClass
    n_hidden: int
    norm: NormKind
    activation: ActivationKind
    deploy_layer: DeployLayer

    if not use_projector:
        head_class, n_hidden, norm, activation, deploy_layer = (
            "identity",
            0,
            "none",
            "none",
            "encoder_H",
        )
        h_width = None
        rationale.append(
            f"d_encoder={d_encoder} < 16: keeping identity head and deploying encoder_H."
        )
    elif loss_key in _FIXED_GAUSSIAN_LOSSES:
        if allow_batch_mixing:
            head_class = "mlp"
            n_hidden = 1
            norm = "batch"
            activation = "gelu"
            deploy_layer = "encoder_H"
            if loss_key == "sigreg":
                rationale.append(
                    "SIGReg with trainable MLP: hidden BatchNorm outperformed LayerNorm by "
                    "+10.45 pp on MLM BERT-base and +37.79 pp on from-scratch 384d BERT "
                    "(and unnormalized MLP by +41.63 pp); on contrastively pretrained BGE-large "
                    "the BN-vs-LN accuracy gap narrowed while LN still raised clipping 14x "
                    "(3% -> 42%). Deploy encoder_H (+4.3 to +13.4 pp over head_Z on PRH)."
                )
            else:
                rationale.append(
                    f"Fixed-target Gaussianizer ({loss_key}, extrapolated): starting with "
                    "1-hidden BatchNorm+GELU MLP and deploying encoder_H."
                )
            if batch_size * n_views < 32:
                warnings.append(
                    f"Effective BN batch B*V={batch_size * n_views} is small; BN statistics may be noisy."
                )
        else:
            head_class = "rand_orth"
            n_hidden = 0
            norm = "none"
            activation = "none"
            deploy_layer = "encoder_H"
            h_width = None
            warnings.append(
                f"allow_batch_mixing=False disables BatchNorm inside the head; prefer switching "
                f"the loss to 'mmse_lw' with norm='none' if batch mixing in the head is disallowed. "
                f"Under {loss_key}, frozen rand_orth beat MLP+LN on MLM BERT-base (+1.97 pp) but "
                "trailed MLP+LN on contrastively pretrained BGE-large despite LN's 42% clipping."
            )
            rationale.append(
                "Frozen orthonormal head without head-level batch mixing; deploy encoder_H."
            )
    elif loss_key in _COVARIANCE_LOSSES:
        if deployment_target == "cross_modal_prh":
            if aligner == "procrustes":
                head_class = "mlp"
                n_hidden = 1
                norm = "batch" if allow_batch_mixing else "none"
                activation = "gelu"
                deploy_layer = "head_Z"
                warnings.append(
                    "MLP head_Z led unwhitened Procrustes on pretrained BERT-base and BGE-large "
                    "(+6 to +11 pp over encoder_H), but reversed on from-scratch 384d text where "
                    "wide_linear encoder_H led (70.90% vs 68.21%); compare both on validation."
                )
                rationale.append(
                    f"Cross-modal PRH with unwhitened Procrustes ({loss_key}): 1-hidden GELU MLP "
                    f"(norm={norm}) with deploy_layer='head_Z' (pretrained text default)."
                )
            else:
                head_class = "wide_linear"
                n_hidden = 1
                norm = "none"
                activation = "none"
                deploy_layer = "encoder_H"
                # Ensure wide_linear is genuinely overparameterized (>= d_encoder)
                if h_width is not None and h_width < d_encoder:
                    warnings.append(
                        f"Provided hidden_dim={h_width} < d_encoder={d_encoder} turns wide_linear "
                        "into a bottleneck."
                    )
                rationale.append(
                    f"Cross-modal PRH (aligner={aligner}) under {loss_key}: overparameterized "
                    "wide_linear head (d_enc -> H -> d_out, norm=none) preserves higher encoder "
                    "effective rank and protects unwhitened encoder_H Procrustes (+5.7 to +10.2 pp) "
                    "and from-scratch TS->text Ridge (+3.3 pp), with a -1.0 to -2.8 pp trade-off "
                    "on text->TS Ridge vs nonlinear MLPs in OOD checks; deploy encoder_H."
                )
        else:
            head_class = "mlp"
            activation = "gelu"
            deploy_layer = "encoder_H"
            if prefer_depth_2:
                n_hidden = 2
                norm = "layer"
                rationale.append(
                    f"In-modality {loss_key} (prefer_depth_2=True): 2-hidden LN+GELU MLP reached "
                    "peak warm-start BERT-base encoder retrieval (97.30% val novel R@1; head_Z "
                    "reached 98.50% in-distribution, while encoder_H is the safer default for "
                    "transfer)."
                )
            elif allow_batch_mixing:
                n_hidden = 1
                norm = "batch"
                rationale.append(
                    f"In-modality {loss_key}: 1-hidden BN+GELU MLP (96.71% val novel R@1 on "
                    "warm-start BERT-base, 0% grad clipping); deploy encoder_H by default (keeping "
                    "head_Z adds ~+1.2 pp in-distribution on text and +1.0 pp linear on ViT-S/8)."
                )
            else:
                n_hidden = 1
                norm = "none"
                rationale.append(
                    f"In-modality {loss_key} with allow_batch_mixing=False: 1-hidden unnormalized "
                    "GELU MLP avoids cross-example mixing in the projector forward pass (note: "
                    "MMSE-LW still couples examples through batch covariance in the loss); beat "
                    "LN+GELU on BERT-base (96.39% vs 95.70%) and matched BN on BGE-large/scratch "
                    "text without collapse."
                )
    else:
        head_class = "mlp"
        n_hidden = 1
        norm = "batch" if (loss_key == "shared_gaussianization" and allow_batch_mixing) else "none"
        activation = "gelu"
        deploy_layer = "encoder_H"
        if loss_key == "shared_gaussianization":
            rationale.append(
                "SharedGaussianization L2-normalizes views internally before chi-radius rescaling; "
                "starting with 1-hidden MLP and deploying encoder_H (extrapolated)."
            )
        else:
            rationale.append(
                f"Spherical/contrastive loss ({loss_key}, extrapolated): starting with 1-hidden "
                "GELU MLP (raw final linear output; internal loss normalization stays intact) "
                "and deploying encoder_H."
            )

    # ------------------------------------------------------------------
    # Post-selection diagnostics & unlabeled norm-budget check (after d_out is finalized!)
    # ------------------------------------------------------------------
    norm_budget_ratio: float | None = None
    if encoder_mean_sq_norm is not None and head_class in ("identity", "rand_orth"):
        norm_budget_ratio = float(encoder_mean_sq_norm) / float(d_out)
        if head_class == "rand_orth" and loss_key in _FIXED_GAUSSIAN_LOSSES and norm_budget_ratio < 1.0:
            raw_cap = int(math.floor(0.8 * encoder_mean_sq_norm))
            if raw_cap >= 1:
                new_d = _round_nice_dim(raw_cap, min(16, raw_cap), min(raw_cap, max_safe_d))
                if new_d < d_out:
                    d_out = new_d
                    evidence_tier = "extrapolated"
                    norm_budget_ratio = float(encoder_mean_sq_norm) / float(d_out)
                    warnings.append(
                        f"Unlabeled encoder energy E[||h||^2]={encoder_mean_sq_norm:.1f} < initial "
                        f"d_out (norm_budget_deficit); capped frozen orthonormal d_out to {d_out} "
                        f"(E[||h||^2]/d_out = {norm_budget_ratio:.2f})."
                    )
            if norm_budget_ratio < 1.0:
                warnings.append(
                    f"Even at d_out={d_out}, E[||h||^2]/d_out={norm_budget_ratio:.2f} < 1.0; "
                    "add a learned scalar gain or switch to a trainable head."
                )

    mmse_slope_ceiling: float | None = None
    if loss_key == "mmse_lw":
        mmse_slope_ceiling = float(min(d_out, batch_size - 1)) / (2.0 * float(d_out))
        cmp_str = f"< d_encoder={d_encoder}" if d_out < d_encoder else f"== d_encoder={d_encoder}"
        rationale.append(
            f"Final d_out={d_out} ({cmp_str}, <= 512 for Cholesky cost); "
            f"MMSE fixed-N centroid-expansion slope bound min(D, B-1)/(2D) = {mmse_slope_ceiling:.3f}."
        )
    elif loss_key == "logdet_snr":
        cmp_str = f"< d_encoder={d_encoder}" if d_out < d_encoder else f"== d_encoder={d_encoder}"
        rationale.append(
            f"Final d_out={d_out} ({cmp_str}, <= 512 for Cholesky cost; extrapolated)."
        )
    elif use_projector:
        rationale.append(
            f"Final d_out={d_out} (strictly below d_encoder={d_encoder})."
        )

    if loss_key in _COVARIANCE_LOSSES:
        if batch_size * n_views - 1 <= d_out:
            warnings.append(
                f"B*V - 1 = {batch_size * n_views - 1} <= d_out = {d_out}: unshrunk covariance "
                "stalls near 1 - (B-1)/D; keep shrink=True."
            )
        if d_out > 4 * (batch_size - 1):
            warnings.append(
                f"d_out={d_out} > 4*(B-1)={4 * (batch_size - 1)}; monitor convergence speed."
            )

    return ProjectorSpec(
        loss=loss_key,
        d_encoder=int(d_encoder),
        batch_size=int(batch_size),
        n_views=int(n_views),
        deployment_target=deployment_target,
        aligner=aligner,
        use_projector=use_projector,
        head_class=head_class,
        d_out=int(d_out),
        hidden_dim=int(h_width) if h_width is not None else None,
        n_hidden=int(n_hidden),
        norm=norm,
        activation=activation,
        deploy_layer=deploy_layer,
        evidence_tier=evidence_tier,
        mmse_slope_ceiling=mmse_slope_ceiling,
        norm_budget_ratio=norm_budget_ratio,
        warnings=tuple(warnings),
        rationale=tuple(rationale),
    )


def build_projector(spec: ProjectorSpec, *, seed: int = 0) -> nn.Module:
    """Instantiate a PyTorch projection head from a ``ProjectorSpec``.

    Deterministically honors ``seed`` without mutating global CPU or CUDA RNG state, accepts
    both 2D ``(N, d_encoder)`` and 3D ``(V, B, d_encoder)`` tensors safely (flattening leading
    dims around ``BatchNorm1d``), uses uniform ``bias=False`` on hidden layers, and always leaves
    the final linear output unnormalized.
    """
    if spec.head_class == "identity":
        return nn.Identity()
    if spec.head_class == "rand_orth":
        return OrthonormalProjection(spec.d_encoder, spec.d_out, seed=seed)

    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(int(seed))
        if spec.head_class == "linear":
            return nn.Linear(spec.d_encoder, spec.d_out, bias=True)

        if spec.hidden_dim is None or spec.n_hidden < 1:
            raise ValueError(f"Invalid hidden configuration in spec: {spec}")

        layers: list[nn.Module] = []
        cur = spec.d_encoder
        for _ in range(spec.n_hidden):
            layers.append(nn.Linear(cur, spec.hidden_dim, bias=False))
            if spec.norm == "batch":
                layers.append(nn.BatchNorm1d(spec.hidden_dim))
            elif spec.norm == "layer":
                layers.append(nn.LayerNorm(spec.hidden_dim))
            if spec.activation == "gelu":
                layers.append(nn.GELU())
            cur = spec.hidden_dim
        layers.append(nn.Linear(cur, spec.d_out, bias=True))
        return _ShapePreservingSequential(*layers)


__all__ = [
    "OrthonormalProjection",
    "ProjectorSpec",
    "build_projector",
    "design_projector",
]
