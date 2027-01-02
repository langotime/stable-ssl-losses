"""Label-free SSL projector starting heuristic & PyTorch builder.

Mental model — one starting default and two physical switches:
  A training projector sits between the encoder's representation ``H`` and the SSL loss input ``Z``,
  absorbing loss-specific geometric pressure while letting ``H`` serve downstream readouts.

  - **Starting default:** ``d_encoder -> H -> d_out`` with hidden ``BatchNorm1d + GELU``
    (for covariance losses, fixed-target Gaussianizers, and ``shared_gaussianization``; spherical
    and contrastive objectives that normalize inside the loss default to ``norm="none"``),
    raw linear final output (no final LN/L2), ``d_out <= min(256, d_encoder // 2)``,
    ``H = max(2048, 2 * d_encoder)``, and deploy ``encoder_H``.
  - **Switch 1 — Batch mixing inside the head (``allow_batch_mixing``):**
    Scale-invariant covariance losses (``mmse_lw``, ``logdet_snr``) work cleanly without head
    normalization (``norm="none"``), avoiding small-batch ``BN`` noise, ``SyncBatchNorm``, and
    ``train``/``eval`` head drift (note: the loss itself still computes batch statistics).
    Fixed-target Gaussianizers (``sigreg``, ``visreg``) and default uncentered
    ``shared_gaussianization`` rely empirically on hidden ``BatchNorm1d``; when head-level batch
    mixing is disallowed, the constructor warns and sets ``spec.recommended_loss = "mmse_lw"``
    (advisory: re-run ``design_projector("mmse_lw", ...)`` if switching losses — for balanced
    long-horizon vision ``B >= 256``, ``SharedGaussianizationLoss(center_views=True)`` is also a
    validated non-BN alternative using local-rank batch centering inside the loss).
  - **Switch 2 — Geometry preservation (``preserve_encoder_geometry``):**
    Nonlinear MLPs compress encoder effective rank to maximize view separation. Keep an MLP for
    retrieval, linear probes, and Ridge readouts; if post-hoc linear whitening on ``encoder_H`` is
    permitted at inference, train-fit Tikhonov-damped ZCA (``eta = 0.1-0.3`` on SSL features, zero
    extra cross-modal pairs) closed the ``+7`` to ``+11 pp`` MantisV2 Procrustes gap to ``head_Z``
    on 7/7 archived MMSE-LW MLP checkpoints (``#70``; anchor-specific vs. ``catch22+FFT``). When strictly **unwhitened** rigid angles on
    ``encoder_H`` or higher encoder effective rank matter most, set ``preserve_encoder_geometry=True``
    under covariance losses for ``wide_linear`` (``norm="none"``, ``activation="none"``), or test
    ``ShieldedResidualIsometricHead`` (``rho = 0.5``; ``#74`` recovered ``+7.9/+11.1 pp`` unwhitened
    ``H`` Procrustes vs ``BN+MLP``, though retrieval/Ridge vs ``wide_linear`` remained inconclusive).
    Orthogonalizing only ``W_2`` (``SemiOrthogonalOutMLP``, ``#75``) did not protect unwhitened ``H``.

Mathematical constraints (mechanically checked in ``lean/StableSSL/Projectors/ConstructorLaws.lean``):
  - ``mmse_batch_slope_bound``: fixed-noise MMSE centroid-expansion slope magnitude is at most
    ``min(D, B - 1) / (2D)`` regardless of SNR.
  - ``norm_budget_deficit``: for semi-orthogonal ``W`` (``W^T W = I_D``) and mean squared encoder
    norm ``R^2 < D``, average coordinate (and expected uniform slice) variance is at most
    ``R^2 / D < 1``.
  - ``lw_shift_invariant`` / ``lw_alpha_orth_scale_invariant`` / ``lw_orth_scale_invariant``:
    shrunk + relative-jittered MMSE-LW is invariant to Euclidean similarities ``z -> a Q z + b``
    above absolute numerical floors, whereas ``ln_nonconstant_fixed_point_vs_bn`` constructs a
    non-collapsed output LayerNorm fixed point where BatchNorm restores column mean 0 and var 1.

Empirical status:
  - ``evidence_tier="tested"`` is assigned ONLY when the **resolved** architecture matches one of
    the exact 3-seed warm-start BERT-base factorial cells (``d_encoder == 768``,
    ``batch_size == 128``, ``n_views == 8``, ``d_out == 256``, ``hidden_dim == 2048``,
    ``deploy_layer == "encoder_H"``). Note: the API cannot distinguish warm-start BERT from a
    from-scratch or vision encoder by dimensions alone.
  - All other resolved recipes (other widths, batch sizes, depths, overrides, or losses) are
    labeled ``evidence_tier="extrapolated"``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor, nn

CapacityKind = Literal["standard", "compact"]
DeploymentTarget = Literal["in_modality", "cross_modal_prh"]
AlignerKind = Literal["cosine", "ridge", "procrustes"]
HeadClass = Literal["identity", "rand_orth", "linear", "wide_linear", "mlp"]
NormKind = Literal["none", "batch", "layer"]
ActivationKind = Literal["none", "gelu"]
DeployLayer = Literal["encoder_H", "head_Z"]
EvidenceTier = Literal["tested", "extrapolated"]

_VALID_CAPACITIES = frozenset({"standard", "compact"})
_VALID_TARGETS = frozenset({"in_modality", "cross_modal_prh"})
_VALID_ALIGNERS = frozenset({"cosine", "ridge", "procrustes"})
_COVARIANCE_LOSSES = frozenset({"mmse_lw", "nested_mmse_lw", "randblock_mmse_lw", "logdet_snr"})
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
_PROJECTOR_FREE_LOSSES = frozenset(
    {
        "split_camr",
        "split_soft_nsr",
        "dual_spectral_camr",
        "xfit_reliability",
        "split_ai_camr",
        "kb_lmi",
        "kb_ifr",
        "kb_erhd",
        "frozen_orth",
        "pl_lmi",
        "clpr",
    }
)
_KNOWN_LOSSES = (
    _COVARIANCE_LOSSES
    | _FIXED_GAUSSIAN_LOSSES
    | _SPHERICAL_OR_NORM_LOSSES
    | _PROJECTOR_FREE_LOSSES
)

# Exact 3-seed warm-start BERT-base factorial cells (d=768, B=128, V=8, H=2048, D=256, deploy=H).
_TESTED_CELLS = frozenset(
    {
        ("mmse_lw", "mlp", 1, "batch", "gelu"),
        ("mmse_lw", "mlp", 1, "none", "gelu"),
        ("mmse_lw", "mlp", 2, "layer", "gelu"),
        ("mmse_lw", "wide_linear", 1, "none", "none"),
        ("sigreg", "mlp", 1, "batch", "gelu"),
    }
)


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
    recommended_loss: str | None = None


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
    allow_batch_mixing: bool = True,
    preserve_encoder_geometry: bool = False,
    capacity: CapacityKind = "standard",
    n_hidden: int | None = None,
    hidden_dim: int | None = None,
    encoder_has_final_ln: bool = True,
    encoder_mean_sq_norm: float | None = None,
    encoder_effective_rank: float | None = None,
    deployment_target: DeploymentTarget = "in_modality",
    aligner: AlignerKind = "cosine",
    prefer_depth_2: bool = False,
) -> ProjectorSpec:
    """Design a starting SSL training projector without downstream labels.

    Starts from one default head (``d_encoder -> H -> d_out``, hidden ``BatchNorm1d + GELU`` for
    covariance/Gaussianizer losses or ``norm="none"`` for internally-normalized spherical losses,
    raw linear final output, ``d_out <= min(256, d_encoder // 2)``, deploy ``encoder_H``) and
    applies two physical switches:

    1. ``allow_batch_mixing=False``: disables ``BatchNorm1d`` inside the head. Scale-invariant
       covariance losses switch cleanly to ``norm="none"``; fixed-target Gaussianizers and
       ``shared_gaussianization`` warn and set ``recommended_loss="mmse_lw"`` (advisory: re-call
       ``design_projector("mmse_lw", ...)`` after switching losses).
    2. ``preserve_encoder_geometry=True`` (or legacy ``deployment_target="cross_modal_prh"``
       with ``aligner="procrustes"``): uses an overparameterized ``wide_linear`` head
       (``norm="none"``, ``activation="none"``) under covariance losses to preserve higher encoder
       effective rank and protect rigid unwhitened ``encoder_H`` geometry.

    Args:
        loss: Canonical loss key from ``LOSS_REGISTRY`` (e.g. ``"mmse_lw"``, ``"sigreg"``).
        d_encoder: Backbone output feature dimension ``d``.
        batch_size: Distinct objects ``B`` per training step (not ``B * V``).
        n_views: Augmented views ``V`` per object (default 2).
        allow_batch_mixing: Set ``False`` when per-GPU batch size is small, gradient accumulation
            or grouped/imbalanced batches make ``BatchNorm1d`` noisy, ``SyncBatchNorm`` is
            undesirable, or identical ``train()``/``eval()`` head behavior is required.
        preserve_encoder_geometry: Set ``True`` when rigid unwhitened angles on ``encoder_H``
            (e.g. unwhitened Procrustes) or higher encoder effective rank are prioritized over
            in-modality separation.
        capacity: ``"standard"`` (default, ``H = max(2048, 2 * d_encoder)`` across all widths) or
            ``"compact"`` (``H = max(256, 2 * d_encoder)``, lightweight head for small backbones).
        n_hidden: Optional integer hidden-layer count (``1`` or ``2``) for trainable MLPs.
            Defaults to ``1`` across all modalities. For from-scratch ``ViT-S/8`` with
            ``MMSE-LW`` (``ImageNette``, ``B=256``, 4 global crops, 100 epochs, 2 seeds), passing
            ``n_hidden=2`` with ``capacity="standard"`` (``H=2048``, keeping ``BatchNorm1d +
            GELU`` — unlike legacy ``prefer_depth_2=True``, which selects ``LayerNorm``) added
            ``+1.15 pp`` on ``encoder_H`` linear probe over ``n_hidden=1`` (where widening alone
            did not close the ``H_lin`` gap; also check ``head_Z`` on validation). Note that
            ``evidence_tier`` still returns ``"extrapolated"`` outside the 3-seed warm-start
            ``BERT-base`` grid.
        hidden_dim: Explicit hidden width override for ``wide_linear`` / ``mlp`` heads.
        encoder_has_final_ln: Whether the encoder ends with LayerNorm / RMSNorm.
        encoder_mean_sq_norm: Optional unlabeled estimate of ``E[||h||_2^2]`` (used to check
            ``norm_budget_deficit`` for unscaled frozen orthonormal heads).
        encoder_effective_rank: Optional unlabeled pretrained encoder RankMe estimate (do not pass
            a collapsed random-init rank; used only as a soft upper cap on ``d_out``).
        deployment_target: Legacy compatibility alias (``"in_modality"`` or ``"cross_modal_prh"``).
            Prefer ``preserve_encoder_geometry`` directly.
        aligner: Legacy compatibility readout hint (``"cosine"``, ``"ridge"``, or ``"procrustes"``).
            With ``deployment_target="cross_modal_prh"``, ``"procrustes"`` enables
            ``preserve_encoder_geometry`` (``wide_linear`` + ``encoder_H``), while ``"ridge"``
            keeps the default MLP + ``encoder_H``.
        prefer_depth_2: Legacy compatibility alias for the 2-hidden ``LayerNorm + GELU``
            covariance-loss recipe (ignored with a warning for non-covariance losses).
    """
    loss_key = loss.strip().lower()
    if loss_key not in _KNOWN_LOSSES:
        valid = ", ".join(sorted(_KNOWN_LOSSES))
        raise ValueError(f"Unknown loss {loss!r}; valid options: {valid}")
    if capacity not in _VALID_CAPACITIES:
        raise ValueError(f"Unknown capacity {capacity!r}; valid: {sorted(_VALID_CAPACITIES)}")
    if deployment_target not in _VALID_TARGETS:
        raise ValueError(
            f"Unknown deployment_target {deployment_target!r}; valid: {sorted(_VALID_TARGETS)}"
        )
    if aligner not in _VALID_ALIGNERS:
        raise ValueError(f"Unknown aligner {aligner!r}; valid: {sorted(_VALID_ALIGNERS)}")
    if isinstance(d_encoder, bool) or not isinstance(d_encoder, int) or d_encoder < 2:
        raise ValueError(f"d_encoder must be an int >= 2, got {d_encoder!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 2:
        raise ValueError(f"batch_size must be an int >= 2, got {batch_size!r}")
    if isinstance(n_views, bool) or not isinstance(n_views, int) or n_views < 2:
        raise ValueError(f"n_views must be an int >= 2, got {n_views!r}")
    if n_hidden is not None and (
        isinstance(n_hidden, bool) or not isinstance(n_hidden, int) or n_hidden not in (1, 2)
    ):
        raise ValueError(f"n_hidden must be 1 or 2, got {n_hidden!r}")
    if hidden_dim is not None and (
        isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1
    ):
        raise ValueError(f"hidden_dim must be an int >= 1, got {hidden_dim!r}")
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

    warnings: list[str] = []
    rationale: list[str] = []
    recommended_loss: str | None = None

    if prefer_depth_2 and loss_key not in _COVARIANCE_LOSSES:
        warnings.append(
            "prefer_depth_2=True is a legacy covariance-loss alias and is ignored here; "
            "pass n_hidden=2 explicitly to test a 2-hidden MLP."
        )

    # ------------------------------------------------------------------
    # Step 1: Output width d_out (uniform d // 2 cap)
    # ------------------------------------------------------------------
    use_projector = (d_encoder >= 16) and (loss_key not in _PROJECTOR_FREE_LOSSES)
    max_safe_d = max(1, d_encoder // 2)
    min_safe_d = min(64, max(1, d_encoder // 4))
    if encoder_has_final_ln and d_encoder < 16:
        warnings.append(
            "Tiny d_encoder < 16 with final LayerNorm leaves minimal room for a bottleneck head."
        )

    if not use_projector:
        d_out = int(d_encoder)
    elif loss_key in _COVARIANCE_LOSSES:
        cov_hi = min(max_safe_d, 512)
        cov_lo = min(min_safe_d, cov_hi)
        target_raw = min(256, 2 * (batch_size - 1))
        if encoder_effective_rank is not None:
            rank_cap = int(round(min(cov_hi, max(cov_lo, encoder_effective_rank))))
            target_raw = min(target_raw, rank_cap)
        d_out = _round_nice_dim(target_raw, cov_lo, cov_hi)
    else:
        g_hi = min(max_safe_d, 256)
        g_lo = min(min_safe_d, g_hi)
        d_out = _round_nice_dim(256, g_lo, g_hi)

    # ------------------------------------------------------------------
    # Step 2: Starting default + 2 physical switches
    # ------------------------------------------------------------------
    default_hidden = (
        max(2048, 2 * d_encoder)
        if capacity == "standard"
        else max(256, 2 * d_encoder)
    )
    h_width: int | None = int(hidden_dim) if hidden_dim is not None else int(default_hidden)
    want_preserve = preserve_encoder_geometry or (
        deployment_target == "cross_modal_prh" and aligner == "procrustes"
    )
    use_legacy_depth2 = prefer_depth_2 and loss_key in _COVARIANCE_LOSSES and n_hidden is None
    requested_depth = int(n_hidden) if n_hidden is not None else (2 if use_legacy_depth2 else 1)

    head_class: HeadClass
    out_n_hidden: int
    norm: NormKind
    activation: ActivationKind
    deploy_layer: DeployLayer = "encoder_H"

    if not use_projector:
        head_class, out_n_hidden, norm, activation = "identity", 0, "none", "none"
        h_width = None
        if loss_key in (_FIXED_GAUSSIAN_LOSSES | {"shared_gaussianization"}) and not allow_batch_mixing:
            recommended_loss = "mmse_lw"
            warnings.append(
                f"{loss_key} without BatchNorm is discouraged; consider switching the loss to "
                "'mmse_lw' (advisory: re-call design_projector('mmse_lw', ...) after switching)."
            )
        if n_hidden is not None or hidden_dim is not None:
            warnings.append(
                "n_hidden/hidden_dim ignored for identity head "
                f"({'projector-free loss' if loss_key in _PROJECTOR_FREE_LOSSES else 'd_encoder < 16'})."
            )
        if loss_key in _PROJECTOR_FREE_LOSSES:
            rationale.append(
                f"{loss_key} is a projector-free objective designed to operate directly on "
                "encoder_H via an identity head (no trainable projection MLP required)."
            )
        else:
            rationale.append(
                f"d_encoder={d_encoder} < 16: keeping identity head and deploying encoder_H."
            )
    elif loss_key in _FIXED_GAUSSIAN_LOSSES and not allow_batch_mixing:
        head_class, out_n_hidden, norm, activation = "rand_orth", 0, "none", "none"
        h_width = None
        recommended_loss = "mmse_lw"
        if n_hidden is not None or hidden_dim is not None:
            warnings.append("n_hidden/hidden_dim ignored for frozen orthonormal fallback head.")
        warnings.append(
            f"{loss_key} empirically relies on hidden BatchNorm1d. When head-level batch mixing "
            "is disallowed, prefer switching the loss to 'mmse_lw' with norm='none' "
            "(recommended_loss='mmse_lw'; re-call design_projector('mmse_lw', ...) to build the "
            "MMSE-LW head) instead of pairing SIGReg with LayerNorm or a frozen head."
        )
        rationale.append(
            "Fallback frozen orthonormal head without head-level batch mixing; deploy encoder_H "
            "(prefer switching loss to mmse_lw + norm='none')."
        )
    elif want_preserve and loss_key in _COVARIANCE_LOSSES:
        head_class, out_n_hidden, norm, activation = "wide_linear", 1, "none", "none"
        if n_hidden is not None and n_hidden != 1:
            warnings.append(
                f"n_hidden={n_hidden} ignored for wide_linear head (uses 1 linear hidden layer)."
            )
        if h_width is not None and h_width < d_encoder:
            warnings.append(
                f"Provided hidden_dim={h_width} < d_encoder={d_encoder} turns wide_linear "
                "into a bottleneck."
            )
        rationale.append(
            f"Geometry-preserving wide_linear head (d_enc -> {h_width} -> {d_out}, norm=none) "
            "keeps higher encoder effective rank and protects unwhitened encoder_H Procrustes "
            "(+5.7 to +10.2 pp vs MLP), trading -3.6 pp BGE retrieval and -1.0 to -2.8 pp "
            "text->TS Ridge; deploy encoder_H."
        )
        if aligner == "procrustes":
            rationale.append(
                "Pretrained Procrustes tip: if training with an MMSE-LW MLP instead, also evaluate "
                "head_Z on validation (+6 to +11 pp over encoder_H on pretrained text, though "
                "from-scratch text favored wide_linear encoder_H)."
            )
    else:
        head_class = "mlp"
        out_n_hidden = requested_depth
        activation = "gelu"
        if want_preserve:
            warnings.append(
                f"preserve_encoder_geometry=True is only validated with wide_linear under "
                f"covariance losses; keeping MLP under {loss_key} and deploying encoder_H."
            )
        if loss_key in _FIXED_GAUSSIAN_LOSSES:
            norm = "batch"
            rationale.append(
                f"Starting {out_n_hidden}-hidden BatchNorm+GELU MLP for fixed-target Gaussianizer "
                f"({loss_key}) with raw linear output; deploy encoder_H (consistently beats "
                "head_Z under SIGReg)."
            )
        elif loss_key in _COVARIANCE_LOSSES:
            if use_legacy_depth2:
                norm = "layer"
            elif allow_batch_mixing:
                norm = "batch"
            else:
                norm = "none"
            if norm == "none":
                rationale.append(
                    f"Starting {out_n_hidden}-hidden unnormalized GELU MLP for scale-invariant "
                    f"{loss_key}: removes cross-example mixing inside the head forward pass "
                    "(note: the loss still computes batch covariance) with identical train/eval "
                    "head behavior; deploy encoder_H."
                )
            else:
                rationale.append(
                    f"Starting {out_n_hidden}-hidden {norm}+GELU MLP for {loss_key} with raw "
                    "linear output; deploy encoder_H."
                )
        elif loss_key == "shared_gaussianization":
            if allow_batch_mixing:
                norm = "batch"
                rationale.append(
                    f"Starting {out_n_hidden}-hidden BatchNorm+GELU MLP for shared_gaussianization "
                    "(extrapolated) with raw linear output; deploy encoder_H."
                )
            else:
                norm = "none"
                recommended_loss = "mmse_lw"
                warnings.append(
                    "shared_gaussianization empirically relies on BatchNorm under its default "
                    "center_views=False (dropped -19.2 pp under vision LayerNorm). When "
                    "head-level batch mixing is disallowed, either pass center_views=True on "
                    "SharedGaussianizationLoss (uses local-rank batch mean inside the loss; "
                    "reaches 88.93% LN / 88.08% norm='none' at 400-ep ImageNette B=256, leading "
                    "MMSE-LW LN 87.91% after trailing at ep 100, while still 1.2-2.0 pp behind "
                    "hidden BN) or switch to 'mmse_lw' with norm='none' (recommended_loss='mmse_lw'; "
                    "re-call design_projector('mmse_lw', ...) after switching — MMSE-LW remains "
                    "the default for text, small batches, short schedules, and unvalidated regimes)."
                )
                rationale.append(
                    f"Unnormalized {out_n_hidden}-hidden GELU MLP fallback for "
                    "shared_gaussianization (extrapolated); deploy encoder_H."
                )
        else:
            norm = "none"
            rationale.append(
                f"Starting {out_n_hidden}-hidden unnormalized GELU MLP for internally-normalized "
                f"loss ({loss_key}, extrapolated) with raw linear output; deploy encoder_H."
            )

    if norm == "batch" and batch_size * n_views < 32:
        warnings.append(
            f"Effective BN batch B*V={batch_size * n_views} is small; BN statistics may be noisy "
            "(consider 'mmse_lw' with allow_batch_mixing=False)."
        )

    # ------------------------------------------------------------------
    # Step 3: Post-selection diagnostics & resolved evidence tier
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

    is_resolved_tested = (
        d_encoder == 768
        and batch_size == 128
        and n_views == 8
        and d_out == 256
        and h_width == 2048
        and deploy_layer == "encoder_H"
        and (loss_key, head_class, out_n_hidden, norm, activation) in _TESTED_CELLS
    )
    evidence_tier: EvidenceTier = "tested" if is_resolved_tested else "extrapolated"
    if not is_resolved_tested:
        warnings.append(
            f"Resolved recipe ({loss_key}, {head_class}, n_hidden={out_n_hidden}, norm={norm}, "
            f"d={d_encoder}, H={h_width}, D={d_out}, B={batch_size}, V={n_views}) is outside the "
            "3-seed warm-start BERT-base factorial cells (d=768, H=2048, D=256, B=128, V=8); "
            "treat as an extrapolated starting heuristic."
        )

    mmse_slope_ceiling: float | None = None
    cmp_str = f"< d_encoder={d_encoder}" if d_out < d_encoder else f"== d_encoder={d_encoder}"
    if loss_key == "mmse_lw":
        mmse_slope_ceiling = float(min(d_out, batch_size - 1)) / (2.0 * float(d_out))
        rationale.append(
            f"Output width d_out={d_out} ({cmp_str}; conservative statistical/rank cap <= 512 — "
            "wider D = 1024..8192 is fast via MMSELWLoss(solver='auto') Row-Space Shrunk "
            "Woodbury whenever V*B - 1 <= D // 2); fixed-N centroid-expansion slope ceiling "
            f"min(D, B-1)/(2D) = {mmse_slope_ceiling:.3f}."
        )
    elif loss_key == "logdet_snr":
        rationale.append(
            f"Output width d_out={d_out} ({cmp_str}, <= 512 for dense Cholesky cost; extrapolated)."
        )
    elif use_projector:
        rationale.append(f"Output width d_out={d_out} ({cmp_str}).")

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
        n_hidden=int(out_n_hidden),
        norm=norm,
        activation=activation,
        deploy_layer=deploy_layer,
        evidence_tier=evidence_tier,
        mmse_slope_ceiling=mmse_slope_ceiling,
        norm_budget_ratio=norm_budget_ratio,
        warnings=tuple(warnings),
        rationale=tuple(rationale),
        recommended_loss=recommended_loss,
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


def _haar_semi_orthogonal(d_in: int, d_out: int, seed: int) -> Tensor:
    """Return deterministic Haar semi-orthogonal ``P`` of shape ``(d_in, d_out)`` with ``P^T P = I``."""
    if d_out <= 0 or d_out > d_in:
        raise ValueError(f"Expected 1 <= d_out <= d_in, got d_out={d_out}, d_in={d_in}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    a = torch.randn(d_in, d_in, generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(a, mode="complete")
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    q = q * signs.unsqueeze(0)
    return q[:, :d_out].contiguous().to(torch.float32)


class ShieldedResidualIsometricHead(nn.Module):
    """Shielded rho-controlled residual-isometric head: ``Z = HP + rho * s * F_c(HP)``.

    Row convention: ``P in R^{d_in x d_out}`` with ``P^T P = I_{d_out}`` (via Householder
    parametrization when ``trainable_p=True`` or frozen Haar buffer when ``trainable_p=False``).
    The nonlinear residual takes *only* ``X = HP`` (never full ``H``), preserving shielding of
    the orthogonal complement ``H(I - P P^T)``. In ``train()``, ``F_c`` is centered across rows
    and scaled by ``||X_c||_F / (||F_c||_F + eps)`` (differentiable through both norms so ``Z``
    is degree-1 homogeneous in ``X`` and enforces exact relative energy ratio ``rho``); detached
    EMA buffers ``running_f_mean`` and ``running_scale`` ensure strictly sample-independent
    ``eval()`` outputs. When ``rho == 0.0``, short-circuits directly to ``X = HP``.

    Note: when using AdamW with weight decay, place ``parametrizations.*.original`` parameters
    in a ``weight_decay=0.0`` group so weight decay does not pull ``P`` toward its initial base.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        hidden_dim: int = 2048,
        rho: float = 0.25,
        norm: NormKind = "batch",
        trainable_p: bool = True,
        seed: int = 0,
        ema_momentum: float = 0.1,
    ) -> None:
        super().__init__()
        if d_out <= 0 or d_out > d_in:
            raise ValueError(f"Expected 1 <= d_out <= d_in, got d_out={d_out}, d_in={d_in}")
        if float(rho) < 0.0:
            raise ValueError(f"rho must be >= 0, got {rho}")
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.hidden_dim = int(hidden_dim)
        self.rho = float(rho)
        self.norm = norm
        self.trainable_p = bool(trainable_p)
        self.ema_momentum = float(ema_momentum)

        p_init = _haar_semi_orthogonal(self.d_in, self.d_out, seed=seed)
        if self.trainable_p:
            lin_p = nn.Linear(self.d_in, self.d_out, bias=False)
            self.p_proj: nn.Module = nn.utils.parametrizations.orthogonal(
                lin_p, name="weight", orthogonal_map="householder"
            )
            with torch.no_grad():
                self.p_proj.weight = p_init.T.contiguous()
        else:
            self.p_proj = OrthonormalProjection(self.d_in, self.d_out, seed=seed)

        self.residual: nn.Module | None
        if self.rho > 0.0:
            cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=cuda_devices):
                torch.manual_seed(int(seed) + 1)
                layers: list[nn.Module] = [nn.Linear(self.d_out, self.hidden_dim, bias=False)]
                if norm == "batch":
                    layers.append(nn.BatchNorm1d(self.hidden_dim))
                elif norm == "layer":
                    layers.append(nn.LayerNorm(self.hidden_dim))
                layers.append(nn.GELU())
                layers.append(nn.Linear(self.hidden_dim, self.d_out, bias=False))
                self.residual = nn.Sequential(*layers)
        else:
            self.residual = None

        self.register_buffer("running_f_mean", torch.zeros(self.d_out, dtype=torch.float32))
        self.register_buffer("running_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("num_batches_tracked", torch.zeros((), dtype=torch.long))

    def project_base(self, x: Tensor) -> Tensor:
        """Compute semi-orthogonal base projection ``HP`` accepting ``(..., d_in)``."""
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.d_in)
        y = self.p_proj(x2)
        return y.reshape(*lead, self.d_out)

    def forward(self, x: Tensor) -> Tensor:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.d_in)
        hp = self.p_proj(x2)
        if self.rho == 0.0 or self.residual is None:
            return hp.reshape(*lead, self.d_out)

        f_raw = self.residual(hp)
        if self.training:
            hp_f = hp.float()
            f_f = f_raw.float()
            hp_c = hp_f - hp_f.mean(dim=0, keepdim=True)
            f_mean = f_f.mean(dim=0)
            f_c = f_f - f_mean.unsqueeze(0)
            norm_hp = hp_c.norm()
            norm_f = f_c.norm()
            scale = norm_hp / norm_f.clamp_min(1e-8)
            with torch.no_grad():
                if int(self.num_batches_tracked.item()) == 0:
                    self.running_f_mean.copy_(f_mean.detach())
                    self.running_scale.copy_(scale.detach())
                else:
                    m = self.ema_momentum
                    self.running_f_mean.mul_(1.0 - m).add_(f_mean.detach(), alpha=m)
                    self.running_scale.mul_(1.0 - m).add_(scale.detach(), alpha=m)
                self.num_batches_tracked.add_(1)
            z = hp + (self.rho * scale * f_c).to(dtype=hp.dtype)
        else:
            f_c = f_raw.float() - self.running_f_mean.unsqueeze(0)
            z = hp + (self.rho * self.running_scale * f_c).to(dtype=hp.dtype)
        return z.reshape(*lead, self.d_out)


class SemiOrthogonalOutMLP(nn.Module):
    """Trainable nonlinear lift ``Linear -> Norm -> GELU`` + semi-orthogonal output ``W_2^T W_2 = I``.

    Prevents anisotropic final-layer ``JJ^T`` distortion and shrinkage-refit hacking while
    retaining full trainable hidden capacity. Place ``parametrizations.*.original`` in a
    ``weight_decay=0.0`` AdamW param group.
    """

    def __init__(
        self,
        d_in: int,
        hidden_dim: int,
        d_out: int,
        *,
        norm: NormKind = "batch",
        seed: int = 0,
    ) -> None:
        super().__init__()
        if d_out <= 0 or d_out > hidden_dim:
            raise ValueError(
                f"Expected 1 <= d_out <= hidden_dim, got d_out={d_out}, hidden_dim={hidden_dim}"
            )
        self.d_in = int(d_in)
        self.hidden_dim = int(hidden_dim)
        self.d_out = int(d_out)
        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(int(seed))
            layers: list[nn.Module] = [nn.Linear(self.d_in, self.hidden_dim, bias=False)]
            if norm == "batch":
                layers.append(nn.BatchNorm1d(self.hidden_dim))
            elif norm == "layer":
                layers.append(nn.LayerNorm(self.hidden_dim))
            layers.append(nn.GELU())
            self.hidden = nn.Sequential(*layers)
            lin_out = nn.Linear(self.hidden_dim, self.d_out, bias=False)
            self.out_proj = nn.utils.parametrizations.orthogonal(
                lin_out, name="weight", orthogonal_map="householder"
            )
            w_init = _haar_semi_orthogonal(self.hidden_dim, self.d_out, seed=int(seed) + 1)
            with torch.no_grad():
                self.out_proj.weight = w_init.T.contiguous()

    def forward(self, x: Tensor) -> Tensor:
        lead = x.shape[:-1]
        h = self.hidden(x.reshape(-1, self.d_in))
        z = self.out_proj(h)
        return z.reshape(*lead, self.d_out)


class _MaskedBlockLinear(nn.Module):
    """Block-lower-triangular linear map: output block ``b`` reads only input blocks ``<= b``."""

    def __init__(
        self,
        in_splits: tuple[int, ...],
        out_splits: tuple[int, ...],
        *,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if len(in_splits) != len(out_splits):
            raise ValueError(f"Mismatched block counts: {in_splits} vs {out_splits}")
        self.in_features = int(sum(in_splits))
        self.out_features = int(sum(out_splits))
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.empty(self.out_features)) if bias else None
        mask = torch.zeros(self.out_features, self.in_features, dtype=torch.float32)
        in_end = 0
        out_start = 0
        for d_in_b, d_out_b in zip(in_splits, out_splits, strict=True):
            in_end += int(d_in_b)
            out_end = out_start + int(d_out_b)
            mask[out_start:out_end, :in_end] = 1.0
            out_start = out_end
        self.register_buffer("mask", mask)
        self.reset_parameters(in_splits, out_splits)

    def reset_parameters(
        self, in_splits: tuple[int, ...], out_splits: tuple[int, ...]
    ) -> None:
        in_end = 0
        out_start = 0
        with torch.no_grad():
            self.weight.zero_()
            for d_in_b, d_out_b in zip(in_splits, out_splits, strict=True):
                in_end += int(d_in_b)
                out_end = out_start + int(d_out_b)
                bound = 1.0 / math.sqrt(float(in_end))
                self.weight[out_start:out_end, :in_end].uniform_(-bound, bound)
                out_start = out_end
            if self.bias is not None:
                bound = 1.0 / math.sqrt(float(self.in_features))
                self.bias.uniform_(-bound, bound)

    def active_param_count(self) -> int:
        n = int(self.mask.sum().item())
        if self.bias is not None:
            n += int(self.bias.numel())
        return n

    def forward(self, x: Tensor) -> Tensor:
        return nn.functional.linear(x, self.weight * self.mask, self.bias)


class BlockTriangularMLP(nn.Module):
    """2-hidden-layer block-lower-triangular MLP so prefix ordering transfers to ``encoder_H``.

    Output prefix ``z_{1:k_b}`` depends strictly on input prefix ``h_{1:d_b}`` (zero Jacobian
    contribution from ``h_{d_b+1:}``), verified by exact masked block-lower-triangular weights.
    """

    def __init__(
        self,
        in_prefixes: tuple[int, ...],
        out_prefixes: tuple[int, ...],
        *,
        h_block: int = 660,
        norm: NormKind = "batch",
        seed: int = 0,
    ) -> None:
        super().__init__()
        if len(in_prefixes) != len(out_prefixes) or len(in_prefixes) < 2:
            raise ValueError(f"Invalid prefixes: {in_prefixes} vs {out_prefixes}")
        if norm == "layer":
            raise ValueError(
                "norm='layer' mixes statistics across all channels and breaks block-triangular "
                "prefix causality; use norm='batch' or norm='none'."
            )
        in_splits = tuple(
            in_prefixes[i] - (in_prefixes[i - 1] if i > 0 else 0)
            for i in range(len(in_prefixes))
        )
        out_splits = tuple(
            out_prefixes[i] - (out_prefixes[i - 1] if i > 0 else 0)
            for i in range(len(out_prefixes))
        )
        hid_splits = tuple(int(h_block) for _ in in_splits)
        hid_total = int(sum(hid_splits))
        self.d_in = int(in_prefixes[-1])
        self.d_out = int(out_prefixes[-1])
        self.in_prefixes = tuple(int(x) for x in in_prefixes)
        self.out_prefixes = tuple(int(x) for x in out_prefixes)

        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(int(seed))
            layers: list[nn.Module] = [_MaskedBlockLinear(in_splits, hid_splits, bias=False)]
            if norm == "batch":
                layers.append(nn.BatchNorm1d(hid_total))
            elif norm == "layer":
                layers.append(nn.LayerNorm(hid_total))
            layers.append(nn.GELU())
            layers.append(_MaskedBlockLinear(hid_splits, hid_splits, bias=False))
            if norm == "batch":
                layers.append(nn.BatchNorm1d(hid_total))
            elif norm == "layer":
                layers.append(nn.LayerNorm(hid_total))
            layers.append(nn.GELU())
            layers.append(_MaskedBlockLinear(hid_splits, out_splits, bias=True))
            self.net = _ShapePreservingSequential(*layers)

    def active_param_count(self) -> int:
        total = 0
        for m in self.modules():
            if isinstance(m, _MaskedBlockLinear):
                total += m.active_param_count()
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                total += sum(p.numel() for p in m.parameters())
        return total

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


__all__ = [
    "BlockTriangularMLP",
    "OrthonormalProjection",
    "ProjectorSpec",
    "SemiOrthogonalOutMLP",
    "ShieldedResidualIsometricHead",
    "build_projector",
    "design_projector",
]
