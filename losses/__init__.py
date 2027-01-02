"""Drop-in PyTorch reference implementations for complete multi-view SSL losses.

All losses share one unified input contract:
    ``loss = criterion(views)``  where ``views`` has shape ``(V, B, D)``.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from .contrastive import InfoNCELoss
from .covariance_snr import (
    LogDetSNRLoss,
    MMSELWLoss,
    NestedMMSELWLoss,
    RandBlockMMSELWLoss,
)
from .gaussian import SharedGaussianizationLoss, SIGRegLoss, VISRegLoss
from .projector_design import (
    BlockTriangularMLP,
    OrthonormalProjection,
    ProjectorSpec,
    SemiOrthogonalOutMLP,
    ShieldedResidualIsometricHead,
    build_projector,
    design_projector,
)
from .projector_free import (
    CLPRLoss,
    CrossFitReliabilityLoss,
    DualSpectralCAMRLoss,
    FrozenOrthogonalHeadLoss,
    KBERHDLoss,
    KBIFRLoss,
    KBLMILoss,
    PowerLawKBLMILoss,
    SplitAICAMRLoss,
    SplitCAMRLoss,
    SplitSoftNSRLoss,
)
from .spherical import (
    AngularLogMMDLoss,
    CCPRLoss,
    SphericalLogSIGRegLoss,
    SphericalLogSWDLoss,
    resolve_cc_floor,
)

LOSS_REGISTRY: dict[str, type[nn.Module]] = {
    "mmse_lw": MMSELWLoss,
    "nested_mmse_lw": NestedMMSELWLoss,
    "randblock_mmse_lw": RandBlockMMSELWLoss,
    "cc_pr": CCPRLoss,
    "logdet_snr": LogDetSNRLoss,
    "spherical_log_swd": SphericalLogSWDLoss,
    "spherical_log_sigreg": SphericalLogSIGRegLoss,
    "angular_log_mmd": AngularLogMMDLoss,
    "shared_gaussianization": SharedGaussianizationLoss,
    "sigreg": SIGRegLoss,
    "visreg": VISRegLoss,
    "infonce": InfoNCELoss,
    "split_camr": SplitCAMRLoss,
    "split_soft_nsr": SplitSoftNSRLoss,
    "dual_spectral_camr": DualSpectralCAMRLoss,
    "xfit_reliability": CrossFitReliabilityLoss,
    "split_ai_camr": SplitAICAMRLoss,
    "kb_lmi": KBLMILoss,
    "kb_ifr": KBIFRLoss,
    "kb_erhd": KBERHDLoss,
    "frozen_orth": FrozenOrthogonalHeadLoss,
    "pl_lmi": PowerLawKBLMILoss,
    "clpr": CLPRLoss,
}


def build_loss(name: str, **kwargs: Any) -> nn.Module:
    """Instantiate any multi-view SSL loss by canonical name."""
    key = name.strip().lower()
    if key not in LOSS_REGISTRY:
        valid = ", ".join(sorted(LOSS_REGISTRY))
        raise ValueError(f"Unknown loss {name!r}; valid options: {valid}")
    return LOSS_REGISTRY[key](**kwargs)


__all__ = [
    "LOSS_REGISTRY",
    "AngularLogMMDLoss",
    "BlockTriangularMLP",
    "CCPRLoss",
    "CLPRLoss",
    "CrossFitReliabilityLoss",
    "DualSpectralCAMRLoss",
    "FrozenOrthogonalHeadLoss",
    "InfoNCELoss",
    "KBERHDLoss",
    "KBIFRLoss",
    "KBLMILoss",
    "LogDetSNRLoss",
    "MMSELWLoss",
    "NestedMMSELWLoss",
    "OrthonormalProjection",
    "PowerLawKBLMILoss",
    "ProjectorSpec",
    "RandBlockMMSELWLoss",
    "SIGRegLoss",
    "SemiOrthogonalOutMLP",
    "SharedGaussianizationLoss",
    "ShieldedResidualIsometricHead",
    "SphericalLogSIGRegLoss",
    "SphericalLogSWDLoss",
    "SplitAICAMRLoss",
    "SplitCAMRLoss",
    "SplitSoftNSRLoss",
    "VISRegLoss",
    "build_loss",
    "build_projector",
    "design_projector",
    "resolve_cc_floor",
]
