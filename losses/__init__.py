"""Drop-in PyTorch reference implementations for anti-collapse SSL losses.

All losses share one unified input contract:
    ``loss = criterion(views)``  where ``views`` has shape ``(V, B, D)``.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from .contrastive import InfoNCELoss
from .covariance_snr import LogDetSNRLoss, MMSELWLoss, NestedMMSELWLoss
from .gaussian import SharedGaussianizationLoss, SIGRegLoss, VISRegLoss
from .predictive import (
    PREDICTIVE_LOSS_REGISTRY,
    PredPillaiLWLoss,
    build_predictive_loss,
)
from .projector_design import (
    BlockL2Projector,
    BlockTriangularMLP,
    OrthonormalProjection,
    ProjectorSpec,
    SemiOrthogonalOutMLP,
    ShieldedResidualIsometricHead,
    SimplicialHellingerProjector,
    build_projector,
    compute_simplicial_diagnostics,
    design_projector,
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
    "cc_pr": CCPRLoss,
    "logdet_snr": LogDetSNRLoss,
    "spherical_log_swd": SphericalLogSWDLoss,
    "spherical_log_sigreg": SphericalLogSIGRegLoss,
    "angular_log_mmd": AngularLogMMDLoss,
    "shared_gaussianization": SharedGaussianizationLoss,
    "sigreg": SIGRegLoss,
    "visreg": VISRegLoss,
    "infonce": InfoNCELoss,
}


def build_loss(name: str, **kwargs: Any) -> nn.Module:
    """Instantiate any SSL anti-collapse loss by canonical name."""
    key = name.strip().lower()
    if key not in LOSS_REGISTRY:
        valid = ", ".join(sorted(LOSS_REGISTRY))
        raise ValueError(f"Unknown loss {name!r}; valid options: {valid}")
    return LOSS_REGISTRY[key](**kwargs)


__all__ = [
    "LOSS_REGISTRY",
    "PREDICTIVE_LOSS_REGISTRY",
    "AngularLogMMDLoss",
    "BlockL2Projector",
    "BlockTriangularMLP",
    "CCPRLoss",
    "InfoNCELoss",
    "LogDetSNRLoss",
    "MMSELWLoss",
    "NestedMMSELWLoss",
    "OrthonormalProjection",
    "PredPillaiLWLoss",
    "ProjectorSpec",
    "SIGRegLoss",
    "SemiOrthogonalOutMLP",
    "SharedGaussianizationLoss",
    "ShieldedResidualIsometricHead",
    "SimplicialHellingerProjector",
    "SphericalLogSIGRegLoss",
    "SphericalLogSWDLoss",
    "VISRegLoss",
    "build_loss",
    "build_predictive_loss",
    "build_projector",
    "compute_simplicial_diagnostics",
    "design_projector",
    "resolve_cc_floor",
]
