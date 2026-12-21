"""Drop-in PyTorch reference implementations for anti-collapse SSL losses.

All losses share one unified input contract:
    ``loss = criterion(views)``  where ``views`` has shape ``(V, B, D)``.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .contrastive import InfoNCELoss
from .covariance_snr import LogDetSNRLoss, MMSELWLoss
from .gaussian import SharedGaussianizationLoss, SIGRegLoss, VISRegLoss
from .spherical import (
    AngularLogMMDLoss,
    CCPRLoss,
    SphericalLogSIGRegLoss,
    SphericalLogSWDLoss,
    resolve_cc_floor,
)

LOSS_REGISTRY: dict[str, type[nn.Module]] = {
    "mmse_lw": MMSELWLoss,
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
    "build_loss",
    "MMSELWLoss",
    "LogDetSNRLoss",
    "CCPRLoss",
    "SphericalLogSWDLoss",
    "SphericalLogSIGRegLoss",
    "AngularLogMMDLoss",
    "SharedGaussianizationLoss",
    "SIGRegLoss",
    "VISRegLoss",
    "InfoNCELoss",
    "resolve_cc_floor",
]
