"""Contrastive baseline — Multi-view InfoNCE / SimCLR / SupCon-style NT-Xent loss (fp32).

Provenance:
  - ``[Paper]`` for two views (``V = 2``): Chen et al. (ICML 2020), *SimCLR*
    (https://arxiv.org/abs/2002.05709); Oord et al. (2018), *InfoNCE*
    (https://arxiv.org/abs/1807.03748).
  - ``[Adapted]`` for ``V > 2`` views: multi-positive average-log extension closely
    related to Supervised Contrastive Learning (Khosla et al., NeurIPS 2020,
    https://arxiv.org/abs/2004.11362, Eq. 2).

Official repository:
  - https://github.com/google-research/simclr

Recommended when you have clean known negatives (many distinct classes / instance-level
retrieval). Watch out for false-negative collisions when class count is small.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ._common import autocast_device_type, validate_views


def _logit_grad_metrics(
    log_probs: torch.Tensor, pos_mask: torch.Tensor, positive_logs: torch.Tensor, log_mass: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Geometry of batch-mean gradients in independent, temperature-scaled logits."""
    n, k = positive_logs.shape
    # Sum negatives directly to retain small masses when S+ rounds to one.
    neg = log_probs.exp().masked_fill_(pos_mask, 0)
    missing = neg.sum(dim=1)
    # Scale before squaring so small but representable masses survive at low temperature.
    scale = missing.amax().clamp_min(torch.finfo(neg.dtype).tiny)
    neg.div_(scale)
    missing = missing / scale
    r = positive_logs.softmax(dim=1)
    a2 = neg.square_().sum() + (missing[:, None] * r).square().sum()
    b2_rows = (r - 1 / k).square().sum(dim=1)
    b2 = b2_rows.sum()
    ab = -missing.dot(b2_rows)
    a, b = a2.sqrt(), b2.sqrt()
    return {
        "logit_neg_norm": scale * a / n,
        "logit_imb_norm": b / n,
        "logit_grad_ratio": (b / a / scale).masked_fill(a == 0, torch.nan),
        "logit_grad_cos": ab / (a * b),
        "logit_neg_descent": 1 + ab / a2 / scale,
        "logit_imb_descent": log_mass.exp().dot(b2_rows) / b2,
    }


class InfoNCELoss(nn.Module):
    """Multi-view InfoNCE / NT-Xent contrastive loss on ``views: (V, B, D)``.

    For each anchor view ``(v, b)``, treats all other views ``(v' != v, b)`` of the
    same example as positives and all views of other examples ``b' != b`` as negatives
    (excluding self-similarity ``(v, b)`` from the denominator).
    Each row contributes log-sum-exp over non-self logits minus the mean
    of its V - 1 positive logits. With finite positive temperature the row loss
    is at least log(V - 1). Equal logits give log(V * B - 1).
    The detached metric ``excess_loss`` subtracts log(V - 1), giving the mean
    KL divergence in nats from the uniform positive target to the masked softmax.
    It splits into ``negative_penalty`` (mass lost to negatives) and
    ``positive_imbalance`` (uneven weights among positives).
    With ``return_metrics=True``, opt into ``logit_grad_metrics=True`` to compare
    their gradients in independent scaled logits. Undefined ratios are NaN.
    """

    def __init__(self, *, temperature: float = 0.1) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)

    def forward(
        self,
        views: torch.Tensor,
        *,
        return_metrics: bool = False,
        logit_grad_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute multi-view InfoNCE / NT-Xent loss on projected views ``(V, B, D)``."""
        n_views, bsz, dim = validate_views(views)
        dev_type = autocast_device_type(views)

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z_hat = F.normalize(views.float(), p=2, dim=-1, eps=1e-6)
            flat = z_hat.reshape(n_views * bsz, dim)  # (V*B, D)

            n_total = n_views * bsz
            labels = torch.arange(bsz, device=flat.device).repeat(n_views)
            self_mask = torch.eye(n_total, device=flat.device, dtype=torch.bool)
            pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~self_mask

            logits = flat @ flat.T
            if return_metrics:
                pos_cos = logits.detach()[pos_mask].mean()
            logits = logits / self.temperature
            logits = logits.masked_fill(self_mask, float("-inf"))
            log_probs = F.log_softmax(logits, dim=-1)
            positive_logs = log_probs[pos_mask]
            loss = -positive_logs.mean()

            if return_metrics:
                excess = loss.detach() - math.log(n_views - 1)
                by_anchor = positive_logs.detach().view(n_total, n_views - 1)
                if n_views == 2:
                    log_mass = by_anchor.view(-1)
                    negative_penalty = excess
                else:
                    log_mass = by_anchor.logsumexp(dim=1)
                    negative_penalty = -log_mass.mean()
                metrics = {
                    "pos_cos_mean": pos_cos,
                    "excess_loss": excess,
                    "negative_penalty": negative_penalty,
                    "positive_imbalance": excess - negative_penalty,
                }
                if logit_grad_metrics:
                    metrics.update(_logit_grad_metrics(log_probs.detach(), pos_mask, by_anchor, log_mass))
                return loss, metrics
        return loss
