"""6-layer Event Transformer backbone over opaque timed event tuples (aionoscope-fsm)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

try:
    from aionoscope_fsm import NUM_ATTRS, NUM_ROLES, VOCAB_SIZE, EventEpisode
except ImportError as exc:
    raise ImportError(
        "aionoscope-fsm is required for the Events benchmark. "
        "Install with: pip install -e . --group events (or: uv sync --group events)"
    ) from exc

EVENT_PAD_ID = VOCAB_SIZE  # 24
EVENT_MASK_ID = VOCAB_SIZE + 1  # 25
EVENT_CLS_ID = VOCAB_SIZE + 2  # 26
EVENT_EMBED_VOCAB = VOCAB_SIZE + 3  # 27


@dataclass(frozen=True)
class EventEncoderConfig:
    """Capacity-matched 6L/384d Event Transformer configuration."""

    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    ffn_dim: int = 1536
    dropout: float = 0.05
    max_len: int = 40
    vocab_size: int = VOCAB_SIZE
    n_roles: int = NUM_ROLES
    n_attrs: int = NUM_ATTRS
    dt_tau_ms: float = 100.0
    dt_fourier_freqs: int = 8
    proj_hidden_dim: int = 1024
    proj_out_dim: int = 256
    proj_norm: str = "batch"  # "batch" | "layer"
    use_anchor_proj: bool = False  # False = symmetric V=6 protocol; True = historical anchor-head protocol
    activation_checkpointing: bool = False


def episodes_to_batch_arrays(
    episodes: list[EventEpisode], max_len: int = 40
) -> dict[str, np.ndarray]:
    """Pack EventEpisodes into fixed-length numeric NumPy arrays."""
    bsz = len(episodes)
    k = np.full((bsz, max_len), EVENT_PAD_ID, dtype=np.int64)
    dt = np.zeros((bsz, max_len), dtype=np.float32)
    attrs = np.zeros((bsz, max_len, NUM_ATTRS), dtype=np.float32)
    roles = np.zeros((bsz, max_len), dtype=np.int64)
    mask = np.zeros((bsz, max_len), dtype=np.bool_)
    for i, ep in enumerate(episodes):
        n = min(ep.length, max_len)
        k[i, :n] = ep.event_ids[:n]
        dt[i, :n] = ep.dt_ms[:n]
        attrs[i, :n] = ep.attrs[:n]
        roles[i, :n] = ep.roles[:n]
        mask[i, :n] = True
    return {"k": k, "dt": dt, "attrs": attrs, "roles": roles, "mask": mask}


def sample_temporal_crop(
    ep: EventEpisode,
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.45, 0.85),
    jitter_std: float = 0.06,
) -> EventEpisode:
    """Label-blind contiguous temporal-interval crop for multi-view Event SSL."""
    n = ep.length
    lo, hi = scale_range
    frac = float(rng.uniform(lo, hi))
    keep = max(6, min(n, round(n * frac)))
    start = int(rng.integers(0, n - keep + 1)) if keep < n else 0
    end = start + keep
    dt_crop = np.maximum(
        1.0, ep.dt_ms[start:end] * np.exp(rng.normal(0.0, jitter_std, size=keep))
    ).astype(np.float32)
    a_crop = np.clip(
        ep.attrs[start:end] + rng.normal(0.0, 0.03, size=(keep, NUM_ATTRS)), 0.0, 1.0
    ).astype(np.float32)
    return EventEpisode(
        episode_id=ep.episode_id,
        event_ids=ep.event_ids[start:end].copy(),
        dt_ms=dt_crop,
        attrs=a_crop,
        roles=ep.roles[start:end].copy(),
        state=ep.state,
        cause_masked=ep.cause_masked,
    )


class EventTransformer(nn.Module):
    """Bidirectional Event Transformer with unnormalized projector output."""

    def __init__(self, cfg: EventEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.event_emb = nn.Embedding(EVENT_EMBED_VOCAB, cfg.d_model, padding_idx=EVENT_PAD_ID)
        self.role_emb = nn.Embedding(cfg.n_roles + 2, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len + 2, cfg.d_model)

        dt_in_dim = 1 + 2 * cfg.dt_fourier_freqs
        self.dt_proj = nn.Linear(dt_in_dim, cfg.d_model)
        self.attr_proj = nn.Linear(cfg.n_attrs, cfg.d_model)
        self.in_norm = nn.LayerNorm(cfg.d_model)

        freqs = torch.exp(
            torch.linspace(math.log(0.25), math.log(16.0), cfg.dt_fourier_freqs, dtype=torch.float32)
        )
        self.register_buffer("dt_freqs", freqs, persistent=False)

        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=cfg.d_model,
                    nhead=cfg.n_heads,
                    dim_feedforward=cfg.ffn_dim,
                    dropout=cfg.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)

        self.anchor_proj: nn.Module | None = None
        if cfg.use_anchor_proj:
            self.anchor_proj = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
            )

        if cfg.proj_norm == "layer":
            norm_layer: nn.Module = nn.LayerNorm(cfg.proj_hidden_dim)
        elif cfg.proj_norm == "batch":
            norm_layer = nn.BatchNorm1d(cfg.proj_hidden_dim)
        else:
            raise ValueError(f"Unknown proj_norm={cfg.proj_norm!r}; expected 'batch' or 'layer'")

        self.projector = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.proj_hidden_dim),
            norm_layer,
            nn.GELU(),
            nn.Linear(cfg.proj_hidden_dim, cfg.proj_out_dim),
        )

    def _encode_dt(self, dt_ms: torch.Tensor) -> torch.Tensor:
        log_dt = torch.log1p(torch.clamp(dt_ms, min=0.0) / float(self.cfg.dt_tau_ms))
        ang = log_dt.unsqueeze(-1) * self.dt_freqs.view(1, 1, -1)
        feats = torch.cat([log_dt.unsqueeze(-1), torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.dt_proj(feats)

    def forward_layers(
        self,
        k: torch.Tensor,
        dt_ms: torch.Tensor,
        attrs: torch.Tensor,
        roles: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Return per-layer [CLS] vectors and final pooled representation."""
        bsz = k.shape[0]
        device = k.device

        cls_k = torch.full((bsz, 1), EVENT_CLS_ID, dtype=torch.long, device=device)
        cls_dt = torch.zeros((bsz, 1), dtype=dt_ms.dtype, device=device)
        cls_a = torch.zeros((bsz, 1, self.cfg.n_attrs), dtype=attrs.dtype, device=device)
        cls_r = torch.full((bsz, 1), self.cfg.n_roles + 1, dtype=torch.long, device=device)
        cls_m = torch.ones((bsz, 1), dtype=torch.bool, device=device)

        k_in = torch.cat([cls_k, k], dim=1)
        dt_in = torch.cat([cls_dt, dt_ms], dim=1)
        a_in = torch.cat([cls_a, attrs], dim=1)
        r_in = torch.cat([cls_r, roles], dim=1)
        m_in = torch.cat([cls_m, valid_mask], dim=1)

        tot_len = k_in.shape[1]
        pos = torch.arange(tot_len, device=device).unsqueeze(0).expand(bsz, tot_len)
        x = (
            self.event_emb(k_in)
            + self.role_emb(r_in)
            + self._encode_dt(dt_in)
            + self.attr_proj(a_in)
            + self.pos_emb(pos)
        )
        x = self.in_norm(x)
        key_pad = ~m_in

        cls_per_layer: list[torch.Tensor] = []
        for layer in self.layers:
            if self.cfg.activation_checkpointing and self.training:
                x = checkpoint(
                    lambda inp, _l=layer: _l(inp, src_key_padding_mask=key_pad),
                    x,
                    use_reentrant=False,
                )
            else:
                x = layer(x, src_key_padding_mask=key_pad)
            cls_per_layer.append(x[:, 0])

        pooled = self.final_norm(x[:, 0])
        if self.anchor_proj is not None:
            pooled = self.anchor_proj(pooled)
        return cls_per_layer, pooled

    def forward_projected(
        self,
        k: torch.Tensor,
        dt_ms: torch.Tensor,
        attrs: torch.Tensor,
        roles: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (backbone_pooled [N, d_model], projected [N, proj_out_dim])."""
        _, pooled = self.forward_layers(k, dt_ms, attrs, roles, valid_mask)
        return pooled, self.projector(pooled)
