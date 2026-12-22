"""BERT-base (warm-start) and BERT-small (from-scratch) Text SSL encoder + historical SIGReg wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from losses._common import autocast_device_type, validate_views


@dataclass(frozen=True)
class TextModelConfig:
    """Configuration for warm-start BERT-base or from-scratch BERT-small Text SSL."""

    mode: str = "warm_base"  # "warm_base" | "scratch_small" | "micro_smoke"
    init_from: str = "google-bert/bert-base-uncased"
    proj_hidden_dim: int = 1024
    proj_out_dim: int = 256
    proj_norm: str = "layer"  # "batch" | "layer"
    vocab_size: int = 30522
    max_length: int = 128
    activation_checkpointing: bool = False


class _MicroSmokeTextBackbone(nn.Module):
    """Tiny 2-layer transformer encoder for instant CPU smoke tests (no HF download)."""

    def __init__(self, vocab_size: int = 256, d_model: int = 64, max_length: int = 64) -> None:
        super().__init__()
        self.hidden_size = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_length, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.0, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        x = self.encoder(x, src_key_padding_mask=~attention_mask.bool())
        mask_f = attention_mask.unsqueeze(-1).float()
        return (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)


class TextJEPAEncoder(nn.Module):
    """Mean-pooled BERT backbone + 2-layer MLP projector (unnormalized final output)."""

    def __init__(self, cfg: TextModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        if cfg.mode == "micro_smoke":
            self.backbone: nn.Module = _MicroSmokeTextBackbone(
                vocab_size=cfg.vocab_size, d_model=64, max_length=cfg.max_length
            )
            d_model = 64
            proj_hidden = min(cfg.proj_hidden_dim, 128)
        else:
            from transformers import AutoModel, BertConfig, BertModel

            if cfg.mode == "warm_base":
                self.backbone = AutoModel.from_pretrained(cfg.init_from)
                d_model = int(self.backbone.config.hidden_size)
            elif cfg.mode == "scratch_small":
                bert_cfg = BertConfig(
                    vocab_size=cfg.vocab_size,
                    hidden_size=384,
                    num_hidden_layers=12,
                    num_attention_heads=6,
                    intermediate_size=1536,
                    max_position_embeddings=512,
                )
                self.backbone = BertModel(bert_cfg)
                d_model = 384
            else:
                raise ValueError(f"Unknown TextModelConfig.mode={cfg.mode!r}")
            if cfg.activation_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
                self.backbone.gradient_checkpointing_enable()
            proj_hidden = int(cfg.proj_hidden_dim)

        self.embed_dim = d_model
        self.proj_dim = int(cfg.proj_out_dim)
        if cfg.proj_norm == "layer":
            norm_layer: nn.Module = nn.LayerNorm(proj_hidden)
        elif cfg.proj_norm == "batch":
            norm_layer = nn.BatchNorm1d(proj_hidden)
        else:
            raise ValueError(f"Unknown proj_norm={cfg.proj_norm!r}; expected 'batch' or 'layer'")

        self.projector = nn.Sequential(
            nn.Linear(d_model, proj_hidden),
            norm_layer,
            nn.GELU(),
            nn.Linear(proj_hidden, self.proj_dim),
        )

    def encode_backbone(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Mean-pool valid token hidden states from the final transformer layer."""
        if self.cfg.mode == "micro_smoke":
            return self.backbone(input_ids, attention_mask)
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        mask_f = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (backbone_pooled [N, D_bb], projected [N, D_p])."""
        emb = self.encode_backbone(input_ids, attention_mask)
        return emb, self.projector(emb)


def build_text_encoder(cfg: TextModelConfig) -> TextJEPAEncoder:
    """Convenience constructor for TextJEPAEncoder."""
    return TextJEPAEncoder(cfg)


class HistoricalHalfRangeSIGRegLoss(nn.Module):
    """Exact historical Text-benchmark SIGReg over [0, 3] half-range quadrature.

    Preserves the exact historical objective scale (unlike re-parameterizing symmetric
    [-3, 3] SIGReg via lamb_sym = lamb / (2 - lamb), which scales the total convex
    combination by 4/3 at lamb=0.5 and changes gradient clipping dynamics). Keep
    ``losses.SIGRegLoss`` (symmetric [-3, 3]) as the public library default; use this
    compatibility wrapper strictly when reproducing historical Text benchmarks.
    """

    def __init__(
        self,
        lamb: float = 0.5,
        num_slices: int = 1024,
        num_knots: int = 17,
        t_max: float = 3.0,
        n_global: int = 2,
    ) -> None:
        super().__init__()
        self.lamb = float(lamb)
        self.num_slices = int(num_slices)
        self.num_knots = int(num_knots)
        self.t_max = float(t_max)
        self.n_global = int(n_global)

    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        v_cnt, bsz, dim = validate_views(views)
        dev_type = autocast_device_type(views)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z = views.float()
            n_g = min(self.n_global, v_cnt)
            anchor = z[:n_g].mean(dim=0, keepdim=True)
            inv_loss = F.mse_loss(z, anchor.expand_as(z))

            # Half-range [0, t_max] trapezoidal rule (0.5x symmetric [-t_max, t_max] SIGReg)
            knots = torch.linspace(0.0, self.t_max, self.num_knots, device=z.device, dtype=torch.float32)
            dt = self.t_max / (self.num_knots - 1)
            w_trap = torch.full((self.num_knots,), dt, device=z.device, dtype=torch.float32)
            w_trap[0] = 0.5 * dt
            w_trap[-1] = 0.5 * dt
            phi = torch.exp(-0.5 * knots * knots)
            weights = w_trap * phi

            dirs = torch.randn(dim, self.num_slices, device=z.device, dtype=torch.float32)
            dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-12)

            ep_terms = []
            for v in range(v_cnt):
                proj = z[v] @ dirs  # (B, M)
                angles = proj.unsqueeze(-1) * knots.view(1, 1, -1)
                cos_m = torch.cos(angles).mean(dim=0)
                sin_m = torch.sin(angles).mean(dim=0)
                err = (cos_m - phi.view(1, -1)) ** 2 + sin_m**2
                ep_v = float(bsz) * (err * weights.view(1, -1)).sum(dim=-1).mean()
                ep_terms.append(ep_v)

            sigreg_loss = torch.stack(ep_terms).mean()
            total = (1.0 - self.lamb) * inv_loss + self.lamb * sigreg_loss
            if not return_metrics:
                return total
            return total, {
                "inv_mse": float(inv_loss.detach().cpu().item()),
                "sigreg_half_range": float(sigreg_loss.detach().cpu().item()),
            }
