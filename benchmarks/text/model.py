"""BERT-base (warm-start) and BERT-small (from-scratch) Text SSL encoder + benchmark reference losses."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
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
    proj_hidden_dim: int = 2048
    proj_out_dim: int = 256
    proj_layers: int = 3  # 3-layer MLP [H, H, D] (bias=False on hidden layers) or 2-layer [H, D]
    proj_norm: str = "layer"  # "batch" | "layer"
    pooling: str = "cls"  # "cls" | "mean"
    vocab_size: int = 30522
    max_length: int = 128
    activation_checkpointing: bool = False
    has_projector: bool = True
    init_revision: str | None = None
    local_files_only: bool = False


class _MicroSmokeTextBackbone(nn.Module):
    """Tiny 2-layer transformer encoder for instant CPU smoke tests (no HF download)."""

    def __init__(self, vocab_size: int = 256, d_model: int = 64, max_length: int = 64) -> None:
        super().__init__()
        self.hidden_size = d_model
        self.num_hidden_layers = 2
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_length, d_model)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.0, activation="gelu", batch_first=True
                )
                for _ in range(2)
            ]
        )

    def forward_hidden_states(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> list[torch.Tensor]:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        pad_mask = ~attention_mask.bool()
        states: list[torch.Tensor] = [x]
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=pad_mask)
            states.append(x)
        return states


def _build_norm(norm_kind: str, dim: int) -> nn.Module:
    if norm_kind == "layer":
        return nn.LayerNorm(dim)
    if norm_kind == "batch":
        return nn.BatchNorm1d(dim)
    raise ValueError(f"Unknown proj_norm={norm_kind!r}; expected 'batch' or 'layer'")


class TextJEPAEncoder(nn.Module):
    """Bidirectional BERT backbone + 3-layer (or 2-layer) MLP projector (unnormalized output)."""

    def __init__(self, cfg: TextModelConfig, *, load_pretrained_weights: bool = True) -> None:
        super().__init__()
        self.cfg = cfg

        if cfg.mode == "micro_smoke":
            self.backbone: nn.Module = _MicroSmokeTextBackbone(
                vocab_size=cfg.vocab_size, d_model=64, max_length=cfg.max_length
            )
            d_model = 64
            self.depth = 2
            proj_hidden = min(cfg.proj_hidden_dim, 128)
        else:
            from transformers import AutoModel, BertConfig, BertModel

            if cfg.mode == "warm_base":
                if load_pretrained_weights:
                    self.backbone = AutoModel.from_pretrained(
                        cfg.init_from, add_pooling_layer=False, revision=cfg.init_revision,
                        local_files_only=cfg.local_files_only,
                    )
                else:
                    bert_cfg = BertConfig(
                        vocab_size=cfg.vocab_size,
                        hidden_size=768,
                        num_hidden_layers=12,
                        num_attention_heads=12,
                        intermediate_size=3072,
                        max_position_embeddings=512,
                    )
                    self.backbone = BertModel(bert_cfg, add_pooling_layer=False)
                d_model = int(self.backbone.config.hidden_size)
                self.depth = int(self.backbone.config.num_hidden_layers)
            elif cfg.mode == "scratch_small":
                bert_cfg = BertConfig(
                    vocab_size=cfg.vocab_size,
                    hidden_size=384,
                    num_hidden_layers=12,
                    num_attention_heads=6,
                    intermediate_size=1536,
                    max_position_embeddings=512,
                )
                self.backbone = BertModel(bert_cfg, add_pooling_layer=False)
                d_model = 384
                self.depth = 12
            else:
                raise ValueError(f"Unknown TextModelConfig.mode={cfg.mode!r}")
            if cfg.activation_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
                self.backbone.gradient_checkpointing_enable()
            proj_hidden = int(cfg.proj_hidden_dim)

        self.embed_dim = d_model
        self.proj_dim = int(cfg.proj_out_dim)
        self.proj_hidden_dim = proj_hidden

        if not cfg.has_projector:
            self.projector: nn.Module | None = None
        elif cfg.proj_layers == 3:
            self.projector = nn.Sequential(
                nn.Linear(d_model, proj_hidden, bias=False),
                _build_norm(cfg.proj_norm, proj_hidden),
                nn.GELU(),
                nn.Linear(proj_hidden, proj_hidden, bias=False),
                _build_norm(cfg.proj_norm, proj_hidden),
                nn.GELU(),
                nn.Linear(proj_hidden, self.proj_dim),
            )
        elif cfg.proj_layers == 2:
            self.projector = nn.Sequential(
                nn.Linear(d_model, proj_hidden),
                _build_norm(cfg.proj_norm, proj_hidden),
                nn.GELU(),
                nn.Linear(proj_hidden, self.proj_dim),
            )
        else:
            raise ValueError(f"Unsupported proj_layers={cfg.proj_layers}; expected 2 or 3")

    def _pool_hidden(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.cfg.pooling == "cls":
            return hidden[:, 0]
        if self.cfg.pooling == "mean":
            mask_f = attention_mask.unsqueeze(-1).to(hidden.dtype)
            return (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        raise ValueError(f"Unknown pooling={self.cfg.pooling!r}; expected 'cls' or 'mean'")

    def encode_backbone(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pool valid token hidden states from the final transformer layer."""
        if self.cfg.mode == "micro_smoke":
            states = self.backbone.forward_hidden_states(input_ids, attention_mask)
            return self._pool_hidden(states[-1], attention_mask)
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self._pool_hidden(out.last_hidden_state, attention_mask)

    def extract_layers(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        layer_indices: tuple[int, ...],
    ) -> list[torch.Tensor]:
        """Extract pooled representations at 0-based transformer block indices (0 .. depth-1)."""
        if self.cfg.mode == "micro_smoke":
            states = self.backbone.forward_hidden_states(input_ids, attention_mask)
        else:
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            states = out.hidden_states  # length = depth + 1 (index 0 is embeddings)
        return [self._pool_hidden(states[li + 1], attention_mask) for li in layer_indices]

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (backbone_pooled [N, D_bb], projected [N, D_p])."""
        if self.projector is None:
            raise RuntimeError(
                "TextJEPAEncoder was built with has_projector=False; call encode_backbone() or extract_layers()."
            )
        emb = self.encode_backbone(input_ids, attention_mask)
        return emb, self.projector(emb)


def build_text_encoder(cfg: TextModelConfig, *, load_pretrained_weights: bool = True) -> TextJEPAEncoder:
    """Convenience constructor for TextJEPAEncoder."""
    return TextJEPAEncoder(cfg, load_pretrained_weights=load_pretrained_weights)


def save_text_encoder_safetensors(
    encoder: TextJEPAEncoder,
    output_dir: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save sanitized TextJEPAEncoder weights (encoder + projector, no optimizer state) as safetensors."""
    from safetensors.torch import save_file

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "model.safetensors"
    state = {k: v.detach().cpu().contiguous() for k, v in encoder.state_dict().items()}
    save_file(state, str(weights_path))

    cfg_dict = asdict(encoder.cfg)
    cfg_dict["embed_dim"] = encoder.embed_dim
    cfg_dict["depth"] = encoder.depth
    cfg_dict["metadata"] = dict(metadata or {})
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2, sort_keys=True) + "\n")
    return weights_path


def load_text_encoder_safetensors(
    checkpoint_dir: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> TextJEPAEncoder:
    """Load a sanitized safetensors TextJEPAEncoder checkpoint with strict=True (offline-safe)."""
    from safetensors.torch import load_file

    ckpt_dir = Path(checkpoint_dir)
    raw = json.loads((ckpt_dir / "config.json").read_text())
    cfg = TextModelConfig(
        mode=str(raw["mode"]),
        init_from=str(raw.get("init_from", "google-bert/bert-base-uncased")),
        proj_hidden_dim=int(raw.get("proj_hidden_dim", 2048)),
        proj_out_dim=int(raw.get("proj_out_dim", 256)),
        proj_layers=int(raw.get("proj_layers", 3)),
        proj_norm=str(raw.get("proj_norm", "layer")),
        pooling=str(raw.get("pooling", "cls")),
        vocab_size=int(raw.get("vocab_size", 30522)),
        max_length=int(raw.get("max_length", 128)),
        activation_checkpointing=False,
        has_projector=bool(raw.get("has_projector", True)),
        init_revision=raw.get("init_revision"),
    )
    encoder = TextJEPAEncoder(cfg, load_pretrained_weights=False)
    state = load_file(str(ckpt_dir / "model.safetensors"), device=str(device))
    encoder.load_state_dict(state, strict=True)
    encoder.to(device).eval()
    return encoder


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


class FullWristbandRefLoss(nn.Module):
    """Benchmark-only 5-image radial+angular Wristband ablation contrasting AngularLogMMDLoss.

    Implements the five-image reflected radial PIT + Wang-Isola angular kernel (beta=8,
    alpha^2=1/12 => t_ang=2/3) coupled in log space with spherical view coherence, plus
    radial 1D W2 and diagonal Gaussian moment terms as documented in docs/losses/angular-log-mmd.md.
    """

    def __init__(
        self,
        p: float = 0.5,
        beta: float = 8.0,
        alpha: float = 1.0 / math.sqrt(12.0),
        log_eps: float = 0.01,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.p = float(p)
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.log_eps = float(log_eps)
        self.eps = float(eps)

    def forward(
        self, views: torch.Tensor, *, return_metrics: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        from losses.spherical import _spherical_gaussian_uniform_expectation

        v_cnt, bsz, dim = validate_views(views)
        dev_type = autocast_device_type(views)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            z = views.to(torch.float64)
            norms = z.norm(dim=-1).clamp_min(self.eps)  # (V, B)
            u = z / norms.unsqueeze(-1)  # (V, B, D)

            # Positive spherical coherence I_inv in [0, 1]
            u_bvd = u.transpose(0, 1)  # (B, V, D)
            gram_v = torch.bmm(u_bvd, u_bvd.transpose(1, 2))  # (B, V, V)
            mask = ~torch.eye(v_cnt, device=z.device, dtype=torch.bool).unsqueeze(0)
            mean_cos = gram_v.masked_select(mask).mean()
            i_inv = 0.5 * (1.0 + mean_cos)

            t_ang = self.beta * (self.alpha**2)
            e_ang = _spherical_gaussian_uniform_expectation(dim, t_ang)
            half_d = torch.tensor(0.5 * dim, device=z.device, dtype=torch.float64)
            u_grid = (torch.arange(1, bsz + 1, device=z.device, dtype=torch.float64) - 0.5) / float(bsz)

            reg_terms = []
            for v in range(v_cnt):
                zv = z[v]  # (B, D)
                uv = u[v]  # (B, D)
                r2 = (zv * zv).sum(dim=-1).clamp_min(1e-12)  # (B,)
                # Radial chi^2_D PIT: t_i in [0, 1]
                t_rad = torch.igamma(half_d, 0.5 * r2).clamp(1e-7, 1.0 - 1e-7)

                # Angular Gram: exp(-t_ang * ||u_i - u_j||^2)
                cos_mat = uv @ uv.T
                k_ang = torch.exp(2.0 * t_ang * (cos_mat - 1.0))

                # 5-image reflected radial kernel on [0, 1]
                ti = t_rad.unsqueeze(1)
                tj = t_rad.unsqueeze(0)
                d_imgs = [
                    ti - tj,
                    ti + tj,
                    ti + tj - 2.0,
                    ti - tj + 2.0,
                    ti - tj - 2.0,
                ]
                k_rad = sum(torch.exp(-self.beta * (d * d)) for d in d_imgs)
                # Analytic expectation of 5-image reflected kernel under U[0, 1]
                e_rad = math.sqrt(math.pi / self.beta) * math.erf(math.sqrt(self.beta))

                mmd_prod = ((k_ang * k_rad).mean() - e_ang * e_rad).clamp_min(0.0)
                w2_rad = (torch.sort(t_rad).values - u_grid).pow(2).mean()
                mu_v = zv.mean(dim=0)
                var_v = zv.var(dim=0, unbiased=False).clamp_min(1e-6)
                kl_diag = 0.5 * (mu_v.pow(2) + var_v - 1.0 - torch.log(var_v)).mean()
                reg_terms.append(mmd_prod + w2_rad + kl_diag)

            reg_stack = torch.stack(reg_terms)
            loss = -torch.log(i_inv.clamp_min(self.eps)) + self.p * torch.log(reg_stack + self.log_eps).mean()
            loss_f32 = loss.float()
            if not return_metrics:
                return loss_f32
            return loss_f32, {
                "i_inv": float(i_inv.detach().cpu().item()),
                "wristband_reg_mean": float(reg_stack.mean().detach().cpu().item()),
            }
