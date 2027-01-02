"""ViT-S/8 + 3-layer BatchNorm1d/LayerNorm MLP projector matching VISReg small-dataset recipe."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn


class VisionJEPAEncoder(nn.Module):
    """Vision Transformer backbone + 3-layer BN/LN MLP projector (unnormalized output)."""

    def __init__(
        self,
        *,
        arch: str = "vit_small_patch8_224",
        proj_dim: int = 256,
        proj_hidden_dim: int = 2048,
        proj_norm: str = "batch",
        img_size: int = 128,
        drop_path_rate: float = 0.1,
        activation_checkpointing: bool = False,
        proj_module: nn.Module | None = None,
    ) -> None:
        super().__init__()
        import timm
        from torchvision.ops import MLP

        norm_key = str(proj_norm).strip().lower()
        if norm_key == "batch":
            norm_layer: type[nn.Module] | None = nn.BatchNorm1d
        elif norm_key == "layer":
            norm_layer = nn.LayerNorm
        elif norm_key in ("none", "identity"):
            norm_layer = None
        else:
            raise ValueError(
                f"Unsupported proj_norm={proj_norm!r}; expected 'batch', 'layer', 'none', or 'identity'"
            )

        self.arch = arch
        self.img_size = int(img_size)
        self.proj_norm = norm_key
        if arch == "vit_micro_smoke":
            from timm.models.vision_transformer import VisionTransformer

            self.backbone = VisionTransformer(
                img_size=int(img_size),
                patch_size=8,
                embed_dim=64,
                depth=4,
                num_heads=4,
                mlp_ratio=2.0,
                num_classes=0,
                drop_path_rate=float(drop_path_rate),
            )
            hidden = 128
        else:
            self.backbone = timm.create_model(
                arch,
                pretrained=False,
                num_classes=0,
                drop_path_rate=float(drop_path_rate),
                img_size=int(img_size),
            )
            hidden = int(proj_hidden_dim)

        if activation_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        self.embed_dim = int(self.backbone.embed_dim)
        self.depth = int(len(self.backbone.blocks))
        self._has_custom_proj = proj_module is not None
        if proj_module is not None:
            self.proj: nn.Module = proj_module
            self.proj_dim = int(proj_dim)
            self.proj_hidden_dim = 0
            self.proj_norm = "custom"
        elif norm_key == "identity":
            self.proj = nn.Identity()
            self.proj_dim = self.embed_dim
            self.proj_hidden_dim = 0
        else:
            self.proj_dim = int(proj_dim)
            self.proj_hidden_dim = hidden
            self.proj = MLP(
                self.embed_dim,
                [hidden, hidden, self.proj_dim],
                norm_layer=norm_layer,
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass on ``x`` of shape ``(B, V, 3, H, W)`` -> ``(emb [B*V, D_bb], proj [V, B, D_p])``."""
        if x.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B, V, C, H, W), got {tuple(x.shape)}")
        bsz, n_views = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        proj = self.proj(emb).reshape(bsz, n_views, self.proj_dim).transpose(0, 1)
        return emb, proj

    def extract_blocks(
        self,
        images: torch.Tensor,
        *,
        block_indices: tuple[int, ...],
        norm: bool = True,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Extract ``(cls_token, patch_tokens)`` at requested transformer block indices.

        Pass ``norm=False`` to inspect pre-LayerNorm residual-stream patch norms (required to
        detect residual-stream outlier spikes masked by post-LN ``norm=True``).
        """
        feats = self.backbone.forward_intermediates(
            images,
            indices=list(block_indices),
            return_prefix_tokens=True,
            norm=bool(norm),
            output_fmt="NLC",
            intermediates_only=True,
        )
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for patch_tokens, prefix_tokens in feats:
            cls_tok = prefix_tokens[:, 0, :]
            out.append((cls_tok, patch_tokens))
        return out


def build_vision_encoder(**kwargs: Any) -> VisionJEPAEncoder:
    """Convenience constructor for VisionJEPAEncoder."""
    return VisionJEPAEncoder(**kwargs)


def save_encoder_safetensors(
    encoder: VisionJEPAEncoder,
    output_dir: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save sanitized encoder-only weights (including BN buffers, no optimizer state) as safetensors."""
    if getattr(encoder, "_has_custom_proj", False):
        raise NotImplementedError(
            "save_encoder_safetensors only supports default 3-layer MLP VisionJEPAEncoder "
            "checkpoints (custom proj_module cannot round-trip via load_encoder_safetensors)."
        )
    from safetensors.torch import save_file

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "model.safetensors"
    weights_tmp = out_dir / "model.safetensors.tmp"
    state = {k: v.detach().cpu().contiguous() for k, v in encoder.state_dict().items()}
    save_file(state, str(weights_tmp))
    os.replace(weights_tmp, weights_path)

    cfg = {
        "arch": encoder.arch,
        "img_size": encoder.img_size,
        "embed_dim": encoder.embed_dim,
        "proj_dim": encoder.proj_dim,
        "proj_hidden_dim": encoder.proj_hidden_dim,
        "proj_norm": encoder.proj_norm,
        "depth": encoder.depth,
        "metadata": dict(metadata or {}),
    }
    cfg_path = out_dir / "config.json"
    cfg_tmp = out_dir / "config.json.tmp"
    cfg_tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    os.replace(cfg_tmp, cfg_path)
    return weights_path


def load_encoder_safetensors(
    checkpoint_dir: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> VisionJEPAEncoder:
    """Load a sanitized safetensors VisionJEPAEncoder checkpoint."""
    from safetensors.torch import load_file

    ckpt_dir = Path(checkpoint_dir)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    encoder = VisionJEPAEncoder(
        arch=cfg["arch"],
        proj_dim=cfg["proj_dim"],
        proj_hidden_dim=cfg["proj_hidden_dim"],
        proj_norm=cfg.get("proj_norm", "batch"),
        img_size=cfg["img_size"],
        drop_path_rate=0.0,
    )
    state = load_file(str(ckpt_dir / "model.safetensors"), device=str(device))
    encoder.load_state_dict(state, strict=True)
    encoder.to(device).eval()
    return encoder
