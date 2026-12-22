"""Vision SSL pretraining (ImageNette / Galaxy10 DECaLS) and forensics runner."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from benchmarks.common.runtime import (
    assert_no_grad_accum_trap,
    collect_environment_metadata,
    seed_everything,
)
from losses import build_loss

from .data import (
    BatchedGPUVisionAug,
    RamCachedImageFolderDataset,
    SyntheticVisionDataset,
    VisionAugConfig,
    build_crop_only_multicrop_transform,
    build_eval_transform,
    build_multicrop_transform,
    ensure_vision_dataset,
)
from .forensics import run_vision_readout_forensics
from .model import (
    build_vision_encoder,
    load_encoder_safetensors,
    save_encoder_safetensors,
)


def run_vision_benchmark(
    *,
    dataset_name: str = "imagenette",
    loss_name: str = "shared_gaussianization",
    loss_kwargs: dict[str, Any] | None = None,
    epochs: int = 400,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 5e-2,
    warmup_epochs: int = 5,
    n_views: int = 4,
    proj_dim: int = 256,
    seed: int = 42,
    grad_accum_steps: int = 1,
    allow_grad_accum_mismatch: bool = False,
    activation_checkpointing: bool = False,
    use_bf16: bool = True,
    num_workers: int = 4,
    cache_dir: str | Path | None = None,
    offline: bool = False,
    save_checkpoint_dir: str | Path | None = None,
    replay_checkpoint_dir: str | Path | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train a ViT-S/8 SSL encoder (or replay a frozen safetensors checkpoint) and run readout forensics."""
    assert_no_grad_accum_trap(grad_accum_steps, allow_mismatch=allow_grad_accum_mismatch)
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    if smoke:
        img_size = 32
        arch = "vit_micro_smoke"
        epochs = min(epochs, 2)
        batch_size = min(batch_size, 16)
        proj_dim = min(proj_dim, 64)
        num_workers = 0
        aug_cfg = VisionAugConfig(n_global=n_views, global_img_size=img_size, blur_kernel_size=3)
        two_crop_cfg = VisionAugConfig(n_global=2, global_img_size=img_size, blur_kernel_size=3)
        train_ds = SyntheticVisionDataset(
            n_samples=64, num_classes=4, img_size=img_size, seed=seed, transform=build_multicrop_transform(aug_cfg)
        )
        train_eval_ds = SyntheticVisionDataset(
            n_samples=64, num_classes=4, img_size=img_size, seed=seed, transform=build_eval_transform(img_size)
        )
        two_crop_ds = SyntheticVisionDataset(
            n_samples=64, num_classes=4, img_size=img_size, seed=seed, transform=build_multicrop_transform(two_crop_cfg)
        )
        test_eval_ds = SyntheticVisionDataset(
            n_samples=32, num_classes=4, img_size=img_size, seed=seed + 1, transform=build_eval_transform(img_size)
        )
        gpu_aug = None
    else:
        img_size = 128
        arch = "vit_small_patch8_224"
        train_dir, test_dir = ensure_vision_dataset(dataset_name, cache_dir=cache_dir, offline=offline)
        aug_cfg = VisionAugConfig(n_global=n_views, global_img_size=img_size)
        two_crop_cfg = VisionAugConfig(n_global=2, global_img_size=img_size)
        use_gpu_aug = device.type == "cuda"
        train_tf = (
            build_crop_only_multicrop_transform(aug_cfg)
            if use_gpu_aug
            else build_multicrop_transform(aug_cfg)
        )
        train_ds = RamCachedImageFolderDataset(train_dir, transform=train_tf, preload_bytes=True)
        train_eval_ds = RamCachedImageFolderDataset(
            train_dir, transform=build_eval_transform(img_size), preload_bytes=True
        )
        two_crop_ds = RamCachedImageFolderDataset(
            train_dir, transform=build_multicrop_transform(two_crop_cfg), preload_bytes=True
        )
        test_eval_ds = RamCachedImageFolderDataset(
            test_dir, transform=build_eval_transform(img_size), preload_bytes=True
        )
        gpu_aug = BatchedGPUVisionAug(aug_cfg, device=device) if use_gpu_aug else None

    eval_bs = min(batch_size, len(train_eval_ds))
    train_eval_loader = DataLoader(train_eval_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    two_crop_loader = DataLoader(two_crop_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    test_eval_loader = DataLoader(test_eval_ds, batch_size=eval_bs, shuffle=False, num_workers=0)

    out: dict[str, Any] = {
        "suite": "vision",
        "dataset": dataset_name,
        "loss_name": loss_name,
        "loss_kwargs": dict(loss_kwargs or {}),
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "smoke": bool(smoke),
        "replay_checkpoint_dir": str(replay_checkpoint_dir) if replay_checkpoint_dir else None,
        "env": collect_environment_metadata(use_bf16=amp_enabled),
    }

    if replay_checkpoint_dir is not None:
        encoder = load_encoder_safetensors(replay_checkpoint_dir, device=device)
    else:
        out.update(n_views=n_views, n_global_views=aug_cfg.n_global)
        encoder = build_vision_encoder(
            arch=arch,
            proj_dim=proj_dim,
            img_size=img_size,
            activation_checkpointing=activation_checkpointing,
        ).to(device)

        if loss_name != "random_init":
            criterion = build_loss(loss_name, **(loss_kwargs or {})).to(device)
            # Exclude 1D biases/norms from weight decay
            decay, no_decay = [], []
            for name, p in encoder.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim <= 1 or name.endswith(".bias"):
                    no_decay.append(p)
                else:
                    decay.append(p)
            optimizer = torch.optim.AdamW(
                [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                lr=lr,
            )

            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
            )
            total_steps = max(1, epochs * len(train_loader))
            warmup_steps = max(1, warmup_epochs * len(train_loader))
            step = 0
            clipped = 0
            last_loss = 0.0

            encoder.train()
            for _ep in range(epochs):
                for vs, _ in train_loader:
                    step += 1
                    if step <= warmup_steps:
                        lr_now = lr * (step / warmup_steps)
                    else:
                        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                        lr_now = 1e-6 + (lr - 1e-6) * 0.5 * (1.0 + math.cos(math.pi * prog))
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now

                    if gpu_aug is not None:
                        vs = gpu_aug(vs)
                    else:
                        vs = vs.to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        _, proj = encoder(vs)
                    loss = criterion(proj)
                    loss.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0))
                    if gn > 1.0:
                        clipped += 1
                    optimizer.step()
                    last_loss = float(loss.detach().cpu().item())

            out["training"] = {
                "total_steps": step,
                "final_loss": last_loss,
                "clip_rate": clipped / max(1, step),
            }

        if save_checkpoint_dir is not None:
            save_encoder_safetensors(
                encoder,
                save_checkpoint_dir,
                metadata={key: out[key] for key in ("loss_name", "loss_kwargs", "seed", "n_views", "n_global_views")},
            )

    out["forensics"] = run_vision_readout_forensics(
        encoder,
        train_eval_loader,
        test_eval_loader,
        two_crop_train_loader=two_crop_loader,
        device=device,
        use_bf16=amp_enabled,
        seed=seed,
    )
    return out
