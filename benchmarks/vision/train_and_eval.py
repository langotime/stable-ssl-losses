"""Vision SSL pretraining (ImageNette / Galaxy10 DECaLS) and forensics runner."""

from __future__ import annotations

import math
import os
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from benchmarks.common.runtime import (
    assert_no_grad_accum_trap,
    collect_environment_metadata,
    compute_rankme_and_pr,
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
from .forensics import _cosine_knn_acc, run_vision_readout_forensics
from .model import (
    VisionJEPAEncoder,
    build_vision_encoder,
    load_encoder_safetensors,
    save_encoder_safetensors,
)


@torch.no_grad()
def _run_online_telemetry(
    encoder: VisionJEPAEncoder,
    train_eval_loader: Any,
    test_eval_loader: Any,
    *,
    device: torch.device,
    use_bf16: bool,
    seed: int,
) -> dict[str, Any]:
    """Fast L12 RankMe / PR_c / k-NN / linear probe snapshot for mid-run trajectory tracking."""
    was_training = encoder.training
    encoder.eval()
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    last_idx = (encoder.depth - 1,)

    def _collect(loader: Any) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for x, y in loader:
            if x.ndim == 5:
                x = x[:, 0]
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                blk = encoder.extract_blocks(x, block_indices=last_idx, norm=True)
            xs.append(blk[0][0].float().cpu().numpy())
            ys.append(y.numpy() if isinstance(y, torch.Tensor) else np.asarray(y))
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    try:
        x_tr, y_tr = _collect(train_eval_loader)
        x_te, y_te = _collect(test_eval_loader)
    finally:
        if was_training:
            encoder.train()

    geom = compute_rankme_and_pr(x_te)
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_te_s = scaler.transform(x_te)

    knn_raw = _cosine_knn_acc(x_tr, y_tr, x_te, y_te)
    knn_zstd = _cosine_knn_acc(x_tr_s, y_tr, x_te_s, y_te)

    clf = LogisticRegression(C=1.0, max_iter=200, random_state=seed)
    clf.fit(x_tr_s, y_tr)
    preds = clf.predict(x_te_s)
    return {
        "l12_rankme": float(geom["rankme"]),
        "l12_pr_c": float(geom["pr_c"]),
        "knn_raw_l12": float(knn_raw),
        "knn_zstd_l12": float(knn_zstd),
        "linear_l12_acc": float(accuracy_score(y_te, preds)),
        "linear_l12_macro_f1": float(f1_score(y_te, preds, average="macro")),
    }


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
    proj_norm: str = "batch",
    seed: int = 42,
    grad_accum_steps: int = 1,
    allow_grad_accum_mismatch: bool = False,
    activation_checkpointing: bool = False,
    use_bf16: bool = True,
    num_workers: int = 4,
    cache_dir: str | Path | None = None,
    offline: bool = False,
    save_checkpoint_dir: str | Path | None = None,
    save_checkpoint_epochs: Sequence[int] = (),
    telemetry_interval_epochs: int = 50,
    resume_state_path: str | Path | None = None,
    resume_save_every_epochs: int = 25,
    replay_checkpoint_dir: str | Path | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train a ViT-S/8 SSL encoder (or replay a frozen safetensors checkpoint) and run readout forensics."""
    assert_no_grad_accum_trap(grad_accum_steps, allow_mismatch=allow_grad_accum_mismatch)
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    ckpt_epochs_set = {int(e) for e in save_checkpoint_epochs if int(e) > 0}
    telemetry_every = int(telemetry_interval_epochs)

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
            train_dir, transform=build_eval_transform(img_size), shared_bytes=train_ds._raw_bytes
        )
        two_crop_ds = RamCachedImageFolderDataset(
            train_dir, transform=build_multicrop_transform(two_crop_cfg), shared_bytes=train_ds._raw_bytes
        )
        test_eval_ds = RamCachedImageFolderDataset(
            test_dir, transform=build_eval_transform(img_size), preload_bytes=True
        )
        gpu_aug = BatchedGPUVisionAug(aug_cfg, device=device) if use_gpu_aug else None

    eval_bs = min(max(batch_size, 128), len(train_eval_ds)) if not smoke else min(batch_size, len(train_eval_ds))
    train_eval_loader = DataLoader(train_eval_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    two_crop_loader = DataLoader(two_crop_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    test_eval_loader = DataLoader(test_eval_ds, batch_size=eval_bs, shuffle=False, num_workers=0)

    out: dict[str, Any] = {
        "suite": "vision",
        "dataset": dataset_name,
        "loss_name": loss_name,
        "loss_kwargs": dict(loss_kwargs or {}),
        "proj_norm": str(proj_norm).strip().lower(),
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "warmup_epochs": int(warmup_epochs),
        "smoke": bool(smoke),
        "replay_checkpoint_dir": str(replay_checkpoint_dir) if replay_checkpoint_dir else None,
        "env": collect_environment_metadata(use_bf16=amp_enabled),
    }

    if replay_checkpoint_dir is not None:
        encoder = load_encoder_safetensors(replay_checkpoint_dir, device=device)
        out["proj_norm"] = encoder.proj_norm
    else:
        out.update(n_views=n_views, n_global_views=aug_cfg.n_global)
        encoder = build_vision_encoder(
            arch=arch,
            proj_dim=proj_dim,
            proj_norm=proj_norm,
            img_size=img_size,
            activation_checkpointing=activation_checkpointing,
        ).to(device)
        base_meta = {
            key: out[key]
            for key in ("loss_name", "loss_kwargs", "proj_norm", "seed", "n_views", "n_global_views")
        }

        saved_checkpoints: list[dict[str, Any]] = []
        online_telemetry: list[dict[str, Any]] = []

        if loss_name != "random_init" and epochs > 0:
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
                persistent_workers=(num_workers > 0),
            )
            total_steps = max(1, epochs * len(train_loader))
            warmup_steps = max(1, warmup_epochs * len(train_loader))
            start_epoch = 0
            step = 0
            clipped = 0
            last_loss = 0.0
            lr_now = float(lr)
            win_loss_sum = 0.0
            win_steps = 0
            win_clipped = 0

            resume_path = Path(resume_state_path) if resume_state_path is not None else None
            resume_every = max(1, int(resume_save_every_epochs))
            if resume_path is not None and resume_path.is_file():
                state = torch.load(resume_path, map_location=device, weights_only=False)
                encoder.load_state_dict(state["encoder"], strict=True)
                optimizer.load_state_dict(state["optimizer"])
                start_epoch = int(state["epoch"])
                step = int(state["step"])
                clipped = int(state["clipped"])
                last_loss = float(state["last_loss"])
                lr_now = float(state.get("lr_now", lr))
                win_loss_sum = float(state.get("win_loss_sum", 0.0))
                win_steps = int(state.get("win_steps", 0))
                win_clipped = int(state.get("win_clipped", 0))
                online_telemetry = list(state.get("online_telemetry", []))
                saved_checkpoints = list(state.get("saved_checkpoints", []))
                if "torch_rng" in state:
                    torch.set_rng_state(state["torch_rng"].cpu())
                if device.type == "cuda" and state.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device=device)
                if "py_rng" in state:
                    random.setstate(state["py_rng"])
                if "np_rng" in state:
                    np.random.set_state(state["np_rng"])
                print(
                    f"[vision:{dataset_name}:{loss_name}:s{seed}] RESUMED from {resume_path} "
                    f"at epoch {start_epoch}/{epochs} (step={step})",
                    flush=True,
                )

            encoder.train()
            for ep_idx in range(start_epoch, epochs):
                ep = ep_idx + 1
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
                        win_clipped += 1
                    optimizer.step()
                    loss_val = float(loss.detach().cpu().item())
                    last_loss = loss_val
                    win_loss_sum += loss_val
                    win_steps += 1

                if ep == 1 or (ep in ckpt_epochs_set and ep < epochs):
                    print(
                        f"[vision:{dataset_name}:{loss_name}:s{seed}] ep {ep:03d}/{epochs} "
                        f"step={step} loss={last_loss:.4f} lr={lr_now:.2e}",
                        flush=True,
                    )

                if save_checkpoint_dir is not None and ep in ckpt_epochs_set and ep < epochs:
                    inter_dir = Path(save_checkpoint_dir) / "trajectory" / f"ep{ep:04d}"
                    save_encoder_safetensors(
                        encoder,
                        inter_dir,
                        metadata={**base_meta, "epoch": ep, "step": step},
                    )
                    if not any(int(c["epoch"]) == ep for c in saved_checkpoints):
                        saved_checkpoints.append(
                            {
                                "epoch": ep,
                                "step": step,
                                "rel_path": f"trajectory/ep{ep:04d}/model.safetensors",
                            }
                        )

                if telemetry_every > 0 and (ep % telemetry_every == 0 or ep == epochs):
                    snap = _run_online_telemetry(
                        encoder,
                        train_eval_loader,
                        test_eval_loader,
                        device=device,
                        use_bf16=amp_enabled,
                        seed=seed,
                    )
                    rec = {
                        "epoch": ep,
                        "step": step,
                        "lr": float(lr_now),
                        "loss_mean": float(win_loss_sum / max(1, win_steps)),
                        "clip_rate_window": float(win_clipped / max(1, win_steps)),
                        "clip_rate_cum": float(clipped / max(1, step)),
                        **snap,
                    }
                    online_telemetry.append(rec)
                    print(
                        f"[vision:{dataset_name}:{loss_name}:s{seed}] ep {ep:03d}/{epochs} "
                        f"step={step} loss={rec['loss_mean']:.4f} clip={rec['clip_rate_window']:.2%} "
                        f"L12_acc={rec['linear_l12_acc']:.4f} F1={rec['linear_l12_macro_f1']:.4f} "
                        f"knn={rec['knn_raw_l12']:.4f} rankme={rec['l12_rankme']:.1f}",
                        flush=True,
                    )
                    win_loss_sum = 0.0
                    win_steps = 0
                    win_clipped = 0

                if resume_path is not None and ep < epochs and (ep % resume_every == 0 or ep in ckpt_epochs_set):
                    resume_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_res = resume_path.with_name(resume_path.name + ".tmp")
                    torch.save(
                        {
                            "epoch": ep,
                            "step": step,
                            "clipped": clipped,
                            "last_loss": last_loss,
                            "lr_now": lr_now,
                            "win_loss_sum": win_loss_sum,
                            "win_steps": win_steps,
                            "win_clipped": win_clipped,
                            "online_telemetry": online_telemetry,
                            "saved_checkpoints": saved_checkpoints,
                            "encoder": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
                            "optimizer": optimizer.state_dict(),
                            "torch_rng": torch.get_rng_state().cpu(),
                            "cuda_rng": torch.cuda.get_rng_state(device).cpu() if device.type == "cuda" else None,
                            "py_rng": random.getstate(),
                            "np_rng": np.random.get_state(),
                        },
                        tmp_res,
                    )
                    os.replace(tmp_res, resume_path)

            out["training"] = {
                "total_steps": step,
                "final_loss": last_loss,
                "clip_rate": clipped / max(1, step),
                "online_telemetry": online_telemetry,
                "saved_checkpoints": saved_checkpoints,
            }
        else:
            out["training"] = {
                "total_steps": 0,
                "final_loss": None,
                "clip_rate": 0.0,
                "online_telemetry": [],
                "saved_checkpoints": [],
            }

        encoder.eval()
        if save_checkpoint_dir is not None:
            save_encoder_safetensors(
                encoder,
                save_checkpoint_dir,
                metadata={**base_meta, "epoch": int(epochs), "step": int(out["training"]["total_steps"])},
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
