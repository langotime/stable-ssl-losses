"""Track A Vision Benchmark: SEM-Hellinger vs Block-L2 & SEM-Softmax on Galaxy10 DECaLS.

Decouples GPU training + sanitized trajectory checkpointing + FP32 feature extraction (`train`)
from offline 100% CPU evaluation (`eval`):
  - Fixed-budget 200 epochs (12,400 steps at B=256, V=4 global DINO crops) on ViT-S/8 128px,
    H=2048, n_hidden=2, D=256 = 16x16, MMSE-LW (shrink=True), AdamW lr=1e-3, wd=5e-2, 5-ep warmup.
  - All arms share uniform bias-free hidden MLP trunks and identical CPU-isolated initialization.
  - Trajectory checkpoints at epochs (0, 10, 25, 50, 100, 150, 200) saved as sanitized
    `model.safetensors` + `config.json` (including custom projector config for exact round-trip).
  - Periodic training telemetry evaluates strictly on an inner stratified training holdout
    (never touching the locked test split during training) and logs full simplicial
    anti-cheating diagnostics (conditional/marginal entropy, MI diversity, corner saturation,
    exact Jacobian norm, logit grad norm, ||W_out||_F, cross-view argmax agreement).
  - Offline CPU `eval` uses 5-fold stratified inner CV over wide C in {1e-4 .. 1e5} (max_iter=1000)
    selecting C by Macro-F1, class-stratified paired image bootstrap 95% CIs, class C_w mAP@10,
    2-crop C_w k-NN (Accuracy & Macro-F1, C_w fitted strictly on train crops separately for last4,
    L12, Z), rare class 4 TP/FP/FN/P/R/F1 + 5-fold OOF train class-4 F1, and dynamic cross-split
    duplicate sensitivity (N=1,766 vs N=1,774).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Subset

from benchmarks.common.runtime import compute_rankme_and_pr, seed_everything
from losses import (
    BlockL2Projector,
    SimplicialHellingerProjector,
    build_loss,
    compute_simplicial_diagnostics,
)
from losses.projector_design import _build_matched_trunk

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
from .forensics import (
    _extract_features_and_outliers,
    _extract_two_crop_last4,
    _l2_normalize,
)
from .model import VisionJEPAEncoder

WIDE_C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
TRAJ_EPOCHS_DEFAULT = (10, 25, 50, 100, 150, 200)


class MatchedRawMLPProjector(nn.Module):
    """Raw linear-output MLP baseline using the exact same bias-free trunk & init as Track A heads."""

    def __init__(
        self,
        d_in: int,
        *,
        d_out: int,
        hidden_dim: int,
        n_hidden: int = 2,
        norm: str = "batch",
        activation: str = "gelu",
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.hidden_dim = int(hidden_dim)
        self.n_hidden = int(n_hidden)
        self.norm = str(norm)
        self.activation = str(activation)
        self.seed = int(seed)
        self.trunk, _ = _build_matched_trunk(
            self.d_in,
            self.d_out,
            hidden_dim=self.hidden_dim,
            n_hidden=self.n_hidden,
            norm=self.norm,  # type: ignore[arg-type]
            activation=self.activation,  # type: ignore[arg-type]
            seed=self.seed,
        )

    @property
    def out_linear(self) -> nn.Linear:
        last = self.trunk.net[-1]
        assert isinstance(last, nn.Linear)
        return last

    def to_config(self) -> dict[str, Any]:
        return {
            "kind": "matched_raw_mlp",
            "d_in": self.d_in,
            "d_out": self.d_out,
            "hidden_dim": self.hidden_dim,
            "n_hidden": self.n_hidden,
            "norm": self.norm,
            "activation": self.activation,
            "seed": self.seed,
        }

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> MatchedRawMLPProjector:
        return cls(
            d_in=int(cfg["d_in"]),
            d_out=int(cfg["d_out"]),
            hidden_dim=int(cfg["hidden_dim"]),
            n_hidden=int(cfg["n_hidden"]),
            norm=str(cfg["norm"]),
            activation=str(cfg["activation"]),
            seed=int(cfg.get("seed", 0)),
        )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    def map_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.map_logits(self.forward_logits(x))


def build_track_a_projector(cfg: dict[str, Any]) -> nn.Module:
    kind = str(cfg["kind"])
    if kind == "simplicial_hellinger":
        return SimplicialHellingerProjector.from_config(cfg)
    if kind == "block_l2":
        return BlockL2Projector.from_config(cfg)
    if kind == "matched_raw_mlp":
        return MatchedRawMLPProjector.from_config(cfg)
    if kind == "identity":
        return nn.Identity()
    raise ValueError(f"Unknown Track A projector kind: {kind!r}")


def save_custom_vision_safetensors(
    encoder: VisionJEPAEncoder,
    proj_cfg: dict[str, Any],
    output_dir: Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, str]:
    """Save sanitized model.safetensors + config.json supporting custom Track A projectors."""
    from safetensors.torch import save_file

    output_dir.mkdir(parents=True, exist_ok=True)
    w_path = output_dir / "model.safetensors"
    w_tmp = output_dir / "model.safetensors.tmp"
    state = {k: v.detach().cpu().contiguous() for k, v in encoder.state_dict().items()}
    save_file(state, str(w_tmp))
    os.replace(w_tmp, w_path)
    sha256 = hashlib.sha256(w_path.read_bytes()).hexdigest()

    cfg = {
        "arch": encoder.arch,
        "img_size": encoder.img_size,
        "embed_dim": encoder.embed_dim,
        "proj_dim": encoder.proj_dim,
        "depth": encoder.depth,
        "proj_config": proj_cfg,
        "checkpoint_sha256": sha256,
        "metadata": dict(metadata or {}),
    }
    c_path = output_dir / "config.json"
    c_tmp = output_dir / "config.json.tmp"
    c_tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    os.replace(c_tmp, c_path)
    return w_path, sha256


def load_custom_vision_safetensors(
    checkpoint_dir: Path,
    *,
    device: torch.device | str = "cpu",
) -> VisionJEPAEncoder:
    """Exact round-trip loader for custom Track A VisionJEPAEncoder checkpoints."""
    from safetensors.torch import load_file

    cfg = json.loads((checkpoint_dir / "config.json").read_text())
    proj_mod = build_track_a_projector(cfg["proj_config"])
    encoder = VisionJEPAEncoder(
        arch=cfg["arch"],
        proj_dim=int(cfg["proj_dim"]),
        img_size=int(cfg["img_size"]),
        drop_path_rate=0.0,
        proj_module=proj_mod,
    )
    state = load_file(str(checkpoint_dir / "model.safetensors"), device=str(device))
    encoder.load_state_dict(state, strict=True)
    encoder.to(device).eval()
    return encoder


def galaxy10_track_a_jobs(*, smoke: bool = False) -> list[dict[str, Any]]:
    """Track A Galaxy10 DECaLS matrix (H10a): 2 primary seeds (81, 82) + tau sensitivity (81)."""
    d_enc = 64 if smoke else 384
    h_dim = 128 if smoke else 2048
    n_hidden = 1 if smoke else 2
    num_blocks = 4 if smoke else 16
    block_dim = 8 if smoke else 16
    d_out = num_blocks * block_dim
    bsz = 16 if smoke else 256
    epochs = 2 if smoke else 200
    traj_eps = [1, 2] if smoke else list(TRAJ_EPOCHS_DEFAULT)
    seeds = (81,) if smoke else (81, 82)

    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        base_trunk = {
            "d_in": d_enc,
            "hidden_dim": h_dim,
            "n_hidden": n_hidden,
            "seed": seed + 17000,
        }
        arms: list[tuple[str, dict[str, Any], int]] = [
            (
                "random_init",
                {"kind": "matched_raw_mlp", **base_trunk, "d_out": d_out, "norm": "batch", "activation": "gelu"},
                0,
            ),
            (
                "sem_hellinger_tau1",
                {
                    "kind": "simplicial_hellinger",
                    **base_trunk,
                    "num_blocks": num_blocks,
                    "block_dim": block_dim,
                    "norm": "batch",
                    "activation": "gelu",
                    "tau": 1.0,
                    "mode": "hellinger",
                },
                epochs,
            ),
            (
                "sem_softmax_tau1",
                {
                    "kind": "simplicial_hellinger",
                    **base_trunk,
                    "num_blocks": num_blocks,
                    "block_dim": block_dim,
                    "norm": "batch",
                    "activation": "gelu",
                    "tau": 1.0,
                    "mode": "softmax",
                },
                epochs,
            ),
            (
                "block_l2",
                {
                    "kind": "block_l2",
                    **base_trunk,
                    "num_blocks": num_blocks,
                    "block_dim": block_dim,
                    "norm": "batch",
                    "activation": "gelu",
                    "radius": 1.0,
                },
                epochs,
            ),
            (
                "bn_mlp",
                {"kind": "matched_raw_mlp", **base_trunk, "d_out": d_out, "norm": "batch", "activation": "gelu"},
                epochs,
            ),
            (
                "none_mlp",
                {"kind": "matched_raw_mlp", **base_trunk, "d_out": d_out, "norm": "none", "activation": "gelu"},
                epochs,
            ),
        ]
        if seed == 81:
            arms.extend(
                [
                    (
                        "sem_hellinger_tau05",
                        {
                            "kind": "simplicial_hellinger",
                            **base_trunk,
                            "num_blocks": num_blocks,
                            "block_dim": block_dim,
                            "norm": "batch",
                            "activation": "gelu",
                            "tau": 0.5,
                            "mode": "hellinger",
                        },
                        epochs,
                    ),
                    (
                        "sem_hellinger_tau2",
                        {
                            "kind": "simplicial_hellinger",
                            **base_trunk,
                            "num_blocks": num_blocks,
                            "block_dim": block_dim,
                            "norm": "batch",
                            "activation": "gelu",
                            "tau": 2.0,
                            "mode": "hellinger",
                        },
                        epochs,
                    ),
                ]
            )
        for arm_name, proj_cfg, ep in arms:
            jobs.append(
                {
                    "id": f"s{seed}-g10-{arm_name}",
                    "arm": arm_name,
                    "seed": seed,
                    "epochs": ep,
                    "batch_size": bsz,
                    "n_views": 4,
                    "lr": 1e-3,
                    "weight_decay": 5e-2,
                    "warmup_epochs": 1 if smoke else 5,
                    "d_out": d_out,
                    "proj_config": proj_cfg,
                    "traj_epochs": [] if ep == 0 else traj_eps,
                }
            )
    return jobs


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


@torch.no_grad()
def _extract_z_and_logits(
    encoder: VisionJEPAEncoder,
    loader: DataLoader[Any],
    *,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract canonical IEEE FP32 head_Z and pre-activation logits (zero autocast)."""
    encoder.eval()
    zs, logs = [], []
    for x, _ in loader:
        if x.ndim == 5:
            x = x[:, 0]
        x = x.to(device, non_blocking=True)
        h = encoder.backbone(x)
        if hasattr(encoder.proj, "forward_logits") and hasattr(encoder.proj, "map_logits"):
            a = encoder.proj.forward_logits(h)
            z = encoder.proj.map_logits(a)
        else:
            z = encoder.proj(h)
            a = z
        zs.append(z.float().cpu().numpy())
        logs.append(a.float().cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(logs, axis=0)


@torch.no_grad()
def _extract_two_crop_z(
    encoder: VisionJEPAEncoder,
    two_crop_loader: DataLoader[Any],
    *,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    encoder.eval()
    z1s, z2s = [], []
    for batch in two_crop_loader:
        vs = batch[0]
        h1 = encoder.backbone(vs[:, 0].to(device, non_blocking=True))
        h2 = encoder.backbone(vs[:, 1].to(device, non_blocking=True))
        z1s.append(encoder.proj(h1).float().cpu().numpy())
        z2s.append(encoder.proj(h2).float().cpu().numpy())
    return np.concatenate(z1s, axis=0), np.concatenate(z2s, axis=0)


@torch.no_grad()
def _inner_holdout_telemetry(
    encoder: VisionJEPAEncoder,
    tr_sub_loader: DataLoader[Any],
    val_sub_loader: DataLoader[Any],
    *,
    device: torch.device,
    seed: int,
    proj_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Leak-free mid-training telemetry strictly on inner train holdout (never touches test)."""
    was_training = encoder.training
    encoder.eval()
    try:
        def _collect(loader: DataLoader[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            hs, zs, logs, ys = [], [], [], []
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                h = encoder.backbone(x)
                if hasattr(encoder.proj, "forward_logits") and hasattr(encoder.proj, "map_logits"):
                    a = encoder.proj.forward_logits(h)
                    z = encoder.proj.map_logits(a)
                else:
                    z = encoder.proj(h)
                    a = z
                hs.append(h.float().cpu().numpy())
                zs.append(z.float().cpu().numpy())
                logs.append(a.float().cpu().numpy())
                ys.append(y.numpy() if isinstance(y, torch.Tensor) else np.asarray(y))
            return (
                np.concatenate(hs, axis=0),
                np.concatenate(zs, axis=0),
                np.concatenate(logs, axis=0),
                np.concatenate(ys, axis=0),
            )

        h_tr, z_tr, _, y_tr = _collect(tr_sub_loader)
        h_va, z_va, a_va, y_va = _collect(val_sub_loader)
    finally:
        if was_training:
            encoder.train()

    gh = compute_rankme_and_pr(h_va)
    gz = compute_rankme_and_pr(z_va)
    sc = StandardScaler()
    clf = LogisticRegression(C=1.0, max_iter=300, random_state=seed)
    clf.fit(sc.fit_transform(h_tr), y_tr)
    preds = clf.predict(sc.transform(h_va))
    out: dict[str, Any] = {
        "inner_val_h_acc": float(accuracy_score(y_va, preds)),
        "inner_val_h_macro_f1": float(f1_score(y_va, preds, average="macro")),
        "h_rankme": float(gh["rankme"]),
        "h_pr_c": float(gh["pr_c"]),
        "z_rankme": float(gz["rankme"]),
        "z_pr_c": float(gz["pr_c"]),
    }
    if hasattr(encoder.proj, "out_linear"):
        out["out_weight_frob"] = float(encoder.proj.out_linear.weight.detach().float().norm().item())
    if proj_cfg["kind"] == "simplicial_hellinger":
        out["simplicial"] = compute_simplicial_diagnostics(
            torch.from_numpy(a_va),
            num_blocks=int(proj_cfg["num_blocks"]),
            tau=float(proj_cfg["tau"]),
            mode=str(proj_cfg.get("mode", "hellinger")),  # type: ignore[arg-type]
        )
    return out


def _detect_cross_split_duplicates(train_ds: Any, test_ds: Any) -> list[int]:
    """Identify test indices whose raw image bytes exactly match any training image."""
    if hasattr(train_ds, "_raw_bytes") and hasattr(test_ds, "_raw_bytes"):
        tr_hashes = {hashlib.sha256(b).digest() for b in train_ds._raw_bytes}
        return [i for i, b in enumerate(test_ds._raw_bytes) if hashlib.sha256(b).digest() in tr_hashes]
    return []


def run_train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp_enabled = bool(device.type == "cuda")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_size = 32 if args.smoke else 128
    arch = "vit_micro_smoke" if args.smoke else "vit_small_patch8_224"
    aug_cfg = VisionAugConfig(n_global=4, global_img_size=img_size, blur_kernel_size=3 if args.smoke else 13)
    two_crop_cfg = VisionAugConfig(n_global=2, global_img_size=img_size, blur_kernel_size=3 if args.smoke else 13)

    if args.smoke:
        train_ds = SyntheticVisionDataset(
            n_samples=64, num_classes=4, img_size=img_size, seed=42, transform=build_multicrop_transform(aug_cfg)
        )
        train_eval_ds = SyntheticVisionDataset(
            n_samples=64, num_classes=4, img_size=img_size, seed=42, transform=build_eval_transform(img_size)
        )
        two_crop_ds = SyntheticVisionDataset(
            n_samples=64, num_classes=4, img_size=img_size, seed=42, transform=build_multicrop_transform(two_crop_cfg)
        )
        test_eval_ds = SyntheticVisionDataset(
            n_samples=32, num_classes=4, img_size=img_size, seed=43, transform=build_eval_transform(img_size)
        )
        gpu_aug = None
        y_train_all = np.asarray([int(train_eval_ds[i][1]) for i in range(len(train_eval_ds))])
    else:
        train_dir, test_dir = ensure_vision_dataset("galaxy10", cache_dir=args.cache_dir, offline=args.offline)
        use_gpu_aug = device.type == "cuda"
        train_tf = build_crop_only_multicrop_transform(aug_cfg) if use_gpu_aug else build_multicrop_transform(aug_cfg)
        train_ds = RamCachedImageFolderDataset(train_dir, transform=train_tf, preload_bytes=True)
        train_eval_ds = RamCachedImageFolderDataset(
            train_dir, transform=build_eval_transform(img_size), shared_bytes=train_ds._raw_bytes
        )
        two_crop_ds = RamCachedImageFolderDataset(
            train_dir, transform=build_multicrop_transform(two_crop_cfg), shared_bytes=train_ds._raw_bytes
        )
        test_eval_ds = RamCachedImageFolderDataset(test_dir, transform=build_eval_transform(img_size), preload_bytes=True)
        gpu_aug = BatchedGPUVisionAug(aug_cfg, device=device) if use_gpu_aug else None
        y_train_all = np.asarray(train_eval_ds.labels)

    dup_test_indices = _detect_cross_split_duplicates(train_eval_ds, test_eval_ds)
    ds_meta_obj = {
        "dataset": "smoke" if args.smoke else "galaxy10",
        "smoke": bool(args.smoke),
        "n_train": len(train_eval_ds),
        "n_test": len(test_eval_ds),
        "dup_test_indices": dup_test_indices,
        "n_dup_test": len(dup_test_indices),
    }
    _atomic_write_json(out_dir / "dataset_meta.json", ds_meta_obj)

    # Fixed leak-free inner holdout (85/15 stratified on train) for periodic telemetry
    inner_split = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=74)
    in_tr_idx, in_va_idx = next(inner_split.split(np.zeros(len(y_train_all)), y_train_all))
    eval_bs = 16 if args.smoke else 256
    in_tr_loader = DataLoader(Subset(train_eval_ds, in_tr_idx.tolist()), batch_size=eval_bs, shuffle=False, num_workers=0)
    in_va_loader = DataLoader(Subset(train_eval_ds, in_va_idx.tolist()), batch_size=eval_bs, shuffle=False, num_workers=0)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    two_crop_loader = DataLoader(two_crop_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    test_eval_loader = DataLoader(test_eval_ds, batch_size=eval_bs, shuffle=False, num_workers=0)

    jobs = galaxy10_track_a_jobs(smoke=args.smoke)
    if args.only_ids:
        keep = {x.strip() for x in args.only_ids.split(",") if x.strip()}
        unknown = keep - {j["id"] for j in jobs}
        if unknown:
            raise ValueError(f"Unknown --only-ids: {sorted(unknown)}")
        jobs = [j for j in jobs if j["id"] in keep]

    feat_dir = out_dir / "features"
    meta_dir = out_dir / "train_meta"
    ckpt_root = out_dir / "checkpoints"
    feat_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        jid = job["id"]
        fp = {"schema": "g10-track-a-v1", "smoke": bool(args.smoke), "job": job, "dataset": ds_meta_obj["dataset"]}
        feat_file = feat_dir / f"{jid}.npz"
        meta_file = meta_dir / f"{jid}.json"
        if feat_file.exists() and meta_file.exists():
            prior_m = json.loads(meta_file.read_text())
            if prior_m.get("_fp") != fp:
                raise RuntimeError(f"Fingerprint mismatch for existing {jid} in {meta_file}")
            print(f"[g10] skip verified completed {jid}", flush=True)
            continue

        seed = int(job["seed"])
        seed_everything(seed)
        proj_cfg = dict(job["proj_config"])
        proj_mod = build_track_a_projector(proj_cfg)
        encoder = VisionJEPAEncoder(
            arch=arch,
            proj_dim=int(job["d_out"]),
            img_size=img_size,
            drop_path_rate=0.1,
            proj_module=proj_mod,
        ).to(device)
        criterion = build_loss("mmse_lw", shrink=True).to(device)

        epochs = int(job["epochs"])
        bsz = int(job["batch_size"])
        traj_set = {int(e) for e in job["traj_epochs"]}
        inter_ckpts: list[dict[str, Any]] = []
        telemetry_hist: list[dict[str, Any]] = []

        # Save step-0 sanitized snapshot
        s0_dir = ckpt_root / jid / "ep0000"
        _, s0_sha = save_custom_vision_safetensors(encoder, proj_cfg, s0_dir, metadata={"epoch": 0, "step": 0, **job})
        inter_ckpts.append({"epoch": 0, "step": 0, "path": str(s0_dir.relative_to(out_dir)), "checkpoint_sha256": s0_sha})

        resume_path = out_dir / f"resume_{jid}.pt"
        start_ep = 0
        global_step = 0
        wall_sec = 0.0
        epoch_logs: list[dict[str, Any]] = []

        if epochs > 0:
            optimizer = torch.optim.AdamW(encoder.parameters(), lr=float(job["lr"]), weight_decay=float(job["weight_decay"]))
            train_loader = DataLoader(
                train_ds,
                batch_size=bsz,
                shuffle=True,
                num_workers=0 if args.smoke else 4,
                pin_memory=(device.type == "cuda"),
                drop_last=True,
            )
            steps_per_ep = max(len(train_loader), 1)
            total_steps = epochs * steps_per_ep
            warmup_steps = int(job["warmup_epochs"]) * steps_per_ep

            if resume_path.exists():
                state = torch.load(resume_path, map_location="cpu", weights_only=False)
                if state.get("_fp") != fp:
                    raise RuntimeError(f"Stale resume checkpoint {resume_path} with mismatched fingerprint")
                encoder.load_state_dict(state["encoder"])
                optimizer.load_state_dict(state["optimizer"])
                start_ep = int(state["epoch"])
                global_step = int(state["global_step"])
                wall_sec = float(state["wall_sec"])
                epoch_logs = list(state["epoch_logs"])
                telemetry_hist = list(state["telemetry_hist"])
                inter_ckpts = list(state["inter_ckpts"])
                random.setstate(state["py_rng"])
                np.random.set_state(state["np_rng"])
                torch.set_rng_state(state["torch_rng"])
                if device.type == "cuda" and state.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(state["cuda_rng"])
                print(f"[g10] Resumed {jid} from epoch {start_ep} (step {global_step})", flush=True)

            t0 = time.monotonic()
            for ep in range(start_ep + 1, epochs + 1):
                encoder.train()
                loss_sum = 0.0
                alpha_sum = 0.0
                mu_sum = 0.0
                logit_grad_sum = 0.0
                n_steps_ep = 0
                last_views_logits: torch.Tensor | None = None

                for batch in train_loader:
                    imgs = batch[0].to(device, non_blocking=True)
                    if gpu_aug is not None:
                        imgs = gpu_aug(imgs)
                    if global_step < warmup_steps:
                        lr_now = float(job["lr"]) * float(global_step + 1) / float(max(warmup_steps, 1))
                    else:
                        prog = (global_step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
                        lr_now = 1e-6 + 0.5 * (float(job["lr"]) - 1e-6) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now

                    optimizer.zero_grad(set_to_none=True)
                    bsz_cur, n_v = imgs.shape[:2]
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        emb = encoder.backbone(imgs.flatten(0, 1))
                        if hasattr(encoder.proj, "forward_logits") and hasattr(encoder.proj, "map_logits"):
                            logits_flat = encoder.proj.forward_logits(emb)
                            if logits_flat.requires_grad:
                                logits_flat.retain_grad()
                            z_flat = encoder.proj.map_logits(logits_flat)
                        else:
                            logits_flat = None
                            z_flat = encoder.proj(emb)
                        proj = z_flat.reshape(bsz_cur, n_v, int(job["d_out"])).transpose(0, 1)
                        loss, mets = criterion(proj, return_metrics=True)

                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss in {jid} at ep={ep} step={global_step}")
                    loss.backward()
                    if logits_flat is not None and logits_flat.grad is not None:
                        logit_grad_sum += float(logits_flat.grad.detach().float().norm().item())
                    torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
                    optimizer.step()

                    loss_sum += float(loss.detach().item())
                    alpha_sum += float(mets["alpha_lw"].item())
                    mu_sum += float(mets["mu_w"].item())
                    n_steps_ep += 1
                    global_step += 1
                    if n_steps_ep == steps_per_ep and logits_flat is not None:
                        last_views_logits = (
                            logits_flat.detach().reshape(bsz_cur, n_v, int(job["d_out"])).transpose(0, 1).cpu()
                        )

                ep_rec: dict[str, Any] = {
                    "epoch": ep,
                    "step": global_step,
                    "loss": loss_sum / max(n_steps_ep, 1),
                    "alpha_lw": alpha_sum / max(n_steps_ep, 1),
                    "mu_w": mu_sum / max(n_steps_ep, 1),
                    "logit_grad_norm": logit_grad_sum / max(n_steps_ep, 1),
                }
                if hasattr(encoder.proj, "out_linear"):
                    ep_rec["out_weight_frob"] = float(encoder.proj.out_linear.weight.detach().float().norm().item())
                if proj_cfg["kind"] == "simplicial_hellinger" and last_views_logits is not None:
                    ep_rec["train_simplicial"] = compute_simplicial_diagnostics(
                        last_views_logits[0],
                        num_blocks=int(proj_cfg["num_blocks"]),
                        tau=float(proj_cfg["tau"]),
                        mode=str(proj_cfg.get("mode", "hellinger")),  # type: ignore[arg-type]
                        views_logits=last_views_logits,
                    )
                epoch_logs.append(ep_rec)

                if ep in traj_set or ep == epochs:
                    telem = _inner_holdout_telemetry(
                        encoder, in_tr_loader, in_va_loader, device=device, seed=seed, proj_cfg=proj_cfg
                    )
                    telem["epoch"] = ep
                    telem["step"] = global_step
                    telemetry_hist.append(telem)
                    cdir = ckpt_root / jid / f"ep{ep:04d}"
                    _, csha = save_custom_vision_safetensors(
                        encoder, proj_cfg, cdir, metadata={"epoch": ep, "step": global_step, **job}
                    )
                    inter_ckpts.append(
                        {"epoch": ep, "step": global_step, "path": str(cdir.relative_to(out_dir)), "checkpoint_sha256": csha}
                    )
                    sim_str = ""
                    if "simplicial" in telem:
                        s = telem["simplicial"]
                        sim_str = (
                            f" Hc={s['norm_entropy_cond']:.3f} Hm={s['norm_entropy_marg']:.3f} "
                            f"c99={s['corner_frac_gt99']:.3f} J2={s['jacobian_frob_sq_mean']:.3f}"
                        )
                    print(
                        f"[g10] {jid} ep={ep}/{epochs} loss={ep_rec['loss']:.4f} "
                        f"inValF1={telem['inner_val_h_macro_f1']*100:.2f}% "
                        f"H_RM={telem['h_rankme']:.1f} Z_RM={telem['z_rankme']:.1f}{sim_str}",
                        flush=True,
                    )

                if ep % 25 == 0 or ep in traj_set or ep == epochs:
                    now_wall = wall_sec + (time.monotonic() - t0)
                    tmp_res = resume_path.with_suffix(".pt.tmp")
                    torch.save(
                        {
                            "_fp": fp,
                            "encoder": encoder.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "epoch": ep,
                            "global_step": global_step,
                            "wall_sec": now_wall,
                            "epoch_logs": epoch_logs,
                            "telemetry_hist": telemetry_hist,
                            "inter_ckpts": inter_ckpts,
                            "py_rng": random.getstate(),
                            "np_rng": np.random.get_state(),
                            "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                        },
                        tmp_res,
                    )
                    os.replace(tmp_res, resume_path)
            wall_sec += time.monotonic() - t0

        # Canonical IEEE FP32 extraction (autocast=False, allow_tf32=False); deterministic 2-crop seed
        seed_everything(seed + 50000)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            tr_out = _extract_features_and_outliers(encoder, train_eval_loader, device=device, use_bf16=False)
            te_out = _extract_features_and_outliers(encoder, test_eval_loader, device=device, use_bf16=False)
            h1_l4, h2_l4, h1_l12, h2_l12 = _extract_two_crop_last4(encoder, two_crop_loader, device=device, use_bf16=False)
            z_tr, _ = _extract_z_and_logits(encoder, train_eval_loader, device=device)
            z_te, a_te = _extract_z_and_logits(encoder, test_eval_loader, device=device)
            z1_crop, z2_crop = _extract_two_crop_z(encoder, two_crop_loader, device=device)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        final_simplicial = (
            compute_simplicial_diagnostics(
                torch.from_numpy(a_te),
                num_blocks=int(proj_cfg["num_blocks"]),
                tau=float(proj_cfg["tau"]),
                mode=str(proj_cfg.get("mode", "hellinger")),  # type: ignore[arg-type]
            )
            if proj_cfg["kind"] == "simplicial_hellinger"
            else None
        )

        # Atomic NPZ + JSON publish BEFORE deleting Spot recovery state
        feat_tmp = feat_file.with_name(feat_file.stem + ".tmp.npz")
        np.savez_compressed(
            feat_tmp,
            tr_last4=tr_out["last4"].astype(np.float32),
            te_last4=te_out["last4"].astype(np.float32),
            tr_l12=tr_out["l12"].astype(np.float32),
            te_l12=te_out["l12"].astype(np.float32),
            tr_z=z_tr.astype(np.float32),
            te_z=z_te.astype(np.float32),
            y_tr=tr_out["labels"].astype(np.int64),
            y_te=te_out["labels"].astype(np.int64),
            c1_last4=h1_l4.astype(np.float32),
            c2_last4=h2_l4.astype(np.float32),
            c1_l12=h1_l12.astype(np.float32),
            c2_l12=h2_l12.astype(np.float32),
            c1_z=z1_crop.astype(np.float32),
            c2_z=z2_crop.astype(np.float32),
        )
        os.replace(feat_tmp, feat_file)
        _atomic_write_json(
            meta_file,
            {
                "_fp": fp,
                "job": job,
                "wall_sec": round(wall_sec, 2),
                "ms_per_step": round(1000.0 * wall_sec / max(global_step, 1), 2) if global_step else 0.0,
                "global_step": global_step,
                "pre_ln_test": {
                    "patch_max_p50_mean": te_out["pre_ln_patch_max_p50_mean"],
                    "patch_max_p50_max": te_out["pre_ln_patch_max_p50_max"],
                    "images_gt_3x": te_out["pre_ln_images_gt_3x"],
                    "images_gt_5x": te_out["pre_ln_images_gt_5x"],
                    "post_ln_patch_max_p50_mean": te_out["post_ln_patch_max_p50_mean"],
                },
                "final_simplicial_test": final_simplicial,
                "intermediate_checkpoints": inter_ckpts,
                "telemetry_hist": telemetry_hist,
                "epoch_logs": epoch_logs,
            },
        )
        if resume_path.exists():
            resume_path.unlink()
        print(f"[g10] Completed {jid} in {wall_sec:.1f}s -> {feat_file.name}", flush=True)


def _fit_cw_whitener_with_diag(
    h1: np.ndarray, h2: np.ndarray, eps_rel: float = 1e-3
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    h1_64 = np.asarray(h1, dtype=np.float64)
    h2_64 = np.asarray(h2, dtype=np.float64)
    mean = 0.5 * (h1_64.mean(axis=0, keepdims=True) + h2_64.mean(axis=0, keepdims=True))
    diff = h1_64 - h2_64
    n, d = diff.shape
    cw = (diff.T @ diff) / (2.0 * n)
    mu = float(np.trace(cw) / d)
    sq_norms = np.sum(diff**2, axis=1)
    pi_hat = max(float(np.mean(sq_norms**2) / 4.0 - np.sum(cw**2)) / max(n - 1, 1), 0.0)
    delta_sq = max(float(np.sum(cw**2) - d * mu * mu), 1e-12)
    alpha = float(np.clip(pi_hat / delta_sq, 0.0, 1.0))
    cw_shrunk = (1.0 - alpha) * cw + alpha * mu * np.eye(d, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cw_shrunk)
    floor = max(mu * eps_rel, 1e-8)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, floor))
    whitener = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    return mean, whitener, {
        "cw_mu": mu,
        "cw_alpha_lw": alpha,
        "cw_eig_floor": floor,
        "cw_n_floored": int((eigvals < floor).sum()),
    }


def _knn_and_map10(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    *,
    k: int = 20,
    temperature: float = 0.07,
) -> dict[str, Any]:
    tr = _l2_normalize(x_tr.astype(np.float64))
    ev = _l2_normalize(x_te.astype(np.float64))
    n_classes = int(max(y_tr.max(), y_te.max())) + 1
    k_eff = min(int(k), tr.shape[0])
    sims = ev @ tr.T

    # Temperature-weighted cosine k-NN predictions
    topk_idx = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)
    weights = np.exp((topk_sims - topk_sims.max(axis=1, keepdims=True)) / float(temperature))
    topk_labels = y_tr[topk_idx]
    votes = np.zeros((ev.shape[0], n_classes), dtype=np.float64)
    for c in range(n_classes):
        votes[:, c] = (weights * (topk_labels == c)).sum(axis=1)
    preds = votes.argmax(axis=1)

    # Class mAP@10 (micro & macro)
    k10 = min(10, tr.shape[0])
    top10_part = np.argpartition(-sims, kth=k10 - 1, axis=1)[:, :k10]
    top10_sims = np.take_along_axis(sims, top10_part, axis=1)
    order10 = np.argsort(-top10_sims, axis=1)
    top10_idx = np.take_along_axis(top10_part, order10, axis=1)
    rel = (y_tr[top10_idx] == y_te[:, None]).astype(np.float64)
    cum_rel = np.cumsum(rel, axis=1)
    prec_at_r = cum_rel / np.arange(1, k10 + 1, dtype=np.float64)[None, :]
    n_pos_tr = np.bincount(y_tr, minlength=n_classes)[y_te]
    denom = np.minimum(n_pos_tr, k10).clip(min=1)
    ap10 = (prec_at_r * rel).sum(axis=1) / denom
    macro_map10 = float(np.mean([ap10[y_te == c].mean() for c in range(n_classes) if (y_te == c).any()]))

    return {
        "acc": float(accuracy_score(y_te, preds)),
        "macro_f1": float(f1_score(y_te, preds, average="macro", zero_division=0)),
        "map10_micro": float(ap10.mean()),
        "map10_macro": macro_map10,
        "_preds": preds.astype(np.int64),
        "_ap10": ap10.astype(np.float64),
    }


def _wide_cv_linear_probe(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    *,
    seed: int,
    n_splits: int = 5,
    c_grid: tuple[float, ...] = WIDE_C_GRID,
) -> dict[str, Any]:
    """5-fold stratified inner CV selecting C strictly by Macro-F1; returns test & OOF predictions."""
    min_class_count = int(np.bincount(y_tr).min())
    k_folds = max(2, min(int(n_splits), min_class_count))
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(x_tr, y_tr))

    cv_scores: dict[float, float] = {}
    best_c, best_f1 = 1.0, -1.0
    best_oof_preds = np.zeros_like(y_tr)
    for c_val in c_grid:
        oof = np.zeros_like(y_tr)
        for tr_i, va_i in folds:
            sc = StandardScaler()
            clf = LogisticRegression(C=float(c_val), max_iter=1000, random_state=seed)
            clf.fit(sc.fit_transform(x_tr[tr_i]), y_tr[tr_i])
            oof[va_i] = clf.predict(sc.transform(x_tr[va_i]))
        f1_val = float(f1_score(y_tr, oof, average="macro", zero_division=0))
        cv_scores[float(c_val)] = f1_val
        if f1_val > best_f1:
            best_f1 = f1_val
            best_c = float(c_val)
            best_oof_preds = oof

    full_sc = StandardScaler()
    final_clf = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
    final_clf.fit(full_sc.fit_transform(x_tr), y_tr)
    preds = final_clf.predict(full_sc.transform(x_te))
    n_classes = int(max(y_tr.max(), y_te.max())) + 1
    per_class_f1 = f1_score(y_te, preds, labels=list(range(n_classes)), average=None, zero_division=0)
    oof_per_class_f1 = f1_score(y_tr, best_oof_preds, labels=list(range(n_classes)), average=None, zero_division=0)

    c4_detail: dict[str, float | int] = {}
    if n_classes > 4:
        tp = int(((preds == 4) & (y_te == 4)).sum())
        fp = int(((preds == 4) & (y_te != 4)).sum())
        fn = int(((preds != 4) & (y_te == 4)).sum())
        prec = float(tp / max(tp + fp, 1))
        rec = float(tp / max(tp + fn, 1))
        c4_detail = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": float(per_class_f1[4]),
            "oof_train_f1": float(oof_per_class_f1[4]),
            "n_test_pos": int((y_te == 4).sum()),
            "n_train_pos": int((y_tr == 4).sum()),
        }

    return {
        "best_c": best_c,
        "boundary_hit": bool(best_c == c_grid[0] or best_c == c_grid[-1]),
        "inner_cv_macro_f1": best_f1,
        "acc": float(accuracy_score(y_te, preds)),
        "macro_f1": float(f1_score(y_te, preds, average="macro", zero_division=0)),
        "per_class_f1": [float(v) for v in per_class_f1],
        "class_4": c4_detail,
        "_preds": preds.astype(np.int64),
    }


def _stratified_paired_bootstrap_f1(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 2026,
    target_class: int | None = None,
) -> dict[str, float]:
    """Class-stratified paired image bootstrap recomputing F1 on each resampled confusion matrix."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y_true)
    cls_indices = [np.flatnonzero(y_true == c) for c in classes]

    def _metric(y: np.ndarray, p: np.ndarray) -> float:
        if target_class is not None:
            return float(f1_score(y == target_class, p == target_class, zero_division=0))
        return float(f1_score(y, p, labels=classes, average="macro", zero_division=0))

    pt_a = _metric(y_true, preds_a)
    pt_b = _metric(y_true, preds_b)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ci, size=len(ci), replace=True) for ci in cls_indices])
        diffs[b] = _metric(y_true[idx], preds_a[idx]) - _metric(y_true[idx], preds_b[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "point_a": pt_a,
        "point_b": pt_b,
        "diff": float(pt_a - pt_b),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
    }


def run_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    feat_dir = out_dir / "features"
    meta_dir = out_dir / "train_meta"
    ds_meta = json.loads((out_dir / "dataset_meta.json").read_text()) if (out_dir / "dataset_meta.json").exists() else {}
    dup_indices = set(int(i) for i in ds_meta.get("dup_test_indices", []))

    c_grid = (0.1, 1.0, 10.0) if args.smoke else WIDE_C_GRID
    n_boot = 200 if args.smoke else 2000

    runs_report: dict[str, Any] = {}
    pred_store: dict[str, dict[str, np.ndarray]] = {}
    y_te_ref: np.ndarray | None = None

    for feat_file in sorted(feat_dir.glob("*.npz")):
        jid = feat_file.stem
        meta = json.loads((meta_dir / f"{jid}.json").read_text())
        seed = int(meta["job"]["seed"])
        data = np.load(feat_file)
        y_tr = data["y_tr"]
        y_te = data["y_te"]
        if y_te_ref is None:
            y_te_ref = y_te
        dedup_mask = np.ones(len(y_te), dtype=bool)
        for i in dup_indices:
            if 0 <= i < len(dedup_mask):
                dedup_mask[i] = False

        rep_res: dict[str, Any] = {}
        pred_store[jid] = {}
        for rep_name, tr_k, te_k, c1_k, c2_k in [
            ("encoder_H_last4", "tr_last4", "te_last4", "c1_last4", "c2_last4"),
            ("encoder_H_l12", "tr_l12", "te_l12", "c1_l12", "c2_l12"),
            ("head_Z", "tr_z", "te_z", "c1_z", "c2_z"),
        ]:
            x_tr, x_te = data[tr_k], data[te_k]
            c1, c2 = data[c1_k], data[c2_k]
            geom = compute_rankme_and_pr(x_te)
            lin = _wide_cv_linear_probe(x_tr, y_tr, x_te, y_te, seed=seed, c_grid=c_grid)
            pred_store[jid][f"{rep_name}_lin"] = lin.pop("_preds")

            # Raw, train-centered, z-std, and 2-crop C_w k-NN + mAP@10
            knn_raw = _knn_and_map10(x_tr, y_tr, x_te, y_te)
            mu_tr = x_tr.mean(axis=0, keepdims=True)
            knn_ctr = _knn_and_map10(x_tr - mu_tr, y_tr, x_te - mu_tr, y_te)
            sc = StandardScaler().fit(x_tr)
            knn_zstd = _knn_and_map10(sc.transform(x_tr), y_tr, sc.transform(x_te), y_te)
            cw_mu, cw_w, cw_diag = _fit_cw_whitener_with_diag(c1, c2)
            knn_cw = _knn_and_map10((x_tr - cw_mu) @ cw_w, y_tr, (x_te - cw_mu) @ cw_w, y_te)
            pred_store[jid][f"{rep_name}_knn_cw"] = knn_cw.pop("_preds")
            knn_cw_ap10 = knn_cw.pop("_ap10")
            pred_store[jid][f"{rep_name}_cw_ap10"] = knn_cw_ap10

            for d_k in (knn_raw, knn_ctr, knn_zstd):
                d_k.pop("_preds", None)
                d_k.pop("_ap10", None)

            dedup_f1 = float(
                f1_score(y_te[dedup_mask], pred_store[jid][f"{rep_name}_lin"][dedup_mask], average="macro", zero_division=0)
            )
            rep_res[rep_name] = {
                "rankme": float(geom["rankme"]),
                "pr_c": float(geom["pr_c"]),
                "linear": lin,
                "linear_dedup_macro_f1": dedup_f1,
                "knn_raw": knn_raw,
                "knn_centered": knn_ctr,
                "knn_zstd": knn_zstd,
                "knn_cw": knn_cw,
                "cw_diag": cw_diag,
            }

        runs_report[jid] = {
            "job": meta["job"],
            "wall_sec": meta["wall_sec"],
            "ms_per_step": meta["ms_per_step"],
            "pre_ln_test": meta["pre_ln_test"],
            "final_simplicial_test": meta["final_simplicial_test"],
            "intermediate_checkpoints": meta["intermediate_checkpoints"],
            "representations": rep_res,
        }
        l4 = rep_res["encoder_H_last4"]
        print(
            f"[g10-eval] {jid}: L4_F1={l4['linear']['macro_f1']*100:.2f}% "
            f"(C={l4['linear']['best_c']}) C4_F1={l4['linear']['class_4'].get('f1', 0.0)*100:.1f}% "
            f"Cw_kNN_F1={l4['knn_cw']['macro_f1']*100:.2f}% Cw_mAP10={l4['knn_cw']['map10_macro']*100:.2f}%",
            flush=True,
        )

    # Paired class-stratified bootstrap contrasts per seed
    contrasts: dict[str, Any] = {}
    if y_te_ref is not None:
        by_seed: dict[int, dict[str, str]] = {}
        for jid, r in runs_report.items():
            by_seed.setdefault(int(r["job"]["seed"]), {})[r["job"]["arm"]] = jid
        for seed, arms_map in sorted(by_seed.items()):
            s_key = f"s{seed}"
            contrasts[s_key] = {}
            pairs = [
                ("sem_hellinger_tau1", "block_l2"),
                ("sem_hellinger_tau1", "sem_softmax_tau1"),
                ("sem_hellinger_tau1", "bn_mlp"),
                ("sem_hellinger_tau1", "none_mlp"),
                ("sem_hellinger_tau1", "random_init"),
                ("block_l2", "bn_mlp"),
                ("sem_hellinger_tau05", "sem_hellinger_tau1"),
                ("sem_hellinger_tau2", "sem_hellinger_tau1"),
            ]
            for a_arm, b_arm in pairs:
                if a_arm in arms_map and b_arm in arms_map:
                    ja, jb = arms_map[a_arm], arms_map[b_arm]
                    contrasts[s_key][f"{a_arm}_vs_{b_arm}"] = {
                        "h_last4_macro_f1": _stratified_paired_bootstrap_f1(
                            y_te_ref, pred_store[ja]["encoder_H_last4_lin"], pred_store[jb]["encoder_H_last4_lin"],
                            n_boot=n_boot, seed=seed + 100,
                        ),
                        "h_last4_knn_cw_macro_f1": _stratified_paired_bootstrap_f1(
                            y_te_ref, pred_store[ja]["encoder_H_last4_knn_cw"], pred_store[jb]["encoder_H_last4_knn_cw"],
                            n_boot=n_boot, seed=seed + 200,
                        ),
                        "z_macro_f1": _stratified_paired_bootstrap_f1(
                            y_te_ref, pred_store[ja]["head_Z_lin"], pred_store[jb]["head_Z_lin"],
                            n_boot=n_boot, seed=seed + 300,
                        ),
                    }
                    # Paired class-stratified bootstrap for C_w mAP@10 (micro)
                    rng_m = np.random.default_rng(seed + 500)
                    classes_u = np.unique(y_te_ref)
                    cls_idx = [np.flatnonzero(y_te_ref == c) for c in classes_u]
                    ap_a = pred_store[ja]["encoder_H_last4_cw_ap10"]
                    ap_b = pred_store[jb]["encoder_H_last4_cw_ap10"]
                    d_ap = np.empty(n_boot, dtype=np.float64)
                    for b_i in range(n_boot):
                        bi = np.concatenate([rng_m.choice(ci, size=len(ci), replace=True) for ci in cls_idx])
                        d_ap[b_i] = float(ap_a[bi].mean() - ap_b[bi].mean())
                    lo_ap, hi_ap = np.percentile(d_ap, [2.5, 97.5])
                    contrasts[s_key][f"{a_arm}_vs_{b_arm}"]["h_last4_cw_map10_micro"] = {
                        "point_a": float(ap_a.mean()),
                        "point_b": float(ap_b.mean()),
                        "diff": float(ap_a.mean() - ap_b.mean()),
                        "ci95_lo": float(lo_ap),
                        "ci95_hi": float(hi_ap),
                    }
                    if int(y_te_ref.max()) >= 4:
                        contrasts[s_key][f"{a_arm}_vs_{b_arm}"]["h_last4_class4_f1"] = _stratified_paired_bootstrap_f1(
                            y_te_ref, pred_store[ja]["encoder_H_last4_lin"], pred_store[jb]["encoder_H_last4_lin"],
                            n_boot=n_boot, seed=seed + 400, target_class=4,
                        )

    _atomic_write_json(
        out_dir / "galaxy10_track_a_eval.json",
        {
            "dataset_meta": ds_meta,
            "wide_c_grid": list(c_grid),
            "runs": runs_report,
            "paired_contrasts": contrasts,
        },
    )
    print(f"[g10-eval] Wrote {out_dir / 'galaxy10_track_a_eval.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A Galaxy10 DECaLS SEM-Hellinger vs Block-L2 benchmark.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("train", "eval"):
        p = sub.add_parser(cmd)
        p.add_argument("--output", required=True)
        p.add_argument("--cache-dir", default=None)
        p.add_argument("--offline", action="store_true")
        p.add_argument("--only-ids", default="")
        p.add_argument("--cpu", action="store_true")
        p.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.cmd == "train":
        run_train(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
