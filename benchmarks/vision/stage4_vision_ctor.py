"""Stage 4.2b Cross-Modal Vision SSL Check (ViT-S/8 from scratch on ImageNette).

Tests `losses.design_projector` + `losses.build_projector` under a genuine modality shift
(128x128 RGB multi-crop images, ViT-S/8 `d_encoder=384`, B=256, V=4 crops, 100 epochs,
untouched seeds 81, 82), comparing `encoder_H` vs `head_Z` linear probe and k-NN readouts.

Explicit disclosure: `BN` vs `LN` reference points on ImageNette existed in prior
`stable-ssl-losses` runs; all other constructor decisions (`d_out=192, hidden=768` vs
`identity D=384`, `none+GELU`, `rand_orth D=384`, `H` vs `Z`, and the 3-layer 2048-wide
reference head) are newly tested here. Runs are evaluated at the final epoch (100) without
intermediate trajectory checkpoints; the one Spot-resumed run in Stage 4.2b was
`s82-vit-mmse-base_identity` (resumed at epoch 50 before RNG-state saving was added).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from benchmarks.common.runtime import compute_rankme_and_pr, seed_everything
from losses import ProjectorSpec, build_loss, build_projector, design_projector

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
from .forensics import _cosine_knn_acc
from .model import VisionJEPAEncoder


def stage4_vision_jobs(smoke: bool = False) -> list[dict[str, Any]]:
    """6 arms x 2 untouched seeds (81, 82) = 12 ViT-S/8 ImageNette runs (100 epochs)."""
    d_enc = 64 if smoke else 384
    bsz = 16 if smoke else 256
    epochs = 2 if smoke else 100
    seeds = (81,) if smoke else (81, 82)
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        jobs.extend([
            {
                "id": f"s{seed}-vit-mmse-ctor_bn",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
                    "deployment_target": "in_modality", "allow_batch_mixing": True,
                    "capacity": "compact",
                },
            },
            {
                "id": f"s{seed}-vit-mmse-ctor_priv",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
                    "deployment_target": "in_modality", "allow_batch_mixing": False,
                    "capacity": "compact",
                },
            },
            {
                "id": f"s{seed}-vit-mmse-base_identity",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "identity", "epochs": epochs, "batch": bsz, "d_out": d_enc,
            },
            {
                "id": f"s{seed}-vit-mmse-base_ref_mlp2_bn256",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "ref_mlp2_bn256", "epochs": epochs, "batch": bsz,
                "d_out": 32 if smoke else 256,
            },
            {
                "id": f"s{seed}-vit-sigreg-ctor_bn",
                "seed": seed, "loss": "sigreg", "loss_kwargs": {"lamb": 0.02, "n_global": 4},
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": {
                    "loss": "sigreg", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
                    "allow_batch_mixing": True, "capacity": "compact",
                },
            },
            {
                "id": f"s{seed}-vit-sigreg-base_d384",
                "seed": seed, "loss": "sigreg", "loss_kwargs": {"lamb": 0.02, "n_global": 4},
                "head_kind": "rand_orth_full", "epochs": epochs, "batch": bsz, "d_out": d_enc,
            },
        ])
    return jobs


def followup_deconfound_jobs(smoke: bool = False) -> list[dict[str, Any]]:
    """Follow-up Vision deconfounding suite (H6a + H6b): 4 trained arms + random_init x 2 seeds.

    Reuses Stage 4.2b completed baselines (seeds 81, 82) with matched ImageNette 100-ep recipe:
      - H6a (SIGReg 2x2 {BN+MLP, rand_orth} x {D=192, D=384}): adds `bn_d384` and `rand_orth_d192`
        to pair with Stage 4.2b's `ctor_bn` (BN+MLP D=192) and `base_d384` (rand_orth D=384).
      - H6b (MMSE-LW capacity ladder): adds `bn_h2048_d1` (new standard H=2048 default, 1 hidden)
        and `bn_h2048_d2` (H=2048, 2 hidden, D=192, GELU) between Stage 4.2b's compact `ctor_bn`
        (H=768, 1 hidden, D=192, GELU) and `base_ref_mlp2_bn256` (H=2048, 2 hidden, D=256, ReLU).
      - Matched 0-epoch `random_init` baseline on the exact same linear probe / k-NN harness.
    """
    d_enc = 64 if smoke else 384
    d_half = 32 if smoke else 192
    h_cmp = 128 if smoke else 768
    bsz = 16 if smoke else 256
    epochs = 2 if smoke else 100
    seeds = (81,) if smoke else (81, 82)
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        jobs.extend([
            {
                "id": f"s{seed}-vit-random_init",
                "seed": seed, "loss": "random_init", "loss_kwargs": {},
                "head_kind": "identity", "epochs": 0, "batch": bsz, "d_out": d_enc,
            },
            {
                "id": f"s{seed}-vit-sigreg-bn_d384",
                "seed": seed, "loss": "sigreg", "loss_kwargs": {"lamb": 0.02, "n_global": 4},
                "head_kind": "mlp1_bn_gelu", "epochs": epochs, "batch": bsz,
                "d_in": d_enc, "hidden_dim": h_cmp, "d_out": d_enc,
            },
            {
                "id": f"s{seed}-vit-sigreg-rand_orth_d192",
                "seed": seed, "loss": "sigreg", "loss_kwargs": {"lamb": 0.02, "n_global": 4},
                "head_kind": "rand_orth", "epochs": epochs, "batch": bsz,
                "d_in": d_enc, "d_out": d_half,
            },
            {
                "id": f"s{seed}-vit-mmse-bn_h2048_d1",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
                    "allow_batch_mixing": True, "capacity": "standard", "n_hidden": 1,
                },
            },
            {
                "id": f"s{seed}-vit-mmse-bn_h2048_d2",
                "seed": seed, "loss": "mmse_lw", "loss_kwargs": {"shrink": True},
                "head_kind": "ctor", "epochs": epochs, "batch": bsz,
                "ctor_kwargs": {
                    "loss": "mmse_lw", "d_encoder": d_enc, "batch_size": bsz, "n_views": 4,
                    "allow_batch_mixing": True, "capacity": "standard", "n_hidden": 2,
                },
            },
        ])
    return jobs


@torch.no_grad()
def _eval_h_and_z(
    encoder: VisionJEPAEncoder,
    train_loader: DataLoader[Any],
    test_loader: DataLoader[Any],
    *,
    device: torch.device,
    use_bf16: bool,
    seed: int,
) -> dict[str, Any]:
    """Evaluate frozen encoder H and head Z on linear probe + raw/zstd cosine k-NN + RankMe."""
    encoder.eval()
    amp = bool(use_bf16 and device.type == "cuda")

    def _collect(loader: DataLoader[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hs, zs, ys = [], [], []
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                h = encoder.backbone(x)
                z = encoder.proj(h)
            hs.append(h.float().cpu().numpy())
            zs.append(z.float().cpu().numpy())
            ys.append(y.numpy() if isinstance(y, torch.Tensor) else np.asarray(y))
        return np.concatenate(hs, axis=0), np.concatenate(zs, axis=0), np.concatenate(ys, axis=0)

    h_tr, z_tr, y_tr = _collect(train_loader)
    h_te, z_te, y_te = _collect(test_loader)

    def _score(x_tr: np.ndarray, x_te: np.ndarray) -> dict[str, Any]:
        geom = compute_rankme_and_pr(x_te)
        mean_sq_norm = float(np.mean(np.sum(x_te.astype(np.float64) ** 2, axis=1)))
        mean_coord_var = float(np.mean(np.var(x_te.astype(np.float64), axis=0)))
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr)
        x_te_s = scaler.transform(x_te)
        knn_raw = _cosine_knn_acc(x_tr, y_tr, x_te, y_te)
        knn_zstd = _cosine_knn_acc(x_tr_s, y_tr, x_te_s, y_te)
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
        clf.fit(x_tr_s, y_tr)
        preds = clf.predict(x_te_s)
        lin_acc = float(accuracy_score(y_te, preds))
        return {
            "linear_acc": lin_acc,
            "knn_raw": float(knn_raw),
            "knn_zstd": float(knn_zstd),
            "rankme": float(geom["rankme"]),
            "pr_c": float(geom["pr_c"]),
            "mean_sq_norm": mean_sq_norm,
            "mean_coord_var": mean_coord_var,
            "per_sample_linear_correct": (preds == y_te).astype(np.float32),
        }

    sh = _score(h_tr, h_te)
    sz = sh if isinstance(encoder.proj, torch.nn.Identity) else _score(z_tr, z_te)
    return {
        "encoder_H": {k: v for k, v in sh.items() if not k.startswith("per_sample_")},
        "head_Z": {k: v for k, v in sz.items() if not k.startswith("per_sample_")},
        "_h_correct": sh["per_sample_linear_correct"],
        "_z_correct": sz["per_sample_linear_correct"],
    }


def run_stage4_vision(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = bool(device.type == "cuda")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    img_size = 32 if args.smoke else 128
    arch = "vit_micro_smoke" if args.smoke else "vit_small_patch8_224"
    aug_cfg = VisionAugConfig(n_global=4, global_img_size=img_size, blur_kernel_size=3 if args.smoke else 9)

    if args.smoke:
        train_ds: Any = SyntheticVisionDataset(
            n_samples=64, num_classes=4, img_size=img_size, seed=81, transform=build_multicrop_transform(aug_cfg)
        )
        train_eval_ds: Any = SyntheticVisionDataset(
            n_samples=64, num_classes=4, img_size=img_size, seed=81, transform=build_eval_transform(img_size)
        )
        test_eval_ds: Any = SyntheticVisionDataset(
            n_samples=32, num_classes=4, img_size=img_size, seed=82, transform=build_eval_transform(img_size)
        )
        gpu_aug = None
    else:
        train_dir, test_dir = ensure_vision_dataset("imagenette", cache_dir=args.cache_dir, offline=False)
        use_gpu_aug = device.type == "cuda"
        train_tf = build_crop_only_multicrop_transform(aug_cfg) if use_gpu_aug else build_multicrop_transform(aug_cfg)
        train_ds = RamCachedImageFolderDataset(train_dir, transform=train_tf, preload_bytes=True)
        train_eval_ds = RamCachedImageFolderDataset(train_dir, transform=build_eval_transform(img_size), shared_bytes=train_ds._raw_bytes)
        test_eval_ds = RamCachedImageFolderDataset(test_dir, transform=build_eval_transform(img_size), preload_bytes=True)
        gpu_aug = BatchedGPUVisionAug(aug_cfg, device=device) if use_gpu_aug else None

    eval_bs = 16 if args.smoke else 256
    train_eval_loader = DataLoader(train_eval_ds, batch_size=eval_bs, shuffle=False, num_workers=0)
    test_eval_loader = DataLoader(test_eval_ds, batch_size=eval_bs, shuffle=False, num_workers=0)

    if args.suite == "followup_deconfound":
        jobs = followup_deconfound_jobs(smoke=args.smoke)
    else:
        jobs = stage4_vision_jobs(smoke=args.smoke)
    if args.only_ids:
        keep = {x.strip() for x in args.only_ids.split(",") if x.strip()}
        known = {j["id"] for j in jobs}
        unknown = sorted(keep - known)
        if unknown:
            raise ValueError(
                f"Unknown --only-ids for suite={args.suite!r}: {unknown}. Valid IDs: {sorted(known)}"
            )
        jobs = [j for j in jobs if j["id"] in keep]

    summary: dict[str, Any] = {}
    credit_arrays: dict[str, np.ndarray] = {}

    for job in jobs:
        jid = job["id"]
        fp = {"job": job, "smoke": bool(args.smoke), "img_size": img_size, "arch": arch}
        res_file = runs_dir / f"{jid}.json"
        cred_file = runs_dir / f"{jid}.npz"
        if res_file.exists() and cred_file.exists():
            cached = json.loads(res_file.read_text())
            if cached.get("_fp") is None or cached.get("_fp") == fp:
                summary[jid] = cached
                npz = np.load(cred_file)
                credit_arrays[f"{jid}__H"] = npz["h"]
                credit_arrays[f"{jid}__Z"] = npz["z"]
                print(f"[vision] skip completed {jid}", flush=True)
                continue

        seed = int(job["seed"])
        seed_everything(seed)
        bsz = int(job["batch"])
        epochs = int(job["epochs"])

        proj_mod: torch.nn.Module | None = None
        ctor_meta: dict[str, Any] | None = None
        if job["head_kind"] == "ctor":
            spec = design_projector(**job["ctor_kwargs"])
            proj_mod = build_projector(spec, seed=seed + 17000)
            proj_dim = spec.d_out
            ctor_meta = {
                "head_class": spec.head_class, "d_out": spec.d_out,
                "hidden_dim": spec.hidden_dim, "n_hidden": spec.n_hidden,
                "norm": spec.norm, "activation": spec.activation,
                "deploy_layer": spec.deploy_layer,
            }
        elif job["head_kind"] == "identity":
            proj_mod = torch.nn.Identity()
            proj_dim = int(job["d_out"])
        elif job["head_kind"] in ("rand_orth_full", "rand_orth"):
            from losses import OrthonormalProjection
            d_in = int(job.get("d_in", job["d_out"]))
            proj_dim = int(job["d_out"])
            proj_mod = OrthonormalProjection(d_in, proj_dim, seed=seed + 17000)
        elif job["head_kind"] == "mlp1_bn_gelu":
            d_in = int(job["d_in"])
            proj_dim = int(job["d_out"])
            h_dim = int(job["hidden_dim"])
            custom_spec = ProjectorSpec(
                loss=str(job["loss"]), d_encoder=d_in, batch_size=bsz, n_views=4,
                deployment_target="in_modality", aligner="cosine", use_projector=True,
                head_class="mlp", d_out=proj_dim, hidden_dim=h_dim, n_hidden=1,
                norm="batch", activation="gelu", deploy_layer="encoder_H",
                evidence_tier="extrapolated",
            )
            proj_mod = build_projector(custom_spec, seed=seed + 17000)
            ctor_meta = {
                "head_class": "mlp", "d_out": proj_dim, "hidden_dim": h_dim,
                "n_hidden": 1, "norm": "batch", "activation": "gelu",
                "deploy_layer": "encoder_H",
            }
        elif job["head_kind"] == "ref_mlp2_bn256":
            proj_mod = None  # default VisionJEPAEncoder 3-layer 2048-wide BN+ReLU head
            proj_dim = int(job["d_out"])
        else:
            raise ValueError(f"Unknown head_kind: {job['head_kind']!r}")

        encoder = VisionJEPAEncoder(
            arch=arch, proj_dim=proj_dim, proj_norm="batch", img_size=img_size, proj_module=proj_mod
        ).to(device)
        step = 0
        clipped = 0
        last_loss: float | None = None
        elapsed_prior = 0.0
        resumed_from_epoch: int | None = None
        resume_file: Path | None = None
        t0 = time.monotonic()

        if epochs > 0 and job["loss"] != "random_init":
            criterion = build_loss(job["loss"], **job["loss_kwargs"]).to(device)

            decay, no_decay = [], []
            for n, p in encoder.named_parameters():
                if not p.requires_grad:
                    continue
                (no_decay if (p.ndim <= 1 or n.endswith(".bias")) else decay).append(p)
            optimizer = torch.optim.AdamW(
                [{"params": decay, "weight_decay": 5e-2}, {"params": no_decay, "weight_decay": 0.0}],
                lr=1e-3,
            )
            num_workers = 0 if args.smoke else 4
            train_loader = DataLoader(
                train_ds, batch_size=bsz, shuffle=True, drop_last=True,
                num_workers=num_workers, pin_memory=(device.type == "cuda"),
                persistent_workers=(num_workers > 0),
            )
            total_steps = max(1, epochs * len(train_loader))
            warm_steps = max(1, min(5, epochs) * len(train_loader))
            resume_file = runs_dir / f"resume_{jid}.pt"
            start_ep = 0

            if resume_file.exists():
                ck = torch.load(resume_file, map_location="cpu", weights_only=False)
                if ck.get("_fp") is not None and ck.get("_fp") != fp:
                    raise RuntimeError(f"Resume fingerprint mismatch for {jid}")
                encoder.load_state_dict(ck["encoder"])
                optimizer.load_state_dict(ck["optimizer"])
                start_ep = int(ck["epoch"])
                resumed_from_epoch = start_ep
                step = int(ck["step"])
                clipped = int(ck["clipped"])
                last_loss = float(ck.get("last_loss", 0.0))
                elapsed_prior = float(ck["elapsed"])
                if "torch_rng" in ck:
                    torch.set_rng_state(ck["torch_rng"].cpu())
                if device.type == "cuda" and ck.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), device=device)
                if "py_rng" in ck:
                    random.setstate(ck["py_rng"])
                if "np_rng" in ck:
                    np.random.set_state(ck["np_rng"])
                print(f"[vision] resumed {jid} at epoch {start_ep}", flush=True)

            t0 = time.monotonic()
            for ep in range(start_ep, epochs):
                encoder.train()
                for x, _ in train_loader:
                    if gpu_aug is not None:
                        x = gpu_aug(x)
                    else:
                        x = x.to(device, non_blocking=True)
                    step += 1
                    if step <= warm_steps:
                        lr_now = 1e-3 * (step / warm_steps)
                    else:
                        prog = (step - warm_steps) / max(1, total_steps - warm_steps)
                        lr_now = 1e-6 + (1e-3 - 1e-6) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                        _, proj = encoder(x)
                    loss = criterion(proj)
                    loss.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0).item())
                    if gn > 1.0:
                        clipped += 1
                    optimizer.step()
                    last_loss = float(loss.detach().item())
                if (ep + 1) % 25 == 0 and (ep + 1) < epochs:
                    tmp = resume_file.with_suffix(".tmp")
                    torch.save({
                        "_fp": fp,
                        "encoder": encoder.state_dict(), "optimizer": optimizer.state_dict(),
                        "epoch": ep + 1, "step": step, "clipped": clipped, "last_loss": last_loss,
                        "elapsed": elapsed_prior + (time.monotonic() - t0),
                        "torch_rng": torch.get_rng_state().cpu(),
                        "cuda_rng": torch.cuda.get_rng_state(device).cpu() if device.type == "cuda" else None,
                        "py_rng": random.getstate(),
                        "np_rng": np.random.get_state(),
                    }, tmp)
                    tmp.replace(resume_file)

        train_wall = round(elapsed_prior + (time.monotonic() - t0), 1) if step > 0 else 0.0
        t_eval = time.monotonic()
        ev = _eval_h_and_z(encoder, train_eval_loader, test_eval_loader, device=device, use_bf16=amp, seed=seed)
        eval_wall = round(time.monotonic() - t_eval, 1)
        rec = {
            "_fp": fp,
            "job": job,
            "ctor_spec": ctor_meta,
            "wall_seconds": train_wall,
            "eval_seconds": eval_wall,
            "resumed_from_epoch": resumed_from_epoch,
            "final_loss": last_loss,
            "clip_rate": round(clipped / step, 4) if step > 0 else None,
            "encoder_H": ev["encoder_H"],
            "head_Z": ev["head_Z"],
        }
        tmp_res = res_file.with_suffix(".json.tmp")
        tmp_res.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        tmp_res.replace(res_file)
        np.savez_compressed(cred_file, h=ev["_h_correct"], z=ev["_z_correct"])
        if resume_file is not None and resume_file.exists():
            resume_file.unlink()
        summary[jid] = rec
        credit_arrays[f"{jid}__H"] = ev["_h_correct"]
        credit_arrays[f"{jid}__Z"] = ev["_z_correct"]
        print(
            f"[vision] {jid}: H_lin={ev['encoder_H']['linear_acc']*100:.2f}% Z_lin={ev['head_Z']['linear_acc']*100:.2f}% "
            f"H_knn={ev['encoder_H']['knn_raw']*100:.2f}% H_RM={ev['encoder_H']['rankme']:.1f} "
            f"H_E2={ev['encoder_H']['mean_sq_norm']:.1f} Z_var={ev['head_Z']['mean_coord_var']:.3f} "
            f"train={train_wall:.1f}s eval={eval_wall:.1f}s",
            flush=True,
        )

    (out_dir / "stage4_vision_eval.json").write_text(json.dumps({"runs": summary}, indent=2, sort_keys=True) + "\n")
    np.savez_compressed(out_dir / "vision_credits.npz", **credit_arrays)
    print(f"[vision] Wrote {out_dir / 'stage4_vision_eval.json'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 4.2b Vision SSL projector constructor check.")
    p.add_argument("--suite", choices=["stage4", "followup_deconfound"], default="stage4")
    p.add_argument("--output", required=True)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--only-ids", default="")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    run_stage4_vision(p.parse_args())


if __name__ == "__main__":
    main()
