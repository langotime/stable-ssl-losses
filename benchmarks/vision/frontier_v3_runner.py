"""Frontier-v3 400-Epoch Vision SSL Runner (H13a, H13b, H13c).

Evaluates SharedGaussianizationLoss center_views=True & standardize_views=True
across {batch, layer, none} projectors plus raw+BN and MMSE-LW LN comparators
on ImageNette (ViT-S/8, 400 ep, B=256, lr=1e-3, reused seeds 91 & 92).

Usage:
  python -m benchmarks.vision.frontier_v3_runner --arms sg_std_none --seeds 91 --output /path/to/out
  python -m benchmarks.vision.frontier_v3_runner --smoke --arms sg_std_none sg_ctr_bn --seeds 91 --output /tmp/fv3_smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from benchmarks.vision.train_and_eval import run_vision_benchmark

ARM_DEFS: dict[str, tuple[str, dict[str, Any], str]] = {
    "sg_raw_bn": ("shared_gaussianization", {"center_views": False, "standardize_views": False}, "batch"),
    "sg_ctr_bn": ("shared_gaussianization", {"center_views": True, "standardize_views": False}, "batch"),
    "sg_std_bn": (
        "shared_gaussianization",
        {"center_views": False, "standardize_views": True, "std_eps_rel": 1e-4},
        "batch",
    ),
    "sg_ctr_ln": ("shared_gaussianization", {"center_views": True, "standardize_views": False}, "layer"),
    "sg_std_ln": (
        "shared_gaussianization",
        {"center_views": False, "standardize_views": True, "std_eps_rel": 1e-4},
        "layer",
    ),
    "sg_ctr_none": ("shared_gaussianization", {"center_views": True, "standardize_views": False}, "none"),
    "sg_std_none": (
        "shared_gaussianization",
        {"center_views": False, "standardize_views": True, "std_eps_rel": 1e-4},
        "none",
    ),
    "mmse_ln": ("mmse_lw", {"shrink": True}, "layer"),
}


def build_frontier_v3_jobs(
    *, arms: list[str] | None, seeds: list[int], smoke: bool = False
) -> list[dict[str, Any]]:
    chosen = list(ARM_DEFS.keys()) if not arms else arms
    unknown = sorted(set(chosen) - set(ARM_DEFS.keys()))
    if unknown:
        raise ValueError(f"Unknown arms: {unknown}; valid: {sorted(ARM_DEFS.keys())}")
    ep = 2 if smoke else 400
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        for arm in chosen:
            loss_name, lkw, pnorm = ARM_DEFS[arm]
            jobs.append(
                {
                    "id": f"s{seed}_ep{ep}_{arm}",
                    "arm": arm,
                    "seed": int(seed),
                    "loss_name": loss_name,
                    "loss_kwargs": lkw,
                    "proj_norm": pnorm,
                    "proj_dim": 256,
                    "batch_size": 16 if smoke else 256,
                    "lr": 1e-3,
                    "epochs": ep,
                    "telemetry_epochs": [1, 2] if smoke else [10, 25, 50, 100, 200, 300, 400],
                    "save_checkpoint_epochs": [] if smoke else [100, 400],
                }
            )
    return jobs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="*", default=None, help="Subset of arm names (default: all 8)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[91, 92])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    jobs = build_frontier_v3_jobs(arms=args.arms, seeds=args.seeds, smoke=args.smoke)
    out_dir = args.output / ("smoke" if args.smoke else "full")
    out_dir.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        jid = job["id"]
        fp = json.loads(json.dumps({"schema": "frontier_v3_vis_v1", "smoke": bool(args.smoke), "job": job}))
        res_file = out_dir / f"{jid}.json"
        pred_file = out_dir / "preds" / f"{jid}.npz"
        if res_file.is_file():
            prior = json.loads(res_file.read_text())
            if prior.get("_fp") != fp:
                raise RuntimeError(f"Mismatched prior result fingerprint for {jid} in {res_file}")
            status = prior.get("training", {}).get("status")
            if status == "ok" and pred_file.is_file():
                print(f"[frontier-v3:vision] skip verified completed {jid}", flush=True)
                continue
            print(
                f"[frontier-v3:vision] rerunning incomplete/non-ok {jid} "
                f"(status={status!r}, pred_exists={pred_file.is_file()})",
                flush=True,
            )

        print(f"[frontier-v3:vision] running {jid} ...", flush=True)
        out = run_vision_benchmark(
            dataset_name="imagenette",
            loss_name=job["loss_name"],
            loss_kwargs=job["loss_kwargs"],
            epochs=job["epochs"],
            batch_size=job["batch_size"],
            lr=job["lr"],
            proj_dim=job["proj_dim"],
            proj_norm=job["proj_norm"],
            seed=job["seed"],
            cache_dir=args.cache_dir,
            offline=args.offline,
            save_checkpoint_dir=None if args.smoke else out_dir / "checkpoints" / jid,
            save_checkpoint_epochs=job["save_checkpoint_epochs"],
            telemetry_interval_epochs=0,
            telemetry_epochs=job["telemetry_epochs"],
            resume_state_path=None if args.smoke else out_dir / "resume" / f"{jid}.pt",
            resume_save_every_epochs=25,
            extended_c_grid=True,
            val_predictions_path=out_dir / "preds" / f"{jid}.npz",
            smoke=args.smoke,
        )
        out["job_id"] = jid
        out["_fp"] = fp
        tmp = res_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=2) + "\n")
        tmp.replace(res_file)
        f = out["forensics"]
        print(
            f"[frontier-v3:vision] DONE {jid}: last4_ext={f.get('linear_l2_last4_acc')} "
            f"last4_leg={f.get('linear_l2_last4_legacy', {}).get('acc')} "
            f"l12_ext={f.get('linear_l2_l12_extended', {}).get('acc')} "
            f"knn_raw={f.get('knn_raw_last4')} bb_rm={f.get('l12_geometry', {}).get('rankme')} "
            f"proj_rm={f.get('proj_geometry', {}).get('rankme')} "
            f"proj_rm_std={f.get('proj_geometry_std', {}).get('rankme')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
