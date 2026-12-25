"""Compact Vision SSL Frontier-v2 runner (H12a RandBlock-MMSE-LW & H12b Loss-Centered SG).

Uses `benchmarks/vision/train_and_eval.py` directly so every arm gets full forensics
(`last4`, `L12`, `knn_raw`, `knn_zstd`, `C_w` k-NN, pre-LN patch-norm spikes, `step_ms`),
isolated per-step loss RNG, log-dense-early trajectory checkpoints, and resumable state.

Usage:
  python -m benchmarks.vision.frontier_v2_runner --block b256 --seeds 91 92 --output /path/to/out
  python -m benchmarks.vision.frontier_v2_runner --block b32 --seeds 91 92 --output /path/to/out
  python -m benchmarks.vision.frontier_v2_runner --smoke --output /tmp/fv2_vis_smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from benchmarks.vision.train_and_eval import run_vision_benchmark


def build_frontier_vision_jobs(*, block: str, seeds: list[int], smoke: bool = False) -> list[dict[str, Any]]:
    """Build deconfounded Vision Frontier-v2 matrix (fresh seeds 91, 92)."""
    jobs: list[dict[str, Any]] = []
    ep = 2 if smoke else 100

    if block in ("b256", "all"):
        # H12b: deconfounded 2x2 {raw, centered} x {LN, none} + raw+BN + MMSE-LW LN at B=256
        arms_b256 = [
            ("b256_sg_raw_ln", "shared_gaussianization", {"center_views": False}, "layer", 256),
            ("b256_sg_ctr_ln", "shared_gaussianization", {"center_views": True}, "layer", 256),
            ("b256_sg_raw_none", "shared_gaussianization", {"center_views": False}, "none", 256),
            ("b256_sg_ctr_none", "shared_gaussianization", {"center_views": True}, "none", 256),
            ("b256_sg_raw_bn", "shared_gaussianization", {"center_views": False}, "batch", 256),
            ("b256_mmse_ln", "mmse_lw", {"shrink": True}, "layer", 256),
        ]
        for seed in seeds:
            for tag, loss_name, lkw, pnorm, pdim in arms_b256:
                jobs.append(
                    {
                        "id": f"s{seed}_{tag}",
                        "seed": int(seed),
                        "loss_name": loss_name,
                        "loss_kwargs": lkw,
                        "proj_norm": pnorm,
                        "proj_dim": pdim,
                        "batch_size": 16 if smoke else 256,
                        "lr": 1e-3,
                        "epochs": ep,
                        "telemetry_epochs": (1, 2) if smoke else (10, 25, 50, 100),
                        "save_checkpoint_epochs": () if smoke else (10, 25, 50, 100),
                    }
                )

    if block in ("b32", "all"):
        # H12a: small-batch B=32 LN (matched lr=3.5e-4) comparing MMSE D=256, MMSE D=32, RandBlock d_g=16/32
        arms_b32 = [
            ("b32_mmse_d256_ln", "mmse_lw", {"shrink": True}, "layer", 256),
            ("b32_mmse_d32_ln", "mmse_lw", {"shrink": True}, "layer", 32),
            ("b32_rb16_d256_ln", "randblock_mmse_lw", {"block_dim": 16, "shrink": True}, "layer", 256),
            ("b32_rb32_d256_ln", "randblock_mmse_lw", {"block_dim": 32, "shrink": True}, "layer", 256),
        ]
        for seed in seeds:
            for tag, loss_name, lkw, pnorm, pdim in arms_b32:
                jobs.append(
                    {
                        "id": f"s{seed}_{tag}",
                        "seed": int(seed),
                        "loss_name": loss_name,
                        "loss_kwargs": lkw,
                        "proj_norm": pnorm,
                        "proj_dim": pdim,
                        "batch_size": 16 if smoke else 32,
                        "lr": 3.5e-4,
                        "epochs": ep,
                        # Include ep=12 (~3,540 steps) to match B=256 100-ep step count (3,600 steps)
                        "telemetry_epochs": (1, 2) if smoke else (10, 12, 25, 50, 100),
                        "save_checkpoint_epochs": () if smoke else (10, 25, 50, 100),
                    }
                )
    return jobs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", choices=("b256", "b32", "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[91, 92])
    parser.add_argument("--jobs", nargs="*", default=None, help="Optional subset of job ids")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    jobs = build_frontier_vision_jobs(block=args.block, seeds=args.seeds, smoke=args.smoke)
    if args.jobs:
        wanted = set(args.jobs)
        jobs = [j for j in jobs if j["id"] in wanted]
    if not jobs:
        raise ValueError("No matching jobs selected")

    out_dir = args.output / ("smoke" if args.smoke else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        jid = job["id"]
        fp = json.loads(json.dumps({"schema": "frontier_v2_vis_v1", "smoke": bool(args.smoke), "job": job}))
        res_file = out_dir / f"{jid}.json"
        if res_file.is_file():
            prior = json.loads(res_file.read_text())
            if prior.get("_fp") != fp:
                raise RuntimeError(f"Mismatched prior result fingerprint for {jid} in {res_file}")
            print(f"[frontier-v2:vision] skip verified completed {jid}", flush=True)
            continue
        print(f"[frontier-v2:vision] running {jid} ...", flush=True)
        out = run_vision_benchmark(
            dataset_name="imagenette",
            loss_name=job["loss_name"],
            loss_kwargs=job["loss_kwargs"],
            epochs=job["epochs"],
            batch_size=job["batch_size"],
            lr=job["lr"],
            n_views=4,
            proj_dim=job["proj_dim"],
            proj_norm=job["proj_norm"],
            seed=job["seed"],
            cache_dir=args.cache_dir,
            offline=args.offline,
            save_checkpoint_dir=None if args.smoke else (out_dir / "checkpoints" / jid),
            save_checkpoint_epochs=job["save_checkpoint_epochs"],
            telemetry_interval_epochs=0,
            telemetry_epochs=job["telemetry_epochs"],
            resume_state_path=None if args.smoke else (out_dir / "resume" / f"{jid}.pt"),
            resume_save_every_epochs=25,
            smoke=args.smoke,
        )
        out["job_id"] = jid
        out["_fp"] = fp
        tmp = res_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=2) + "\n")
        tmp.replace(res_file)
        f = out["forensics"]
        print(
            f"[frontier-v2:vision] DONE {jid}: last4_lin={f.get('linear_l2_last4_acc')} "
            f"knn_raw={f.get('knn_raw_last4')} knn_cw={f.get('knn_cw_whitened_last4')} "
            f"bb_rm={f.get('l12_geometry', {}).get('rankme')} proj_rm={f.get('proj_geometry', {}).get('rankme')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
