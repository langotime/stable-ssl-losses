"""Projector-Free & d1-Free 400-Epoch Vision SSL Runner (ImageNette ViT-S/8).

Evaluates projector-free (``proj_norm="identity"``, ``D = 384``) split-coordinate and
``d_1``-free spectral SSL losses against direct ``MMSE-LW`` and paired ``MMSE-LW + BN-MLP``
on balanced ImageNette (``ViT-S/8``, 400 epochs, ``B = 256``, ``V = 4``, ``lr = 1e-3``,
seeds ``42, 43``), logging readout forensics including final-block ``L12`` pre-LN
patch-norm outliers (and saving trajectory checkpoints at epochs
``10, 25, 50, 100, 200, 300, 400`` for post-hoc multi-layer inspection).

Usage:
  python -m benchmarks.vision.projector_free_runner --smoke --arms xfit_rel_sg --seeds 42 --output /tmp/pf_vis_smoke
  python -m benchmarks.vision.projector_free_runner --arms split_camr_half xfit_rel_sg --seeds 42 43 --output /path/to/out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from benchmarks.vision.train_and_eval import run_vision_benchmark

ARM_DEFS: dict[str, tuple[str, dict[str, Any], str]] = {
    "mmse_lw_bn_mlp": ("mmse_lw", {"shrink": True}, "batch"),
    "mmse_lw_direct": ("mmse_lw", {"shrink": True}, "identity"),
    "split_camr_half": ("split_camr", {"split_ratio": 0.5, "diversity": "jamr"}, "identity"),
    "split_camr_quarter": ("split_camr", {"split_ratio": 0.25, "diversity": "jamr"}, "identity"),
    "split_camr_unsplit": ("split_camr", {"split_ratio": 1.0, "diversity": "jamr"}, "identity"),
    "split_camr_xview": ("split_camr", {"split_ratio": 0.5, "diversity": "xview_cos"}, "identity"),
    "dual_spectral_camr": ("dual_spectral_camr", {}, "identity"),
    "xfit_rel_sg": ("xfit_reliability", {"weighting": "sg"}, "identity"),
    "xfit_rel_rank": ("xfit_reliability", {"weighting": "rank"}, "identity"),
    "kb_lmi": ("kb_lmi", {}, "identity"),
    "kb_ifr": ("kb_ifr", {}, "identity"),
    "kb_erhd": ("kb_erhd", {}, "identity"),
}


def build_jobs(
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
                    "proj_dim": (64 if smoke else (256 if pnorm != "identity" else 384)),
                    "batch_size": 16 if smoke else 256,
                    "lr": 1e-3,
                    "epochs": ep,
                    "telemetry_epochs": [1, 2] if smoke else [10, 25, 50, 100, 200, 300, 400],
                    "save_checkpoint_epochs": [] if smoke else [10, 25, 50, 100, 200, 300, 400],
                }
            )
    return jobs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="*", default=None, help="Subset of arm names (default: all registered arms)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    jobs = build_jobs(arms=args.arms, seeds=args.seeds, smoke=args.smoke)
    out_dir = args.output / ("smoke" if args.smoke else "full")
    out_dir.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        jid = job["id"]
        fp = json.loads(json.dumps({"schema": "pf_vis_v1", "smoke": bool(args.smoke), "job": job}))
        res_file = out_dir / f"{jid}.json"
        pred_file = out_dir / "preds" / f"{jid}.npz"
        if res_file.is_file():
            prior = json.loads(res_file.read_text())
            if prior.get("_fp") != fp:
                raise RuntimeError(f"Mismatched prior result fingerprint for {jid} in {res_file}")
            if prior.get("training", {}).get("status") == "ok" and pred_file.is_file():
                print(f"[pf:vision] skip verified completed {jid}", flush=True)
                continue

        print(f"[pf:vision] running {jid} ...", flush=True)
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
            val_predictions_path=pred_file,
            smoke=args.smoke,
        )
        out["job_id"] = jid
        out["_fp"] = fp
        tmp = res_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=2) + "\n")
        tmp.replace(res_file)
        f = out["forensics"]
        out_pre = f.get("pre_ln_outliers_test", {})
        n_img = max(1, int(out_pre.get("n_images", 1)))
        gt3 = out_pre.get("pre_ln_images_gt_3x")
        frac_gt3 = (float(gt3) / float(n_img)) if gt3 is not None else None
        print(
            f"[pf:vision] DONE {jid}: last4_l2={f.get('linear_l2_last4_acc')} "
            f"knn_raw={f.get('knn_raw_last4')} l12_pr={f.get('l12_geometry', {}).get('pr_c')} "
            f"l12_pre_ln_gt3x={frac_gt3}",
            flush=True,
        )


if __name__ == "__main__":
    main()
