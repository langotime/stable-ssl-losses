"""Projector-Free & d1-Free Warm-Start Text SSL Runner (Public Synthetic Text Benchmark).

Evaluates projector-free (``has_projector=False``, ``D = 768``) split-coordinate and
``d_1``-free spectral SSL losses against direct ``MMSE-LW`` and paired ``MMSE-LW + BN-MLP``
on the public pinned ``langotime/stable-ssl-losses-text`` benchmark (``BERT-base``
warm-start only, ``B = 128``, ``V = 8`` views with ``2`` global + ``6`` local, ``1,000``
steps, seeds ``42, 43``; ``scratch_small`` / ``B = 32`` is outside this sweep). Screen on
``val`` first; pass ``--text-dataset-test`` only for finalized selection.

Usage:
  python -m benchmarks.text.projector_free_runner --smoke --arms xfit_rel_sg --seeds 42 --output /tmp/pf_txt_smoke
  python -m benchmarks.text.projector_free_runner --text-dataset /path/to/stable-ssl-losses-text --seeds 42 43 --output /path/to/out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from benchmarks.text.train_and_eval import run_text_benchmark

# (loss_name, loss_kwargs, has_projector, proj_norm)
ARM_DEFS: dict[str, tuple[str, dict[str, Any], bool, str]] = {
    "mmse_lw_bn_mlp": ("mmse_lw", {"shrink": True}, True, "batch"),
    "mmse_lw_direct": ("mmse_lw", {"shrink": True}, False, "layer"),
    "split_camr_half": ("split_camr", {"split_ratio": 0.5, "diversity": "jamr"}, False, "layer"),
    "split_camr_quarter": ("split_camr", {"split_ratio": 0.25, "diversity": "jamr"}, False, "layer"),
    "split_camr_unsplit": ("split_camr", {"split_ratio": 1.0, "diversity": "jamr"}, False, "layer"),
    "split_camr_xview": ("split_camr", {"split_ratio": 0.5, "diversity": "xview_cos"}, False, "layer"),
    "split_soft_nsr_half": ("split_soft_nsr", {"split_ratio": 0.5, "rank_normalize": True}, False, "layer"),
    "split_soft_nsr_quarter": ("split_soft_nsr", {"split_ratio": 0.25, "rank_normalize": True}, False, "layer"),
    "dual_spectral_camr": ("dual_spectral_camr", {}, False, "layer"),
    "xfit_rel_sg": ("xfit_reliability", {"weighting": "sg"}, False, "layer"),
    "xfit_rel_rank": ("xfit_reliability", {"weighting": "rank"}, False, "layer"),
    "kb_lmi": ("kb_lmi", {}, False, "layer"),
    "kb_lmi_blue": ("kb_lmi", {"n_global_views": 2, "global_weight": 3.8}, False, "layer"),
    "kb_lmi_precenter": ("kb_lmi", {"pre_center": True}, False, "layer"),
    "kb_lmi_k64": ("kb_lmi", {"max_modes": 64}, False, "layer"),
    # True pre-DiffKB bypass vs post-DiffKB vs MMSE-LW on identical per-seed Q_64 + PL-LMI
    "pre_kb_lmi_q64": (
        "frozen_orth",
        {
            "base_loss": "kb_lmi",
            "out_dim": 64,
            "basis_seed": "per_seed",
            "base_kwargs": {"pre_center": True},
        },
        False,
        "layer",
    ),
    "post_kb_lmi_q64": (
        "kb_lmi",
        {
            "pre_center": True,
            "max_modes": 64,
            "subspace_mode": "fixed_rand_orth",
            "ridge_modes": 64,
            "norm_modes": 64,
            "basis_seed": "per_seed",
        },
        False,
        "layer",
    ),
    "mmse_lw_q64": (
        "frozen_orth",
        {
            "base_loss": "mmse_lw",
            "out_dim": 64,
            "basis_seed": "per_seed",
            "base_kwargs": {"shrink": True},
        },
        False,
        "layer",
    ),
    # Analytical zero-sweep Matryoshka (Nested-MMSE-LW on nested Q_{k_max}, prefixes (64,96,127))
    "mmse_lw_q64_nb": (
        "frozen_orth",
        {
            "base_loss": "mmse_lw",
            "out_dim": 64,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {"shrink": True},
        },
        False,
        "layer",
    ),
    "nested_mmse_q_auto": (
        "frozen_orth",
        {
            "base_loss": "nested_mmse_lw",
            "out_dim": "auto",
            "num_heads": 12,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {
                "shrink": True,
                "prefix_weighting": "trace",
                "shared_shrinkage": True,
                "per_block_target": True,
            },
        },
        False,
        "layer",
    ),
    "nested_mmse_q_auto_qswap": (
        "frozen_orth",
        {
            "base_loss": "nested_mmse_lw",
            "out_dim": "auto",
            "num_heads": 12,
            "nested_basis": True,
            "basis_seed": "swap_seed",
            "base_kwargs": {
                "shrink": True,
                "prefix_weighting": "trace",
                "shared_shrinkage": True,
                "per_block_target": True,
            },
        },
        False,
        "layer",
    ),
    "mmse_lw_q_auto": (
        "frozen_orth",
        {
            "base_loss": "mmse_lw",
            "out_dim": "auto",
            "num_heads": 12,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {"shrink": True},
        },
        False,
        "layer",
    ),
    # Zero-hack principled candidates: GL(k)-invariant unshrunk MMSE + single-ratio CLPR
    "mmse_q64_unshrunk": (
        "frozen_orth",
        {
            "base_loss": "mmse_lw",
            "out_dim": 64,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {"shrink": False},
        },
        False,
        "layer",
    ),
    "mmse_q_auto_unshrunk": (
        "frozen_orth",
        {
            "base_loss": "mmse_lw",
            "out_dim": "auto",
            "num_heads": 12,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {"shrink": False},
        },
        False,
        "layer",
    ),
    "clpr_full": ("clpr", {}, False, "layer"),
    "clpr_q_auto": (
        "frozen_orth",
        {
            "base_loss": "clpr",
            "out_dim": "auto",
            "num_heads": 12,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {},
        },
        False,
        "layer",
    ),
    "pl_lmi_p05": ("pl_lmi", {"power": 0.5, "pre_center": True}, False, "layer"),
    "pl_lmi_p10": ("pl_lmi", {"power": 1.0, "pre_center": True}, False, "layer"),
    "kb_ifr": ("kb_ifr", {}, False, "layer"),
    "kb_erhd": ("kb_erhd", {}, False, "layer"),
    "kb_erhd_mode_w": ("kb_erhd", {"mode_noise_weight": True}, False, "layer"),
}


def build_jobs(
    *, arms: list[str] | None, seeds: list[int], smoke: bool = False
) -> list[dict[str, Any]]:
    chosen = list(ARM_DEFS.keys()) if not arms else arms
    unknown = sorted(set(chosen) - set(ARM_DEFS.keys()))
    if unknown:
        raise ValueError(f"Unknown arms: {unknown}; valid: {sorted(ARM_DEFS.keys())}")
    steps = 10 if smoke else 1000
    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        for arm in chosen:
            loss_name, raw_lkw, has_proj, pnorm = ARM_DEFS[arm]
            lkw = dict(raw_lkw)
            if lkw.get("basis_seed") == "per_seed":
                lkw["basis_seed"] = 10000 + int(seed)
            elif lkw.get("basis_seed") == "swap_seed":
                lkw["basis_seed"] = 10000 + (43 if int(seed) == 42 else 42)
            jobs.append(
                {
                    "id": f"s{seed}_st{steps}_{arm}",
                    "arm": arm,
                    "seed": int(seed),
                    "loss_name": loss_name,
                    "loss_kwargs": lkw,
                    "has_projector": bool(has_proj),
                    "proj_norm": pnorm,
                    "steps": steps,
                    "batch_size": 16 if smoke else 128,
                    "n_views": 4 if smoke else 8,
                    "n_global_views": 2,
                    "backbone_lr": 3e-5,
                    "lr": 3e-4,
                }
            )
    return jobs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--text-dataset", type=Path, default=None)
    parser.add_argument("--text-dataset-test", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    split_tag = "smoke" if args.smoke else ("test" if args.text_dataset_test else "val")
    jobs = build_jobs(arms=args.arms, seeds=args.seeds, smoke=args.smoke)
    out_dir = args.output / split_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        jid = job["id"]
        fp = json.loads(
            json.dumps(
                {
                    "schema": "pf_txt_v2",
                    "split": split_tag,
                    "smoke": bool(args.smoke),
                    "text_dataset_test": bool(args.text_dataset_test),
                    "job": job,
                }
            )
        )
        res_file = out_dir / f"{jid}.json"
        if res_file.is_file():
            prior = json.loads(res_file.read_text())
            if prior.get("_fp") != fp:
                raise RuntimeError(f"Mismatched prior fingerprint for {jid}")
            if "training" in prior or prior.get("status") == "failed_nonfinite":
                print(f"[pf:text] skip completed {jid}", flush=True)
                continue

        print(f"[pf:text] running {jid} ({split_tag}) ...", flush=True)
        try:
            out = run_text_benchmark(
                loss_name=job["loss_name"],
                loss_kwargs=job["loss_kwargs"],
                model_mode="warm_base",
                has_projector=job["has_projector"],
                proj_norm=job["proj_norm"],
                steps=job["steps"],
                batch_size=job["batch_size"],
                n_views=job["n_views"],
                n_global_views=job["n_global_views"],
                backbone_lr=job["backbone_lr"],
                lr=job["lr"],
                seed=job["seed"],
                text_dataset=None if args.smoke else args.text_dataset,
                text_dataset_test=bool(args.text_dataset_test),
                offline=args.offline,
                save_checkpoint_dir=None if args.smoke else out_dir / "checkpoints" / jid,
                smoke=args.smoke,
            )
            out["status"] = "ok"
        except (FloatingPointError, RuntimeError) as exc:
            if not isinstance(exc, FloatingPointError) and "non-finite" not in str(exc).lower():
                raise
            out = {"job_id": jid, "status": "failed_nonfinite", "error": str(exc)}
            print(f"[pf:text] FAILED_NONFINITE {jid}: {exc}", flush=True)
        out["job_id"] = jid
        out["_fp"] = fp
        tmp = res_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=2) + "\n")
        tmp.replace(res_file)
        if out.get("status") == "ok":
            te = out.get("text_evaluation") or out.get("pure_text_eval") or {}
            print(
                f"[pf:text] DONE {jid}: clip={out['training']['clip_rate']:.4f} "
                f"eval_keys={list(te.keys())[:4]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
