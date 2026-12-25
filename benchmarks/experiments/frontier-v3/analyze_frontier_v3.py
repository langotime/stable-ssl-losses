"""Reproducible analysis and paired image-level bootstrap script for Frontier-v3 (#90-#93).

Usage:
    python benchmarks/experiments/frontier-v3/analyze_frontier_v3.py \
        --results-dir /path/to/results_fv3 \
        --output benchmarks/experiments/frontier-v3/metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

ARMS: tuple[str, ...] = (
    "sg_raw_bn",
    "sg_ctr_bn",
    "sg_std_bn",
    "sg_ctr_ln",
    "sg_std_ln",
    "sg_ctr_none",
    "sg_std_none",
    "mmse_ln",
)
SEEDS: tuple[int, ...] = (91, 92)

CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("H13a: ctr_ln - raw_bn", "sg_ctr_ln", "sg_raw_bn"),
    ("H13a: ctr_none - raw_bn", "sg_ctr_none", "sg_raw_bn"),
    ("H13a: ctr_ln - mmse_ln", "sg_ctr_ln", "mmse_ln"),
    ("H13a: ctr_none - mmse_ln", "sg_ctr_none", "mmse_ln"),
    ("H13a: std_ln - mmse_ln", "sg_std_ln", "mmse_ln"),
    ("H13a: std_none - mmse_ln", "sg_std_none", "mmse_ln"),
    ("H13b: ctr_bn - raw_bn", "sg_ctr_bn", "sg_raw_bn"),
    ("H13b: std_bn - raw_bn", "sg_std_bn", "sg_raw_bn"),
    ("H13b: std_bn - ctr_bn", "sg_std_bn", "sg_ctr_bn"),
    ("H13c: std_ln - ctr_ln", "sg_std_ln", "sg_ctr_ln"),
    ("H13c: std_none - ctr_none", "sg_std_none", "sg_ctr_none"),
    ("H13c: std_ln - raw_bn", "sg_std_ln", "sg_raw_bn"),
    ("H13c: std_none - raw_bn", "sg_std_none", "sg_raw_bn"),
    ("Ref: raw_bn - mmse_ln", "sg_raw_bn", "mmse_ln"),
)

METRICS: tuple[tuple[str, str], ...] = (
    ("last4_ext", "last4_lin_correct"),
    ("last4_leg", "last4_lin_legacy_correct"),
    ("l12_ext", "l12_lin_correct"),
    ("knn_raw4", "knn_raw_last4_correct"),
    ("knn_cw4", "knn_cw_last4_correct"),
    ("knn_raw12", "knn_raw_l12_correct"),
)


def analyze(results_dir: Path, *, n_boot: int = 4000, boot_seed: int = 0) -> dict[str, Any]:
    data: dict[tuple[str, int], dict[str, Any]] = {}
    preds: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    hashes: set[str] = set()

    for arm in ARMS:
        for seed in SEEDS:
            bn = f"s{seed}_ep400_{arm}"
            d = json.loads((results_dir / f"{bn}.json").read_text())
            z = np.load(results_dir / "preds" / f"{bn}.npz")
            data[(arm, seed)] = d
            preds[(arm, seed)] = {k: z[k].astype(np.float64) for k in z.files}
            hashes.add(str(d["forensics"]["val_image_order_sha256"]))

    if len(hashes) != 1:
        raise RuntimeError(f"Mismatched val_image_order_sha256 across runs: {hashes}")
    order_hash = next(iter(hashes))
    n_val = int(len(preds[(ARMS[0], SEEDS[0])]["last4_lin_correct"]))

    # Cross-check NPZ correctness means against JSON scalar metrics
    for (arm, seed), d in data.items():
        fo = d["forensics"]
        pr = preds[(arm, seed)]
        checks = [
            ("last4_lin_correct", fo["linear_l2_last4_extended"]["acc"]),
            ("last4_lin_legacy_correct", fo["linear_l2_last4_legacy"]["acc"]),
            ("l12_lin_correct", fo["linear_l2_l12_extended"]["acc"]),
            ("knn_raw_last4_correct", fo["knn_raw_last4"]),
            ("knn_cw_last4_correct", fo["knn_cw_whitened_last4"]),
            ("knn_raw_l12_correct", fo["knn_raw_l12"]),
        ]
        for key, expected in checks:
            if abs(float(pr[key].mean()) - float(expected)) > 1e-9:
                raise RuntimeError(f"NPZ/JSON mismatch for {(arm, seed)} {key}")

    per_run: list[dict[str, Any]] = []
    ext4_hits = 0
    ext12_hits = 0
    leg4_hits = 0
    max_n_iter_ext = 0
    max_n_iter_leg = 0
    all_converged = True
    max_pre_ln = 0.0
    total_pre_ln_gt3 = 0

    for arm in ARMS:
        for seed in SEEDS:
            d = data[(arm, seed)]
            fo = d["forensics"]
            tr = d["training"]
            ext4 = fo["linear_l2_last4_extended"]
            leg4 = fo["linear_l2_last4_legacy"]
            ext12 = fo["linear_l2_l12_extended"]
            cs = fo["proj_channel_stats"]
            pl = fo["pre_ln_outliers_test"]
            by_ep = {int(x["epoch"]): x for x in tr["online_telemetry"]}

            ext4_hits += int(ext4["bound_hit"] != "none")
            ext12_hits += int(ext12["bound_hit"] != "none")
            leg4_hits += int(leg4["bound_hit"] != "none")
            max_n_iter_ext = max(max_n_iter_ext, int(ext4["n_iter"]), int(ext12["n_iter"]))
            max_n_iter_leg = max(max_n_iter_leg, int(leg4["n_iter"]))
            all_converged = all_converged and bool(ext4["converged"] and ext12["converged"] and leg4["converged"])
            max_pre_ln = max(max_pre_ln, float(pl["pre_ln_patch_max_p50_max"]))
            total_pre_ln_gt3 += int(pl["pre_ln_images_gt_3x"])

            per_run.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "status": tr["status"],
                    "last4_ext_pct": round(ext4["acc"] * 100.0, 4),
                    "last4_ext_c": ext4["selected_c"],
                    "last4_ext_n_iter": int(ext4["n_iter"]),
                    "last4_leg_pct": round(leg4["acc"] * 100.0, 4),
                    "last4_leg_c": leg4["selected_c"],
                    "last4_leg_n_iter": int(leg4["n_iter"]),
                    "l12_ext_pct": round(ext12["acc"] * 100.0, 4),
                    "l12_ext_c": ext12["selected_c"],
                    "l12_ext_n_iter": int(ext12["n_iter"]),
                    "knn_raw4_pct": round(fo["knn_raw_last4"] * 100.0, 4),
                    "knn_cw4_pct": round(fo["knn_cw_whitened_last4"] * 100.0, 4),
                    "knn_raw12_pct": round(fo["knn_raw_l12"] * 100.0, 4),
                    "bb_rankme": round(float(fo["l12_geometry"]["rankme"]), 2),
                    "proj_rankme_uncentered": round(float(fo["proj_geometry"]["rankme"]), 2),
                    "proj_rankme_std": round(float(fo["proj_geometry_std"]["rankme"]), 2),
                    "var_rel_min": round(float(cs["var_rel_min"]), 4),
                    "var_rel_max": round(float(cs["var_rel_max"]), 4),
                    "frac_near_floor_1e3": round(float(cs["frac_near_floor_1e3"]), 4),
                    "w_out_row_norm_min": round(float(cs["w_out_row_norm_min"]), 4),
                    "w_out_row_norm_max": round(float(cs["w_out_row_norm_max"]), 4),
                    "clip_rate_pct": round(float(tr["clip_rate"]) * 100.0, 4),
                    "step_ms_median": round(float(tr["step_ms_median"]), 2),
                    "pre_ln_gt_3x": int(pl["pre_ln_images_gt_3x"]),
                    "online_l12_ep100_pct": round(by_ep[100]["linear_l12_acc"] * 100.0, 4),
                    "online_l12_ep200_pct": round(by_ep[200]["linear_l12_acc"] * 100.0, 4),
                    "online_l12_ep300_pct": round(by_ep[300]["linear_l12_acc"] * 100.0, 4),
                    "online_l12_ep400_pct": round(by_ep[400]["linear_l12_acc"] * 100.0, 4),
                    "online_knn12_ep100_pct": round(by_ep[100]["knn_raw_l12"] * 100.0, 4),
                    "online_knn12_ep400_pct": round(by_ep[400]["knn_raw_l12"] * 100.0, 4),
                }
            )

    arm_means: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        rows = [r for r in per_run if r["arm"] == arm]
        keys = [
            "last4_ext_pct",
            "last4_leg_pct",
            "l12_ext_pct",
            "knn_raw4_pct",
            "knn_cw4_pct",
            "knn_raw12_pct",
            "bb_rankme",
            "proj_rankme_uncentered",
            "proj_rankme_std",
            "var_rel_min",
            "var_rel_max",
            "clip_rate_pct",
            "step_ms_median",
            "online_l12_ep100_pct",
            "online_l12_ep200_pct",
            "online_l12_ep300_pct",
            "online_l12_ep400_pct",
            "online_knn12_ep100_pct",
            "online_knn12_ep400_pct",
        ]
        arm_means[arm] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}

    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, n_val, size=(n_boot, n_val))
    contrasts_out: dict[str, dict[str, dict[str, float]]] = {}
    for label, a, b in CONTRASTS:
        contrasts_out[label] = {}
        for mlabel, mkey in METRICS:
            d91 = preds[(a, 91)][mkey] - preds[(b, 91)][mkey]
            d92 = preds[(a, 92)][mkey] - preds[(b, 92)][mkey]
            dmean = 0.5 * (d91 + d92)
            boot = dmean[idx].mean(axis=1) * 100.0
            lo, hi = np.percentile(boot, [2.5, 97.5])
            contrasts_out[label][mlabel] = {
                "mean_pp": round(float(dmean.mean() * 100.0), 4),
                "ci95_lo_pp": round(float(lo), 4),
                "ci95_hi_pp": round(float(hi), 4),
                "s91_pp": round(float(d91.mean() * 100.0), 4),
                "s92_pp": round(float(d92.mean() * 100.0), 4),
            }

    return {
        "suite": "frontier_v3_vision_400ep",
        "dataset": "imagenette",
        "backbone": "vit_small_patch8_128",
        "batch_size": 256,
        "n_views": 4,
        "proj_dim": 256,
        "epochs": 400,
        "seeds_reused": list(SEEDS),
        "n_val": n_val,
        "val_image_order_sha256": order_hash,
        "bootstrap_resamples": n_boot,
        "bootstrap_seed": boot_seed,
        "bootstrap_scope": "Paired validation-image uncertainty conditional on fitted models, selected probe C, and 2 reused training seeds (91, 92).",
        "audit": {
            "runs_completed": len(per_run),
            "all_status_ok": all(r["status"] == "ok" for r in per_run),
            "ext4_bound_hits": ext4_hits,
            "ext12_bound_hits": ext12_hits,
            "leg4_bound_hits": leg4_hits,
            "all_48_probes_converged": all_converged,
            "max_n_iter_extended_max1000": max_n_iter_ext,
            "max_n_iter_legacy_max500": max_n_iter_leg,
            "max_pre_ln_patch_max_p50": round(max_pre_ln, 4),
            "total_pre_ln_images_gt_3x": total_pre_ln_gt3,
        },
        "arm_means": arm_means,
        "per_run": per_run,
        "paired_bootstrap_contrasts": contrasts_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=4000)
    args = parser.parse_args()

    out = analyze(args.results_dir, n_boot=args.n_boot)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {args.output} ({out['audit']['runs_completed']} runs, n_val={out['n_val']})")
    for label, row in out["paired_bootstrap_contrasts"].items():
        k12 = row["knn_raw12"]
        print(f"  {label:28s} knn_raw12: {k12['mean_pp']:+6.2f} pp [{k12['ci95_lo_pp']:+6.2f}, {k12['ci95_hi_pp']:+6.2f}]")


if __name__ == "__main__":
    main()
