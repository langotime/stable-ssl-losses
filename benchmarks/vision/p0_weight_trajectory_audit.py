"""Free CPU ($0 GPU) audit of archived Vision checkpoint weights, BN/LN scales,
matched-interval angular displacement, and pre-LN patch-norm max/p50 (H11a).

Usage:
  python -m benchmarks.vision.p0_weight_trajectory_audit \
      --out benchmarks/experiments/frontier-v2-weight-audit/audit.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from safetensors.numpy import load_file
from scipy.stats import spearmanr

CKPT_REPO = "langotime/stable-ssl-losses-vision-checkpoints"
EMB_REPO = "langotime/stable-ssl-losses-embeddings"

LAYER_KEYS = {
    "L3": ("backbone.blocks.2.attn.qkv.weight", "backbone.blocks.2.attn.proj.weight", "backbone.blocks.2.mlp.fc1.weight", "backbone.blocks.2.mlp.fc2.weight"),
    "L6": ("backbone.blocks.5.attn.qkv.weight", "backbone.blocks.5.attn.proj.weight", "backbone.blocks.5.mlp.fc1.weight", "backbone.blocks.5.mlp.fc2.weight"),
    "L9": ("backbone.blocks.8.attn.qkv.weight", "backbone.blocks.8.attn.proj.weight", "backbone.blocks.8.mlp.fc1.weight", "backbone.blocks.8.mlp.fc2.weight"),
    "L12": ("backbone.blocks.11.attn.qkv.weight", "backbone.blocks.11.attn.proj.weight", "backbone.blocks.11.mlp.fc1.weight", "backbone.blocks.11.mlp.fc2.weight"),
}


def _matrix_stats(w: np.ndarray) -> dict[str, float]:
    w64 = w.astype(np.float64)
    frob = float(np.linalg.norm(w64, ord="fro"))
    svals = np.linalg.svd(w64, compute_uv=False)
    spec = float(svals[0]) if svals.size > 0 else 0.0
    stable_rank = (frob * frob) / max(spec * spec, 1e-30)
    return {
        "frob_norm": frob,
        "spectral_norm": spec,
        "stable_rank": float(stable_rank),
        "shape": [int(x) for x in w.shape],
    }


def _extract_checkpoint_metrics(state: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Extract projector weight stats, BN/LN scales, and L3/L6/L9/L12 norms + raw matrices for angles."""
    proj_linear_keys = sorted(
        [k for k in state if k.startswith("proj.") and k.endswith(".weight") and state[k].ndim == 2],
        key=lambda k: int(k.split(".")[1]) if k.split(".")[1].isdigit() else 999,
    )
    proj_norm_keys = sorted(
        [k for k in state if k.startswith("proj.") and k.endswith(".weight") and state[k].ndim == 1],
        key=lambda k: int(k.split(".")[1]) if k.split(".")[1].isdigit() else 999,
    )

    proj_weights: dict[str, Any] = {}
    angle_mats: dict[str, np.ndarray] = {}
    for idx, k in enumerate(proj_linear_keys):
        tag = f"W{idx + 1}"
        proj_weights[tag] = {"key": k, **_matrix_stats(state[k])}
        angle_mats[tag] = state[k].astype(np.float64)
    if proj_linear_keys:
        out_k = proj_linear_keys[-1]
        proj_weights["W_out"] = {"key": out_k, **_matrix_stats(state[out_k])}
        angle_mats["W_out"] = state[out_k].astype(np.float64)

    proj_norms: dict[str, Any] = {}
    for idx, k in enumerate(proj_norm_keys):
        prefix = k.rsplit(".", 1)[0]
        gamma = state[k].astype(np.float64)
        beta = state.get(f"{prefix}.bias")
        rvar = state.get(f"{prefix}.running_var")
        rec: dict[str, Any] = {
            "key": k,
            "gamma_mean": float(gamma.mean()),
            "gamma_std": float(gamma.std()),
            "gamma_rms": float(np.sqrt(np.mean(gamma * gamma))),
            "gamma_max": float(np.max(np.abs(gamma))),
            "is_bn": rvar is not None,
        }
        if beta is not None:
            b64 = beta.astype(np.float64)
            rec["beta_rms"] = float(np.sqrt(np.mean(b64 * b64)))
        if rvar is not None:
            rv = rvar.astype(np.float64)
            rec["running_var_median"] = float(np.median(rv))
            rec["running_var_max"] = float(np.max(rv))
        proj_norms[f"norm{idx + 1}"] = rec

    enc_layers: dict[str, Any] = {}
    for lname, keys in LAYER_KEYS.items():
        norms = []
        for k in keys:
            if k in state:
                w = state[k].astype(np.float64)
                norms.append(float(np.linalg.norm(w, ord="fro")))
                angle_mats[f"{lname}:{k.split('.')[-2]}"] = w
        enc_layers[lname] = {
            "mean_frob": float(np.mean(norms)) if norms else 0.0,
            "sum_frob_sq": float(np.sum([x * x for x in norms])),
        }

    return {"proj_weights": proj_weights, "proj_norms": proj_norms, "encoder_layers": enc_layers}, angle_mats


def _angular_displacement(w1: np.ndarray, w2: np.ndarray) -> float:
    """Clamped fp64 arccos angular displacement (radians) between two weight matrices."""
    n1 = float(np.linalg.norm(w1))
    n2 = float(np.linalg.norm(w2))
    if n1 <= 1e-30 or n2 <= 1e-30:
        return 0.0
    cos = float(np.sum(w1 * w2) / (n1 * n2))
    cos = max(-1.0, min(1.0, cos))
    return float(math.acos(cos))


def _compute_interval_angles(
    mats_a: dict[str, np.ndarray], mats_b: dict[str, np.ndarray]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in ("W_out", "W1"):
        if key in mats_a and key in mats_b and mats_a[key].shape == mats_b[key].shape:
            out[key] = _angular_displacement(mats_a[key], mats_b[key])
    for lname in ("L3", "L6", "L9", "L12"):
        sub = [
            _angular_displacement(mats_a[k], mats_b[k])
            for k in mats_a
            if k.startswith(f"{lname}:") and k in mats_b and mats_a[k].shape == mats_b[k].shape
        ]
        if sub:
            out[lname] = float(np.mean(sub))
    if "W_out" in out and "L12" in out and out["L12"] > 1e-12:
        out["ratio_W_out_to_L12"] = out["W_out"] / out["L12"]
    if "W_out" in out and "L9" in out and out["L9"] > 1e-12:
        out["ratio_W_out_to_L9"] = out["W_out"] / out["L9"]
    return out


def _patch_spike_stats_from_emb(emb_path: str) -> dict[str, Any] | None:
    try:
        local = hf_hub_download(EMB_REPO, emb_path, repo_type="dataset")
        d = load_file(local)
        key = "val/patch_norm_l12_pre_ln" if "val/patch_norm_l12_pre_ln" in d else "test/patch_norm_l12_pre_ln"
        if key not in d:
            return None
        pn = d[key].astype(np.float64)  # (N, P)
        # Match PyTorch lower median at index (P - 1) // 2 used in benchmarks/vision/forensics.py:111
        mid_idx = (pn.shape[1] - 1) // 2
        med = np.partition(pn, mid_idx, axis=1)[:, mid_idx]
        mx = np.max(pn, axis=1)
        ratios = mx / np.maximum(med, 1e-12)
        return {
            "n_images": int(pn.shape[0]),
            "mean_max_over_p50": float(np.mean(ratios)),
            "p95_max_over_p50": float(np.percentile(ratios, 95)),
            "max_max_over_p50": float(np.max(ratios)),
            "n_gt_3x": int(np.sum(ratios > 3.0)),
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _discover_runs(api: HfApi) -> dict[str, dict[str, Any]]:
    files = api.list_repo_files(CKPT_REPO, repo_type="model")
    runs: dict[str, dict[str, Any]] = {}
    for f in files:
        if not f.endswith("model.safetensors"):
            continue
        m_traj = re.match(r"^(.+)/trajectory/ep(\d+)/model\.safetensors$", f)
        if m_traj:
            run_id = m_traj.group(1)
            ep = int(m_traj.group(2))
            runs.setdefault(run_id, {"final": None, "trajectory": {}})["trajectory"][ep] = f
        else:
            run_id = f.rsplit("/model.safetensors", 1)[0]
            runs.setdefault(run_id, {"final": None, "trajectory": {}})["final"] = f
    return runs


def _classify_run(run_id: str) -> tuple[str, str, int]:
    """Return (cohort, loss_tag, seed)."""
    m_seed = re.search(r"-s(\d+)$", run_id)
    seed = int(m_seed.group(1)) if m_seed else -1
    base = re.sub(r"-s\d+$", "", run_id)
    if run_id.startswith("galaxy10-"):
        return "galaxy10_bn_b256", base.removeprefix("galaxy10-"), seed
    if run_id.startswith("imagenette-ln-and-small-batch/ln-b256-"):
        return "imagenette_ln_b256", base.removeprefix("imagenette-ln-and-small-batch/ln-b256-"), seed
    if run_id.startswith("imagenette-ln-and-small-batch/ln-b32-"):
        return "imagenette_ln_b32", base.removeprefix("imagenette-ln-and-small-batch/ln-b32-"), seed
    if run_id.startswith("imagenette-"):
        return "imagenette_bn_b256", base.removeprefix("imagenette-"), seed
    return "other", base, seed


def _emb_path_for_run(run_id: str) -> str | None:
    if run_id.startswith("galaxy10-"):
        return f"galaxy10-400ep/{run_id.removeprefix('galaxy10-')}/fp32-v1/core.safetensors"
    if run_id.startswith("imagenette-ln-and-small-batch/"):
        return f"{run_id}/fp32-v1/core.safetensors"
    if run_id.startswith("imagenette-"):
        return f"imagenette-400ep/{run_id.removeprefix('imagenette-')}/fp32-v1/core.safetensors"
    return None


def run_audit(*, max_runs: int | None = None, skip_patch_banks: bool = False) -> dict[str, Any]:
    api = HfApi()
    discovered = _discover_runs(api)
    run_ids = sorted(discovered.keys())
    if max_runs is not None:
        run_ids = run_ids[:max_runs]

    results: dict[str, Any] = {}
    for idx, run_id in enumerate(run_ids, 1):
        info = discovered[run_id]
        cohort, loss_tag, seed = _classify_run(run_id)
        print(f"[{idx}/{len(run_ids)}] Auditing {run_id} (cohort={cohort}, n_traj={len(info['trajectory'])})", flush=True)

        final_ep = 200 if cohort == "imagenette_ln_b32" else (0 if "random-init" in loss_tag else 400)
        if info["final"] is not None:
            cfg_rel = info["final"].rsplit("model.safetensors", 1)[0] + "config.json"
            try:
                cfg_local = hf_hub_download(CKPT_REPO, cfg_rel, repo_type="model")
                cfg_ep = json.loads(Path(cfg_local).read_text()).get("metadata", {}).get("epoch")
                if cfg_ep is not None:
                    final_ep = int(cfg_ep)
            except Exception:
                pass
        ep_to_file: dict[int, str] = dict(info["trajectory"])
        if info["final"] is not None:
            ep_to_file[final_ep] = info["final"]

        epochs_sorted = sorted(ep_to_file.keys())
        ep_metrics: dict[str, Any] = {}
        ep_mats: dict[int, dict[str, np.ndarray]] = {}
        for ep in epochs_sorted:
            local = hf_hub_download(CKPT_REPO, ep_to_file[ep], repo_type="model")
            st = load_file(local)
            met, mats = _extract_checkpoint_metrics(st)
            ep_metrics[str(ep)] = met
            ep_mats[ep] = mats

        intervals: dict[str, Any] = {}
        for ep_a, ep_b in zip(epochs_sorted, epochs_sorted[1:], strict=False):
            intervals[f"{ep_a}->{ep_b}"] = _compute_interval_angles(ep_mats[ep_a], ep_mats[ep_b])

        patch_stats = None
        if not skip_patch_banks:
            emb_p = _emb_path_for_run(run_id)
            if emb_p is not None:
                patch_stats = _patch_spike_stats_from_emb(emb_p)

        results[run_id] = {
            "cohort": cohort,
            "loss_tag": loss_tag,
            "seed": seed,
            "final_epoch": final_ep,
            "epochs": epochs_sorted,
            "per_epoch": ep_metrics,
            "intervals": intervals,
            "patch_pre_ln": patch_stats,
        }

    # Descriptive cross-loss Spearman correlations on trained ImageNette BN ep400 checkpoints (excluding random-init).
    bn_trained = [
        (rid, r)
        for rid, r in results.items()
        if r["cohort"] == "imagenette_bn_b256"
        and "random-init" not in r["loss_tag"]
        and isinstance(r["patch_pre_ln"], dict)
        and "mean_max_over_p50" in r["patch_pre_ln"]
    ]
    correlations: dict[str, Any] = {"n_runs": len(bn_trained), "note": "Descriptive Spearman rho on trained ImageNette BN ep400 runs (random-init excluded)."}
    if len(bn_trained) >= 4:
        w_out_frob = [r["per_epoch"][str(r["final_epoch"])]["proj_weights"]["W_out"]["frob_norm"] for _, r in bn_trained]
        w_out_srank = [r["per_epoch"][str(r["final_epoch"])]["proj_weights"]["W_out"]["stable_rank"] for _, r in bn_trained]
        bn_gamma = [
            r["per_epoch"][str(r["final_epoch"])]["proj_norms"].get("norm2", r["per_epoch"][str(r["final_epoch"])]["proj_norms"].get("norm1", {})).get("gamma_rms", np.nan)
            for _, r in bn_trained
        ]
        patch_mean_r = [r["patch_pre_ln"]["mean_max_over_p50"] for _, r in bn_trained]
        patch_max_r = [r["patch_pre_ln"]["max_max_over_p50"] for _, r in bn_trained]
        patch_gt3 = [r["patch_pre_ln"]["n_gt_3x"] for _, r in bn_trained]
        for xname, xs in (("W_out_frob", w_out_frob), ("W_out_stable_rank", w_out_srank), ("last_BN_gamma_rms", bn_gamma)):
            for yname, ys in (("patch_mean_max_p50", patch_mean_r), ("patch_max_max_p50", patch_max_r), ("patch_n_gt_3x", patch_gt3)):
                mask = [not (np.isnan(a) or np.isnan(b)) for a, b in zip(xs, ys, strict=False)]
                xa = [a for a, m in zip(xs, mask, strict=False) if m]
                ya = [b for b, m in zip(ys, mask, strict=False) if m]
                if len(xa) >= 4:
                    rho, pval = spearmanr(xa, ya)
                    correlations[f"{xname}_vs_{yname}"] = {"rho": float(rho), "p_descriptive": float(pval), "n": len(xa)}

    return {
        "ckpt_repo": CKPT_REPO,
        "emb_repo": EMB_REPO,
        "n_runs": len(results),
        "runs": results,
        "imagenette_bn_descriptive_correlations": correlations,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--skip-patch-banks", action="store_true")
    args = parser.parse_args(argv)
    payload = run_audit(max_runs=args.max_runs, skip_patch_banks=args.skip_patch_banks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {args.out} ({payload['n_runs']} runs)")


if __name__ == "__main__":
    main()
