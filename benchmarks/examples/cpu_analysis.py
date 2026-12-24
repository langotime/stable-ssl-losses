#!/usr/bin/env python3
"""Zero-PyTorch CPU analysis reproducing headline Vision & Text SSL findings via benchmarks.bank.

Requires ONLY lightweight CPU dependencies (``pip install --group analysis`` — zero PyTorch):
    python -m benchmarks.examples.cpu_analysis --experiments imagenette-400ep galaxy10-400ep text-paramfree-sweep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from benchmarks.bank import list_extractions, list_runs, load
from benchmarks.common.runtime import compute_rankme_and_pr
from benchmarks.text.dataset import fetch_dataset, load_dataset
from benchmarks.text.replay import score


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return x64 / np.maximum(np.linalg.norm(x64, axis=1, keepdims=True), eps)


def _knn_accuracy(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray, k: int = 20) -> float:
    tr = _l2_normalize(x_train)
    ev = _l2_normalize(x_eval)
    sims = ev @ tr.T
    k_eff = min(k, tr.shape[0])
    topk_idx = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
    topk_sims = np.take_along_axis(sims, topk_idx, axis=1)
    topk_labels = y_train[topk_idx]
    weights = np.exp((topk_sims - topk_sims.max(axis=1, keepdims=True)) / 0.07)
    n_classes = int(max(y_train.max(), y_eval.max())) + 1
    votes = np.zeros((ev.shape[0], n_classes), dtype=np.float64)
    for j in range(k_eff):
        np.add.at(votes, (np.arange(ev.shape[0]), topk_labels[:, j]), weights[:, j])
    return float((votes.argmax(axis=1) == y_eval).mean())


def _ledoit_wolf_cw_whitener(h1: np.ndarray, h2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit 2-crop augmentation-noise covariance C_w with analytical Ledoit-Wolf shrinkage."""
    diff = (np.asarray(h1, dtype=np.float64) - np.asarray(h2, dtype=np.float64)) / np.sqrt(2.0)
    n, d = diff.shape
    cw = (diff.T @ diff) / max(n, 1)
    mu = float(np.trace(cw) / d)
    # Per-sample scatter variance for Ledoit-Wolf shrinkage toward mu * I
    row_norms2 = np.sum(diff**2, axis=1)
    pi_hat = max(float(np.mean(row_norms2**2) - np.sum(cw**2)) / max(n - 1, 1), 0.0)
    delta2 = max(float(np.sum(cw**2) - d * (mu**2)), 1e-30)
    alpha = float(np.clip(pi_hat / delta2, 0.0, 1.0))
    cw_shrunk = (1.0 - alpha) * cw + alpha * mu * np.eye(d, dtype=np.float64)
    evals, evecs = np.linalg.eigh(cw_shrunk)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, 1e-6 * max(mu, 1e-12)))
    w_mat = (evecs * inv_sqrt[None, :]) @ evecs.T
    mean_tr = 0.5 * (np.asarray(h1, dtype=np.float64).mean(axis=0) + np.asarray(h2, dtype=np.float64).mean(axis=0))
    return mean_tr, w_mat


def analyze_vision_run(
    run_ref: str,
    *,
    include_cw: bool = True,
    include_layer_sweep: bool = True,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    h = load(run_ref, cache_dir=cache_dir)
    keys = set(h.keys())
    eval_split = "val" if any(k.startswith("val/") for k in keys) else "test"
    y_tr = h.y("train")
    y_ev = h.y(eval_split)

    # Concatenate last4 CLS tokens (L9..L12 -> 1536d)
    last4_tr = np.concatenate([h[f"train/cls_l{li:02d}_post_ln"] for li in (9, 10, 11, 12)], axis=1)
    last4_ev = np.concatenate([h[f"{eval_split}/cls_l{li:02d}_post_ln"] for li in (9, 10, 11, 12)], axis=1)

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(last4_tr)
    x_ev_s = scaler.transform(last4_ev)
    clf = LogisticRegression(C=0.1, max_iter=500, random_state=42)
    clf.fit(x_tr_s, y_tr)
    preds = clf.predict(x_ev_s)
    l2_acc = float(accuracy_score(y_ev, preds))
    l2_f1 = float(f1_score(y_ev, preds, average="macro"))

    knn_raw = _knn_accuracy(last4_tr, y_tr, last4_ev, y_ev)
    knn_zstd = _knn_accuracy(x_tr_s, y_tr, x_ev_s, y_ev)

    knn_cw: float | None = None
    if include_cw and "crops.safetensors" in h.extraction["files"]:
        # L12 2-crop C_w whitening (384x384, < 0.3s on CPU)
        c12 = h["train/two_crop_cls_l12_post_ln"]  # (N, 2, 384)
        mu_c, w_mat = _ledoit_wolf_cw_whitener(c12[:, 0], c12[:, 1])
        l12_tr = (np.asarray(h["train/cls_l12_post_ln"], dtype=np.float64) - mu_c) @ w_mat
        l12_ev = (np.asarray(h[f"{eval_split}/cls_l12_post_ln"], dtype=np.float64) - mu_c) @ w_mat
        knn_cw = _knn_accuracy(l12_tr, y_tr, l12_ev, y_ev)

    pre_norms = h[f"{eval_split}/patch_norm_l12_pre_ln"]  # (N_ev, P)
    ratios = pre_norms.max(axis=1) / np.maximum(np.median(pre_norms, axis=1), 1e-8)
    spikes_gt_3x = int((ratios > 3.0).sum())
    geom_l12 = compute_rankme_and_pr(h[f"{eval_split}/cls_l12_post_ln"])

    layer_sweep: dict[str, dict[str, float]] | None = None
    if include_layer_sweep:
        layer_sweep = {}
        for li in (3, 6, 9, 12):
            tr_k = f"train/cls_l{li:02d}_post_ln"
            ev_k = f"{eval_split}/cls_l{li:02d}_post_ln"
            if tr_k not in keys or ev_k not in keys:
                continue
            lx_tr = h[tr_k]
            lx_ev = h[ev_k]
            l_scaler = StandardScaler()
            lx_tr_s = l_scaler.fit_transform(lx_tr)
            lx_ev_s = l_scaler.transform(lx_ev)
            l_clf = LogisticRegression(C=0.1, max_iter=500, random_state=42)
            l_clf.fit(lx_tr_s, y_tr)
            l_preds = l_clf.predict(lx_ev_s)
            l_geom = compute_rankme_and_pr(lx_ev)
            layer_sweep[f"L{li}"] = {
                "linear_l2_acc": round(float(accuracy_score(y_ev, l_preds)), 4),
                "linear_l2_macro_f1": round(float(f1_score(y_ev, l_preds, average="macro")), 4),
                "knn_raw": round(_knn_accuracy(lx_tr, y_tr, lx_ev, y_ev), 4),
                "knn_zstd": round(_knn_accuracy(lx_tr_s, y_tr, lx_ev_s, y_ev), 4),
                "rankme": round(float(l_geom["rankme"]), 1),
                "pr_c": round(float(l_geom["pr_c"]), 1),
            }

    out: dict[str, Any] = {
        "run_ref": run_ref,
        "eval_split": eval_split,
        "linear_l2_last4_acc": round(l2_acc, 4),
        "linear_l2_last4_macro_f1": round(l2_f1, 4),
        "knn_raw_last4": round(knn_raw, 4),
        "knn_zstd_last4": round(knn_zstd, 4),
        "knn_cw_l12": round(knn_cw, 4) if knn_cw is not None else None,
        "pre_ln_spikes_gt_3x": spikes_gt_3x,
        "l12_rankme": round(geom_l12["rankme"], 1),
        "l12_pr_c": round(geom_l12["pr_c"], 1),
    }
    if layer_sweep is not None:
        out["layer_sweep"] = layer_sweep
    return out


def analyze_text_run(
    run_ref: str,
    *,
    rows: dict,
    anchors: dict,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    h = load(run_ref, cache_dir=cache_dir)
    if h.split_name != "synthetic-text" or any(
        h.ids(s) != [q["key"] for q in rows[s]] for s in ("fit", "val", "test")
    ):
        raise ValueError("Incorrect text evaluation rows")
    config = h.run["resolved_config"]
    result = score(
        rows,
        anchors,
        {k: h[k] for k in h.keys()},
        projector=None if config["loss_name"] == "mlm_only" else config["proj_out_dim"],
        width=384 if config["model_mode"] == "scratch_small" else 768,
        sensitivity=True,
    )
    extended = result["technical_to_mantis_extended"]
    return {
        "run_ref": run_ref,
        "dataset": h.split_name,
        "extended_r10": extended["r_at_10"],
        "extended_alpha": extended["alpha"],
        "extended_boundary": bool(extended["boundary"]),
        "technical_to_mantis_r10": result["technical_to_mantis"]["r_at_10"],
        "technical_to_plain_r10": result["technical_to_plain"]["r_at_10"],
        "bb_rankme": result["geometry"]["rankme"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-PyTorch CPU replay over Hugging Face Embedding Bank.")
    parser.add_argument("--experiments", nargs="*", default=None, help="Filter to specific experiment IDs")
    parser.add_argument("--max-runs-per-exp", type=int, default=None, help="Cap runs evaluated per experiment")
    parser.add_argument("--no-cw", action="store_true", help="Skip 2-crop C_w whitening download for faster vision preview")
    parser.add_argument("--no-layer-sweep", action="store_true", help="Skip L3/L6/L9/L12 per-layer Vision readout sweep")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    all_exts = list_extractions()
    by_exp: dict[str, list[str]] = {}
    for ref in all_exts:
        exp_id, run_id, _ = ref.split("/")
        if args.experiments and exp_id not in args.experiments:
            continue
        by_exp.setdefault(exp_id, []).append(f"{exp_id}/{run_id}")

    if not by_exp:
        print(f"No published extractions matched (total runs in catalog: {len(list_runs())}).")
        return 0

    text_data = None
    results: dict[str, list[dict[str, Any]]] = {}

    for exp_id in sorted(by_exp):
        refs = by_exp[exp_id]
        if args.max_runs_per_exp is not None:
            refs = refs[: int(args.max_runs_per_exp)]
        exp_rows: list[dict[str, Any]] = []
        is_vision = exp_id.startswith(("imagenette", "galaxy10"))
        if not is_vision and text_data is None:
            text_data = load_dataset(fetch_dataset(cache_dir=args.cache_dir))

        for r in refs:
            if is_vision:
                row = analyze_vision_run(
                    r,
                    include_cw=not bool(args.no_cw),
                    include_layer_sweep=not bool(args.no_layer_sweep),
                    cache_dir=args.cache_dir,
                )
            else:
                assert text_data is not None
                row = analyze_text_run(
                    r, rows=text_data[0], anchors=text_data[1], cache_dir=args.cache_dir
                )
            exp_rows.append(row)
            print(json.dumps(row), flush=True)
        results[exp_id] = exp_rows

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
