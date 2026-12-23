#!/usr/bin/env python3
"""Zero-PyTorch CPU analysis reproducing headline Vision & Text SSL findings via benchmarks.bank.

Requires ONLY lightweight CPU dependencies (``pip install --group analysis`` — zero PyTorch):
    python benchmarks/examples/cpu_analysis.py --experiments imagenette-400ep galaxy10-400ep text-paramfree-sweep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from benchmarks.bank import list_extractions, list_runs, load
from benchmarks.common.artifacts import ensure_hf_file, load_manifest
from benchmarks.common.runtime import compute_rankme_and_pr

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "manifests" / "artifacts.json"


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


def _csls_r10(queries: np.ndarray, gallery: np.ndarray, *, csls_k: int = 10, top_k: int = 10) -> float:
    q = _l2_normalize(queries)
    g = _l2_normalize(gallery)
    n = q.shape[0]
    sims = q @ g.T
    k_csls = min(csls_k, n)
    r_q = np.partition(sims, kth=n - k_csls, axis=1)[:, -k_csls:].mean(axis=1, keepdims=True)
    r_g = np.partition(sims, kth=n - k_csls, axis=0)[-k_csls:, :].mean(axis=0, keepdims=True)
    csls = 2.0 * sims - r_q - r_g
    k_eff = min(top_k, n)
    topk = np.argpartition(-csls, kth=k_eff - 1, axis=1)[:, :k_eff]
    return float((topk == np.arange(n)[:, None]).any(axis=1).mean())


def _crossmodal_ridge_r10(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> float:
    xf, yf = _l2_normalize(x_fit), _l2_normalize(y_fit)
    xv, yv = _l2_normalize(x_val), _l2_normalize(y_val)
    xt, yt = _l2_normalize(x_test), _l2_normalize(y_test)
    best_a, best_s = 10.0, -1.0
    for a in (0.1, 1.0, 10.0, 100.0, 1000.0):
        reg = Ridge(alpha=a, fit_intercept=True).fit(xf, yf)
        sc = _csls_r10(reg.predict(xv), yv)
        if sc > best_s:
            best_s, best_a = sc, a
    reg = Ridge(alpha=best_a, fit_intercept=True).fit(xf, yf)
    return _csls_r10(reg.predict(xt), yt)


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


def _load_frozen_anchors(cache_dir: Path | None = None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    m = load_manifest(MANIFEST_PATH)["text_datasets"]["frozen_anchors"]
    pa = ensure_hf_file(
        m["repo_id"],
        "ts_anchors_split_a.npz",
        repo_type="dataset",
        revision=m["revision"],
        expected_sha256=m["file_sha256"]["ts_anchors_split_a.npz"],
        cache_dir=cache_dir,
        require_sha256=True,
        anonymous=True,
    )
    pb = ensure_hf_file(
        m["repo_id"],
        "ts_anchors_split_b.npz",
        repo_type="dataset",
        revision=m["revision"],
        expected_sha256=m["file_sha256"]["ts_anchors_split_b.npz"],
        cache_dir=cache_dir,
        require_sha256=True,
        anonymous=True,
    )
    da = np.load(pa, allow_pickle=False)
    db = np.load(pb, allow_pickle=False)
    return {k: da[k] for k in da.files if "anchors" in k}, {k: db[k] for k in db.files if "anchors" in k}


def analyze_text_run(
    run_ref: str,
    *,
    anchors_a: dict[str, np.ndarray],
    anchors_b: dict[str, np.ndarray],
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    h = load(run_ref, cache_dir=cache_dir)
    r10_a_canon = _crossmodal_ridge_r10(
        h["split_a_fit/cls_last"],
        anchors_a["fit_anchors"],
        h["split_a_val/cls_last"],
        anchors_a["val_anchors"],
        h["split_a_test_canonical/cls_last"],
        anchors_a["test_anchors"],
    )
    r10_b_canon = _crossmodal_ridge_r10(
        h["split_b_fit/cls_last"],
        anchors_b["fit_anchors"],
        h["split_b_val/cls_last"],
        anchors_b["val_anchors"],
        h["split_b_test_canonical/cls_last"],
        anchors_b["test_anchors"],
    )
    pure_text_cross = _csls_r10(h["split_a_test_seen/cls_last"], h["split_a_test_unseen_lex/cls_last"])
    geom_bb = compute_rankme_and_pr(h["split_a_test_canonical/cls_last"])
    has_proj = "split_a_test_canonical/proj_z" in h.keys()
    proj_rankme = (
        round(compute_rankme_and_pr(h["split_a_test_canonical/proj_z"])["rankme"], 1) if has_proj else None
    )
    return {
        "run_ref": run_ref,
        "crossmodal_r10_split_a": round(r10_a_canon, 4),
        "crossmodal_r10_split_b": round(r10_b_canon, 4),
        "pure_text_cross_reg_r10": round(pure_text_cross, 4),
        "bb_rankme": round(geom_bb["rankme"], 1),
        "proj_rankme": proj_rankme,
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

    anchors_a: dict[str, np.ndarray] | None = None
    anchors_b: dict[str, np.ndarray] | None = None
    results: dict[str, list[dict[str, Any]]] = {}

    for exp_id in sorted(by_exp):
        refs = by_exp[exp_id]
        if args.max_runs_per_exp is not None:
            refs = refs[: int(args.max_runs_per_exp)]
        exp_rows: list[dict[str, Any]] = []
        is_vision = exp_id.startswith(("imagenette", "galaxy10"))
        if not is_vision and anchors_a is None:
            anchors_a, anchors_b = _load_frozen_anchors(cache_dir=args.cache_dir)

        for r in refs:
            if is_vision:
                row = analyze_vision_run(
                    r,
                    include_cw=not bool(args.no_cw),
                    include_layer_sweep=not bool(args.no_layer_sweep),
                    cache_dir=args.cache_dir,
                )
            else:
                assert anchors_a is not None and anchors_b is not None
                row = analyze_text_run(r, anchors_a=anchors_a, anchors_b=anchors_b, cache_dir=args.cache_dir)
            exp_rows.append(row)
            print(json.dumps(row), flush=True)
        results[exp_id] = exp_rows

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
