"""Zero-PyTorch CPU benchmark auditing unimodal alignment proxies across 181 Text + 62 Vision banks.

Usage:
    python -m benchmarks.examples.unimodal_proxies --workers 4 --offline
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file

from benchmarks.analysis.unimodal_proxies import (
    PUBLISHED_EXT_RIDGE_ALPHA_GRID,
    PUBLISHED_ORIG_RIDGE_ALPHA_GRID,
    apply_unimodal_preprocessing,
    cka_rbf_fixed_omega,
    fit_eval_ridge_retrieval,
    mutual_knn_with_tie_diag,
    rank_agreement_stats,
    unbiased_linear_cka,
    unimodal_aug_gap_proxy,
    unimodal_ccpr_proxy,
    unimodal_infonce_proxy,
    unimodal_mmse_lw_proxy,
    unimodal_trivial_baselines,
)
from benchmarks.bank import load as load_bank

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REF_DIR = REPO_ROOT / "benchmarks" / "reference"
DEFAULT_HF_CACHE = Path.home() / ".cache" / "stable-ssl-losses" / "hf"

# Explicit proxy -> home loss families excluded in leave-one-loss-family-out (LOFO) checks
_PROXY_HOME_FAMILIES: dict[str, tuple[str, ...]] = {
    "infonce_raw": ("infonce",),
    "infonce_cent": ("infonce",),
    "infonce_cent_t005": ("infonce",),
    "infonce_cent_t020": ("infonce",),
    "infonce_zca": ("infonce",),
    "infonce_cw": ("infonce",),
    "ccpr_raw": ("cc_pr",),
    "ccpr_cent": ("cc_pr",),
    "mmse_lw": ("mmse_lw", "logdet_snr"),
}

# Exact loss-family grouping for leave-one-loss-family-out (home-advantage) checks
def _loss_family(loss_name: str) -> str:
    s = loss_name.lower()
    if "mmse" in s:
        return "mmse_lw"
    if "logdet" in s:
        return "logdet_snr"
    if "cc_pr" in s or "ccpr" in s:
        return "cc_pr"
    if "infonce" in s:
        return "infonce"
    if "swd" in s:
        return "spherical_log_swd"
    if "spherical" in s and "sigreg" in s:
        return "spherical_log_sigreg"
    if "shared" in s or "gauss" in s:
        return "shared_gaussianization"
    if "visreg" in s:
        return "visreg"
    if "sigreg" in s:
        return "sigreg"
    if "ang" in s or "mmd" in s or "wristband" in s:
        return "angular_log_mmd"
    return s


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_pinned_text_cache(hf_cache: Path) -> tuple[Path, Path, dict[str, dict[str, Any]]]:
    """Resolve exact revisions pinned in benchmarks/manifests/artifacts.json and verify SHA-256."""
    art = json.loads((REPO_ROOT / "benchmarks" / "manifests" / "artifacts.json").read_text())[
        "text_datasets"
    ]["synthetic_text"]
    ds_rev = str(art["revision"])
    ds_manifest_sha = str(art["manifest_sha256"])
    emb_rev = str(art["release"]["revisions"]["dataset"])
    emb_manifest_sha = str(art["release"]["manifest"])

    ds_snap = None
    for name in (
        "datasets--langotime--stable-ssl-losses-text",
        "datasets--langotime--stable-ssl-losses-text-v2",
    ):
        cand = hf_cache / name / "snapshots" / ds_rev
        if (cand / "anchors.npz").exists() and (cand / "manifest.json").exists():
            ds_snap = cand
            break
    emb_snap = None
    for name in (
        "datasets--langotime--stable-ssl-losses-text-embeddings",
        "datasets--langotime--stable-ssl-losses-text-embeddings-v2",
    ):
        cand = hf_cache / name / "snapshots" / emb_rev
        if (cand / "manifest.json").exists():
            emb_snap = cand
            break
    if ds_snap is None:
        raise FileNotFoundError(
            f"Missing pinned text dataset snapshot revision {ds_rev} under {hf_cache}"
        )
    if _sha256_file(ds_snap / "manifest.json") != ds_manifest_sha:
        raise RuntimeError(f"Text dataset manifest SHA-256 mismatch at {ds_snap / 'manifest.json'}")
    if emb_snap is None:
        raise FileNotFoundError(
            f"Missing pinned text embeddings snapshot revision {emb_rev} under {hf_cache}"
        )
    if _sha256_file(emb_snap / "manifest.json") != emb_manifest_sha:
        raise RuntimeError(
            f"Text embeddings manifest SHA-256 mismatch at {emb_snap / 'manifest.json'}"
        )

    emb_manifest = json.loads((emb_snap / "manifest.json").read_text())
    entries = emb_manifest.get("entries", {})
    if not isinstance(entries, dict) or not entries:
        raise RuntimeError(f"Unexpected text embeddings manifest schema at {emb_snap / 'manifest.json'}")
    return ds_snap, emb_snap, entries


def _load_test_scopes(ds_snap: Path) -> np.ndarray:
    scopes: list[str] = []
    with (ds_snap / "groups.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") == "test":
                scopes.append(str(row.get("scope", "")))
    return np.asarray(scopes, dtype=object)


def _eval_one_text_bank(args: tuple[str, dict[str, str], str, str, str]) -> list[dict[str, Any]]:
    ref, meta, sf_path_str, expected_sha256, ds_snap_str = args
    sf_path = Path(sf_path_str)
    if expected_sha256 and _sha256_file(sf_path) != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for text bank {ref}: {sf_path}")
    ds_snap = Path(ds_snap_str)
    anc = np.load(ds_snap / "anchors.npz")
    m_fit = anc["fit_mantis"].astype(np.float64)
    m_val = anc["val_mantis"].astype(np.float64)
    m_test = anc["test_mantis"].astype(np.float64)
    m_mu = m_fit.mean(axis=0, keepdims=True)
    m_test_c = m_test - m_mu

    f_fit = anc["fit_fft"].astype(np.float64)
    f_val = anc["val_fft"].astype(np.float64)
    f_test = anc["test_fft"].astype(np.float64)
    scopes_test = _load_test_scopes(ds_snap)

    d = load_file(sf_path_str)
    out_rows: list[dict[str, Any]] = []
    layers = ("layer4", "layer8", "layer12", "projection")

    for layer in layers:
        k_f0, k_f1 = f"fit.0.{layer}", f"fit.1.{layer}"
        k_v0, k_v1 = f"val.0.{layer}", f"val.1.{layer}"
        k_t0, k_t1 = f"test.0.{layer}", f"test.1.{layer}"
        if k_f0 not in d or k_v0 not in d or k_t0 not in d:
            continue

        fit_v = np.stack([d[k_f0].astype(np.float64), d[k_f1].astype(np.float64)], axis=0)
        val_v = np.stack([d[k_v0].astype(np.float64), d[k_v1].astype(np.float64)], axis=0)
        test_v = np.stack([d[k_t0].astype(np.float64), d[k_t1].astype(np.float64)], axis=0)

        # Strictly unimodal preprocessing fit ONLY on fit_v, evaluated on val_v (zero test leakage)
        val_raw = val_v
        val_cent, _ = apply_unimodal_preprocessing(val_v, preprocessing="centered", fit_views=fit_v)
        val_zca, _ = apply_unimodal_preprocessing(
            val_v, preprocessing="tikhonov_zca", fit_views=fit_v, zca_eta=0.7
        )
        val_cw, cw_meta = apply_unimodal_preprocessing(
            val_v, preprocessing="cw_whiten", fit_views=fit_v
        )

        # Also transform test_v[0] with fit-only centering for centered cross-modal mkNN/CKA
        mu_fit = fit_v.mean(axis=(0, 1), keepdims=True)
        test_x0_raw = test_v[0]
        test_x0_cent = test_x0_raw - mu_fit[0]

        # Unimodal proxies on VAL (zero test leakage)
        in_raw = unimodal_infonce_proxy(val_raw, tau=0.1)
        in_cent = unimodal_infonce_proxy(val_cent, tau=0.1)
        in_zca = unimodal_infonce_proxy(val_zca, tau=0.1)
        in_cw = unimodal_infonce_proxy(val_cw, tau=0.1)
        in_cent_t005 = unimodal_infonce_proxy(val_cent, tau=0.05) if layer == "layer12" else None
        in_cent_t020 = unimodal_infonce_proxy(val_cent, tau=0.2) if layer == "layer12" else None

        cc_raw = unimodal_ccpr_proxy(val_raw, floor="exact_b1")
        cc_cent = unimodal_ccpr_proxy(val_cent, floor="exact_b1")
        mmse = unimodal_mmse_lw_proxy(val_raw)
        ag_raw = unimodal_aug_gap_proxy(val_raw, omega=1.0)
        ag_cent = unimodal_aug_gap_proxy(val_cent, omega=1.0)
        triv = unimodal_trivial_baselines(val_raw)

        # Cross-modal targets on TEST (exact published Ridge protocol from benchmarks/text/paired.py)
        ridge_m_orig = fit_eval_ridge_retrieval(
            fit_v[0], val_v[0], test_v[0], m_fit, m_val, m_test,
            alpha_grid=PUBLISHED_ORIG_RIDGE_ALPHA_GRID, scopes_test=scopes_test,
        )
        ridge_m_ext = fit_eval_ridge_retrieval(
            fit_v[0], val_v[0], test_v[0], m_fit, m_val, m_test,
            alpha_grid=PUBLISHED_EXT_RIDGE_ALPHA_GRID, scopes_test=scopes_test,
        )
        ridge_fft = fit_eval_ridge_retrieval(
            fit_v[0], val_v[0], test_v[0], f_fit, f_val, f_test,
            alpha_grid=PUBLISHED_ORIG_RIDGE_ALPHA_GRID, scopes_test=scopes_test,
        )

        mknn10_raw, ties10 = mutual_knn_with_tie_diag(test_x0_raw, m_test, k=10)
        mknn50_raw, ties50 = mutual_knn_with_tie_diag(test_x0_raw, m_test, k=50)
        mknn50_cent, _ = mutual_knn_with_tie_diag(test_x0_cent, m_test_c, k=50)
        cka_rbf_raw = cka_rbf_fixed_omega(test_x0_raw, m_test, omega=1.0)
        cka_rbf_cent = cka_rbf_fixed_omega(test_x0_cent, m_test_c, omega=1.0)
        cka_lin_unb = unbiased_linear_cka(test_x0_cent, m_test_c)

        # Reuse 5-axis classification accuracy from task_vs_modality CSV (for layer4/8/12)
        clf_col = {
            "layer4": "clf_tech_l4_zstd_acc_all_pct",
            "layer8": "clf_tech_l8_zstd_acc_all_pct",
            "layer12": "clf_tech_l12_zstd_acc_all_pct",
        }.get(layer, "")
        clf_acc = float(meta[clf_col]) if (clf_col and meta.get(clf_col, "") != "") else float("nan")

        out_rows.append(
            {
                "reference": ref,
                "regime": meta["regime"],
                "arm": meta["arm"],
                "control": meta["control"],
                "seed": meta["seed"],
                "loss": meta["loss"],
                "loss_family": _loss_family(meta["loss"]),
                "normalization": meta["normalization"],
                "batch": meta["batch"],
                "width": meta["width"],
                "steps": meta["steps"],
                "layer": layer,
                "representation_space": "projector_Z" if layer == "projection" else "encoder_H",
                "dim": int(val_v.shape[2]),
                # Proxies on val (0 TS pairs)
                "val_infonce_raw": in_raw["loss"],
                "val_infonce_cent": in_cent["loss"],
                "val_infonce_zca": in_zca["loss"],
                "val_infonce_cw": in_cw["loss"],
                "val_infonce_cent_t005": in_cent_t005["loss"] if in_cent_t005 else float("nan"),
                "val_infonce_cent_t020": in_cent_t020["loss"] if in_cent_t020 else float("nan"),
                "val_ccpr_raw": cc_raw["ccpr"],
                "val_ccpr_cent": cc_cent["ccpr"],
                "val_mmse_lw": mmse["mmse_lw"],
                "val_aug_gap_raw": ag_raw["aug_gap_ratio"],
                "val_aug_gap_cent": ag_cent["aug_gap_ratio"],
                "val_sigma_x_raw": ag_raw["sigma_x"],
                "val_sigma_x_cent": ag_cent["sigma_x"],
                "val_cw_alpha_lw": cw_meta.get("cw_alpha_lw", float("nan")),
                # Trivial baselines on val (RankMe uses singular values matching runtime.py)
                "val_rankme": triv["rankme"],
                "val_rankme_cent": triv["rankme_cent"],
                "val_pr": triv["pr"],
                "val_pos_cos_raw": triv["pos_cos_mean"],
                # Downstream test targets
                "test_mantis_orig_r10_pct": 100.0 * ridge_m_orig["r10_all"],
                "test_mantis_orig_fam_r10_pct": 100.0 * ridge_m_orig["r10_fam"],
                "test_mantis_orig_nov_r10_pct": 100.0 * ridge_m_orig["r10_nov"],
                "test_mantis_ext_r10_pct": 100.0 * ridge_m_ext["r10_all"],
                "test_mantis_ext_fam_r10_pct": 100.0 * ridge_m_ext["r10_fam"],
                "test_mantis_ext_nov_r10_pct": 100.0 * ridge_m_ext["r10_nov"],
                "test_fft_orig_r10_pct": 100.0 * ridge_fft["r10_all"],
                "test_fft_orig_nov_r10_pct": 100.0 * ridge_fft["r10_nov"],
                "test_mknn10_raw": mknn10_raw,
                "test_mknn50_raw": mknn50_raw,
                "test_mknn50_cent": mknn50_cent,
                "test_mknn50_tie_frac": ties50,
                "test_cka_rbf_w1_raw": cka_rbf_raw,
                "test_cka_rbf_w1_cent": cka_rbf_cent,
                "test_unbiased_lin_cka": cka_lin_unb,
                "test_clf_5axis_acc_pct": clf_acc,
            }
        )
    return out_rows


def _eval_one_vision_bank(args: tuple[str, dict[str, str], bool]) -> list[dict[str, Any]]:
    run_ref, meta, offline = args
    h = load_bank(run_ref, offline=offline)
    crops_path = h._resolve_file("crops.safetensors")

    with safe_open(str(crops_path), framework="numpy") as f_crops:
        crop_l12 = f_crops.get_tensor("train/two_crop_cls_l12_post_ln")  # (N_tr, 2, 384)
        crop_last4 = np.concatenate(
            [f_crops.get_tensor(f"train/two_crop_cls_l{li:02d}_post_ln") for li in (9, 10, 11, 12)],
            axis=2,
        )  # (N_tr, 2, 1536)

    # Strictly zero-label deterministic unstratified half-split and N=2048 evaluation subsample
    n_tr = int(crop_l12.shape[0])
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_tr)
    half = n_tr // 2
    fit_half = np.sort(perm[:half])
    eval_half = np.sort(perm[half:])
    if len(eval_half) > 2048:
        sub_idx = np.sort(rng.choice(len(eval_half), size=2048, replace=False))
    else:
        sub_idx = np.arange(len(eval_half))

    out_rows: list[dict[str, Any]] = []
    for rep_name, crop_arr in (("l12", crop_l12), ("last4", crop_last4)):
        # Transpose to (V=2, N, D)
        fit_v = np.transpose(crop_arr[fit_half], (1, 0, 2)).astype(np.float64)
        ev_v = np.transpose(crop_arr[eval_half][sub_idx], (1, 0, 2)).astype(np.float64)

        ev_raw = ev_v
        ev_cent, _ = apply_unimodal_preprocessing(ev_v, preprocessing="centered", fit_views=fit_v)
        ev_zca, _ = apply_unimodal_preprocessing(
            ev_v, preprocessing="tikhonov_zca", fit_views=fit_v, zca_eta=0.7
        )
        ev_cw, cw_meta = apply_unimodal_preprocessing(
            ev_v, preprocessing="cw_whiten", fit_views=fit_v
        )

        in_raw = unimodal_infonce_proxy(ev_raw, tau=0.1, chunk_size=512)
        in_cent = unimodal_infonce_proxy(ev_cent, tau=0.1, chunk_size=512)
        in_zca = unimodal_infonce_proxy(ev_zca, tau=0.1, chunk_size=512)
        in_cw = unimodal_infonce_proxy(ev_cw, tau=0.1, chunk_size=512)
        cc_raw = unimodal_ccpr_proxy(ev_raw, floor="exact_b1")
        cc_cent = unimodal_ccpr_proxy(ev_cent, floor="exact_b1")
        mmse = unimodal_mmse_lw_proxy(ev_raw)
        ag_raw = unimodal_aug_gap_proxy(ev_raw, omega=1.0, chunk_size=512)
        ag_cent = unimodal_aug_gap_proxy(ev_cent, omega=1.0, chunk_size=512)
        triv = unimodal_trivial_baselines(ev_raw)

        pref = rep_name
        out_rows.append(
            {
                "run_ref": run_ref,
                "experiment": meta["experiment"],
                "regime": meta["regime"],
                "arm": meta["arm"],
                "loss": meta["loss"],
                "loss_family": _loss_family(meta["loss"]),
                "normalization": meta["normalization"],
                "batch": meta["batch"],
                "seed": meta["seed"],
                "is_control": meta["is_control"],
                "rep": rep_name,
                "dim": int(ev_v.shape[2]),
                "n_proxy_eval": int(ev_v.shape[1]),
                # Proxies on disjoint train_eval 50% crops (N=2048 unstratified zero-label subsample)
                "crop_infonce_raw": in_raw["loss"],
                "crop_infonce_cent": in_cent["loss"],
                "crop_infonce_zca": in_zca["loss"],
                "crop_infonce_cw": in_cw["loss"],
                "crop_ccpr_raw": cc_raw["ccpr"],
                "crop_ccpr_cent": cc_cent["ccpr"],
                "crop_mmse_lw": mmse["mmse_lw"],
                "crop_aug_gap_raw": ag_raw["aug_gap_ratio"],
                "crop_aug_gap_cent": ag_cent["aug_gap_ratio"],
                "crop_sigma_x_raw": ag_raw["sigma_x"],
                "crop_sigma_x_cent": ag_cent["sigma_x"],
                "crop_cw_alpha_lw": cw_meta.get("cw_alpha_lw", float("nan")),
                "crop_rankme": triv["rankme"],
                "crop_rankme_cent": triv["rankme_cent"],
                "crop_pr": triv["pr"],
                "crop_pos_cos_raw": triv["pos_cos_mean"],
                # Held-out semantic targets (from task_vs_modality_vision_runs.csv)
                "heldout_lin_acc_pct": float(meta[f"{pref}_lin_acc_pct"]),
                "heldout_macro_f1_pct": float(meta[f"{pref}_lin_macro_f1_pct"]),
                "heldout_et_cw_map10_pct": float(meta[f"{pref}_et_cw_map10_pct"]),
                "heldout_ee_cw_map10_pct": float(meta[f"{pref}_ee_cw_map10_pct"]),
                # Internal same-sample train-crop diagnostic (strictly separated)
                "internal_crop_cw_r1_pct": float(meta[f"{pref}_crop_cw_full_r1_pct"]),
            }
        )
    return out_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            clean = {}
            for k in fields:
                v = r.get(k, "")
                if isinstance(v, float):
                    clean[k] = "" if not math.isfinite(v) else f"{v:.6f}"
                else:
                    clean[k] = v
            w.writerow(clean)


def _arm_mean_rows(rows: list[dict[str, Any]], key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in rows:
        k = tuple(r[f] for f in key_fields)
        groups.setdefault(k, []).append(r)
    out = []
    for _k, grp in sorted(groups.items()):
        agg: dict[str, Any] = {f: grp[0][f] for f in key_fields}
        agg["loss_family"] = grp[0]["loss_family"]
        agg["n_seeds"] = len(grp)
        for col, val in grp[0].items():
            if isinstance(val, (int, float)) and col not in key_fields:
                vals = [float(g[col]) for g in grp if isinstance(g[col], (int, float)) and math.isfinite(float(g[col]))]
                agg[col] = float(np.mean(vals)) if vals else float("nan")
        out.append(agg)
    return out


def _compute_correlations_table(
    text_rows: list[dict[str, Any]], vision_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    corr_rows: list[dict[str, Any]] = []

    # 1. Text layer12 + projection correlations (trained arms only, controls excluded)
    text_proxies = [
        ("infonce_raw", lambda r: -r["val_infonce_raw"]),
        ("infonce_cent", lambda r: -r["val_infonce_cent"]),
        ("infonce_cent_t005", lambda r: -r["val_infonce_cent_t005"]),
        ("infonce_cent_t020", lambda r: -r["val_infonce_cent_t020"]),
        ("infonce_zca", lambda r: -r["val_infonce_zca"]),
        ("infonce_cw", lambda r: -r["val_infonce_cw"]),
        ("ccpr_raw", lambda r: -r["val_ccpr_raw"]),
        ("ccpr_cent", lambda r: -r["val_ccpr_cent"]),
        ("mmse_lw", lambda r: -r["val_mmse_lw"]),
        ("aug_gap_cent", lambda r: r["val_aug_gap_cent"]),
        ("trivial_rankme", lambda r: r["val_rankme"]),
        ("trivial_rankme_cent", lambda r: r["val_rankme_cent"]),
        ("trivial_pr", lambda r: r["val_pr"]),
        ("trivial_pos_cos", lambda r: r["val_pos_cos_raw"]),
    ]
    text_targets = [
        "test_mantis_orig_r10_pct",
        "test_mantis_ext_r10_pct",
        "test_mantis_ext_nov_r10_pct",
        "test_fft_orig_r10_pct",
        "test_mknn50_raw",
        "test_mknn50_cent",
        "test_cka_rbf_w1_cent",
        "test_clf_5axis_acc_pct",
    ]

    l12_trained = [r for r in text_rows if r["layer"] == "layer12" and r["control"] == ""]
    proj_trained = [r for r in text_rows if r["layer"] == "projection" and r["control"] == ""]
    proj_refs = {r["reference"] for r in proj_trained}
    l12_with_proj = [r for r in l12_trained if r["reference"] in proj_refs]

    text_subsets: list[tuple[str, list[dict[str, Any]]]] = [
        ("descriptive_pooled_trained_l12", l12_trained),
        (
            "descriptive_pooled_noncollapsed_l12",
            [r for r in l12_trained if r["test_clf_5axis_acc_pct"] > 45.0],
        ),
        ("descriptive_pooled_trained_projection", proj_trained),
        ("descriptive_pooled_trained_l12_matched_proj", l12_with_proj),
    ]
    for reg in sorted(set(r["regime"] for r in l12_trained)):
        sub = [r for r in l12_trained if r["regime"] == reg]
        if len(set(r["arm"] for r in sub)) >= 5:
            text_subsets.append((f"regime:{reg}", sub))
            nonc = [r for r in sub if r["test_clf_5axis_acc_pct"] > 45.0]
            if len(set(r["arm"] for r in nonc)) >= 5 and len(nonc) < len(sub):
                text_subsets.append((f"regime:{reg}:noncollapsed", nonc))

    for scope_name, sub in text_subsets:
        arms = _arm_mean_rows(sub, ("regime", "arm"))
        families = sorted(set(a["loss_family"] for a in arms))
        for pname, pfn in text_proxies:
            if pname in ("infonce_cent_t005", "infonce_cent_t020") and "projection" in scope_name:
                continue
            xv = np.array([pfn(a) for a in arms], dtype=np.float64)
            for tname in text_targets:
                yv = np.array([a[tname] for a in arms], dtype=np.float64)
                st = rank_agreement_stats(xv, yv, n_boot=2000, seed=42, bootstrap_min_n=10)
                # Explicit leave-one-loss-family-out check (exclude home family when present)
                home_fams = _PROXY_HOME_FAMILIES.get(pname, ())
                lofo_rho = float("nan")
                if home_fams and any(hf in families for hf in home_fams) and len(families) >= 3:
                    keep = [a for a in arms if a["loss_family"] not in home_fams]
                    if len(keep) >= 4:
                        lofo_rho = rank_agreement_stats(
                            np.array([pfn(a) for a in keep]),
                            np.array([a[tname] for a in keep]),
                            n_boot=0,
                        )["spearman"]
                corr_rows.append(
                    {
                        "modality": "text",
                        "scope": scope_name,
                        "proxy": pname,
                        "target": tname,
                        "n_arms": st["n"],
                        "spearman": st["spearman"],
                        "kendall": st["kendall"],
                        "concordant": st["concordant"],
                        "discordant": st["discordant"],
                        "tied": st["tied"],
                        "loo_min": st["loo_min"],
                        "loo_max": st["loo_max"],
                        "boot_ci_lo": st["boot_ci_lo"],
                        "boot_ci_hi": st["boot_ci_hi"],
                        "lofo_spearman": lofo_rho,
                    }
                )

    # 2. Vision correlations strictly within each homogeneous regime & rep (controls excluded)
    vis_proxies = [
        ("infonce_raw", lambda r: -r["crop_infonce_raw"]),
        ("infonce_cent", lambda r: -r["crop_infonce_cent"]),
        ("infonce_zca", lambda r: -r["crop_infonce_zca"]),
        ("infonce_cw", lambda r: -r["crop_infonce_cw"]),
        ("ccpr_cent", lambda r: -r["crop_ccpr_cent"]),
        ("mmse_lw", lambda r: -r["crop_mmse_lw"]),
        ("aug_gap_cent", lambda r: r["crop_aug_gap_cent"]),
        ("trivial_rankme", lambda r: r["crop_rankme"]),
        ("trivial_rankme_cent", lambda r: r["crop_rankme_cent"]),
        ("trivial_pos_cos", lambda r: r["crop_pos_cos_raw"]),
    ]
    vis_targets = [
        "heldout_lin_acc_pct",
        "heldout_macro_f1_pct",
        "heldout_et_cw_map10_pct",
        "internal_crop_cw_r1_pct",
    ]
    v_trained = [r for r in vision_rows if str(r["is_control"]) == "0"]
    for rep_name in ("last4", "l12"):
        for reg in sorted(set(r["regime"] for r in v_trained)):
            sub = [r for r in v_trained if r["regime"] == reg and r["rep"] == rep_name]
            arms = _arm_mean_rows(sub, ("regime", "arm"))
            if len(arms) < 4:
                continue
            families = sorted(set(a["loss_family"] for a in arms))
            for pname, pfn in vis_proxies:
                xv = np.array([pfn(a) for a in arms], dtype=np.float64)
                for tname in vis_targets:
                    yv = np.array([a[tname] for a in arms], dtype=np.float64)
                    st = rank_agreement_stats(xv, yv, n_boot=2000, seed=42, bootstrap_min_n=10)
                    home_fams = _PROXY_HOME_FAMILIES.get(pname, ())
                    lofo_rho = float("nan")
                    if home_fams and any(hf in families for hf in home_fams) and len(families) >= 3:
                        keep = [a for a in arms if a["loss_family"] not in home_fams]
                        if len(keep) >= 4:
                            lofo_rho = rank_agreement_stats(
                                np.array([pfn(a) for a in keep]),
                                np.array([a[tname] for a in keep]),
                                n_boot=0,
                            )["spearman"]
                    corr_rows.append(
                        {
                            "modality": "vision",
                            "scope": f"{reg}:{rep_name}",
                            "proxy": pname,
                            "target": tname,
                            "n_arms": st["n"],
                            "spearman": st["spearman"],
                            "kendall": st["kendall"],
                            "concordant": st["concordant"],
                            "discordant": st["discordant"],
                            "tied": st["tied"],
                            "loo_min": st["loo_min"],
                            "loo_max": st["loo_max"],
                            "boot_ci_lo": st["boot_ci_lo"],
                            "boot_ci_hi": st["boot_ci_hi"],
                            "lofo_spearman": lofo_rho,
                        }
                    )
    return corr_rows


def _nan_safe_pick(
    ld: dict[str, dict[str, Any]], col: str, *, mode: str
) -> tuple[str | None, bool]:
    """Select best layer among finite candidates; returns (layer_or_None, had_exact_tie)."""
    cands: list[tuple[str, float]] = []
    for lyr in ("layer4", "layer8", "layer12"):
        val = float(ld[lyr][col])
        if math.isfinite(val):
            cands.append((lyr, val))
    if not cands:
        return None, False
    best_val = min(v for _, v in cands) if mode == "min" else max(v for _, v in cands)
    tied = [lyr for lyr, v in cands if abs(v - best_val) <= 1e-12]
    return tied[0], len(tied) > 1


def _arm_cluster_bootstrap_mean_ci(
    deltas_by_arm: list[list[float]], *, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """Arm-clustered bootstrap 95% CI for mean delta across runs (resampling arms with replacement)."""
    n_arms = len(deltas_by_arm)
    if n_arms < 5:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    arm_sums = np.array([float(np.sum(g)) for g in deltas_by_arm], dtype=np.float64)
    arm_cnts = np.array([len(g) for g in deltas_by_arm], dtype=np.float64)
    idx = rng.integers(0, n_arms, size=(n_boot, n_arms))
    boot_means = np.sum(arm_sums[idx], axis=1) / np.sum(arm_cnts[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def _compute_layer_selection_table(text_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Zero-pair val -> test layer selection over {layer4, layer8, layer12} with NaN-safe
    selection and arm-clustered bootstrap 95% CIs on delta vs always_layer12.
    """
    by_ref: dict[str, dict[str, dict[str, Any]]] = {}
    for r in text_rows:
        if r["control"] != "" or r["layer"] not in ("layer4", "layer8", "layer12"):
            continue
        by_ref.setdefault(r["reference"], {})[r["layer"]] = r

    valid_refs = [
        ref for ref, ld in sorted(by_ref.items()) if all(k in ld for k in ("layer4", "layer8", "layer12"))
    ]
    selectors: list[tuple[str, Any]] = [
        ("always_layer12", lambda ld: ("layer12", False)),
        ("always_layer8", lambda ld: ("layer8", False)),
        ("always_layer4", lambda ld: ("layer4", False)),
        ("proxy_infonce_raw", lambda ld: _nan_safe_pick(ld, "val_infonce_raw", mode="min")),
        ("proxy_infonce_cent", lambda ld: _nan_safe_pick(ld, "val_infonce_cent", mode="min")),
        ("proxy_infonce_zca", lambda ld: _nan_safe_pick(ld, "val_infonce_zca", mode="min")),
        ("proxy_infonce_cw", lambda ld: _nan_safe_pick(ld, "val_infonce_cw", mode="min")),
        ("proxy_mmse_lw", lambda ld: _nan_safe_pick(ld, "val_mmse_lw", mode="min")),
        ("proxy_ccpr_cent", lambda ld: _nan_safe_pick(ld, "val_ccpr_cent", mode="min")),
        ("proxy_aug_gap_cent", lambda ld: _nan_safe_pick(ld, "val_aug_gap_cent", mode="max")),
        ("trivial_rankme", lambda ld: _nan_safe_pick(ld, "val_rankme", mode="max")),
        ("trivial_rankme_cent", lambda ld: _nan_safe_pick(ld, "val_rankme_cent", mode="max")),
    ]

    # Note: healthy_l12 / collapsed_or_weak_l12 are retrospective test-conditioned subgroups
    # (defined by test_clf_5axis_acc_pct > 45.0 vs <= 45.0) for post-hoc diagnostics only.
    subsets = [
        ("all_trained", valid_refs),
        ("retro_healthy_l12", [r for r in valid_refs if by_ref[r]["layer12"]["test_clf_5axis_acc_pct"] > 45.0]),
        ("retro_collapsed_or_weak_l12", [r for r in valid_refs if by_ref[r]["layer12"]["test_clf_5axis_acc_pct"] <= 45.0]),
    ]

    out: list[dict[str, Any]] = []
    for sub_name, refs in subsets:
        if not refs:
            continue
        for target_col in ("test_mantis_orig_r10_pct", "test_mantis_ext_r10_pct", "test_clf_5axis_acc_pct"):
            for sel_name, sfn in selectors:
                oracle_vals = []
                rand_vals = []
                l12_vals = []
                chosen_vals = []
                hits = 0
                n_unavail = 0
                n_ties = 0
                counts = {"layer4": 0, "layer8": 0, "layer12": 0}
                arm_deltas: dict[tuple[str, str], list[float]] = {}
                for ref in refs:
                    ld = by_ref[ref]
                    tvals = [float(ld[lyr][target_col]) for lyr in ("layer4", "layer8", "layer12")]
                    if not all(math.isfinite(v) for v in tvals):
                        n_unavail += 1
                        continue
                    ch, had_tie = sfn(ld)
                    if ch is None:
                        n_unavail += 1
                        continue
                    if had_tie:
                        n_ties += 1
                    counts[ch] += 1
                    v_ch = float(ld[ch][target_col])
                    v_l12 = float(ld["layer12"][target_col])
                    v_or = max(tvals)
                    oracle_vals.append(v_or)
                    rand_vals.append(float(np.mean(tvals)))
                    l12_vals.append(v_l12)
                    chosen_vals.append(v_ch)
                    if abs(v_ch - v_or) <= 1e-9:
                        hits += 1
                    arm_key = (str(ld["layer12"]["regime"]), str(ld["layer12"]["arm"]))
                    arm_deltas.setdefault(arm_key, []).append(v_ch - v_l12)

                if not chosen_vals:
                    continue
                oracle_arr = np.array(oracle_vals)
                l12_arr = np.array(l12_vals)
                ch_arr = np.array(chosen_vals)
                regret = oracle_arr - ch_arr
                delta_vs_l12 = ch_arr - l12_arr
                ci_lo, ci_hi = _arm_cluster_bootstrap_mean_ci(list(arm_deltas.values()))
                out.append(
                    {
                        "subset": sub_name,
                        "n_runs": len(chosen_vals),
                        "n_arms": len(arm_deltas),
                        "n_unavailable": n_unavail,
                        "n_ties": n_ties,
                        "target": target_col,
                        "selector": sel_name,
                        "mean_score_pct": float(np.mean(ch_arr)),
                        "oracle_mean_pct": float(np.mean(oracle_arr)),
                        "random_mean_pct": float(np.mean(rand_vals)),
                        "mean_regret_pp": float(np.mean(regret)),
                        "median_regret_pp": float(np.median(regret)),
                        "delta_vs_always_l12_pp": float(np.mean(delta_vs_l12)),
                        "delta_ci_lo_pp": ci_lo,
                        "delta_ci_hi_pp": ci_hi,
                        "oracle_hit_rate": hits / float(len(chosen_vals)),
                        "pick_l4": counts["layer4"],
                        "pick_l8": counts["layer8"],
                        "pick_l12": counts["layer12"],
                    }
                )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hf-cache", type=Path, default=DEFAULT_HF_CACHE)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=REF_DIR)
    args = ap.parse_args()

    ds_snap, emb_snap, records_by_ref = _resolve_pinned_text_cache(args.hf_cache)
    print(f"Resolved pinned text cache: ds={ds_snap.name[:12]}, emb={emb_snap.name[:12]}")

    # 1. Text banks (181, fail-closed on missing or SHA-mismatched banks)
    text_meta: dict[str, dict[str, str]] = {}
    with (REF_DIR / "task_vs_modality_text_runs.csv").open() as f:
        for row in csv.DictReader(f):
            text_meta[row["reference"]] = row

    text_tasks = []
    missing_refs: list[str] = []
    for ref, rec in sorted(records_by_ref.items()):
        m = text_meta.get(ref)
        if m is None:
            missing_refs.append(f"{ref} (missing metadata)")
            continue
        sf = emb_snap / str(rec["bank_path"])
        if not sf.exists():
            missing_refs.append(f"{ref} (missing file)")
            continue
        text_tasks.append((ref, m, str(sf), str(rec["bank_sha256"]), str(ds_snap)))
    if missing_refs:
        raise FileNotFoundError(
            f"Missing {len(missing_refs)} expected pinned text banks (e.g. {missing_refs[:3]})"
        )
    print(f"Evaluating {len(text_tasks)} verified text banks across 4 layers with {args.workers} workers...")

    text_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_eval_one_text_bank, text_tasks):
            text_rows.extend(res)
    print(f"Text rows computed: {len(text_rows)}")

    # 2. Vision banks (62)
    vis_tasks = []
    with (REF_DIR / "task_vs_modality_vision_runs.csv").open() as f:
        for row in csv.DictReader(f):
            vis_tasks.append((row["run_ref"], row, bool(args.offline)))
    print(f"Evaluating {len(vis_tasks)} vision banks across last4 & L12 with {args.workers} workers...")

    vis_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_eval_one_vision_bank, vis_tasks):
            vis_rows.extend(res)
    print(f"Vision rows computed: {len(vis_rows)}")

    # 3. Correlations & zero-pair layer selection
    corr_rows = _compute_correlations_table(text_rows, vis_rows)
    lsel_rows = _compute_layer_selection_table(text_rows)

    _write_csv(args.out_dir / "unimodal_proxies_text.csv", text_rows)
    _write_csv(args.out_dir / "unimodal_proxies_vision.csv", vis_rows)
    _write_csv(args.out_dir / "unimodal_proxies_correlations.csv", corr_rows)
    _write_csv(args.out_dir / "unimodal_proxies_layer_selection.csv", lsel_rows)

    # Compact console summary
    print("\n=== HEADLINE TEXT L12 CORRELATIONS (val proxy -> test target) ===")
    for sc in ("descriptive_pooled_trained_l12", "regime:prerelease_warm_batch_b128", "regime:public_warm_paramfree_layer_b128", "regime:scratch_20k_ln_b128"):
        print(f"\n[{sc}]")
        for r in corr_rows:
            if r["modality"] == "text" and r["scope"] == sc and r["target"] in ("test_mantis_orig_r10_pct", "test_mantis_ext_r10_pct", "test_fft_orig_r10_pct", "test_cka_rbf_w1_cent"):
                if r["proxy"] in ("infonce_raw", "infonce_cent", "infonce_zca", "infonce_cw", "mmse_lw", "trivial_rankme", "trivial_pos_cos"):
                    print(f"  {r['proxy']:16s} -> {r['target']:26s} | n={r['n_arms']:3d} rho={r['spearman']:+.3f} [{r['loo_min']:+.3f},{r['loo_max']:+.3f}] CI=[{r['boot_ci_lo']:+.3f},{r['boot_ci_hi']:+.3f}] lofo={r['lofo_spearman']:+.3f}")

    print("\n=== HEADLINE VISION CORRELATIONS (disjoint train_eval crops -> held-out targets) ===")
    for sc in ("imagenette_bn_b256:last4", "galaxy10_bn_b256:last4", "imagenette_ln_b256:last4", "imagenette_ln_b32:last4"):
        print(f"\n[{sc}]")
        for r in corr_rows:
            if r["modality"] == "vision" and r["scope"] == sc and r["target"] in ("heldout_lin_acc_pct", "heldout_et_cw_map10_pct", "internal_crop_cw_r1_pct"):
                if r["proxy"] in ("infonce_raw", "infonce_cent", "infonce_cw", "mmse_lw", "trivial_rankme"):
                    print(f"  {r['proxy']:16s} -> {r['target']:24s} | n={r['n_arms']:2d} rho={r['spearman']:+.3f} [{r['loo_min']:+.3f},{r['loo_max']:+.3f}]")

    print("\n=== ZERO-PAIR LAYER SELECTION (val -> test MantisV2 orig R@10 & 5-axis Acc) ===")
    for r in lsel_rows:
        if r["target"] in ("test_mantis_orig_r10_pct", "test_clf_5axis_acc_pct") and r["selector"] in ("always_layer12", "proxy_infonce_raw", "proxy_infonce_cent", "proxy_infonce_cw", "proxy_mmse_lw", "trivial_rankme"):
            print(f"  {r['subset']:22s} | {r['target']:24s} | {r['selector']:18s} | score={r['mean_score_pct']:5.2f}% (oracle={r['oracle_mean_pct']:5.2f}%, regret={r['mean_regret_pp']:4.2f}pp, vsL12={r['delta_vs_always_l12_pp']:+5.2f}pp, hit={r['oracle_hit_rate']:.2f}, L4/8/12={r['pick_l4']}/{r['pick_l8']}/{r['pick_l12']})")


if __name__ == "__main__":
    main()
