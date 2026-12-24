#!/usr/bin/env python3
"""Zero-PyTorch CPU analysis: Modality vs. Task Type across all published SSL banks.

Evaluates all 181 synthetic text banks (175 trained + 6 step-zero controls),
TF-IDF / majority / target-permutation controls, and all 62 vision banks
(``imagenette-400ep``, ``galaxy10-400ep``, ``imagenette-ln-and-small-batch``)
strictly on CPU with zero PyTorch, zero pandas, and zero pyarrow.

Usage:
    python -m benchmarks.examples.task_vs_modality --stage all --workers 6
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from benchmarks.analysis.task_vs_modality import (
    DEFAULT_C_GRID,
    DEFAULT_RIDGE_ALPHA_GRID,
    FACTOR_AXES,
    block_bootstrap_contrast,
    block_bootstrap_macro_f1_contrast,
    build_readout_views,
    chance_multi_positive_map,
    fit_cw_whitener,
    fit_multiclass_probe_grid,
    fit_ridge_ordinal_grid,
    fit_standard_scaler,
    fit_tfidf_features,
    fit_vision_linear_probe,
    l2_normalize_rows,
    make_stratified_half_split,
    parse_text_factors,
    query_bootstrap_contrast,
    rank_agreement,
    score_multi_positive_retrieval,
    score_single_positive_retrieval,
    score_within_class_single_positive,
    summarize_five_axis_predictions,
    transform_standard_scaler,
    vision_macro_f1_bootstrap_contrast,
)
from benchmarks.bank import EXPERIMENTS_ROOT, list_runs, load
from benchmarks.common.artifacts import ensure_hf_file, get_cache_dir
from benchmarks.text.dataset import fetch_dataset, load_dataset
from benchmarks.text.replay import score as replay_text_score

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_DIR = REPO_ROOT / "benchmarks" / "reference"
VISION_EXPERIMENTS: tuple[str, ...] = (
    "imagenette-400ep",
    "galaxy10-400ep",
    "imagenette-ln-and-small-batch",
)

# Worker-local read-only context (populated once per spawned process)
_TEXT_CTX: dict[str, Any] = {}
_VISION_CTX: dict[str, Any] = {}


def _limit_blas_threads() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def _atomic_write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _safe_slug(ref: str) -> str:
    return ref.replace("/", "__")


def _select_low_label_fit_indices(
    parsed: dict[str, Any], *, n_target: int = 250, seed: int = 42
) -> np.ndarray:
    """Deterministic subset of fit indices guaranteeing >=2 samples per class on every axis."""
    rng = np.random.default_rng(seed)
    n_fit = len(parsed["labels"][FACTOR_AXES[0]]["fit"])
    chosen: set[int] = set()
    for ax_name in FACTOR_AXES:
        y = parsed["labels"][ax_name]["fit"]
        for cls_id in range(len(parsed["vocabs"][ax_name])):
            idx = np.where(y == cls_id)[0]
            already = [int(i) for i in idx if int(i) in chosen]
            need = max(0, 2 - len(already))
            if need > 0:
                avail = [int(i) for i in idx if int(i) not in chosen]
                picks = rng.choice(avail, size=min(need, len(avail)), replace=False)
                chosen.update(int(p) for p in picks)
    if len(chosen) < n_target:
        remaining = [i for i in range(n_fit) if i not in chosen]
        extra = rng.choice(remaining, size=n_target - len(chosen), replace=False)
        chosen.update(int(i) for i in extra)
    return np.array(sorted(chosen)[:n_target], dtype=np.int64)


# ---------------------------------------------------------------------------
# Text Bank Evaluation (181 banks + TF-IDF + majority + permutations)
# ---------------------------------------------------------------------------


def _eval_text_five_axis_suite(
    x_fit: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    parsed: dict[str, Any],
    *,
    preprocess: str = "z_std",
    fit_subset: np.ndarray | None = None,
    extra_tests: dict[str, np.ndarray] | None = None,
    c_grid: tuple[float, ...] = DEFAULT_C_GRID,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run 5-axis multi-output multiclass linear probes with hygiene logging."""
    xf = x_fit[fit_subset] if fit_subset is not None else x_fit
    if preprocess == "z_std":
        mean, scale = fit_standard_scaler(xf)
        xf_p = transform_standard_scaler(xf, mean, scale)
        xv_p = transform_standard_scaler(x_val, mean, scale)
        xt_p = transform_standard_scaler(x_test, mean, scale)
        extra_p = {}
        if extra_tests:
            for k, arr in extra_tests.items():
                if k.endswith("__own_scaler"):
                    extra_p[k] = arr  # already transformed with its own fit-split scaler
                else:
                    extra_p[k] = transform_standard_scaler(arr, mean, scale)
    elif preprocess == "l2":
        xf_p = l2_normalize_rows(xf)
        xv_p = l2_normalize_rows(x_val)
        xt_p = l2_normalize_rows(x_test)
        extra_p = {k: l2_normalize_rows(v) for k, v in (extra_tests or {}).items()}
    else:
        raise ValueError(f"Unsupported preprocess={preprocess!r}")

    preds_by_axis: dict[str, np.ndarray] = {}
    extra_preds_by_name: dict[str, dict[str, np.ndarray]] = {k: {} for k in extra_p}
    y_true_test: dict[str, np.ndarray] = {}
    selected_cs: dict[str, float] = {}
    ll_selected_cs: dict[str, float] = {}
    test_loglosses: list[float] = []
    ll_test_accs: list[float] = []
    low_hits = high_hits = plateau_hits = max_iter_hits = 0

    for ax_name in FACTOR_AXES:
        yf = parsed["labels"][ax_name]["fit"]
        if fit_subset is not None:
            yf = yf[fit_subset]
        yv = parsed["labels"][ax_name]["val"]
        yt = parsed["labels"][ax_name]["test"]
        y_true_test[ax_name] = yt
        cls = np.arange(len(parsed["vocabs"][ax_name]), dtype=np.int64)

        res = fit_multiclass_probe_grid(
            xf_p,
            yf,
            xv_p,
            yv,
            xt_p,
            yt,
            c_grid=c_grid,
            classes=cls,
            extra_test_xs=extra_p if extra_p else None,
            max_iter=1000,
            warm_start=True,
            seed=42,
        )
        preds_by_axis[ax_name] = res["test_preds"]
        selected_cs[ax_name] = float(res["best_c"])
        ll_selected_cs[ax_name] = float(res["ll_best_c"])
        test_loglosses.append(float(res["test_logloss"]))
        ll_test_accs.append(float(res["ll_test_acc"]))
        low_hits += int(res["hit_low_bound"])
        high_hits += int(res["hit_high_bound"])
        plateau_hits += int(res["plateau_at_bound"])
        max_iter_hits += int(res["selected_max_iter_hit"])
        for ex_name, ex_res in res["extra_test"].items():
            extra_preds_by_name[ex_name][ax_name] = ex_res["preds"]

    summary = summarize_five_axis_predictions(
        y_true_test, preds_by_axis, parsed["vocabs"], parsed["scopes"]["test"]
    )
    arrays_out: dict[str, np.ndarray] = {
        "preds": np.stack([preds_by_axis[a] for a in FACTOR_AXES], axis=0).astype(np.int16),
        "per_row_acc": summary.pop("per_row_mean_acc"),
        "per_row_exact5": summary.pop("per_row_exact5"),
    }
    summary["mean_test_logloss"] = float(np.mean(test_loglosses))
    summary["ll_selected_mean_5axis_acc"] = float(np.mean(ll_test_accs))
    summary["selected_cs"] = selected_cs
    summary["ll_selected_cs"] = ll_selected_cs
    summary["bound_low_count"] = low_hits
    summary["bound_high_count"] = high_hits
    summary["bound_any_count"] = low_hits + high_hits
    summary["bound_plateau_count"] = plateau_hits
    summary["max_iter_hit_count"] = max_iter_hits

    extra_summaries: dict[str, Any] = {}
    for ex_name, ex_preds in extra_preds_by_name.items():
        ex_sum = summarize_five_axis_predictions(
            y_true_test, ex_preds, parsed["vocabs"], parsed["scopes"]["test"]
        )
        arrays_out[f"extra__{ex_name}__preds"] = np.stack(
            [ex_preds[a] for a in FACTOR_AXES], axis=0
        ).astype(np.int16)
        arrays_out[f"extra__{ex_name}__per_row_acc"] = ex_sum.pop("per_row_mean_acc")
        arrays_out[f"extra__{ex_name}__per_row_exact5"] = ex_sum.pop("per_row_exact5")
        extra_summaries[ex_name] = ex_sum
    if extra_summaries:
        summary["extra_test"] = extra_summaries

    return summary, arrays_out


def _eval_text_unimodal_factor_retrieval(
    x_fit: np.ndarray,
    x_test: np.ndarray,
    parsed: dict[str, Any],
    *,
    h1_fit: np.ndarray | None = None,
    h2_fit: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Unimodal text factor retrieval (test -> fit) across raw, centered, z_std, C_w."""
    views, diag = build_readout_views(
        x_fit, x_test, h1_fit=h1_fit, h2_fit=h2_fit, cw_use_fit_mean=True
    )
    scopes = parsed["scopes"]["test"]
    n_test = len(scopes)
    metrics_out: dict[str, Any] = {"diagnostics": diag}
    arrays_out: dict[str, np.ndarray] = {}

    for mode, (g_emb, q_emb) in views.items():
        ap_mat = np.zeros((len(FACTOR_AXES), n_test), dtype=np.float64)
        h1_mat = np.zeros((len(FACTOR_AXES), n_test), dtype=np.float64)
        p10_mat = np.zeros((len(FACTOR_AXES), n_test), dtype=np.float64)
        hit10_mat = np.zeros((len(FACTOR_AXES), n_test), dtype=np.float64)
        active_mat = np.zeros((len(FACTOR_AXES), n_test), dtype=bool)

        for ax_i, ax_name in enumerate(FACTOR_AXES):
            gl = parsed["labels"][ax_name]["fit"]
            ql = parsed["labels"][ax_name]["test"]
            res = score_multi_positive_retrieval(q_emb, g_emb, ql, gl, k=10)
            ap_mat[ax_i] = res["per_query_ap_at_10"]
            h1_mat[ax_i] = res["per_query_hit1"]
            p10_mat[ax_i] = res["per_query_p_at_10"]
            hit10_mat[ax_i] = res["per_query_hit_at_10"]
            dash_idx = parsed["vocabs"][ax_name].index("-") if "-" in parsed["vocabs"][ax_name] else -1
            active_mat[ax_i] = ql != dash_idx

        per_row_ap = ap_mat.mean(axis=0)
        per_row_h1 = h1_mat.mean(axis=0)
        per_row_p10 = p10_mat.mean(axis=0)
        per_row_hit10 = hit10_mat.mean(axis=0)

        # Active-only per-row mean over axes where the query has an active factor != '-'
        active_cnt = active_mat.sum(axis=0)
        active_ap_row = np.where(
            active_cnt > 0, (ap_mat * active_mat).sum(axis=0) / np.maximum(active_cnt, 1), np.nan
        )
        active_h1_row = np.where(
            active_cnt > 0, (h1_mat * active_mat).sum(axis=0) / np.maximum(active_cnt, 1), np.nan
        )

        mode_summary: dict[str, Any] = {}
        for sc in ("all", "familiar", "novel"):
            m = np.ones(n_test, dtype=bool) if sc == "all" else (scopes == sc)
            act_m = m & (active_cnt > 0)
            mode_summary[sc] = {
                "mean_5axis_map10": float(per_row_ap[m].mean()),
                "mean_5axis_hit1": float(per_row_h1[m].mean()),
                "mean_5axis_p10": float(per_row_p10[m].mean()),
                "mean_5axis_hit10": float(per_row_hit10[m].mean()),
                "active_5axis_map10": float(np.nanmean(active_ap_row[act_m])),
                "active_5axis_hit1": float(np.nanmean(active_h1_row[act_m])),
            }
        metrics_out[mode] = mode_summary
        arrays_out[f"{mode}__ap10"] = per_row_ap
        arrays_out[f"{mode}__hit1"] = per_row_h1
        arrays_out[f"{mode}__active_ap10"] = active_ap_row

    return metrics_out, arrays_out


def _eval_text_paraphrase_retrieval(
    fit_0: np.ndarray,
    fit_1: np.ndarray,
    test_0: np.ndarray,
    test_1: np.ndarray,
    scopes: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Held-out unimodal paraphrase instance retrieval (test.0 <-> test.1) across 4 readouts."""
    fit_pool = np.vstack([fit_0, fit_1])
    views, diag = build_readout_views(
        fit_pool, test_0, test_1, h1_fit=fit_0, h2_fit=fit_1, cw_use_fit_mean=True
    )
    n_test = len(scopes)
    metrics_out: dict[str, Any] = {"diagnostics": diag}
    arrays_out: dict[str, np.ndarray] = {}

    for mode, (_, t0, t1) in views.items():
        mode_res: dict[str, Any] = {}
        for sim_kind, csls_k in (("cosine", None), ("csls", 10)):
            r_fwd = score_single_positive_retrieval(t0, t1, k_values=(1, 10), csls_k=csls_k)
            r_bwd = score_single_positive_retrieval(t1, t0, k_values=(1, 10), csls_k=csls_k)
            sym_r1 = 0.5 * (r_fwd["per_query_r_at_1"] + r_bwd["per_query_r_at_1"])
            sym_r10 = 0.5 * (r_fwd["per_query_r_at_10"] + r_bwd["per_query_r_at_10"])
            sym_mrr = 0.5 * (r_fwd["per_query_mrr"] + r_bwd["per_query_mrr"])
            sim_dict: dict[str, Any] = {}
            for sc in ("all", "familiar", "novel"):
                m = np.ones(n_test, dtype=bool) if sc == "all" else (scopes == sc)
                sim_dict[sc] = {
                    "sym_r1": float(sym_r1[m].mean()),
                    "sym_r10": float(sym_r10[m].mean()),
                    "sym_mrr": float(sym_mrr[m].mean()),
                    "fwd_r1": float(r_fwd["per_query_r_at_1"][m].mean()),
                    "fwd_r10": float(r_fwd["per_query_r_at_10"][m].mean()),
                }
            mode_res[sim_kind] = sim_dict
            arrays_out[f"{mode}__{sim_kind}__sym_r1"] = sym_r1
            arrays_out[f"{mode}__{sim_kind}__sym_mrr"] = sym_mrr
        metrics_out[mode] = mode_res

    return metrics_out, arrays_out


def _eval_text_ordinal_suite(
    x_fit: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    parsed: dict[str, Any],
    *,
    preprocess: str = "z_std",
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run SVD Ridge regression on the 3 ordered factor levels from synthetic text facts."""
    if preprocess == "z_std":
        mean, scale = fit_standard_scaler(x_fit)
        xf = transform_standard_scaler(x_fit, mean, scale)
        xv = transform_standard_scaler(x_val, mean, scale)
        xt = transform_standard_scaler(x_test, mean, scale)
    elif preprocess == "l2":
        xf = l2_normalize_rows(x_fit)
        xv = l2_normalize_rows(x_val)
        xt = l2_normalize_rows(x_test)
    else:
        raise ValueError(f"Unsupported preprocess={preprocess!r}")

    metrics_out: dict[str, Any] = {}
    arrays_out: dict[str, np.ndarray] = {}
    for target_name in ("osc_freq", "event_third", "vol_third"):
        m_f, y_f = parsed["ordinal"][target_name]["fit"]
        m_v, y_v = parsed["ordinal"][target_name]["val"]
        m_t, y_t = parsed["ordinal"][target_name]["test"]
        res = fit_ridge_ordinal_grid(
            xf[m_f],
            y_f[m_f],
            xv[m_v],
            y_v[m_v],
            xt[m_t],
            y_t[m_t],
            alpha_grid=DEFAULT_RIDGE_ALPHA_GRID,
        )
        preds_full = np.full(len(y_t), np.nan, dtype=np.float64)
        preds_full[m_t] = res.pop("test_preds")
        arrays_out[f"ordinal__{target_name}__preds"] = preds_full
        arrays_out[f"ordinal__{target_name}__abs_err"] = np.where(
            m_t, np.abs(preds_full - y_t), np.nan
        )
        metrics_out[target_name] = res
    return metrics_out, arrays_out


def _init_text_worker(cache_dir_str: str | None, offline: bool) -> None:
    _limit_blas_threads()
    cache_dir = Path(cache_dir_str) if cache_dir_str else None
    ds_root = fetch_dataset(cache_dir=cache_dir, offline=offline)
    rows, anchors = load_dataset(ds_root)
    parsed = parse_text_factors(rows)
    low_idx = _select_low_label_fit_indices(parsed, n_target=250, seed=42)
    art = json.loads((REPO_ROOT / "benchmarks/manifests/artifacts.json").read_text())[
        "text_datasets"
    ]["synthetic_text"]
    _TEXT_CTX.update(
        {
            "rows": rows,
            "anchors": anchors,
            "parsed": parsed,
            "low_idx": low_idx,
            "repo_id": art["repos"]["dataset"],
            "rev": art["release"]["revisions"]["dataset"],
            "cache_dir": cache_dir,
            "offline": offline,
        }
    )


def _process_one_text_bank(
    item: tuple[str, dict[str, Any], str],
) -> tuple[str, float]:
    ref, rec, work_dir_str = item
    t0 = time.perf_counter()
    work_dir = Path(work_dir_str)
    slug = _safe_slug(ref)
    out_json = work_dir / "per_run" / "text" / f"{slug}.json"
    out_npz = work_dir / "per_run" / "text" / f"{slug}.npz"
    if out_json.exists() and out_npz.exists():
        cached = json.loads(out_json.read_text())
        if cached.get("reference") == ref and cached.get("bank_sha256") == rec["bank_sha256"]:
            return ref, 0.0

    rows = _TEXT_CTX["rows"]
    anchors = _TEXT_CTX["anchors"]
    parsed = _TEXT_CTX["parsed"]
    low_idx = _TEXT_CTX["low_idx"]

    bank_path = ensure_hf_file(
        _TEXT_CTX["repo_id"],
        rec["bank_path"],
        repo_type="dataset",
        revision=_TEXT_CTX["rev"],
        expected_sha256=rec["bank_sha256"],
        cache_dir=_TEXT_CTX["cache_dir"],
        offline=_TEXT_CTX["offline"],
        require_sha256=True,
        anonymous=True,
    )
    with safe_open(str(bank_path), framework="numpy") as f:
        bank = {k: f.get_tensor(k) for k in f.keys()}

    cfg = rec["config"]
    width = 384 if cfg["model_mode"] == "scratch_small" else 768
    projector = None if cfg["loss_name"] == "mlm_only" else cfg["proj_out_dim"]

    # 1. Replay cross-modal retrieval credits (original + extended grid, CSLS + cosine)
    replay_res = replay_text_score(
        rows, anchors, bank, projector=projector, width=width, sensitivity=True
    )

    # 2. 5-factor linear probes: layer12 tech (z_std + l2 + cross-style), plain, layer4/8, low-label 250
    f0, v0, t0_arr = bank["fit.0.layer12"], bank["val.0.layer12"], bank["test.0.layer12"]
    f1, v1, t1_arr = bank["fit.1.layer12"], bank["val.1.layer12"], bank["test.1.layer12"]
    m_p, s_p = fit_standard_scaler(f1)
    t1_own_scaled = transform_standard_scaler(t1_arr, m_p, s_p)

    clf_tech_z, arr_tech_z = _eval_text_five_axis_suite(
        f0,
        v0,
        t0_arr,
        parsed,
        preprocess="z_std",
        extra_tests={
            "tech_to_plain_frozen": t1_arr,
            "tech_to_plain_plain_scaler__own_scaler": t1_own_scaled,
        },
    )
    clf_tech_l2, arr_tech_l2 = _eval_text_five_axis_suite(
        f0, v0, t0_arr, parsed, preprocess="l2"
    )
    clf_plain_z, arr_plain_z = _eval_text_five_axis_suite(
        f1, v1, t1_arr, parsed, preprocess="z_std"
    )
    clf_l4_z, arr_l4_z = _eval_text_five_axis_suite(
        bank["fit.0.layer4"], bank["val.0.layer4"], bank["test.0.layer4"], parsed, preprocess="z_std"
    )
    clf_l8_z, arr_l8_z = _eval_text_five_axis_suite(
        bank["fit.0.layer8"], bank["val.0.layer8"], bank["test.0.layer8"], parsed, preprocess="z_std"
    )
    clf_low250_z, arr_low250_z = _eval_text_five_axis_suite(
        f0, v0, t0_arr, parsed, preprocess="z_std", fit_subset=low_idx
    )

    # 3. Ordinal regression (layer12 tech, z_std)
    ord_res, arr_ord = _eval_text_ordinal_suite(f0, v0, t0_arr, parsed)

    # 4. Unimodal factor retrieval (test -> fit, tech & plain, raw/centered/z_std/C_w)
    fret_tech, arr_fret_tech = _eval_text_unimodal_factor_retrieval(
        f0, t0_arr, parsed, h1_fit=f0, h2_fit=f1
    )
    fret_plain, arr_fret_plain = _eval_text_unimodal_factor_retrieval(
        f1, t1_arr, parsed, h1_fit=f0, h2_fit=f1
    )

    # 5. Unimodal paraphrase instance retrieval (test.0 <-> test.1, 4 readouts, cosine & CSLS)
    para_res, arr_para = _eval_text_paraphrase_retrieval(
        f0, f1, t0_arr, t1_arr, parsed["scopes"]["test"]
    )

    payload: dict[str, Any] = {
        "reference": ref,
        "control": rec.get("control") or "",
        "config": cfg,
        "bank_sha256": rec["bank_sha256"],
        "clf_tech_l12_zstd": clf_tech_z,
        "clf_tech_l12_l2": clf_tech_l2,
        "clf_plain_l12_zstd": clf_plain_z,
        "clf_tech_l4_zstd": clf_l4_z,
        "clf_tech_l8_zstd": clf_l8_z,
        "clf_tech_l12_low250_zstd": clf_low250_z,
        "ordinal_tech_l12_zstd": ord_res,
        "factor_retrieval_tech_l12": fret_tech,
        "factor_retrieval_plain_l12": fret_plain,
        "paraphrase_retrieval_l12": para_res,
        "replay_mantis": {
            "orig_r10": replay_res["technical_to_mantis"]["r_at_10"],
            "orig_r10_fam": replay_res["technical_to_mantis"]["familiar"]["r_at_10"],
            "orig_r10_nov": replay_res["technical_to_mantis"]["novel"]["r_at_10"],
            "orig_cos_r10": replay_res["technical_to_mantis"]["cosine"]["r_at_10"],
            "orig_alpha": replay_res["technical_to_mantis"]["alpha"],
            "ext_r10": replay_res["technical_to_mantis_extended"]["r_at_10"],
            "ext_r10_fam": replay_res["technical_to_mantis_extended"]["familiar"]["r_at_10"],
            "ext_r10_nov": replay_res["technical_to_mantis_extended"]["novel"]["r_at_10"],
            "ext_alpha": replay_res["technical_to_mantis_extended"]["alpha"],
            "ext_boundary": bool(replay_res["technical_to_mantis_extended"]["boundary"]),
            "plain_mantis_orig_r10": replay_res["plain_to_mantis"]["r_at_10"],
            "tech_fft_orig_r10": replay_res["technical_to_fft"]["r_at_10"],
            "bb_rankme": replay_res["geometry"]["rankme"],
            "bb_pr_c": replay_res["geometry"]["pr_c"],
        },
    }

    npz_arrays: dict[str, np.ndarray] = {
        "mantis_orig_csls_at10": np.asarray(
            replay_res["technical_to_mantis"]["credit_at_10"], dtype=np.float64
        ),
        "mantis_orig_cos_at10": np.asarray(
            replay_res["technical_to_mantis"]["cosine"]["credit_at_10"], dtype=np.float64
        ),
        "mantis_ext_csls_at10": np.asarray(
            replay_res["technical_to_mantis_extended"]["credit_at_10"], dtype=np.float64
        ),
    }
    for prefix, d in (
        ("clf_tech_z", arr_tech_z),
        ("clf_tech_l2", arr_tech_l2),
        ("clf_plain_z", arr_plain_z),
        ("clf_l4_z", arr_l4_z),
        ("clf_l8_z", arr_l8_z),
        ("clf_low250_z", arr_low250_z),
        ("ord", arr_ord),
        ("fret_tech", arr_fret_tech),
        ("fret_plain", arr_fret_plain),
        ("para", arr_para),
    ):
        for k, v in d.items():
            npz_arrays[f"{prefix}__{k}"] = v

    _atomic_write_npz(out_npz, npz_arrays)
    _atomic_write_json(out_json, payload)
    return ref, time.perf_counter() - t0


def _run_text_controls(
    rows: dict[str, list[dict[str, Any]]],
    anchors: dict[str, np.ndarray],
    parsed: dict[str, Any],
    work_dir: Path,
    *,
    cache_dir: Path | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Compute TF-IDF (SSL-only & SSL+fit; native L2 & z_std), majority, and permutations."""
    out_path = work_dir / "per_run" / "text_controls.json"
    out_npz = work_dir / "per_run" / "text_controls.npz"
    if out_path.exists() and out_npz.exists():
        return json.loads(out_path.read_text())

    low_idx = _select_low_label_fit_indices(parsed, n_target=250, seed=42)
    npz_all: dict[str, np.ndarray] = {}
    controls_out: dict[str, Any] = {}

    # 1. Majority-class baseline (fit prior)
    y_true_test = {a: parsed["labels"][a]["test"] for a in FACTOR_AXES}
    maj_preds = {
        a: np.full(len(rows["test"]), parsed["majority_class"][a], dtype=np.int64)
        for a in FACTOR_AXES
    }
    maj_sum = summarize_five_axis_predictions(
        y_true_test, maj_preds, parsed["vocabs"], parsed["scopes"]["test"]
    )
    npz_all["majority__per_row_acc"] = maj_sum.pop("per_row_mean_acc")
    npz_all["majority__per_row_exact5"] = maj_sum.pop("per_row_exact5")
    controls_out["majority_fit"] = maj_sum

    # 2. TF-IDF baselines (SSL-only native L2 primary + z_std sensitivity + SSL+fit L2)
    for tag, include_fit, prep in (
        ("tfidf_ssl_l2", False, "l2"),
        ("tfidf_ssl_zstd", False, "z_std"),
        ("tfidf_ssl_fit_l2", True, "l2"),
    ):
        tf = fit_tfidf_features(rows, include_fit_in_vocab=include_fit, max_features=4096)
        f0, v0, t0_arr = tf["fit.0"], tf["val.0"], tf["test.0"]
        f1, v1, t1_arr = tf["fit.1"], tf["val.1"], tf["test.1"]
        extra = {"tech_to_plain_frozen": t1_arr}
        if prep == "z_std":
            m_p, s_p = fit_standard_scaler(f1)
            extra["tech_to_plain_plain_scaler__own_scaler"] = transform_standard_scaler(t1_arr, m_p, s_p)

        c_tech, a_tech = _eval_text_five_axis_suite(
            f0, v0, t0_arr, parsed, preprocess=prep, extra_tests=extra
        )
        c_plain, a_plain = _eval_text_five_axis_suite(f1, v1, t1_arr, parsed, preprocess=prep)
        c_low, a_low = _eval_text_five_axis_suite(
            f0, v0, t0_arr, parsed, preprocess=prep, fit_subset=low_idx
        )
        entry: dict[str, Any] = {
            "clf_tech_l12": c_tech,
            "clf_plain_l12": c_plain,
            "clf_tech_low250": c_low,
        }
        if tag == "tfidf_ssl_l2":
            # Also evaluate TF-IDF on native-L2 ordinal regression, factor retrieval, and paraphrase retrieval
            ord_tf, arr_ord_tf = _eval_text_ordinal_suite(
                f0, v0, t0_arr, parsed, preprocess="l2"
            )
            # For TF-IDF retrieval, evaluate raw (=native L2), centered, z_std, and 2-view C_w
            fret_tf, arr_fret_tf = _eval_text_unimodal_factor_retrieval(
                f0, t0_arr, parsed, h1_fit=f0, h2_fit=f1
            )
            para_tf, arr_para_tf = _eval_text_paraphrase_retrieval(
                f0, f1, t0_arr, t1_arr, parsed["scopes"]["test"]
            )
            entry["ordinal_tech"] = ord_tf
            entry["factor_retrieval_tech"] = fret_tf
            entry["paraphrase_retrieval"] = para_tf
            for k, v in arr_ord_tf.items():
                npz_all[f"{tag}__ord__{k}"] = v
            for k, v in arr_fret_tf.items():
                npz_all[f"{tag}__fret__{k}"] = v
            for k, v in arr_para_tf.items():
                npz_all[f"{tag}__para__{k}"] = v

        controls_out[tag] = entry
        for k, v in a_tech.items():
            npz_all[f"{tag}__clf_tech__{k}"] = v
        for k, v in a_plain.items():
            npz_all[f"{tag}__clf_plain__{k}"] = v
        for k, v in a_low.items():
            npz_all[f"{tag}__clf_low250__{k}"] = v

    # 3. Multi-seed joint-row target-permutation check (5 seeds, rerunning full val C selection)
    art = json.loads((REPO_ROOT / "benchmarks/manifests/artifacts.json").read_text())[
        "text_datasets"
    ]["synthetic_text"]
    man_path = ensure_hf_file(
        art["repos"]["dataset"],
        "manifest.json",
        repo_type="dataset",
        revision=art["release"]["revisions"]["dataset"],
        expected_sha256=art["release"]["manifest"],
        cache_dir=cache_dir,
        offline=offline,
        require_sha256=True,
        anonymous=True,
    )
    entries = json.loads(man_path.read_text())["entries"]
    perm_targets = [
        "text-paramfree-sweep/warm-mmse-lw-ln-b128-s42",
        "text-scratch-20k-ln/base-20k-sph-log-swd-s42",
        "initial-scratch_small-42",
    ]
    perm_results: dict[str, Any] = {}
    for ref in perm_targets:
        rec = entries[ref]
        bp = ensure_hf_file(
            art["repos"]["dataset"],
            rec["bank_path"],
            repo_type="dataset",
            revision=art["release"]["revisions"]["dataset"],
            expected_sha256=rec["bank_sha256"],
            cache_dir=cache_dir,
            offline=offline,
            require_sha256=True,
            anonymous=True,
        )
        with safe_open(str(bp), framework="numpy") as f:
            f0 = f.get_tensor("fit.0.layer12")
            v0 = f.get_tensor("val.0.layer12")
            t0_arr = f.get_tensor("test.0.layer12")
        seed_accs: list[float] = []
        seed_f1s: list[float] = []
        for p_seed in (421, 422, 423, 424, 425):
            perm = np.random.default_rng(p_seed).permutation(len(rows["fit"]))
            parsed_perm = {
                **parsed,
                "labels": {
                    a: {
                        "fit": parsed["labels"][a]["fit"][perm],
                        "val": parsed["labels"][a]["val"],
                        "test": parsed["labels"][a]["test"],
                    }
                    for a in FACTOR_AXES
                },
            }
            p_sum, _ = _eval_text_five_axis_suite(f0, v0, t0_arr, parsed_perm, preprocess="z_std")
            seed_accs.append(p_sum["all"]["mean_5axis_acc"])
            seed_f1s.append(p_sum["all"]["mean_5axis_macro_f1"])
        perm_results[ref] = {
            "seeds": [421, 422, 423, 424, 425],
            "mean_5axis_acc_by_seed": seed_accs,
            "mean_5axis_acc_avg": float(np.mean(seed_accs)),
            "mean_5axis_macro_f1_by_seed": seed_f1s,
            "mean_5axis_macro_f1_avg": float(np.mean(seed_f1s)),
        }
    controls_out["permutation_checks"] = perm_results

    _atomic_write_npz(out_npz, npz_all)
    _atomic_write_json(out_path, controls_out)
    return controls_out


# ---------------------------------------------------------------------------
# Vision Bank Evaluation (62 runs across 3 experiments)
# ---------------------------------------------------------------------------


def _init_vision_worker(cache_dir_str: str | None, offline: bool) -> None:
    _limit_blas_threads()
    _VISION_CTX["cache_dir"] = Path(cache_dir_str) if cache_dir_str else None
    _VISION_CTX["offline"] = offline


def _extract_vision_meta(run_ref: str) -> dict[str, Any]:
    exp_id, run_id = run_ref.split("/", 1)
    rj = json.loads((EXPERIMENTS_ROOT / exp_id / run_id / "run.json").read_text())
    cfg = rj.get("resolved_config", rj.get("config", {}))
    seed = cfg.get("seed")
    if seed is None:
        m = re.search(r"-s(\d+)$", run_id)
        seed = int(m.group(1)) if m else 42
    arm = re.sub(r"-s\d+$", "", run_id)
    loss_name = str(cfg.get("loss_name", cfg.get("loss", "unknown")))
    proj_norm = str(cfg.get("proj_norm", "batch"))
    batch_size = int(cfg.get("batch_size", 256))
    if exp_id == "imagenette-ln-and-small-batch":
        regime = f"imagenette_ln_b{batch_size}"
    elif exp_id == "imagenette-400ep":
        regime = "imagenette_bn_b256"
    else:
        regime = "galaxy10_bn_b256"
    return {
        "run_ref": run_ref,
        "experiment": exp_id,
        "run_id": run_id,
        "arm": arm,
        "regime": regime,
        "loss": loss_name,
        "normalization": proj_norm,
        "batch": batch_size,
        "seed": int(seed),
        "is_control": loss_name == "random_init",
    }


def _process_one_vision_bank(item: tuple[str, str]) -> tuple[str, float]:
    run_ref, work_dir_str = item
    t0 = time.perf_counter()
    work_dir = Path(work_dir_str)
    slug = _safe_slug(run_ref)
    out_json = work_dir / "per_run" / "vision" / f"{slug}.json"
    out_npz = work_dir / "per_run" / "vision" / f"{slug}.npz"
    if out_json.exists() and out_npz.exists():
        return run_ref, 0.0

    h = load(run_ref, cache_dir=_VISION_CTX["cache_dir"], offline=_VISION_CTX["offline"])
    core_path = h._resolve_file("core.safetensors")
    crops_path = h._resolve_file("crops.safetensors")

    with safe_open(str(core_path), framework="numpy") as f_core:
        core_keys = set(f_core.keys())
        eval_split = "val" if any(k.startswith("val/") for k in core_keys) else "test"
        l12_tr = f_core.get_tensor("train/cls_l12_post_ln")
        l12_ev = f_core.get_tensor(f"{eval_split}/cls_l12_post_ln")
        last4_tr = np.concatenate(
            [f_core.get_tensor(f"train/cls_l{li:02d}_post_ln") for li in (9, 10, 11, 12)], axis=1
        )
        last4_ev = np.concatenate(
            [f_core.get_tensor(f"{eval_split}/cls_l{li:02d}_post_ln") for li in (9, 10, 11, 12)],
            axis=1,
        )

    with safe_open(str(crops_path), framework="numpy") as f_crops:
        crop_l12 = f_crops.get_tensor("train/two_crop_cls_l12_post_ln")  # (N_tr, 2, 384)
        crop_last4 = np.concatenate(
            [f_crops.get_tensor(f"train/two_crop_cls_l{li:02d}_post_ln") for li in (9, 10, 11, 12)],
            axis=2,
        )  # (N_tr, 2, 1536)

    y_tr = h.y("train")
    y_ev = h.y(eval_split)
    all_classes = np.unique(y_tr)
    fit_half, eval_half = make_stratified_half_split(y_tr, seed=42)

    meta = _extract_vision_meta(run_ref)
    payload: dict[str, Any] = {
        **meta,
        "eval_split": eval_split,
        "n_train": int(len(y_tr)),
        "n_eval": int(len(y_ev)),
        "n_crop_eval": int(len(eval_half)),
    }
    npz_arrays: dict[str, np.ndarray] = {}

    # Near-duplicate diagnostic on eval -> train L12 raw cosine
    q_l12_n = l2_normalize_rows(l12_ev)
    g_l12_n = l2_normalize_rows(l12_tr)
    max_sims = np.max(q_l12_n @ g_l12_n.T, axis=1)
    payload["eval_train_max_cos_p99"] = float(np.quantile(max_sims, 0.99))
    payload["eval_train_max_cos_max"] = float(np.max(max_sims))

    for rep_name, x_tr, x_ev, crop_arr in (
        ("last4", last4_tr, last4_ev, crop_last4),
        ("l12", l12_tr, l12_ev, crop_l12),
    ):
        # 1. Matched Linear Probes (wide C grid + historical {0.1,1,10} check on last4)
        lin_wide = fit_vision_linear_probe(
            x_tr, y_tr, x_ev, y_ev, c_grid=DEFAULT_C_GRID, preprocess="z_std", seed=42
        )
        npz_arrays[f"{rep_name}__lin_wide_preds"] = lin_wide.pop("preds")
        payload[f"{rep_name}_linear_wide"] = lin_wide

        if rep_name == "last4":
            lin_hist = fit_vision_linear_probe(
                x_tr, y_tr, x_ev, y_ev, c_grid=(0.1, 1.0, 10.0), preprocess="z_std", seed=42
            )
            lin_hist.pop("preds")
            payload["last4_linear_hist_grid"] = lin_hist
        else:
            lin_l2 = fit_vision_linear_probe(
                x_tr, y_tr, x_ev, y_ev, c_grid=DEFAULT_C_GRID, preprocess="l2", seed=42
            )
            lin_l2.pop("preds")
            payload["l12_linear_l2_prep"] = lin_l2

        # 2. Class-level retrieval (eval -> train primary + eval -> eval LOO sensitivity)
        views, diag = build_readout_views(
            x_tr, x_ev, h1_fit=crop_arr[:, 0], h2_fit=crop_arr[:, 1], cw_use_fit_mean=True
        )
        ret_et: dict[str, Any] = {"diagnostics": diag}
        ret_ee: dict[str, Any] = {}
        for mode, (g_tr, q_ev) in views.items():
            r_et = score_multi_positive_retrieval(
                q_ev, g_tr, y_ev, y_tr, k=10, exclude_diagonal=False, classes=all_classes
            )
            npz_arrays[f"{rep_name}__et__{mode}__ap10"] = r_et.pop("per_query_ap_at_10")
            npz_arrays[f"{rep_name}__et__{mode}__hit1"] = r_et.pop("per_query_hit1")
            npz_arrays[f"{rep_name}__et__{mode}__p10"] = r_et.pop("per_query_p_at_10")
            npz_arrays[f"{rep_name}__et__{mode}__hit10"] = r_et.pop("per_query_hit_at_10")
            r_et.pop("valid_mask")
            ret_et[mode] = r_et

            r_ee = score_multi_positive_retrieval(
                q_ev, q_ev, y_ev, y_ev, k=10, exclude_diagonal=True, classes=all_classes
            )
            npz_arrays[f"{rep_name}__ee__{mode}__ap10"] = r_ee.pop("per_query_ap_at_10")
            npz_arrays[f"{rep_name}__ee__{mode}__hit1"] = r_ee.pop("per_query_hit1")
            r_ee.pop("per_query_p_at_10")
            r_ee.pop("per_query_hit_at_10")
            r_ee.pop("valid_mask")
            ret_ee[mode] = r_ee

        # Sensitivity check: C_w centered on crop mean vs core train mean (L12)
        if rep_name == "l12":
            cw_m_crop, cw_w, _, _ = fit_cw_whitener(crop_arr[:, 0], crop_arr[:, 1], center_mean=None)
            g_cw_cm = l2_normalize_rows((np.asarray(x_tr, dtype=np.float64) - cw_m_crop[None, :]) @ cw_w)
            q_cw_cm = l2_normalize_rows((np.asarray(x_ev, dtype=np.float64) - cw_m_crop[None, :]) @ cw_w)
            r_cm = score_multi_positive_retrieval(
                q_cw_cm, g_cw_cm, y_ev, y_tr, k=10, exclude_diagonal=False, classes=all_classes
            )
            ret_et["cw_crop_mean_sensitivity"] = {
                "map_at_10": r_cm["map_at_10"],
                "macro_map_at_10": r_cm["macro_map_at_10"],
                "hit1": r_cm["hit1"],
            }

        payload[f"{rep_name}_class_ret_eval_to_train"] = ret_et
        payload[f"{rep_name}_class_ret_eval_to_eval"] = ret_ee

        # 3. Instance crop-to-crop retrieval (strictly disjoint 50/50 split of train)
        c_fit_0 = crop_arr[fit_half, 0]
        c_fit_1 = crop_arr[fit_half, 1]
        c_eval_0 = crop_arr[eval_half, 0]
        c_eval_1 = crop_arr[eval_half, 1]
        y_crop_eval = y_tr[eval_half]
        c_fit_pool = np.vstack([c_fit_0, c_fit_1])
        c_views, c_diag = build_readout_views(
            c_fit_pool, c_eval_0, c_eval_1, h1_fit=c_fit_0, h2_fit=c_fit_1, cw_use_fit_mean=True
        )
        crop_res: dict[str, Any] = {"diagnostics": c_diag}

        # Deterministic N=4735 stratified subsample for Galaxy10 scale comparability with ImageNette
        sub_idx: np.ndarray | None = None
        if len(eval_half) > 4735:
            from sklearn.model_selection import StratifiedShuffleSplit

            sss = StratifiedShuffleSplit(n_splits=1, train_size=4735, random_state=42)
            sub_idx, _ = next(sss.split(np.zeros((len(eval_half), 1)), y_crop_eval))
            sub_idx = np.sort(sub_idx)

        for mode, (_, e0, e1) in c_views.items():
            fwd = score_single_positive_retrieval(e0, e1, k_values=(1, 10))
            bwd = score_single_positive_retrieval(e1, e0, k_values=(1, 10))
            sym_r1 = 0.5 * (fwd["per_query_r_at_1"] + bwd["per_query_r_at_1"])
            sym_r10 = 0.5 * (fwd["per_query_r_at_10"] + bwd["per_query_r_at_10"])
            sym_mrr = 0.5 * (fwd["per_query_mrr"] + bwd["per_query_mrr"])

            wc_fwd = score_within_class_single_positive(e0, e1, y_crop_eval, k_values=(1, 10))
            wc_bwd = score_within_class_single_positive(e1, e0, y_crop_eval, k_values=(1, 10))
            wc_r1 = 0.5 * (wc_fwd["per_query_r_at_1"] + wc_bwd["per_query_r_at_1"])
            wc_r10 = 0.5 * (wc_fwd["per_query_r_at_10"] + wc_bwd["per_query_r_at_10"])
            wc_mrr = 0.5 * (wc_fwd["per_query_mrr"] + wc_bwd["per_query_mrr"])

            mode_entry: dict[str, Any] = {
                "full_sym_r1": float(sym_r1.mean()),
                "full_sym_r10": float(sym_r10.mean()),
                "full_sym_mrr": float(sym_mrr.mean()),
                "wc_sym_r1": float(wc_r1.mean()),
                "wc_sym_r10": float(wc_r10.mean()),
                "wc_sym_mrr": float(wc_mrr.mean()),
                "wc_macro_sym_r1": float(np.mean([wc_r1[y_crop_eval == c].mean() for c in all_classes])),
                "wc_macro_sym_mrr": float(np.mean([wc_mrr[y_crop_eval == c].mean() for c in all_classes])),
            }
            if sub_idx is not None:
                sf = score_single_positive_retrieval(e0[sub_idx], e1[sub_idx], k_values=(1, 10))
                sb = score_single_positive_retrieval(e1[sub_idx], e0[sub_idx], k_values=(1, 10))
                mode_entry["sub4735_sym_r1"] = float(0.5 * (sf["r_at_1"] + sb["r_at_1"]))
                mode_entry["sub4735_sym_r10"] = float(0.5 * (sf["r_at_10"] + sb["r_at_10"]))
                mode_entry["sub4735_sym_mrr"] = float(0.5 * (sf["mrr"] + sb["mrr"]))

            crop_res[mode] = mode_entry
            npz_arrays[f"{rep_name}__crop__{mode}__full_r1"] = sym_r1
            npz_arrays[f"{rep_name}__crop__{mode}__full_mrr"] = sym_mrr
            npz_arrays[f"{rep_name}__crop__{mode}__wc_r1"] = wc_r1
            npz_arrays[f"{rep_name}__crop__{mode}__wc_mrr"] = wc_mrr

        payload[f"{rep_name}_crop_retrieval"] = crop_res

    _atomic_write_npz(out_npz, npz_arrays)
    _atomic_write_json(out_json, payload)
    return run_ref, time.perf_counter() - t0


def _run_vision_controls(
    work_dir: Path, *, cache_dir: Path | None = None, offline: bool = False
) -> dict[str, Any]:
    """Compute exact chance mAP@10 baselines and 5-seed vision label-permutation checks."""
    out_path = work_dir / "per_run" / "vision_controls.json"
    if out_path.exists():
        return json.loads(out_path.read_text())

    out: dict[str, Any] = {"chance_map10": {}, "permutation_checks": {}}
    for ds_name, sample_ref in (
        ("imagenette", "imagenette-400ep/sigreg-l0p02-s42"),
        ("galaxy10", "galaxy10-400ep/sph-log-swd-s42"),
    ):
        h = load(sample_ref, cache_dir=cache_dir, offline=offline)
        eval_split = "val" if ds_name == "imagenette" else "test"
        y_tr = h.y("train")
        y_ev = h.y(eval_split)
        tr_counts = {int(k): int(v) for k, v in Counter(y_tr.tolist()).items()}
        ev_counts = {int(k): int(v) for k, v in Counter(y_ev.tolist()).items()}
        # Exact expected mAP@10 for eval queries against random ranking of train gallery
        ch_tr = chance_multi_positive_map(tr_counts, k=10)
        # Reweight by eval query frequencies for eval->train micro chance
        total_tr = sum(tr_counts.values())
        per_cls_ap = {}
        for c, m in tr_counts.items():
            p1 = m / total_tr
            p2 = (m * (m - 1)) / (total_tr * (total_tr - 1))
            per_cls_ap[c] = sum((p1 + (j - 1) * p2) / j for j in range(1, 11)) / 10.0
        micro_et = sum(per_cls_ap[c] * ev_counts[c] for c in ev_counts) / sum(ev_counts.values())
        out["chance_map10"][ds_name] = {
            "eval_to_train_micro_map10": float(micro_et),
            "eval_to_train_macro_map10": float(ch_tr["macro_map"]),
            "eval_class_counts": ev_counts,
            "train_class_counts": tr_counts,
        }

        # 5-seed permutation check on L12
        core_path = h._resolve_file("core.safetensors")
        with safe_open(str(core_path), framework="numpy") as f:
            x_tr = f.get_tensor("train/cls_l12_post_ln")
            x_ev = f.get_tensor(f"{eval_split}/cls_l12_post_ln")
        accs, f1s = [], []
        for p_seed in (421, 422, 423, 424, 425):
            perm = np.random.default_rng(p_seed).permutation(len(y_tr))
            res = fit_vision_linear_probe(
                x_tr, y_tr[perm], x_ev, y_ev, c_grid=DEFAULT_C_GRID, preprocess="z_std", seed=42
            )
            accs.append(res["acc"])
            f1s.append(res["macro_f1"])
        maj_cls = Counter(y_tr.tolist()).most_common(1)[0][0]
        out["permutation_checks"][sample_ref] = {
            "seeds": [421, 422, 423, 424, 425],
            "acc_by_seed": accs,
            "acc_avg": float(np.mean(accs)),
            "macro_f1_by_seed": f1s,
            "macro_f1_avg": float(np.mean(f1s)),
            "majority_acc": float(np.mean(y_ev == maj_cls)),
        }

    _atomic_write_json(out_path, out)
    return out


# ---------------------------------------------------------------------------
# Summary, Regime Taxonomy, Paired Bootstrap Contrasts & Correlations
# ---------------------------------------------------------------------------


def _classify_text_regime(ref: str, cfg: dict[str, Any], control: str) -> tuple[str, str]:
    """Return (regime, arm_id_without_seed) with strict pre-release vs public warm separation."""
    if control:
        arm = re.sub(r"-\d+$", "", ref)
        return "control", arm
    exp, run_id = ref.split("/", 1)
    arm_base = re.sub(r"-s\d+$", "", run_id)
    arm = f"{exp}/{arm_base}"
    norm = cfg.get("proj_norm", "batch")
    batch = int(cfg.get("batch_size", 128))
    mode = cfg.get("model_mode", "")
    if exp in ("text-warm-bn-ln", "text-warm-controls-and-sweeps"):
        return f"prerelease_warm_{norm}_b{batch}", arm
    if exp == "text-paramfree-sweep":
        return f"public_warm_paramfree_{norm}_b{batch}", arm
    if exp == "text-angular-mmd-vs-wristband":
        return f"public_warm_ang_vs_wb_{norm}_b{batch}", arm
    if exp == "text-ccpr-floor":
        return "public_warm_ccpr_floor_ln_b32", arm
    if exp == "text-spherical-p-flip":
        return f"{'public_warm' if mode == 'warm_base' else 'scratch'}_spherical_p_flip_bn_b128", arm
    if exp == "text-scratch-b32-singularity":
        if mode == "warm_base":
            return f"public_warm_singularity_{norm}_b{batch}", arm
        return f"scratch_singularity_{norm}_b{batch}", arm
    if exp == "text-ccpr-width-batch-scaling":
        return f"scratch_ccpr_scaling_{norm}_b{batch}", arm
    if exp == "text-scratch-20k-ln":
        return "scratch_20k_ln_b128", arm
    return f"{exp}_{norm}_b{batch}", arm


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def _fmt_pct(val: float | None) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return ""
    return f"{val * 100.0:.4f}"


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return ""
    return f"{val:.{digits}f}"


def build_summary_tables(
    work_dir: Path,
    ref_dir: Path,
    *,
    input_ref_dir: Path | None = None,
    cache_dir: Path | None = None,
    offline: bool = False,
) -> None:
    """Aggregate per-run JSON/NPZ outputs into compact reference CSVs using unrounded float64."""
    src_ref_dir = input_ref_dir or REF_DIR
    ds_root = fetch_dataset(cache_dir=cache_dir, offline=offline)
    rows_v2, _ = load_dataset(ds_root)
    parsed = parse_text_factors(rows_v2)
    blocks_t = parsed["blocks"]["test"]
    scopes_t = parsed["scopes"]["test"]
    y_true_axes = [parsed["labels"][a]["test"] for a in FACTOR_AXES]
    n_cls_axes = [len(parsed["vocabs"][a]) for a in FACTOR_AXES]

    # Load published text sensitivity CSV (filtered strictly to fit == "regular")
    sens_map: dict[str, dict[str, str]] = {}
    sens_path = src_ref_dir / "text_sensitivity.csv"
    if sens_path.exists():
        with sens_path.open() as f:
            for r in csv.DictReader(f):
                if r.get("fit") == "regular":
                    sens_map[r["reference"]] = r

    # 1. Text runs CSV (track unrounded float64 metrics separately for exact correlations)
    text_jsons = sorted((work_dir / "per_run" / "text").glob("*.json"))
    text_records: dict[str, dict[str, Any]] = {}
    text_csv_rows: list[dict[str, Any]] = []
    text_raw_rows: list[dict[str, Any]] = []

    for jp in text_jsons:
        rec = json.loads(jp.read_text())
        ref = rec["reference"]
        text_records[ref] = rec
        cfg = rec["config"]
        regime, arm = _classify_text_regime(ref, cfg, rec["control"])
        cz = rec["clf_tech_l12_zstd"]
        cl2 = rec["clf_tech_l12_l2"]
        cp = rec["clf_plain_l12_zstd"]
        c4 = rec["clf_tech_l4_zstd"]
        c8 = rec["clf_tech_l8_zstd"]
        clow = rec["clf_tech_l12_low250_zstd"]
        t2p_f = cz["extra_test"]["tech_to_plain_frozen"]
        t2p_s = cz["extra_test"]["tech_to_plain_plain_scaler__own_scaler"]
        ord_r = rec["ordinal_tech_l12_zstd"]
        fr_t = rec["factor_retrieval_tech_l12"]
        fr_p = rec["factor_retrieval_plain_l12"]
        pr = rec["paraphrase_retrieval_l12"]
        rm = rec["replay_mantis"]
        if ref in sens_map:
            pub_ext = float(sens_map[ref]["extended_pct"])
            got_ext = rm["ext_r10"] * 100.0
            if abs(pub_ext - got_ext) > 1e-3:
                raise RuntimeError(
                    f"Replayed extended Mantis R@10 mismatch for {ref}: got {got_ext:.4f} vs published {pub_ext:.4f}"
                )

        text_raw_rows.append(
            {
                "reference": ref,
                "regime": regime,
                "arm": arm,
                "control": rec["control"],
                "seed": int(cfg.get("seed", 42)),
                "mantis_orig_r10_pct": float(rm["orig_r10"]) * 100.0,
                "mantis_ext_r10_pct": float(rm["ext_r10"]) * 100.0,
                "clf_tech_l12_zstd_acc_all_pct": float(cz["all"]["mean_5axis_acc"]) * 100.0,
                "clf_tech_l12_zstd_f1_all_pct": float(cz["all"]["mean_5axis_macro_f1"]) * 100.0,
                "clf_tech_l12_zstd_exact5_all_pct": float(cz["all"]["exact_5_match"]) * 100.0,
                "clf_tech_l12_l2_acc_all_pct": float(cl2["all"]["mean_5axis_acc"]) * 100.0,
                "clf_tech_to_plain_frozen_acc_pct": float(t2p_f["all"]["mean_5axis_acc"]) * 100.0,
                "fret_tech_raw_map10_pct": float(fr_t["raw"]["all"]["mean_5axis_map10"]) * 100.0,
                "fret_tech_cw_map10_pct": float(fr_t["cw"]["all"]["mean_5axis_map10"]) * 100.0,
                "para_raw_cos_r1_pct": float(pr["raw"]["cosine"]["all"]["sym_r1"]) * 100.0,
                "para_cw_cos_r1_pct": float(pr["cw"]["cosine"]["all"]["sym_r1"]) * 100.0,
                "ord_freq_r2": float(ord_r["osc_freq"]["test_r2"]),
            }
        )

        text_csv_rows.append(
            {
                "reference": ref,
                "regime": regime,
                "arm": arm,
                "control": rec["control"],
                "seed": cfg.get("seed", ""),
                "model": cfg.get("model_mode", ""),
                "loss": cfg.get("loss_name", ""),
                "normalization": cfg.get("proj_norm", ""),
                "batch": cfg.get("batch_size", ""),
                "width": cfg.get("proj_out_dim", ""),
                "steps": 0 if rec["control"] else cfg.get("steps", ""),
                "schedule": cfg.get("schedule", ""),
                "n_global": (cfg.get("loss_kwargs") or {}).get("n_global", ""),
                "bb_rankme": _fmt_num(rm["bb_rankme"], 2),
                "mantis_orig_r10_pct": _fmt_pct(rm["orig_r10"]),
                "mantis_ext_r10_pct": _fmt_pct(rm["ext_r10"]),
                "mantis_ext_fam_r10_pct": _fmt_pct(rm["ext_r10_fam"]),
                "mantis_ext_nov_r10_pct": _fmt_pct(rm["ext_r10_nov"]),
                "mantis_orig_cos_r10_pct": _fmt_pct(rm["orig_cos_r10"]),
                "plain_mantis_orig_r10_pct": _fmt_pct(rm["plain_mantis_orig_r10"]),
                "tech_fft_orig_r10_pct": _fmt_pct(rm["tech_fft_orig_r10"]),
                "clf_tech_l12_zstd_acc_all_pct": _fmt_pct(cz["all"]["mean_5axis_acc"]),
                "clf_tech_l12_zstd_acc_fam_pct": _fmt_pct(cz["familiar"]["mean_5axis_acc"]),
                "clf_tech_l12_zstd_acc_nov_pct": _fmt_pct(cz["novel"]["mean_5axis_acc"]),
                "clf_tech_l12_zstd_f1_all_pct": _fmt_pct(cz["all"]["mean_5axis_macro_f1"]),
                "clf_tech_l12_zstd_active_acc_pct": _fmt_pct(cz["all"]["mean_5axis_active_acc"]),
                "clf_tech_l12_zstd_exact5_all_pct": _fmt_pct(cz["all"]["exact_5_match"]),
                "clf_tech_l12_zstd_exact5_fam_pct": _fmt_pct(cz["familiar"]["exact_5_match"]),
                "clf_tech_l12_zstd_exact5_nov_pct": _fmt_pct(cz["novel"]["exact_5_match"]),
                "clf_tech_l12_zstd_logloss": _fmt_num(cz["mean_test_logloss"], 4),
                "clf_tech_l12_zstd_llsel_acc_pct": _fmt_pct(cz["ll_selected_mean_5axis_acc"]),
                "clf_tech_l12_zstd_bound_hits": cz["bound_any_count"],
                "clf_tech_l12_zstd_plateau_hits": cz["bound_plateau_count"],
                "clf_tech_l12_zstd_maxiter_hits": cz["max_iter_hit_count"],
                "clf_tech_l12_l2_acc_all_pct": _fmt_pct(cl2["all"]["mean_5axis_acc"]),
                "clf_tech_l12_l2_acc_fam_pct": _fmt_pct(cl2["familiar"]["mean_5axis_acc"]),
                "clf_tech_l12_l2_acc_nov_pct": _fmt_pct(cl2["novel"]["mean_5axis_acc"]),
                "clf_tech_l12_l2_f1_all_pct": _fmt_pct(cl2["all"]["mean_5axis_macro_f1"]),
                "clf_tech_l12_l2_active_acc_pct": _fmt_pct(cl2["all"]["mean_5axis_active_acc"]),
                "clf_tech_l12_l2_exact5_all_pct": _fmt_pct(cl2["all"]["exact_5_match"]),
                "clf_tech_l12_l2_exact5_fam_pct": _fmt_pct(cl2["familiar"]["exact_5_match"]),
                "clf_tech_l12_l2_exact5_nov_pct": _fmt_pct(cl2["novel"]["exact_5_match"]),
                "clf_tech_l12_l2_logloss": _fmt_num(cl2["mean_test_logloss"], 4),
                "clf_tech_l12_l2_bound_hits": cl2["bound_any_count"],
                "clf_tech_to_plain_frozen_acc_pct": _fmt_pct(t2p_f["all"]["mean_5axis_acc"]),
                "clf_tech_to_plain_frozen_exact5_pct": _fmt_pct(t2p_f["all"]["exact_5_match"]),
                "clf_tech_to_plain_ownscaler_acc_pct": _fmt_pct(t2p_s["all"]["mean_5axis_acc"]),
                "clf_plain_l12_zstd_acc_all_pct": _fmt_pct(cp["all"]["mean_5axis_acc"]),
                "clf_plain_l12_zstd_f1_all_pct": _fmt_pct(cp["all"]["mean_5axis_macro_f1"]),
                "clf_plain_l12_zstd_exact5_all_pct": _fmt_pct(cp["all"]["exact_5_match"]),
                "clf_plain_l12_l2_acc_all_pct": "",
                "clf_plain_l12_l2_f1_all_pct": "",
                "clf_plain_l12_l2_exact5_all_pct": "",
                "clf_tech_l4_zstd_acc_all_pct": _fmt_pct(c4["all"]["mean_5axis_acc"]),
                "clf_tech_l8_zstd_acc_all_pct": _fmt_pct(c8["all"]["mean_5axis_acc"]),
                "clf_tech_low250_acc_all_pct": _fmt_pct(clow["all"]["mean_5axis_acc"]),
                "clf_tech_low250_exact5_all_pct": _fmt_pct(clow["all"]["exact_5_match"]),
                "ord_freq_r2": _fmt_num(ord_r["osc_freq"]["test_r2"], 4),
                "ord_freq_mae": _fmt_num(ord_r["osc_freq"]["test_mae"], 4),
                "ord_freq_rho": _fmt_num(ord_r["osc_freq"]["test_spearman"], 4),
                "ord_event_r2": _fmt_num(ord_r["event_third"]["test_r2"], 4),
                "ord_vol_r2": _fmt_num(ord_r["vol_third"]["test_r2"], 4),
                "fret_tech_raw_map10_pct": _fmt_pct(fr_t["raw"]["all"]["mean_5axis_map10"]),
                "fret_tech_cent_map10_pct": _fmt_pct(fr_t["centered"]["all"]["mean_5axis_map10"]),
                "fret_tech_zstd_map10_pct": _fmt_pct(fr_t["z_std"]["all"]["mean_5axis_map10"]),
                "fret_tech_cw_map10_pct": _fmt_pct(fr_t["cw"]["all"]["mean_5axis_map10"]),
                "fret_tech_raw_act_map10_pct": _fmt_pct(fr_t["raw"]["all"]["active_5axis_map10"]),
                "fret_tech_cw_act_map10_pct": _fmt_pct(fr_t["cw"]["all"]["active_5axis_map10"]),
                "fret_plain_raw_map10_pct": _fmt_pct(fr_p["raw"]["all"]["mean_5axis_map10"]),
                "fret_plain_cw_map10_pct": _fmt_pct(fr_p["cw"]["all"]["mean_5axis_map10"]),
                "para_raw_cos_r1_pct": _fmt_pct(pr["raw"]["cosine"]["all"]["sym_r1"]),
                "para_cent_cos_r1_pct": _fmt_pct(pr["centered"]["cosine"]["all"]["sym_r1"]),
                "para_zstd_cos_r1_pct": _fmt_pct(pr["z_std"]["cosine"]["all"]["sym_r1"]),
                "para_cw_cos_r1_pct": _fmt_pct(pr["cw"]["cosine"]["all"]["sym_r1"]),
                "para_raw_csls_r1_pct": _fmt_pct(pr["raw"]["csls"]["all"]["sym_r1"]),
                "para_cw_csls_r1_pct": _fmt_pct(pr["cw"]["csls"]["all"]["sym_r1"]),
                "para_raw_cos_mrr_pct": _fmt_pct(pr["raw"]["cosine"]["all"]["sym_mrr"]),
                "para_cw_cos_mrr_pct": _fmt_pct(pr["cw"]["cosine"]["all"]["sym_mrr"]),
            }
        )

    # Append TF-IDF & majority control rows (never write L2 metrics into *_zstd_* columns!)
    ctrl_path = work_dir / "per_run" / "text_controls.json"
    ctrl: dict[str, Any] = {}
    if ctrl_path.exists():
        ctrl = json.loads(ctrl_path.read_text())
        maj = ctrl["majority_fit"]
        text_csv_rows.append(
            {
                "reference": "control/majority_fit",
                "regime": "control",
                "arm": "control/majority_fit",
                "control": "majority",
                "clf_tech_l12_zstd_acc_all_pct": _fmt_pct(maj["all"]["mean_5axis_acc"]),
                "clf_tech_l12_zstd_acc_fam_pct": _fmt_pct(maj["familiar"]["mean_5axis_acc"]),
                "clf_tech_l12_zstd_acc_nov_pct": _fmt_pct(maj["novel"]["mean_5axis_acc"]),
                "clf_tech_l12_zstd_f1_all_pct": _fmt_pct(maj["all"]["mean_5axis_macro_f1"]),
                "clf_tech_l12_zstd_exact5_all_pct": _fmt_pct(maj["all"]["exact_5_match"]),
            }
        )
        # Load published TF-IDF MantisV2 score from text_lexical.csv (grids: primary / extended)
        tfidf_mantis_orig = ""
        tfidf_mantis_ext = ""
        lex_path = src_ref_dir / "text_lexical.csv"
        if lex_path.exists():
            with lex_path.open() as f_lex:
                for lr in csv.DictReader(f_lex):
                    if lr.get("grid") in ("primary", "original") and lr.get("scope") == "all" and lr.get("tfidf_pct"):
                        tfidf_mantis_orig = f"{float(lr['tfidf_pct']):.4f}"
                    if lr.get("grid") == "extended" and lr.get("scope") == "all" and lr.get("tfidf_pct"):
                        tfidf_mantis_ext = f"{float(lr['tfidf_pct']):.4f}"

        for tag in ("tfidf_ssl_l2", "tfidf_ssl_zstd", "tfidf_ssl_fit_l2"):
            tc = ctrl[tag]
            ct = tc["clf_tech_l12"]
            cp = tc["clf_plain_l12"]
            clow = tc["clf_tech_low250"]
            t2p_f = ct["extra_test"]["tech_to_plain_frozen"]
            is_l2 = tag.endswith("_l2")
            row_tf: dict[str, Any] = {
                "reference": f"control/{tag}",
                "regime": "control",
                "arm": f"control/{tag}",
                "control": tag,
                "clf_tech_to_plain_frozen_acc_pct": _fmt_pct(t2p_f["all"]["mean_5axis_acc"]),
                "clf_tech_to_plain_frozen_exact5_pct": _fmt_pct(t2p_f["all"]["exact_5_match"]),
                "clf_tech_low250_acc_all_pct": _fmt_pct(clow["all"]["mean_5axis_acc"]),
                "clf_tech_low250_exact5_all_pct": _fmt_pct(clow["all"]["exact_5_match"]),
            }
            if is_l2:
                row_tf.update(
                    {
                        "clf_tech_l12_l2_acc_all_pct": _fmt_pct(ct["all"]["mean_5axis_acc"]),
                        "clf_tech_l12_l2_acc_fam_pct": _fmt_pct(ct["familiar"]["mean_5axis_acc"]),
                        "clf_tech_l12_l2_acc_nov_pct": _fmt_pct(ct["novel"]["mean_5axis_acc"]),
                        "clf_tech_l12_l2_f1_all_pct": _fmt_pct(ct["all"]["mean_5axis_macro_f1"]),
                        "clf_tech_l12_l2_active_acc_pct": _fmt_pct(ct["all"]["mean_5axis_active_acc"]),
                        "clf_tech_l12_l2_exact5_all_pct": _fmt_pct(ct["all"]["exact_5_match"]),
                        "clf_tech_l12_l2_exact5_fam_pct": _fmt_pct(ct["familiar"]["exact_5_match"]),
                        "clf_tech_l12_l2_exact5_nov_pct": _fmt_pct(ct["novel"]["exact_5_match"]),
                        "clf_tech_l12_l2_logloss": _fmt_num(ct["mean_test_logloss"], 4),
                        "clf_tech_l12_l2_bound_hits": ct["bound_any_count"],
                        "clf_plain_l12_l2_acc_all_pct": _fmt_pct(cp["all"]["mean_5axis_acc"]),
                        "clf_plain_l12_l2_f1_all_pct": _fmt_pct(cp["all"]["mean_5axis_macro_f1"]),
                        "clf_plain_l12_l2_exact5_all_pct": _fmt_pct(cp["all"]["exact_5_match"]),
                    }
                )
            else:
                row_tf.update(
                    {
                        "clf_tech_l12_zstd_acc_all_pct": _fmt_pct(ct["all"]["mean_5axis_acc"]),
                        "clf_tech_l12_zstd_acc_fam_pct": _fmt_pct(ct["familiar"]["mean_5axis_acc"]),
                        "clf_tech_l12_zstd_acc_nov_pct": _fmt_pct(ct["novel"]["mean_5axis_acc"]),
                        "clf_tech_l12_zstd_f1_all_pct": _fmt_pct(ct["all"]["mean_5axis_macro_f1"]),
                        "clf_tech_l12_zstd_active_acc_pct": _fmt_pct(ct["all"]["mean_5axis_active_acc"]),
                        "clf_tech_l12_zstd_exact5_all_pct": _fmt_pct(ct["all"]["exact_5_match"]),
                        "clf_tech_l12_zstd_exact5_fam_pct": _fmt_pct(ct["familiar"]["exact_5_match"]),
                        "clf_tech_l12_zstd_exact5_nov_pct": _fmt_pct(ct["novel"]["exact_5_match"]),
                        "clf_tech_l12_zstd_logloss": _fmt_num(ct["mean_test_logloss"], 4),
                        "clf_tech_l12_zstd_bound_hits": ct["bound_any_count"],
                        "clf_plain_l12_zstd_acc_all_pct": _fmt_pct(cp["all"]["mean_5axis_acc"]),
                        "clf_plain_l12_zstd_f1_all_pct": _fmt_pct(cp["all"]["mean_5axis_macro_f1"]),
                        "clf_plain_l12_zstd_exact5_all_pct": _fmt_pct(cp["all"]["exact_5_match"]),
                    }
                )
            if tag == "tfidf_ssl_l2":
                row_tf["mantis_orig_r10_pct"] = tfidf_mantis_orig
                row_tf["mantis_ext_r10_pct"] = tfidf_mantis_ext
                row_tf["ord_freq_r2"] = _fmt_num(tc["ordinal_tech"]["osc_freq"]["test_r2"], 4)
                row_tf["ord_freq_mae"] = _fmt_num(tc["ordinal_tech"]["osc_freq"]["test_mae"], 4)
                row_tf["ord_freq_rho"] = _fmt_num(tc["ordinal_tech"]["osc_freq"]["test_spearman"], 4)
                row_tf["ord_event_r2"] = _fmt_num(tc["ordinal_tech"]["event_third"]["test_r2"], 4)
                row_tf["ord_vol_r2"] = _fmt_num(tc["ordinal_tech"]["vol_third"]["test_r2"], 4)
                fr_tf = tc["factor_retrieval_tech"]
                row_tf["fret_tech_raw_map10_pct"] = _fmt_pct(fr_tf["raw"]["all"]["mean_5axis_map10"])
                row_tf["fret_tech_cent_map10_pct"] = _fmt_pct(fr_tf["centered"]["all"]["mean_5axis_map10"])
                row_tf["fret_tech_zstd_map10_pct"] = _fmt_pct(fr_tf["z_std"]["all"]["mean_5axis_map10"])
                if "cw" in fr_tf:
                    row_tf["fret_tech_cw_map10_pct"] = _fmt_pct(fr_tf["cw"]["all"]["mean_5axis_map10"])
                    row_tf["fret_tech_cw_act_map10_pct"] = _fmt_pct(fr_tf["cw"]["all"]["active_5axis_map10"])
                row_tf["fret_tech_raw_act_map10_pct"] = _fmt_pct(fr_tf["raw"]["all"]["active_5axis_map10"])
                pr_tf = tc["paraphrase_retrieval"]
                row_tf["para_raw_cos_r1_pct"] = _fmt_pct(pr_tf["raw"]["cosine"]["all"]["sym_r1"])
                row_tf["para_cent_cos_r1_pct"] = _fmt_pct(pr_tf["centered"]["cosine"]["all"]["sym_r1"])
                row_tf["para_zstd_cos_r1_pct"] = _fmt_pct(pr_tf["z_std"]["cosine"]["all"]["sym_r1"])
                row_tf["para_cw_cos_r1_pct"] = _fmt_pct(pr_tf["cw"]["cosine"]["all"]["sym_r1"])
                row_tf["para_raw_csls_r1_pct"] = _fmt_pct(pr_tf["raw"]["csls"]["all"]["sym_r1"])
                row_tf["para_cw_csls_r1_pct"] = _fmt_pct(pr_tf["cw"]["csls"]["all"]["sym_r1"])
                row_tf["para_raw_cos_mrr_pct"] = _fmt_pct(pr_tf["raw"]["cosine"]["all"]["sym_mrr"])
                row_tf["para_cw_cos_mrr_pct"] = _fmt_pct(pr_tf["cw"]["cosine"]["all"]["sym_mrr"])
            text_csv_rows.append(row_tf)

    if text_csv_rows:
        _write_csv(
            ref_dir / "task_vs_modality_text_runs.csv",
            text_csv_rows,
            list(text_csv_rows[0].keys()),
        )

    # 2. Vision runs CSV (track unrounded float64 metrics separately for exact correlations)
    vis_jsons = sorted((work_dir / "per_run" / "vision").glob("*.json"))
    vis_records: dict[str, dict[str, Any]] = {}
    vis_csv_rows: list[dict[str, Any]] = []
    vis_raw_rows: list[dict[str, Any]] = []
    for jp in vis_jsons:
        rec = json.loads(jp.read_text())
        vis_records[rec["run_ref"]] = rec
        raw_v: dict[str, Any] = {
            "run_ref": rec["run_ref"],
            "experiment": rec["experiment"],
            "regime": rec["regime"],
            "arm": rec["arm"],
            "seed": int(rec["seed"]),
            "is_control": int(rec["is_control"]),
            "last4_lin_acc_pct": float(rec["last4_linear_wide"]["acc"]) * 100.0,
            "last4_lin_macro_f1_pct": float(rec["last4_linear_wide"]["macro_f1"]) * 100.0,
            "l12_lin_acc_pct": float(rec["l12_linear_wide"]["acc"]) * 100.0,
            "l12_lin_macro_f1_pct": float(rec["l12_linear_wide"]["macro_f1"]) * 100.0,
        }
        row: dict[str, Any] = {
            "run_ref": rec["run_ref"],
            "experiment": rec["experiment"],
            "regime": rec["regime"],
            "arm": rec["arm"],
            "loss": rec["loss"],
            "normalization": rec["normalization"],
            "batch": rec["batch"],
            "seed": rec["seed"],
            "is_control": int(rec["is_control"]),
            "eval_split": rec["eval_split"],
            "last4_lin_acc_pct": _fmt_pct(rec["last4_linear_wide"]["acc"]),
            "last4_lin_macro_f1_pct": _fmt_pct(rec["last4_linear_wide"]["macro_f1"]),
            "last4_lin_logloss": _fmt_num(rec["last4_linear_wide"]["log_loss"], 4),
            "last4_lin_best_c": rec["last4_linear_wide"]["best_c"],
            "last4_lin_bound_hit": int(rec["last4_linear_wide"]["hit_any_bound"]),
            "last4_lin_maxiter_hit": int(rec["last4_linear_wide"]["final_max_iter_hit"]),
            "last4_lin_hist_acc_pct": _fmt_pct(rec["last4_linear_hist_grid"]["acc"]),
            "l12_lin_acc_pct": _fmt_pct(rec["l12_linear_wide"]["acc"]),
            "l12_lin_macro_f1_pct": _fmt_pct(rec["l12_linear_wide"]["macro_f1"]),
            "l12_lin_l2prep_acc_pct": _fmt_pct(rec["l12_linear_l2_prep"]["acc"]),
            "l12_lin_best_c": rec["l12_linear_wide"]["best_c"],
            "l12_lin_bound_hit": int(rec["l12_linear_wide"]["hit_any_bound"]),
            "l12_lin_maxiter_hit": int(rec["l12_linear_wide"]["final_max_iter_hit"]),
            "l12_cw_alpha_lw": _fmt_num(
                rec["l12_class_ret_eval_to_train"]["diagnostics"].get("cw_alpha_lw"), 4
            ),
            "last4_cw_alpha_lw": _fmt_num(
                rec["last4_class_ret_eval_to_train"]["diagnostics"].get("cw_alpha_lw"), 4
            ),
            "eval_train_max_cos_p99": _fmt_num(rec.get("eval_train_max_cos_p99"), 4),
            "eval_train_max_cos_max": _fmt_num(rec.get("eval_train_max_cos_max"), 6),
        }
        for rep in ("last4", "l12"):
            et = rec[f"{rep}_class_ret_eval_to_train"]
            ee = rec[f"{rep}_class_ret_eval_to_eval"]
            cr = rec[f"{rep}_crop_retrieval"]
            for mode in ("raw", "centered", "z_std", "cw"):
                raw_v[f"{rep}_et_{mode}_map10_pct"] = float(et[mode]["map_at_10"]) * 100.0
                raw_v[f"{rep}_et_{mode}_macro_map10_pct"] = float(et[mode]["macro_map_at_10"]) * 100.0
                raw_v[f"{rep}_ee_{mode}_map10_pct"] = float(ee[mode]["map_at_10"]) * 100.0
                raw_v[f"{rep}_crop_{mode}_full_r1_pct"] = float(cr[mode]["full_sym_r1"]) * 100.0
                raw_v[f"{rep}_crop_{mode}_wc_r1_pct"] = float(cr[mode]["wc_sym_r1"]) * 100.0

                row[f"{rep}_et_{mode}_map10_pct"] = _fmt_pct(et[mode]["map_at_10"])
                row[f"{rep}_et_{mode}_macro_map10_pct"] = _fmt_pct(et[mode]["macro_map_at_10"])
                row[f"{rep}_et_{mode}_hit1_pct"] = _fmt_pct(et[mode]["hit1"])
                row[f"{rep}_et_{mode}_p10_pct"] = _fmt_pct(et[mode]["p_at_10"])
                row[f"{rep}_et_{mode}_hit10_pct"] = _fmt_pct(et[mode]["hit_at_10"])
                row[f"{rep}_ee_{mode}_map10_pct"] = _fmt_pct(ee[mode]["map_at_10"])
                row[f"{rep}_ee_{mode}_macro_map10_pct"] = _fmt_pct(ee[mode]["macro_map_at_10"])
                row[f"{rep}_crop_{mode}_full_r1_pct"] = _fmt_pct(cr[mode]["full_sym_r1"])
                row[f"{rep}_crop_{mode}_full_r10_pct"] = _fmt_pct(cr[mode]["full_sym_r10"])
                row[f"{rep}_crop_{mode}_full_mrr_pct"] = _fmt_pct(cr[mode]["full_sym_mrr"])
                row[f"{rep}_crop_{mode}_sub4735_r1_pct"] = _fmt_pct(cr[mode].get("sub4735_sym_r1"))
                row[f"{rep}_crop_{mode}_wc_r1_pct"] = _fmt_pct(cr[mode]["wc_sym_r1"])
                row[f"{rep}_crop_{mode}_wc_macro_r1_pct"] = _fmt_pct(cr[mode]["wc_macro_sym_r1"])
                row[f"{rep}_crop_{mode}_wc_mrr_pct"] = _fmt_pct(cr[mode]["wc_sym_mrr"])
        vis_raw_rows.append(raw_v)
        vis_csv_rows.append(row)

    if vis_csv_rows:
        _write_csv(
            ref_dir / "task_vs_modality_vision_runs.csv",
            vis_csv_rows,
            list(vis_csv_rows[0].keys()),
        )

    # 3. Key Paired Bootstrap Contrasts (Text & Vision)
    paired_rows: list[dict[str, Any]] = []

    def _load_text_npz(ref: str) -> dict[str, np.ndarray]:
        if ref.startswith("control/"):
            tag = ref.split("/", 1)[1]
            z = np.load(work_dir / "per_run" / "text_controls.npz")
            return {k[len(tag) + 2 :]: z[k] for k in z.files if k.startswith(f"{tag}__")}
        z = np.load(work_dir / "per_run" / "text" / f"{_safe_slug(ref)}.npz")
        return {k: z[k] for k in z.files}

    text_contrasts: list[tuple[str, str, list[str], list[str]]] = [
        # Paramfree warm LN vs BN & loss comparisons
        (
            "public_warm_paramfree_ln_b128",
            "MMSE-LW LN vs SIGReg LN (warm B=128)",
            ["text-paramfree-sweep/warm-mmse-lw-ln-b128-s42"],
            ["text-paramfree-sweep/warm-sigreg-hist-ln-b128-s42"],
        ),
        (
            "public_warm_paramfree_ln_b128",
            "MMSE-LW LN vs Shared Gauss LN (warm B=128)",
            ["text-paramfree-sweep/warm-mmse-lw-ln-b128-s42"],
            ["text-paramfree-sweep/warm-shared-gauss-ln-b128-s42"],
        ),
        (
            "public_warm_paramfree_ln_b128",
            "Log-Det SNR LN vs SIGReg LN (warm B=128)",
            ["text-paramfree-sweep/warm-logdet-snr-ln-b128-s42"],
            ["text-paramfree-sweep/warm-sigreg-hist-ln-b128-s42"],
        ),
        (
            "public_warm_paramfree_ln_b128",
            "CC-PR exact_b1 LN vs SIGReg LN (warm B=128)",
            ["text-paramfree-sweep/warm-ccpr-exact-b1-ln-b128-s42"],
            ["text-paramfree-sweep/warm-sigreg-hist-ln-b128-s42"],
        ),
        (
            "public_warm_paramfree_bn_b128",
            "MMSE-LW BN vs SIGReg BN (warm B=128)",
            ["text-paramfree-sweep/warm-mmse-lw-bn-b128-s42"],
            ["text-paramfree-sweep/warm-sigreg-hist-bn-b128-s42"],
        ),
        (
            "public_warm_paramfree_bn_b128",
            "MMSE-LW LN vs MMSE-LW BN (norm sensitivity)",
            ["text-paramfree-sweep/warm-mmse-lw-ln-b128-s42"],
            ["text-paramfree-sweep/warm-mmse-lw-bn-b128-s42"],
        ),
        (
            "public_warm_paramfree_bn_b128",
            "SIGReg LN vs SIGReg BN (norm sensitivity)",
            ["text-paramfree-sweep/warm-sigreg-hist-ln-b128-s42"],
            ["text-paramfree-sweep/warm-sigreg-hist-bn-b128-s42"],
        ),
        (
            "public_warm_paramfree_bn_b128",
            "Shared Gauss LN vs Shared Gauss BN (norm sensitivity)",
            ["text-paramfree-sweep/warm-shared-gauss-ln-b128-s42"],
            ["text-paramfree-sweep/warm-shared-gauss-bn-b128-s42"],
        ),
        (
            "public_warm_paramfree_ln_b128",
            "MMSE-LW LN vs untouched pretrained BERT",
            ["text-paramfree-sweep/warm-mmse-lw-ln-b128-s42"],
            ["initial-warm_base-42"],
        ),
        (
            "public_warm_paramfree_ln_b128",
            "MMSE-LW LN vs TF-IDF (SSL L2)",
            ["text-paramfree-sweep/warm-mmse-lw-ln-b128-s42"],
            ["control/tfidf_ssl_l2"],
        ),
        # Angular Log-MMD vs Wristband
        (
            "public_warm_ang_vs_wb_batch_b128",
            "Angular Log-MMD vs Full Wristband (warm BN B=128)",
            ["text-angular-mmd-vs-wristband/warm-ang-mmd-bn-b128-s42"],
            ["text-angular-mmd-vs-wristband/warm-wristband-bn-b128-s42"],
        ),
        # Warm B=32 CC-PR floor
        (
            "public_warm_ccpr_floor_ln_b32",
            "CC-PR exact_b1 vs inv_d (warm LN B=32)",
            ["text-ccpr-floor/warm-ln-b32-exact-b1-s42"],
            ["text-ccpr-floor/warm-ln-b32-inv-d-s42"],
        ),
        # Scratch B=32 singularity
        (
            "scratch_singularity_layer_b32",
            "MMSE-LW vs Unshrunk MMSE (scratch LN B=32)",
            ["text-scratch-b32-singularity/scratch-b32-mmse-lw-ln-s42"],
            ["text-scratch-b32-singularity/scratch-b32-unshrunk-mmse-ln-s42"],
        ),
        (
            "scratch_singularity_layer_b32",
            "MMSE-LW vs SIGReg (scratch LN B=32)",
            ["text-scratch-b32-singularity/scratch-b32-mmse-lw-ln-s42"],
            ["text-scratch-b32-singularity/scratch-b32-sigreg-hist-ln-s42"],
        ),
        (
            "scratch_singularity_layer_b32",
            "MMSE-LW vs Shared Gauss (scratch LN B=32)",
            ["text-scratch-b32-singularity/scratch-b32-mmse-lw-ln-s42"],
            ["text-scratch-b32-singularity/scratch-b32-shared-gauss-ln-s42"],
        ),
        (
            "scratch_singularity_layer_b32",
            "CC-PR exact_b1 vs inv_d (scratch LN B=32)",
            ["text-scratch-b32-singularity/scratch-b32-ccpr-exact-b1-ln-s42"],
            ["text-scratch-b32-singularity/scratch-b32-ccpr-inv-d-ln-s42"],
        ),
        (
            "scratch_singularity_layer_b32",
            "Log-Det SNR vs SIGReg (scratch LN B=32)",
            ["text-scratch-b32-singularity/scratch-b32-logdet-snr-ln-s42"],
            ["text-scratch-b32-singularity/scratch-b32-sigreg-hist-ln-s42"],
        ),
        (
            "scratch_ccpr_scaling_layer_b32",
            "CC-PR D=1024 B=32 LN exact_b1 vs inv_d",
            ["text-ccpr-width-batch-scaling/ln-d1024-b32-exact-b1-s42"],
            ["text-ccpr-width-batch-scaling/ln-d1024-b32-inv-d-s42"],
        ),
        # Scratch 20k LN: SWD vs SIGReg and vs controls
        (
            "scratch_20k_ln_b128",
            "20k base Sph log-SWD vs Sph log-SIGReg",
            ["text-scratch-20k-ln/base-20k-sph-log-swd-s42", "text-scratch-20k-ln/base-20k-sph-log-swd-s43"],
            ["text-scratch-20k-ln/base-20k-sph-log-sigreg-s42", "text-scratch-20k-ln/base-20k-sph-log-sigreg-s43"],
        ),
        (
            "scratch_20k_ln_b128",
            "20k base Sph log-SWD vs untrained scratch_small",
            ["text-scratch-20k-ln/base-20k-sph-log-swd-s42", "text-scratch-20k-ln/base-20k-sph-log-swd-s43"],
            ["initial-scratch_small-42", "initial-scratch_small-43"],
        ),
        (
            "scratch_20k_ln_b128",
            "20k base Sph log-SWD vs TF-IDF (SSL L2)",
            ["text-scratch-20k-ln/base-20k-sph-log-swd-s42", "text-scratch-20k-ln/base-20k-sph-log-swd-s43"],
            ["control/tfidf_ssl_l2", "control/tfidf_ssl_l2"],
        ),
        (
            "scratch_20k_ln_b128",
            "20k base Sph log-SIGReg vs untrained scratch_small",
            ["text-scratch-20k-ln/base-20k-sph-log-sigreg-s42", "text-scratch-20k-ln/base-20k-sph-log-sigreg-s43"],
            ["initial-scratch_small-42", "initial-scratch_small-43"],
        ),
        # Spherical p-flip warm vs scratch
        (
            "public_warm_spherical_p_flip_bn_b128",
            "Warm BN Sph log-SWD p=0.50 vs p=0.25",
            ["text-spherical-p-flip/warm-swd-p0p5-s42", "text-spherical-p-flip/warm-swd-p0p5-s43"],
            ["text-spherical-p-flip/warm-swd-p0p25-s42", "text-spherical-p-flip/warm-swd-p0p25-s43"],
        ),
        (
            "scratch_spherical_p_flip_bn_b128",
            "Scratch BN Sph log-SWD p=0.50 vs p=0.25",
            ["text-spherical-p-flip/scratch-swd-p0p5-s42", "text-spherical-p-flip/scratch-swd-p0p5-s43"],
            ["text-spherical-p-flip/scratch-swd-p0p25-s42", "text-spherical-p-flip/scratch-swd-p0p25-s43"],
        ),
        (
            "public_warm_spherical_p_flip_bn_b128",
            "Warm BN Sph log-SIGReg p=0.50 vs p=0.25",
            ["text-spherical-p-flip/warm-sigreg-p0p5-s42", "text-spherical-p-flip/warm-sigreg-p0p5-s43"],
            ["text-spherical-p-flip/warm-sigreg-p0p25-s42", "text-spherical-p-flip/warm-sigreg-p0p25-s43"],
        ),
        (
            "scratch_spherical_p_flip_bn_b128",
            "Scratch BN Sph log-SIGReg p=0.50 vs p=0.25",
            ["text-spherical-p-flip/scratch-sigreg-p0p5-s42", "text-spherical-p-flip/scratch-sigreg-p0p5-s43"],
            ["text-spherical-p-flip/scratch-sigreg-p0p25-s42", "text-spherical-p-flip/scratch-sigreg-p0p25-s43"],
        ),
    ]

    for regime, label, refs_a, refs_b in text_contrasts:
        if not all((r.startswith("control/") or r in text_records) for r in refs_a + refs_b):
            continue
        npzs_a = [_load_text_npz(r) for r in refs_a]
        npzs_b = [_load_text_npz(r) for r in refs_b]
        metric_specs = [
            ("clf_tech_l12_zstd_acc", "clf_tech_z__per_row_acc", "clf_tech__per_row_acc"),
            ("clf_tech_l12_zstd_exact5", "clf_tech_z__per_row_exact5", "clf_tech__per_row_exact5"),
            (
                "clf_tech_to_plain_frozen_acc",
                "clf_tech_z__extra__tech_to_plain_frozen__per_row_acc",
                "clf_tech__extra__tech_to_plain_frozen__per_row_acc",
            ),
            ("clf_plain_l12_zstd_acc", "clf_plain_z__per_row_acc", "clf_plain__per_row_acc"),
            ("clf_low250_acc", "clf_low250_z__per_row_acc", "clf_low250__per_row_acc"),
            ("fret_tech_raw_map10", "fret_tech__raw__ap10", "fret__raw__ap10"),
            ("fret_tech_cw_map10", "fret_tech__cw__ap10", "fret__cw__ap10"),
            ("para_raw_cos_r1", "para__raw__cosine__sym_r1", "para__raw__cosine__sym_r1"),
            ("para_cw_cos_r1", "para__cw__cosine__sym_r1", "para__cw__cosine__sym_r1"),
            ("mantis_ext_r10", "mantis_ext_csls_at10", None),
            ("mantis_orig_r10", "mantis_orig_csls_at10", None),
        ]
        for m_name, key_bank, key_ctrl in metric_specs:
            arrs_a, arrs_b = [], []
            ok = True
            for r, z in zip(refs_a, npzs_a, strict=True):
                k = key_ctrl if r.startswith("control/") else key_bank
                if k is None or k not in z:
                    ok = False
                    break
                arrs_a.append(z[k])
            for r, z in zip(refs_b, npzs_b, strict=True):
                k = key_ctrl if r.startswith("control/") else key_bank
                if k is None or k not in z:
                    ok = False
                    break
                arrs_b.append(z[k])
            if not ok:
                continue
            bs = block_bootstrap_contrast(
                blocks_t, scopes_t, np.stack(arrs_a, axis=0), np.stack(arrs_b, axis=0)
            )
            for sc in ("all", "familiar", "novel"):
                paired_rows.append(
                    {
                        "modality": "text",
                        "regime": regime,
                        "contrast": label,
                        "metric": m_name,
                        "scope": sc,
                        "diff_pp": _fmt_num(bs[sc]["diff"], 3),
                        "ci95_lo_pp": _fmt_num(bs[sc]["ci95"][0], 3),
                        "ci95_hi_pp": _fmt_num(bs[sc]["ci95"][1], 3),
                        "by_seed_pp": ";".join(f"{v:.2f}" for v in bs[sc]["by_seed"]),
                        "n_queries": bs[sc]["n_rows"],
                        "n_resampling_units": len(np.unique(blocks_t)),
                    }
                )

        # Also exact recomputed Macro-F1 bootstrap for tech L12
        if all("clf_tech_z__preds" in z or "clf_tech__preds" in z for z in npzs_a + npzs_b):
            pa_stack = np.stack(
                [z["clf_tech__preds"] if r.startswith("control/") else z["clf_tech_z__preds"] for r, z in zip(refs_a, npzs_a, strict=True)],
                axis=0,
            )  # (n_seeds, 5, N)
            pb_stack = np.stack(
                [z["clf_tech__preds"] if r.startswith("control/") else z["clf_tech_z__preds"] for r, z in zip(refs_b, npzs_b, strict=True)],
                axis=0,
            )
            mf1_bs = block_bootstrap_macro_f1_contrast(
                blocks_t,
                scopes_t,
                y_true_axes,
                [pa_stack[:, i, :] for i in range(len(FACTOR_AXES))],
                [pb_stack[:, i, :] for i in range(len(FACTOR_AXES))],
                n_cls_axes,
            )
            for sc in ("all", "familiar", "novel"):
                paired_rows.append(
                    {
                        "modality": "text",
                        "regime": regime,
                        "contrast": label,
                        "metric": "clf_tech_l12_zstd_macro_f1",
                        "scope": sc,
                        "diff_pp": _fmt_num(mf1_bs[sc]["diff"], 3),
                        "ci95_lo_pp": _fmt_num(mf1_bs[sc]["ci95"][0], 3),
                        "ci95_hi_pp": _fmt_num(mf1_bs[sc]["ci95"][1], 3),
                        "by_seed_pp": ";".join(f"{v:.2f}" for v in mf1_bs[sc]["by_seed"]),
                        "n_queries": len(blocks_t) if sc == "all" else len(blocks_t) // 2,
                        "n_resampling_units": len(np.unique(blocks_t)),
                    }
                )

    # Vision paired contrasts
    def _load_vis_npz(ref: str) -> dict[str, np.ndarray]:
        z = np.load(work_dir / "per_run" / "vision" / f"{_safe_slug(ref)}.npz")
        return {k: z[k] for k in z.files}

    vision_contrasts: list[tuple[str, str, list[str], list[str], bool]] = [
        # (regime, label, refs_a, refs_b, is_galaxy10)
        (
            "imagenette_bn_b256",
            "SIGReg vs MMSE-LW (ImageNette BN B=256)",
            ["imagenette-400ep/sigreg-l0p02-s42", "imagenette-400ep/sigreg-l0p02-s43"],
            ["imagenette-400ep/mmse-lw-s42", "imagenette-400ep/mmse-lw-s43"],
            False,
        ),
        (
            "imagenette_bn_b256",
            "SIGReg vs Shared Gauss (ImageNette BN B=256)",
            ["imagenette-400ep/sigreg-l0p02-s42", "imagenette-400ep/sigreg-l0p02-s43"],
            ["imagenette-400ep/shared-gauss-s42", "imagenette-400ep/shared-gauss-s43"],
            False,
        ),
        (
            "imagenette_bn_b256",
            "SIGReg vs CC-PR inv_d (ImageNette BN B=256)",
            ["imagenette-400ep/sigreg-l0p02-s42", "imagenette-400ep/sigreg-l0p02-s43"],
            ["imagenette-400ep/ccpr-invd-s42", "imagenette-400ep/ccpr-invd-s43"],
            False,
        ),
        (
            "imagenette_bn_b256",
            "SIGReg vs Log-Det SNR (ImageNette BN B=256)",
            ["imagenette-400ep/sigreg-l0p02-s42", "imagenette-400ep/sigreg-l0p02-s43"],
            ["imagenette-400ep/logdet-snr-s42", "imagenette-400ep/logdet-snr-s43"],
            False,
        ),
        (
            "imagenette_bn_b256",
            "Log-Det SNR vs MMSE-LW (ImageNette BN B=256)",
            ["imagenette-400ep/logdet-snr-s42", "imagenette-400ep/logdet-snr-s43"],
            ["imagenette-400ep/mmse-lw-s42", "imagenette-400ep/mmse-lw-s43"],
            False,
        ),
        (
            "imagenette_bn_b256",
            "SIGReg vs InfoNCE (ImageNette BN B=256)",
            ["imagenette-400ep/sigreg-l0p02-s42", "imagenette-400ep/sigreg-l0p02-s43"],
            ["imagenette-400ep/infonce-t0p1-s42", "imagenette-400ep/infonce-t0p1-s43"],
            False,
        ),
        (
            "imagenette_bn_b256",
            "Sph log-SIGReg vs Sph log-SWD (ImageNette BN B=256)",
            ["imagenette-400ep/sph-log-sigreg-s42", "imagenette-400ep/sph-log-sigreg-s43"],
            ["imagenette-400ep/sph-log-swd-s42", "imagenette-400ep/sph-log-swd-s43"],
            False,
        ),
        (
            "galaxy10_bn_b256",
            "Sph log-SWD vs Shared Gauss (Galaxy10 BN B=256)",
            ["galaxy10-400ep/sph-log-swd-s42", "galaxy10-400ep/sph-log-swd-s43"],
            ["galaxy10-400ep/shared-gauss-s42", "galaxy10-400ep/shared-gauss-s43"],
            True,
        ),
        (
            "galaxy10_bn_b256",
            "Sph log-SWD vs MMSE-LW (Galaxy10 BN B=256)",
            ["galaxy10-400ep/sph-log-swd-s42", "galaxy10-400ep/sph-log-swd-s43"],
            ["galaxy10-400ep/mmse-lw-s42", "galaxy10-400ep/mmse-lw-s43"],
            True,
        ),
        (
            "galaxy10_bn_b256",
            "Log-Det SNR vs SIGReg (Galaxy10 BN B=256)",
            ["galaxy10-400ep/logdet-snr-s42", "galaxy10-400ep/logdet-snr-s43"],
            ["galaxy10-400ep/sigreg-l0p02-s42", "galaxy10-400ep/sigreg-l0p02-s43"],
            True,
        ),
        (
            "galaxy10_bn_b256",
            "VISReg 4:1 vs Sph log-SWD (Galaxy10 BN B=256)",
            ["galaxy10-400ep/visreg-41-l0p6-s42", "galaxy10-400ep/visreg-41-l0p6-s43"],
            ["galaxy10-400ep/sph-log-swd-s42", "galaxy10-400ep/sph-log-swd-s43"],
            True,
        ),
        (
            "imagenette_ln_b256",
            "MMSE-LW vs SIGReg (ImageNette LN B=256)",
            ["imagenette-ln-and-small-batch/ln-b256-mmse-lw-s42", "imagenette-ln-and-small-batch/ln-b256-mmse-lw-s43"],
            ["imagenette-ln-and-small-batch/ln-b256-sigreg-l0p02-s42", "imagenette-ln-and-small-batch/ln-b256-sigreg-l0p02-s43"],
            False,
        ),
        (
            "imagenette_ln_b256",
            "MMSE-LW vs CC-PR exact_b1 (ImageNette LN B=256)",
            ["imagenette-ln-and-small-batch/ln-b256-mmse-lw-s42", "imagenette-ln-and-small-batch/ln-b256-mmse-lw-s43"],
            ["imagenette-ln-and-small-batch/ln-b256-ccpr-exact-b1-s42", "imagenette-ln-and-small-batch/ln-b256-ccpr-exact-b1-s43"],
            False,
        ),
        (
            "imagenette_ln_b256",
            "MMSE-LW vs Shared Gauss (ImageNette LN B=256)",
            ["imagenette-ln-and-small-batch/ln-b256-mmse-lw-s42", "imagenette-ln-and-small-batch/ln-b256-mmse-lw-s43"],
            ["imagenette-ln-and-small-batch/ln-b256-shared-gauss-s42", "imagenette-ln-and-small-batch/ln-b256-shared-gauss-s43"],
            False,
        ),
        (
            "imagenette_ln_vs_bn_b256",
            "MMSE-LW LN vs BN (ImageNette B=256)",
            ["imagenette-ln-and-small-batch/ln-b256-mmse-lw-s42", "imagenette-ln-and-small-batch/ln-b256-mmse-lw-s43"],
            ["imagenette-400ep/mmse-lw-s42", "imagenette-400ep/mmse-lw-s43"],
            False,
        ),
        (
            "imagenette_ln_vs_bn_b256",
            "SIGReg LN vs BN (ImageNette B=256)",
            ["imagenette-ln-and-small-batch/ln-b256-sigreg-l0p02-s42", "imagenette-ln-and-small-batch/ln-b256-sigreg-l0p02-s43"],
            ["imagenette-400ep/sigreg-l0p02-s42", "imagenette-400ep/sigreg-l0p02-s43"],
            False,
        ),
        (
            "imagenette_ln_vs_bn_b256",
            "Shared Gauss LN vs BN (ImageNette B=256)",
            ["imagenette-ln-and-small-batch/ln-b256-shared-gauss-s42", "imagenette-ln-and-small-batch/ln-b256-shared-gauss-s43"],
            ["imagenette-400ep/shared-gauss-s42", "imagenette-400ep/shared-gauss-s43"],
            False,
        ),
        (
            "imagenette_ln_vs_bn_b256",
            "CC-PR exact_b1 LN vs inv_d BN (ImageNette B=256)",
            ["imagenette-ln-and-small-batch/ln-b256-ccpr-exact-b1-s42", "imagenette-ln-and-small-batch/ln-b256-ccpr-exact-b1-s43"],
            ["imagenette-400ep/ccpr-invd-s42", "imagenette-400ep/ccpr-invd-s43"],
            False,
        ),
        (
            "imagenette_ln_b32",
            "MMSE-LW vs Unshrunk MMSE (ImageNette LN B=32)",
            ["imagenette-ln-and-small-batch/ln-b32-mmse-lw-s42"],
            ["imagenette-ln-and-small-batch/ln-b32-unshrunk-mmse-s42"],
            False,
        ),
        (
            "imagenette_ln_b32",
            "MMSE-LW vs CC-PR exact_b1 (ImageNette LN B=32)",
            ["imagenette-ln-and-small-batch/ln-b32-mmse-lw-s42"],
            ["imagenette-ln-and-small-batch/ln-b32-ccpr-exact-b1-s42"],
            False,
        ),
        (
            "imagenette_ln_b32",
            "CC-PR exact_b1 vs CC-PR inv_d (ImageNette LN B=32)",
            ["imagenette-ln-and-small-batch/ln-b32-ccpr-exact-b1-s42"],
            ["imagenette-ln-and-small-batch/ln-b32-ccpr-invd-s42"],
            False,
        ),
        (
            "imagenette_ln_b32",
            "MMSE-LW vs SIGReg (ImageNette LN B=32)",
            ["imagenette-ln-and-small-batch/ln-b32-mmse-lw-s42"],
            ["imagenette-ln-and-small-batch/ln-b32-sigreg-l0p02-s42"],
            False,
        ),
        (
            "imagenette_ln_b32",
            "MMSE-LW vs Shared Gauss (ImageNette LN B=32)",
            ["imagenette-ln-and-small-batch/ln-b32-mmse-lw-s42"],
            ["imagenette-ln-and-small-batch/ln-b32-shared-gauss-s42"],
            False,
        ),
    ]

    # Cache canonical y_eval and y_crop_eval per dataset
    y_ev_cache: dict[str, np.ndarray] = {}
    y_crop_cache: dict[str, np.ndarray] = {}
    for ds_key, sample_ref in (
        ("imagenette", "imagenette-400ep/sigreg-l0p02-s42"),
        ("galaxy10", "galaxy10-400ep/sph-log-swd-s42"),
    ):
        h = load(sample_ref, cache_dir=cache_dir, offline=offline)
        y_ev_cache[ds_key] = h.y("val" if ds_key == "imagenette" else "test")
        y_tr_d = h.y("train")
        _, ev_h = make_stratified_half_split(y_tr_d, seed=42)
        y_crop_cache[ds_key] = y_tr_d[ev_h]

    for regime, label, refs_a, refs_b, is_g10 in vision_contrasts:
        if not all(r in vis_records for r in refs_a + refs_b):
            continue
        ds_key = "galaxy10" if is_g10 else "imagenette"
        y_ev = y_ev_cache[ds_key]
        y_cr = y_crop_cache[ds_key]
        npzs_a = [_load_vis_npz(r) for r in refs_a]
        npzs_b = [_load_vis_npz(r) for r in refs_b]

        # Linear accuracy & Macro-F1
        for rep in ("last4", "l12"):
            pa = np.stack([z[f"{rep}__lin_wide_preds"] for z in npzs_a], axis=0)
            pb = np.stack([z[f"{rep}__lin_wide_preds"] for z in npzs_b], axis=0)
            bs_acc = query_bootstrap_contrast(
                y_ev, (pa == y_ev[None, :]).astype(np.float64), (pb == y_ev[None, :]).astype(np.float64)
            )
            paired_rows.append(
                {
                    "modality": "vision",
                    "regime": regime,
                    "contrast": label,
                    "metric": f"{rep}_lin_acc",
                    "scope": "micro",
                    "diff_pp": _fmt_num(bs_acc["diff"], 3),
                    "ci95_lo_pp": _fmt_num(bs_acc["ci95"][0], 3),
                    "ci95_hi_pp": _fmt_num(bs_acc["ci95"][1], 3),
                    "by_seed_pp": ";".join(f"{v:.2f}" for v in bs_acc["by_seed"]),
                    "n_queries": bs_acc["n_queries"],
                    "n_resampling_units": bs_acc["n_queries"],
                }
            )
            if is_g10:
                bs_f1 = vision_macro_f1_bootstrap_contrast(y_ev, pa, pb, 10, stratified=True)
                paired_rows.append(
                    {
                        "modality": "vision",
                        "regime": regime,
                        "contrast": label,
                        "metric": f"{rep}_lin_macro_f1",
                        "scope": "macro",
                        "diff_pp": _fmt_num(bs_f1["diff"], 3),
                        "ci95_lo_pp": _fmt_num(bs_f1["ci95"][0], 3),
                        "ci95_hi_pp": _fmt_num(bs_f1["ci95"][1], 3),
                        "by_seed_pp": ";".join(f"{v:.2f}" for v in bs_f1["by_seed"]),
                        "n_queries": bs_f1["n_queries"],
                        "n_resampling_units": bs_f1["n_queries"],
                    }
                )

            # Class retrieval mAP@10 & Hit@1 (raw, z_std, cw)
            for mode in ("raw", "z_std", "cw"):
                for m_key, m_lbl in (("ap10", "map10"), ("hit1", "hit1")):
                    sa = np.stack([z[f"{rep}__et__{mode}__{m_key}"] for z in npzs_a], axis=0)
                    sb = np.stack([z[f"{rep}__et__{mode}__{m_key}"] for z in npzs_b], axis=0)
                    bs_m = query_bootstrap_contrast(y_ev, sa, sb, stratified=False, macro=False)
                    paired_rows.append(
                        {
                            "modality": "vision",
                            "regime": regime,
                            "contrast": label,
                            "metric": f"{rep}_et_{mode}_{m_lbl}",
                            "scope": "micro",
                            "diff_pp": _fmt_num(bs_m["diff"], 3),
                            "ci95_lo_pp": _fmt_num(bs_m["ci95"][0], 3),
                            "ci95_hi_pp": _fmt_num(bs_m["ci95"][1], 3),
                            "by_seed_pp": ";".join(f"{v:.2f}" for v in bs_m["by_seed"]),
                            "n_queries": bs_m["n_queries"],
                            "n_resampling_units": bs_m["n_queries"],
                        }
                    )
                    if is_g10:
                        bs_mac = query_bootstrap_contrast(y_ev, sa, sb, stratified=True, macro=True)
                        paired_rows.append(
                            {
                                "modality": "vision",
                                "regime": regime,
                                "contrast": label,
                                "metric": f"{rep}_et_{mode}_{m_lbl}",
                                "scope": "macro",
                                "diff_pp": _fmt_num(bs_mac["diff"], 3),
                                "ci95_lo_pp": _fmt_num(bs_mac["ci95"][0], 3),
                                "ci95_hi_pp": _fmt_num(bs_mac["ci95"][1], 3),
                                "by_seed_pp": ";".join(f"{v:.2f}" for v in bs_mac["by_seed"]),
                                "n_queries": bs_mac["n_queries"],
                                "n_resampling_units": bs_mac["n_queries"],
                            }
                        )

            # Crop retrieval full R@1 & MRR (raw vs cw)
            for mode in ("raw", "cw"):
                sa = np.stack([z[f"{rep}__crop__{mode}__full_r1"] for z in npzs_a], axis=0)
                sb = np.stack([z[f"{rep}__crop__{mode}__full_r1"] for z in npzs_b], axis=0)
                bs_cr = query_bootstrap_contrast(y_cr, sa, sb, stratified=False, macro=False)
                paired_rows.append(
                    {
                        "modality": "vision",
                        "regime": regime,
                        "contrast": label,
                        "metric": f"{rep}_crop_{mode}_full_r1",
                        "scope": "micro",
                        "diff_pp": _fmt_num(bs_cr["diff"], 3),
                        "ci95_lo_pp": _fmt_num(bs_cr["ci95"][0], 3),
                        "ci95_hi_pp": _fmt_num(bs_cr["ci95"][1], 3),
                        "by_seed_pp": ";".join(f"{v:.2f}" for v in bs_cr["by_seed"]),
                        "n_queries": bs_cr["n_queries"],
                        "n_resampling_units": bs_cr["n_queries"],
                    }
                )

    if paired_rows:
        _write_csv(
            ref_dir / "task_vs_modality_paired.csv",
            paired_rows,
            list(paired_rows[0].keys()),
        )

    # 4. Regime-stratified Rank Correlations, Two-Seed Reliability & Cross-Seed Checks (UNROUNDED float64)
    corr_rows: list[dict[str, Any]] = []

    def _add_corr(
        modality: str,
        regime: str,
        subset_label: str,
        metric_a: str,
        metric_b: str,
        arm_map_a: dict[str, list[tuple[int, float]]],
        arm_map_b: dict[str, list[tuple[int, float]]],
    ) -> None:
        shared_arms = sorted(set(arm_map_a) & set(arm_map_b))
        if len(shared_arms) < 4:
            return
        vals_a = np.array([np.mean([v for _, v in arm_map_a[arm]]) for arm in shared_arms], dtype=np.float64)
        vals_b = np.array([np.mean([v for _, v in arm_map_b[arm]]) for arm in shared_arms], dtype=np.float64)
        ra = rank_agreement(vals_a, vals_b)

        # Within-task two-seed rank reliability & cross-seed cross-task correlation
        s42_a, s43_a, s42_b, s43_b = [], [], [], []
        for arm in shared_arms:
            da = dict(arm_map_a[arm])
            db = dict(arm_map_b[arm])
            if 42 in da and 43 in da and 42 in db and 43 in db:
                s42_a.append(da[42])
                s43_a.append(da[43])
                s42_b.append(db[42])
                s43_b.append(db[43])
        if len(s42_a) >= 3:
            ceil_a = rank_agreement(np.array(s42_a), np.array(s43_a))["spearman_rho"]
            ceil_b = rank_agreement(np.array(s42_b), np.array(s43_b))["spearman_rho"]
            x1 = rank_agreement(np.array(s42_a), np.array(s43_b))["spearman_rho"]
            x2 = rank_agreement(np.array(s43_a), np.array(s42_b))["spearman_rho"]
            xseed_rho = float(np.nanmean([x1, x2]))
            range_a = float(np.ptp(vals_a))
            spread_a = float(np.mean(np.abs(np.array(s42_a) - np.array(s43_a))))
        else:
            ceil_a = ceil_b = xseed_rho = range_a = spread_a = float("nan")

        corr_rows.append(
            {
                "modality": modality,
                "regime": regime,
                "subset": subset_label,
                "metric_a": metric_a,
                "metric_b": metric_b,
                "n_arms": ra["n"],
                "spearman_rho": _fmt_num(ra["spearman_rho"], 4),
                "kendall_tau_b": _fmt_num(ra["kendall_tau_b"], 4),
                "concordant": ra["concordant"],
                "discordant": ra["discordant"],
                "ties": ra["ties"],
                "loo_spearman_min": _fmt_num(ra["loo_spearman_min"], 4),
                "loo_spearman_max": _fmt_num(ra["loo_spearman_max"], 4),
                "two_seed_rel_a_rho": _fmt_num(ceil_a, 4),
                "two_seed_rel_b_rho": _fmt_num(ceil_b, 4),
                "cross_seed_rho": _fmt_num(xseed_rho, 4),
                "arm_range_a": _fmt_num(range_a, 4),
                "mean_seed_diff_a": _fmt_num(spread_a, 4),
            }
        )

    # Vision correlations by regime (strictly trained arms only, UNROUNDED float64)
    vis_by_regime: dict[str, list[dict[str, Any]]] = {}
    for row in vis_raw_rows:
        if int(row["is_control"]) == 1:
            continue
        vis_by_regime.setdefault(row["regime"], []).append(row)

    vis_pairs = [
        ("last4_lin_acc_pct", "last4_et_raw_map10_pct"),
        ("last4_lin_acc_pct", "last4_et_centered_map10_pct"),
        ("last4_lin_acc_pct", "last4_et_z_std_map10_pct"),
        ("last4_lin_acc_pct", "last4_et_cw_map10_pct"),
        ("last4_lin_acc_pct", "last4_ee_cw_map10_pct"),
        ("last4_lin_acc_pct", "last4_crop_raw_full_r1_pct"),
        ("last4_lin_acc_pct", "last4_crop_cw_full_r1_pct"),
        ("last4_lin_acc_pct", "last4_crop_cw_wc_r1_pct"),
        ("last4_et_raw_map10_pct", "last4_et_cw_map10_pct"),
        ("l12_lin_acc_pct", "l12_et_raw_map10_pct"),
        ("l12_lin_acc_pct", "l12_et_cw_map10_pct"),
        ("l12_lin_acc_pct", "l12_crop_raw_full_r1_pct"),
        ("l12_lin_acc_pct", "l12_crop_cw_full_r1_pct"),
        ("last4_lin_macro_f1_pct", "last4_et_raw_macro_map10_pct"),
        ("last4_lin_macro_f1_pct", "last4_et_cw_macro_map10_pct"),
    ]
    for regime, rlist in sorted(vis_by_regime.items()):
        for subset_lbl, filter_fn in (
            ("trained_all", lambda r: True),
            ("trained_posthoc_acc_gt_55", lambda r: float(r["last4_lin_acc_pct"]) > 55.0),
        ):
            sub = [r for r in rlist if filter_fn(r)]
            for ma, mb in vis_pairs:
                map_a: dict[str, list[tuple[int, float]]] = {}
                map_b: dict[str, list[tuple[int, float]]] = {}
                for r in sub:
                    map_a.setdefault(r["arm"], []).append((int(r["seed"]), float(r[ma])))
                    map_b.setdefault(r["arm"], []).append((int(r["seed"]), float(r[mb])))
                _add_corr("vision", regime, subset_lbl, ma, mb, map_a, map_b)

    # Within-modality cross-dataset Vision baseline: ImageNette vs Galaxy10 on shared trained arms
    if "imagenette_bn_b256" in vis_by_regime and "galaxy10_bn_b256" in vis_by_regime:
        for m in (
            "last4_lin_acc_pct",
            "l12_lin_acc_pct",
            "last4_et_raw_map10_pct",
            "last4_et_cw_map10_pct",
            "l12_et_cw_map10_pct",
            "last4_crop_cw_full_r1_pct",
        ):
            ma_in: dict[str, list[tuple[int, float]]] = {}
            ma_g10: dict[str, list[tuple[int, float]]] = {}
            for r in vis_by_regime["imagenette_bn_b256"]:
                ma_in.setdefault(r["arm"], []).append((int(r["seed"]), float(r[m])))
            for r in vis_by_regime["galaxy10_bn_b256"]:
                ma_g10.setdefault(r["arm"], []).append((int(r["seed"]), float(r[m])))
            _add_corr(
                "vision_cross_dataset",
                "imagenette_vs_galaxy10_bn_b256",
                "shared_trained",
                f"imagenette:{m}",
                f"galaxy10:{m}",
                ma_in,
                ma_g10,
            )

    # Text correlations by regime (strictly trained arms only, UNROUNDED float64)
    text_by_regime: dict[str, list[dict[str, Any]]] = {}
    for row in text_raw_rows:
        if row["control"]:
            continue
        text_by_regime.setdefault(row["regime"], []).append(row)

    text_pairs = [
        ("clf_tech_l12_zstd_acc_all_pct", "mantis_ext_r10_pct"),
        ("clf_tech_l12_zstd_acc_all_pct", "mantis_orig_r10_pct"),
        ("clf_tech_l12_zstd_f1_all_pct", "mantis_ext_r10_pct"),
        ("clf_tech_l12_zstd_exact5_all_pct", "mantis_ext_r10_pct"),
        ("clf_tech_to_plain_frozen_acc_pct", "mantis_ext_r10_pct"),
        ("clf_tech_l12_l2_acc_all_pct", "mantis_ext_r10_pct"),
        ("clf_tech_l12_zstd_acc_all_pct", "clf_tech_l12_l2_acc_all_pct"),
        ("clf_tech_l12_zstd_acc_all_pct", "fret_tech_raw_map10_pct"),
        ("clf_tech_l12_zstd_acc_all_pct", "fret_tech_cw_map10_pct"),
        ("clf_tech_l12_zstd_acc_all_pct", "para_raw_cos_r1_pct"),
        ("clf_tech_l12_zstd_acc_all_pct", "para_cw_cos_r1_pct"),
        ("fret_tech_raw_map10_pct", "fret_tech_cw_map10_pct"),
        ("fret_tech_cw_map10_pct", "mantis_ext_r10_pct"),
        ("clf_tech_l12_zstd_acc_all_pct", "ord_freq_r2"),
    ]
    for regime, rlist in sorted(text_by_regime.items()):
        for subset_lbl, filter_fn in (
            ("trained_all", lambda r: True),
            ("trained_posthoc_acc_gt_45", lambda r: float(r["clf_tech_l12_zstd_acc_all_pct"]) > 45.0),
        ):
            sub = [r for r in rlist if filter_fn(r)]
            for ma, mb in text_pairs:
                map_a = {}
                map_b = {}
                for r in sub:
                    map_a.setdefault(r["arm"], []).append((int(r["seed"]), float(r[ma])))
                    map_b.setdefault(r["arm"], []).append((int(r["seed"]), float(r[mb])))
                _add_corr("text", regime, subset_lbl, ma, mb, map_a, map_b)

    if corr_rows:
        _write_csv(
            ref_dir / "task_vs_modality_correlations.csv",
            corr_rows,
            list(corr_rows[0].keys()),
        )

    # 5. Committed controls & diagnostics CSV (permutations, chance mAP, C_w centering, Galaxy10 dup sensitivity)
    ctrl_csv_rows: list[dict[str, Any]] = []
    if ctrl:
        for ref_k, pinfo in sorted(ctrl.get("permutation_checks", {}).items()):
            ctrl_csv_rows.append(
                {
                    "category": "text_permutation_5seed",
                    "target": ref_k,
                    "metric": "mean_5axis_acc_pct",
                    "value": _fmt_pct(pinfo["mean_5axis_acc_avg"]),
                    "detail": ";".join(f"{v * 100.0:.2f}" for v in pinfo["mean_5axis_acc_by_seed"]),
                }
            )
            ctrl_csv_rows.append(
                {
                    "category": "text_permutation_5seed",
                    "target": ref_k,
                    "metric": "mean_5axis_macro_f1_pct",
                    "value": _fmt_pct(pinfo["mean_5axis_macro_f1_avg"]),
                    "detail": ";".join(
                        f"{v * 100.0:.2f}" for v in pinfo["mean_5axis_macro_f1_by_seed"]
                    ),
                }
            )

    vis_ctrl_path = work_dir / "per_run" / "vision_controls.json"
    if vis_ctrl_path.exists():
        vctrl = json.loads(vis_ctrl_path.read_text())
        for ds_name, ch in sorted(vctrl.get("chance_map10", {}).items()):
            ctrl_csv_rows.append(
                {
                    "category": "vision_chance_map10",
                    "target": ds_name,
                    "metric": "eval_to_train_micro_map10_pct",
                    "value": _fmt_pct(ch["eval_to_train_micro_map10"]),
                    "detail": "",
                }
            )
            ctrl_csv_rows.append(
                {
                    "category": "vision_chance_map10",
                    "target": ds_name,
                    "metric": "eval_to_train_macro_map10_pct",
                    "value": _fmt_pct(ch["eval_to_train_macro_map10"]),
                    "detail": "",
                }
            )
        for ref_k, pinfo in sorted(vctrl.get("permutation_checks", {}).items()):
            ctrl_csv_rows.append(
                {
                    "category": "vision_permutation_5seed",
                    "target": ref_k,
                    "metric": "l12_lin_acc_pct",
                    "value": _fmt_pct(pinfo["acc_avg"]),
                    "detail": (
                        f"majority={pinfo['majority_acc'] * 100.0:.2f};"
                        + ";".join(f"{v * 100.0:.2f}" for v in pinfo["acc_by_seed"])
                    ),
                }
            )
            ctrl_csv_rows.append(
                {
                    "category": "vision_permutation_5seed",
                    "target": ref_k,
                    "metric": "l12_lin_macro_f1_pct",
                    "value": _fmt_pct(pinfo["macro_f1_avg"]),
                    "detail": ";".join(f"{v * 100.0:.2f}" for v in pinfo["macro_f1_by_seed"]),
                }
            )

    # L12 C_w core-mean vs crop-mean centering sensitivity across all vision banks
    if vis_records:
        cm_diffs = [
            abs(
                rec["l12_class_ret_eval_to_train"]["cw"]["map_at_10"]
                - rec["l12_class_ret_eval_to_train"]["cw_crop_mean_sensitivity"]["map_at_10"]
            )
            * 100.0
            for rec in vis_records.values()
        ]
        ctrl_csv_rows.append(
            {
                "category": "vision_cw_centering_sensitivity",
                "target": f"all_{len(cm_diffs)}_banks",
                "metric": "l12_abs_delta_map10_pp",
                "value": _fmt_num(float(np.median(cm_diffs)), 4),
                "detail": f"median={np.median(cm_diffs):.4f};max={max(cm_diffs):.4f}",
            }
        )

    # Galaxy10 exact cross-split embedding-match exclusion sensitivity (8 conflicting-label test rows)
    g10_refs = sorted(r for r in vis_records if r.startswith("galaxy10-400ep/"))
    if g10_refs:
        h_g10 = load(g10_refs[0], cache_dir=cache_dir, offline=offline)
        with safe_open(str(h_g10._resolve_file("core.safetensors")), framework="numpy") as f_g10:
            tr_g10 = f_g10.get_tensor("train/cls_l12_post_ln")
            te_g10 = f_g10.get_tensor("test/cls_l12_post_ln")
        tr_bytes = {tr_g10[i].tobytes() for i in range(len(tr_g10))}
        dup_indices = [j for j in range(len(te_g10)) if te_g10[j].tobytes() in tr_bytes]
        keep_g10 = np.ones(len(te_g10), dtype=bool)
        for j in dup_indices:
            keep_g10[j] = False
        y_g10_te = y_ev_cache["galaxy10"]
        ctrl_csv_rows.append(
            {
                "category": "galaxy10_cross_split_exact_matches",
                "target": "galaxy10-400ep",
                "metric": "n_exact_test_matches",
                "value": str(len(dup_indices)),
                "detail": ";".join(str(j) for j in dup_indices),
            }
        )
        g10_arm_ex: dict[str, list[tuple[float, float]]] = {}
        for ref_g in g10_refs:
            z_g = _load_vis_npz(ref_g)
            acc_ex = float(np.mean(z_g["last4__lin_wide_preds"][keep_g10] == y_g10_te[keep_g10]))
            map_ex = float(np.mean(z_g["last4__et__cw__ap10"][keep_g10]))
            g10_arm_ex.setdefault(vis_records[ref_g]["arm"], []).append((acc_ex, map_ex))
        for arm_g, vals_g in sorted(g10_arm_ex.items()):
            ctrl_csv_rows.append(
                {
                    "category": "galaxy10_excl_8_exact_matches",
                    "target": arm_g,
                    "metric": "last4_lin_acc_and_cw_map10_pct",
                    "value": _fmt_pct(float(np.mean([v[0] for v in vals_g]))),
                    "detail": f"cw_map10_pct={np.mean([v[1] for v in vals_g]) * 100.0:.4f}",
                }
            )

    if ctrl_csv_rows:
        _write_csv(
            ref_dir / "task_vs_modality_controls.csv",
            ctrl_csv_rows,
            ["category", "target", "metric", "value", "detail"],
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-PyTorch CPU study: Task Type vs. Modality across all 243 published SSL banks."
    )
    parser.add_argument(
        "--stage",
        choices=("all", "text", "vision", "summary"),
        default="all",
        help="Which stage to execute (default: all)",
    )
    parser.add_argument("--workers", type=int, default=6, help="Spawned worker processes")
    parser.add_argument("--cache-dir", type=Path, default=None, help="HF artifact cache directory")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Resumable per-run JSON/NPZ output directory (defaults outside Git)",
    )
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=REF_DIR,
        help="Output directory for compact reference CSVs",
    )
    parser.add_argument(
        "--input-ref-dir",
        type=Path,
        default=REF_DIR,
        help="Read-only input directory containing published text_*.csv reference files",
    )
    parser.add_argument("--offline", action="store_true", help="Require all HF banks locally cached")
    parser.add_argument("--max-text", type=int, default=None, help="Optional cap on text banks (smoke)")
    parser.add_argument("--max-vision", type=int, default=None, help="Optional cap on vision banks (smoke)")
    args = parser.parse_args(argv)

    if (
        (args.max_text is not None or args.max_vision is not None)
        and args.stage in ("all", "summary")
        and args.ref_dir.resolve() == REF_DIR.resolve()
    ):
        raise SystemExit(
            "Refusing to overwrite committed benchmarks/reference/ with partial smoke outputs; "
            "pass a separate --ref-dir for capped smoke runs."
        )

    _limit_blas_threads()
    work_dir = args.work_dir or (get_cache_dir(args.cache_dir) / "task_vs_modality_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")

    if args.stage in ("all", "vision"):
        vis_runs = [r for exp in VISION_EXPERIMENTS for r in list_runs(exp)]
        if args.max_vision is not None:
            vis_runs = vis_runs[: int(args.max_vision)]
        print(f"[vision] Evaluating {len(vis_runs)} banks (workers={args.workers})...", flush=True)
        done = 0
        with ProcessPoolExecutor(
            max_workers=max(1, args.workers),
            mp_context=ctx,
            initializer=_init_vision_worker,
            initargs=(str(args.cache_dir) if args.cache_dir else None, bool(args.offline)),
        ) as ex:
            futs = [ex.submit(_process_one_vision_bank, (r, str(work_dir))) for r in vis_runs]
            for f in as_completed(futs):
                ref, dt = f.result()
                done += 1
                if done % 10 == 0 or done == len(vis_runs):
                    print(f"[vision] {done}/{len(vis_runs)} last={ref} ({dt:.1f}s)", flush=True)
        _run_vision_controls(work_dir, cache_dir=args.cache_dir, offline=bool(args.offline))
        print("[vision] Controls complete.", flush=True)

    if args.stage in ("all", "text"):
        ds_root = fetch_dataset(cache_dir=args.cache_dir, offline=bool(args.offline))
        rows_v2, anchors = load_dataset(ds_root)
        parsed = parse_text_factors(rows_v2)
        art = json.loads((REPO_ROOT / "benchmarks/manifests/artifacts.json").read_text())[
            "text_datasets"
        ]["v2"]
        man_path = ensure_hf_file(
            art["repos"]["dataset"],
            "manifest.json",
            repo_type="dataset",
            revision=art["release"]["revisions"]["dataset"],
            expected_sha256=art["release"]["manifest"],
            cache_dir=args.cache_dir,
            offline=bool(args.offline),
            require_sha256=True,
            anonymous=True,
        )
        entries = sorted(json.loads(man_path.read_text())["entries"].items())
        if args.max_text is not None:
            entries = entries[: int(args.max_text)]
        print(f"[text] Evaluating {len(entries)} banks (workers={args.workers})...", flush=True)
        done = 0
        with ProcessPoolExecutor(
            max_workers=max(1, args.workers),
            mp_context=ctx,
            initializer=_init_text_worker,
            initargs=(str(args.cache_dir) if args.cache_dir else None, bool(args.offline)),
        ) as ex:
            futs = [
                ex.submit(_process_one_text_bank, (ref, rec, str(work_dir)))
                for ref, rec in entries
            ]
            for f in as_completed(futs):
                ref, dt = f.result()
                done += 1
                if done % 15 == 0 or done == len(entries):
                    print(f"[text] {done}/{len(entries)} last={ref} ({dt:.1f}s)", flush=True)
        _run_text_controls(
            rows_v2,
            anchors,
            parsed,
            work_dir,
            cache_dir=args.cache_dir,
            offline=bool(args.offline),
        )
        print("[text] Controls complete.", flush=True)

    if args.stage in ("all", "summary"):
        print("[summary] Building reference CSV tables...", flush=True)
        build_summary_tables(
            work_dir,
            args.ref_dir,
            input_ref_dir=args.input_ref_dir,
            cache_dir=args.cache_dir,
            offline=bool(args.offline),
        )
        print(f"[summary] Wrote CSVs to {args.ref_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
