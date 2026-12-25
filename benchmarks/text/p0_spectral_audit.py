"""P0 CPU-Only Audit: Frozen Spectral Operators (H7a), Gram Distortion Decomposition (H7b),
and Whitened-H Control for MMSE-LW head_Z > encoder_H Procrustes (H7c).

Zero GPU, zero neural training, zero Dataset v2 `test` access.
Verifies every downloaded `.safetensors` file SHA-256 against the pinned
`langotime/stable-ssl-losses-text-embeddings` manifest before reading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from scipy import stats

from benchmarks.common.runtime import compute_rankme_and_pr

from .constructor_gallery import fresh_stage2_gallery
from .evaluate import _l2_normalize
from .projector_constructor_audit import (
    _evaluate_cross_modal_pair,
    apply_center_only,
    apply_zca,
    compute_catch22_fft_features,
    compute_random_init_ts_features,
    fit_center_only,
    fit_zca_ledoit_wolf,
    load_dataset_no_test,
    score_hard_gallery_directional,
    stratified_block_bootstrap,
    unbiased_cka,
    verify_gallery_foils,
)

REPO_ID = "langotime/stable-ssl-losses-text-embeddings"
HF_REVISION = "53502ab92bae5375090b689fc39a7a0243109328"
MANIFEST_PATH = "projector-study/manifest.json"
MANIFEST_SHA256 = "92921751a0684fdd6d78bd5bfd3e2cfb111ec635fc9e2ec951911928c5301b23"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest_index(cache_dir: str | None = None) -> dict[str, str]:
    p = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=MANIFEST_PATH,
            repo_type="dataset",
            revision=HF_REVISION,
            cache_dir=cache_dir,
        )
    )
    got = _sha256(p)
    if got != MANIFEST_SHA256:
        raise RuntimeError(f"Manifest SHA-256 mismatch: got {got}, expected {MANIFEST_SHA256}")
    man = json.loads(p.read_text())
    return {entry["path"]: entry["sha256"] for entry in man["files"]}


def _load_verified_safetensors(
    rel_path: str, manifest: dict[str, str], cache_dir: str | None = None
) -> dict[str, np.ndarray]:
    if rel_path not in manifest:
        raise KeyError(f"{rel_path} not in pinned manifest")
    expected = manifest[rel_path]
    local = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=rel_path,
            repo_type="dataset",
            revision=HF_REVISION,
            cache_dir=cache_dir,
        )
    )
    got = _sha256(local)
    if got != expected:
        raise RuntimeError(f"SHA-256 mismatch for {rel_path}: got {got}, expected {expected}")
    out: dict[str, np.ndarray] = {}
    with safe_open(str(local), framework="numpy") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k).astype(np.float64)
    return out


def _fit_cluster_lw_pair(ssl0: np.ndarray, ssl1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit centered mu_ssl, shrunk within-view N_tilde, and between-object S_B on 2-view SSL train."""
    bsz, dim = ssl0.shape
    mu = 0.5 * (ssl0.mean(axis=0) + ssl1.mean(axis=0))
    z0 = ssl0 - mu
    z1 = ssl1 - mu
    zbar = 0.5 * (z0 + z1)
    diff = z0 - z1  # e0 = diff/2, e1 = -diff/2 -> W_b = 0.5 * diff_b diff_b^T
    sigma_w = 0.5 * (diff.T @ diff) / float(bsz)
    sigma_w = 0.5 * (sigma_w + sigma_w.T)
    c_bd = zbar - zbar.mean(axis=0, keepdims=True)
    s_b = (c_bd.T @ c_bd) / float(bsz)
    s_b = 0.5 * (s_b + s_b.T)

    mu_w = float(np.trace(sigma_w) / float(dim))
    row_sq = np.sum(diff * diff, axis=1)
    mean_wb_frob_sq = float(np.mean(0.25 * (row_sq**2)))
    w_frob_sq = float(np.sum(sigma_w * sigma_w))
    delta_sq = max(w_frob_sq - float(dim) * (mu_w**2), 0.0)
    pi_cluster = max(mean_wb_frob_sq - w_frob_sq, 0.0) / float(max(bsz - 1, 1))
    if delta_sq <= max(1e-24 * float(dim) * (mu_w**2), 1e-60) or mu_w <= 1e-30:
        alpha = 1.0
    else:
        alpha = float(np.clip(pi_cluster / delta_sq, 0.0, 1.0))

    eps = 1e-12 * max(mu_w, 1e-30)
    n_tilde = (1.0 - alpha) * sigma_w + (alpha * mu_w + eps) * np.eye(dim)
    n_tilde = 0.5 * (n_tilde + n_tilde.T)
    return mu, n_tilde, s_b, alpha


def _solve_gen_mmse_basis(n_tilde: np.ndarray, s_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted generalized eigenvectors P (d, d) with P^T N P = I and eigenvalues gamma desc."""
    eig_n, vec_n = np.linalg.eigh(n_tilde)
    eig_n = np.maximum(eig_n, 1e-30)
    inv_sqrt_n = (vec_n / np.sqrt(eig_n)[None, :]) @ vec_n.T
    m = inv_sqrt_n @ s_b @ inv_sqrt_n
    m = 0.5 * (m + m.T)
    gamma, u = np.linalg.eigh(m)
    order = np.argsort(gamma)[::-1]
    gamma = gamma[order]
    u = u[:, order]
    p_gen = inv_sqrt_n @ u  # columns p_i satisfy p_i^T N p_j = delta_ij
    return p_gen, gamma


def _symmetric_r1_credits(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    s = _l2_normalize(a) @ _l2_normalize(b).T

    def _dir(mat: np.ndarray) -> np.ndarray:
        dv = np.diag(mat)[:, None]
        hi = (mat > dv).sum(axis=1)
        ti = (mat == dv).sum(axis=1)
        return np.clip((1.0 - hi) / np.maximum(ti, 1), 0.0, 1.0)

    return 0.5 * (_dir(s) + _dir(s.T))


def _eval_text_readout(
    val0: np.ndarray,
    val1: np.ndarray,
    fr0: np.ndarray,
    fr1: np.ndarray,
    val_novel_mask: np.ndarray,
    fresh_foils: list[list[int]],
    fresh_blocks: list[int],
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    c_val = _symmetric_r1_credits(val0, val1)
    s_fr = _l2_normalize(fr0) @ _l2_normalize(fr1).T
    fr_res = score_hard_gallery_directional(s_fr, s_fr.T, fresh_foils, fresh_blocks)
    return (
        {
            "val_r1_all": float(c_val.mean()),
            "val_r1_novel": float(c_val[val_novel_mask].mean()),
            "fresh_foil": float(fr_res["foil_acc_overall"]),
        },
        c_val,
        fr_res["_per_row_foil"],
    )


def _eval_cross_modal_summary(
    fit0: np.ndarray,
    val0: np.ndarray,
    anchors: dict[str, tuple[np.ndarray, np.ndarray]],
    fit_groups: list[Any],
    val_scopes: list[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    out: dict[str, Any] = {}
    credits: dict[str, np.ndarray] = {}
    for aname, (y_fit, y_val) in anchors.items():
        t2ts = _evaluate_cross_modal_pair(
            fit0, val0, y_fit, y_val, fit_groups, val_scopes, standardize_side="y"
        )
        ts2t = _evaluate_cross_modal_pair(
            y_fit, y_val, fit0, val0, fit_groups, val_scopes, standardize_side="x"
        )
        out[aname] = {
            "t2ts_ridge": float(t2ts["ridge"]["csls_r10"]),
            "t2ts_proc": float(t2ts["procrustes"]["csls_r10"]),
            "ts2t_ridge": float(ts2t["ridge"]["csls_r10"]),
            "ts2t_proc": float(ts2t["procrustes"]["csls_r10"]),
            "t2ts_ridge_novel": float(t2ts["ridge"]["csls_r10_novel"]),
            "t2ts_proc_novel": float(t2ts["procrustes"]["csls_r10_novel"]),
        }
        if aname == "mantis":
            credits["mantis_t2ts_ridge"] = t2ts["ridge"]["_csls_credit10"]
            credits["mantis_t2ts_proc"] = t2ts["procrustes"]["_csls_credit10"]
            credits["mantis_ts2t_ridge"] = ts2t["ridge"]["_csls_credit10"]
            credits["mantis_ts2t_proc"] = ts2t["procrustes"]["_csls_credit10"]
    return out, credits


def _run_h7a_checkpoint(
    name: str,
    feats: dict[str, np.ndarray],
    *,
    dims: list[int],
    anchors: dict[str, tuple[np.ndarray, np.ndarray]],
    fit_groups: list[Any],
    val_scopes: list[str],
    val_novel_mask: np.ndarray,
    val_blocks: np.ndarray,
    fresh_foils: list[list[int]],
    fresh_blocks: np.ndarray,
    eval_cross_modal_dims: set[int],
) -> dict[str, Any]:
    ssl0, ssl1 = feats["ssl_0"], feats["ssl_1"]
    fit0, val0, val1 = feats["fit_0"], feats["val_0"], feats["val_1"]
    fr0, fr1 = feats["fresh_0"], feats["fresh_1"]
    d_enc = int(val0.shape[1])

    mu_ssl, n_tilde, s_b, alpha_lw = _fit_cluster_lw_pair(ssl0, ssl1)
    p_gen, gamma = _solve_gen_mmse_basis(n_tilde, s_b)
    ssl_all = np.concatenate([ssl0, ssl1], axis=0)
    zca_mu, zca_w, zca_shrink = fit_zca_ledoit_wolf(ssl_all)

    # Centroid PCA basis on SSL train
    eig_s, vec_s = np.linalg.eigh(s_b)
    p_pca = vec_s[:, np.argsort(eig_s)[::-1]]

    # Nested Haar random orthogonal basis
    rng = np.random.default_rng(42001)
    q_rand, r_rand = np.linalg.qr(rng.standard_normal((d_enc, d_enc)))
    q_rand = q_rand * np.where(np.diag(r_rand) >= 0, 1.0, -1.0)[None, :]

    fresh_strata = np.zeros(len(fresh_blocks), dtype=np.int64)
    nov_blocks = val_blocks[val_novel_mask]
    nov_strata = np.zeros(len(nov_blocks), dtype=np.int64)

    results: dict[str, Any] = {
        "d_enc": d_enc,
        "ssl_alpha_lw": alpha_lw,
        "zca_lw_shrinkage": float(zca_shrink),
        "top5_gamma": [float(x) for x in gamma[:5]],
        "readouts": {},
    }

    def _apply_proj(mat: np.ndarray, w: np.ndarray | None, center: bool = True) -> np.ndarray:
        x = (mat - mu_ssl) if center else mat
        return x if w is None else (x @ w)

    # Base readouts
    base_specs: list[tuple[str, Any, bool]] = [
        ("raw", lambda m: m, True),
        ("train_centered", lambda m: m - mu_ssl, True),
        ("lw_zca", lambda m: apply_zca(m, zca_mu, zca_w), True),
    ]
    base_val_c: np.ndarray | None = None
    base_fr_c: np.ndarray | None = None
    for rname, fn, do_cm in base_specs:
        t_met, c_val, c_fr = _eval_text_readout(
            fn(val0), fn(val1), fn(fr0), fn(fr1), val_novel_mask, fresh_foils, fresh_blocks.tolist()
        )
        entry: dict[str, Any] = {"text": t_met}
        if do_cm:
            cm, _ = _eval_cross_modal_summary(fn(fit0), fn(val0), anchors, fit_groups, val_scopes)
            entry["cross_modal"] = cm
        if rname == "train_centered":
            base_val_c = c_val
            base_fr_c = c_fr
        results["readouts"][rname] = entry

    assert base_val_c is not None and base_fr_c is not None

    valid_dims = [d for d in dims if d <= d_enc]
    if d_enc not in valid_dims:
        valid_dims.append(d_enc)

    for d in valid_dims:
        do_cm = d in eval_cross_modal_dims
        q_gen, _ = np.linalg.qr(p_gen[:, :d], mode="reduced")
        for kind, wmat in [
            (f"centroid_pca_d{d}", p_pca[:, :d]),
            (f"rand_orth_d{d}", q_rand[:, :d]),
            (f"gen_mmse_d{d}", p_gen[:, :d]),
            (f"gen_mmse_qr_d{d}", q_gen),
        ]:
            t_met, c_val, c_fr = _eval_text_readout(
                _apply_proj(val0, wmat),
                _apply_proj(val1, wmat),
                _apply_proj(fr0, wmat),
                _apply_proj(fr1, wmat),
                val_novel_mask,
                fresh_foils,
                fresh_blocks.tolist(),
            )
            entry = {
                "text": t_met,
                "delta_vs_centered_novel_r1": stratified_block_bootstrap(
                    c_val[val_novel_mask] - base_val_c[val_novel_mask], nov_blocks, nov_strata
                ),
                "delta_vs_centered_fresh_foil": stratified_block_bootstrap(
                    c_fr - base_fr_c, fresh_blocks, fresh_strata
                ),
            }
            if do_cm:
                cm, _ = _eval_cross_modal_summary(
                    _apply_proj(fit0, wmat), _apply_proj(val0, wmat), anchors, fit_groups, val_scopes
                )
                entry["cross_modal"] = cm
            results["readouts"][kind] = entry

    # Permuted view-pairing null control (3 shuffles at D=32)
    d_null = min(32, d_enc)
    null_novels, null_foils = [], []
    for pseed in (101, 102, 103):
        perm = np.random.default_rng(pseed).permutation(len(ssl1))
        mu_p, n_p, sb_p, _ = _fit_cluster_lw_pair(ssl0, ssl1[perm])
        pg_p, _ = _solve_gen_mmse_basis(n_p, sb_p)
        w_p = pg_p[:, :d_null]
        tm_p, _, _ = _eval_text_readout(
            (val0 - mu_p) @ w_p,
            (val1 - mu_p) @ w_p,
            (fr0 - mu_p) @ w_p,
            (fr1 - mu_p) @ w_p,
            val_novel_mask,
            fresh_foils,
            fresh_blocks.tolist(),
        )
        null_novels.append(tm_p["val_r1_novel"])
        null_foils.append(tm_p["fresh_foil"])
    results["permuted_view_null_d32"] = {
        "novel_r1_seeds": null_novels,
        "novel_r1_mean": float(np.mean(null_novels)),
        "fresh_foil_seeds": null_foils,
        "fresh_foil_mean": float(np.mean(null_foils)),
    }
    print(
        f"[H7a] {name}: centered_nov={results['readouts']['train_centered']['text']['val_r1_novel']*100:.2f}% "
        f"gen32_nov={results['readouts'][f'gen_mmse_d{d_null}']['text']['val_r1_novel']*100:.2f}% "
        f"gen32_foil={results['readouts'][f'gen_mmse_d{d_null}']['text']['fresh_foil']*100:.2f}% "
        f"null32={results['permuted_view_null_d32']['novel_r1_mean']*100:.2f}%",
        flush=True,
    )
    return results


def _fit_orthogonal_subspace_from_fit(h_fit: np.ndarray, z_fit: np.ndarray) -> tuple[np.ndarray, int]:
    """Fit orthonormal basis P (d, r) of span(H -> Z) via centered Euclidean Ridge + polar/SVD."""
    hc = h_fit - h_fit.mean(axis=0, keepdims=True)
    zc = z_fit - z_fit.mean(axis=0, keepdims=True)
    d = hc.shape[1]
    xtx = hc.T @ hc
    lam = 1e-6 * max(float(np.trace(xtx) / float(d)), 1e-12)
    w = np.linalg.solve(xtx + lam * np.eye(d), hc.T @ zc)  # (d, D_z)
    u, s, _ = np.linalg.svd(w, full_matrices=False)
    tol = 1e-6 * max(float(s[0]) if s.size else 0.0, 1e-12)
    r = int(np.sum(s > tol))
    r = max(1, min(r, u.shape[1]))
    return u[:, :r], r


def _gram_decomposition(h_val: np.ndarray, z_val: np.ndarray, p_orth: np.ndarray) -> dict[str, float]:
    """Decompose Gram distortion into discarded complement, retained subspace, and cross-term."""
    hc = h_val - h_val.mean(axis=0, keepdims=True)
    zc = z_val - z_val.mean(axis=0, keepdims=True)
    hp = hc @ p_orth  # (N, r)
    h_perp = hc - hp @ p_orth.T

    kh = hc @ hc.T
    khp = hp @ hp.T
    kz = zc @ zc.T
    k_disc = h_perp @ h_perp.T

    norm_kh = max(float(np.linalg.norm(kh, "fro")), 1e-12)
    norm_khp = max(float(np.linalg.norm(khp, "fro")), 1e-12)
    norm_kz = max(float(np.linalg.norm(kz, "fro")), 1e-12)
    energy_hp = max(float(np.sum(hp * hp)), 1e-12)

    s_full = max(float(np.sum(kh * kz)) / (norm_kz**2), 0.0)
    s_ret = max(float(np.sum(khp * kz)) / (norm_kz**2), 0.0)

    r_full_scaled = float(np.linalg.norm(kh - s_full * kz, "fro") / norm_kh)
    r_ret_scaled_hp = float(np.linalg.norm(khp - s_ret * kz, "fro") / norm_khp)
    r_ret_scaled_h = float(np.linalg.norm(khp - s_ret * kz, "fro") / norm_kh)
    r_disc_h = float(np.linalg.norm(k_disc, "fro") / norm_kh)

    z_matched = zc * math.sqrt(max(s_ret, 0.0))
    kz_matched = z_matched @ z_matched.T
    r_ret_energy = float(np.linalg.norm(khp - kz_matched, "fro") / energy_hp)

    # Pad HP with zero columns if estimated rank r < D_z so orthogonal alignment is well-posed.
    d_z = z_matched.shape[1]
    hp_pad = np.pad(hp, ((0, 0), (0, max(0, d_z - hp.shape[1]))))
    z_pad = np.pad(z_matched, ((0, 0), (0, max(0, hp.shape[1] - d_z))))
    u_a, _, vt_a = np.linalg.svd(z_pad.T @ hp_pad, full_matrices=False)
    z_rot = z_pad @ (u_a @ vt_a)
    rho_aligned = float(np.linalg.norm(z_rot - hp_pad, "fro") / math.sqrt(energy_hp))

    return {
        "r_full_scale_matched": r_full_scaled,
        "r_discarded_over_kh": r_disc_h,
        "r_retained_over_khp": r_ret_scaled_hp,
        "r_retained_over_kh": r_ret_scaled_h,
        "r_retained_energy_norm": r_ret_energy,
        "rho_aligned_procrustes": rho_aligned,
        "energy_bound_2rho_rho2": float(2.0 * rho_aligned + rho_aligned**2),
        "cka_h_z": float(unbiased_cka(h_val, z_val)),
        "cka_hp_z": float(unbiased_cka(hp, z_val)),
        "pr_hp": float(compute_rankme_and_pr(hp)["pr_c"]),
    }


def _run_h7c_whitened_control(
    name: str,
    feats: dict[str, np.ndarray],
    *,
    anchors: dict[str, tuple[np.ndarray, np.ndarray]],
    fit_groups: list[Any],
    val_scopes: list[str],
    val_blocks: np.ndarray,
) -> dict[str, Any]:
    """Compare unwhitened H, regularized/truncated whitened H (fit on SSL only), and head_Z on Procrustes."""
    ssl_all = np.concatenate([feats["ssl_0"], feats["ssl_1"]], axis=0)
    fit_h, val_h = feats["fit_0"], feats["val_0"]
    fit_z, val_z = feats["fit_head_0"], feats["val_head_0"]
    d_enc = int(val_h.shape[1])
    d_z = int(val_z.shape[1])

    mu = fit_center_only(ssl_all)
    xc = ssl_all - mu
    cov = (xc.T @ xc) / float(len(xc))
    cov = 0.5 * (cov + cov.T)
    eig, vec = np.linalg.eigh(cov)
    order = np.argsort(eig)[::-1]
    eig = np.maximum(eig[order], 0.0)
    vec = vec[:, order]
    mean_eig = max(float(np.mean(eig)), 1e-12)

    zca_mu, zca_w, zca_shrink = fit_zca_ledoit_wolf(ssl_all)
    mu_z_fit = fit_center_only(fit_z)

    variants: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("H_raw", fit_h, val_h),
        ("H_centered", apply_center_only(fit_h, mu), apply_center_only(val_h, mu)),
        ("Z_head", fit_z, val_z),
        ("Z_centered", apply_center_only(fit_z, mu_z_fit), apply_center_only(val_z, mu_z_fit)),
        ("H_lw_zca", apply_zca(fit_h, zca_mu, zca_w), apply_zca(val_h, zca_mu, zca_w)),
    ]

    # Rank-matched LW-ZCA using actual Ledoit-Wolf-shrunk eigenvalues on top-D_z modes.
    if d_z < d_enc:
        eig_lw = (1.0 - float(zca_shrink)) * eig[:d_z] + float(zca_shrink) * mean_eig
        w_top_dz = vec[:, :d_z] * (1.0 / np.sqrt(np.maximum(eig_lw, 1e-12 * mean_eig)))[None, :]
        variants.append(
            (f"H_lw_zca_top_dz_{d_z}", (fit_h - mu) @ w_top_dz, (val_h - mu) @ w_top_dz)
        )

    # Scale-invariant Tikhonov-damped ZCA: (Sigma + eta * mu * I)^{-1/2}
    for eta in (0.01, 0.1, 0.3, 0.7):
        inv_s = 1.0 / np.sqrt(eig + eta * mean_eig)
        w_tikh = (vec * inv_s[None, :]) @ vec.T
        variants.append((f"H_tikh_zca_eta{eta}", (fit_h - mu) @ w_tikh, (val_h - mu) @ w_tikh))

    # Truncated top-k unweighted singular vectors (p = 0)
    for k in (64, 128, 192, 256):
        if k <= d_enc:
            inv_s = 1.0 / np.sqrt(np.maximum(eig[:k], 1e-8 * mean_eig))
            w_k = vec[:, :k] * inv_s[None, :]
            variants.append((f"H_trunc_p0_k{k}", (fit_h - mu) @ w_k, (val_h - mu) @ w_k))

    out: dict[str, Any] = {"d_enc": d_enc, "d_z": d_z, "zca_shrink": float(zca_shrink), "variants": {}}
    mantis_proc_credits: dict[str, np.ndarray] = {}
    for vname, xf, xv in variants:
        cm, creds = _eval_cross_modal_summary(xf, xv, anchors, fit_groups, val_scopes)
        out["variants"][vname] = cm
        mantis_proc_credits[vname] = creds["mantis_t2ts_proc"]

    val_strata = np.zeros(len(val_blocks), dtype=np.int64)
    z_c = mantis_proc_credits["Z_head"]
    out["contrasts_vs_Z_mantis_t2ts_proc"] = {
        vname: stratified_block_bootstrap(c - z_c, val_blocks, val_strata)
        for vname, c in mantis_proc_credits.items()
        if vname != "Z_head"
    }
    print(
        f"[H7c] {name}: H_proc={out['variants']['H_centered']['mantis']['t2ts_proc']*100:.2f}% "
        f"Z_proc={out['variants']['Z_head']['mantis']['t2ts_proc']*100:.2f}% "
        f"LW_ZCA={out['variants']['H_lw_zca']['mantis']['t2ts_proc']*100:.2f}% "
        f"tikh0.1={out['variants']['H_tikh_zca_eta0.1']['mantis']['t2ts_proc']*100:.2f}%",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="P0 CPU Spectral Audit (H7a, H7b, H7c).")
    parser.add_argument("--dataset-v2", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--quick", action="store_true", help="Subset of arms for smoke testing")
    args = parser.parse_args()

    t0 = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest_index(cache_dir=args.cache_dir)

    rows, arrays = load_dataset_no_test(args.dataset_v2)
    fit_rows, val_rows = rows["fit"], rows["val"]
    fit_n, val_n = len(fit_rows), len(val_rows)
    fit_groups = [r["facts"] for r in fit_rows]
    val_scopes = [r["scope"] for r in val_rows]
    val_blocks = np.asarray([r["block"] for r in val_rows], dtype=np.int64)
    val_novel_mask = np.asarray([s == "novel" for s in val_scopes], dtype=bool)

    fresh_gal = fresh_stage2_gallery()
    fresh_sha = verify_gallery_foils(fresh_gal)
    fresh_foils = [r["foils"] for r in fresh_gal]
    fresh_blocks = np.asarray([r["block"] for r in fresh_gal], dtype=np.int64)

    c22_fit, c22_meta = compute_catch22_fft_features(
        arrays["fit_signal"][:fit_n], require_pycatch22=not args.quick
    )
    c22_val, _ = compute_catch22_fft_features(
        arrays["val_signal"][:val_n], require_pycatch22=not args.quick
    )
    rnd_fit = compute_random_init_ts_features(arrays["fit_signal"][:fit_n])
    rnd_val = compute_random_init_ts_features(arrays["val_signal"][:val_n])
    anchors = {
        "mantis": (arrays["fit_mantis"][:fit_n], arrays["val_mantis"][:val_n]),
        "catch22_fft": (c22_fit, c22_val),
        "random_init_ts": (rnd_fit, rnd_val),
    }

    # --- H7a: Frozen Spectral Operator Audit ---
    h7a_targets = [
        ("scr384_initial", "projector-study/stage4_scr384/features/initial.safetensors"),
        ("scr384_s81_mmse_bn", "projector-study/stage4_scr384/features/s81-scr384-mmse-ctor_in_mod_bn.safetensors"),
        ("scr384_s81_mmse_prh", "projector-study/stage4_scr384/features/s81-scr384-mmse-ctor_prh_ridge.safetensors"),
        ("scr384_s81_sigreg_bn", "projector-study/stage4_scr384/features/s81-scr384-sigreg-ctor_bn.safetensors"),
        ("bge_initial", "projector-study/stage4_bge_s81/features/initial.safetensors"),
        ("bge_s81_mmse_bn", "projector-study/stage4_bge_s81/features/s81-bge-mmse-ctor_in_mod_bn.safetensors"),
        ("bge_s81_mmse_prh", "projector-study/stage4_bge_s81/features/s81-bge-mmse-ctor_prh_ridge.safetensors"),
        ("bge_s81_sigreg_bn", "projector-study/stage4_bge_s81/features/s81-bge-sigreg-ctor_bn.safetensors"),
        ("bert768_initial", "projector-study/stage2_h4a_mmse/features/initial.safetensors"),
        ("bert768_random", "projector-study/stage2_h4a_mmse/features/random.safetensors"),
        ("bert768_s74_mmse_bn", "projector-study/stage2_h4a_mmse/features/s74-mmse_lw-mlp1_bn_gelu.safetensors"),
        ("bert768_s74_wide_lin", "projector-study/stage2_h4a_mmse/features/s74-mmse_lw-mlp1_none_none.safetensors"),
    ]
    if args.quick:
        h7a_targets = h7a_targets[:2]

    h7a_results: dict[str, Any] = {}
    cached_feats: dict[str, dict[str, np.ndarray]] = {}
    for label, rpath in h7a_targets:
        feats = _load_verified_safetensors(rpath, manifest, cache_dir=args.cache_dir)
        cached_feats[rpath] = feats
        h7a_results[label] = _run_h7a_checkpoint(
            label,
            feats,
            dims=[16, 32, 64, 128, 192, 256],
            anchors=anchors,
            fit_groups=fit_groups,
            val_scopes=val_scopes,
            val_novel_mask=val_novel_mask,
            val_blocks=val_blocks,
            fresh_foils=fresh_foils,
            fresh_blocks=fresh_blocks,
            eval_cross_modal_dims={32, 128, 256},
        )

    # --- H7b: Gram Distortion Decomposition across archived head families ---
    h7b_stages = [
        ("stage2_h4a_mmse", "projector-study/stage2_h4a_mmse/features/"),
        ("stage4_bge_s81", "projector-study/stage4_bge_s81/features/"),
        ("stage4_bge_s82", "projector-study/stage4_bge_s82/features/"),
        ("stage4_scr384", "projector-study/stage4_scr384/features/"),
    ]
    if args.quick:
        h7b_stages = h7b_stages[:1]

    h7b_rows: list[dict[str, Any]] = []
    for stage_name, prefix in h7b_stages:
        paths = sorted(
            p for p in manifest if p.startswith(prefix) and p.endswith(".safetensors")
        )
        if args.quick:
            paths = paths[:3]
        for rpath in paths:
            arm = Path(rpath).stem
            if arm in ("initial", "random"):
                continue
            feats = cached_feats.get(rpath) or _load_verified_safetensors(
                rpath, manifest, cache_dir=args.cache_dir
            )
            cached_feats[rpath] = feats
            if "fit_head_0" not in feats or "val_head_0" not in feats:
                continue
            p_orth, rank_p = _fit_orthogonal_subspace_from_fit(feats["fit_0"], feats["fit_head_0"])
            dec = _gram_decomposition(feats["val_0"], feats["val_head_0"], p_orth)
            cm_h, _ = _eval_cross_modal_summary(
                feats["fit_0"], feats["val_0"], {"mantis": anchors["mantis"]}, fit_groups, val_scopes
            )
            cm_z, _ = _eval_cross_modal_summary(
                feats["fit_head_0"],
                feats["val_head_0"],
                {"mantis": anchors["mantis"]},
                fit_groups,
                val_scopes,
            )
            h7b_rows.append(
                {
                    "stage": stage_name,
                    "arm": arm,
                    "est_subspace_rank": rank_p,
                    "d_h": int(feats["val_0"].shape[1]),
                    "d_z": int(feats["val_head_0"].shape[1]),
                    **dec,
                    "mantis_h_proc": cm_h["mantis"]["t2ts_proc"],
                    "mantis_h_ridge": cm_h["mantis"]["t2ts_ridge"],
                    "mantis_z_proc": cm_z["mantis"]["t2ts_proc"],
                    "mantis_z_ridge": cm_z["mantis"]["t2ts_ridge"],
                }
            )

    h7b_corrs: dict[str, Any] = {}
    for stage_name in sorted({r["stage"] for r in h7b_rows}):
        sub = [r for r in h7b_rows if r["stage"] == stage_name]
        if len(sub) < 4:
            continue
        stage_c: dict[str, Any] = {"n_arms": len(sub)}
        y_hp = np.array([r["mantis_h_proc"] for r in sub])
        y_hr = np.array([r["mantis_h_ridge"] for r in sub])
        for metric_k in (
            "r_full_scale_matched",
            "r_discarded_over_kh",
            "r_retained_over_khp",
            "r_retained_over_kh",
            "r_retained_energy_norm",
            "cka_h_z",
            "cka_hp_z",
        ):
            xv = np.array([r[metric_k] for r in sub])
            if np.std(xv) < 1e-12:
                continue
            sp_p = stats.spearmanr(xv, y_hp)
            pe_p = stats.pearsonr(xv, y_hp)
            sp_r = stats.spearmanr(xv, y_hr)
            stage_c[metric_k] = {
                "spearman_vs_h_proc": float(sp_p.statistic),
                "pearson_vs_h_proc": float(pe_p.statistic),
                "spearman_vs_h_ridge": float(sp_r.statistic),
            }
        h7b_corrs[stage_name] = stage_c

    # --- H7c: Whitened-H Control for MMSE-LW Z > H Procrustes ---
    h7c_targets = [
        ("bert768_s74_mmse_bn", "projector-study/stage2_h4a_mmse/features/s74-mmse_lw-mlp1_bn_gelu.safetensors"),
        ("bert768_s75_mmse_bn", "projector-study/stage2_h4a_mmse/features/s75-mmse_lw-mlp1_bn_gelu.safetensors"),
        ("bert768_s76_mmse_bn", "projector-study/stage2_h4a_mmse/features/s76-mmse_lw-mlp1_bn_gelu.safetensors"),
        ("bge_s81_mmse_bn", "projector-study/stage4_bge_s81/features/s81-bge-mmse-ctor_in_mod_bn.safetensors"),
        ("bge_s82_mmse_bn", "projector-study/stage4_bge_s82/features/s82-bge-mmse-ctor_in_mod_bn.safetensors"),
        ("scr384_s81_mmse_bn", "projector-study/stage4_scr384/features/s81-scr384-mmse-ctor_in_mod_bn.safetensors"),
        ("scr384_s82_mmse_bn", "projector-study/stage4_scr384/features/s82-scr384-mmse-ctor_in_mod_bn.safetensors"),
    ]
    if args.quick:
        h7c_targets = h7c_targets[:1]

    h7c_results: dict[str, Any] = {}
    for label, rpath in h7c_targets:
        feats = cached_feats.get(rpath) or _load_verified_safetensors(
            rpath, manifest, cache_dir=args.cache_dir
        )
        cached_feats[rpath] = feats
        h7c_results[label] = _run_h7c_whitened_control(
            label,
            feats,
            anchors=anchors,
            fit_groups=fit_groups,
            val_scopes=val_scopes,
            val_blocks=val_blocks,
        )

    out_payload = {
        "experiment": "P0-unified-spectral-audit",
        "hf_repo": REPO_ID,
        "hf_revision": HF_REVISION,
        "manifest_sha256": MANIFEST_SHA256,
        "fresh_gallery_sha256": fresh_sha,
        "catch22_meta": c22_meta,
        "pair_budget": {
            "neural_training_ts_text_pairs": 0,
            "spectral_fit_ts_text_pairs": 0,
            "spectral_fit_text_text_pairs": 2048,
            "downstream_fit_ts_text_pairs": fit_n,
            "downstream_val_ts_text_pairs": val_n,
        },
        "wall_seconds": round(time.monotonic() - t0, 1),
        "h7a_spectral_audit": h7a_results,
        "h7b_gram_decomposition": {"rows": h7b_rows, "correlations": h7b_corrs},
        "h7c_whitened_h_control": h7c_results,
    }
    out_path = args.output / "p0_metrics.json"
    out_path.write_text(json.dumps(out_payload, indent=2, sort_keys=True) + "\n")
    print(f"[P0] Completed in {out_payload['wall_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
