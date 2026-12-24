"""Fast CPU unit tests for zero-PyTorch task-vs-modality analysis."""

from __future__ import annotations

import itertools
import subprocess
import sys

import numpy as np
import pytest

from benchmarks.analysis.task_vs_modality import (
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
    vision_macro_f1_bootstrap_contrast,
)


def _brute_force_multi_positive(
    scores: np.ndarray, rel: np.ndarray, k: int
) -> tuple[float, float, float, float]:
    """Exact brute-force expectation over all tie-respecting permutations."""
    n = len(scores)
    total_pos = int(rel.sum())
    if total_pos == 0:
        return 0.0, 0.0, 0.0, 0.0
    k_eff = min(k, n)
    denom_ap = float(min(k_eff, total_pos))

    # Group indices by exact score descending
    uniq_scores = sorted(set(scores.tolist()), reverse=True)
    groups = [[i for i in range(n) if scores[i] == sv] for sv in uniq_scores]
    group_perms = [list(itertools.permutations(g)) for g in groups]

    hit1_sum = hitk_sum = pk_sum = ap_sum = 0.0
    total_perms = 0
    for combo in itertools.product(*group_perms):
        perm = [idx for part in combo for idx in part]
        r = rel[perm][:k_eff].astype(np.float64)
        hit1_sum += float(r[0])
        hs = float(r.sum())
        hitk_sum += 1.0 if hs > 0 else 0.0
        pk_sum += hs / float(k_eff)
        cum = np.cumsum(r)
        ranks = np.arange(1, k_eff + 1, dtype=np.float64)
        ap_sum += float(np.sum((cum / ranks) * r) / denom_ap)
        total_perms += 1

    return (
        hit1_sum / total_perms,
        hitk_sum / total_perms,
        pk_sum / total_perms,
        ap_sum / total_perms,
    )


def _brute_force_single_positive(
    scores: np.ndarray, target_idx: int, k: int
) -> tuple[float, float]:
    n = len(scores)
    uniq_scores = sorted(set(scores.tolist()), reverse=True)
    groups = [[i for i in range(n) if scores[i] == sv] for sv in uniq_scores]
    group_perms = [list(itertools.permutations(g)) for g in groups]

    rk_sum = mrr_sum = 0.0
    total = 0
    for combo in itertools.product(*group_perms):
        perm = [idx for part in combo for idx in part]
        rank = perm.index(target_idx) + 1
        rk_sum += 1.0 if rank <= k else 0.0
        mrr_sum += 1.0 / float(rank)
        total += 1
    return rk_sum / total, mrr_sum / total


@pytest.mark.parametrize(
    "case_name,q_vecs,g_vecs,q_labels,g_labels,k",
    [
        (
            "all_tied_collapsed",
            np.ones((2, 4)),
            np.ones((6, 4)),
            np.array([0, 1]),
            np.array([0, 0, 1, 1, 1, 2]),
            3,
        ),
        (
            "zero_vectors_collapsed",
            np.zeros((2, 4)),
            np.zeros((6, 4)),
            np.array([0, 1]),
            np.array([0, 1, 1, 2, 0, 2]),
            4,
        ),
        (
            "cutoff_crossing_partial_ties",
            np.array([[1.0, 0.0, 0.0]]),
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.5, np.sqrt(0.75), 0.0],
                    [0.5, -np.sqrt(0.75), 0.0],
                    [0.5, 0.0, np.sqrt(0.75)],
                    [0.5, 0.0, -np.sqrt(0.75)],
                    [-1.0, 0.0, 0.0],
                ]
            ),
            np.array([1]),
            np.array([0, 1, 0, 1, 0, 1]),
            3,
        ),
        (
            "strict_order_no_ties",
            np.array([[1.0, 0.0]]),
            np.array([[1.0, 0.0], [0.9, 0.435], [0.5, 0.866], [0.0, 1.0], [-0.5, 0.866], [-1.0, 0.0]]),
            np.array([0]),
            np.array([0, 1, 0, 0, 1, 1]),
            4,
        ),
    ],
)
def test_multi_positive_exact_matches_brute_force(
    case_name: str,
    q_vecs: np.ndarray,
    g_vecs: np.ndarray,
    q_labels: np.ndarray,
    g_labels: np.ndarray,
    k: int,
) -> None:
    res = score_multi_positive_retrieval(q_vecs, g_vecs, q_labels, g_labels, k=k, tie_tol=1e-12)
    sims = l2_normalize_rows(q_vecs) @ l2_normalize_rows(g_vecs).T
    for qi in range(len(q_labels)):
        rel = g_labels == q_labels[qi]
        bf_h1, bf_hk, bf_pk, bf_ap = _brute_force_multi_positive(np.round(sims[qi], 12), rel, k)
        assert res["per_query_hit1"][qi] == pytest.approx(bf_h1, abs=1e-12), case_name
        assert res[f"per_query_hit_at_{k}"][qi] == pytest.approx(bf_hk, abs=1e-12), case_name
        assert res[f"per_query_p_at_{k}"][qi] == pytest.approx(bf_pk, abs=1e-12), case_name
        assert res[f"per_query_ap_at_{k}"][qi] == pytest.approx(bf_ap, abs=1e-12), case_name


def test_multi_positive_exclude_diagonal_and_chance_formula() -> None:
    # 6 collapsed identical rows: self-exclusion leaves 5 candidates with m_q - 1 positives
    vecs = np.ones((6, 3))
    labels = np.array([0, 0, 0, 1, 1, 1])
    res = score_multi_positive_retrieval(
        vecs, vecs, labels, labels, k=3, exclude_diagonal=True, tie_tol=1e-12
    )
    # Each query has 2 positives among 5 remaining tied items
    bf_h1, bf_hk, bf_pk, bf_ap = _brute_force_multi_positive(
        np.ones(5), np.array([True, True, False, False, False]), 3
    )
    assert res["hit1"] == pytest.approx(bf_h1, abs=1e-12)
    assert res["hit_at_3"] == pytest.approx(bf_hk, abs=1e-12)
    assert res["p_at_3"] == pytest.approx(bf_pk, abs=1e-12)
    assert res["map_at_3"] == pytest.approx(bf_ap, abs=1e-12)

    # Verify chance_multi_positive_map agrees with all-tied non-LOO gallery
    res_full = score_multi_positive_retrieval(vecs, vecs, labels, labels, k=3, exclude_diagonal=False)
    ch = chance_multi_positive_map({0: 3, 1: 3}, k=3)
    assert res_full["map_at_3"] == pytest.approx(ch["micro_map"], abs=1e-12)
    assert res_full["macro_map_at_3"] == pytest.approx(ch["macro_map"], abs=1e-12)


def test_single_positive_exact_ties_and_mrr() -> None:
    # Partial ties and full collapse
    q = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    g = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    res = score_single_positive_retrieval(q, g, k_values=(1, 3), tie_tol=1e-12)
    sims = l2_normalize_rows(q) @ l2_normalize_rows(g).T
    for i in range(len(q)):
        bf_r1, bf_mrr = _brute_force_single_positive(np.round(sims[i], 12), i, 1)
        bf_r3, _ = _brute_force_single_positive(np.round(sims[i], 12), i, 3)
        assert res["per_query_r_at_1"][i] == pytest.approx(bf_r1, abs=1e-12)
        assert res["per_query_r_at_3"][i] == pytest.approx(bf_r3, abs=1e-12)
        assert res["per_query_mrr"][i] == pytest.approx(bf_mrr, abs=1e-12)


def test_chained_near_ties_consistent_between_single_and_multi_positive() -> None:
    # Three candidates with chained gaps of 0.75e-12 (< tie_tol=1e-12)
    from benchmarks.analysis.task_vs_modality import (
        _score_row_multi_positive_exact,
        _single_positive_b_and_t_grouped,
    )

    scores = np.array([1.5e-12, 0.75e-12, 0.0], dtype=np.float64)
    for target in range(3):
        rel = np.array([i == target for i in range(3)], dtype=bool)
        h1_mp, _, _, _ = _score_row_multi_positive_exact(scores, rel, k=1, tie_tol=1e-12)
        b_sp, t_sp = _single_positive_b_and_t_grouped(scores, target, tie_tol=1e-12)
        r1_sp = float(np.clip((1.0 - b_sp) / t_sp, 0.0, 1.0))
        assert r1_sp == pytest.approx(h1_mp, abs=1e-15)


def test_unrounded_seed_mean_tie_preserved_in_rank_agreement() -> None:
    # Two arms with identical 2-seed integer success totals (6940/7850) must tie identically
    s42_a, s43_a = 3490 / 3925, 3450 / 3925
    s42_b, s43_b = 3440 / 3925, 3500 / 3925
    mean_a = 0.5 * (s42_a + s43_a)
    mean_b = 0.5 * (s42_b + s43_b)
    vals_x = np.array([0.91, 0.90, mean_a, mean_b, 0.87])
    vals_y = np.array([0.82, 0.80, 0.79, 0.71, 0.65])
    ra = rank_agreement(vals_x, vals_y)
    assert ra["ties"] == 1
    assert ra["concordant"] == 9 and ra["discordant"] == 0


def test_within_class_single_positive() -> None:
    rng = np.random.default_rng(7)
    q = rng.normal(size=(20, 8))
    g = q + 0.01 * rng.normal(size=(20, 8))
    y = np.array([0] * 10 + [1] * 10)
    res = score_within_class_single_positive(q, g, y, k_values=(1, 5))
    assert res["r_at_1"] == pytest.approx(1.0)
    assert res["macro_mrr"] == pytest.approx(1.0)
    assert res["per_class_chance_r1"] == {0: 0.1, 1: 0.1}


def test_readout_transforms_zero_leakage_and_zero_var_guard() -> None:
    rng = np.random.default_rng(123)
    x_fit = rng.normal(size=(80, 6))
    x_fit[:, 2] = 3.14  # constant feature must not explode
    h1_fit = x_fit + 0.1 * rng.normal(size=(80, 6))
    h2_fit = x_fit + 0.1 * rng.normal(size=(80, 6))
    h1_fit[:, 2] = 3.14
    h2_fit[:, 2] = 3.14

    x_eval_a = rng.normal(size=(20, 6))
    x_eval_b = x_eval_a.copy()
    x_eval_b[0] = 1e6  # huge perturbation on eval must NOT alter fit transform on other rows

    views_a, _ = build_readout_views(x_fit, x_eval_a, h1_fit=h1_fit, h2_fit=h2_fit)
    views_b, _ = build_readout_views(x_fit, x_eval_b, h1_fit=h1_fit, h2_fit=h2_fit)

    for mode in ("raw", "centered", "z_std", "cw"):
        assert np.allclose(views_a[mode][0], views_b[mode][0], atol=1e-14)
        assert np.allclose(views_a[mode][1][1:], views_b[mode][1][1:], atol=1e-14)
        assert np.isfinite(views_a[mode][0]).all()

    mean, scale = fit_standard_scaler(x_fit)
    assert scale[2] == 1.0
    cw_mean, w, alpha, mu = fit_cw_whitener(h1_fit, h2_fit, center_mean=mean)
    assert np.allclose(cw_mean, mean)
    assert 0.0 <= alpha <= 1.0 and mu > 0.0 and np.isfinite(w).all()


def test_stratified_half_split_is_disjoint_and_deterministic() -> None:
    y = np.array([0] * 50 + [1] * 30 + [2] * 20)
    f1, e1 = make_stratified_half_split(y, seed=42)
    f2, e2 = make_stratified_half_split(y, seed=42)
    assert np.array_equal(f1, f2) and np.array_equal(e1, e2)
    assert set(f1.tolist()).isdisjoint(set(e1.tolist()))
    assert len(f1) + len(e1) == len(y)
    for c in (0, 1, 2):
        assert int((y[f1] == c).sum()) == int((y[e1] == c).sum())


def test_multiclass_probe_grid_selection_boundary_and_warm_start() -> None:
    rng = np.random.default_rng(0)
    n_fit, n_val, n_test, d = 180, 60, 60, 12
    centers = rng.normal(scale=2.5, size=(3, d))
    y_fit = np.repeat([0, 1, 2], n_fit // 3)
    y_val = np.repeat([0, 1, 2], n_val // 3)
    y_test = np.repeat([0, 1, 2], n_test // 3)
    x_fit = centers[y_fit] + rng.normal(size=(n_fit, d))
    x_val = centers[y_val] + rng.normal(size=(n_val, d))
    x_test = centers[y_test] + rng.normal(size=(n_test, d))

    # Perturbing x_test must never alter selected C
    x_test_bad = np.zeros_like(x_test)
    r_warm = fit_multiclass_probe_grid(
        x_fit, y_fit, x_val, y_val, x_test, y_test, c_grid=(1e-4, 1e-2, 1.0, 1e2), warm_start=True
    )
    r_cold = fit_multiclass_probe_grid(
        x_fit, y_fit, x_val, y_val, x_test, y_test, c_grid=(1e-4, 1e-2, 1.0, 1e2), warm_start=False
    )
    r_bad = fit_multiclass_probe_grid(
        x_fit, y_fit, x_val, y_val, x_test_bad, y_test, c_grid=(1e-4, 1e-2, 1.0, 1e2), warm_start=True
    )
    assert r_warm["best_c"] == r_cold["best_c"] == r_bad["best_c"]
    assert r_warm["test_acc"] == pytest.approx(r_cold["test_acc"], abs=1e-6)
    assert r_warm["test_acc"] > 0.85

    # Vision inner-split probe does not leak eval
    v_a = fit_vision_linear_probe(x_fit, y_fit, x_test, y_test, c_grid=(1e-3, 1.0, 1e3), seed=42)
    v_b = fit_vision_linear_probe(x_fit, y_fit, x_test_bad, y_test, c_grid=(1e-3, 1.0, 1e3), seed=42)
    assert v_a["best_c"] == v_b["best_c"]
    assert v_a["inner_val_acc"] == pytest.approx(v_b["inner_val_acc"], abs=1e-12)


def test_ridge_ordinal_grid_and_ceiling() -> None:
    rng = np.random.default_rng(11)
    y_fit = rng.integers(0, 3, size=150).astype(np.float64)
    y_val = rng.integers(0, 3, size=60).astype(np.float64)
    y_test = rng.integers(0, 3, size=60).astype(np.float64)
    w_true = np.array([1.0, -0.5, 0.2, 0.0, 0.0])
    x_fit = y_fit[:, None] * w_true[None, :] + 0.2 * rng.normal(size=(150, 5))
    x_val = y_val[:, None] * w_true[None, :] + 0.2 * rng.normal(size=(60, 5))
    x_test = y_test[:, None] * w_true[None, :] + 0.2 * rng.normal(size=(60, 5))

    res = fit_ridge_ordinal_grid(x_fit, y_fit, x_val, y_val, x_test, y_test)
    assert res["test_r2"] > 0.85
    assert 0.85 < res["oracle_spearman_ceiling"] < 0.96
    assert res["test_spearman"] <= res["oracle_spearman_ceiling"] + 1e-6


def test_tfidf_no_val_test_leakage_and_factor_parsing() -> None:
    def _mk(split: str, n: int) -> list[dict]:
        rows = []
        facts_pool = ["a sl p1 1 h", "b wm q2 2 r", "- - - - -", "c gh r3 3 -"]
        for i in range(n):
            rows.append(
                {
                    "split": split,
                    "block": i // 4 if split in ("val", "test") else -1,
                    "scope": ("familiar" if i % 2 == 0 else "novel") if split in ("val", "test") else split,
                    "facts": facts_pool[i % len(facts_pool)],
                    "views": [
                        f"alpha beta {i} {split}" for _ in range(6 if split == "ssl" else 3)
                    ],
                }
            )
        return rows

    rows_a = {s: _mk(s, 16) for s in ("ssl", "fit", "val", "test")}
    rows_b = {s: _mk(s, 16) for s in ("ssl", "fit", "val", "test")}
    # Inject unique token into test only: must NOT enter SSL-only TF-IDF vocabulary
    rows_b["test"][0]["views"][0] = "uniquetestonlytokenxyz"

    tf_a = fit_tfidf_features(rows_a, include_fit_in_vocab=False, max_features=64)
    tf_b = fit_tfidf_features(rows_b, include_fit_in_vocab=False, max_features=64)
    assert np.allclose(tf_a["fit.0"], tf_b["fit.0"])
    assert np.allclose(tf_b["test.0"][0], 0.0)

    parsed = parse_text_factors(rows_a)
    assert set(parsed["vocabs"]) == set(FACTOR_AXES)
    assert parsed["ordinal"]["osc_freq"]["test"][0].sum() == 12


def test_bootstraps_and_rank_agreement() -> None:
    blocks = np.repeat(np.arange(8), 4)
    scopes = np.tile(["familiar", "novel", "familiar", "novel"], 8)
    a = np.where(scopes == "novel", 1.0, 0.5)
    b = np.full(32, 0.5)

    res = block_bootstrap_contrast(blocks, scopes, a, b, n_boot=200, seed=42)
    assert res["all"]["diff"] == pytest.approx(25.0)
    assert res["familiar"]["diff"] == pytest.approx(0.0)
    assert res["novel"]["ci95"] == [50.0, 50.0]

    # Variable-size filtered block bootstrap
    mask = np.arange(32) % 3 != 0
    res_f = block_bootstrap_contrast(blocks, scopes, a, b, mask=mask, n_boot=200, seed=42)
    assert np.isfinite(res_f["all"]["diff"])

    # Macro-F1 block bootstrap
    yt = [np.tile([0, 1, 0, 1], 8)]
    pa = [yt[0].copy()]
    pb = [np.zeros_like(yt[0])]
    mf1 = block_bootstrap_macro_f1_contrast(blocks, scopes, yt, pa, pb, [2], n_boot=200, seed=42)
    assert mf1["all"]["diff"] > 20.0 and mf1["all"]["ci95"][0] > 0.0

    # Stratified vision query & macro-F1 bootstrap
    y_vis = np.array([0] * 40 + [1] * 10)
    sa = np.where(y_vis == 1, 1.0, 0.5)
    sb = np.full(50, 0.5)
    q_macro = query_bootstrap_contrast(y_vis, sa, sb, stratified=True, macro=True, n_boot=200)
    assert q_macro["diff"] == pytest.approx(25.0)
    assert q_macro["ci95"] == [25.0, 25.0]

    vf1 = vision_macro_f1_bootstrap_contrast(y_vis, y_vis, np.zeros_like(y_vis), 2, n_boot=200)
    assert vf1["diff"] > 40.0

    # Rank agreement (including ULP-safe rational tie snapping)
    ra = rank_agreement(np.array([1, 2, 3, 4, 5]), np.array([1, 2, 3, 5, 4]))
    assert ra["concordant"] == 9 and ra["discordant"] == 1
    assert ra["kendall_tau_b"] == pytest.approx(0.8)
    # 1-ULP float64 difference at scale ~88 must still be recognized as an exact tie
    a_ulp = np.array([91.0, 90.0, 88.40764331210191, 88.40764331210190, 85.0])
    b_ulp = np.array([70.0, 68.0, 80.0, 71.0, 60.0])
    ra_ulp = rank_agreement(a_ulp, b_ulp)
    assert ra_ulp["ties"] == 1
    ra_const = rank_agreement(np.array([1, 1, 1]), np.array([1, 2, 3]))
    assert np.isnan(ra_const["spearman_rho"])


def test_zero_pytorch_and_zero_pandas_import() -> None:
    code = (
        "import sys\n"
        "import benchmarks.analysis.task_vs_modality\n"
        "import benchmarks.examples.task_vs_modality\n"
        "for mod in ('torch', 'pandas', 'pyarrow'):\n"
        "    assert mod not in sys.modules, f'Unexpected import: {mod}'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
