"""End-to-end CPU tests for benchmarks.ecg.train_and_eval (Fold-10 isolation, probe parity, resume)."""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sklearn_lm = pytest.importorskip("sklearn.linear_model")
torch = pytest.importorskip("torch")

try:
    from data.ptbxl import (
        PTBXL_LEADS,
        apply_train_fold_scale,
        build_ptbxl_manifest,
        fit_train_lead_stats,
    )
    from models.stable_ssl import build_ecg_model as _build_ecg_model  # noqa: F401
except ModuleNotFoundError:
    pytest.skip("lenepa-milets-2026 first-class ECG modules not on PYTHONPATH", allow_module_level=True)

from benchmarks.ecg.train_and_eval import (  # noqa: E402
    _batch_indices_without_replacement,
    _fit_multilabel_l2_logreg,
    load_ptbxl_waveforms_parallel,
    run_ecg_benchmark,
    train_one_arm,
)


def _write_wfdb16(base: Path, sig_mv: np.ndarray, leads: list[str], fs: int = 500) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    t_len, n_ch = sig_mv.shape
    dat_path = Path(f"{base}.dat")
    hea_path = Path(f"{base}.hea")
    i16 = np.round(sig_mv.astype(np.float64) * 1000.0).astype("<i2")
    i16.tofile(dat_path)
    lines = [f"{base.name} {n_ch} {fs} {t_len}"]
    for ch, lead in enumerate(leads):
        lines.append(f"{dat_path.name} 16 1000/mV 16 0 {int(i16[0, ch])} 0 0 {lead}")
    hea_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_synthetic_ptbxl(ptbxl_dir: Path, *, delete_fold10_files: bool = False) -> None:
    ptbxl_dir.mkdir(parents=True, exist_ok=True)
    scp_rows = [
        {"code": "NORM", "diagnostic": 1.0, "form": 0.0, "rhythm": 0.0, "diagnostic_class": "NORM", "diagnostic_subclass": "NORM"},
        {"code": "MI_A", "diagnostic": 1.0, "form": 0.0, "rhythm": 0.0, "diagnostic_class": "MI", "diagnostic_subclass": "AMI"},
        {"code": "AFIB", "diagnostic": 0.0, "form": 0.0, "rhythm": 1.0, "diagnostic_class": np.nan, "diagnostic_subclass": np.nan},
        {"code": "SR", "diagnostic": 0.0, "form": 0.0, "rhythm": 1.0, "diagnostic_class": np.nan, "diagnostic_subclass": np.nan},
    ]
    pd.DataFrame(scp_rows).set_index("code").to_csv(ptbxl_dir / "scp_statements.csv")

    rng = np.random.default_rng(7)
    meta_rows = []
    # 16 train patients across folds 1..8 (2 each), 6 val in fold 9, 4 locked test in fold 10
    folds_list = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8] + [9] * 6 + [10] * 4
    for idx, fold in enumerate(folds_list):
        is_mi = (idx % 2) == 1
        is_afib = (idx % 3) == 0
        codes = {("MI_A" if is_mi else "NORM"): 100.0, ("AFIB" if is_afib else "SR"): 0.0}
        rel = f"rec/r{idx:03d}"
        meta_rows.append(
            {
                "ecg_id": idx + 1,
                "patient_id": 1000 + idx,
                "strat_fold": fold,
                "validated_by_human": True,
                "filename_hr": rel,
                "scp_codes": str(codes),
            }
        )
        if delete_fold10_files and fold == 10:
            # Deliberately omit Fold-10 WFDB files to prove eval_split='val' never opens them!
            continue
        t = np.linspace(0.0, 10.0, 5000, dtype=np.float32)
        base = (0.25 * rng.standard_normal((5000, 12))).astype(np.float32)
        freq = 3.5 if is_afib else 1.2
        amp = 0.8 if is_mi else 0.3
        base += (amp * np.sin(2.0 * np.pi * freq * t))[:, None]
        _write_wfdb16(ptbxl_dir / rel, base, list(PTBXL_LEADS))

    pd.DataFrame(meta_rows).to_csv(ptbxl_dir / "ptbxl_database.csv", index=False)


def test_newton_l2_logreg_matches_sklearn_and_handles_constant_class():
    """Verify fp64 Newton-IRLS matches sklearn across C in {0.01, 1.0, 10.0} + constant column."""
    rng = np.random.default_rng(123)
    n_tr, n_ev, d = 300, 80, 32
    # Correlated power-law features
    z = rng.standard_normal((n_tr + n_ev, d))
    scales = np.geomspace(5.0, 0.05, d)
    x_all = z * scales + 1.5
    x_tr, x_ev = x_all[:n_tr], x_all[n_tr:]

    w_true = rng.standard_normal((d, 3))
    logits = (x_tr - x_tr.mean(0)) / x_tr.std(0) @ w_true
    y_tr = np.zeros((n_tr, 4), dtype=np.int64)
    y_tr[:, :3] = (logits + 0.5 * rng.standard_normal((n_tr, 3)) > np.array([0.0, 1.2, -0.8])).astype(
        np.int64
    )
    y_tr[:, 3] = 0  # constant-zero class must not destabilize other classes

    for c_val in (0.01, 1.0, 10.0):
        probs, info = _fit_multilabel_l2_logreg(
            x_tr, y_tr, x_ev, c_val=c_val, device=torch.device("cpu")
        )
        assert info["converged"] is True
        assert info["constant_classes"] == 1
        assert np.all(probs[:, 3] == 0.0)

        mu = x_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
        xtr_s, xev_s = (x_tr - mu) / sd, (x_ev - mu) / sd
        for j in range(3):
            clf = sklearn_lm.LogisticRegression(C=c_val, solver="lbfgs", tol=1e-9, max_iter=2000)
            clf.fit(xtr_s, y_tr[:, j])
            sk_p = clf.predict_proba(xev_s)[:, 1]
            np.testing.assert_allclose(probs[:, j], sk_p, atol=1e-4, rtol=1e-4)


def test_without_replacement_batching_has_zero_duplicates():
    perm_cache: dict[int, np.ndarray] = {}
    for step in range(25):
        b = _batch_indices_without_replacement(42, step, batch_size=8, n_train=20, perm_cache=perm_cache)
        assert len(b) == 8 and len(set(b.tolist())) == 8


def test_ecg_benchmark_fold10_isolation_controls_and_stochastic_resume(tmp_path: Path):
    """Prove Fold-10 files are never opened in val mode, all controls/arms run, and SIGReg resumes bit-exact."""
    ptbxl_dir = tmp_path / "ptbxl"
    # Fold-10 files DO NOT EXIST ON DISK -> any accidental read raises FileNotFoundError!
    _build_synthetic_ptbxl(ptbxl_dir, delete_fold10_files=True)

    out_dir = tmp_path / "out"
    cache_file = tmp_path / "wave_cache.npz"
    arms = [
        "split_camr_half",
        "xfit_rel_sg",
        "dual_spectral_camr",
        "mmse_lw_direct",
        "mmse_lw_ln_mlp",
        "sigreg_ln_mlp",
    ]
    res = run_ecg_benchmark(
        ptbxl_dir=ptbxl_dir,
        out_dir=out_dir,
        arms=arms,
        seed=42,
        steps=3,
        batch_size=8,
        dim=32,
        depth=2,
        num_heads=4,
        proj_dim=16,
        min_crop_patches=16,
        max_crop_patches=24,
        eval_split="val",
        io_workers=2,
        waveform_cache=cache_file,
        device_str="cpu",
        smoke=True,
    )
    assert cache_file.is_file()
    assert res["meta"]["n_loaded_patients"] == 22  # strictly 16 train + 6 val (0 Fold-10 rows!)
    assert res["meta"]["n_train"] == 16 and res["meta"]["n_eval"] == 6
    assert "test" not in res["meta"]["split_sha256"]

    # Controls include all layers + pre-LN spikes on random_init
    assert set(res["controls"].keys()) >= {"fft", "voltage_only", "random_init"}
    assert "L2_mean" in res["controls"]["random_init"]["layers"]
    assert "L2" in res["controls"]["random_init"]["pre_ln_spikes_eval"]
    assert (out_dir / "preds" / "eval_ground_truth_val.npz").is_file()

    for arm in arms:
        a = res["arms"][arm]
        assert a["training"]["status"] == "ok"
        assert a["training"]["updates_completed"] == 3
        assert (out_dir / "checkpoints" / f"s42_st3_{arm}.safetensors").is_file()
        assert (out_dir / "preds" / f"s42_st3_{arm}_val.npz").is_file()
        assert "AFIB" in a["layers"]["L2_mean"]["rhythm"]["linear_l2"]["per_class_auroc"]
        assert a["layers"]["L2_mean"]["super5"]["linear_l2"]["solver_convergence"]["converged"]

    # Fingerprint mismatch protection on cached controls
    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        run_ecg_benchmark(
            ptbxl_dir=ptbxl_dir,
            out_dir=out_dir,
            arms=["split_camr_half"],
            seed=42,
            steps=3,
            batch_size=8,
            dim=64,  # changed dim must fail closed!
            depth=2,
            num_heads=4,
            proj_dim=16,
            min_crop_patches=16,
            max_crop_patches=24,
            eval_split="val",
            io_workers=1,
            waveform_cache=cache_file,
            device_str="cpu",
            smoke=True,
        )

    # Bit-exact resume on BOTH deterministic (split_camr_half) AND stochastic (sigreg_ln_mlp)!
    m_full = build_ptbxl_manifest(ptbxl_dir, deduplicate_patients=True)
    keep = m_full.train_mask | m_full.val_mask
    m_val = type(m_full)(
        df=m_full.df.loc[keep].reset_index(drop=True),
        train_mask=m_full.train_mask[keep],
        val_mask=m_full.val_mask[keep],
        test_mask=np.zeros(int(keep.sum()), dtype=bool),
        deduplicate_patients=True,
        human_validated_only=False,
        split_sha256={"train": m_full.split_sha256["train"], "val": m_full.split_sha256["val"]},
    )
    xw = load_ptbxl_waveforms_parallel(m_val, ptbxl_dir, dst_fs=125, io_workers=1, cache_path=cache_file)
    mu, sd = fit_train_lead_stats(xw[m_val.train_mask])
    xs = apply_train_fold_scale(xw, mu, sd)[m_val.train_mask]

    for arm in ("split_camr_half", "sigreg_ln_mlp"):
        fp = {"test_arm": arm, "steps": 4}
        m_unint, _ = train_one_arm(
            arm, xs, seed=99, steps=4, batch_size=8, dim=32, depth=2, num_heads=4,
            proj_dim=16, lr=3e-4, weight_decay=0.01, num_views=4, min_crop_patches=16,
            max_crop_patches=24, norm_mode="train_fold_scale", device=torch.device("cpu"),
            resume_path=None, fingerprint=fp, checkpoint_every=0,
        )
        res_ckpt = tmp_path / f"resume_{arm}.pt"
        # Same horizon steps=4, cleanly interrupted at step 2 -> exact LR schedule + Torch RNG!
        train_one_arm(
            arm, xs, seed=99, steps=4, batch_size=8, dim=32, depth=2, num_heads=4,
            proj_dim=16, lr=3e-4, weight_decay=0.01, num_views=4, min_crop_patches=16,
            max_crop_patches=24, norm_mode="train_fold_scale", device=torch.device("cpu"),
            resume_path=res_ckpt, fingerprint=fp, checkpoint_every=2, stop_at_step=2,
        )
        m_res, sum_res = train_one_arm(
            arm, xs, seed=99, steps=4, batch_size=8, dim=32, depth=2, num_heads=4,
            proj_dim=16, lr=3e-4, weight_decay=0.01, num_views=4, min_crop_patches=16,
            max_crop_patches=24, norm_mode="train_fold_scale", device=torch.device("cpu"),
            resume_path=res_ckpt, fingerprint=fp, checkpoint_every=2,
        )
        assert sum_res["status"] == "ok"
        for k, v in m_unint.state_dict().items():
            assert torch.equal(v, m_res.state_dict()[k]), f"Resume drift in {arm}:{k}"
