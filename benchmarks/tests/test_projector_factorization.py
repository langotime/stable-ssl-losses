"""CPU unit tests for reconciled Stage 2 projector factorization heads, scaling, and resume parity."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.text.projector_factorization import (
    OrthonormalRandomProjection,
    build_stage2_criterion,
    build_stage2_head,
    stage2_canary_jobs,
    stage2_dim_batch_jobs,
    stage2_mlp_norm_jobs,
)


def test_orthonormal_projection_preserves_per_dim_variance_and_is_nested() -> None:
    d_in = 64
    p16 = OrthonormalRandomProjection(d_in, 16, seed=74)
    p32 = OrthonormalRandomProjection(d_in, 32, seed=74)
    # Exact orthonormal columns: W^T W = I (scale = 1.0, NO sqrt(d_in/d_out) inflation!)
    torch.testing.assert_close(p16.weight.double().T @ p16.weight.double(), torch.eye(16, dtype=torch.float64), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(p32.weight.double().T @ p32.weight.double(), torch.eye(32, dtype=torch.float64), atol=1e-5, rtol=1e-5)
    # Nested subspaces: first 16 columns of p32 match p16 exactly
    torch.testing.assert_close(p32.weight[:, :16], p16.weight, atol=1e-6, rtol=1e-6)
    # Isotropic unit-variance input stays unit per-coordinate variance across D=16 and D=32
    x = torch.randn(4096, d_in, generator=torch.Generator().manual_seed(1))
    assert abs(float(p16(x).pow(2).mean().item()) - 1.0) < 0.05
    assert abs(float(p32(x).pow(2).mean().item()) - 1.0) < 0.05


def test_factorial_heads_share_identical_hidden_init_and_zero_rng_leak() -> None:
    # Building a head must NOT perturb global torch RNG
    torch.manual_seed(999)
    before = torch.get_rng_state()
    h_none = build_stage2_head("mlp1_none_none", d_in=32, d_out=16, seed=74)
    h_ln = build_stage2_head("mlp1_ln_gelu", d_in=32, d_out=16, seed=74)
    h_bn = build_stage2_head("mlp1_bn_gelu", d_in=32, d_out=16, seed=74)
    torch.testing.assert_close(torch.get_rng_state(), before)

    # First linear layer weight & final readout weight must match across 2x3 factorial cells
    torch.testing.assert_close(h_none[0].weight, h_ln[0].weight)
    torch.testing.assert_close(h_none[0].weight, h_bn[0].weight)
    assert h_none[0].bias is None and h_ln[0].bias is None and h_bn[0].bias is None
    torch.testing.assert_close(h_none[-1].weight, h_ln[-1].weight)
    torch.testing.assert_close(h_none[-1].weight, h_bn[-1].weight)


def test_sigreg_criterion_matches_n_global_none_and_batch_ratio() -> None:
    crit64, m64 = build_stage2_criterion("sigreg", batch_size=64, sigreg_lamb_b128=0.20)
    crit128, m128 = build_stage2_criterion("sigreg", batch_size=128, sigreg_lamb_b128=0.20)
    assert m64["n_global"] is None and m128["n_global"] is None
    r64 = m64["lamb"] * 64.0 / (1.0 - m64["lamb"])
    r128 = m128["lamb"] * 128.0 / (1.0 - m128["lamb"])
    assert abs(r64 - r128) < 1e-4
    # Criterion forward works on (V, B, D)
    out = crit64(torch.randn(4, 8, 16))
    assert torch.isfinite(out)


def test_stage2_job_grids_and_unknown_only_ids() -> None:
    assert len(stage2_canary_jobs(smoke=False)) == 4
    db = stage2_dim_batch_jobs(smoke=False)
    # 2 seeds * (7*2 mmse_1k + 5*2 sigreg_1k + 5*2 2k_matched) + 3 unshrunk = 71 runs
    assert len(db) == 2 * (14 + 10 + 10) + 3
    mn = stage2_mlp_norm_jobs(smoke=False)
    # 3 seeds * (10 H4a + 3 H4b) = 39 runs
    assert len(mn) == 3 * 13

    from benchmarks.text.projector_factorization import _select_jobs
    with pytest.raises(ValueError, match="Unknown --only-ids"):
        _select_jobs(argparse.Namespace(suite="canary", smoke=False, sigreg_lamb_b128=0.05, only_ids="nonexistent"))


def _dataset_v2_dir() -> Path | None:
    env = os.environ.get("PLATONIC_DATASET_V2_DIR", "").strip()
    if not env:
        return None
    p = Path(env)
    return p if p.exists() else None


def test_interrupted_vs_uninterrupted_resume_parity(tmp_path: Path) -> None:
    data_dir = _dataset_v2_dir()
    if data_dir is None:
        pytest.skip("Set PLATONIC_DATASET_V2_DIR to run local Dataset v2 integration smoke tests")
    from benchmarks.text.projector_factorization import run_train

    out_full = tmp_path / "full"
    out_res = tmp_path / "resumed"
    common = dict(
        suite="canary", dataset_v2=str(data_dir), sigreg_lamb_b128=0.05,
        only_ids="canary-s74-sigreg-l0p05-bn", min_free_gib=1.0, cpu=True, smoke=True,
    )
    run_train(argparse.Namespace(output=str(out_full), interrupt_after_step=0, **common))
    run_train(argparse.Namespace(output=str(out_res), interrupt_after_step=1, **common))
    assert (out_res / "canary" / "resume_canary-s74-sigreg-l0p05-bn.pt").exists()
    run_train(argparse.Namespace(output=str(out_res), interrupt_after_step=0, **common))
    assert not (out_res / "canary" / "resume_canary-s74-sigreg-l0p05-bn.pt").exists()

    f_full = torch.load(out_full / "canary" / "features" / "canary-s74-sigreg-l0p05-bn.pt", weights_only=True)
    f_res = torch.load(out_res / "canary" / "features" / "canary-s74-sigreg-l0p05-bn.pt", weights_only=True)
    torch.testing.assert_close(f_full["val_0"], f_res["val_0"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(f_full["val_head_0"], f_res["val_head_0"], atol=1e-5, rtol=1e-5)


def test_sigreg_diag_heads_and_smoke(tmp_path: Path) -> None:
    from benchmarks.text.projector_factorization import (
        OrthonormalDropDirectionProjection,
        OrthonormalRandomProjectionScaled,
        build_stage2_head,
        run_eval,
        run_train,
    )

    null_dir = torch.tensor([1.0, 2.0, -0.5, 0.25, 1.5, -1.0, 0.75, 0.5], dtype=torch.float32)
    drop_head = build_stage2_head("rand_orth_drop_ln", 8, 7, seed=74, ln_null_dir=null_dir)
    assert isinstance(drop_head, OrthonormalDropDirectionProjection)
    w = drop_head.weight.double()
    torch.testing.assert_close(w.T @ w, torch.eye(7, dtype=torch.float64), atol=1e-6, rtol=1e-6)
    v = (null_dir / null_dir.norm()).double()
    torch.testing.assert_close(v @ w, torch.zeros(7, dtype=torch.float64), atol=1e-6, rtol=1e-6)

    sc_head = build_stage2_head("rand_orth_scalar", 8, 8, seed=74)
    assert isinstance(sc_head, OrthonormalRandomProjectionScaled)
    assert sum(p.numel() for p in sc_head.parameters() if p.requires_grad) == 1

    data_dir = _dataset_v2_dir()
    if data_dir is None:
        pytest.skip("Set PLATONIC_DATASET_V2_DIR to run local Dataset v2 integration smoke tests")
    out_dir = tmp_path / "diag"
    ns = argparse.Namespace(
        suite="stage2_sigreg_diag",
        dataset_v2=str(data_dir),
        output=str(out_dir),
        sigreg_lamb_b128=0.05,
        only_ids="",
        min_free_gib=1.0,
        interrupt_after_step=0,
        cpu=True,
        smoke=True,
    )
    run_train(ns)
    run_eval(ns)
    assert (out_dir / "stage2_sigreg_diag" / "stage2_eval.json").exists()


def test_stage4_ood_bge_smoke(tmp_path: Path) -> None:
    from benchmarks.text.projector_factorization import (
        run_eval,
        run_train,
        stage4_ood_bge_jobs,
    )

    jobs = stage4_ood_bge_jobs(smoke=False)
    assert len(jobs) == 20  # 10 arms x 2 untouched seeds (81, 82)
    data_dir = _dataset_v2_dir()
    if data_dir is None:
        pytest.skip("Set PLATONIC_DATASET_V2_DIR to run local Dataset v2 integration smoke tests")
    out_dir = tmp_path / "s4"
    ns = argparse.Namespace(
        suite="stage4_ood_bge",
        dataset_v2=str(data_dir),
        output=str(out_dir),
        sigreg_lamb_b128=0.05,
        only_ids="s81-bge-mmse-ctor_in_mod_bn,s81-bge-mmse-ctor_prh_ridge,s81-bge-sigreg-ctor_bn,s81-bge-sigreg-ctor_orth256",
        min_free_gib=1.0,
        interrupt_after_step=0,
        cpu=True,
        smoke=True,
    )
    run_train(ns)
    run_eval(ns)
    rep = json.loads((out_dir / "stage4_ood_bge" / "stage2_eval.json").read_text())
    assert rep["inner_fold_ts_standardize"] is True
    assert set(rep["runs"]["initial"]["prh"]["layer_sweep_mantis_intrinsic"].keys()) == {"L8", "L16", "L24"}
    npz = np.load(out_dir / "stage4_ood_bge" / "row_credits.npz")
    assert "s81-bge-mmse-ctor_in_mod_bn__mantis_head_tech_proc" in npz.files
    assert "s81-bge-mmse-ctor_in_mod_bn__mantis_head_ts2tech_proc" in npz.files
