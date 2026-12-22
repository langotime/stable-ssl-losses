"""Fast CPU smoke & invariant regression tests for benchmarks/."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.common.artifacts import ensure_hf_file
from benchmarks.common.runtime import assert_no_grad_accum_trap
from benchmarks.text.evaluate import compute_csls_r10, evaluate_crossmodal_r10
from benchmarks.text.model import HistoricalHalfRangeSIGRegLoss
from benchmarks.text.train_and_eval import run_text_benchmark
from losses import SIGRegLoss


def test_core_losses_import_purity() -> None:
    """Core losses/ must never import heavy benchmark packages (timm, transformers, etc.)."""
    forbidden = {"timm", "torchvision", "transformers", "datasets", "sklearn", "scipy", "aionoscope_fsm", "benchmarks"}
    losses_dir = Path(__file__).resolve().parents[2] / "losses"
    for py_file in losses_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{py_file} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{py_file} imports from {node.module}"


def test_grad_accum_guard_and_unpinned_hf_refusal() -> None:
    assert_no_grad_accum_trap(1)
    with pytest.raises(ValueError, match="grad_accum_steps=2"):
        assert_no_grad_accum_trap(2)
    assert_no_grad_accum_trap(2, allow_mismatch=True)

    with pytest.raises(ValueError, match="unpinned"):
        ensure_hf_file("langotime/example", "file.parquet", revision="main")
    with pytest.raises(ValueError, match="unpinned"):
        ensure_hf_file("langotime/example", "file.parquet", revision="PENDING_HF_UPLOAD")


def test_historical_half_range_sigreg_exact_scale_relation() -> None:
    """Verify [0, 3] historical SIGReg is exactly 0.5x [-3, 3] SIGReg and reproduces the 4/3 total-scale shift."""
    torch.manual_seed(0)
    views = torch.randn(4, 32, 16, requires_grad=True)

    torch.manual_seed(123)
    loss_hist, m_hist = HistoricalHalfRangeSIGRegLoss(lamb=0.5, num_slices=128, n_global=2)(views, return_metrics=True)
    torch.manual_seed(123)
    loss_sym_same, m_sym_same = SIGRegLoss(lamb=0.5, num_slices=128, n_global=2)(views, return_metrics=True)
    torch.manual_seed(123)
    loss_sym_reparam, _ = SIGRegLoss(lamb=1.0 / 3.0, num_slices=128, n_global=2)(views, return_metrics=True)

    assert m_hist["sigreg_half_range"] == pytest.approx(0.5 * float(m_sym_same["sigreg"].item()), rel=1e-5)
    # Re-parameterizing lamb_sym = lamb / (2 - lamb) scales the total convex combination by 4/3 at lamb=0.5!
    assert float(loss_sym_reparam.item()) == pytest.approx((4.0 / 3.0) * float(loss_hist.item()), rel=1e-5)


def test_text_smoke_and_crossmodal_eval() -> None:
    res = run_text_benchmark(loss_name="mmse_lw", smoke=True)
    assert "baseline_step0" in res
    assert "control_bow_tfidf" in res["baseline_step0"]
    assert "pure_text_eval" in res
    assert res["pure_text_eval"]["text_to_text_retrieval"]["chance_r_at_10"] == pytest.approx(10.0 / 32.0)

    # Synthetic cross-modal alignment smoke
    rng = np.random.default_rng(0)
    x_fit = rng.standard_normal((64, 32))
    y_fit = x_fit + 0.05 * rng.standard_normal((64, 32))
    x_val = rng.standard_normal((32, 32))
    y_val = x_val + 0.05 * rng.standard_normal((32, 32))
    x_test = rng.standard_normal((40, 32))
    y_test = x_test + 0.05 * rng.standard_normal((40, 32))
    cm = evaluate_crossmodal_r10(
        text_fit=x_fit, anchor_fit=y_fit, text_val=x_val, anchor_val=y_val, text_test=x_test, anchor_test=y_test
    )
    assert cm["r_at_10"] > 0.9
    assert cm["chance_r_at_10"] == pytest.approx(10.0 / 40.0)
    assert compute_csls_r10(x_test, y_test)["gallery_size"] == 40


def test_vision_smoke_and_safetensors_replay(tmp_path: Path) -> None:
    pytest.importorskip("timm")
    pytest.importorskip("torchvision")
    pytest.importorskip("safetensors")
    from benchmarks.vision.train_and_eval import run_vision_benchmark

    ckpt_dir = tmp_path / "ckpt"
    res = run_vision_benchmark(loss_name="shared_gaussianization", smoke=True, save_checkpoint_dir=ckpt_dir)
    assert (ckpt_dir / "model.safetensors").is_file()
    assert "knn_cw_whitened_l12" in res["forensics"]
    assert "pre_ln_outliers_test" in res["forensics"]

    replay = run_vision_benchmark(loss_name="shared_gaussianization", smoke=True, replay_checkpoint_dir=ckpt_dir)
    assert replay["forensics"]["linear_l2_last4_acc"] == pytest.approx(
        res["forensics"]["linear_l2_last4_acc"], abs=1e-6
    )


def test_events_smoke() -> None:
    pytest.importorskip("aionoscope_fsm")
    from benchmarks.events.train_and_eval import run_event_benchmark

    res = run_event_benchmark(loss_name="mmse_lw", smoke=True)
    assert "control_bag_of_tuples" in res
    assert "control_random_init" in res
    assert "L2" in res["layers"]
    assert "final" in res["layers"]
