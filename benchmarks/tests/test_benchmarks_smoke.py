"""Fast CPU smoke & invariant regression tests for benchmarks/."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.common.artifacts import ensure_hf_file
from benchmarks.common.runtime import assert_no_grad_accum_trap
from benchmarks.run import _load_presets
from benchmarks.text.evaluate import compute_csls_r10, evaluate_crossmodal_r10
from benchmarks.text.model import HistoricalHalfRangeSIGRegLoss
from benchmarks.text.train_and_eval import run_text_benchmark
from losses import LOSS_REGISTRY, SIGRegLoss, build_loss


def test_anchor_presets_preserve_replay() -> None:
    presets = _load_presets()
    supported = {name for name, cls in LOSS_REGISTRY.items() if hasattr(cls(), "n_global")}
    for suite in ("text", "vision"):
        matched = presets[suite]["global-anchors"]["runs"]
        ablation = presets[suite]["two-anchors"]["runs"]
        assert {run["kwargs"]["loss_name"] for run in matched} == supported
        for full, pair in zip(matched, ablation, strict=True):
            cfg = full["kwargs"]
            loss = build_loss(cfg["loss_name"], **cfg["loss_kwargs"])
            assert loss.n_global == cfg.get("n_global_views", cfg["n_views"])
            assert pair["kwargs"] == {**cfg, "loss_kwargs": {**cfg["loss_kwargs"], "n_global": 2}}
    old = presets["text"]["angular-mmd-vs-wristband"]["runs"][0]["kwargs"]
    assert build_loss(old["loss_name"], **old.get("loss_kwargs", {})).n_global is None


def test_core_losses_import_purity() -> None:
    """Core losses/ must never import heavy benchmark packages (timm, transformers, etc.)."""
    forbidden = {"timm", "torchvision", "transformers", "datasets", "sklearn", "scipy", "benchmarks"}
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
    assert res["n_global_views"] is None  # Hash-tokenized smoke data skips cropping.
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
    import json

    from benchmarks.vision.model import load_encoder_safetensors
    from benchmarks.vision.train_and_eval import run_vision_benchmark

    ckpt_dir = tmp_path / "ckpt"
    res = run_vision_benchmark(loss_name="shared_gaussianization", smoke=True, save_checkpoint_dir=ckpt_dir)
    assert res["n_global_views"] == res["n_views"] == 4
    assert res["proj_norm"] == "batch"
    assert (ckpt_dir / "model.safetensors").is_file()
    assert "knn_cw_whitened_l12" in res["forensics"]
    assert "pre_ln_outliers_test" in res["forensics"]

    replay = run_vision_benchmark(loss_name="shared_gaussianization", smoke=True, replay_checkpoint_dir=ckpt_dir)
    assert replay["forensics"]["linear_l2_last4_acc"] == pytest.approx(
        res["forensics"]["linear_l2_last4_acc"], abs=1e-6
    )

    # Verify legacy config.json without proj_norm still defaults to BatchNorm1d with strict=True
    cfg_path = ckpt_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg.pop("proj_norm", None)
    cfg_path.write_text(json.dumps(cfg) + "\n")
    legacy_enc = load_encoder_safetensors(ckpt_dir, device="cpu")
    assert legacy_enc.proj_norm == "batch"


def test_vision_layernorm_trajectory_checkpoints_telemetry_and_random_init(tmp_path: Path) -> None:
    pytest.importorskip("timm")
    pytest.importorskip("torchvision")
    pytest.importorskip("safetensors")
    from benchmarks.vision.model import load_encoder_safetensors
    from benchmarks.vision.train_and_eval import run_vision_benchmark

    # 1) LayerNorm projector + intermediate trajectory checkpoints + online telemetry
    ln_dir = tmp_path / "ln_ckpt"
    res_ln = run_vision_benchmark(
        loss_name="mmse_lw",
        proj_norm="layer",
        epochs=2,
        smoke=True,
        save_checkpoint_dir=ln_dir,
        save_checkpoint_epochs=(1, 2),
        telemetry_interval_epochs=1,
    )
    assert res_ln["proj_norm"] == "layer"
    assert len(res_ln["training"]["online_telemetry"]) == 2
    assert res_ln["training"]["online_telemetry"][0]["epoch"] == 1
    assert "l12_rankme" in res_ln["training"]["online_telemetry"][0]
    assert "linear_l12_acc" in res_ln["training"]["online_telemetry"][0]
    assert len(res_ln["training"]["saved_checkpoints"]) == 1
    assert res_ln["training"]["saved_checkpoints"][0]["epoch"] == 1
    ep1_dir = ln_dir / "trajectory" / "ep0001"
    assert (ep1_dir / "model.safetensors").is_file()
    assert (ep1_dir / "config.json").is_file()
    enc_ep1 = load_encoder_safetensors(ep1_dir, device="cpu")
    assert enc_ep1.proj_norm == "layer"
    enc_final = load_encoder_safetensors(ln_dir, device="cpu")
    assert enc_final.proj_norm == "layer"

    # 2) random_init with epochs=0 skips training loop cleanly and saves valid weights
    rnd_dir = tmp_path / "rnd_ckpt"
    res_rnd = run_vision_benchmark(
        loss_name="random_init",
        epochs=0,
        proj_norm="batch",
        smoke=True,
        save_checkpoint_dir=rnd_dir,
    )
    assert res_rnd["training"]["total_steps"] == 0
    assert res_rnd["training"]["final_loss"] is None
    assert (rnd_dir / "model.safetensors").is_file()
    assert "linear_l2_last4_acc" in res_rnd["forensics"]
    enc_rnd = load_encoder_safetensors(rnd_dir, device="cpu")
    assert enc_rnd.proj_norm == "batch"

    # 3) Preemption resume reloads state from resume_state_path and finishes cleanly
    res_dir = tmp_path / "resume_ckpt"
    resume_pt = tmp_path / "resume_state.pt"
    run_vision_benchmark(
        loss_name="mmse_lw",
        proj_norm="layer",
        epochs=2,
        smoke=True,
        save_checkpoint_dir=res_dir,
        save_checkpoint_epochs=(1, 2),
        telemetry_interval_epochs=1,
        resume_state_path=resume_pt,
        resume_save_every_epochs=1,
    )
    assert resume_pt.is_file()
    res_resumed = run_vision_benchmark(
        loss_name="mmse_lw",
        proj_norm="layer",
        epochs=2,
        smoke=True,
        save_checkpoint_dir=res_dir,
        save_checkpoint_epochs=(1, 2),
        telemetry_interval_epochs=1,
        resume_state_path=resume_pt,
        resume_save_every_epochs=1,
    )
    assert res_resumed["training"]["total_steps"] == res_ln["training"]["total_steps"]
    assert len(res_resumed["training"]["online_telemetry"]) == 2
