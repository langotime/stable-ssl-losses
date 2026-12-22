"""Zero-bureaucracy manifest, torch-free analysis, and row-order invariant checks."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.bank import EXPERIMENTS_ROOT, list_extractions, list_runs, load
from benchmarks.common.artifacts import (
    compute_ordered_samples_sha256,
    is_full_commit_sha,
    is_full_sha256,
)


def test_bank_imports_without_torch() -> None:
    """CPU-only analysis (`pip install --group analysis`) must never import PyTorch."""
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import benchmarks.bank as bank; "
        "from benchmarks.common.runtime import compute_rankme_and_pr, paired_bootstrap_diff_ci; "
        "assert len(bank.list_runs()) >= 20; "
        "print('TORCH_FREE_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"torch-free import failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"
    assert "TORCH_FREE_OK" in res.stdout


def test_committed_experiment_manifests_valid() -> None:
    """Validate all committed run.json and extraction JSON files under benchmarks/experiments/."""
    runs = list_runs(include_retracted=True)
    assert len(runs) >= 20, f"Expected >= 20 migrated ImageNette runs, found {len(runs)}"

    for exp_dir in sorted(p for p in EXPERIMENTS_ROOT.iterdir() if p.is_dir()):
        assert (exp_dir / "summary.md").is_file(), f"Missing summary.md in {exp_dir}"

    for run_ref in runs:
        exp_id, run_id = run_ref.split("/")
        run_dir = EXPERIMENTS_ROOT / exp_id / run_id
        run_rec = json.loads((run_dir / "run.json").read_text())
        assert "seed" in run_rec and "resolved_config" in run_rec and "train_code_commit" in run_rec
        ckpt = run_rec["checkpoint"]
        assert is_full_commit_sha(ckpt["hf_revision"]), f"Unpinned HF revision in {run_ref}"
        assert is_full_sha256(ckpt["checkpoint_sha256"]), f"Invalid checkpoint SHA-256 in {run_ref}"

        for ext_path in sorted(p for p in run_dir.glob("*.json") if p.name != "run.json"):
            ext_rec = json.loads(ext_path.read_text())
            assert ext_rec["checkpoint_sha256"] == ckpt["checkpoint_sha256"], (
                f"checkpoint_sha256 mismatch in {ext_path}"
            )
            assert is_full_commit_sha(ext_rec["hf_revision"]), f"Unpinned extraction HF rev in {ext_path}"
            for fname, fsha in ext_rec["files"].items():
                assert is_full_sha256(fsha), f"Invalid file SHA-256 for {fname} in {ext_path}"


def test_bank_load_row_order_retraction_and_no_bf16(tmp_path: Path) -> None:
    """End-to-end synthetic Embedding Bank test (mmap, row-order mismatch, retraction, BF16 ban)."""
    safetensors_np = pytest.importorskip("safetensors.numpy")

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    split_rows = [
        {"split": "train", "id": f"c0/{i:03d}.png", "y": i % 3} for i in range(12)
    ] + [
        {"split": "val", "id": f"c0/v{i:03d}.png", "y": i % 3} for i in range(6)
    ]
    split_path = splits_dir / "toy-v1.jsonl.gz"
    with gzip.open(split_path, "wt", encoding="utf-8") as f:
        for r in split_rows:
            f.write(json.dumps(r) + "\n")

    ord_hashes = {
        "train": compute_ordered_samples_sha256(split_rows, split="train"),
        "val": compute_ordered_samples_sha256(split_rows, split="val"),
    }

    # Verify permuting rows changes ordered_samples_sha256
    permuted = list(split_rows)
    permuted[0], permuted[1] = permuted[1], permuted[0]
    assert compute_ordered_samples_sha256(permuted, split="train") != ord_hashes["train"]

    # Write two synthetic runs + extractions
    exp_root = tmp_path / "experiments"
    ckpt_sha = "a" * 64
    hf_rev = "b" * 40
    local_overrides: dict[str, dict[str, Path]] = {}

    for run_id, seed in (("arm-a-s42", 42), ("arm-b-s42", 42)):
        run_dir = exp_root / "toy-exp" / run_id
        run_dir.mkdir(parents=True)
        core_path = tmp_path / f"{run_id}_core.safetensors"
        rng = np.random.default_rng(seed)
        safetensors_np.save_file(
            {
                "train/cls_l12_post_ln": rng.standard_normal((12, 16)).astype(np.float32),
                "val/cls_l12_post_ln": rng.standard_normal((6, 16)).astype(np.float32),
            },
            str(core_path),
        )
        from benchmarks.common.artifacts import sha256_file

        core_sha = sha256_file(core_path)
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "train_code_commit": "0" * 40,
                    "seed": seed,
                    "resolved_config": {"loss": run_id},
                    "checkpoint": {
                        "repo_id": "langotime/toy",
                        "hf_revision": hf_rev,
                        "path": f"{run_id}/model.safetensors",
                        "checkpoint_sha256": ckpt_sha,
                    },
                }
            )
        )
        (run_dir / "fp32-v1.json").write_text(
            json.dumps(
                {
                    "extract_code_commit": "0" * 40,
                    "checkpoint_sha256": ckpt_sha,
                    "precision": "fp32_notf32",
                    "split": {"name": "toy-v1"},
                    "ordered_samples_sha256": ord_hashes,
                    "repo_id": "langotime/toy-emb",
                    "hf_revision": hf_rev,
                    "files": {"core.safetensors": core_sha},
                    "metrics": {"linear_acc": 0.9},
                }
            )
        )
        local_overrides[f"toy-exp/{run_id}"] = {"core.safetensors": core_path}

    a, b = load(
        "toy-exp/arm-a-s42",
        "toy-exp/arm-b-s42",
        experiments_root=exp_root,
        splits_root=splits_dir,
        local_files_overrides=local_overrides,
    )
    assert a["val/cls_l12_post_ln"].shape == (6, 16)
    assert a["val/cls_l12_post_ln"].dtype == np.float32
    assert np.array_equal(a.y("val"), b.y("val"))
    assert len(list_extractions(experiments_root=exp_root)) == 2

    # Retracting a run blocks loading by default
    run_a_path = exp_root / "toy-exp/arm-a-s42/run.json"
    rec_a = json.loads(run_a_path.read_text())
    rec_a["status"] = "retracted"
    rec_a["retraction_reason"] = "test retraction"
    run_a_path.write_text(json.dumps(rec_a))
    with pytest.raises(ValueError, match="retracted"):
        load("toy-exp/arm-a-s42/fp32-v1", experiments_root=exp_root, splits_root=splits_dir)
    assert len(list_runs(experiments_root=exp_root)) == 1


def test_extract_vision_embeddings_end_to_end_smoke(tmp_path: Path) -> None:
    """Verify row-order-by-construction extraction writes core + crops + patch500 with zero BF16."""
    pytest.importorskip("timm")
    pytest.importorskip("torchvision")
    safetensors = pytest.importorskip("safetensors")
    import torch
    from torch.utils.data import DataLoader

    from benchmarks.extract import extract_vision_embeddings
    from benchmarks.vision.data import (
        SyntheticVisionDataset,
        VisionAugConfig,
        build_eval_transform,
        build_multicrop_transform,
    )
    from benchmarks.vision.model import build_vision_encoder

    tr_ds = SyntheticVisionDataset(
        n_samples=16, num_classes=4, img_size=32, seed=0, transform=build_eval_transform(32), return_index=True
    )
    ev_ds = SyntheticVisionDataset(
        n_samples=8, num_classes=4, img_size=32, seed=1, transform=build_eval_transform(32), return_index=True
    )
    crop_cfg = VisionAugConfig(n_global=2, global_img_size=32, blur_kernel_size=3)
    crop_ds = SyntheticVisionDataset(
        n_samples=16, num_classes=4, img_size=32, seed=0, transform=build_multicrop_transform(crop_cfg), return_index=True
    )

    split_path = tmp_path / "toy_vis.jsonl.gz"
    with gzip.open(split_path, "wt", encoding="utf-8") as f:
        for idx, (rp, lbl) in enumerate(zip(tr_ds.rel_paths, tr_ds.labels, strict=True)):
            f.write(json.dumps({"split": "train", "id": rp, "y": int(lbl), "row": idx}) + "\n")
        for idx, (rp, lbl) in enumerate(zip(ev_ds.rel_paths, ev_ds.labels, strict=True)):
            f.write(json.dumps({"split": "val", "id": rp, "y": int(lbl), "row": idx}) + "\n")

    enc = build_vision_encoder(arch="vit_micro_smoke", proj_dim=32, img_size=32)
    out_dir = tmp_path / "ext_out"
    # Deliberately shuffle loaders to prove row-order scatter works even under shuffled iteration!
    draft = extract_vision_embeddings(
        enc,
        train_indexed_loader=DataLoader(tr_ds, batch_size=5, shuffle=True),
        eval_indexed_loader=DataLoader(ev_ds, batch_size=3, shuffle=True),
        two_crop_indexed_loader=DataLoader(crop_ds, batch_size=5, shuffle=True),
        split_name="toy_vis",
        split_jsonl_gz=split_path,
        run_ref="toy-exp/micro-s42",
        extract_id="fp32-v1",
        checkpoint_sha256="c" * 64,
        output_dir=out_dir,
        device=torch.device("cpu"),
        allow_dirty=True,
    )
    assert set(draft["files"].keys()) == {"core.safetensors", "crops.safetensors", "patch500.safetensors"}
    for fname in draft["files"]:
        with safetensors.safe_open(str(out_dir / fname), framework="numpy") as f:
            for k in f.keys():
                arr = f.get_tensor(k)
                assert arr.dtype != np.dtype("V2")  # pure-NumPy loads cleanly (no BF16)
    with safetensors.safe_open(str(out_dir / "crops.safetensors"), framework="numpy") as f:
        assert f.get_tensor("train/two_crop_cls_l04_post_ln").shape == (16, 2, 64)
