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
        "import sys\n"
        "class _BlockTorch:\n"
        "  def find_spec(self, name, *a, **kw):\n"
        "    if name == 'torch' or name.startswith('torch.'):\n"
        "      raise ModuleNotFoundError('torch blocked in CPU analysis test')\n"
        "sys.meta_path.insert(0, _BlockTorch())\n"
        "import benchmarks.bank as bank\n"
        "import benchmarks.examples.cpu_analysis as cpu_an\n"
        "from benchmarks.common.runtime import compute_rankme_and_pr, paired_bootstrap_diff_ci\n"
        "assert 'torch' not in sys.modules\n"
        "assert len(bank.list_runs()) >= 20\n"
        "assert hasattr(cpu_an, 'analyze_vision_run') and hasattr(cpu_an, 'analyze_text_run')\n"
        "print('TORCH_FREE_OK')\n"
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
    active_runs = list_runs(include_retracted=False)
    exts = list_extractions(include_retracted=True)
    assert len(runs) >= 237
    assert len(active_runs) >= 237, f"Expected >= 237 active runs across 12 experiments, found {len(active_runs)}"
    assert len(exts) >= 237

    exp_dirs = sorted(p for p in EXPERIMENTS_ROOT.iterdir() if p.is_dir())
    assert len(exp_dirs) >= 12, f"Expected >= 12 experiment directories, found {len(exp_dirs)}"
    for exp_dir in exp_dirs:
        assert (exp_dir / "summary.md").is_file(), f"Missing summary.md in {exp_dir}"

    for run_ref in runs:
        exp_id, run_id = run_ref.split("/")
        run_dir = EXPERIMENTS_ROOT / exp_id / run_id
        run_rec = json.loads((run_dir / "run.json").read_text())
        assert "seed" in run_rec and "resolved_config" in run_rec and "train_code_commit" in run_rec
        ckpt = run_rec["checkpoint"]
        assert is_full_commit_sha(ckpt["hf_revision"]), f"Unpinned HF revision in {run_ref}"
        assert is_full_sha256(ckpt["checkpoint_sha256"]), f"Invalid checkpoint SHA-256 in {run_ref}"
        for irec in run_rec.get("intermediate_checkpoints", []):
            assert is_full_commit_sha(irec["hf_revision"]), f"Unpinned intermediate HF revision in {run_ref}"
            assert is_full_sha256(irec["checkpoint_sha256"]), f"Invalid intermediate SHA-256 in {run_ref}"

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


def test_canonical_split_manifests_present() -> None:
    """Verify all committed canonical split files exist and match expected split counts."""
    from benchmarks.bank import SPLITS_ROOT
    from benchmarks.common.artifacts import load_split_jsonl_gz

    expected = {
        "imagenette-v2.jsonl.gz": {"train": 9469, "val": 3925},
        "galaxy10-decals.jsonl.gz": {"train": 15962, "test": 1774},
    }
    for fname, counts in expected.items():
        rows = load_split_jsonl_gz(SPLITS_ROOT / fname)
        by_sp: dict[str, int] = {}
        for r in rows:
            sp = str(r["split"])
            by_sp[sp] = by_sp.get(sp, 0) + 1
        for sp, exp_n in counts.items():
            assert by_sp.get(sp) == exp_n, f"{fname} split={sp}: got {by_sp.get(sp)} != {exp_n}"


def test_extract_text_embeddings_and_safetensors_roundtrip(tmp_path: Path) -> None:
    """Verify TextJEPAEncoder safetensors strict=True load, shuffled-batch fp32 extraction, and bank.load."""
    safetensors = pytest.importorskip("safetensors")
    import torch

    from benchmarks.extract import extract_text_embeddings
    from benchmarks.text.model import (
        FullWristbandRefLoss,
        TextModelConfig,
        build_text_encoder,
        load_text_encoder_safetensors,
        save_text_encoder_safetensors,
    )

    cfg = TextModelConfig(mode="micro_smoke", proj_hidden_dim=128, proj_out_dim=32, proj_layers=3, proj_norm="layer", vocab_size=256, max_length=32)
    enc = build_text_encoder(cfg)
    ckpt_dir = tmp_path / "text_ckpt"
    save_text_encoder_safetensors(enc, ckpt_dir, metadata={"test": True})
    reloaded = load_text_encoder_safetensors(ckpt_dir, device="cpu")

    # Quick sanity check for FullWristbandRefLoss forward/backward
    wb = FullWristbandRefLoss()
    v_in = torch.randn(4, 16, 32, requires_grad=True)
    wb_loss, wb_m = wb(v_in, return_metrics=True)
    wb_loss.backward()
    assert torch.isfinite(wb_loss) and torch.isfinite(v_in.grad).all() and "wristband_reg_mean" in wb_m

    split_texts = {
        "split_a_fit": [f"rising signal example {i}" for i in range(10)],
        "split_a_test_canonical": [f"oscillating test item {i}" for i in range(6)],
    }
    split_path = tmp_path / "toy_text.jsonl.gz"
    with gzip.open(split_path, "wt", encoding="utf-8") as f:
        for sp, txts in split_texts.items():
            for i in range(len(txts)):
                f.write(json.dumps({"split": sp, "id": f"{sp}/{i:04d}", "y": 0, "row": i}) + "\n")

    out_ord = tmp_path / "ext_ord"
    out_shuf = tmp_path / "ext_shuf"
    from benchmarks.common.artifacts import sha256_file

    ckpt_sha = sha256_file(ckpt_dir / "model.safetensors")
    d_ord = extract_text_embeddings(
        reloaded,
        split_texts=split_texts,
        tokenizer=None,
        split_name="toy_text",
        split_jsonl_gz=split_path,
        run_ref="toy-text/arm-s42",
        extract_id="fp32-v1",
        checkpoint_sha256=ckpt_sha,
        output_dir=out_ord,
        device=torch.device("cpu"),
        batch_size=4,
        max_length=32,
        layer_sweep_splits=("split_a_test_canonical",),
        shuffle_batches_for_test=False,
        allow_dirty=True,
    )
    d_shuf = extract_text_embeddings(
        reloaded,
        split_texts=split_texts,
        tokenizer=None,
        split_name="toy_text",
        split_jsonl_gz=split_path,
        run_ref="toy-text/arm-s42",
        extract_id="fp32-v1",
        checkpoint_sha256=ckpt_sha,
        output_dir=out_shuf,
        device=torch.device("cpu"),
        batch_size=4,
        max_length=32,
        layer_sweep_splits=("split_a_test_canonical",),
        shuffle_batches_for_test=True,
        allow_dirty=True,
    )
    assert d_ord["ordered_samples_sha256"] == d_shuf["ordered_samples_sha256"]
    with (
        safetensors.safe_open(str(out_ord / "core.safetensors"), framework="numpy") as f1,
        safetensors.safe_open(str(out_shuf / "core.safetensors"), framework="numpy") as f2,
    ):
        assert set(f1.keys()) == set(f2.keys())
        for k in f1.keys():
            a1, a2 = f1.get_tensor(k), f2.get_tensor(k)
            assert a1.dtype == np.float32
            assert np.allclose(a1, a2, atol=1e-5), f"Shuffled extraction diverged on {k}"

    # Verify projector-free (MLM-only) roundtrip and extraction without proj_z
    cfg_noproj = TextModelConfig(
        mode="micro_smoke",
        proj_hidden_dim=128,
        proj_out_dim=32,
        proj_layers=3,
        proj_norm="layer",
        vocab_size=256,
        max_length=32,
        has_projector=False,
    )
    enc_np = build_text_encoder(cfg_noproj)
    assert enc_np.projector is None
    np_ckpt_dir = tmp_path / "text_noproj_ckpt"
    save_text_encoder_safetensors(enc_np, np_ckpt_dir)
    reloaded_np = load_text_encoder_safetensors(np_ckpt_dir, device="cpu")
    assert reloaded_np.projector is None
    out_np = tmp_path / "ext_noproj"
    extract_text_embeddings(
        reloaded_np,
        split_texts=split_texts,
        tokenizer=None,
        split_name="toy_text",
        split_jsonl_gz=split_path,
        run_ref="toy-text/mlm-s42",
        extract_id="fp32-v1",
        checkpoint_sha256=sha256_file(np_ckpt_dir / "model.safetensors"),
        output_dir=out_np,
        device=torch.device("cpu"),
        batch_size=4,
        max_length=32,
        layer_sweep_splits=("split_a_test_canonical",),
        allow_dirty=True,
    )
    with safetensors.safe_open(str(out_np / "core.safetensors"), framework="numpy") as fnp:
        assert all(not k.endswith("/proj_z") for k in fnp.keys())
        assert "split_a_fit/cls_last" in fnp.keys()
        assert "split_a_test_canonical/cls_last" in fnp.keys()



def test_text_catalog_matches_matrix() -> None:
    import csv

    from benchmarks.text.dataset import MANIFEST_SHA256

    root = EXPERIMENTS_ROOT.parent
    matrix = json.loads((root / "configs/text.json").read_text())
    info = json.loads((root / "manifests/artifacts.json").read_text())["text_datasets"]
    assert set(info) == {"synthetic_text"}
    pins = info["synthetic_text"]
    assert pins["manifest_sha256"] == MANIFEST_SHA256
    assert is_full_sha256(pins["release"]["manifest"])
    revisions = pins["release"]["revisions"]
    for pin in (pins["revision"], pins["supplemental_revision"], *revisions.values()):
        assert is_full_commit_sha(pin) and len(set(pin)) > 1
    with (root / "reference/text_runs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    scores = {row["reference"]: row for row in rows}
    assert len(rows) == len(scores) == 181
    assert {k for k, row in scores.items() if not row["control"]} == set(matrix)
    assert len(matrix) == 175
    assert {
        r for r in list_runs(include_retracted=True) if r.startswith("text-")
    } == set(matrix)
    for ref, c in matrix.items():
        d = EXPERIMENTS_ROOT / ref
        rec = json.loads((d / "run.json").read_text())
        assert rec["resolved_config"] == c and rec["base_manifest"] == MANIFEST_SHA256
        checkpoints = [*rec["intermediate_checkpoints"], rec["checkpoint"]]
        assert len(checkpoints) == 8
        assert [q["step"] for q in checkpoints] == [
            int(c["steps"] * f) for f in (0, 0.025, 0.0625, 0.125, 0.25, 0.5, 0.75, 1)
        ]
        for item in checkpoints:
            assert (
                item["repo_id"] == pins["repos"]["model"]
                and item["hf_revision"] == revisions["model"]
            )
            assert is_full_sha256(item["config_sha256"])
            assert item["path"] == f"runs/{ref}/step-{item['step']}/model.safetensors"
        assert list_extractions(ref) == [ref + "/mixed"]
        ext = json.loads((d / "mixed.json").read_text())
        assert ext["split"]["name"] == "synthetic-text"
        assert (
            ext["repo_id"] == pins["repos"]["dataset"]
            and ext["hf_revision"] == revisions["dataset"]
        )
        assert ext["bank_path"] == "runs/" + ref + "/core.safetensors"
        assert ext["files"] == {"core.safetensors": scores[ref]["bank_sha256"]}
        assert ext["checkpoint_sha256"] == scores[ref]["weights_sha256"]
        assert set(ext["ordered_samples_sha256"]) == {"fit", "val", "test"}


def test_wrong_text_order_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    import benchmarks.bank as bank

    monkeypatch.setattr(bank, "_text_order", lambda *args: (("fit", "swapped"),))
    with pytest.raises(RuntimeError, match="Row-order"):
        bank.load("text-scratch-20k-ln/base-20k-sph-log-swd-s42", offline=True)
