"""Canonical fp32 embedding extractor (Vision & Text) with row-order-by-construction and batch CLI.

Design invariants enforced mechanically:
  1. ``autocast=False`` and ``allow_tf32=False`` for canonical IEEE fp32 exports so small
     eigenvalues of ``C_w`` and linear alignment maps are never corrupted by bf16 rounding.
  2. Row order is correct BY CONSTRUCTION: inputs carry explicit ``row_idx``, outputs are
     scattered into ``NaN``-initialized arrays ``out[row_idx] = emb``, and zero NaNs / zero
     duplicate indices are asserted before saving.
  3. Zero ``BF16`` tensors in any ``.safetensors`` file (pure-NumPy safetensors compatibility).
  4. Vision: separate ``crops.safetensors`` stores paired ``L9-L12`` ``fp32`` training crops so
     headline ``last4`` (1536x1536) ``C_w`` whitening is reproducible offline on CPU; optional
     ``patch500.safetensors`` stores post-LN patch tokens only (``fp16`` safe; pre-LN residual
     norms stay ``fp32`` in ``core.safetensors``).
  5. Text: ``core.safetensors`` stores ``fp32`` final-layer pooled embeddings + projector outputs
     across all evaluation splits in ``split_jsonl_gz``, plus intermediate layers (``L4``, ``L8``)
     on designated test splits.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file

from benchmarks.common.artifacts import (
    compute_ordered_samples_sha256,
    ensure_hf_file,
    load_manifest,
    load_split_jsonl_gz,
    sha256_file,
)
from benchmarks.common.runtime import seed_everything

MANIFEST_PATH = Path(__file__).parent / "manifests" / "artifacts.json"
SPLITS_ROOT = Path(__file__).parent / "splits"


def _current_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _assert_clean_git(*, allow_dirty: bool) -> str:
    commit = _current_git_commit()
    if allow_dirty:
        return commit
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
    ).strip()
    if status:
        raise RuntimeError(
            "Working tree has uncommitted changes. Commit before extracting canonical embeddings "
            "(or pass allow_dirty=True / --allow-dirty for local smoke/dev runs)."
        )
    return commit


def _scatter_checked(
    target: np.ndarray,
    seen: np.ndarray,
    row_indices: np.ndarray,
    batch_values: np.ndarray,
) -> None:
    """Scatter batch rows by explicit index and reject duplicate indices immediately."""
    idx = np.asarray(row_indices, dtype=np.int64)
    if np.any(seen[idx]):
        raise RuntimeError("Duplicate row_idx detected during extraction!")
    seen[idx] = True
    target[idx] = batch_values


def _finalize_checked(target: np.ndarray, seen: np.ndarray, name: str) -> torch.Tensor:
    if not bool(seen.all()):
        missing = int((~seen).sum())
        raise RuntimeError(f"Extraction incomplete for {name}: {missing} rows never filled!")
    if not bool(np.isfinite(target).all()):
        raise RuntimeError(f"Non-finite values detected in extracted tensor {name}!")
    t = torch.from_numpy(np.ascontiguousarray(target))
    if t.dtype == torch.bfloat16:
        raise RuntimeError(f"Refusing BF16 tensor in safetensors export: {name}")
    return t


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


@torch.no_grad()
def extract_vision_embeddings(
    encoder: Any,
    *,
    train_indexed_loader: Any,
    eval_indexed_loader: Any,
    two_crop_indexed_loader: Any | None,
    split_name: str,
    split_jsonl_gz: Path,
    run_ref: str,
    extract_id: str,
    checkpoint_sha256: str,
    output_dir: Path,
    device: torch.device,
    eval_split_key: str = "val",
    crop_seed: int = 1729,
    include_patch500: bool = True,
    allow_dirty: bool = False,
    extract_commit_override: str | None = None,
) -> dict[str, Any]:
    """Extract canonical IEEE fp32 Vision embeddings into core + crops (+ optional patch500)."""
    extract_commit = extract_commit_override or _assert_clean_git(allow_dirty=allow_dirty)
    split_rows = load_split_jsonl_gz(split_jsonl_gz)
    train_rows = [r for r in split_rows if r.get("split") == "train"]
    eval_rows = [r for r in split_rows if r.get("split") == eval_split_key]
    n_train = len(train_rows)
    n_eval = len(eval_rows)

    # Fail-closed verification that dataset row order & labels match split_jsonl_gz when exposed
    for loader_obj, expected_rows, lbl in (
        (train_indexed_loader, train_rows, "train"),
        (eval_indexed_loader, eval_rows, eval_split_key),
    ):
        ds = getattr(loader_obj, "dataset", None)
        if ds is not None and hasattr(ds, "rel_paths") and hasattr(ds, "labels"):
            if len(ds.rel_paths) != len(expected_rows):
                raise RuntimeError(
                    f"Dataset length mismatch on {lbl}: dataset={len(ds.rel_paths)} vs split={len(expected_rows)}"
                )
            for i, (rp, y_val, exp) in enumerate(zip(ds.rel_paths, ds.labels, expected_rows, strict=True)):
                if str(rp) != str(exp["id"]) or int(y_val) != int(exp["y"]):
                    raise RuntimeError(
                        f"Row-order/label mismatch on {lbl} row {i}: "
                        f"dataset=({rp!r}, {y_val}) vs split=({exp['id']!r}, {exp['y']})"
                    )

    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    try:
        encoder.to(device).eval()
        depth = int(encoder.depth)
        embed_dim = int(encoder.embed_dim)
        proj_dim = int(encoder.proj_dim)

        if depth >= 12:
            layer_indices = (2, 5, 8, 9, 10, 11)
            last4_indices = (8, 9, 10, 11)
        else:
            layer_indices = tuple(range(depth))
            last4_indices = tuple(range(max(0, depth - 4), depth))
        last_idx = (depth - 1,)

        def _run_split(
            loader: Any, n_rows: int, prefix: str, capture_patch500: bool = False
        ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
            cls_bufs = {li: np.full((n_rows, embed_dim), np.nan, dtype=np.float32) for li in layer_indices}
            pm_buf = np.full((n_rows, embed_dim), np.nan, dtype=np.float32)
            z_buf = np.full((n_rows, proj_dim), np.nan, dtype=np.float32)
            pre_norm_buf: np.ndarray | None = None
            post_norm_buf: np.ndarray | None = None
            p500_buf: np.ndarray | None = None
            p500_n = min(500, n_rows)
            p500_seen = np.zeros(p500_n, dtype=bool)
            seen = np.zeros(n_rows, dtype=bool)

            for x, _y, row_idx in loader:
                if x.ndim == 5:
                    x = x[:, 0]
                x = x.to(device=device, dtype=torch.float32)
                idx_np = row_idx.numpy() if isinstance(row_idx, torch.Tensor) else np.asarray(row_idx)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    blocks_post = encoder.extract_blocks(x, block_indices=layer_indices, norm=True)
                    blocks_pre = encoder.extract_blocks(x, block_indices=last_idx, norm=False)
                    z = encoder.proj(blocks_post[-1][0])

                for li, (cls_tok, _) in zip(layer_indices, blocks_post, strict=True):
                    _scatter_checked(cls_bufs[li], seen.copy(), idx_np, cls_tok.float().cpu().numpy())
                pm_last = blocks_post[-1][1].float().mean(dim=1).cpu().numpy()
                pre_norms = blocks_pre[0][1].float().norm(dim=-1).cpu().numpy()
                post_norms = blocks_post[-1][1].float().norm(dim=-1).cpu().numpy()

                if pre_norm_buf is None:
                    n_patches = pre_norms.shape[1]
                    pre_norm_buf = np.full((n_rows, n_patches), np.nan, dtype=np.float32)
                    post_norm_buf = np.full((n_rows, n_patches), np.nan, dtype=np.float32)
                    if capture_patch500:
                        p500_buf = np.full((p500_n, n_patches, embed_dim), np.nan, dtype=np.float16)

                _scatter_checked(pm_buf, seen.copy(), idx_np, pm_last)
                _scatter_checked(z_buf, seen.copy(), idx_np, z.float().cpu().numpy())
                _scatter_checked(pre_norm_buf, seen.copy(), idx_np, pre_norms)
                _scatter_checked(post_norm_buf, seen, idx_np, post_norms)

                if capture_patch500 and p500_buf is not None:
                    mask500 = idx_np < p500_n
                    if bool(mask500.any()):
                        sub_idx = idx_np[mask500]
                        sub_patches = blocks_post[-1][1][mask500].float().cpu().numpy().astype(np.float16)
                        _scatter_checked(p500_buf, p500_seen, sub_idx, sub_patches)

            tensors: dict[str, torch.Tensor] = {}
            for li in layer_indices:
                tensors[f"{prefix}/cls_l{li + 1:02d}_post_ln"] = _finalize_checked(
                    cls_bufs[li], seen, f"{prefix}/cls_l{li + 1:02d}"
                )
            tensors[f"{prefix}/patch_mean_l{depth:02d}_post_ln"] = _finalize_checked(pm_buf, seen, f"{prefix}/pm")
            tensors[f"{prefix}/proj_z"] = _finalize_checked(z_buf, seen, f"{prefix}/proj_z")
            assert pre_norm_buf is not None and post_norm_buf is not None
            tensors[f"{prefix}/patch_norm_l{depth:02d}_pre_ln"] = _finalize_checked(pre_norm_buf, seen, f"{prefix}/pre_norm")
            tensors[f"{prefix}/patch_norm_l{depth:02d}_post_ln"] = _finalize_checked(post_norm_buf, seen, f"{prefix}/post_norm")

            p500_tensors: dict[str, torch.Tensor] = {}
            if capture_patch500 and p500_buf is not None:
                p500_tensors[f"{prefix}/row_indices"] = torch.arange(p500_n, dtype=torch.int32)
                p500_tensors[f"{prefix}/patches_l{depth:02d}_post_ln"] = _finalize_checked(
                    p500_buf, p500_seen, f"{prefix}/patch500"
                )
            return tensors, p500_tensors

        core_tensors: dict[str, torch.Tensor] = {}
        tr_t, _ = _run_split(train_indexed_loader, n_train, "train", capture_patch500=False)
        ev_t, p500_t = _run_split(eval_indexed_loader, n_eval, eval_split_key, capture_patch500=include_patch500)
        core_tensors.update(tr_t)
        core_tensors.update(ev_t)

        crop_tensors: dict[str, torch.Tensor] = {}
        if two_crop_indexed_loader is not None:
            seed_everything(crop_seed)
            crop_bufs = {li: np.full((n_train, 2, embed_dim), np.nan, dtype=np.float32) for li in last4_indices}
            seen_c = np.zeros(n_train, dtype=bool)
            for vs, _y, row_idx in two_crop_indexed_loader:
                idx_np = row_idx.numpy() if isinstance(row_idx, torch.Tensor) else np.asarray(row_idx)
                x1 = vs[:, 0].to(device=device, dtype=torch.float32)
                x2 = vs[:, 1].to(device=device, dtype=torch.float32)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    b1 = encoder.extract_blocks(x1, block_indices=last4_indices, norm=True)
                    b2 = encoder.extract_blocks(x2, block_indices=last4_indices, norm=True)
                for j, li in enumerate(last4_indices):
                    pair = np.stack([b1[j][0].float().cpu().numpy(), b2[j][0].float().cpu().numpy()], axis=1)
                    _scatter_checked(
                        crop_bufs[li], seen_c if j == len(last4_indices) - 1 else seen_c.copy(), idx_np, pair
                    )
            for li in last4_indices:
                crop_tensors[f"train/two_crop_cls_l{li + 1:02d}_post_ln"] = _finalize_checked(
                    crop_bufs[li], seen_c, f"crop_l{li + 1:02d}"
                )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn

    ordered_hashes = {
        "train": compute_ordered_samples_sha256(split_rows, split="train"),
        eval_split_key: compute_ordered_samples_sha256(split_rows, split=eval_split_key),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    header_meta = {
        "run_ref": run_ref,
        "extract_id": extract_id,
        "split_name": split_name,
        "checkpoint_sha256": checkpoint_sha256,
        "extract_code_commit": extract_commit,
    }

    files_sha: dict[str, str] = {}
    core_path = output_dir / "core.safetensors"
    save_file(core_tensors, str(core_path), metadata=header_meta)
    files_sha["core.safetensors"] = sha256_file(core_path)

    if crop_tensors:
        crops_path = output_dir / "crops.safetensors"
        save_file(crop_tensors, str(crops_path), metadata=header_meta)
        files_sha["crops.safetensors"] = sha256_file(crops_path)

    if p500_t:
        p500_path = output_dir / "patch500.safetensors"
        save_file(p500_t, str(p500_path), metadata=header_meta)
        files_sha["patch500.safetensors"] = sha256_file(p500_path)

    draft = {
        "extract_code_commit": extract_commit,
        "checkpoint_sha256": checkpoint_sha256,
        "precision": "fp32_notf32",
        "autocast": False,
        "crop_seed": int(crop_seed),
        "split": {"name": split_name},
        "ordered_samples_sha256": ordered_hashes,
        "files": files_sha,
    }
    _atomic_write_json(output_dir / "draft_extraction.json", draft)
    return draft


@torch.no_grad()
def extract_text_embeddings(
    encoder: Any,
    *,
    split_texts: dict[str, list[str]],
    tokenizer: Any | None,
    split_name: str,
    split_jsonl_gz: Path,
    run_ref: str,
    extract_id: str,
    checkpoint_sha256: str,
    output_dir: Path,
    device: torch.device,
    batch_size: int = 256,
    max_length: int = 128,
    layer_sweep_splits: tuple[str, ...] = ("split_a_test_canonical", "split_b_test_canonical"),
    shuffle_batches_for_test: bool = False,
    allow_dirty: bool = False,
    extract_commit_override: str | None = None,
) -> dict[str, Any]:
    """Extract canonical IEEE fp32 Text embeddings across all splits in ``split_texts``."""
    from benchmarks.text.train_and_eval import _simple_hash_tokenize

    extract_commit = extract_commit_override or _assert_clean_git(allow_dirty=allow_dirty)
    split_rows = load_split_jsonl_gz(split_jsonl_gz)

    expected_counts: dict[str, int] = {}
    for r in split_rows:
        sp = str(r["split"])
        expected_counts[sp] = expected_counts.get(sp, 0) + 1

    if set(split_texts.keys()) != set(expected_counts.keys()):
        raise ValueError(
            f"split_texts keys {sorted(split_texts)} do not match split_jsonl_gz splits {sorted(expected_counts)}"
        )
    for sp, texts in split_texts.items():
        if len(texts) != expected_counts[sp]:
            raise ValueError(f"Row count mismatch on split={sp!r}: texts={len(texts)} vs manifest={expected_counts[sp]}")

    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    try:
        encoder.to(device).eval()
        depth = int(encoder.depth)
        embed_dim = int(encoder.embed_dim)
        has_proj = getattr(encoder, "projector", None) is not None
        proj_dim = int(encoder.proj_dim)
        sweep_indices = (3, 7, 11) if depth >= 12 else tuple(range(depth))
        last_li = depth - 1

        core_tensors: dict[str, torch.Tensor] = {}
        rng = np.random.default_rng(0)

        for sp_key in sorted(split_texts.keys()):
            texts = split_texts[sp_key]
            n_rows = len(texts)
            want_sweep = sp_key in layer_sweep_splits
            layer_ids = sweep_indices if want_sweep else (last_li,)

            layer_bufs = {li: np.full((n_rows, embed_dim), np.nan, dtype=np.float32) for li in layer_ids}
            proj_buf = np.full((n_rows, proj_dim), np.nan, dtype=np.float32) if has_proj else None
            seen = np.zeros(n_rows, dtype=bool)

            order = np.arange(n_rows, dtype=np.int64)
            if shuffle_batches_for_test:
                rng.shuffle(order)

            for start in range(0, n_rows, batch_size):
                idx_np = order[start : start + batch_size]
                chunk = [texts[int(i)] for i in idx_np]
                if tokenizer is None:
                    input_ids, attn_mask = _simple_hash_tokenize(
                        chunk, vocab_size=encoder.cfg.vocab_size, max_length=max_length
                    )
                else:
                    tok = tokenizer(
                        chunk,
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors="pt",
                    )
                    input_ids, attn_mask = tok["input_ids"], tok["attention_mask"]
                input_ids = input_ids.to(device=device)
                attn_mask = attn_mask.to(device=device)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    pooled_layers = encoder.extract_layers(input_ids, attn_mask, layer_indices=layer_ids)
                    z = encoder.projector(pooled_layers[-1]) if has_proj else None

                for j, (li, emb_l) in enumerate(zip(layer_ids, pooled_layers, strict=True)):
                    mark_seen = (not has_proj) and (j == len(layer_ids) - 1)
                    _scatter_checked(
                        layer_bufs[li],
                        seen if mark_seen else seen.copy(),
                        idx_np,
                        emb_l.float().cpu().numpy(),
                    )
                if proj_buf is not None and z is not None:
                    _scatter_checked(proj_buf, seen, idx_np, z.float().cpu().numpy())

            for li in layer_ids:
                key_name = f"{sp_key}/cls_last" if li == last_li else f"{sp_key}/cls_l{li + 1:02d}"
                core_tensors[key_name] = _finalize_checked(layer_bufs[li], seen, key_name)
            if proj_buf is not None:
                core_tensors[f"{sp_key}/proj_z"] = _finalize_checked(proj_buf, seen, f"{sp_key}/proj_z")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn

    ordered_hashes = {
        sp_key: compute_ordered_samples_sha256(split_rows, split=sp_key)
        for sp_key in sorted(split_texts.keys())
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    header_meta = {
        "run_ref": run_ref,
        "extract_id": extract_id,
        "split_name": split_name,
        "checkpoint_sha256": checkpoint_sha256,
        "extract_code_commit": extract_commit,
    }
    core_path = output_dir / "core.safetensors"
    save_file(core_tensors, str(core_path), metadata=header_meta)
    files_sha = {"core.safetensors": sha256_file(core_path)}

    draft = {
        "extract_code_commit": extract_commit,
        "checkpoint_sha256": checkpoint_sha256,
        "precision": "fp32_notf32",
        "autocast": False,
        "split": {"name": split_name},
        "ordered_samples_sha256": ordered_hashes,
        "files": files_sha,
    }
    _atomic_write_json(output_dir / "draft_extraction.json", draft)
    return draft


def load_canonical_text_eval_splits(
    *, cache_dir: str | Path | None = None, offline: bool = False
) -> dict[str, list[str]]:
    """Load the 13 canonical text evaluation splits from pinned HF text-anchors."""
    manifest = load_manifest(MANIFEST_PATH)["text_datasets"]["frozen_anchors"]
    pa = ensure_hf_file(
        manifest["repo_id"],
        "ts_anchors_split_a.npz",
        repo_type="dataset",
        revision=manifest["revision"],
        expected_sha256=manifest["file_sha256"]["ts_anchors_split_a.npz"],
        cache_dir=cache_dir,
        offline=offline,
        require_sha256=True,
    )
    pb = ensure_hf_file(
        manifest["repo_id"],
        "ts_anchors_split_b.npz",
        repo_type="dataset",
        revision=manifest["revision"],
        expected_sha256=manifest["file_sha256"]["ts_anchors_split_b.npz"],
        cache_dir=cache_dir,
        offline=offline,
        require_sha256=True,
    )
    da = np.load(pa, allow_pickle=False)
    db = np.load(pb, allow_pickle=False)
    return {
        "split_a_fit": [str(x) for x in da["fit_texts"].tolist()],
        "split_a_val": [str(x) for x in da["val_texts"].tolist()],
        "split_a_test_canonical": [str(x) for x in da["test_texts"].tolist()],
        "split_a_test_seen": [str(x) for x in da["test_texts_seen"].tolist()],
        "split_a_test_unseen_lex": [str(x) for x in da["test_texts_unseen_lex"].tolist()],
        "split_a_cf_seen": [str(x) for x in da["test_cf_texts_seen"].tolist()],
        "split_a_cf_unseen_struct": [str(x) for x in da["test_cf_texts_unseen_struct"].tolist()],
        "split_b_fit": [str(x) for x in db["fit_texts"].tolist()],
        "split_b_val": [str(x) for x in db["val_texts"].tolist()],
        "split_b_test_canonical": [str(x) for x in db["test_texts"].tolist()],
        "split_b_test_seen": [str(x) for x in db["test_texts_seen"].tolist()],
        "split_b_test_unseen_struct": [str(x) for x in db["test_texts_unseen_struct"].tolist()],
        "split_b_cf": [str(x) for x in db["test_cf_texts"].tolist()],
    }


def _is_already_extracted(output_dir: Path, checkpoint_sha256: str) -> bool:
    draft_path = output_dir / "draft_extraction.json"
    if not draft_path.is_file():
        return False
    try:
        draft = json.loads(draft_path.read_text())
        if draft.get("checkpoint_sha256") != checkpoint_sha256:
            return False
        for fname in draft.get("files", {}):
            if not (output_dir / fname).is_file():
                return False
        return True
    except Exception:
        return False


def _run_vision_batch(args: argparse.Namespace) -> int:
    from torch.utils.data import DataLoader

    from benchmarks.vision.data import (
        RamCachedImageFolderDataset,
        VisionAugConfig,
        build_eval_transform,
        build_multicrop_transform,
    )
    from benchmarks.vision.model import load_encoder_safetensors

    items: list[dict[str, Any]] = json.loads(Path(args.batch_manifest).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_split_key = str(args.eval_split_key)
    split_jsonl = SPLITS_ROOT / f"{args.split_name}.jsonl.gz"

    train_dir = Path(args.dataset_root) / "train"
    eval_dir = Path(args.dataset_root) / eval_split_key
    img_size = int(args.img_size)
    tr_ds = RamCachedImageFolderDataset(
        train_dir, transform=build_eval_transform(img_size), preload_bytes=True, return_index=True
    )
    ev_ds = RamCachedImageFolderDataset(
        eval_dir, transform=build_eval_transform(img_size), preload_bytes=True, return_index=True
    )
    crop_cfg = VisionAugConfig(n_global=2, global_img_size=img_size)
    crop_ds = RamCachedImageFolderDataset(
        train_dir, transform=build_multicrop_transform(crop_cfg), preload_bytes=True, return_index=True
    )

    tr_loader = DataLoader(tr_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0)
    ev_loader = DataLoader(ev_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0)
    crop_loader = DataLoader(crop_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0)

    for i, item in enumerate(items, 1):
        ckpt_dir = Path(item["checkpoint_dir"])
        out_dir = Path(item["output_dir"])
        ckpt_sha = item.get("checkpoint_sha256") or sha256_file(ckpt_dir / "model.safetensors")
        if _is_already_extracted(out_dir, ckpt_sha):
            print(f"[{i}/{len(items)}] SKIP (already extracted): {item['run_ref']}", flush=True)
            continue
        print(f"[{i}/{len(items)}] Extracting Vision {item['run_ref']} -> {out_dir}", flush=True)
        enc = load_encoder_safetensors(ckpt_dir, device=device)
        extract_vision_embeddings(
            enc,
            train_indexed_loader=tr_loader,
            eval_indexed_loader=ev_loader,
            two_crop_indexed_loader=crop_loader,
            split_name=str(args.split_name),
            split_jsonl_gz=split_jsonl,
            run_ref=str(item["run_ref"]),
            extract_id=str(item.get("extract_id", args.extract_id)),
            checkpoint_sha256=ckpt_sha,
            output_dir=out_dir,
            device=device,
            eval_split_key=eval_split_key,
            crop_seed=int(args.crop_seed),
            include_patch500=not bool(args.no_patch500),
            allow_dirty=bool(args.allow_dirty),
            extract_commit_override=args.extract_commit,
        )
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"Completed Vision batch extraction ({len(items)} items).", flush=True)
    return 0


def _run_text_batch(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    from benchmarks.text.model import load_text_encoder_safetensors

    items: list[dict[str, Any]] = json.loads(Path(args.batch_manifest).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_jsonl = SPLITS_ROOT / f"{args.split_name}.jsonl.gz"
    split_texts = load_canonical_text_eval_splits(cache_dir=args.cache_dir, offline=bool(args.offline))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)

    for i, item in enumerate(items, 1):
        ckpt_dir = Path(item["checkpoint_dir"])
        out_dir = Path(item["output_dir"])
        ckpt_sha = item.get("checkpoint_sha256") or sha256_file(ckpt_dir / "model.safetensors")
        if _is_already_extracted(out_dir, ckpt_sha):
            print(f"[{i}/{len(items)}] SKIP (already extracted): {item['run_ref']}", flush=True)
            continue
        print(f"[{i}/{len(items)}] Extracting Text {item['run_ref']} -> {out_dir}", flush=True)
        enc = load_text_encoder_safetensors(ckpt_dir, device=device)
        extract_text_embeddings(
            enc,
            split_texts=split_texts,
            tokenizer=tokenizer,
            split_name=str(args.split_name),
            split_jsonl_gz=split_jsonl,
            run_ref=str(item["run_ref"]),
            extract_id=str(item.get("extract_id", args.extract_id)),
            checkpoint_sha256=ckpt_sha,
            output_dir=out_dir,
            device=device,
            batch_size=int(args.batch_size),
            max_length=int(args.max_length),
            allow_dirty=bool(args.allow_dirty),
            extract_commit_override=args.extract_commit,
        )
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"Completed Text batch extraction ({len(items)} items).", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.extract",
        description="Canonical IEEE fp32 batch embedding extractor for Vision and Text checkpoints.",
    )
    sub = parser.add_subparsers(dest="modality", required=True)

    pv = sub.add_parser("vision", help="Batch-extract Vision embeddings (core + crops + patch500).")
    pv.add_argument("--batch-manifest", type=Path, required=True)
    pv.add_argument("--dataset-root", type=Path, required=True)
    pv.add_argument("--split-name", type=str, required=True, help="e.g. imagenette-v2 or galaxy10-decals")
    pv.add_argument("--eval-split-key", type=str, default="val", help="'val' for ImageNette, 'test' for Galaxy10")
    pv.add_argument("--extract-id", type=str, default="fp32-v1")
    pv.add_argument("--img-size", type=int, default=128)
    pv.add_argument("--batch-size", type=int, default=256)
    pv.add_argument("--crop-seed", type=int, default=1729)
    pv.add_argument("--no-patch500", action="store_true")
    pv.add_argument("--allow-dirty", action="store_true")
    pv.add_argument("--extract-commit", type=str, default=None)

    pt = sub.add_parser("text", help="Batch-extract Text embeddings across canonical evaluation splits.")
    pt.add_argument("--batch-manifest", type=Path, required=True)
    pt.add_argument("--split-name", type=str, default="text-eval-v1")
    pt.add_argument("--extract-id", type=str, default="fp32-v1")
    pt.add_argument("--tokenizer-name", type=str, default="google-bert/bert-base-uncased")
    pt.add_argument("--batch-size", type=int, default=256)
    pt.add_argument("--max-length", type=int, default=128)
    pt.add_argument("--cache-dir", type=Path, default=None)
    pt.add_argument("--offline", action="store_true")
    pt.add_argument("--allow-dirty", action="store_true")
    pt.add_argument("--extract-commit", type=str, default=None)

    args = parser.parse_args(argv)
    if args.modality == "vision":
        return _run_vision_batch(args)
    if args.modality == "text":
        return _run_text_batch(args)
    raise AssertionError(f"Unhandled modality: {args.modality}")


if __name__ == "__main__":
    raise SystemExit(main())
