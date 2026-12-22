"""Canonical fp32 embedding extractor with row-order-by-construction and safetensors export.

Design invariants enforced mechanically:
  1. ``autocast=False`` and ``allow_tf32=False`` for canonical IEEE fp32 exports so small
     eigenvalues of ``C_w`` are never corrupted by bf16 rounding.
  2. Row order is correct BY CONSTRUCTION: DataLoader returns explicit ``row_idx``, outputs
     are scattered into ``NaN``-initialized arrays ``out[row_idx] = emb``, and zero NaNs /
     zero duplicate indices are asserted before saving.
  3. Zero ``BF16`` tensors in any ``.safetensors`` file (pure-NumPy safetensors compatibility).
  4. Separate ``crops.safetensors`` stores paired ``L9-L12`` ``fp32`` training crops so
     headline ``last4`` (1536x1536) ``C_w`` whitening is reproducible offline on CPU.
  5. Optional ``patch500.safetensors`` stores post-LN patch tokens only (``fp16`` safe;
     pre-LN residual norms stay ``fp32`` in ``core.safetensors``).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file

from benchmarks.common.artifacts import (
    compute_ordered_samples_sha256,
    load_split_jsonl_gz,
    sha256_file,
)
from benchmarks.common.runtime import seed_everything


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
            "(or pass allow_dirty=True for local smoke/dev runs)."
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
    return torch.from_numpy(np.ascontiguousarray(target))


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
) -> dict[str, Any]:
    """Extract canonical IEEE fp32 Vision embeddings into core + crops (+ optional patch500)."""
    extract_commit = _assert_clean_git(allow_dirty=allow_dirty)
    split_rows = load_split_jsonl_gz(split_jsonl_gz)
    n_train = sum(1 for r in split_rows if r.get("split") == "train")
    n_eval = sum(1 for r in split_rows if r.get("split") == eval_split_key)

    # Strictly disable TF32 & autocast for canonical fp32 extraction
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    try:
        encoder.to(device).eval()
        depth = int(encoder.depth)
        embed_dim = int(encoder.embed_dim)
        proj_dim = int(encoder.proj_dim)

        # Pick canonical layer indices (L3, L6, L9, L10, L11, L12 on 12L ViT; all layers on micro ViT)
        if depth >= 12:
            layer_indices = (2, 5, 8, 9, 10, 11)
            last4_indices = (8, 9, 10, 11)
        else:
            layer_indices = tuple(range(depth))
            last4_indices = tuple(range(max(0, depth - 4), depth))
        last_idx = (depth - 1,)

        def _run_split(loader: Any, n_rows: int, prefix: str, capture_patch500: bool = False) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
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

        # Paired L9-L12 fp32 training crops for exact last4 (1536x1536) C_w whitening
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
                    _scatter_checked(crop_bufs[li], seen_c if j == len(last4_indices) - 1 else seen_c.copy(), idx_np, pair)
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
    (output_dir / "draft_extraction.json").write_text(json.dumps(draft, indent=2) + "\n")
    return draft
