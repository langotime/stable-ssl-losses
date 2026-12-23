"""Zero-PyTorch CPU Embedding Bank loader for stable-ssl-losses.

Discovers experiment records directly from ``benchmarks/experiments/<exp>/<run>/``
(no global index file, no storage YAML), downloads pinned ``.safetensors`` files
anonymously via ``huggingface_hub``, verifies SHA-256 and decompressed split row
order, and reads requested tensors lazily via local ``safetensors`` mmap.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.common.artifacts import (
    compute_ordered_samples_sha256,
    ensure_hf_file,
    load_split_jsonl_gz,
    verify_sha256,
)

EXPERIMENTS_ROOT = Path(__file__).parent / "experiments"
SPLITS_ROOT = Path(__file__).parent / "splits"


def _is_retracted(record: dict[str, Any]) -> bool:
    return record.get("status") == "retracted" or bool(record.get("retracted"))


def list_runs(
    experiment: str | None = None,
    *,
    experiments_root: Path = EXPERIMENTS_ROOT,
    include_retracted: bool = False,
) -> list[str]:
    """Discover all ``<experiment>/<run>`` IDs directly from local Git JSON files."""
    if not experiments_root.is_dir():
        return []
    pattern = f"{experiment}/*/run.json" if experiment else "*/*/run.json"
    runs: list[str] = []
    for p in sorted(experiments_root.glob(pattern)):
        rec = json.loads(p.read_text())
        if not include_retracted and _is_retracted(rec):
            continue
        runs.append(f"{p.parent.parent.name}/{p.parent.name}")
    return runs


def list_extractions(
    run_ref: str | None = None,
    *,
    experiments_root: Path = EXPERIMENTS_ROOT,
    include_retracted: bool = False,
) -> list[str]:
    """Discover all ``<experiment>/<run>/<extract>`` IDs directly from local Git JSON files."""
    if not experiments_root.is_dir():
        return []
    if run_ref is not None:
        exp_id, run_id = run_ref.split("/", 1)
        run_dir = experiments_root / exp_id / run_id
        run_rec = json.loads((run_dir / "run.json").read_text())
        if not include_retracted and _is_retracted(run_rec):
            return []
        candidates = sorted(p for p in run_dir.glob("*.json") if p.name != "run.json")
    else:
        candidates = sorted(p for p in experiments_root.glob("*/*/*.json") if p.name != "run.json")

    out: list[str] = []
    for p in candidates:
        run_rec = json.loads((p.parent / "run.json").read_text())
        ext_rec = json.loads(p.read_text())
        if not include_retracted and (_is_retracted(run_rec) or _is_retracted(ext_rec)):
            continue
        out.append(f"{p.parent.parent.name}/{p.parent.name}/{p.stem}")
    return out


class EmbeddingHandle:
    """Lazy mmap handle to one verified extraction's tensors and canonical split metadata."""

    def __init__(
        self,
        *,
        ref: str,
        run: dict[str, Any],
        extraction: dict[str, Any],
        split_rows: list[dict[str, Any]],
        cache_dir: str | Path | None = None,
        offline: bool = False,
        local_files_override: dict[str, Path] | None = None,
    ) -> None:
        self.ref = ref
        self.run = run
        self.extraction = extraction
        self._split_rows = split_rows
        self._cache_dir = cache_dir
        self._offline = offline
        self._local_files_override = local_files_override or {}
        self._file_paths: dict[str, Path] = {}
        self._key_to_file: dict[str, str] | None = None

    @property
    def metrics(self) -> dict[str, Any]:
        return dict(self.extraction.get("metrics", {}))

    @property
    def split_name(self) -> str:
        return str(self.extraction["split"]["name"])

    @property
    def ordered_samples_sha256(self) -> dict[str, str]:
        return dict(self.extraction["ordered_samples_sha256"])

    def _resolve_file(self, filename: str) -> Path:
        if filename in self._file_paths:
            return self._file_paths[filename]
        files_map = self.extraction["files"]
        if filename not in files_map:
            raise KeyError(f"File {filename!r} not in extraction {self.ref}; available: {sorted(files_map)}")
        expected_sha = files_map[filename]

        if filename in self._local_files_override:
            path = Path(self._local_files_override[filename])
            verify_sha256(path, expected_sha, require_sha256=True)
        else:
            hf_path = f"{self.ref}/{filename}"
            if self.split_name == "synthetic-text":
                hf_path = self.extraction["bank_path"]
                if (
                    hf_path != f"runs/{self.ref.rsplit('/', 1)[0]}/core.safetensors"
                    or filename != "core.safetensors"
                ):
                    raise ValueError("Unexpected text bank path")
            path = ensure_hf_file(
                self.extraction["repo_id"],
                hf_path,
                repo_type="dataset",
                revision=self.extraction["hf_revision"],
                expected_sha256=expected_sha,
                cache_dir=self._cache_dir,
                offline=self._offline,
                require_sha256=True,
                anonymous=True,
            )
        self._file_paths[filename] = path
        return path

    def _ensure_key_index(self, *, include_optional: bool = False) -> dict[str, str]:
        from safetensors import safe_open

        if self._key_to_file is None:
            self._key_to_file = {}
        target_files = list(self.extraction["files"].keys())
        if not include_optional and "core.safetensors" in target_files:
            target_files = ["core.safetensors"]

        for fname in target_files:
            if any(v == fname for v in self._key_to_file.values()):
                continue
            path = self._resolve_file(fname)
            with safe_open(str(path), framework="numpy") as f:
                for k in f.keys():
                    self._key_to_file[k] = fname
        return self._key_to_file

    def keys(self, *, include_optional: bool = False) -> list[str]:
        """Return available tensor keys (by default from core.safetensors only)."""
        return sorted(self._ensure_key_index(include_optional=include_optional).keys())

    def __getitem__(self, key: str) -> np.ndarray:
        """Lazily load one NumPy tensor via safetensors mmap (never loads unrelated tensors)."""
        from safetensors import safe_open

        idx = self._ensure_key_index(include_optional=False)
        if key not in idx:
            idx = self._ensure_key_index(include_optional=True)
        if key not in idx:
            raise KeyError(f"Tensor {key!r} not found in {self.ref}; available: {sorted(idx)}")
        path = self._resolve_file(idx[key])
        with safe_open(str(path), framework="numpy") as f:
            return f.get_tensor(key)

    def split_rows(self, split: str) -> list[dict[str, Any]]:
        """Return canonical ordered metadata rows for one split (e.g. 'train', 'val', 'test')."""
        return [r for r in self._split_rows if r.get("split") == split]

    def y(self, split: str) -> np.ndarray:
        """Return canonical integer labels for one split."""
        return np.array([int(r["y"]) for r in self.split_rows(split)], dtype=np.int64)

    def ids(self, split: str) -> list[str]:
        """Return canonical POSIX sample IDs for one split."""
        return [str(r["id"]) for r in self.split_rows(split)]


@lru_cache(maxsize=2)
def _text_order(
    cache_dir: str | Path | None, offline: bool
) -> tuple[tuple[str, str], ...]:
    from benchmarks.text.dataset import fetch_dataset, load_dataset

    rows, _ = load_dataset(
        fetch_dataset(cache_dir=Path(cache_dir) if cache_dir else None, offline=offline)
    )
    return tuple((s, r["key"]) for s in ("fit", "val", "test") for r in rows[s])


def _load_one(
    ref: str,
    *,
    experiments_root: Path = EXPERIMENTS_ROOT,
    splits_root: Path = SPLITS_ROOT,
    cache_dir: str | Path | None = None,
    offline: bool = False,
    allow_retracted: bool = False,
    local_files_override: dict[str, Path] | None = None,
) -> EmbeddingHandle:
    parts = ref.strip("/").split("/")
    if len(parts) == 2:
        exp_id, run_id = parts
        exts = list_extractions(
            f"{exp_id}/{run_id}",
            experiments_root=experiments_root,
            include_retracted=allow_retracted,
        )
        if not exts:
            raise FileNotFoundError(
                f"No active extractions found for run {ref!r}. "
                "Check list_runs() or pass allow_retracted=True."
            )
        if len(exts) > 1:
            raise ValueError(
                f"Run {ref!r} has multiple extractions ({exts}); specify '<exp>/<run>/<extract>' explicitly."
            )
        full_ref = exts[0]
        _, _, extract_id = full_ref.split("/")
    elif len(parts) == 3:
        exp_id, run_id, extract_id = parts
        full_ref = f"{exp_id}/{run_id}/{extract_id}"
    else:
        raise ValueError(f"Expected '<exp>/<run>' or '<exp>/<run>/<extract>', got {ref!r}")

    run_dir = experiments_root / exp_id / run_id
    run_rec = json.loads((run_dir / "run.json").read_text())
    ext_rec = json.loads((run_dir / f"{extract_id}.json").read_text())

    if not allow_retracted and (_is_retracted(run_rec) or _is_retracted(ext_rec)):
        reason = ext_rec.get("retraction_reason") or run_rec.get("retraction_reason") or "retracted"
        raise ValueError(f"Refusing to load retracted record {full_ref!r}: {reason}")

    # Verify strict checkpoint hash binding
    run_ckpt_sha = run_rec["checkpoint"]["checkpoint_sha256"]
    if ext_rec["checkpoint_sha256"] != run_ckpt_sha:
        raise RuntimeError(
            f"Checkpoint SHA-256 mismatch for {full_ref}: extraction={ext_rec['checkpoint_sha256']} vs run={run_ckpt_sha}"
        )

    # Load canonical local split & verify decompressed ordered_samples_sha256
    split_name = ext_rec["split"]["name"]
    if split_name == "synthetic-text":
        from benchmarks.text.dataset import MANIFEST_SHA256

        if run_rec["base_manifest"] != MANIFEST_SHA256 or set(
            ext_rec["ordered_samples_sha256"]
        ) != {"fit", "val", "test"}:
            raise ValueError("Incomplete text split provenance")
        split_rows = [
            {"split": s, "id": key} for s, key in _text_order(cache_dir, offline)
        ]
    else:
        split_path = splits_root / f"{split_name}.jsonl.gz"
        if not split_path.is_file():
            raise FileNotFoundError(f"Split manifest not found: {split_path}")
        split_rows = load_split_jsonl_gz(split_path)
    for split_key, expected_digest in ext_rec["ordered_samples_sha256"].items():
        if split_key == "patch500":
            continue
        actual_digest = compute_ordered_samples_sha256(split_rows, split=split_key)
        if actual_digest != expected_digest:
            raise RuntimeError(
                f"Row-order SHA-256 mismatch for {full_ref} split={split_key!r}: "
                f"expected {expected_digest}, got {actual_digest}"
            )

    return EmbeddingHandle(
        ref=full_ref,
        run=run_rec,
        extraction=ext_rec,
        split_rows=split_rows,
        cache_dir=cache_dir,
        offline=offline,
        local_files_override=local_files_override,
    )


def load(
    *refs: str,
    experiments_root: Path = EXPERIMENTS_ROOT,
    splits_root: Path = SPLITS_ROOT,
    cache_dir: str | Path | None = None,
    offline: bool = False,
    allow_retracted: bool = False,
    local_files_overrides: dict[str, dict[str, Path]] | None = None,
) -> EmbeddingHandle | tuple[EmbeddingHandle, ...]:
    """Load one or more verified extractions; asserts identical split ordering across all args."""
    if not refs:
        raise ValueError("Provide at least one '<exp>/<run>' or '<exp>/<run>/<extract>' reference.")
    overrides = local_files_overrides or {}
    handles = [
        _load_one(
            r,
            experiments_root=experiments_root,
            splits_root=splits_root,
            cache_dir=cache_dir,
            offline=offline,
            allow_retracted=allow_retracted,
            local_files_override=overrides.get(r),
        )
        for r in refs
    ]
    if len(handles) == 1:
        return handles[0]

    # Fail-closed alignment check for multi-model comparisons (CKA, Procrustes, paired bootstrap)
    ref0 = handles[0]
    for h in handles[1:]:
        if h.split_name != ref0.split_name or h.ordered_samples_sha256 != ref0.ordered_samples_sha256:
            raise ValueError(
                f"Incompatible splits across loaded handles: {ref0.ref} ({ref0.split_name}) "
                f"vs {h.ref} ({h.split_name}). Refusing misaligned cross-model load."
            )
    return tuple(handles)
