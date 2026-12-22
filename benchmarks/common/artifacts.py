"""External artifact downloading, caching, revision pinning, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ArtifactSpec:
    """Pinned specification for an externally hosted dataset or checkpoint file."""

    name: str
    source: str  # "url" | "hf_dataset" | "hf_model"
    repo_or_url: str
    filename: str
    revision: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    license: str = ""


def get_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve user cache directory strictly outside the Git checkout."""
    if cache_dir is not None:
        base = Path(cache_dir).expanduser()
    elif os.environ.get("STABLE_SSL_CACHE_DIR"):
        base = Path(os.environ["STABLE_SSL_CACHE_DIR"]).expanduser()
    else:
        base = Path.home() / ".cache" / "stable-ssl-losses"
    base.mkdir(parents=True, exist_ok=True)
    return base


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA-256 digest of a file without loading it into memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected_sha256: str | None) -> str:
    """Verify file SHA-256 when expected digest is specified and non-placeholder."""
    actual = sha256_file(path)
    if expected_sha256 and not expected_sha256.startswith("PENDING"):
        if actual.lower() != expected_sha256.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}"
            )
    return actual


def ensure_url_file(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str | None = None,
    offline: bool = False,
) -> Path:
    """Download a file from URL into cache (or reuse cached copy) and verify SHA-256."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        verify_sha256(dest_path, expected_sha256)
        return dest_path
    if offline:
        raise FileNotFoundError(f"Offline mode enabled and cached file missing: {dest_path}")

    tmp = dest_path.with_suffix(dest_path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    verify_sha256(tmp, expected_sha256)
    os.replace(tmp, dest_path)
    return dest_path


def ensure_hf_file(
    repo_id: str,
    filename: str,
    *,
    repo_type: str = "dataset",
    revision: str,
    expected_sha256: str | None = None,
    cache_dir: str | Path | None = None,
    offline: bool = False,
    allow_unpinned: bool = False,
) -> Path:
    """Download a pinned file from Hugging Face Hub and verify its SHA-256 digest."""
    if not allow_unpinned and (not revision or revision in ("main", "master") or revision.startswith("PENDING")):
        raise ValueError(
            f"Refusing unpinned Hugging Face revision={revision!r} for {repo_id}/{filename}. "
            "Pin an exact commit SHA in benchmarks/manifests/ before running."
        )
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface-hub is required to fetch external artifacts. "
            "Install benchmark dependencies with: pip install -e 'benchmarks[all]'"
        ) from exc

    local_str = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type=repo_type,
        revision=revision,
        cache_dir=str(get_cache_dir(cache_dir) / "hf"),
        local_files_only=bool(offline),
    )
    path = Path(local_str)
    verify_sha256(path, expected_sha256)
    return path


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load a committed JSON artifact manifest from benchmarks/manifests/."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    return json.loads(path.read_text())
