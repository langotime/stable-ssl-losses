"""Offline reader for the pinned synthetic text benchmark release."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

MANIFEST_SHA256 = "dedd873ca06b3005c91b58fed6f9fc8703d29179f92d0d04cd124045e63e748c"
PUBLISHED_DATASET_VERSION = (
    "track-b-v2"  # Stored in pinned HF training/ssl.jsonl; do not rename
)
COUNTS = {"ssl": 20000, "fit": 2000, "val": 1024, "test": 1024}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def _coarse(facts: str) -> str:
    trend, wave, event, vol, background = facts.split()
    return " ".join(
        (
            "g" if trend == "h" else trend,
            "f" if wave.startswith("f") else wave,
            event,
            vol,
            background,
        )
    )


def check_exposure(rows: dict[str, list[dict[str, Any]]]) -> None:
    """Validate against both training sources, including collapsed directional aliases."""
    train = {k: {r["facts"] for r in rows[k]} for k in ("ssl", "fit")}
    if not train["fit"] <= train["ssl"] or len(train["fit"]) != len(rows["fit"]):
        raise ValueError("Invalid fit coverage")
    exposed = {_coarse(c) for c in train["ssl"]}
    seen = set()
    for split in ("val", "test"):
        blocks = Counter(r["block"] for r in rows[split])
        if (
            not blocks
            or set(blocks.values()) != {4}
            or set(blocks) != set(range(len(blocks)))
        ):
            raise ValueError("Broken evaluation blocks")
        for block in blocks:
            group = [r for r in rows[split] if r["block"] == block]
            margins = {}
            for scope in ("familiar", "novel"):
                part = [r["facts"].split() for r in group if r["scope"] == scope]
                if len(part) != 2:
                    raise ValueError("Expected two rows per scope")
                margins[scope] = [Counter(axis) for axis in zip(*part, strict=True)]
            if margins["familiar"] != margins["novel"]:
                raise ValueError("Unmatched factor marginals")
            for r in group:
                c = r["facts"]
                coarse = _coarse(c)
                if coarse in seen:
                    raise ValueError("Repeated evaluation class")
                seen.add(coarse)
                if (
                    c not in train["fit"]
                    if r["scope"] == "familiar"
                    else coarse in exposed
                ):
                    raise ValueError("Incorrect exposure")


def validate(
    rows: dict[str, list[dict[str, Any]]], arrays: dict[str, np.ndarray]
) -> None:
    keys = set()
    signals = set()
    texts = set()
    for split, n in COUNTS.items():
        if len(rows[split]) != n:
            raise ValueError("Split size mismatch")
        for i, r in enumerate(rows[split]):
            if (
                (r["row"], r["split"]) != (i, split)
                or r["key"] in keys
                or r["signal_hash"] in signals
            ):
                raise ValueError(
                    "Duplicate process, duplicate signal or incorrect row order"
                )
            keys.add(r["key"])
            signals.add(r["signal_hash"])
            if len(r["views"]) != (6 if split == "ssl" else 3):
                raise ValueError("Missing views")
            for text in r["views"]:
                normalized = re.sub("[^a-z0-9]", "", text.casefold())
                if not normalized or normalized in texts:
                    raise ValueError("Empty or repeated text")
                texts.add(normalized)
        if split == "ssl":
            continue
        for name, width in (("signal", 512), ("mantis", 512), ("fft", 256)):
            x = arrays[split + "_" + name]
            if (
                x.shape != (n, width)
                or x.dtype != np.float32
                or not np.isfinite(x).all()
            ):
                raise ValueError("Invalid feature matrix")
        for r, x in zip(rows[split], arrays[split + "_signal"], strict=True):
            if (
                hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()
                != r["signal_hash"]
            ):
                raise ValueError("Signal order mismatch")
    for name in ("mantis", "fft"):
        x = np.concatenate([arrays[k + "_" + name] for k in ("fit", "val", "test")])
        if len({r.tobytes() for r in x}) != len(x):
            raise ValueError("Duplicate anchor")
    check_exposure(rows)


def load_dataset(
    root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, np.ndarray]]:
    """Verify all bytes before decoding data. Never deserialize Python objects."""
    manifest = root / "manifest.json"
    if digest(manifest) != MANIFEST_SHA256:
        raise ValueError("Unexpected text dataset manifest")
    files = json.loads(manifest.read_text())["files"]
    for name in ("groups.jsonl", "anchors.npz", "audit.json", "training/ssl.jsonl"):
        if digest(root / name) != files[name]:
            raise ValueError(f"Text dataset checksum mismatch for {name}")
    rows: dict[str, list[dict[str, Any]]] = {s: [] for s in COUNTS}
    with (root / "groups.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            rows[r["split"]].append(r)
    with np.load(root / "anchors.npz", allow_pickle=False) as z:
        arrays = dict(z)
    with (root / "training/ssl.jsonl").open() as f:
        for line, r in zip(f, rows["ssl"], strict=True):
            if json.loads(line) != dict(
                dataset_version=PUBLISHED_DATASET_VERSION,
                split_role="train_views",
                id=r["row"],
                views=r["views"],
            ):
                raise ValueError("Training file disagrees with group manifest")
    validate(rows, arrays)
    return rows, arrays


def fetch_dataset(*, cache_dir: Path | None = None, offline: bool = False) -> Path:
    """Fetch the pinned public snapshot. Check the manifest before trusting file hashes."""
    from benchmarks.common.artifacts import ensure_hf_file

    ref = json.loads(
        (Path(__file__).parents[1] / "manifests/artifacts.json").read_text()
    )["text_datasets"]["synthetic_text"]
    if ref["manifest_sha256"] != MANIFEST_SHA256:
        raise ValueError("Inconsistent text dataset manifest pin")

    def fetch(name: str, sha: str) -> Path:
        return ensure_hf_file(
            ref["repo_id"],
            name,
            revision=ref["revision"],
            expected_sha256=sha,
            cache_dir=cache_dir,
            offline=offline,
            require_sha256=True,
        )

    manifest = fetch("manifest.json", MANIFEST_SHA256)
    files = json.loads(manifest.read_text())["files"]
    for name in ("groups.jsonl", "anchors.npz", "audit.json", "training/ssl.jsonl"):
        if fetch(name, files[name]) != manifest.parent / name:
            raise ValueError("Inconsistent base snapshot")
    return manifest.parent
