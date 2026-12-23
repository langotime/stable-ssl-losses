"""Torch-free replay of the complete synthetic text bank, with paired block inference."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from safetensors import safe_open

from benchmarks.common.runtime import compute_rankme_and_pr

from .dataset import MANIFEST_SHA256, digest
from .paired import evaluate, recall


def score(
    rows: dict,
    anchors: dict,
    bank: Mapping[str, np.ndarray],
    *,
    projector: int | None,
    width: int,
    sensitivity: bool = False,
) -> dict:
    """Use one candidate per group. No layer or query scope is selected on test."""
    fields = {"layer4": width, "layer8": width, "layer12": width}
    if projector is not None:
        fields["projection"] = projector
    expected = {
        f"{s}.{i}.{field}"
        for s in ("fit", "val", "test")
        for i in range(3)
        for field in fields
    }
    if set(bank.keys()) != expected:
        raise ValueError("Unexpected bank schema")
    for k in expected:
        split, _, field = k.split(".")
        array = bank[k]
        if (
            array.shape != (len(rows[split]), fields[field])
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise ValueError(k)
    captions = {
        tuple(r["views"][i] for r in rows[s]): f"{s}.{i}.layer12"
        for s in ("fit", "val", "test")
        for i in range(2)
    }
    if len(captions) != 6:
        raise ValueError("Duplicate view")
    result = evaluate(
        rows,
        anchors,
        lambda texts: bank[captions[tuple(texts)]],
        test=True,
        sensitivity=sensitivity,
    )
    scopes = [r["scope"] for r in rows["test"]]
    for field in fields:
        if field != "layer12":
            a = bank["test.0." + field]
            b = bank["test.1." + field]
            result[field] = {
                "geometry": compute_rankme_and_pr(a),
                "technical_to_plain": recall(a, b, scopes, details=True),
            }
    result["technical_to_concise"] = recall(
        bank["test.0.layer12"], bank["test.2.layer12"], scopes, details=True
    )
    return result


def score_local(
    folder: Path,
    rows: dict,
    anchors: dict,
    config: dict,
    revision: str,
    expected_name: str,
    extension: str | None,
    control: str | None = None,
) -> dict:
    record = json.loads((folder / "done.json").read_text())
    identity = record["identity"]
    if (
        identity[:3] != [revision, control, MANIFEST_SHA256]
        or identity[4] != config
        or identity[-1] != extension
        or record["name"] != expected_name
        or record["step"] != (0 if control else config["steps"])
        or record["config"] != config
        or record["control"] != control
    ):
        raise ValueError(f"Wrong provenance for {folder}")
    path = folder / "core.safetensors"
    if digest(path) != record["bank"]:
        raise ValueError("Checksum mismatch")
    with safe_open(str(path), framework="numpy") as f:
        data = {k: f.get_tensor(k) for k in f.keys()}
    return score(
        rows,
        anchors,
        data,
        projector=None if config["loss_name"] == "mlm_only" else config["proj_out_dim"],
        width=384 if config["model_mode"] == "scratch_small" else 768,
    )


def contrast(test: list[dict], a: np.ndarray, b: np.ndarray, *, seed: int = 42) -> dict:
    """Bootstrap the mean within-seed difference on the fixed gallery, in percentage points."""
    delta = np.atleast_2d(a) - np.atleast_2d(b)
    if (
        np.shape(a) != np.shape(b)
        or delta.shape[1] != len(test)
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Unmatched scores")
    blocks = np.array([r["block"] for r in test])
    scopes = np.array([r["scope"] for r in test])
    ids, counts = np.unique(blocks, return_counts=True)
    if not np.all(counts == 4):
        raise ValueError("Incomplete blocks")
    draw = np.random.default_rng(seed).integers(len(ids), size=(2000, len(ids)))
    out = {}
    for key in ("all", "familiar", "novel"):
        selected = np.ones(len(test), dtype=bool) if key == "all" else scopes == key
        if not np.array_equal(
            np.unique(blocks[selected], return_counts=True)[1],
            counts // (1 if key == "all" else 2),
        ):
            raise ValueError("Scope imbalance")
        by_block = (
            np.array([delta[:, selected & (blocks == i)].mean() for i in ids]) * 100
        )
        out[key] = {
            "pp": float(by_block.mean()),
            "ci95": np.quantile(by_block[draw].mean(1), [0.025, 0.975]).tolist(),
            "by_seed_pp": (delta[:, selected].mean(1) * 100).tolist(),
        }
    return out
