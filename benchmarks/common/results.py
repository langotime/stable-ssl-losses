"""Structured JSON result serialization and reference-range comparison."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def save_run_result(output_path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write a JSON result artifact."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, dest)
    return dest


def load_reference_json(reference_path: str | Path) -> dict[str, Any]:
    """Load a committed per-seed reference JSON from benchmarks/reference/."""
    path = Path(reference_path)
    if not path.is_file():
        raise FileNotFoundError(f"Reference file not found: {path}")
    return json.loads(path.read_text())


def compare_with_reference(
    observed: dict[str, float],
    reference_arm: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compare observed metrics beside archived seed ranges (descriptive, no hard gate)."""
    rows: list[dict[str, Any]] = []
    ref_metrics = reference_arm.get("metrics", {})
    for key, obs_val in observed.items():
        if key not in ref_metrics:
            continue
        entry = ref_metrics[key]
        if isinstance(entry, dict) and "seeds" in entry:
            seed_vals = [float(v) for v in entry["seeds"].values()]
            ref_min = min(seed_vals)
            ref_max = max(seed_vals)
            ref_mean = sum(seed_vals) / len(seed_vals)
        elif isinstance(entry, dict) and "mean" in entry:
            ref_mean = float(entry["mean"])
            ref_min = float(entry.get("min", ref_mean))
            ref_max = float(entry.get("max", ref_mean))
        else:
            ref_mean = ref_min = ref_max = float(entry)
        rows.append(
            {
                "metric": key,
                "observed": float(obs_val),
                "ref_mean": ref_mean,
                "ref_min": ref_min,
                "ref_max": ref_max,
                "delta_vs_ref_mean": float(obs_val) - ref_mean,
            }
        )
    return rows
