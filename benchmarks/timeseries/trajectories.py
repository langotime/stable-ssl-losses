"""Verify matched P0 training and summarize diagnostic trajectories without test labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def drawdown(history: list[dict], part: str) -> dict:
    """Worst drop in percentage points and recovery to that peak after the trough."""
    a = np.array([100 * h[part]["dev_nn"] for h in history])
    i = int(np.argmax(np.maximum.accumulate(a) - a))
    j = int(np.flatnonzero(a[: i + 1] == a[: i + 1].max())[-1])
    recovery = next(
        (row["step"] for row, v in zip(history[i:], a[i:], strict=True) if v >= a[j]),
        None,
    )
    return dict(
        peak=history[j]["step"],
        trough=history[i]["step"],
        drop=float(a[j] - a[i]),
        recovery_step=recovery,
        steps_from_trough=None if recovery is None else recovery - history[i]["step"],
    )


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root: Path, output: Path) -> None:
    """Fail on missing arms, different data, nonfinite trajectories or pairing failures."""
    preset = Path(__file__).with_name("p0.json")
    spec = json.loads(preset.read_text())
    expected = {
        f"{seed}-{loss}-{regime}" + suffix
        for seed in spec["seeds"]
        for loss, params in spec["losses"].items()
        for regime in ("mixed", "real", "synthetic")
        for suffix in (
            ["", "-all"] if "n_global" in params and regime == "mixed" else [""]
        )
    }
    assert (
        len(expected) == 72
        and {d.parent.name for d in root.glob("*/done.json")} == expected
    )
    env = json.loads((root / "env.json").read_text())
    assert env["mode"] == "train" and env["spec"] == sha(preset)
    streams, weights, reports = {}, {}, {}
    for name in sorted(expected):
        arm = root / name
        history = json.loads((arm / "completed.json").read_text())
        done = json.loads((arm / "done.json").read_text())
        cfg = done["config"]
        assert history["config"] == cfg and history["mode"] == "train"
        assert name == cfg["id"] and cfg["steps"] == 5000 and done["elapsed"] < 3600
        assert all(cfg[key] == env[key] for key in ("code", "spec", "data"))
        seed, reg = cfg["seed"], cfg["regime"]
        args = cfg["kwargs"]
        assert name == f"{seed}-{cfg['name']}-{reg}" + (
            "-all" if args.get("n_global") == 3 else ""
        )
        assert (
            cfg["counts"]
            == {"mixed": [80, 48, 128], "synthetic": [160, 96, 0], "real": [0, 0, 256]}[
                reg
            ]
        )
        assert set(done["extraction"]) == (
            {"5000"} if reg == "mixed" else {"2500", "5000"}
        )
        assert set(history["snapshots"]) == {"625", "2500", "5000"}
        assert weights.setdefault(seed, history["initial"]) == history["initial"]
        assert streams.setdefault((seed, reg), history["hashes"]) == history["hashes"]
        assert set(history["hashes"]) == {
            str(i) for i in [1, 30, 180, 625, *range(500, 5001, 500)]
        }
        tr, dev = history["train"], history["dev"]
        assert [h["step"] for h in tr] == list(range(1, 5001))
        assert [h["step"] for h in dev] == list(range(0, 5001, 100))
        json.dumps(history, allow_nan=False)
        seconds = sum(h["seconds"] for h in tr)
        grad = np.array([h["grad"] for h in tr])
        metrics = {
            k: [float(fn([s["metrics"][k] for s in tr])) for fn in (min, np.mean, max)]
            for k in tr[0]["metrics"]
        }
        reports[name] = dict(
            config=cfg,
            initial=history["initial"],
            hashes=history["hashes"],
            completed_sha256=sha(arm / "completed.json"),
            done_sha256=sha(arm / "done.json"),
            snapshots=history["snapshots"],
            elapsed=done["elapsed"],
            extraction=done["extraction"],
            train_seconds=seconds,
            examples_sec=len(tr) * 256 / seconds,
            peak_gb=history["peak_gb"],
            clipped=float(np.mean(grad > 1)),
            grad_p50_p95_max=np.quantile(grad, [0.5, 0.95, 1]).tolist(),
            metrics_min_mean_max=metrics,
            dev=dev,
            drawdown={k: drawdown(dev, k) for k in ("backbone", "projector")},
        )
    assert len(set(weights.values())) == 2 and len(streams) == 6
    assert len({tuple(sorted(h.items())) for h in streams.values()}) == 6
    output.write_text(json.dumps(dict(env=env, runs=reports), allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    audit(**vars(p.parse_args()))
