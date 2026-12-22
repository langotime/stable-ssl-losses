"""Paired cluster bootstrap for the native LeJEPA matrix. No cross-task score."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def errors(data: dict, label: str) -> np.ndarray:
    return abs(data["true"] - data[label]).reshape(len(data[label]), -1).mean(1)


def reduce_groups(a: np.ndarray, ids: np.ndarray) -> np.ndarray:
    group = np.unique(ids, return_inverse=True)[1].ravel()
    return np.bincount(group, weights=a) / np.bincount(group)


def contribution(name: str, a: dict, label: str) -> np.ndarray:
    assert a[label].shape == a["true"].shape
    if name not in ("boom", "cauker", "history") and not name.startswith("ucr_"):
        assert len(np.unique(a["groups"])) == len(a["groups"])
    if name.startswith("ucr_"):
        return np.array([(a[label] == a["true"]).mean() * 100])
    if name.startswith("noise_") or name == "balanced":
        return 100.0 * (a[label] == a["true"])
    if name == "rare":
        y = a["true"]
        np.testing.assert_array_equal(np.unique(y), [0, 1])
        return np.stack(
            [
                ((y == i) & (a[label] == j)).astype(float)
                for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))
            ],
            1,
        )
    x = errors(a, label)
    return reduce_groups(x, a["groups"]) if name in ("boom", "history") else x


def bootstrap(
    x: np.ndarray, task: str, groups: np.ndarray, draws: int, seed: int = 41825
) -> np.ndarray:
    """Inputs have axes arm, row, optional confusion cell. Zero index is the point estimate."""
    rng = np.random.default_rng(seed)
    inv = (
        np.unique(groups, return_inverse=True)[1].ravel()
        if task == "cauker"
        else np.arange(x.shape[1])
    )
    n = inv.max() + 1
    weights = np.bincount(inv)
    vals = x.reshape(len(x), len(inv), -1)
    columns = vals.transpose(1, 0, 2).reshape(len(inv), -1)
    totals = np.zeros((n, columns.shape[1]))
    np.add.at(totals, inv, columns)
    estimates = [columns.mean(0, keepdims=True)]
    for begin in range(0, draws, 256):
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(256, draws - begin))
        estimates.append((w @ totals) / (w @ weights)[:, None])
    means = np.vstack(estimates).reshape(draws + 1, len(x), -1)
    if task == "rare":
        tn, fp, fn, tp = means.transpose(2, 0, 1)
        return 100 * (
            tn / np.maximum(2 * tn + fp + fn, 1e-30)
            + tp / np.maximum(2 * tp + fp + fn, 1e-30)
        )
    return means[:, :, 0]


def interval(x: np.ndarray) -> list[float]:
    return [float(x[0]), *np.quantile(x[1:], [0.025, 0.975]).tolist()]


def compare(root: Path, out: Path, draws: int = 10000) -> None:
    spec = json.loads(Path(__file__).with_name("p0.json").read_text())
    losses = spec["losses"]
    summary = {}
    for seed in spec["seeds"]:
        arms = {
            f"{loss}-{reg}": root / f"{seed}-{loss}-{reg}"
            for loss in losses
            for reg in ("mixed", "real", "synthetic")
        }
        arms.update(
            {
                f"{loss}-all": root / f"{seed}-{loss}-mixed-all"
                for loss, params in losses.items()
                if "n_global" in params
            }
        )
        arms.update(
            {
                f"{loss}-{reg}-half": root / f"{seed}-{loss}-{reg}-2500"
                for loss in losses
                for reg in ("real", "synthetic")
            }
        )
        arms["random"] = root / f"random-{seed}"
        scores = {
            key: json.loads((path / "scores.json").read_text())
            for key, path in arms.items()
        }
        sources = set()
        for key, path in arms.items():
            expected = (
                0 if key == "random" else (2500 if key.endswith("-half") else 5000)
            )
            source = scores[key]["source"]
            assert source["step"] == expected
            manifest = json.loads((path / "identity.json").read_text())
            assert (
                manifest["checkpoint"] == source["checkpoint"]
                and manifest["seed"] == seed
            )
            if expected == 2500:
                full = json.loads(
                    (arms[key.removesuffix("-half")] / "identity.json").read_text()
                )
                assert manifest["final"] == full["final"]
            if expected:
                loss = manifest["name"]
                assert key.startswith(loss + "-")
                reg = (
                    "mixed"
                    if key.endswith("-all")
                    else key.removeprefix(loss + "-").removesuffix("-half")
                )
                sources.add((manifest["code"], manifest["spec"], *manifest["data"]))
                assert (
                    manifest["spec"]
                    == hashlib.sha256(
                        Path(__file__).with_name("p0.json").read_bytes()
                    ).hexdigest()
                )
                assert all(
                    manifest["kwargs"][k] == val
                    for k, val in losses[loss].items()
                    if k != "n_global"
                )
                assert manifest["name"] == loss and manifest["regime"] == reg
                assert manifest["kwargs"].get("n_global") == (
                    3 if key.endswith("-all") else losses[loss].get("n_global")
                )
        assert len(sources) == 1
        control = json.loads((arms["random"] / "identity.json").read_text())
        assert (control["spec"], *control["data"]) == next(iter(sources))[1:]
        classic = root / "classic"
        c = json.loads((classic / "scores.json").read_text())
        assert (
            all(
                v["data"] == c["data"]
                and v["final"]
                and v["replay_sha"] == c["replay_sha"]
                for v in scores.values()
            )
            and c["final"]
        )
        tasks = sorted(c["scores"])
        results = {}
        ucr = []
        clean_ids, clean_scores = {}, {}
        for task in tasks + ["ucr"]:
            if task != "ucr":
                with np.load(classic / f"{task}.pred.npz") as inputs:
                    data = dict(inputs)
                if task == "balanced":
                    clean_ids = {k: data[k] for k in ("rows", "groups", "true")}
                if task.startswith("noise_"):
                    assert clean_ids
                    for k in clean_ids:
                        np.testing.assert_array_equal(data[k], clean_ids[k])
                groups = data["groups"]
                vals = {}
                for key, path in arms.items():
                    with np.load(path / f"{task}.pred.npz") as pred:
                        for field in ("rows", "true", "groups"):
                            np.testing.assert_array_equal(pred[field], data[field])
                        vals[key] = contribution(task, pred, "L8")
                        if "L0" in pred:
                            vals[key + "-L0"] = contribution(task, pred, "L0")
                        if "selected" in pred:
                            vals[key + "-selected"] = contribution(
                                task, pred, "selected"
                            )
                for label in (
                    "shape",
                    "raw",
                    "fft",
                    "location",
                    "catch22",
                    "persistence",
                    "context_mean",
                ):
                    if label in data:
                        vals[label] = contribution(task, data, label)
                if task.startswith("ucr_"):
                    ucr.append(vals)
                    results[task] = {
                        "points": {k: float(v[0]) for k, v in vals.items()}
                    }
                    continue
            else:
                assert len(ucr) == 12
                vals = {k: np.concatenate([v[k] for v in ucr]) for k in ucr[0]}
                groups = np.arange(len(ucr))
            draws_by_arm = bootstrap(np.stack(list(vals.values())), task, groups, draws)
            v = dict(zip(vals, draws_by_arm.T, strict=False))
            entry = {
                "estimates": {key: interval(x) for key, x in v.items()},
                "contrasts": {},
            }
            effects = entry["contrasts"]
            if task == "balanced":
                clean_scores = v
            if task.startswith("noise_"):
                # bootstrap reuses the same RNG seed and group order on both inputs.
                for k in v:
                    effects[k + ":noise-minus-clean"] = interval(v[k] - clean_scores[k])
            for loss in losses:
                mixed = v[loss + "-mixed"]
                if loss + "-all" in v:
                    effects[f"{loss}:all-minus-native"] = interval(
                        v[loss + "-all"] - mixed
                    )
                for reg in ("real", "synthetic"):
                    for suffix in ("", "-half"):
                        ref = loss + "-" + reg + suffix
                        effects[f"{loss}:mixed-minus-{reg}{suffix}"] = interval(
                            mixed - v[ref]
                        )
                for reg in ("real", "synthetic", "mixed"):
                    key = loss + "-" + reg
                    for ref in (
                        "random",
                        "random-L0",
                        key + "-L0",
                        "shape",
                        "raw",
                        "location",
                        "fft",
                        "catch22",
                        "persistence",
                        "context_mean",
                    ):
                        if ref in v:
                            effects[f"{key}:minus-{ref}"] = interval(v[key] - v[ref])
                    if key + "-selected" in v:
                        effects[key + ":selected-minus-fixed"] = interval(
                            v[key + "-selected"] - v[key]
                        )
            for left, right in itertools.combinations(losses, 2):
                for regime in ("real", "synthetic", "mixed"):
                    effects[f"{left}-vs-{right}:{regime}"] = interval(
                        v[left + "-" + regime] - v[right + "-" + regime]
                    )
                for reg in ("real", "synthetic"):
                    a, b = [v[k + "-mixed"] - v[k + "-" + reg] for k in (left, right)]
                    effects[f"{left}-vs-{right}:mixed-minus-{reg}"] = interval(a - b)
            results[task] = entry
            print(seed, task, flush=True)
        summary[seed] = results
    out.write_text(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    compare(**vars(p.parse_args()))
