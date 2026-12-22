"""Tabulate active CPU replays and compute conditional paired effects in percentage points."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from benchmarks import bank
from benchmarks.common.artifacts import sha256_file
from benchmarks.text.audit import MANIFEST, pools
from benchmarks.text.semantic import paired_interval, summarize


def strata(texts: dict, labels: dict, s: str) -> dict:
    """All masks index the same 1,024 queries. Exposure is a corpus property."""
    y = labels[s + "test"]
    freq = Counter(y)
    masks = {
        "singleton": np.array([freq[v] == 1 for v in y]),
        "repeated": np.array([freq[v] > 1 for v in y]),
    }
    for key, n in (("public", 20000), ("prefix", 19488)):
        vocab = set(texts["ssl"][: n * 6])
        known = labels["ssl"][:n]
        wording = np.array([t in vocab for t in texts[s + "test_seen"]])
        combo = np.isin(y, known)
        atom = y & ~np.bitwise_or.reduce(known) != 0
        for tag, mask in (
            ("seen", wording),
            ("unseen", ~wording),
            ("reworded", ~wording & combo),
            ("new_combo", ~combo & ~atom),
            ("new_atom", atom),
        ):
            masks[f"{key}_seen_view_{tag}"] = mask
    for part in ("fit", "val"):
        masks[part + "_canonical_text"] = np.isin(texts[s + "test"], texts[s + part])
        masks[part + "_unseen_text"] = ~masks[part + "_canonical_text"]
        masks[part + "_class"] = np.isin(y, labels[s + part])
    return masks


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _contrasts(names: list[str]) -> dict:
    pairs = {}
    for a in names:
        if "-sph-log-swd-" in a and not a.startswith("sph-"):
            pairs[a] = [(a, a.replace("-swd-", "-sigreg-"))]
        if "-bn-" in a and a.replace("-bn-", "-ln-") in names:
            pairs[a + " norm"] = [(a, a.replace("-bn-", "-ln-"))]
    for norm in ("bn", "ln"):
        suffix = f"-{norm}-b128-s42"
        for loss in ("shared-gauss", "sigreg-hist", "ccpr-exact-b1", "logdet-snr"):
            pairs[f"MMSE vs {loss} {norm}"] = [
                ("warm-mmse-lw" + suffix, "warm-" + loss + suffix)
            ]
        pairs[f"Angular vs Wristband {norm}"] = [
            ("warm-ang-mmd" + suffix, "warm-wristband" + suffix)
        ]
    for floor in ("inv-d", "inv-min-bd", "c0p01", "const-tan-bd", "inv-sqrt-bd"):
        pairs["floor vs " + floor] = [
            ("warm-ln-b32-exact-b1-s42", f"warm-ln-b32-{floor}-s42")
        ]
    for seed in (42, 43):
        pairs[f"scratch s{seed}"] = [
            v[0]
            for k, v in pairs.items()
            if "-sph-log-swd-" in k and k.endswith(f"s{seed}")
        ]
        if len(pairs[f"scratch s{seed}"]) != 9:
            raise ValueError("Missing scratch comparison")
    pairs["scratch mean"] = pairs["scratch s42"] + pairs["scratch s43"]
    return pairs


def report(root: Path) -> None:
    texts, _, labels = pools()
    masks = {s: strata(texts, labels, s) for s in "ab"}
    results, groups, vectors = {}, {}, {}
    table, subsets, bindings = [], [], []
    manifest_hash = sha256_file(MANIFEST)
    for ref in bank.list_extractions():
        if not ref.startswith("text-"):
            continue
        study, run, _ = ref.split("/")
        if run in results:
            raise ValueError("Non-unique run")
        core = bank.load(ref).extraction["files"]["core.safetensors"]
        bindings.append(
            dict(
                ref=ref,
                core=core,
                manifest=manifest_hash,
                scores=sha256_file(root / ref / "scores.json"),
                hits=sha256_file(root / ref / "hits.npz"),
            )
        )
        result = json.loads((root / ref / "scores.json").read_text())
        results[run] = result
        groups.setdefault(study, []).append(run)
        with np.load(root / ref / "hits.npz") as z:
            for task, metrics in result.items():
                for tag, row in metrics.items():
                    if tag.endswith(".budget"):
                        continue
                    table.append(
                        dict(study=study, run=run, task=task, metric=tag, **row)
                    )
                y = labels[task[0] + "test"]
                for tag in (
                    "v1",
                    "semantic",
                    "strict",
                    "instance",
                    "cosine",
                    "dedup42",
                ):
                    if tag + ".10" not in metrics:
                        continue
                    key = task + "." + tag + ".10"
                    a = z[key]
                    np.testing.assert_array_equal(
                        z[f"{task}.{tag}.queries"], np.arange(len(y))
                    )
                    check = summarize(a, z[key + ".chance"], y)
                    if any(metrics[tag + ".10"][k] != v for k, v in check.items()):
                        raise ValueError(f"Inconsistent replay {ref}/{key}")
                    vectors[run, task, tag] = a
                    if tag not in ("semantic", "v1", "strict"):
                        continue
                    chance = z[key + ".chance"]
                    for label, mask in masks[task[0]].items():
                        if mask.any():
                            subsets.append(
                                dict(
                                    run=run,
                                    task=task,
                                    metric=tag,
                                    subset=label,
                                    n=int(mask.sum()),
                                    classes=len(np.unique(y[mask])),
                                    **summarize(a[mask], chance[mask], y[mask]),
                                )
                            )
    compact = []
    for study, names in groups.items():
        for run in names:
            row = dict(study=study, run=run)
            for task, metrics in results[run].items():
                for k in (1, 10):
                    for tag, weight in (
                        ("v1", "micro"),
                        ("semantic", "micro"),
                        ("semantic", "macro"),
                        ("strict", "macro"),
                    ):
                        key = f"{tag}.{k}"
                        if key in metrics:
                            value = metrics[key][weight]
                            row[f"{task}_{tag}_{weight}_r{k}"] = f"{100 * value:.4f}"
            compact.append(row)
    _write(root / "replay.csv", compact)
    _write(root / "bindings.csv", bindings)
    _write(root / "scores.csv", table)
    _write(root / "strata.csv", subsets)
    effects = []
    for title, pairs in _contrasts(list(results)).items():
        for task in next(iter(results.values())):
            for tag in ("v1", "semantic", "strict"):
                if (pairs[0][0], task, tag) not in vectors:
                    continue
                diff = np.mean(
                    [
                        vectors[left, task, tag] - vectors[r, task, tag]
                        for left, r in pairs
                    ],
                    axis=0,
                )
                for macro in (False, True) if tag != "v1" else (False,):
                    point, lo, hi = paired_interval(
                        diff, labels[task[0] + "test"], macro=macro
                    )
                    effects.append(
                        dict(
                            contrast=title,
                            task=task,
                            metric=tag,
                            macro=macro,
                            pairs=len(pairs),
                            delta=100 * point,
                            low=100 * lo,
                            high=100 * hi,
                        )
                    )
    _write(root / "effects.csv", effects)
    ranks = []
    for study, names in groups.items():
        by_regime = {}
        for run in names:
            regime = (
                run.split("-sph-log")[0]
                if "scratch" in study
                else ("32" if "-b32-" in run else "128")
            )
            by_regime.setdefault(regime, []).append(run)
        by_regime["all"] = names
        for regime, runs in by_regime.items():
            if len(runs) < 3:
                continue
            for task in next(iter(results.values())):
                for tag in ("semantic", "strict", "dedup42", "cosine"):
                    if (runs[0], task, tag) not in vectors:
                        continue
                    base = [results[r][task]["v1.10"]["micro"] for r in runs]
                    new = [results[r][task][tag + ".10"]["macro"] for r in runs]
                    rho = (
                        spearmanr(base, new).statistic
                        if len(set(base)) > 1 and len(set(new)) > 1
                        else None
                    )
                    ranks.append(
                        dict(
                            study=study,
                            regime=regime,
                            task=task,
                            variant=tag,
                            n=len(runs),
                            rho=rho,
                        )
                    )
    _write(root / "ranks.csv", ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
