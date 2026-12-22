"""Collect the canonical scores and align train-only rank probes with gradient traces."""

import argparse
import csv
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np

from benchmarks.common.artifacts import sha256_file, verify_sha256
from benchmarks.examples.shared_report import ARMS


def summarize(root: Path, dest: Path) -> None:
    expected = {
        (regime, seed, arm)
        for regime in ("ln", "bn", "scratch")
        for seed in (42, 43)
        for arm in ARMS
    } | {("ln", 42, "all_ep"), ("ln", 42, "all_swd")}
    scores, dynamics = [], []
    orders = set()
    split = Path(__file__).resolve().parents[1] / "splits/text-eval-v1.jsonl.gz"
    canonical = sha256_file(split)
    for file in sorted(root.rglob("v1.json")):
        bundle = file.parent
        hashes = json.loads((bundle / "checksums.json").read_text())

        def read(name, bundle=bundle, hashes=hashes):
            verify_sha256(bundle / name, hashes[name], require_sha256=True)
            return json.loads((bundle / name).read_text())

        r = read("diagnostics.json")
        cfg = read("config.json")["metadata"]
        m = read("draft_extraction.json")
        v = read("v1.json")
        orders.add(
            (
                cfg["train_order_sha256"],
                hashes["anchors.safetensors"],
                hashes["diagnostic_order.json"],
                json.dumps(m["ordered_samples_sha256"], sort_keys=True),
            )
        )
        assert (
            len(m["ordered_samples_sha256"]) == 13
            and m["split"]["name"] == "text-eval-v1"
        )
        assert m["precision"] == "fp32_notf32" and not m["autocast"]
        assert hashes[split.name] == canonical
        for name in (
            split.name,
            "anchors.safetensors",
            "diagnostic_order.json",
            "core.safetensors",
            "model.safetensors",
        ):
            if name != "model.safetensors" or (bundle / name).exists():
                verify_sha256(bundle / name, hashes[name], require_sha256=True)
        assert m["checkpoint_sha256"] == hashes["model.safetensors"]
        assert m["files"]["core.safetensors"] == hashes["core.safetensors"]
        assert cfg["commit"] == m["extract_code_commit"]
        ids = {k: r[k] for k in ("regime", "seed", "arm")}
        expected.remove(tuple(ids.values()))
        assert all(cfg[k] == r[k] for k in (*ids, "steps", "batch", "train_rows"))
        assert r["batch"] == (32 if r["regime"] == "scratch" else 128)
        assert r["train_rows"] == 11041
        assert r["steps"] == (
            0 if r["arm"] == "zero" else 1500 if r["regime"] == "scratch" else 1000
        )
        assert np.isfinite(list(v.values())).all()
        assert all(
            0 <= v[k] <= 1 and (v[k] * 1024).is_integer() for k in ("a", "b", "text")
        )
        scores.append(
            dict(
                **ids,
                steps=r["steps"],
                **{k + "_pct": v[k] * 100 for k in ("a", "b", "text")},
                backbone_rank=round(v["cls_last"], 5),
                projector_rank=round(v["proj_z"], 5),
                median_ms=round(r.get("median_ms", 0), 3) or None,
                peak_mib=round(r.get("peak_bytes", 0) / 2**20, 1) or None,
                checkpoint_sha256=m["checkpoint_sha256"],
                core_sha256=hashes["core.safetensors"],
            )
        )
        assert [u["step"] for u in r["train_rank"]] == list(
            range(0, r["steps"] + 1, 100)
        )
        h = r.get("history", [])
        assert len(h) == r["steps"]
        for t in r["train_rank"]:
            i = t["step"]
            block = h[i - 100 : i] if i else []
            row = dict(
                **ids,
                step=i,
                backbone_rank=round(t["backbone"], 5),
                projector_rank=round(t["projector"], 5),
            )
            for key in ("q", "length", "used_q", "gg", "gl", "ll", "dc", "dz", "dh"):
                if not block or key not in block[0]:
                    row[key] = None
                    continue
                value = np.mean([x[key] for x in block])
                if key == "dc" and r["arm"] in ("all_ep", "all_swd"):
                    value *= sqrt(comb(cfg["n_views"], 2))
                row[key] = float(f"{value:.7g}")
            dynamics.append(row)
    assert not expected and len(orders) == 1
    dest.mkdir(exist_ok=True, parents=True)
    for key, rows in (("v1", scores), ("dynamics", dynamics)):
        with (dest / f"{key}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(
                sorted(
                    rows,
                    key=lambda x: (x["regime"], x["seed"], x["arm"], x.get("step", 0)),
                )
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    summarize(**vars(cli.parse_args()))
