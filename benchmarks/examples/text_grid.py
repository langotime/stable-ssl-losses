"""Optional forward B regularization sensitivity on an existing v2 replay."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from benchmarks import bank
from benchmarks.common.artifacts import sha256_file
from benchmarks.examples.text_replay import ALPHAS, _splits
from benchmarks.text.audit import MANIFEST, pools
from benchmarks.text.evaluate import _l2_normalize, compute_csls_r10
from benchmarks.text.semantic import hits, paired_interval, similarities, summarize


def sensitivity(root: Path, cache: Path | None = None) -> list[dict]:
    """Append smaller penalties, retaining historical selection in a validation tie."""
    texts, anchors, labels = pools()
    keys = ["bfit", "bval", "btest"]
    y = [labels[k] for k in keys]
    splits = _splits([texts[k] for k in keys], y)
    yf, yv, yt = [_l2_normalize(anchors[k]) for k in keys]
    extra = (0.01, 0.001, 0.0001)
    rows = []
    with (root / "bindings.csv").open() as f:
        bindings = {r["ref"]: r for r in csv.DictReader(f)}
    refs = [r for r in bank.list_extractions() if r.startswith("text-")]
    if set(refs) != set(bindings):
        raise ValueError("Changed active bank")
    for ref in refs:
        h = bank.load(ref, cache_dir=cache)
        path = root / ref / "scores.json"
        binding = bindings[ref]
        if (
            sha256_file(path) != binding["scores"]
            or sha256_file(path.with_name("hits.npz")) != binding["hits"]
            or binding["manifest"] != sha256_file(MANIFEST)
            or h.extraction["files"]["core.safetensors"] != binding["core"]
        ):
            raise ValueError("Stale replay")
        original = json.loads(path.read_text())["b"]
        xf, xv, xt = [
            _l2_normalize(h[f"split_b_{name}/cls_last"])
            for name in ("fit", "val", "test_canonical")
        ]
        for part, tag in (("full", "semantic"), ("strict", "strict")):
            fi, vi = splits[part]
            base = original[part + ".budget"]
            if (base["fit"], base["val"]) != (len(fi), len(vi)):
                raise ValueError("Changed pair counts")
            grid = ALPHAS + extra
            results = []
            for a in grid:
                model = Ridge(alpha=a).fit(xf[fi], yf[fi])
                results.append(
                    compute_csls_r10(model.predict(xv[vi]), yv[vi])["r_at_10"]
                )
            if (
                results[: len(ALPHAS)] != base["validation"]
                or ALPHAS[np.argmax(base["validation"])] != base["alpha"]
            ):
                raise ValueError("Historical validation grid mismatch")
            alpha = grid[np.argmax(results)]
            with np.load(path.with_name("hits.npz")) as z:
                before = z[f"b.{tag}.10"]
            pred = Ridge(alpha=alpha).fit(xf[fi], yf[fi]).predict(xt)
            after, chance = hits(similarities(pred, yt)[1], y[-1], y[-1], 10)
            if alpha == base["alpha"]:
                np.testing.assert_array_equal(before, after)
            old = original[tag + ".10"]["macro"]
            new = summarize(after, chance, y[-1])["macro"]
            change = paired_interval(after - before, y[-1], macro=True)
            rows.append(
                dict(
                    ref=ref,
                    split=part,
                    alpha=base["alpha"],
                    expanded_alpha=alpha,
                    grid=grid,
                    validation=results,
                    macro_change_95=change,
                    macro=old,
                    expanded_macro=new,
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--bank-cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(sensitivity(args.root, args.bank_cache), indent=2))
