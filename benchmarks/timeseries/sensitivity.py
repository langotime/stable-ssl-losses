"""Secondary UCR estimates excluding duplicates in the official SwedishLeaf split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.timeseries.paired import bootstrap, interval


def sensitivity(root: Path, summary: Path, output: Path) -> None:
    """Retain official probe fits, but drop exact repeats or omit the whole dataset."""
    spec = json.loads(Path(__file__).with_name("p0.json").read_text())
    task = "ucr_SwedishLeaf"
    result = {}
    for seed, d in json.loads(summary.read_text()).items():
        arms = {
            f"{loss}-{reg}": (f"{seed}-{loss}-{reg}", "L8")
            for loss in spec["losses"]
            for reg in ("synthetic", "real", "mixed")
        }
        arms.update(
            random=(f"random-{seed}", "L8"),
            raw=("classic", "raw"),
            catch22=("classic", "catch22"),
        )
        datasets = sorted(k for k in d if k.startswith("ucr_"))
        assert len(datasets) == 12
        arr = np.array([[d[t]["points"][k] for t in datasets] for k in arms])
        idx = datasets.index(task)
        clean = arr.copy()
        for i, (path, label) in enumerate(arms.values()):
            with np.load(root / path / (task + ".pred.npz")) as a:
                np.testing.assert_array_equal(a["rows"], np.arange(625))
                assert (
                    a[label][111] == a[label][219] and a["true"][111] == a["true"][219]
                )
                correct = a[label] == a["true"]
                assert np.isclose(correct.mean() * 100, arr[i, idx])
                # Fit rows 5 and 339 recur at 243 and 407. Test row 219 repeats 111.
                clean[i, idx] = (
                    100 * correct[~np.isin(a["rows"], [243, 407, 219])].mean()
                )
        result[seed] = {}
        for name, values in (
            ("official", arr),
            ("deduplicated", clean),
            ("omit_dataset", np.delete(arr, idx, axis=1)),
        ):
            b = bootstrap(values, "ucr", np.arange(values.shape[1]), 10000)
            scores = dict(zip(arms, b.T, strict=True))
            estimates = {k: interval(v) for k, v in scores.items()}
            if name == "official":
                for key, value in estimates.items():
                    np.testing.assert_allclose(value, d["ucr"]["estimates"][key])
            effects = {}
            for loss in spec["losses"]:
                for reg in ("real", "synthetic"):
                    effects[f"{loss}:mixed-minus-{reg}"] = (
                        scores[loss + "-mixed"] - scores[loss + "-" + reg]
                    )
                for ref in ("random", "raw", "catch22"):
                    effects[f"{loss}:mixed-minus-{ref}"] = (
                        scores[loss + "-mixed"] - scores[ref]
                    )
            effects["interaction"] = (
                effects["mmse_lw:mixed-minus-real"]
                - effects["angular_log_mmd:mixed-minus-real"]
            )
            result[seed][name] = dict(
                estimates=estimates,
                contrasts={k: interval(x) for k, x in effects.items()},
            )
    output.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "summary", "output"):
        p.add_argument(key, type=Path)
    sensitivity(**vars(p.parse_args()))
