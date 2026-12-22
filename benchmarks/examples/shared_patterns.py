"""Audit content repetition within each fixed retrieval gallery."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from benchmarks.examples.shared_text import data, fetch, pattern


def audit(roots: list[Path]) -> None:
    train, pure, anchors = data()
    known = {pattern(row[0]) for row in train}
    assert not known.intersection(map(pattern, pure[0]))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "split",
            "regime",
            "seed",
            "arm",
            "pattern_in_train_pool",
            "queries",
            "hits_at_10",
        )
    )
    for split, (texts, vectors) in anchors.items():
        with np.load(
            fetch("frozen_anchors", f"ts_anchors_split_{split}.npz")
        ) as source:
            # Same selected indices as data(), recovered using the exact prompt and vector.
            lookup = {}
            for text, y, canonical in zip(
                source["test_texts"],
                source["test_anchors"],
                source["test_texts_seen"],
                strict=True,
            ):
                key = text, y.tobytes()
                parsed = pattern(canonical)
                assert lookup.setdefault(key, parsed) == parsed
            keys = [
                lookup[t, y.tobytes()]
                for t, y in zip(texts["test"], vectors["anchor_test"], strict=True)
            ]
            print(
                split,
                "common raw prompts",
                len(set(source["test_texts"]) & set(source["val_texts"])),
                "distinct test patterns",
                len(set(keys)),
                "in training",
                len(known.intersection(keys)),
                "direct fits with matching clause keys",
                len(set(keys).intersection(map(pattern, texts["fit"]))),
                file=sys.stderr,
            )
        seen = np.array([key in known for key in keys])
        for root in roots:
            for file in sorted(root.glob("*.json")):
                run = json.loads(file.read_text())
                hits = np.array(run["hits"][split])
                for label, mask in (("yes", seen), ("no", ~seen)):
                    writer.writerow(
                        (
                            split,
                            run["regime"],
                            run["seed"],
                            run["arm"],
                            label,
                            mask.sum(),
                            hits[mask].sum(),
                        )
                    )


if __name__ == "__main__":
    audit(list(map(Path, sys.argv[1:])))
