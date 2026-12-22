"""CPU replay of one private shared-text bundle under historical text-eval-v1."""

import argparse
import json
from collections import Counter
from pathlib import Path

from safetensors.numpy import load_file

from benchmarks.common.artifacts import (
    compute_ordered_samples_sha256,
    load_split_jsonl_gz,
    verify_sha256,
)
from benchmarks.common.runtime import compute_rankme_and_pr
from benchmarks.examples.cpu_analysis import (
    _crossmodal_ridge_r10,
    _csls_r10,
)


def replay(root: Path, *, diagnostic: bool = False) -> dict:
    manifest = json.loads((root / "draft_extraction.json").read_text())
    assert manifest["split"]["name"] == "text-eval-v1"
    assert manifest["precision"] == "fp32_notf32" and not manifest["autocast"]
    order = root / "text-eval-v1.jsonl.gz"
    rows = load_split_jsonl_gz(order)
    canonical = load_split_jsonl_gz(
        Path(__file__).resolve().parents[1] / "splits" / order.name
    )
    assert rows == canonical
    assert manifest["ordered_samples_sha256"] == {
        s: compute_ordered_samples_sha256(rows, split=s)
        for s in {r["split"] for r in rows}
    }
    counts = Counter(r["split"] for r in rows)
    checks = json.loads((root / "checksums.json").read_text())

    def read(name):
        verify_sha256(root / name, checks[name], require_sha256=True)
        return load_file(str(root / name))

    anchors = read("anchors.safetensors")
    if diagnostic:
        verify_sha256(
            root / "diagnostic_order.json",
            checks["diagnostic_order.json"],
            require_sha256=True,
        )
        order = json.loads((root / "diagnostic_order.json").read_text())
        h = {}
        for key, values in anchors.items():
            group = key.removesuffix("_anchors")
            anchors[key] = values[order[group]]
            h[
                "split_"
                + group
                + ("_canonical" if group.endswith("_test") else "")
                + "/cls_last"
            ] = read(group + ".safetensors")["cls_last"]
        h["split_a_test_seen/cls_last"] = read("pure_a.safetensors")["cls_last"]
        h["split_a_test_unseen_lex/cls_last"] = read("pure_b.safetensors")["cls_last"]
    else:
        assert checks["core.safetensors"] == manifest["files"]["core.safetensors"]
        assert checks["model.safetensors"] == manifest["checkpoint_sha256"]
        h = read("core.safetensors")
        for key, values in h.items():
            assert values.dtype.name == "float32"
            assert len(values) == counts[key.split("/")[0]]
    result = {}
    for split in ("a", "b"):
        result[split] = _crossmodal_ridge_r10(
            h[f"split_{split}_fit/cls_last"],
            anchors[split + "_fit_anchors"],
            h[f"split_{split}_val/cls_last"],
            anchors[split + "_val_anchors"],
            h[f"split_{split}_test_canonical/cls_last"],
            anchors[split + "_test_anchors"],
        )
    result["text"] = _csls_r10(
        h["split_a_test_seen/cls_last"], h["split_a_test_unseen_lex/cls_last"]
    )
    if diagnostic:
        return result
    for key in ("cls_last", "proj_z"):
        result[key] = compute_rankme_and_pr(h["split_a_test_canonical/" + key])[
            "rankme"
        ]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--diagnostic", action="store_true")
    print(json.dumps(replay(**vars(cli.parse_args())), allow_nan=False))
