"""Audit the pinned text-eval-v1 pools and their text-eval-v2 class manifest."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from benchmarks.common.artifacts import ensure_hf_file, load_manifest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "splits/text-eval-v2.json.gz"


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def clauses(text: str) -> str:
    """Strip only generator framing. Leave prose order intact."""
    text = normalized(text)
    parts = re.split(
        r"^(?:(?:waveform summary|observed dynamical profile) — |(?:diagnostic reading|sequence report) :: )|^the (?:time series exhibits|server telemetry trace displays|industrial sensor recording shows|market price trajectory follows|atmospheric measurement stream captures|physiological monitoring trace:) ",
        text,
        maxsplit=1,
    )
    if len(parts) == 1:
        return text
    return "|".join(sorted(re.split(r"; | \| ", parts[1].removesuffix("."))))


def pools(offline: bool = False) -> tuple[dict, dict, dict]:
    import pyarrow.parquet as pq

    files = {}
    for m in load_manifest(ROOT / "manifests/artifacts.json")["text_datasets"].values():
        for f, h in m["file_sha256"].items():
            files[f] = ensure_hf_file(
                m["repo_id"],
                f,
                repo_type="dataset",
                revision=m["revision"],
                expected_sha256=h,
                require_sha256=True,
                offline=offline,
                anonymous=True,
            )
    with gzip.open(MANIFEST, "rt") as f:
        manifest = json.load(f)
    if manifest["version"] != "text-eval-v2":
        raise ValueError("Unexpected semantic contract")
    labels = {k: np.array(v, dtype=np.int64) for k, v in manifest["codes"].items()}
    corpus = pq.read_table(files["paraphrase_corpus.parquet"], columns=["views"])[
        "views"
    ].to_pylist()
    texts = {"ssl": [x for views in corpus for x in views]}
    anchors = {}
    if len(labels["ssl"]) != len(corpus) or any(len(v) != 6 for v in corpus):
        raise ValueError("Unexpected corpus dimensions")
    for s in "ab":
        with np.load(files[f"ts_anchors_split_{s}.npz"]) as z:
            for k in z:
                key = s + k.replace("test_cf", "cf").replace("_texts", "").replace(
                    "_anchors", ""
                )
                if k.endswith("_anchors"):
                    anchors[key] = z[k]
                else:
                    texts[key] = z[k].tolist()
                    labels[key] = labels[key.split("_")[0]]
    exported = pq.read_table(files["eval_splits.parquet"]).to_pylist()
    for s, canonical in (("a", "unseen_struct"), ("b", "unseen_llm")):
        rows = [r for r in exported if r["split"] == f"split_{s}_test"]
        for name, strings in texts.items():
            if name.startswith(s + "test"):
                register = name[6:] or canonical
                if strings != [r["text_" + register] for r in rows]:
                    raise ValueError(f"Inconsistent export for {name}")
    # Whole files are pinned above. Bind the semantic labels to each ordered pool too.
    for k, strings in texts.items():
        y = labels[k] if k != "ssl" else np.repeat(labels[k], 6)
        if len(y) != len(strings) or (k in anchors and len(anchors[k]) != len(strings)):
            raise ValueError(f"Misaligned rows for {k}")
        if fingerprint(strings, y) != manifest["bindings"][k]:
            raise ValueError(f"Class binding mismatch for {k}")
    return texts, anchors, labels


def fingerprint(texts: list[str], codes: np.ndarray) -> str:
    return hashlib.sha256(
        json.dumps([texts, codes.tolist()], ensure_ascii=False).encode()
    ).hexdigest()


def overlap(left: list, right: list, same: bool) -> dict:
    a, b = Counter(left), Counter(right)
    shared = {k for k in a.keys() & b.keys() if not same or a[k] > 1}
    return dict(
        shared=len(shared),
        left_rows=sum(a[k] for k in shared),
        right_rows=sum(b[k] for k in shared),
    )


def near_rows(texts: dict[str, list[str]]) -> dict:
    """Count query rows with a distinct token sequence one edit away in each pool."""

    def tokens(t):
        return tuple(re.findall(r"\w+", normalized(t)))

    pools_by_text = defaultdict(set)
    for pool, rows in texts.items():
        for t in rows:
            pools_by_text[tokens(t)].add(pool)
    lengths = defaultdict(list)
    for seq in pools_by_text:
        lengths[len(seq)].append(seq)
    near = defaultdict(set)

    def pair(a, b):
        near[a].update(pools_by_text[b])
        near[b].update(pools_by_text[a])

    for n, seqs in lengths.items():
        # One deletion or one substitution at the same position. Keep one length at a time.
        index = defaultdict(list)
        for seq in seqs:
            for i in range(n):
                short = seq[:i] + seq[i + 1 :]
                if short in pools_by_text:
                    pair(seq, short)
                group = index[i, short]
                for other in group:
                    pair(seq, other)
                group.append(seq)
    return {
        k: dict(Counter(b for x in rows for b in near.get(tokens(x), ())))
        for k, rows in texts.items()
    }


def audit(texts: dict, anchors: dict, labels: dict) -> dict:
    """All pairwise and within-pool duplicate counts. Same-pool excludes self."""
    output = {"one_token_edit": near_rows(texts)}
    for name, mapping in (
        ("exact", texts),
        ("normalized", {k: list(map(normalized, v)) for k, v in texts.items()}),
        ("clauses", {k: list(map(clauses, v)) for k, v in texts.items()}),
        ("semantic", labels),
        ("anchor", {k: [row.tobytes() for row in v] for k, v in anchors.items()}),
    ):
        output[name] = {}
        for a, b in combinations_with_replacement(sorted(mapping), 2):
            x, y = mapping[a], mapping[b]
            row = overlap(x, y, a == b)
            if a == b:
                counts = Counter(x)
                row.update(
                    n=len(x),
                    unique=len(counts),
                    maximum=max(counts.values()),
                )
                if name in ("exact", "anchor"):
                    row["shared_ranking_instance_bound"] = [
                        sum(min(k, n) for n in counts.values()) / len(x)
                        for k in (1, 10)
                    ]
            output[name][a + "/" + b] = row
    return output


if __name__ == "__main__":
    print(json.dumps(audit(*pools()), indent=2))
