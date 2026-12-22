"""CPU replay of the text bank, paired and semantic. See benchmarks/text/README.md."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from benchmarks import bank
from benchmarks.text.audit import clauses, normalized, pools
from benchmarks.text.evaluate import _l2_normalize, compute_csls_r10
from benchmarks.text.semantic import (
    hits,
    representatives,
    similarities,
    strict_indices,
    summarize,
)

ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
SEEDS = (42, 43, 44)


def _row(scores: np.ndarray, k: int) -> np.ndarray:
    ids = np.arange(len(scores))
    if k == 1:
        return (scores.argmax(1) == ids).astype(float)
    return (
        (np.argpartition(-scores, k - 1, axis=1)[:, :k] == ids[:, None])
        .any(1)
        .astype(float)
    )


def _matched(
    pool: np.ndarray, keep: np.ndarray, texts: list[str], seed: int
) -> np.ndarray:
    """Match whole classes by original size and mean length bin, including partial purges."""
    by_class = defaultdict(list)
    for i, c in enumerate(pool):
        by_class[c].append(i)
    retained = set(keep)
    strata = defaultdict(list)
    for rows in by_class.values():
        strata[len(rows), sum(len(texts[i]) for i in rows) // (50 * len(rows))].append(
            rows
        )
    rng = np.random.default_rng(seed)
    out = []
    for group in strata.values():
        counts = [len(retained.intersection(r)) for r in group]
        for rows, n in zip(group, rng.permutation(counts), strict=True):
            if n:
                out.extend(
                    rows if n == len(rows) else rng.choice(rows, n, replace=False)
                )
    return np.sort(np.array(out, dtype=int))


def _splits(t: list[list[str]], y: list[np.ndarray]) -> dict:
    f, v, z = y
    ix, iv = np.arange(len(f)), np.arange(len(v))
    sf, sv = strict_indices(f, v, z)

    def clean(j: int, others: list[int], fn) -> np.ndarray:
        banned = {fn(x) for i in others for x in t[i]}
        return np.array(
            [i for i, x in enumerate(t[j]) if fn(x) not in banned], dtype=int
        )

    # Purge cross-class collisions in actual wording as well as class repetition.
    out = {
        "full": (ix, iv),
        "val_text": (ix, clean(1, [2], str)),
        "fit_text": (clean(0, [2], str), iv),
        "clauses": (clean(0, [1, 2], clauses), clean(1, [2], clauses)),
        "val_class": (ix, sv),
        "fit_class": (np.flatnonzero(~np.isin(f, z)), iv),
    }
    for fn in (normalized, clauses):
        sf = np.intersect1d(sf, clean(0, [1, 2], fn))
        sv = np.intersect1d(sv, clean(1, [2], fn))
    out["strict"] = sf, sv
    for seed in SEEDS:
        out[f"matched{seed}"] = _matched(f, sf, t[0], seed), _matched(v, sv, t[1], seed)
    return out


def evaluate(
    query: list[np.ndarray],
    gallery: list[np.ndarray],
    labels: list[np.ndarray],
    texts: list[list[str]],
    *,
    pure: bool = False,
) -> tuple[dict, dict]:
    """Use aligned fit, validation, test arrays, or just test for cross-register retrieval."""
    if not all(
        len(x) == len(g) == len(y) == len(t)
        for x, g, y, t in zip(query, gallery, labels, texts, strict=True)
    ) or len(query) != (1 if pure else 3):
        raise ValueError("Expected aligned pools")
    y = labels[-1]
    ids = np.arange(len(y))
    rows, vecs = {}, {}

    def score(tag, s, gi=ids, qi=ids, mode="semantic"):
        for k in (1, 10):
            if mode == "historical":
                a, b = _row(s, k), np.full(len(y), k / len(y))
            else:
                cls = ids if mode == "instance" else y
                a, b = hits(s, cls[qi], cls[gi], k)
            name = f"{tag}.{k}"
            rows[name] = dict(n=len(qi), gallery=len(gi), **summarize(a, b, y[qi]))
            vecs[name] = a
            vecs[name + ".chance"] = b
        vecs[tag + ".queries"] = qi
        vecs[tag + ".gallery"] = gi

    if pure:
        q, g = query[0], gallery[0]
    else:
        xf, xv, xt = map(_l2_normalize, query)
        yf, yv, g = map(_l2_normalize, gallery)
        splits = _splits(texts, labels)

        def fit(fi, alpha):
            return Ridge(alpha=alpha, fit_intercept=True).fit(xf[fi], yf[fi])

        def select(tag, fi, vi, semantic=False, cosine=False):
            if not len(fi) or len(vi) < 10:
                raise ValueError("Insufficient retained pairs")
            vals = []
            for a in ALPHAS:
                pred = fit(fi, a).predict(xv[vi])
                if semantic:
                    lab = labels[1][vi]
                    matrix = similarities(pred, yv[vi])[0 if cosine else 1]
                    val = hits(matrix, lab, lab, 10)[0].mean()
                else:
                    val = compute_csls_r10(pred, yv[vi])["r_at_10"]
                vals.append(float(val))
            alpha = ALPHAS[np.argmax(vals)]
            rows[tag + ".budget"] = dict(
                alpha=alpha,
                validation=vals,
                fit=len(fi),
                val=len(vi),
                calibration=0,
                fit_classes=len(np.unique(labels[0][fi])),
                val_classes=len(np.unique(labels[1][vi])),
                fit_shared=int(np.isin(labels[0][fi], y).sum()),
                val_shared=int(np.isin(labels[1][vi], y).sum()),
                test=len(y),
            )
            return alpha

        fi, vi = splits["full"]
        alpha = select("full", fi, vi)
        q = fit(fi, alpha).predict(xt)
        sa = select("semantic_alpha", fi, vi, True)
        score("semantic_alpha", similarities(fit(fi, sa).predict(xt), g)[1])
        ca = select("cosine_alpha", fi, vi, True, True)
        score("cosine_alpha", similarities(fit(fi, ca).predict(xt), g)[0])
        for tag, (fi, vi) in splits.items():
            if tag == "full":
                continue
            chosen = select(tag, fi, vi)
            pred = fit(fi, chosen).predict(xt)
            score(tag, similarities(pred, g)[1])
            rows[tag + "_fixed.budget"] = {
                **rows[tag + ".budget"],
                "alpha": alpha,
                "validation": None,
                "selection": "full.budget",
            }
            frozen = pred if alpha == chosen else fit(fi, alpha).predict(xt)
            score(tag + "_fixed", similarities(frozen, g)[1])
            if tag == "strict":
                sa = select("strict_semantic", fi, vi, True)
                score("strict_semantic", similarities(fit(fi, sa).predict(xt), g)[1])
    cosine, csls = similarities(q, g)
    score("v1", csls, mode="historical")
    score("instance", csls, mode="instance")
    score("semantic", csls)
    score("cosine", cosine)
    for seed in SEEDS:
        pick = representatives(y, seed)
        # With fixed queries removing columns only changes CSLS by a row constant.
        score(f"dedup{seed}", similarities(q, g[pick])[1], pick)
        score(f"query{seed}", similarities(q[pick], g)[1], ids, pick)
        score(f"both{seed}", similarities(q[pick], g[pick])[1], pick, pick)
        random = np.random.default_rng(seed).permutation(len(y))
        for n in (len(pick), len(y) // 2):
            sub = np.sort(random[:n])
            score(f"gallery{n}_{seed}", csls[np.ix_(sub, sub)], sub, sub)
            score(f"sample{n}_{seed}", similarities(q[sub], g[sub])[1], sub, sub)
    return rows, vecs


def replay(
    ref: str, data: tuple, offline: bool = False, cache: Path | None = None
) -> tuple[dict, dict]:
    texts, anchors, labels = data
    h = bank.load(ref, offline=offline, cache_dir=cache)
    if h.split_name != "text-eval-v1":
        raise ValueError("Wrong bank split")
    rows, vecs = {}, {}

    def run(task, *args, **kwargs):
        r, v = evaluate(*args, **kwargs)
        rows[task] = r
        vecs.update({task + "." + k: a for k, a in v.items()})

    for s in "ab":

        def emb(name, letter=s):
            return h[f"split_{letter}_{name}/cls_last"]

        keys = [s + p for p in ("fit", "val", "test")]
        x = [emb(p) for p in ("fit", "val", "test_canonical")]
        g, y, t = ([pool[k] for k in keys] for pool in (anchors, labels, texts))
        run(s, x, g, y, t)
        run(s + "_reverse", g, x, y, t)
        run(
            s + "_pure",
            [emb("test_seen")],
            [emb("test_unseen_lex") if s == "a" else x[-1]],
            y[-1:],
            [texts[s + "test_seen"]],
            pure=True,
        )
        if s == "b":
            run(
                "b_struct",
                [emb("test_unseen_struct")],
                [x[-1]],
                y[-1:],
                [texts["btest_unseen_struct"]],
                pure=True,
            )
    return rows, vecs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--ref", help="One active bank extraction")
    parser.add_argument("--bank-cache", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    data = pools(args.offline)
    refs = [
        r
        for r in bank.list_extractions()
        if r.startswith("text-") and (not args.ref or r == args.ref)
    ]
    if not refs or not 0 <= args.shard < args.shards:
        parser.error("No active run or invalid shard")
    for ref in refs[args.shard :: args.shards]:
        out = args.out / ref
        out.mkdir(parents=True, exist_ok=True)
        rows, vecs = replay(ref, data, args.offline, args.bank_cache)
        np.savez_compressed(out / "hits.npz", **vecs)
        (out / "scores.json").write_text(json.dumps(rows, allow_nan=False))
        print(ref, flush=True)


if __name__ == "__main__":
    main()
