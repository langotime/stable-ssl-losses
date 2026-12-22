"""CPU controls on the same pools as text_replay. Random BERT requires the text group."""

from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from benchmarks.examples.text_replay import ALPHAS, _splits
from benchmarks.text.audit import pools
from benchmarks.text.evaluate import _l2_normalize, compute_csls_r10
from benchmarks.text.semantic import hits, similarities, summarize


def random_cls(texts: dict) -> dict:
    import torch
    from transformers import AutoTokenizer

    from benchmarks.text.model import TextJEPAEncoder, TextModelConfig

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(
        "google-bert/bert-base-uncased",
        revision="86b5e0934494bd15c9632b12f734a8a67f723594",
    )
    enc = TextJEPAEncoder(
        TextModelConfig(mode="scratch_small", has_projector=False)
    ).eval()
    result = {}
    with torch.inference_mode():
        for name, strings in texts.items():
            if name == "ssl" or "cf" in name:
                continue
            arrays = []
            for i in range(0, len(strings), 32):
                batch = tokenizer(
                    strings[i : i + 32],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                arrays.append(
                    enc.encode_backbone(
                        batch["input_ids"], batch["attention_mask"]
                    ).numpy()
                )
            result[name] = np.concatenate(arrays)
    return result


def controls(random: bool = False) -> dict:
    texts, anchors, labels = pools()
    random_features = random_cls(texts) if random else {}
    report = {}
    for split in "ab":
        fit, val, test = [split + p for p in ("fit", "val", "test")]
        seen = test + "_seen"
        target = "atest_unseen_lex" if split == "a" else test
        # Text-only controls learn vocabulary on SSL sources. No evaluation IDF.
        for method in (
            ["random"]
            if random
            else ["word", "char", "frame", "attributes29", "attributes"]
        ):

            def features(names, corpus, kind=method):
                if kind == "random":
                    return [random_features[n] for n in names]
                if kind.startswith("attributes"):
                    return [
                        (
                            (
                                labels[n][:, None]
                                >> np.arange(29 if kind == "attributes29" else 31)
                            )
                            & 1
                        ).astype(float)
                        for n in names
                    ]
                if kind == "frame":
                    # Constant within seen and prose; generator prefix parity elsewhere.
                    return [
                        np.eye(2)[
                            [
                                int(
                                    t.startswith(
                                        (
                                            "Sequence report ::",
                                            "Observed dynamical profile —",
                                        )
                                    )
                                )
                                for t in texts[n]
                            ]
                        ]
                        for n in names
                    ]
                vectorizer = TfidfVectorizer(
                    analyzer=kind,
                    ngram_range=(3, 4) if kind == "char" else (1, 1),
                    max_features=4096 if names[0].endswith("_seen") else 512,
                )
                vectorizer.fit(corpus)
                return [vectorizer.transform(texts[n]).toarray() for n in names]

            a, b = features([seen, target], texts["ssl"][: -512 * 6])
            xf, xv, xt = map(_l2_normalize, features([fit, val, test], texts[fit]))
            yf, yv, yt = map(_l2_normalize, [anchors[n] for n in (fit, val, test)])
            fi, vi = _splits(
                [texts[k] for k in (fit, val, test)],
                [labels[k] for k in (fit, val, test)],
            )["strict"]
            sx, sv, st = map(
                _l2_normalize, features([fit, val, test], [texts[fit][i] for i in fi])
            )
            clean = max(
                [Ridge(alpha=al).fit(sx[fi], yf[fi]) for al in ALPHAS],
                key=lambda r: compute_csls_r10(r.predict(sv[vi]), yv[vi])["r_at_10"],
            )
            models = [Ridge(alpha=al).fit(xf, yf) for al in ALPHAS]
            reg = max(
                models, key=lambda r: compute_csls_r10(r.predict(xv), yv)["r_at_10"]
            )
            for task, q, g in [
                ("pure", a, b),
                ("cross", reg.predict(xt), yt),
                ("strict", clean.predict(st), yt),
            ]:
                csls = similarities(q, g)[1]
                entry = {
                    "alpha": reg.alpha
                    if task == "cross"
                    else clean.alpha
                    if task == "strict"
                    else None
                }
                for k in (1, 10):
                    y = labels[test]
                    ids = np.arange(len(y))
                    entry[f"paired{k}"] = float(hits(csls, ids, ids, k)[0].mean())
                    entry[f"semantic{k}"] = summarize(*hits(csls, y, y, k), y)
                report[f"{split}.{method}.{task}"] = entry
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random", action="store_true")
    print(json.dumps(controls(parser.parse_args().random), indent=2))
