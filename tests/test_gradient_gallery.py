"""Semantic, surface and split invariants for the controlled text gallery."""

import re
from collections import Counter
from itertools import combinations

import pytest

from benchmarks.text.gradient_gallery import _DEV, _HELDOUT, gallery


def test_factorial_blocks_and_reciprocal_one_factor_foils() -> None:
    with pytest.raises(ValueError):
        gallery("train")
    splits = [gallery(s) for s in ("dev", "heldout")]
    assert len({row["facts"] for rows in splits for row in rows}) == 512
    for split, rows in zip(("dev", "heldout"), splits, strict=True):
        assert rows == gallery(split)
        assert Counter(row["block"] for row in rows) == dict.fromkeys(range(8), 32)
        for i, row in enumerate(rows):
            assert len(row["foils"]) == len(row["facts"]) == 5
            assert "-" not in row["facts"]
            for factor, index in enumerate(row["foils"]):
                foil = rows[index]
                assert foil["block"] == row["block"]
                assert foil["foils"][factor] == i
                changed = [j for j in range(5) if row["facts"][j] != foil["facts"][j]]
                assert changed == [factor]
    for i, j in combinations(range(5), 2):
        dev, heldout = [
            Counter((r["facts"][i], r["facts"][j]) for r in rows) for rows in splits
        ]
        assert dev == heldout


def test_each_text_realizes_exactly_the_expected_five_clauses() -> None:
    seen = set()
    all_clauses = set()
    for split, bank in (("dev", _DEV), ("heldout", _HELDOUT)):
        for k, register in enumerate(("technical", "plain")):
            clauses = {
                clause.lower(): key
                for key, pair in bank.items()
                for clause in pair[k].split("|")
            }
            assert len(clauses) == 2 * len(bank)
            assert all_clauses.isdisjoint(clauses)
            all_clauses.update(clauses)
            orders = set()
            for row in gallery(split):
                text = row[register].lower()
                assert re.fullmatch(r"[a-z ,.-]+\.", text)
                tokens = tuple(re.findall("[a-z]+", text))
                assert tokens not in seen
                seen.add(tokens)
                matches = sorted(
                    (text.index(c), key) for c, key in clauses.items() if c in text
                )
                facts = row["facts"]
                expected = (*facts[:4], "noise_" + facts[4])
                assert sorted(k for _, k in matches) == sorted(expected)
                orders.add(tuple(expected.index(key) for _, key in matches))
            assert len(orders) > 1
