from itertools import permutations

import numpy as np
import pytest

from benchmarks.text.semantic import (
    hits,
    representatives,
    similarities,
    strict_indices,
    summarize,
)


def test_fractional_ties_against_enumeration():
    g = np.array([0, 0, 1, 2])
    for k in (1, 2, 3, 4, 5):
        obs, chance = hits(np.ones((1, 4)), np.array([0]), g, k)
        exact = np.mean([0 in row[:k] for row in permutations(g)])
        np.testing.assert_allclose([obs[0], chance[0]], exact)
    # Negative wins slot one, two positives among three ties at slot two.
    obs, _ = hits(np.array([[1.0, 1.0, 1.0, 2.0]]), np.array([0]), g, 2)
    assert obs[0] == pytest.approx(2 / 3)


def test_identical_queries_distinct_targets_and_ambiguous_gallery():
    s = np.array([[2.0, 1.0, 0.0]] * 3)
    ids = np.arange(3)
    assert hits(s, ids, ids, 1)[0].sum() == 1
    same = np.zeros(3, dtype=int)
    assert hits(s, same, same, 1)[0].sum() == 3
    # Two equal gallery embeddings with different labels remain separate.
    assert np.allclose(hits(s.T, ids, ids, 1)[0], 1 / 3)
    with pytest.raises(ValueError):
        hits(s, ids, same, 2)
    with pytest.raises(ValueError):
        hits(s * np.nan, ids, ids, 2)


def test_weighting_and_strict_purge():
    labels = np.array([0, 0, 1])
    out = summarize(np.array([1.0, 1.0, 0.0]), np.array([2 / 3, 2 / 3, 1 / 3]), labels)
    assert out["micro"] == pytest.approx(2 / 3)
    assert out["macro"] == out["macro_chance"] == 0.5
    assert out["macro_corrected"] == 0.0
    assert sorted(labels[representatives(labels, 42)]) == [0, 1]
    f, v = strict_indices(np.arange(5), np.array([1, 2, 3]), np.array([3, 4]))
    assert f.tolist() == [0] and v.tolist() == [0, 1]


def test_gallery_removal_only_shifts_csls_rows():
    rng = np.random.default_rng(5)
    q, g = rng.normal(size=(2, 18, 8))
    _, full = similarities(q, g)
    _, small = similarities(q, g[:12])
    assert np.allclose(np.diff(full[:, :12], axis=1), np.diff(small, axis=1))
    _, changed = similarities(q[:12], g)
    assert not np.allclose(np.diff(full[:12], axis=1), np.diff(changed, axis=1))


def test_normalize_and_purge_cross_class_aliases():
    from benchmarks.examples.text_replay import _splits
    from benchmarks.text.audit import clauses, near_rows

    a = "The time series exhibits high noise; a step."
    b = "The server telemetry trace displays a step; high noise."
    assert clauses(a) == clauses(b)
    assert clauses("At first — a drop.").startswith("at first")
    splits = _splits(
        [[a, "keep", "remove"], ["other", "remove"], [b]],
        [np.array([1, 2, 3]), np.array([4, 5]), np.array([6])],
    )
    f, v = splits["strict"]
    assert f.tolist() == [1] and v.tolist() == [0, 1]
    for seed in (42, 43, 44):
        assert list(map(len, splits[f"matched{seed}"])) == [1, 2]
    assert near_rows({"a": ["a rise", "a rise"], "b": ["a fall"]}) == {
        "a": {"b": 2},
        "b": {"a": 1},
    }


def test_paired_resampling_and_legacy_equivalence():
    from benchmarks.examples.text_replay import evaluate
    from benchmarks.text.evaluate import evaluate_crossmodal_r10
    from benchmarks.text.semantic import paired_interval

    rng = np.random.default_rng(101)
    x = [rng.normal(size=(n, 8)) for n in (40, 24, 24)]
    y = [v + rng.normal(size=v.shape) for v in x]
    keys = [np.arange(len(v)) + i * 100 for i, v in enumerate(x)]
    rows, vecs = evaluate(x, y, keys, [list(map(str, v)) for v in keys])
    legacy = evaluate_crossmodal_r10(
        text_fit=x[0],
        text_val=x[1],
        text_test=x[2],
        anchor_fit=y[0],
        anchor_val=y[1],
        anchor_test=y[2],
    )
    assert rows["full.budget"]["alpha"] == legacy["selected_alpha"]
    for k in (1, 10):
        assert rows[f"v1.{k}"]["micro"] == legacy[f"r_at_{k}"]
        assert rows[f"strict.{k}"]["micro"] == legacy[f"r_at_{k}"]
    assert paired_interval(vecs["semantic.10"] - vecs["v1.10"], keys[-1]) == (
        0.0,
        0.0,
        0.0,
    )
    assert (
        paired_interval(np.array([1.0, 1.0, 0.0]), np.array([1, 1, 2]), macro=True)[0]
        == 0.5
    )
