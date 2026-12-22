"""Text-eval-v2. Semantic hit probabilities conditional on a fixed gallery."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from benchmarks.text.evaluate import _l2_normalize


def similarities(
    query: np.ndarray, gallery: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Cosine and transductive CSLS-10. Either pool can be smaller than ten."""
    cos = _l2_normalize(query) @ _l2_normalize(gallery).T

    def density(x: np.ndarray) -> np.ndarray:
        k = min(10, x.shape[1])
        return np.partition(x, -k, axis=1)[:, -k:].mean(axis=1)

    return cos, 2 * cos - density(cos)[:, None] - density(cos.T)[None, :]


@lru_cache(maxsize=4096)
def _hit(n: int, m: int, k: int) -> float:
    if k <= 0:
        return 0.0
    if k > n - m:
        return 1.0
    return 1 - math.comb(n - m, k) / math.comb(n, k)


def hits(
    scores: np.ndarray, queries: np.ndarray, gallery: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-query probability of any hit under uniform boundary ties, plus random chance.

    Vectorized specialization of platonic-labeler's deduplicated_multi_positive_recall_at_k
    for integer equivalence classes. No merging by wording or embedding.
    """
    q, g = np.asarray(queries), np.asarray(gallery)
    if (
        q.ndim != 1
        or g.ndim != 1
        or q.dtype.kind not in "iu"
        or g.dtype.kind not in "iu"
        or not len(q)
        or k < 1
        or scores.shape != (len(q), len(g))
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "Expected finite rectangular scores, integer class IDs and positive k"
        )
    positive = q[:, None] == g
    counts = positive.sum(axis=1)
    if not counts.all():
        raise ValueError("Missing gallery positive")
    best = np.max(
        scores.astype(float, copy=False), axis=1, where=positive, initial=-np.inf
    )
    # A single subtraction avoids inconsistent boundary rounding across the two counts.
    delta = scores - best[:, None]
    slots = k - (delta > 0).sum(axis=1)
    tied = delta == 0
    ties = tied.sum(axis=1)
    good = (tied & positive).sum(axis=1)
    obs = np.array(
        [
            _hit(int(t), int(m), int(r))
            for t, m, r in zip(ties, good, slots, strict=True)
        ]
    )
    chance = np.array([_hit(len(g), int(m), k) for m in counts])
    return obs, chance


def summarize(
    values: np.ndarray, chance: np.ndarray, labels: np.ndarray
) -> dict[str, float | None]:
    """Micro and equal-class hit rates with matching baselines and normalized excess."""
    _, groups, n = np.unique(labels, return_inverse=True, return_counts=True)
    result = {}
    for key, weights in (("micro", None), ("macro", 1 / n[groups])):
        hit = float(np.average(values, weights=weights))
        base = float(np.average(chance, weights=weights))
        result[key] = hit
        result[key + "_chance"] = base
        result[key + "_corrected"] = (hit - base) / (1 - base) if base < 1 else None
    return result


def representatives(labels: np.ndarray, seed: int) -> np.ndarray:
    """First occurrence after seeded shuffling, one per semantic class."""
    order = np.random.default_rng(seed).permutation(len(labels))
    return np.sort(order[np.unique(labels[order], return_index=True)[1]])


def strict_indices(
    fit: np.ndarray, val: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Retrospective class purge, retaining every test row and giving val priority over fit."""
    return np.flatnonzero(~np.isin(fit, np.r_[val, test])), np.flatnonzero(
        ~np.isin(val, test)
    )


def paired_interval(
    diff: np.ndarray, labels: np.ndarray, *, macro: bool = False, draws: int = 3000
) -> tuple[float, float, float]:
    """Percentile bootstrap by class, conditional on model, fit and retrieval pools."""
    if len(diff) != len(labels) or not len(diff) or not np.isfinite(diff).all():
        raise ValueError("Expected paired finite observations")
    _, groups, n = np.unique(labels, return_inverse=True, return_counts=True)
    sums = np.bincount(groups, weights=diff)
    if macro:
        sums = sums / n
        n = np.ones_like(n)
    sampled = np.random.default_rng(2026).integers(len(n), size=(draws, len(n)))
    boot = sums[sampled].sum(1) / n[sampled].sum(1)
    return (float(sums.sum() / n.sum()), *map(float, np.quantile(boot, [0.025, 0.975])))
