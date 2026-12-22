"""Order-invariant bag-of-tuples classical control for Aionoscope-FSM."""

from __future__ import annotations

import numpy as np

try:
    from aionoscope_fsm import NUM_ATTRS, NUM_ROLES, VOCAB_SIZE, EventEpisode
except ImportError as exc:
    raise ImportError(
        "aionoscope-fsm is required for the Events benchmark. "
        "Install with: pip install -e . --group events (or: uv sync --group events)"
    ) from exc


def extract_bag_of_tuples(episodes: list[EventEpisode]) -> np.ndarray:
    """Strictly permutation-invariant set statistics over complete (k, dt, a, r) tuples.

    Returns a 222-dim float32 feature matrix. Guaranteed exact 50.0% tie on
    ``order_unigram_matched`` and ``order_bigram_matched`` counterfactual suites.
    """
    n = len(episodes)
    d = VOCAB_SIZE + NUM_ROLES + VOCAB_SIZE * NUM_ROLES + VOCAB_SIZE + VOCAB_SIZE * NUM_ATTRS + 6
    out = np.zeros((n, d), dtype=np.float32)
    for i, ep in enumerate(episodes):
        k = ep.event_ids
        r = ep.roles
        dt = np.log1p(ep.dt_ms / 100.0)
        a = ep.attrs
        off = 0

        out[i, off : off + VOCAB_SIZE] = np.bincount(k, minlength=VOCAB_SIZE).astype(np.float32)
        off += VOCAB_SIZE

        out[i, off : off + NUM_ROLES] = np.bincount(r, minlength=NUM_ROLES).astype(np.float32)
        off += NUM_ROLES

        out[i, off : off + VOCAB_SIZE * NUM_ROLES] = np.bincount(
            k * NUM_ROLES + r, minlength=VOCAB_SIZE * NUM_ROLES
        ).astype(np.float32)
        off += VOCAB_SIZE * NUM_ROLES

        out[i, off : off + VOCAB_SIZE] = np.bincount(k, weights=dt, minlength=VOCAB_SIZE).astype(
            np.float32
        )
        off += VOCAB_SIZE

        for c in range(NUM_ATTRS):
            out[i, off : off + VOCAB_SIZE] = np.bincount(
                k, weights=a[:, c], minlength=VOCAB_SIZE
            ).astype(np.float32)
            off += VOCAB_SIZE

        out[i, off : off + 5] = np.quantile(dt, [0.1, 0.25, 0.5, 0.75, 0.9]).astype(np.float32)
        out[i, off + 5] = float(ep.length)
    return out
