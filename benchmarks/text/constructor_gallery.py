"""Fresh, independently worded 1-factor hard-competitor gallery reserved strictly for Stage 2+.

Completely disjoint clause banks from Dataset v2 and `gradient_gallery.py`.
256 balanced items across 8 blocks of 32; every row has 5 exact 1-factor foils
(one per axis: trend, wave, event, volatility, background).
"""

from __future__ import annotations

import hashlib
import json
from itertools import product
from random import Random
from typing import Any

_TRENDS = (("a", "b"), ("c", "d"), ("e", "f"), ("g", "h"))
_WAVES = (("sl", "sh"), ("wl", "wh"))
_EVENTS = (("p2", "q2"), ("r2", "s2"))
_VOLATILITY = ("1", "3")
_BACKGROUND = ("h", "r")

# Completely fresh phrasing banks (technical | plain, two independent clauses per register)
_CLAUSES: dict[str, tuple[str, str]] = {
    "a": (
        "a constant upward drift governs the trajectory|the series exhibits uniform linear ascent",
        "the baseline rises at an unchanging slope from left to right|the curve climbs straight and steadily across the whole span",
    ),
    "b": (
        "a constant downward drift governs the trajectory|the series exhibits uniform linear descent",
        "the baseline drops at an unchanging slope from left to right|the curve falls straight and steadily across the whole span",
    ),
    "c": (
        "convex polynomial curvature accelerates the upward path|second-order positive acceleration shapes the baseline",
        "the upward sweep bends steeper as time moves forward|the climb starts mild and accelerates continuously toward the finish",
    ),
    "d": (
        "concave polynomial curvature accelerates the downward path|second-order negative acceleration shapes the baseline",
        "the downward sweep bends steeper as time moves forward|the drop starts mild and accelerates continuously toward the finish",
    ),
    "e": (
        "an increasing S-shaped transition connects two plateaus|a monotonic logistic rise levels off at the upper bound",
        "the trajectory starts flat, rises smoothly through the middle, and plateaus higher|the level climbs across an S-bend before flattening out on top",
    ),
    "f": (
        "a decreasing S-shaped transition connects two plateaus|a monotonic logistic drop levels off at the lower bound",
        "the trajectory starts flat, drops smoothly through the middle, and plateaus lower|the level falls across a reversed S-bend before flattening out on bottom",
    ),
    "g": (
        "an inverted arch peaks mid-window before descending|positive initial drift reverses into negative terminal drift",
        "the path climbs to a broad hilltop and then heads downward|an early rise turns over into a steady decline",
    ),
    "h": (
        "an upright trough bottoms out mid-window before ascending|negative initial drift reverses into positive terminal drift",
        "the path dips into a broad valley and then climbs back upward|an early drop bottoms out and turns into a steady recovery",
    ),
    "sl": (
        "a long-wavelength harmonic ripple modulates the trace|slow sinusoidal cycles span the interval",
        "wide, gentle rolling waves stretch lazily across the plot|broad rounded hills and valleys repeat only a few times",
    ),
    "sh": (
        "a short-wavelength harmonic ripple modulates the trace|rapid sinusoidal cycles span the interval",
        "tight, quick rolling waves pack closely across the plot|compact rounded hills and valleys repeat rapidly throughout",
    ),
    "wl": (
        "a slow alternating rectangular oscillation appears|wide bi-level square pulses cycle infrequently",
        "long flat ledges alternate slowly between high and low tiers|broad stair-like blocks flip direction only a few times",
    ),
    "wh": (
        "a fast alternating rectangular oscillation appears|narrow bi-level square pulses cycle rapidly",
        "short flat ledges alternate rapidly between high and low tiers|narrow stair-like blocks flip direction many times in succession",
    ),
    "p2": (
        "an isolated upward impulse spikes in the central segment|a brief positive outlier punctuates the middle third",
        "one tall spire shoots sharply upward near the center and vanishes|a single narrow upward flash stands out right in the middle",
    ),
    "q2": (
        "an isolated downward impulse plunges in the central segment|a brief negative outlier punctuates the middle third",
        "one deep spike plunges sharply downward near the center and vanishes|a single narrow downward dip stands out right in the middle",
    ),
    "r2": (
        "an abrupt upward baseline shift persists from the midpoint onward|a permanent positive step discontinuity splits the center",
        "the entire level suddenly jumps higher near the middle and stays raised|around the center, the curve leaps onto a permanently higher shelf",
    ),
    "s2": (
        "an abrupt downward baseline shift persists from the midpoint onward|a permanent negative step discontinuity splits the center",
        "the entire level suddenly drops lower near the middle and stays depressed|around the center, the curve falls onto a permanently lower shelf",
    ),
    "1": (
        "local dispersion amplifies sharply during the opening third|an early episode of elevated variance disturbs the start",
        "the opening stretch jitters wildly before settling down|turbulent wobbles flare briefly near the beginning of the chart",
    ),
    "3": (
        "local dispersion amplifies sharply during the closing third|a late episode of elevated variance disturbs the end",
        "the closing stretch jitters wildly after staying calm earlier|turbulent wobbles flare briefly near the end of the chart",
    ),
    "noise_h": (
        "heavy independent Gaussian scatter permeates the full series|high-amplitude white normal fluctuations overlay every sample",
        "dense bell-curve static fuzzes the whole curve evenly|strong random fuzz surrounds the line from start to finish",
    ),
    "noise_r": (
        "integrated Brownian increments create a wandering stochastic base|cumulative random shocks drive persistent baseline drift",
        "wandering step-by-step random fluctuations accumulate over time|the background meanders unpredictably as random steps pile up",
    ),
}


def _render_caption(facts: tuple[str, ...], register: int, rng: Random) -> str:
    keys = (*facts[:-1], f"noise_{facts[-1]}")
    clauses = [rng.choice(_CLAUSES[k][register].split("|")) for k in keys]
    rng.shuffle(clauses)
    joins = ["; meanwhile, ", ", while "]
    rng.shuffle(joins)
    sentences: list[str] = []
    while clauses:
        first = clauses.pop()
        if clauses and rng.choice((False, True)):
            first += joins.pop() + clauses.pop()
        sentences.append(first[0].upper() + first[1:] + ".")
    return " ".join(sentences)


def fresh_stage2_gallery() -> list[dict[str, Any]]:
    """Return 256 balanced rows across 8 blocks with exact 1-factor foil indices."""
    rows: list[dict[str, Any]] = []
    for i, j, k in product(range(4), range(2), range(2)):
        if (i + j + k) % 2 != 0:
            continue
        block = len(rows) // 32
        rng_t = Random(f"stage2-fresh/{block}/tech")
        rng_p = Random(f"stage2-fresh/{block}/plain")
        for facts in product(_TRENDS[i], _WAVES[j], _EVENTS[k], _VOLATILITY, _BACKGROUND):
            rows.append(
                {
                    "block": block,
                    "facts": facts,
                    "technical": _render_caption(facts, 0, rng_t),
                    "plain": _render_caption(facts, 1, rng_p),
                    "foils": [len(rows) ^ (1 << bit) for bit in reversed(range(5))],
                }
            )
    return rows


def gallery_sha256() -> str:
    return hashlib.sha256(
        json.dumps(fresh_stage2_gallery(), sort_keys=True).encode("utf-8")
    ).hexdigest()
