"""Controlled, text-only paraphrases for evaluating frozen representations.

Each semantic key follows dataset-v2.md. No signals or corpus files are read.
Each entry gives two independent clause choices per register, technical then
plain. The splits use distinct clause banks but can share individual words.
"""

from itertools import product
from random import Random

_TRENDS = (("a", "b"), ("c", "d"), ("e", "f"), ("g", "h"))
_WAVES = (("sl", "sh"), ("wl", "wh"))
_EVENTS = (("p2", "q2"), ("r2", "s2"))
_VOLATILITY = ("1", "3")
_BACKGROUND = ("h", "r")

_DEV = {
    "a": (
        "the trend is linear with positive slope|a linear increase spans the record",
        "the baseline climbs at a steady pace|the underlying line goes straight uphill",
    ),
    "b": (
        "the trend is linear with negative slope|a linear decrease spans the record",
        "the baseline sinks at a steady pace|the underlying line goes straight downhill",
    ),
    "c": (
        "the trend shows quadratic growth|the baseline rises quadratically",
        "the climb gets steeper like a parabola|the upward curve gains speed at a steady rate",
    ),
    "d": (
        "the trend shows an accelerating quadratic decline|the baseline falls quadratically",
        "the descent gets steeper like a parabola|the downward curve gains speed at a steady rate",
    ),
    "e": (
        "the trend follows a rising sigmoid|a sigmoid models the baseline increase",
        "the climb traces a stretched S shape|the line rises gently then quickly before flattening out",
    ),
    "f": (
        "the trend follows a falling sigmoid|a sigmoid models the baseline decrease",
        "the descent traces a reversed S shape|the line falls gently then quickly before flattening out",
    ),
    "g": (
        "the trend reverses from growth to decline|a rising baseline turns downward",
        "the main line climbs and then sinks|the overall path goes uphill before heading down",
    ),
    "h": (
        "the trend reverses from decline to growth|a falling baseline turns upward",
        "the main line sinks and then climbs|the overall path goes downhill before heading up",
    ),
    "sl": (
        "a low-frequency sinusoid is present|the sinusoidal component has a long period",
        "smooth waves roll by slowly|the rounded waves have widely spaced crests",
    ),
    "sh": (
        "a high-frequency sinusoid is present|the sinusoidal component has a short period",
        "smooth waves roll by quickly|the rounded waves have closely spaced crests",
    ),
    "wl": (
        "a low-frequency square wave is present|the square wave has a long period",
        "the line switches slowly between two flat levels|the repeating square pulses are spaced far apart",
    ),
    "wh": (
        "a high-frequency square wave is present|the square wave has a short period",
        "the line switches rapidly between two flat levels|the repeating square pulses are packed close together",
    ),
    "p2": (
        "a positive spike occurs in the middle third|the central section contains a brief upward impulse",
        "a sharp peak sticks up near the middle|the line jumps up and snaps back near its midpoint",
    ),
    "q2": (
        "a negative spike occurs in the middle third|the central section contains a brief downward impulse",
        "a sharp notch points down near the middle|the line drops and snaps back near its midpoint",
    ),
    "r2": (
        "a positive step occurs in the middle third|the central section contains an upward level shift",
        "a sudden jump near the middle leaves the line higher|the baseline steps up for good near its midpoint",
    ),
    "s2": (
        "a negative step occurs in the middle third|the central section contains a downward level shift",
        "a sudden drop near the middle leaves the line lower|the baseline steps down for good near its midpoint",
    ),
    "1": (
        "volatility surges briefly in the first third|an early burst increases local variance",
        "the line gets extra shaky for a moment near the start|an early patch looks much more jittery",
    ),
    "3": (
        "volatility surges briefly in the last third|a late burst increases local variance",
        "the line gets extra shaky for a moment near the end|a late patch looks much more jittery",
    ),
    "noise_h": (
        "the background contains strong Gaussian noise|substantial Gaussian noise affects the entire record",
        "large random errors follow a bell curve throughout|a thick cloud of bell-shaped noise covers the whole line",
    ),
    "noise_r": (
        "the stochastic component follows a random walk|a random walk contributes to the background",
        "random changes keep adding up as the line wanders|each random nudge carries over to the next point",
    ),
}

_HELDOUT = {
    "a": (
        "the secular slope stays constant and positive|a rising straight line describes the long-term trend",
        "the underlying level rises by equal amounts in equal times|the broad outline is a straight ramp up",
    ),
    "b": (
        "the secular slope stays constant and negative|a falling straight line describes the long-term trend",
        "the underlying level drops by equal amounts in equal times|the broad outline is a straight ramp down",
    ),
    "c": (
        "the baseline grows with the square of time|the dominant curve is an ascending parabolic arc",
        "the rise speeds up evenly from start to finish|the main path bends upward like the rising side of a parabola",
    ),
    "d": (
        "the baseline declines with the square of time|the dominant curve is a descending parabolic arc",
        "the fall speeds up evenly from start to finish|the main path bends downward like the falling side of a parabola",
    ),
    "e": (
        "the baseline makes an increasing logistic transition|the rising trend saturates after a smooth inflection",
        "a slow rise gathers pace and settles onto a higher shelf|the main path sweeps upwards in an S curve",
    ),
    "f": (
        "the baseline makes a decreasing logistic transition|the falling trend saturates after a smooth inflection",
        "a slow fall gathers pace and settles onto a lower shelf|the main path sweeps downwards in an S curve",
    ),
    "g": (
        "the long-term slope switches from positive to negative|the baseline reaches a maximum before receding",
        "the broad outline rises to a crest and falls away|an uphill stretch gives way to a downhill one",
    ),
    "h": (
        "the long-term slope switches from negative to positive|the baseline reaches a minimum before recovering",
        "the broad outline falls to a low point and rises again|a downhill stretch gives way to an uphill one",
    ),
    "sl": (
        "the sine term completes few cycles|a slow harmonic oscillation runs through the series",
        "a few smooth swells pass across the chart|the trace undulates in long gentle waves",
    ),
    "sh": (
        "the sine term completes many cycles|a fast harmonic oscillation runs through the series",
        "many smooth swells pass across the chart|the trace undulates in short rapid waves",
    ),
    "wl": (
        "the rectangular waveform repeats infrequently|the square oscillation completes few cycles",
        "broad flat tops alternate with long flat bottoms|a blocky pattern repeats just a few times",
    ),
    "wh": (
        "the rectangular waveform repeats frequently|the square oscillation completes many cycles",
        "narrow flat tops alternate with short flat bottoms|a blocky pattern repeats many times",
    ),
    "p2": (
        "a transient positive excursion punctuates the midsection|a narrow peak appears around the midpoint",
        "a needle pokes above the trace midway through|a short sharp leap around the center quickly fades",
    ),
    "q2": (
        "a transient negative excursion punctuates the midsection|a narrow trough appears around the midpoint",
        "a needle pokes below the trace midway through|a short sharp plunge around the center quickly fades",
    ),
    "r2": (
        "a sustained upward discontinuity marks the midsection|the offset increases abruptly around the midpoint",
        "the trace moves up a notch midway through and keeps that gain|a lasting jump to a higher level comes around the center",
    ),
    "s2": (
        "a sustained downward discontinuity marks the midsection|the offset decreases abruptly around the midpoint",
        "the trace moves down a notch midway through and keeps that loss|a lasting drop to a lower level comes around the center",
    ),
    "1": (
        "a temporary variance increase marks the opening third|the initial segment exhibits a short volatility flare",
        "a brief spell of wild swings comes soon after the beginning|the chart has a rougher stretch near its left edge",
    ),
    "3": (
        "a temporary variance increase marks the closing third|the final segment exhibits a short volatility flare",
        "a brief spell of wild swings comes just before the finish|the chart has a rougher stretch near its right edge",
    ),
    "noise_h": (
        "the pervasive noise is intense and normally distributed|a large normal error term adds scatter across the series",
        "even the usual jitter is strong and follows a bell curve|the scattered points form a broad bell-shaped spread throughout",
    ),
    "noise_r": (
        "the noise accumulates independent random increments|the background evolves as a cumulative sum of independent shocks",
        "the trace drifts as each chance step builds on the last|random pushes leave a lasting mark and pile up over time",
    ),
}


def _describe(facts: tuple[str, ...], split: str, register: int, rng: Random) -> str:
    phrases = _DEV if split == "dev" else _HELDOUT
    keys = (*facts[:-1], f"noise_{facts[-1]}")
    clauses = [rng.choice(phrases[key][register].split("|")) for key in keys]
    rng.shuffle(clauses)
    joins = (
        [", and ", ". On top of that, "]
        if split == "dev"
        else [". We also see that ", ". In addition, "]
    )
    rng.shuffle(joins)
    sentences = []
    while clauses:
        clause = clauses.pop()
        if clauses and rng.choice((False, True)):
            clause += joins.pop() + clauses.pop()
        sentences.append(clause[0].upper() + clause[1:] + ".")
    return " ".join(sentences)


def gallery(split: str) -> list[dict]:
    """Return 256 fresh rows with absolute within-gallery foil indices, in factor order."""
    if split not in ("dev", "heldout"):
        raise ValueError("split must be 'dev' or 'heldout'")
    rows = []
    for i, j, k in product(range(4), range(2), range(2)):
        # Hold out joint choices, matching all one- and two-factor frequencies.
        if (i + j + k) % 2 != int(split == "heldout"):
            continue
        block = len(rows) // 32
        rng = [Random(f"{split}/{block}/{style}") for style in ("technical", "plain")]
        for facts in product(
            _TRENDS[i], _WAVES[j], _EVENTS[k], _VOLATILITY, _BACKGROUND
        ):
            # The last dimension varies fastest, so a bit flip swaps one fact.
            rows.append(
                {
                    "block": block,
                    "facts": facts,
                    "technical": _describe(facts, split, 0, rng[0]),
                    "plain": _describe(facts, split, 1, rng[1]),
                    "foils": [len(rows) ^ (1 << bit) for bit in reversed(range(5))],
                }
            )
    return rows
