"""Two text-only factorial panels. Same wording within a block for each binary contrast."""

from itertools import product
from random import Random

# Each tuple gives development technical/plain and transfer technical/plain.
_PHRASES = {
    "a": (
        "a positive linear slope",
        "a steady climb",
        "a constant rate of increase",
        "a straight line heading uphill",
    ),
    "b": (
        "a negative linear slope",
        "a steady descent",
        "a constant rate of decrease",
        "a straight line heading downhill",
    ),
    "c": (
        "an accelerating quadratic rise",
        "an upward bend that grows steeper",
        "positive curvature with increasing values",
        "a climb that picks up speed",
    ),
    "d": (
        "an accelerating quadratic fall",
        "a downward bend that grows steeper",
        "negative curvature with decreasing values",
        "a descent that picks up speed",
    ),
    "sl": (
        "a low-frequency sinusoid",
        "a few smooth rolling waves",
        "long-period sinusoidal oscillations",
        "slow ripples with rounded crests",
    ),
    "sh": (
        "a high-frequency sinusoid",
        "many smooth rolling waves",
        "short-period sinusoidal oscillations",
        "rapid ripples with rounded crests",
    ),
    "wl": (
        "a low-frequency square wave",
        "a few wide rectangular pulses",
        "long-period square oscillations",
        "slow switches between two flat levels",
    ),
    "wh": (
        "a high-frequency square wave",
        "many narrow rectangular pulses",
        "short-period square oscillations",
        "rapid switches between two flat levels",
    ),
    "p": (
        "a brief positive impulse near the start",
        "a quick jump and return early on",
        "an isolated upward spike in the final third",
        "a tall needle pointing up near the end",
    ),
    "q": (
        "a brief negative impulse near the start",
        "a quick dip and return early on",
        "an isolated downward spike in the final third",
        "a deep notch pointing down near the end",
    ),
    "r": (
        "an upward level shift near the start",
        "a jump that sticks early on",
        "a persistent positive step in the final third",
        "a late jump that stays high",
    ),
    "s": (
        "a downward level shift near the start",
        "a drop that sticks early on",
        "a persistent negative step in the final third",
        "a late drop that stays low",
    ),
    "v": (
        "a late burst of volatility",
        "a rough patch at the end",
        "a variance surge in the first third",
        "a spell of bigger swings near the beginning",
    ),
    "h": (
        "high-amplitude Gaussian noise",
        "strong bell-shaped scatter",
        "a large normal error component",
        "heavy jitter with a bell curve of errors",
    ),
    "walk": (
        "a random walk background",
        "drift that adds up with each random push",
        "accumulated independent innovations",
        "wandering that keeps the effect of past shocks",
    ),
}


def panel(transfer: bool) -> list[dict]:
    """Create 8 disjoint groups of 16 combinations with four reciprocal foils."""
    rows = []
    for block, (trend, wave, event) in enumerate(
        product(("ab", "cd"), ("s", "w"), ("pq", "rs"))
    ):
        orders = []
        for side in (0, 1):
            order = list(range(5))
            Random(f"contrast/{transfer}/{block}/{side}").shuffle(order)
            orders.append(order)
        for t, frequency, e, noise in product(trend, "lh", event, ("h", "walk")):
            keys = (t, wave + frequency, e, "v", noise)
            views = []
            for side, order in enumerate(orders):
                a, b, c, d, f = (
                    _PHRASES[keys[i]][2 * int(transfer) + side] for i in order
                )
                options = (
                    (
                        f"Alongside {a}, there is {b}. I also see {c}, {d} and {f}.",
                        f"We observe {a} and {b}. The other features are {c}, {d} and {f}.",
                        f"Beyond {a} and {b}, this series has {c}. Both {d} and {f} are visible.",
                    )
                    if transfer
                    else (
                        f"The trace combines {a} with {b} and {c}. There is also {d} along with {f}.",
                        f"Look for {a}, {b} and {c}. The plot also shows {d} and {f}.",
                        f"Here {a} accompanies {b}. Notice {c} as well as {d} and {f}.",
                    )
                )
                phrase = options[(block + side) % len(options)]
                views.append(phrase)
            facts = (
                t,
                wave + frequency,
                e + ("3" if transfer else "1"),
                "1" if transfer else "3",
                "r" if noise == "walk" else "h",
            )
            rows.append(
                dict(
                    block=block,
                    facts=facts,
                    views=views,
                    foils=[len(rows) ^ (1 << j) for j in (3, 2, 1, 0)],
                )
            )
    return rows
