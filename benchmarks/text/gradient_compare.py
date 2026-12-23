"""Freeze early text rankings and evaluate them separately. Uses only the standard library."""

import argparse
import hashlib
import itertools
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import fmean

SEEDS = (74, 75, 76)
PROJECTIONS = (
    "fixed_G",
    "haar_rank_G",
    "fixed_static",
    "haar_rank_static",
    "learned_G",
    "fixed_top_G_256",
)
AFFINE = ("raw_linear", "raw_affine2", "raw_affine3")
ARMS = {
    "A": (
        *PROJECTIONS,
        "identity_white",
        "identity_raw",
        "mlp_raw_768_2048_2048_256_LN_GELU",
    ),
    "B": (
        *AFFINE,
        "raw_gelu",
        "raw_ln",
        "raw_bn",
        "raw_ln_gelu",
        "raw_bn_gelu",
        "raw_ln_gelu_512",
    ),
}
GROUPS = {"A": {"projections": PROJECTIONS}, "B": {"affine": AFFINE}}
EARLY = (32, 8)
PREDICTORS = ("margin", "mrr", "near", "random")
TARGETS = ("mrr", "r1")
BLOCKS = 8
FIELDS = (*TARGETS, "margin", *(f"factor_{i}" for i in range(5)))
# Subtract the second arm from the first one.
CONTRASTS = (
    ("raw_affine2", "raw_linear"),
    ("raw_affine3", "raw_affine2"),
    ("raw_affine3", "raw_linear"),
    ("raw_gelu", "raw_affine2"),
    ("raw_ln", "raw_affine2"),
    ("raw_bn", "raw_affine2"),
    ("raw_ln_gelu", "raw_ln"),
    ("raw_bn_gelu", "raw_bn"),
    ("raw_ln_gelu", "raw_gelu"),
    ("raw_bn_gelu", "raw_gelu"),
    ("raw_bn", "raw_ln"),
    ("raw_bn_gelu", "raw_ln_gelu"),
    ("raw_ln_gelu_512", "raw_ln_gelu"),
)


def _number(value, low: float, high: float) -> bool:
    return type(value) in (int, float) and low <= value <= high and math.isfinite(value)


def _values(row: dict, dev: bool = False) -> tuple:
    factors = row["factors"]
    if not isinstance(factors, list) or len(factors) != 5:
        raise ValueError("expected five factor margins")
    if not all(_number(row[k], 0, 1) for k in TARGETS) or row["r1"] > row["mrr"] + 1e-6:
        raise ValueError("invalid retrieval scores")
    margins = (row["margin"], *factors)
    if not all(_number(x, -2.000001, 2.000001) for x in margins):
        raise ValueError("invalid margin")
    if abs(row["margin"] - fmean(factors)) > 1e-6:
        raise ValueError("inconsistent average margin")
    if dev and not (
        _number(row["rank"], 0, math.inf)
        and all(_number(row[k], -2.000001, 2.000001) for k in ("near", "random"))
    ):
        raise ValueError("invalid dev rank or training margins")
    return row["mrr"], row["r1"], *margins


def _load(
    root: Path, cohort: str, steps: tuple, identity: tuple | None = None
) -> tuple:
    rows = {}
    for seed, arm, step in itertools.product(SEEDS, ARMS[cohort], steps):
        path = root / f"{seed}-{arm}/{step}.json"
        data = path.read_bytes()
        try:
            row = json.loads(data)
            if (row["seed"], row["arm"], row["step"]) != (seed, arm, step):
                raise ValueError("inconsistent snapshot identity")
            if type(row["seed"]) is not int or type(row["step"]) is not int:
                raise ValueError("expected integer seed and step")
            for field in ("sha256", "gallery_hash"):
                if not re.fullmatch("[0-9a-f]{64}", row[field]):
                    raise ValueError(f"invalid {field}")
            metadata = (row["gallery_hash"], row.get("evaluator"))
            if identity is None:
                identity = metadata
            if identity != metadata:
                raise ValueError("gallery or evaluator mismatch")
            _values(row["metrics"], dev=True)
            if step == 1000:
                values = _values(row["heldout"])
                blocks = row["heldout_blocks"]
                if not isinstance(blocks, list) or len(blocks) != BLOCKS:
                    raise ValueError("expected eight query blocks")
                row["block_values"] = list(map(_values, blocks))
                means = map(fmean, zip(*row["block_values"], strict=True))
                if any(abs(a - b) > 1e-6 for a, b in zip(values, means, strict=True)):
                    raise ValueError("heldout means disagree with blocks")
            elif any(k in row for k in ("heldout", "heldout_blocks", "whitened")):
                raise ValueError("heldout data in early snapshot")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        row["file_sha256"] = hashlib.sha256(data).hexdigest()
        rows[seed, arm, step] = row
    return rows, identity


def _midranks(scores: list) -> list:
    return [1 + sum(x > y for x in scores) + (scores.count(y) - 1) / 2 for y in scores]


def _agreement(predicted: list, observed: list) -> dict:
    """Use average ranks and half credit for predicted ties among distinguishable outcomes."""
    p, q = _midranks(predicted), _midranks(observed)
    center = (1 + len(p)) / 2
    x, y = ([v - center for v in ranks] for ranks in (p, q))
    scale = math.sqrt(sum(v * v for v in x) * sum(v * v for v in y))
    rho = sum(a * b for a, b in zip(x, y, strict=True)) / scale if scale else None
    wins = losses = ties = unresolved = 0
    for i, j in itertools.combinations(range(len(p)), 2):
        if q[i] == q[j]:
            unresolved += 1
        elif p[i] == p[j]:
            ties += 1
        elif (p[i] < p[j]) == (q[i] < q[j]):
            wins += 1
        else:
            losses += 1
    n = wins + losses + ties
    return dict(
        spearman=rho,
        pair_accuracy=(wins + ties / 2) / n if n else None,
        correct=wins,
        reversed=losses,
        prediction_ties=ties,
        outcome_ties=unresolved,
    )


def _predict(root: Path, cohort: str) -> dict:
    early, (gallery, evaluator) = _load(root, cohort, EARLY)
    forecasts = {}
    for seed in SEEDS:
        by_predictor = {}
        for step, key in itertools.product(EARLY, PREDICTORS):
            scores = [early[seed, arm, step]["metrics"][key] for arm in ARMS[cohort]]
            by_predictor[f"{key}_{step}"] = {
                arm: dict(score=score, rank=rank)
                for arm, score, rank in zip(
                    ARMS[cohort], scores, _midranks(scores), strict=True
                )
            }
        forecasts[str(seed)] = by_predictor
    return dict(
        cohort=cohort,
        gallery_hash=gallery,
        evaluator=evaluator,
        primary="margin_32",
        targets=TARGETS,
        groups={"all": ARMS[cohort], **GROUPS[cohort]},
        forecasts=forecasts,
        contrasts=CONTRASTS if cohort == "B" else (),
        inputs={
            f"{s}-{a}/{t}.json": row["file_sha256"] for (s, a, t), row in early.items()
        },
    )


@lru_cache(maxsize=1)
def _resamples() -> list:
    # Enumerate all 8**8 ordered bootstrap samples via their 6,435 multisets.
    result = []
    for draw in itertools.combinations_with_replacement(range(BLOCKS), BLOCKS):
        ways = math.factorial(BLOCKS) // math.prod(
            math.factorial(n) for n in Counter(draw).values()
        )
        result.append((draw, ways))
    return result


def _interval(delta: tuple) -> dict:
    weighted = sorted(
        (fmean(delta[i] for i in draw), ways) for draw, ways in _resamples()
    )
    total = BLOCKS**BLOCKS
    cumulative = 0
    limits = []
    for value, ways in weighted:
        cumulative += ways
        while len(limits) < 2 and cumulative * 40 >= (1, 39)[len(limits)] * total:
            limits.append(value)
        if len(limits) == 2:
            break
    return dict(difference=fmean(delta), ci95=limits)


def _contrasts(results: dict) -> list:
    blocks = {arm: row["block_values"] for arm, row in results.items()}
    output = []
    for first, second in CONTRASTS:
        effects = {}
        for j, key in enumerate(FIELDS):
            delta = tuple(
                a[j] - b[j] for a, b in zip(blocks[first], blocks[second], strict=True)
            )
            effects[key] = _interval(delta)
        output.append(dict(first=first, second=second, effects=effects))
    return output


def _evaluate(root: Path, prediction: dict) -> dict:
    cohort = prediction["cohort"]
    final, _ = _load(
        root, cohort, (1000,), (prediction["gallery_hash"], prediction["evaluator"])
    )
    seeds = {}
    for seed in SEEDS:
        results = {a: final[seed, a, 1000] for a in ARMS[cohort]}
        comparisons = {}
        for name, arms in prediction["groups"].items():
            comparisons[name] = {
                target: {
                    key: _agreement(
                        [forecast[a]["score"] for a in arms],
                        [results[a]["heldout"][target] for a in arms],
                    )
                    for key, forecast in prediction["forecasts"][str(seed)].items()
                }
                for target in TARGETS
            }
        seeds[str(seed)] = dict(
            agreement=comparisons,
            outcomes={arm: row["heldout"] for arm, row in results.items()},
            inputs={arm: row["file_sha256"] for arm, row in results.items()},
            contrasts=_contrasts(results) if cohort == "B" else [],
        )
    report = dict(cohort=cohort, gallery_hash=prediction["gallery_hash"], seeds=seeds)
    if cohort == "A":
        # Each random family has one fixed rank. The training seed also varies.
        report["random_within_rank"] = {
            arm: {
                target: {
                    key: _agreement(
                        [
                            prediction["forecasts"][str(s)][key][arm]["score"]
                            for s in SEEDS
                        ],
                        [final[s, arm, 1000]["heldout"][target] for s in SEEDS],
                    )
                    for key in prediction["forecasts"][str(SEEDS[0])]
                }
                for target in TARGETS
            }
            for arm in ("haar_rank_G", "haar_rank_static")
        }
    return report


def _encode(payload: dict) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, allow_nan=False, indent=2) + "\n"
    ).encode()


def run(metrics: Path, output: Path, cohort: str, phase: str) -> Path:
    """Read exactly the requested snapshots. Check the frozen forecast before any final I/O."""
    if cohort not in ARMS or phase not in ("predict", "evaluate"):
        raise ValueError("unknown cohort or phase")
    path = output / f"{cohort}-predictions.json"
    prediction = _predict(metrics, cohort)
    data = _encode(prediction)
    if phase == "evaluate":
        if path.read_bytes() != data:
            raise ValueError(
                "saved predictions differ from early inputs or forecast rules"
            )
        evaluation = _evaluate(metrics, prediction)
        evaluation["predictions_sha256"] = hashlib.sha256(data).hexdigest()
        data = _encode(evaluation)
        path = output / f"{cohort}-evaluation.json"
    output.mkdir(exist_ok=True, parents=True)
    if path.exists() and path.read_bytes() == data:
        return path
    with path.open("xb") as handle:
        handle.write(data)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=ARMS, required=True)
    parser.add_argument("--phase", choices=("predict", "evaluate"), required=True)
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
