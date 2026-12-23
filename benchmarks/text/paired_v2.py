"""One class per gallery row. Score scopes after ranking against the full gallery."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from benchmarks.common.runtime import compute_rankme_and_pr

from .evaluate import _csls_scores, _l2_normalize


def recall(
    queries: np.ndarray,
    gallery: np.ndarray,
    scopes: list[str],
    *,
    cosine: bool = False,
    details: bool = False,
) -> dict[str, Any]:
    """Average target credit across permutations of boundary ties."""
    if len(scopes) != len(queries) or set(scopes) != {"familiar", "novel"}:
        raise ValueError("Missing or unaligned scopes")
    scores = (
        _l2_normalize(queries) @ _l2_normalize(gallery).T
        if cosine
        else _csls_scores(queries, gallery, csls_k=10)
    )
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    target = np.diag(scores)[:, None]
    higher = (scores > target).sum(axis=1)
    ties = (scores == target).sum(axis=1)
    scopes_array = np.asarray(scopes)
    result: dict[str, Any] = {
        "gallery": len(scores),
        "chance_at_10": min(10 / len(scores), 1.0),
    }
    for k in (1, 10):
        credit = np.clip((k - higher) / ties, 0, 1)
        if details:
            result[f"credit_at_{k}"] = credit.tolist()
        result[f"r_at_{k}"] = float(credit.mean())
        for scope in ("familiar", "novel"):
            result.setdefault(scope, {})[f"r_at_{k}"] = float(
                credit[scopes_array == scope].mean()
            )
    return result


def controls(
    train: list[dict], evaluation: list[dict], a: np.ndarray, b: np.ndarray
) -> dict:
    """Fit vocabulary and IDF on SSL text only."""
    vec = TfidfVectorizer(max_features=4096).fit(t for r in train for t in r["views"])
    scopes = [r["scope"] for r in evaluation]
    bow = [vec.transform([r["views"][j] for r in evaluation]).toarray() for j in (0, 1)]
    return {
        "geometry": compute_rankme_and_pr(a),
        "text_to_text_retrieval": recall(a, b, scopes),
        "control_bow_tfidf": recall(*bow, scopes, details=True),
    }


def evaluate(
    rows: dict,
    arrays: dict,
    encode: Callable[[list[str]], np.ndarray],
    *,
    test: bool = False,
    sensitivity: bool = False,
) -> dict:
    """Fit technical and plain-language maps separately, tuning only on validation."""
    split = "test" if test else "val"
    scopes = [r["scope"] for r in rows[split]]
    val_scopes = [r["scope"] for r in rows["val"]]
    raw = {
        s: [encode([r["views"][i] for r in rows[s]]) for i in range(2)]
        for s in dict.fromkeys(("fit", "val", split))
    }
    x = {s: [_l2_normalize(v) for v in vv] for s, vv in raw.items()}
    result = {
        "split": split,
        "geometry": compute_rankme_and_pr(raw[split][0]),
        "technical_to_plain": recall(*x[split], scopes, details=True),
        "technical_to_plain_cosine": recall(
            *x[split], scopes, cosine=True, details=True
        ),
        "paired_rows": {k: len(rows[k]) for k in x},
        "neural_pairs": 0,
        "calibration_pairs": 0,
    }
    for anchor in ("mantis", "fft"):
        y = {s: _l2_normalize(arrays[s + "_" + anchor]) for s in x}
        for i, style in enumerate(("technical", "plain")):
            best = -1.0
            grid = (0.1, 1.0, 10.0, 100.0, 1000.0)
            # Keep the published order and the earlier fit at exact validation ties.
            extend = sensitivity and style == "technical" and anchor == "mantis"
            if extend:
                grid += (0.01, 0.001, 0.0001, 0.00001, 0.000001)
            for alpha in grid:
                reg = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky").fit(
                    x["fit"][i], y["fit"]
                )
                score = recall(reg.predict(x["val"][i]), y["val"], val_scopes)[
                    "r_at_10"
                ]
                if score > best:
                    best, model = score, reg
                if alpha == 1000.0:
                    primary_model, primary_best = model, best
            if extend:
                result["technical_to_mantis_extended"] = {
                    "alpha": model.alpha,
                    "val_r_at_10": best,
                    "boundary": model.alpha in (0.000001, 1000.0),
                    **recall(
                        model.predict(x[split][i]), y[split], scopes, details=True
                    ),
                }
            model, best = primary_model, primary_best
            pred = model.predict(x[split][i])
            result[style + "_to_" + anchor] = {
                "alpha": model.alpha,
                "val_r_at_10": best,
                "cosine": recall(pred, y[split], scopes, cosine=True, details=True),
                **recall(pred, y[split], scopes, details=True),
            }
    return result
