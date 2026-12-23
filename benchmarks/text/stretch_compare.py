"""Summarize paired head choices with shared query-block uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .projectors import digest, record


def compare(x: np.ndarray, y: np.ndarray, draws: np.ndarray, ref: int) -> dict:
    """y is heads by query blocks. Hold the gallery, heads and forecast fixed."""
    obs = y.mean(1)
    i, j = np.triu_indices(len(x), 1)

    def concord(v):
        return (1 + np.sign(x[i] - x[j]) * np.sign(v[..., i] - v[..., j])).mean(-1) / 2

    boot = y[:, draws].mean(-1).T
    best = x == x.max()
    picked = obs[best].mean()

    def interval(a):
        return np.quantile(a, [0.025, 0.975]).tolist()

    return dict(
        concordance=float(concord(obs)),
        ci=interval(concord(boot)),
        rho=float(spearmanr(x, obs).statistic) if np.ptp(x) * np.ptp(obs) > 0 else None,
        chosen=np.flatnonzero(best).tolist(),
        ties=int((x[i] == x[j]).sum()),
        regret=float(obs.max() - picked),
        gain=float(picked - obs[ref]),
        gain_ci=interval(boot[:, best].mean(1) - boot[:, ref]),
    )


def summarize(root: Path) -> dict:
    def load(name):
        return json.loads((root / name).read_text())

    f, e, t = [load(k + ".json") for k in ("forecast", "early", "transfer")]
    if e["forecast"] != digest(root / "forecast.json") or t["early"] != digest(
        root / "early.json"
    ):
        raise ValueError("Broken forecast chain")
    summary = {}
    for group in ("A", "B"):
        for seed in (74, 75, 76) if group == "A" and not f["tag"]["smoke"] else (74,):
            names = sorted(
                k
                for k in t["rows"]
                if k.startswith(f"{seed}-") and ("-raw_" in k) == (group == "B")
            )
            if len(names) != 9:
                raise ValueError("Incomplete group")
            ref = names.index(
                f"{seed}-" + ("identity_white" if group == "A" else "raw_linear")
            )
            last = "1" if f["tag"]["smoke"] else "8"
            p = [f["rows"][k] for k in names]
            early = [e["rows"][k][last] for k in names]
            predictors = dict(
                first=[v["shape"]["total"] for v in p],
                stretch=[v["train"]["b"] for v in early],
            )
            for metric in ("residual", "margin", "standard", "mrr"):
                predictors[metric] = [v["dev"][metric] for v in early]
            draws = np.random.default_rng(742).integers(8, size=(10000, 8))
            for horizon in t["rows"][names[0]]:
                for outcome in ("mrr", "standard"):
                    y = np.array(
                        [
                            [r[outcome] for r in t["rows"][k][horizon]["blocks"]]
                            for k in names
                        ]
                    )
                    report = {
                        key: compare(np.array(x), y, draws, ref)
                        for key, x in predictors.items()
                    }
                    summary[f"{group}{seed}-{horizon}-{outcome}"] = dict(
                        names=names, results=report, observed=y.mean(1).tolist()
                    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    record(root / "comparison.json", summarize(root))
