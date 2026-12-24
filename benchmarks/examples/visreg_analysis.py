"""Offline VISReg ablation summaries from a paired seed directory. No encoder training."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from benchmarks.examples.visreg_ablation import drawdown


def counts(folder: Path):
    with (folder / "epochs.csv").open() as f:
        rows = list(csv.DictReader(f))
    return np.array([int(row["correct"]) for row in rows])


def depth(a):
    return np.maximum.accumulate(a) - a


@torch.no_grad()
def crosscheck(folder, config, p, t):
    y = np.array(config["labels"])
    n = len(config["bank"])
    panels = []
    for ep in (p, t):
        state = load_file(folder / f"panel-{ep:03}.safetensors")
        h = state.pop("cls")
        head = nn.Sequential(nn.LayerNorm(h.shape[-1]), nn.Linear(h.shape[-1], len(np.unique(y))))
        head.load_state_dict(state)
        # Fit the scaler only on the bank so the same penalty is meaningful across epochs.
        ridge = make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0))
        pred = ridge.fit(h[:n].double().numpy(), y[:n]).predict(h[n:].double().numpy())
        panels.append((head.eval(), h[n:], 100 * float(np.mean(pred == y[n:]))))
    return dict(
        head_by_features=[
            [100 * float(np.mean(head(z).argmax(1).numpy() == y[n:])) for _, z, _ in panels]
            for head, _, _ in panels
        ],
        ridge=[r for _, _, r in panels],
    )


def analyze(root: Path) -> dict:
    config = json.loads((root / "config.json").read_text())
    result = dict(seed=config["seed"], final=paired_endpoint(root))
    n = len(config["dev"])
    for name in ("detach", "live"):
        folder = root / name
        meta = json.loads((folder / "done.json").read_text())
        correct = counts(folder)
        p, t, r = drawdown(correct)
        a = 100 * correct / n
        assert (p, t, r) == (meta["peak"], meta["trough"], meta["recovery"])
        final = meta["final"]
        out = dict(
            peak=p,
            trough=t,
            recovery=r,
            max_drop_pp=float(depth(a).max()),
            area_pp_epochs=float(depth(a).sum()),
            final_online=100 * final["correct"] / final["count"],
            final_knn=100 * final["knn"],
        )
        if len(a) >= 5:
            w = np.lib.stride_tricks.sliding_window_view(a, 5)
            for f in (np.mean, np.median):
                out[f.__name__ + "_5_pp"] = float(depth(f(w, axis=1)).max())
        out.update(crosscheck(folder, config, p, t))
        if name == "detach":
            jump = int(np.argmin(np.diff(correct))) + 2
            out["steepest_drop"] = dict(epoch=jump, **crosscheck(folder, config, jump - 1, jump))
        result[name] = out
    if (root / "fork-detach").is_dir():
        orig = 100 * counts(root / "detach") / n
        base, live = (100 * counts(root / ("fork-" + mode)) / n for mode in ("detach", "live"))
        start = json.loads((root / "detach/done.json").read_text())["before"]
        result["fork"] = dict(
            first_epoch=start + 1,
            max_replay_error_pp=float(np.abs(base - orig[start : start + len(base)]).max()),
            detach=base.tolist(),
            live=live.tolist(),
        )
    return result


def paired_endpoint(root: Path) -> dict:
    """Resample paired validation images, conditional on this seed's fitted models."""
    a, b = (np.load(root / mode / "final_correct.npy") for mode in ("detach", "live"))
    delta = 100 * (b.astype(float) - a)
    # Drawing counts of losses, ties and gains is equivalent to resampling image indices.
    values, freq = np.unique(delta, return_counts=True)
    draws = np.random.default_rng(1729).multinomial(len(delta), freq / len(delta), size=100_000)
    ci = np.percentile(draws @ values / len(delta), [2.5, 97.5])
    return dict(live_minus_detach_pp=float(delta.mean()), image_bootstrap_95_pp=ci.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="+")
    print(json.dumps([analyze(root) for root in parser.parse_args().directory], indent=2))
