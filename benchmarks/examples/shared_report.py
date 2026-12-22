"""Aggregate complete matched text ablations, keeping per-query hits private."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.common.runtime import paired_bootstrap_diff_ci

SG = "shared_gaussianization"
PAIR = "pair_sg"
SWD = "shared_swd"
BOTH = "pair_shared_swd"
ARMS = ("zero", SG, "two", "eight", PAIR, SWD, BOTH, "mmse_lw", "cc_pr")
READOUTS = ("a", "b", "text")


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def summarize(root: Path, dest: Path) -> None:
    rows, traces, contrasts = [], [], []
    dest.mkdir(parents=True, exist_ok=True)
    for regime in ("ln", "bn", "scratch"):
        runs = {}
        extra = (
            ("all_ep", "all_swd")
            if regime == "ln" and (root / "ln-all_ep.json").exists()
            else ()
        )
        for arm in (*ARMS, *extra):
            r = json.loads((root / f"{regime}-{arm}.json").read_text())
            assert (r["arm"], r["regime"]) == (arm, regime)
            assert r["steps"] == (
                0 if arm == "zero" else 1500 if regime == "scratch" else 1000
            )
            assert r["batch"] == (32 if regime == "scratch" else 128)
            assert r["train_rows"] == 11041
            assert np.isfinite(r["ranks"]).all()
            for k in READOUTS:
                assert len(r["hits"][k]) == 256
                assert set(r["hits"][k]) <= {0, 1}
                assert np.isclose(np.mean(r["hits"][k]), r[k]["r_at_10"])
            runs[arm] = r
            row = dict(
                regime=regime,
                arm=arm,
                seed=r["seed"],
                steps=r["steps"],
                batch=r["batch"],
                **{k + "_pct": round(100 * r[k]["r_at_10"], 4) for k in READOUTS},
                alpha_a=r["a"]["selected_alpha"],
                alpha_b=r["b"]["selected_alpha"],
                backbone_rank=round(r["ranks"][0], 3),
                projector_rank=round(r["ranks"][1], 3),
            )
            if arm != "zero":
                h = r["history"]
                assert len(h) == r["steps"]
                assert all(np.isfinite(list(t.values())).all() for t in h)
                assert bool(r["edges"]) == (arm in (PAIR, BOTH))
                assert all(0 <= i < 8 and 0 <= j < 8 and i != j for i, j in r["edges"])
                row.update(
                    tokens=r["tokens"],
                    padded=r["padded"],
                    clip=round(r["clip"], 4),
                    median_ms=round(r["median_ms"], 3),
                    peak_mib=round(r["peak_bytes"] / 2**20, 1),
                )
                if r["edges"]:
                    assert len(r["edges"]) == r["steps"]
                    gg, gl, ll = map(
                        int,
                        np.bincount(
                            (np.array(r["edges"]) >= 2).sum(axis=1), minlength=3
                        ),
                    )
                    row.update(gg_count=gg, gl_count=gl, ll_count=ll)
                if arm in extra:
                    # Each edge receives 1/28 of its standalone centroid gradient.
                    # Convert the stacked norm to RMS standalone norm across edges.
                    for t in h:
                        t["dc"] *= np.sqrt(28)
                for start in range(0, len(h), 100):
                    block = h[start : start + 100]
                    traces.append(
                        dict(
                            regime=regime,
                            seed=r["seed"],
                            arm=arm,
                            step_end=start + len(block),
                            **{
                                key: float(f"{np.mean([t[key] for t in block]):.7g}")
                                for key in h[0]
                                if key != "step"
                            },
                        )
                    )
            rows.append(row)
        for field in ("seed", "gpu", "torch", "transformers"):
            assert len({r[field] for r in runs.values()}) == 1
        assert runs[PAIR]["edges"] == runs[BOTH]["edges"]
        for key in ["tokens", "padded"]:
            assert (
                len(
                    {
                        runs[a][key]
                        for a in (SG, PAIR, SWD, BOTH, "mmse_lw", "cc_pr", *extra)
                    }
                )
                == 1
            )
        for k in READOUTS:
            x = {a: np.asarray(r["hits"][k], dtype=float) for a, r in runs.items()}
            changes = {f"{a} minus {SG}": x[a] - x[SG] for a in ARMS if a != SG}
            for a in runs:
                if a not in ("zero", SG):
                    changes[f"{a} minus zero"] = x[a] - x["zero"]
            changes["pair effect under SWD"] = x[BOTH] - x[SWD]
            changes["SWD effect on pairs"] = x[BOTH] - x[PAIR]
            if extra:
                for full, single, original in (
                    ("all_ep", PAIR, SG),
                    ("all_swd", BOTH, SWD),
                ):
                    changes[f"{full} minus {single}"] = x[full] - x[single]
                    changes[f"{full} minus {original}"] = x[full] - x[original]
            changes["interaction"] = x[BOTH] - x[PAIR] - x[SWD] + x[SG]
            for a in (PAIR, SWD, BOTH):
                for b in ("two", "eight", "mmse_lw", "cc_pr"):
                    changes[f"{a} minus {b}"] = x[a] - x[b]
            for name, diff in changes.items():
                ci = paired_bootstrap_diff_ci(
                    diff * 100, np.zeros_like(diff), n_resamples=2000, seed=42
                )
                assert np.isclose(ci["mean_diff"], diff.mean() * 100)
                contrasts.append(
                    dict(
                        regime=regime,
                        seed=runs[SG]["seed"],
                        readout=k,
                        contrast=name,
                        **{
                            key + "_pp": round(ci[key], 3)
                            for key in ("mean_diff", "ci_low", "ci_high")
                        },
                    )
                )
    for key, rows_ in (
        ("results", rows),
        ("trajectories", traces),
        ("contrasts", contrasts),
    ):
        _write(dest / f"{key}.csv", rows_)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    summarize(**vars(p.parse_args()))
