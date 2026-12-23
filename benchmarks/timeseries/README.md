# Time-series loss integration

> [Tested] For the native LeJEPA study use the [P0 launcher](P0.md) and [72-run results](results/summary.md). The original pilot below has a separate protocol.

[Adapted] [Extrapolated] This pilot runs the actual single-channel encoders from
[LeNEPA](https://github.com/langotime/lenepa-milets-2026). The model repository
owns data loading, training, checkpoints and frozen probes. This directory
dispatches presets and records results. The loss library stays PyTorch-only.

## Quick start

Use Python 3.12 and a sibling LeNEPA checkout containing `lenepa_pilot/`
([tested adapter revision](https://github.com/langotime/lenepa-milets-2026/tree/e1620dcb1524445d8f62e17316ffbae0b5ad7739)).
Run these commands from the stable-ssl-losses root. No ECG tooling,
W&B account or data download is required.

```bash
uv sync --group benchmark --group dev
export PYTHONPATH="$(cd ../lenepa-milets-2026 && pwd)"
uv run --no-sync python -m benchmarks.run timeseries --preset pilot --dry-run
uv run --no-sync python -m benchmarks.run timeseries --preset pilot --smoke --output /tmp/ts-smoke.json
uv run --no-sync python -m pytest -q benchmarks/tests/test_timeseries.py
```

Choose one arm to start. The default runs all ten sequentially.

```bash
uv run --no-sync python -m benchmarks.run timeseries --preset pilot \
  --arm lenepa-spherical-sigreg-logcos --source synthetic --seed 42 --steps 5000 --seconds 3000 \
  --save-checkpoint-dir /tmp/ts-42 --output /tmp/ts-42.json
```

The time budget applies **per arm**. It is checked after each optimizer step.
Setup, file hashing, baseline diagnostics, final save and evaluation cost extra.
The P0 timings and comparisons apply only to the P0 launcher. Use `--resume` with the
same directory and settings, increasing the cumulative seconds if needed.
Keep checkpoints outside git and use a separate directory per seed and dataset.

## Loss comparisons

| Temporal spread | Native prediction | Spherical prediction |
| --- | --- | --- |
| Spherical log-SIGReg | `lenepa-spherical-sigreg-mse` | `lenepa-spherical-sigreg-logcos` |
| Spherical log-SWD | `lenepa-spherical-swd-mse` | `lenepa-spherical-swd-logcos` |

Each row holds the temporal term fixed at `0.5 * mean(log(R + 0.01))`. Compare
columns at equal completed steps and identical seeds. Compare the first column
to `lenepa-sigreg` or `lenepa-visreg` to assess the whole regularization
recipe, including its weight. The original four LeJEPA presets are unchanged.
Read `last_terms` for the final training batch alongside frozen diagnostics.
See the [model-side data and training guide](https://github.com/langotime/lenepa-milets-2026/blob/e1620dcb1524445d8f62e17316ffbae0b5ad7739/STABLE_SSL.md)
for the objective, local arrays, checkpoint compatibility and interpretation.

[Native LeJEPA P0 protocol and launcher](P0.md)
