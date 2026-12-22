# Time-series loss integration

[Adapted] [Extrapolated] This pilot runs the actual single-channel encoders from
[LeNEPA](https://github.com/langotime/lenepa-milets-2026). The model repository
owns masking, prediction, and the adapter in `models/stable_ssl.py`. This suite
owns data, training, and frozen diagnostics. It adds no dependency to the losses wheel.

## Quick start

Use Python 3.12 and a sibling LeNEPA checkout containing `models/stable_ssl.py`
([tested adapter revision](https://github.com/langotime/lenepa-milets-2026/tree/39bba715ea4d02e69d3bf3722832736fda9db161)).
Run these commands from the stable-ssl-losses root. Only the model modules are
imported, so no ECG tooling, W&B account, or data download is required.

```bash
uv sync --group benchmark --group dev
export PYTHONPATH="$(cd ../lenepa-milets-2026 && pwd)"
uv run --no-sync python -m benchmarks.run timeseries --preset pilot --dry-run
uv run --no-sync python -m benchmarks.run timeseries --preset pilot --smoke --output /tmp/ts-smoke.json
uv run --no-sync python -m pytest -q benchmarks/tests/test_timeseries.py
```

Choose one arm to start. The default runs all six sequentially.

```bash
uv run --no-sync python -m benchmarks.run timeseries --preset pilot \
  --arm lenepa-sigreg --source synthetic --seed 42 --steps 5000 --seconds 3000 \
  --save-checkpoint-dir /tmp/ts-42 --output /tmp/ts-42.json
```

The time budget applies **per arm**. It is checked after each optimizer step.
Setup, file hashing, baseline diagnostics, final save and evaluation cost extra.
There is no measured H100 runtime or quality claim. Use `--resume` with the
same directory and settings, increasing the cumulative seconds if needed.
Keep checkpoints outside git and use a separate directory per seed and dataset.

## Inputs

* `--source synthetic` samples sine waves, square waves, steps and pulses with
  independent Gaussian, uniform or Student-t (4 degrees of freedom) noise.
* `--source local --windows train.npy` reads a memory-mapped numeric array
  shaped (rows, samples). Supply at least 256 train-only rows with at least
  512 samples each. Each step samples distinct rows and a random contiguous
  window per row. Only sampled windows are checked for finite values.
* `--source mixed --windows train.npy` draws half a batch from each source.
  Local rows can contain measurements or offline generator outputs.

Split by original recording or process and deduplicate **before** windowing.
For example, use disjoint training queries from [BOOM](https://huggingface.co/datasets/Datadog/BOOM).
Keep different realizations of a latent process together. Choose a consistent
sampling interval and handle gaps upstream. Use training-only scale constants
or causal preprocessing. Whole-window normalization leaks future samples.
No labels or text are passed to the encoders.

## Comparisons

Both recipes use 512 samples, patches of 8, 8 blocks, width 256 and a 64d
projector with hidden LayerNorm. CPU smoke uses length 64, width 32, two
blocks and two updates. Compare **within** a recipe at equal completed steps.
The same seed fixes initialization, windows and masks within a recipe.

* LeJEPA passes one full and two block-masked views to SIGReg, VISReg,
  spherical log-SIGReg or spherical log-SWD. The global view comes first.
* LeNEPA keeps causal next-token MSE and applies temporal SIGReg or VISReg
  separately to the input and final layer of each series. The example uses
  a fixed multiplier of 2.5. Their numeric scales differ.

The synthetic diagnostic fits a ridge classifier to independent examples of
the same four families and scores a separate half. Read each layer alongside
initialization, raw samples and Fourier magnitudes. A local-only run measures
transfer to synthetic signals. These are development diagnostics. No real-data
generalization, best layer, or loss ranking is established by smoke tests.
