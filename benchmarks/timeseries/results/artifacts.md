# Reproducing the study

[Protocol and commands](../P0.md) · [Main report](summary.md) · [Discussion and storage locations](https://github.com/langotime/lenepa-milets-2026/issues/2)

## Code and data

Training used [model 0de4fd7](https://github.com/langotime/lenepa-milets-2026/tree/0de4fd7939c91d74fdaffd83245025280625bf2d)
and [library 74b3a25](https://github.com/langotime/stable-ssl-losses/tree/74b3a2556c2268b288d2a2ea4e5e5cfc5b9b68b4).
The CPU bank reader used [model cafefdb](https://github.com/langotime/lenepa-milets-2026/tree/cafefdbbe57a681ac3e67b874caf3e6f506c2ce8)
and [library 81cc22b](https://github.com/langotime/stable-ssl-losses/tree/81cc22bc8316351fec8d16029c4cb12ad52a3b07).
Run the additional [duplicate sensitivity](../sensitivity.py) with this checkout.
The [model guide](https://github.com/langotime/lenepa-milets-2026/blob/cafefdbbe57a681ac3e67b874caf3e6f506c2ce8/lenepa_pilot/p0/README.md)
pins the generator and input sources. Use the original task files for exact
replay. Freshly written containers may have different byte hashes even if
their arrays agree.

[Training manifest](train.json.gz) · [Task manifest](tasks.json.gz) ·
[Test counts](test.csv) · [Mixture audit](https://github.com/langotime/lenepa-milets-2026/issues/2#issuecomment-7966268470)

## Small artifacts in this directory

- [Paired estimates and differences](paired.json.gz) include 95% intervals
  over the stated units, absolute scores and per-dataset UCR accuracy.
  `estimates` and `contrasts` use percentage points or the task error unit.
  For `A-vs-B:mixed-minus-real`, subtract B's change from A's.
- [Readouts](readouts.csv.gz) give all 115 score sets, including classical,
  random and step-2,500 controls. Accuracy, macro-F1 and average precision
  here are fractions. Error medians are computed across individual rows.
  UCR aggregates give each dataset one vote. Individual predictions remain
  with the fitted states in the full replay directory.
- [Sensitivity](ucr-sensitivity.json) reports UCR in percent and contrasts
  in percentage points for each seed. The interaction is the mixed-minus-real
  change for MMSE-LW minus that for Angular Log-MMD.
- [Trajectories](trajectories.json.gz) include 51 diagnostic points per run,
  source and checkpoint fingerprints, constructor settings, timing, matched
  stream checks and loss component summaries. [Compute](compute.csv) and
  [geometry](diagnostics.csv) are compact tables. The complete step records
  are in the full archive.
- [SHA-256 manifest](sha256.txt) covers the portable metrics. The full archive
  adds training.csv.gz (360,000 step records), effects.csv.gz (paired
  differences in long form) and coverage.json.gz (training-only audit).

Read the portable metrics using the standard library, for example

```python
import gzip
import json

with gzip.open("paired.json.gz", "rt") as stream:
    paired = json.load(stream)
for seed, tasks in paired.items():
    print(seed, tasks["ucr"]["contrasts"]["mmse_lw-vs-angular_log_mmd:mixed-minus-real"])
```

## Full archive layout

Sanitized checkpoints, extracted feature banks, fitted probe states, and per-row predictions are openly published on Hugging Face (pinned summary in [`hf_manifest.json`](hf_manifest.json)):

- **Checkpoints (`509` files, `5.27 GiB`):** [`langotime/stable-ssl-losses-timeseries-checkpoints/p0/`](https://huggingface.co/langotime/stable-ssl-losses-timeseries-checkpoints/tree/5362c33dbb58f26049bf4a1c54d8bb5c974ac129/p0) (`commit 5362c33dbb58f26049bf4a1c54d8bb5c974ac129`, [SHA-256 `manifest.json`](https://huggingface.co/langotime/stable-ssl-losses-timeseries-checkpoints/blob/5362c33dbb58f26049bf4a1c54d8bb5c974ac129/p0/manifest.json)).
- **Extracted embeddings & replay (`16,948` files, `30.22 GiB`):** [`langotime/stable-ssl-losses-embeddings/timeseries-p0/`](https://huggingface.co/datasets/langotime/stable-ssl-losses-embeddings/tree/20bd39e5c348ad0ed4b12d83fe6d174bb127480d/timeseries-p0) (`commit 20bd39e5c348ad0ed4b12d83fe6d174bb127480d`, [SHA-256 `manifest.json`](https://huggingface.co/datasets/langotime/stable-ssl-losses-embeddings/blob/20bd39e5c348ad0ed4b12d83fe6d174bb127480d/timeseries-p0/manifest.json)) — contains `features/<run>/features-<step>/`, `controls/random-{42,43}/features-0/`, `results/<run>/`, `summary.json`, and `trajectories.json` (zero PyTorch `.pt` files and no raw BOOM waveforms).

Only raw optimizer checkpoints (`resume.pt`) and intermediate training scratch files remain in project storage. The checksummed source jobs include their own launch scripts. The training
directory contains `matrix/<run>/completed.json`, `model-STEP.pt`,
`resume.pt` and `features-STEP/` with individual feature hashes. The replay
directory holds `results/<run>/` with score metadata, probe parameters,
ordered row identifiers, groups, labels and predictions. Each pure run
also has a separate `-2500` score directory. The CPU replay checks the
original PyTorch checkpoint hashes.

The additional tensor-only export has one run.json per trained configuration,
with paths relative to the export root. It retains steps 625, 2,500 and 5,000.
Each seed shares a step-zero initialization reference built using the first
recipe. Its encoder and projector parameters were checked against that seed's
initial fingerprints. Criterion buffers can depend on the recipe. The reference
is not an optimizer checkpoint. Each step folder has model.safetensors and
config.json, with the resolved recipe under `config`. No additional early
snapshots were reconstructed. The [export index](index.json.gz) includes the
source and exported hashes.
