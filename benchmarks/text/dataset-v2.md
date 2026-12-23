# Track B Dataset v2

Use this joint release for new synthetic time-series and language experiments. The release is distributed separately from Git. Downloading the historical text-eval-v1 files or rescoring their embeddings cannot reproduce it. Download the [pinned base release](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-v2/tree/1433a92c623a9dbdcee64042d7e7b496a4e2728d) and keep the manifest intact. Never pass the mixed groups file to a trainer.

## What the split measures

Can a text encoder transfer to a new realization and description of a familiar combination? Can it also retrieve a **new combination of known factors**? The second question holds out the combination from both text pretraining and paired alignment. A difference between these strata cannot identify which stage benefited from exposure.

| Split | Groups | Texts per group | Use |
|---|---:|---:|---|
| ssl | 20,000 | 6 | Sample text only, with no tail removed |
| fit | 2,000 | 3 | Fit a linear map for each text style and anchor |
| val | 1,024 | 3 | Select ridge strength, views and model |
| test | 1,024 | 3 | Final evaluation after selection |

The generator samples 250,000 candidates with seed 20261222. It keeps at most four distinct active parameter draws per class, ignoring inactive parameters and the unused width of a step. Among classes with at least three draws it constructs 256 disjoint rectangles per evaluation split. Swap a single coordinate of two classes differing on at least two coordinates. Pick a diagonal at random for familiar classes. This yields 512 familiar and 512 novel queries with matched one-factor counts, even within each block. It favors combinations with adequate support. The resulting population is deliberately different from a random draw from the original generator.

Each familiar combination occurs in both fit and SSL. Neither contains a novel evaluation combination, even after dropping frequency-shift direction and merging reversal directions. Validation and test share no such class. Fit has one row per class, SSL has up to three. All realizations and active parameter keys are distinct. Similar shapes, repeated words, shared subcombinations and nuisance factors remain possible. Labels describe the generator. Noise can obscure them in the realized waveform.

## Files and provenance

- `manifest.json` pins SHA-256 file hashes, prompts and source by digest, model IDs and tokenizer revision. The reader checks the manifest against the digest in code before loading.
- `training/ssl.jsonl` contains only group IDs, format and role markers and the six texts. It is a projection of the SSL records. No signal, label, style target or paired example is supplied to neural training.
- `groups.jsonl` contains row indices local to each split, scope, block, active key, signal digest, factor codes, final texts and independently decoded tags. The six requested styles are technical, plain, concise, observational, conversational and analytical. Paired groups use the first three. These are prompt requests. Style separation is unverified.
- `anchors.npz` contains only paired data. Index `{fit,val,test}_{signal,mantis,fft}` by the local row number. Signals are univariate, 512 points, centered and standardized per row. MantisV2 is frozen, with no known text exposure, final CLS concatenated with the mean patch token (512 columns). FFT magnitudes omit DC (256 columns) and discard phase, so position and time direction can be ambiguous. All matrices use float32.
- `audit.json` reports token lengths, normalized and decoded coverage, overlap of eight-word spans with training and fit, nearest fit similarity, retained counts by factor and style, API token accounting and rejected duplicates. Attempt counts start at parseable verifier responses. Transport failures, formatting errors and discarded batches can incur cost without decoded rows.

Each code has five fields. A dash means absence, or clean/light Gaussian background. Trend a–h means linear rise/fall, accelerating quadratic rise/fall, sigmoid rise/fall, then peak/trough reversal. Oscillation s/w/t/d/g means sine, square, sawtooth, fading sine or growing sine with suffix l/m/h for low, medium or high frequency (boundaries 4.5 and 11 cycles). A sine frequency jump at the midpoint uses f+ or f-. Event p/q/r/s/t/u means positive/negative spike, step up/down or broad bump/dip. The event suffix and the volatility field use 1/2/3 for first, middle or final third. Background h/r means heavy Gaussian noise or random walk.

Luna paraphrases English feature lists without a split label. Haiku sees shuffled batches of completed captions and a common tag vocabulary, without the expected labels. Each retained caption must decode exactly, and its lowercase letters and digits must form a globally unique sequence. A second, conservative lexical check looks for conflicting or missing evidence, including reversal order, frequency and event signs. Within a class, lowercase English word sequences must differ by more than one insertion, deletion or substitution. Across classes, changing one word can legitimately change the label. Shared phrases and multiword near-duplicates remain possible. Deduplication is joint across splits, so a previously accepted wording can cause a later one to be regenerated. No group is dropped. During the additional screen existing slots were visited in test, validation, fit and SSL order. Replacements and outstanding slots were generated with additional syntax cues using the same factors and requested styles. The per-view `additional_style_cue` flag identifies that generation phase. The audit separates repairs of previously accepted text from first completions. This phase can be unevenly represented across strata, so check for style effects before interpreting differences. Filtering favors explicit, easy-to-decode language. Full verifier coverage does not establish error-free semantics, independent human review, or recoverability from every signal.

## Release 2.0 checks

Pinned manifest SHA-256 is `dedd873ca06b3005c91b58fed6f9fc8703d29179f92d0d04cd124045e63e748c`.

[Tested] All 132,144 retained descriptions had matching blind tag decodes. Each normalized string and each BERT token sequence occurs once. The longest sequence takes 49 tokens including special tokens. The additional screen replaced 19,527 initially accepted descriptions, including 17,866 one-word neighbors within a class. This is a filtering count, not an estimate of model errors. There were 9,665 SSL classes, 2,000 fit classes and 1,024 distinct classes in each evaluation gallery.

[Tested] Of the 1,536 test descriptions per scope, 110 familiar and 114 novel received extra phrasing cues. About 99.0% of familiar and 99.2% of novel test descriptions share at least one eight-word span with the combined SSL and fit texts. This is a test of combinations in a shared synthetic vocabulary. It does not measure transfer to a new language domain. Maximum correlation of a test signal with its closest fit neighbor was 0.989. Similar signals are possible despite exact deduplication.

[Tested] The frozen files were rechecked after all replacements, including 19,791 descriptions of reversals. In test, 536 familiar and 576 novel descriptions (out of 1,536 each) have a one-word neighbor from a different class in SSL or fit. These can be meaningful minimal contrasts. Neither scope has a one-word neighbor in its own class. The 64,085 distinct normalized historical strings checked had zero exact matches. This last check does not exclude shared phrases with historical data.

## Reporting

Use the full 1,024-row gallery within one split. Apply scope masks to query scores only. Every class has one candidate, so equal class weighting agrees with row weighting. Chance is 1/1,024 at rank one and 10/1,024 at rank ten. Report familiar, novel and pooled results. For uncertainty, resample matched blocks together across methods and report seed variation. Report zero paired neural examples, 2,000 fit pairs per map, 1,024 validation rows, zero calibration pairs unless separately used, and 1,024 final rows. Alternate styles and anchors reuse the same signal IDs.

A checkpoint trained on v1 can be evaluated for migration diagnostics. Only new training from the declared initialization on the v2 SSL split supports these exposure claims. Historical mixtures, counterfactual corpora and extra data require their own overlap checks. Avoid comparing a v2 score directly to historical v1 scores as an estimate of leakage.

## Run a new benchmark

Install the text benchmark dependency group from the [benchmark guide](../README.md). Download the public snapshot and check it without running a model. If you already have the snapshot, set `DATASET` to its root and run the last command offline.

```bash
DATASET=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("langotime/stable-ssl-losses-text-v2", repo_type="dataset", revision="1433a92c623a9dbdcee64042d7e7b496a4e2728d", token=False))')
export DATASET
python -c 'import os,pathlib; from benchmarks.text.dataset_v2 import load_dataset; rows,_=load_dataset(pathlib.Path(os.environ["DATASET"])); print({k:len(v) for k,v in rows.items()})'
```

Train and score validation with an existing preset. BERT-base initialization and tokenization are pinned to the release revision. For both training and extraction, `--cache-dir` selects the dataset cache. Set `HF_HOME` for the BERT model and tokenizer before priming their cache. Use `--offline` once all inputs are cached.

```bash
python -m benchmarks.run text --preset global-anchors --arm text-sigreg-g2-s42 \
  --dataset-v2 "$DATASET" --output validation.json --save-checkpoint-dir checkpoints/v2
```

Add `--dataset-v2-test` only for a final run with selected settings. The runner trains a fresh model on each invocation. Keep output paths distinct. Without an explicit path the CLI fetches the pinned v2 base. Custom local corpora require `--corpus-path`. Keep custom corpus and anchor arguments separate from Dataset v2. Six source captions support sampling eight augmented views by cycling a shuffled caption order, including the preset's two global crops.

The [evaluation module](paired_v2.py) uses the technical and plain requests. The third view is available for a separate diagnostic. It records the matched untrained text control, training-only TF-IDF, representation geometry, technical-to-plain retrieval, and separate text-to-anchor maps. For each map use L2-normalized rows and an intercept. Choose the first ridge penalty maximizing validation CSLS recall at ten among 0.1, 1, 10, 100 and 1,000. CSLS uses the ten nearest neighbors on each side of the current gallery, so scores depend on the query batch. Raw cosine is a sensitivity check with the same map. Per-query credits follow group order for paired resampling.

With one target per row, if b candidates are strictly better and t tie with the target, the tied group has min(t, max(0, k − b)) slots. Under uniform tie-breaking each candidate gets this count divided by t. The [Lean lemma](../../lean/StableSSL/TieCredit.lean) formalizes the implication from equal inclusion probabilities and the slot count. These retrieval diagnostics alone cannot establish a claim about global geometry, signal identifiability or performance across seeds.

## Rebuilding the text matrix

The [resolved matrix](../configs/text_v2.json) maps the 175 active text configurations in the archive at `776ff80` to fresh training. The 16 superseded scratch runs stay retired. These are reconstructions on a different distribution. Each encoder starts from random initialization or the pinned Google BERT weights. No historical SSL weights are used. Replaying these results does not identify the effect of historical contamination.

Run a subset with a separate output directory per worker, the exact revision used to build the worker and a local snapshot of Google BERT. A restart must reuse the same inputs and paths.

```bash
export OUT="${OUT:-./text-v2-output}"
python -m benchmarks.text.refresh --dataset "$DATASET" --revision "$(git rev-parse HEAD)" \
  --output "$OUT" text-angular-mmd-vs-wristband/warm-ang-mmd-bn-b128-s42
```

The [supplemental release](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-v2/tree/0a4198315f2f676e98973e3d345c2d6e9c6a687e/supplement) preserves the base files. For the 32 long mixture runs, also download the supplemental training file and verify it independently. Append `--supplement "$POOLS" --supplement-sha "$SHA256"` to the training command for the corresponding matrix entry.

```bash
POOLS=$(python -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("langotime/stable-ssl-losses-text-v2", "supplement/pools.jsonl", repo_type="dataset", revision="0a4198315f2f676e98973e3d345c2d6e9c6a687e", token=False))')
SHA256=911ef8ef585cf08b378637acd832c6b7808d8f2e457d7a888a2da4c28037bf2f
export POOLS SHA256
python -c 'import os,pathlib; from benchmarks.text.dataset_v2 import digest; assert digest(pathlib.Path(os.environ["POOLS"])) == os.environ["SHA256"]'
```

[Tested] All 38,400 extra groups have two distinct retained views with matching blind decodes. Combined with the base, 208,944 normalized strings and BERT input sequences were distinct. Supplemental groups share no active key or signal digest with the base and no coarsened factor combination with validation or test. Every planned group was retained. The [audit](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-v2/blob/0a4198315f2f676e98973e3d345c2d6e9c6a687e/supplement/audit.json) reports decoded attempts by intervention axis. Counts include multiple candidates for some slots. Missing and malformed responses do not enter the denominator.

| Training pool | Groups | Decoded attempts | Kept views | Classes | Clean or light background |
|---|---:|---:|---:|---:|---:|
| All-axis twins | 9,600 | 31,657 | 19,200 | 5,842 | 2,636 |
| Three-axis twins | 9,600 | 30,779 | 19,200 | 5,492 | 2,654 |
| Single examples | 9,600 | 31,554 | 19,200 | 6,038 | 2,619 |
| Generic mixture | 9,600 | 33,308 | 19,200 | 5,142 | 5,678 |

[Tested] Of 3,072 test captions, 3,040 share an eight-word span with the supplement and 112 have a one-word neighbor in a different class. Corresponding validation counts are 3,045 and 135. Neither split has a one-word neighbor in the same class. The supplement uses the base screening rules and favors explicit wording. No independent human audit was performed. Cross-pool changes include exposure to the base, class frequencies and style diversity.

For step zero run with a fresh output directory and `--control initial` or `--control random`. The matched control uses the same architecture and seed. The random control bypasses pretrained weights.

- The 58 pre-release warm starts reconstruct 1,000 updates, 100 warmup steps, AdamW with backbone and auxiliary learning rates 0.00003 and 0.0003 and weight decay 0.05. The masked-language control samples a single uncropped text and applies 15% BERT masking. The historical eight-view setting applied to SSL only. The tied prediction head is part of private recovery state and excluded from exported encoders.
- The 36 long scratch runs use 20,000 steps, 1,000 warmup steps, two full captions, 10% masking, learning rate 0.0003 and weight decay 0.05. Both pre-release series use the original zero-based cosine schedule, which approaches zero at the last update. Later public runs use the 5% cosine floor. Preserve the distinction between two global crops and the anchor count used inside each loss, including two anchors for half-range SIGReg.
- The two historical Euclidean regularizers reuse the unbiased, nonnegative half-range Epps–Pulley statistic per view on raw projections. The fixed-scale variant uses the mean statistic times 128 with squared invariance error. The logarithmic variant uses the mean of log-regularized statistics with the spherical coherence term. They are benchmark controls.
- Each two-step twin window draws the same primary rows and secondary pairs across placement variants. Each batch receives 32 or 64 secondary rows. Within-batch placement takes half the pairs at each step. Adjacent placement takes one member of every pair at each step. Caption choices and masks follow the member across placements. Dropout can differ. Singletons and generic examples come from separate pools. The supplemental pools have two styles versus six in the base corpus, and the distributions of classes and backgrounds vary across pools. Restrict comparisons accordingly.
- The sampler and learning rate are deterministic functions of config and step. The worker writes atomic private recovery files and separate sanitized snapshots. Use one writer per output. Resume only trusted local training state. Each final bank stores float32 values from mixed-precision inference for three separate views per split, including blocks 4, 8, 12 and the projection when present. Labels, anchors and held-out texts never enter the optimizer.

### Replay the public release on CPU

[Checkpoints](https://huggingface.co/langotime/stable-ssl-losses-text-checkpoints-v2/tree/e6c7df3386ec51da812ad7c10278af65491cc11c) · [Embedding banks](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings-v2/tree/df05720b6c4566dd4017dd84ce23968828929237) · [All 181 records](https://huggingface.co/datasets/langotime/stable-ssl-losses-text-embeddings-v2/blob/df05720b6c4566dd4017dd84ce23968828929237/manifest.json)

The model and dataset repositories share the same manifest. The [release pins](../manifests/artifacts.json) bind both full revisions and the manifest SHA-256. The public bank loader downloads the pinned base for group order. A text bank has a separate tensor for each split, view and layer. View 0 is technical, 1 plain and 2 concise. The shared `ordered_group_ids_sha256` field in the release manifest hashes ordered group keys as UTF-8 with one newline per key. The catalog separately checks the standard indexed sample digest over the same keys. Controls are available under `controls/` in that manifest.

```bash
python -m benchmarks.examples.cpu_analysis --experiments text-scratch-20k-ln --max-runs-per-exp 1
```

```python
from benchmarks.bank import load

h = load("text-scratch-20k-ln/base-20k-sph-log-swd-s42")
assert h.split_name == "track-b-v2"
assert h["test.0.layer12"].shape == (len(h.ids("test")), 384)
```

The CPU example reports the original grid, the extended technical-to-Mantis score, the chosen penalty and a boundary flag. Both grids use validation only for selection. The training CLI keeps the original grid for compatibility. For sensitivity see [the validation curves](../reference/text_v2_sensitivity.csv). Set `STABLE_SSL_CACHE_DIR` to select a cache and pass `offline=True` to `load` once the files are cached. The base archive combines all splits. Only SSL views enter training. Validation is the default evaluation target and test scoring requires an explicit choice in the training CLI.

For a fresh extraction use `python -m benchmarks.extract text --batch-manifest items.json`. Each list entry supplies `checkpoint_dir`, a new `output_dir`, `checkpoint_sha256` and `config_sha256` from the pinned checkpoint. Use the matching files under the same step directory. CUDA follows the original mixed-precision export. CPU extraction uses full precision and need not reproduce the published bank bytes.

### Replay a finished local run on CPU

The [rebuild results](results-v2.md) list SHA-256 digests for each bank and final model. The following example uses the directory written by the training command above. It does not load weights or require PyTorch. For the v2 archive set `TRAIN_REVISION` to `0cb4df0a152f25c32b0fa3db0197ab57938ba735`. For a new local run use the revision supplied when training. Keep the full per-query credits for matched comparisons.

```bash
export DATASET OUT
export TRAIN_REVISION="${TRAIN_REVISION:-$(git rev-parse HEAD)}"
python - <<'PY'
import json
import os
from pathlib import Path
from benchmarks.text.dataset_v2 import load_dataset
from benchmarks.text.replay import score_local

name = "text-angular-mmd-vs-wristband/warm-ang-mmd-bn-b128-s42"
config = json.loads(Path("benchmarks/configs/text_v2.json").read_text())[name]
rows, anchors = load_dataset(Path(os.environ["DATASET"]))
scores = score_local(
    Path(os.environ["OUT"]) / name, rows, anchors, config,
    os.environ["TRAIN_REVISION"], name, extension=None,
)
print(scores["technical_to_mantis"]["r_at_10"])
PY
```
