# Track B Dataset v2

Use this joint release for new synthetic time-series and language experiments. The release is distributed separately from Git. Downloading the historical text-eval-v1 files or rescoring their embeddings cannot reproduce it. Obtain the complete directory from the maintainer and keep the manifest intact. Never pass the mixed groups file to a trainer.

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

Install the text benchmark dependency group from the [benchmark guide](../README.md). Set `DATASET` to the extracted release directory. Check the release without running a model.

```bash
python -c 'import os,pathlib; from benchmarks.text.dataset_v2 import load_dataset; rows,_=load_dataset(pathlib.Path(os.environ["DATASET"])); print({k:len(v) for k,v in rows.items()})'
```

Train and score validation with an existing preset. BERT-base initialization and tokenization are pinned to the release revision. Use `--offline` when it is cached locally.

```bash
python -m benchmarks.run text --preset global-anchors --arm text-sigreg-g2-s42 \
  --dataset-v2 "$DATASET" --output validation.json --save-checkpoint-dir checkpoints/v2
```

Add `--dataset-v2-test` only for a final run with selected settings. The runner trains a fresh model on each invocation. Keep output paths distinct. The default historical route is unchanged. Do not combine the new flag with v1 corpus or anchor arguments. Six source captions support sampling eight augmented views by cycling a shuffled caption order, including the preset's two global crops.

The [evaluation module](paired_v2.py) uses the technical and plain requests. The third view is available for a separate diagnostic. It records the matched untrained text control, training-only TF-IDF, representation geometry, technical-to-plain retrieval, and separate text-to-anchor maps. For each map use L2-normalized rows and an intercept. Choose the first ridge penalty maximizing validation CSLS recall at ten among 0.1, 1, 10, 100 and 1,000. CSLS uses the ten nearest neighbors on each side of the current gallery, so scores depend on the query batch. Raw cosine is a sensitivity check with the same map. Per-query credits follow group order for paired resampling.

With one target per row, if b candidates are strictly better and t tie with the target, the tied group has min(t, max(0, k − b)) slots. Under uniform tie-breaking each candidate gets this count divided by t. The [Lean lemma](../../lean/StableSSL/TieCredit.lean) formalizes the implication from equal inclusion probabilities and the slot count. These retrieval diagnostics alone cannot establish a claim about global geometry, signal identifiability or performance across seeds.
