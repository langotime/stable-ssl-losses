# Training heads and downstream text geometry

See [the study and its hypotheses](https://github.com/langotime/stable-ssl-losses/issues/40).

### A. Score encoder trajectories

Run the audit on verified analytical-projector snapshots from 73ca6f4 (A) or the matched training below (B). For each cohort keep separate source, metric and prediction directories. Run the early audit, freeze predictions, then complete training if applicable, run the full audit and evaluate. Keep the same evaluator revision across both phases.

```bash
python -m benchmarks.text.gradient_audit --dataset-v2 "$DATA" --source "$SOURCE" --metrics "$METRICS" --cohort A --phase early
# Repeat with --phase full after prediction
```

At every saved step measure raw cosine retrieval in both directions on development, per-factor margins, positive similarity, entropy rank of the centered singular spectrum and RMS change of the cosine Gram matrix. Four common unit output probes isolate variation across examples of the head's backpropagated gradient direction at fixed evaluation statistics. For BatchNorm also differentiate one output row using statistics of the diagnostic batch and record how much reaches other rows. Early evaluation-mode BatchNorm still reflects its initial running statistics. The single-row cross norm aggregates all 511 other rows in the diagnostic batch. Frozen BatchNorm alone acts affinely. These probes isolate the head. They omit the loss gradient and optimizer.

A separate first-step check compares the reduction of mean softplus of negative development margins against the negative dot product of its initial gradient and the observed parameter change. No optimizer reconstruction or prediction of unknown updates is implied. For the label-free comparison use 256 training rows and the first two views per row. Freeze the hardest other plain-view neighbor of each first view under the initial encoder and a random derangement. Both may be false negatives. Only final snapshots get held-out retrieval, including a secondary whitening readout fitted on 512 training views with shrinkage in 768 dimensions. This readout is sensitive to the shrinkage estimate. Historical weights and previous v2 results are known, so A is exploratory. No time series enter this experiment.

### Controlled paraphrase gallery

[Our formulation] [gradient_gallery.py](gradient_gallery.py) constructs English text only. Each split contains eight disjoint blocks of 32 meanings. Within a block all five factors vary independently over two choices each. Each meaning has one technical and one plain description, and five reciprocal foils, one per factor. Foils change exactly one fact. Clause choice, order and sentence boundaries vary independently across descriptions, so wording can change as well. No index or factor code enters the text.

Using the [Track B codes](dataset-v2.md), choose a trend pair (linear, quadratic, sigmoid or reversal), a frequency contrast (slow versus fast sine or square wave) and an event contrast (middle spike or step, positive versus negative). Even sums of the three zero-based choice indices define development blocks, odd sums define held-out blocks. Every block crosses these choices with early versus late volatility bursts and strong Gaussian noise versus a random walk. This preserves all single-factor and two-factor frequencies across splits. The splits use separate clause banks and can share words. The generator reads no corpus files. No paired signals are used.

[Tested] The offline audit against all 132,144 Dataset v2 descriptions found zero matching complete tuples, normalized texts, BERT token sequences or neighbors within one word edit. All 1,024 new descriptions have distinct normalized and tokenized forms. The longest takes 70 BERT tokens including special tokens. Lowercase alphanumeric word sequences share no contiguous eight-word span across the new splits. Of the development descriptions, 78 technical and zero plain share such a span with v2. Neither held-out register shares one. Mean token counts for technical and plain descriptions are 50.5 and 56.1 on development and 58.1 and 62.8 on held-out data. Style and length can therefore affect scores.

[Tested] A lexical control using cosine between raw lowercase word counts with pessimistic ties places the correct candidate first for 5/256 technical queries and 1/256 plain queries on development, then 0/256 and 2/256 on held-out data. This audit does not rule out lexical shortcuts.

All five factors are active together, whereas v2 has at most four. This deliberately tests dense combinations with controlled phrasing. It changes both the composition and the language distribution. Code-level checks establish clause coverage, without independent human verification of interpretation. Block resampling describes variation across these combinations conditional on the shared vocabulary and fixed candidate set. It cannot establish generalization to independent authors, real signals or new domains.

### Stage B · matched text training

Use the verified Dataset v2 release, the pinned local BERT cache and the text dependency group. Set `STUDY_COMMIT` to the source revision and keep it unchanged across restarts. Run one writer per seed (74, 75, 76), using the same output directory. Complete the early phase for all three seeds before the development review. Start the full phase only after that review. A CPU smoke run adds `--smoke` to both commands and uses a separate output directory, a tiny random encoder, batch size 4 and steps 1 and 2.

```bash
python -m benchmarks.text.gradient_train --dataset-v2 "$DATA" --output "$OUT" --seed 74 --phase early
# After development review
python -m benchmarks.text.gradient_train --dataset-v2 "$DATA" --output "$OUT" --seed 74 --phase full
```

Training reads only the hash-checked `training/ssl.jsonl`. All nine heads take raw last-layer CLS, use bias-free hidden linear maps and end in a biased 256-dimensional affine readout. Compare a single readout, two or three affine maps, and one 2048-wide hidden layer with GELU, LayerNorm, BatchNorm, LayerNorm then GELU or BatchNorm then GELU. The ninth head reduces the LayerNorm–GELU width to 512. Reuse the historical two-hidden-layer 2048-wide LayerNorm–GELU run for a retrospective depth comparison. Initialization is isolated from dropout and crop generation. The six equal-width one-hidden-layer heads start with identical linear weights for a given seed. BatchNorm sees all eight views of all 128 examples jointly, once per update. The shared schedule compares performance under one optimizer setting and may favor particular head scales.

The analytical projector training loop supplies the exact sample order, masking, replay, eight-view MMSE-LW and AdamW schedule. The step-32 pause preserves the 100-step warmup and 1000-step horizon. Each `runs/{seed}-{arm}` directory holds `partial.json` at the pause, then `run.json` at completion, including parameter counts and digests for sanitized snapshots. Keep `resume.pt` private. It records parameters, buffers, optimizer, CPU and GPU random states and step. The step and seed reconstruct the learning rate, permutations and crop masks. Rerun the same phase after interruption. Completed trajectories are reused.

### C. Forecast final retrieval from early scores

Run each cohort separately. Use the same audit output directory for both stages of a cohort. Save the forecast before scoring later checkpoints. Archive its digest with the run to preserve the sequence of events.

```bash
python benchmarks/text/gradient_compare.py --metrics "$METRICS" --output "$OUT" --cohort B --phase predict
# Complete the audit through step 1000, then run
python benchmarks/text/gradient_compare.py --metrics "$METRICS" --output "$OUT" --cohort B --phase evaluate
```

Use `--cohort A` for the retrospective comparison. The standard-library script reads only steps 8 and 32 for all nine configurations and seeds 74–76 in `predict`. It saves scores, descending ranks and input file hashes in `B-predictions.json`. Evaluation checks that file against the early inputs before reading step 1000 and writing `B-evaluation.json`. Changed outputs require a fresh directory. The procedure relies on the audit for checkpoint verification and consistent block order.

The primary predictor ranks configurations by the step-32 development margin averaged over five single-factor alternatives. Compare against development mean reciprocal rank (MRR) and two self-supervised training margins using fixed nearest and random competitors. Report the same four step-8 predictors as references. No predictor uses a recorded future update. Assess held-out MRR and recall at one separately for each seed and cohort. A uses historical models. B uses new configurations with the same seed numbers, so it tests transfer to new heads with limited evidence about unseen seeds.

Report Spearman correlation with average ranks and the fraction of correctly ordered pairs. A predicted tie earns half credit. Report and exclude tied outcomes from pair accuracy. Undefined scores are JSON `null`. Repeat within the six historical projections (excluding both identity controls and the MLP) and the three new affine heads. Emphasize paired effects for the latter, where only three pairs exist.

In A, also compare random projections across the three seeds separately at ranks 137 and 161. Changing the seed also changes training randomness. This comparison cannot isolate the projection draw.

For B, each contrast subtracts the second configuration from the first within each seed. Compare affine depth, activation, normalization and hidden width. Report retrieval fractions, the overall cosine margin and the five factor margins (indices 0–4 denote trend, wave, event, volatility and background noise). The 95% percentile intervals enumerate the paired bootstrap distribution of eight equally weighted query blocks, preserving the gallery and both retrieval directions. The intervals condition on the fitted models, seed and gallery. With only eight blocks they are descriptive and omit variation from retraining or replacing the gallery.
