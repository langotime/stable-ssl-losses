# Shared matching on text. What happens to the training signal?

**[Tested]** We varied the number and composition of views, pooling rule and distribution test. Our primary evidence is the training trajectory. **All retrieval is preliminary.** No recommendation or choice of objective, architecture, training schedule or loss hyperparameter follows from test scores.

[Rank and gradient traces](dynamics.csv) · [Historical v1 scores and checkpoint hashes](v1.csv) · [Synthetic checks](synthetic.json) · [Secondary filtered diagnostic and training details](filtered.md)

## When did rank fall?

**[Tested]** For the 12-layer, width-384 BERT-small trained from scratch at batch 32 with mixed crops, the original SG's encoder rank initially increased. The mean rank across two seeds rose from 3.9 to 8.7 by step 100. By step 500 it had fallen to 1.54 and 1.62 in the two runs. Projector rank at that point was 1.14 and 1.02. Seed 43 rose to 2.8 by step 1,500 and remained well below its step-100 value. These are measurements on a fixed 128-item training probe.

Values are means across seeds except for the two individual encoder ranks at step 500. Late measurements average the last 100 steps. For independent, zero-mean unit views, expected Q is 0.125 with eight views and 0.5 with two. Both energy and length depend on view count. Compare agreement via the [cosines](dynamics.csv).

| Scratch LN | Encoder rank at 100 | At 300 | At 500 (42 / 43) | At 1,500 | Projector rank at 1,500 | Late Q, all views | Late mean length |
|---|---:|---:|---:|---:|---:|---:|---:|
| SG, 2 global + 6 local | 8.7 | 3.7 | 1.54 / 1.62 | 2.2 | 1.3 | 0.381 | 0.522 |
| SG, 8 global | 4.6 | 1.6 | 1.49 / 1.72 | 1.6 | 1.0 | 0.389 | 0.528 |
| SG, 2 global | 12.1 | 12.7 | 11.17 / 7.91 | 15.6 | 8.3 | 0.587 | 0.757 |
| PairSG | 12.2 | 9.6 | 10.34 / 3.98 | 10.9 | 7.2 | 0.168 | 0.398 |
| Shared SWD | 10.8 | 9.1 | 11.01 / 11.02 | 12.7 | 5.4 | 0.484 | 0.678 |
| Pair Shared SWD | 12.8 | 8.0 | 8.04 / 4.71 | 8.3 | 4.2 | 0.131 | 0.356 |
| MMSE-LW | 7.0 | 42.5 | 43.10 / 42.31 | 41.4 | 101.6 | 0.508 | 0.712 |
| CC-PR | 16.5 | 40.6 | 36.54 / 37.20 | 45.2 | 88.4 | 0.398 | 0.627 |

**The all-view energy does not approach zero as rank falls.** From the first to the final 100 steps of mixed-crop SG, Q rose from 0.275 to 0.381. The mean centroid gradient norm declined from 0.168 to 0.081. The raw projector output gradient dropped from 0.0108 to 0.000252, and the pooled encoder output gradient from 0.00594 to 0.0000168, about 350-fold. The simple explanation that EP is stationary at zero cannot account for these batch averages by itself. The [normalization identity](../../../docs/losses/shared-gaussianization.md#pairsg-shared-swd-and-pair-shared-swd) shows how a gradient can be lost when it is radial. We did not record the per-row angles and norms needed to establish that cause.

**Pairwise energy alone can hide disagreement.** Over the final 100 scratch steps, Pair Shared SWD’s tested pair energy was 0.503, close to the independent-direction reference of 0.5. Global–global, global–local and local–local cosine means were only 0.010, 0.007 and 0.007. For Shared SWD they were 0.791, 0.464 and 0.343. Final encoder ranks differed between seeds for PairSG (15.9 and 5.9) and Pair Shared SWD (11.4 and 5.2). For seed 43, projector rank dropped from 9.78 at step 100 to 1.61 at step 500 with PairSG and from 14.17 to 1.85 with Pair Shared SWD. Across all 1,500 updates per seed, [gradient clipping](results.csv) affected about 18% of mixed SG updates, 78% for PairSG and 91% for Pair Shared SWD. These observations leave sampling noise, clipping, update scale and view agreement entangled. Two globals also mitigated the rank drop with the original test. Using eight globals did not.

**Warm starts separate projector and backbone behavior.** With mixed-crop SG, warm LN projector rank fell from 24.0 to 3.3 by step 100 and ended at 5.6. The encoder rose from 23.0 to 45.0. With BN the projector ended at 19.2 and the encoder at 45.1. The two training probes show why a low-rank head alone cannot diagnose encoder collapse.

### Cost

Each job used one H100. We averaged the per-run median step times and peak allocations across the two seeds except for enumeration, which used one seed. Warm LN SG took 101.9 ms per step and 21.9 GiB peak allocation. The three new eight-view variants ranged from 100.9 to 101.5 ms at the same rounded memory use. Two globals took 35.6 ms and 6.7 GiB. For warm LN seed 42, enumeration of all 28 edges cost 155.6 ms for EP and 106.4 ms for SWD. Both used 21.5 GiB, comparable to the one-edge versions for that seed. Scratch SG took 24.6 ms at 3.2 GiB. Sampling one pair still incurs the cost of encoding all views.

The retained reruns covered 58,000 updates in 1.80 H100 hours including setup, evaluation and verification. Including the first pass, the total was 116,000 updates and 3.38 H100 hours of container time for this experiment only, excluding all historical runs. Every recorded step loss and filtered hit vector matched the corresponding first execution. Only timing and peak allocation differed among the original fields. Before promoting each staged bundle, the job wrapper recomputed the SHA-256 digest of every file listed in its checksums manifest on the destination volume. This check and container timings come from private job logs, separate from the CSV aggregation. On a separate CPU machine, all 56 canonical triples and 56 secondary triples matched their saved scores exactly. Across 112 canonical RankMe measurements the maximum absolute difference was below 6 × 10⁻¹³. We separately compared every frozen matrix to its pinned source and the ordered text hashes of all 2,304 diagnostic rows per bundle to the selected source prompts. Reloading the pilot checkpoint also reproduced both encoder and projector vectors on a test batch with relative L2 differences below 0.000002 and encoded two new inputs offline.

## Scope

The first experiment retained per-step diagnostics and query hits but no model files or raw representations. We reran the same 50 seeded training runs (26 configurations) and six step-zero controls with full inference checkpoints. These are fresh executions of the same two seeds. They do not add independent training seeds. The archived code includes the [runner](../../examples/shared_text.py), [checkpoint and export](../../examples/shared_archive.py), [offline replay](../../examples/shared_replay.py) and [aggregate analysis](../../examples/shared_v1_report.py).

### What changed relative to historical training?

- Both use the pinned 20,000-row corpus. The historical benchmark reserved the last 512 rows and used 19,488. The new runs retained the same 11,041 filtered and deduplicated rows as the first ablation. The exact filtering rule is [documented here](filtered.md#training). Restoring the evaluation protocol does not restore the old training population.
- Per run, BERT-base saw 128,000 sampled items in 1,000 updates and BERT-small saw 48,000 in 1,500 updates. These are the historical step and batch budgets. The same budget revisits a smaller pool more often. A two-global control sees fewer tokens. The eight-global control sees longer spans. Paired methods still encode all eight crops. The scratch peak rate is 0.0003 with 10% warmup. The retracted 0.001 scratch runs are excluded. [Full optimizer and crop settings](filtered.md#training).
- No paired neural training or calibration. Ridge is fitted separately for each model and split. Selection of the ridge penalty uses the historical validation procedure. The test sets are read out at the end. These data are descriptive, including the follow-up enumeration of all edges on one seed.

### Trajectory definitions

RankMe measures the effective rank of uncentered embeddings. At step zero and every 100 steps we passed a fixed probe of 128 training first views through the encoder and projector in evaluation mode. RankMe here is bounded by 128. The final v1 rank columns instead use the 1,024 canonical A test texts. The secondary diagnostic uses yet another population. Compare ranks only within one probe.

Each nonzero row of [dynamics.csv](dynamics.csv) aligns the rank after the update with means from the 100 steps ending there. The columns cover squared centroid length Q, length, actual tested energy, three within-item cosine groups and the norms of gradients at the unscaled centroid, raw projected views and pooled encoder output. The [measurement definitions](filtered.md#follow-up-and-measurements) also explain the normalization used for all-edge gradients. Rank probing is outside the step timer. The peak allocation includes any probes during training and excludes the post-training archive export.

## Historical reference, preliminary

Use [text-eval-v1](../../splits/text-eval-v1.jsonl.gz) in full, in the original order, with [the existing fp32 extraction path](../../extract.py) and [historical CPU scoring](../../examples/cpu_analysis.py). Both cross-modal splits use 2,000 fit, 1,024 validation and 1,024 test pairs. Text retrieves time series after ridge. Pure text retrieves A unseen lexical descriptions from A seen descriptions for the same 1,024 objects. It is distinct from the final 512 training-corpus rows. Chance Recall@10 is 0.98% on all three tasks.

As a compatibility check, the offline scorer reproduced all three published scores for each of the earlier [warm SG runs](../text-paramfree-sweep/summary.md) with LayerNorm and BatchNorm, using their original fp32 embedding bank. All 13 ordered-sample hashes matched. This checks the scorer and row manifest. It cannot validate the benchmark design.

On A, validation and test share 176 exact strings affecting 298 test rows. No exact time-series vector duplicates were found between those partitions. The effect on rankings is unknown. Keeping those rows is intentional for historical replay. No v2 changes are applied. Comparing case-folded, stripped training descriptions from all six source descriptions per item with the v1 prompts gives 410 exact matches among 2,000 A fit rows and 280 among 1,024 A seen queries. There are no such matches for either canonical cross-modal test set or for A unseen lexical targets. This checks exact strings only. Cross-register scores can reflect familiarity with the query register.

The [filtered comparison](filtered.md) keeps 512 fit, 128 validation and 256 test rows per split. Its pure-text task uses 256 held-out corpus pairs. Chance Recall@10 is 3.91%. Different gallery sizes, queries, training overlap, fitting budgets and extraction precision prevent a direct attribution of score differences to any single change.

## Checkpoint reuse

Each private bundle contains the full fp32 backbone and projector state, BatchNorm buffers when applicable, local tokenizer, model and training configuration, ordered sample manifest, checksums, frozen anchor matrices and the 13-split embedding bank. It includes layers 4 and 8 on the two canonical test splits and final CLS and projector outputs throughout. Diagnostic embeddings include source indices and ordered text hashes. Each export reloaded the checkpoint and checked every parameter and buffer for exact equality. The checkpoint supports fresh inference. It excludes optimizer state. No weights, source prompts, per-query hits or raw embeddings are tracked in Git.

From a checkout with the analysis dependencies and an unpacked bundle at `$bundle`, use

```bash
python -m benchmarks.examples.shared_replay "$bundle"
python -m benchmarks.examples.shared_replay "$bundle" --diagnostic
```

With the text dependencies installed, new objects can be encoded without a network connection.

```python
import torch
from transformers import AutoTokenizer
from benchmarks.text.model import load_text_encoder_safetensors

def encode(bundle, texts):
    tokenizer = AutoTokenizer.from_pretrained(bundle / "tokenizer", local_files_only=True)
    encoder = load_text_encoder_safetensors(bundle, device="cpu").eval()
    batch = tokenizer(texts, padding=True, truncation=True,
                      max_length=encoder.cfg.max_length, return_tensors="pt")
    with torch.inference_mode():
        return encoder(batch["input_ids"], batch["attention_mask"])
```

The function accepts a bundle path as `pathlib.Path` and returns the pooled encoder output and raw projector output before unit normalization. Ridge maps are refitted during scoring. To reproduce the runs, use the [retraining loop](filtered.md#reproduction), then run `python -m benchmarks.examples.shared_v1_report "$out/bundles" "$out/report"`. Replay and inference are separate operations.
