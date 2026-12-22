# Can pair pooling or a different Gaussian test rescue text training?

**[Tested]** On this 11,041-item corpus, both changes can help the original Shared Gaussianization (SG) under LayerNorm. Neither reliably recovers strong text representations at this budget. **Keep MMSE-LW and CC-PR as text baselines.** Of the new objectives, keep Shared SWD as an experimental alternative under LayerNorm. PairSG provides a stochastic pair control. Pair Shared SWD is a diagnostic control with no consistent advantage. Two global crops are a much cheaper SG control for warm starts.

[Per-run scores, ranks, clipping, tokens, timing and memory](results.csv) · [Paired differences and 95% intervals](contrasts.csv) · [Training diagnostics every 100 steps](trajectories.csv) · [Synthetic controls](synthetic.json)

## Retrieval and rank

Each cell gives Recall@10 in percent for **text → time series A / B / text → text**. The last column gives effective rank for **backbone / projector** on the scratch holdout. Values average seeds 42 and 43. Each gallery contains 256 candidates, chance 3.91%. These are new filtered galleries. A contains repeated content across ridge fitting and test. Neither split establishes transfer to new semantic patterns. The two training seeds sometimes differ by more than 20 points, beyond what query intervals capture. See the [split audit](#split-audit) before interpreting absolute scores.

| Objective | Warm LN | Warm BN | Scratch LN | Scratch rank |
|---|---:|---:|---:|---:|
| Before training | 14.5 / 60.5 / 19.5 | 14.5 / 60.5 / 19.5 | 24.4 / 36.9 / 42.6 | 4.7 / 4.8 |
| SG, two global + six local | 49.8 / 55.9 / 90.8 | 80.7 / 77.5 / 100.0 | 8.8 / 5.7 / 10.4 | 2.3 / 1.3 |
| SG, two global | 60.0 / 60.0 / 97.5 | 92.4 / 80.7 / 100.0 | 23.2 / 14.3 / 22.7 | 19.9 / 8.6 |
| SG, eight global | 47.5 / 52.9 / 89.8 | 84.0 / 74.6 / 100.0 | 7.2 / 3.9 / 15.2 | 1.7 / 1.0 |
| PairSG | 59.0 / 61.5 / 95.9 | 83.4 / 82.8 / 100.0 | 18.0 / 17.8 / 15.4 | 13.0 / 7.6 |
| Shared SWD | 69.9 / 64.3 / 100.0 | 86.1 / 78.1 / 100.0 | 25.8 / 18.0 / 57.2 | 16.0 / 5.6 |
| Pair Shared SWD | 61.1 / 63.3 / 90.0 | 83.8 / 81.6 / 100.0 | 15.4 / 21.3 / 6.4 | 10.0 / 4.3 |
| MMSE-LW | 99.2 / 81.2 / 100.0 | 98.8 / 82.4 / 100.0 | 96.9 / 41.8 / 100.0 | 54.5 / 161.1 |
| CC-PR | 96.5 / 77.9 / 100.0 | 98.0 / 84.2 / 100.0 | 92.6 / 40.4 / 100.0 | 61.9 / 121.1 |

## Which change helped?

Effects are in percentage points (pp) with paired 95% query bootstrap intervals in brackets. Each pair of estimates follows seed order 42, 43. Unless stated otherwise the reference is SG with two global and six local crops. Late diagnostics average the last 100 steps across the two seeds.

**Warm-start LayerNorm.** Keeping the centroid and replacing EP by SWD raised split A by 16.8 pp [10.5, 23.4] and 23.4 pp [16.0, 31.2] for seeds 42 and 43 respectively. Keeping EP and sampling pairs raised A by 10.2 [3.1, 17.2] and 8.2 [0.4, 16.0]. PairSG on B changed by +13.7 and −2.3 pp. Changing both components gave −0.4 and +23.0 pp on A. The interaction on A was −27.3 [−36.7, −18.0] and −8.6 [−19.1, 1.6] pp. There is no reliable additive bonus. Shared SWD beat two-global SG on A by 4.7 [−2.3, 11.7] and 15.2 [8.2, 21.9] pp. Against the pretrained model, its B gains were 7.4 [0.8, 13.7] and 0.0 [−6.7, 6.6] pp.

**Warm-start BatchNorm.** Using the original loss on two globals gained 11.3 [6.6, 16.0] and 12.1 [7.0, 16.8] pp on A. This exceeded every new variant on A in each run. Shared SWD trailed this cheaper control by 6.6 [3.1, 10.5] and 5.9 [1.2, 10.2] pp. PairSG raised B by 4.3 [−1.2, 9.4] and 6.2 [0.8, 11.7] pp. Eight global crops increased late all-view energy from about 0.58 to 0.83, with gains of 2.0 and 4.7 pp on A. B fell by roughly three points in both seeds, with both intervals spanning zero. Removing local crops alone is insufficient. The two-view control also changes the number of descriptions, the number of tokens, and which representations interact in BatchNorm.

**From scratch, batch 32.** With a peak learning rate of 0.0003 and 10% warmup, SG gave projector ranks 1.04 and 1.53. Even eight globals gave near-unit ranks. Shared SWD improved A by 18.8 [13.3, 24.2] and 15.2 [9.0, 21.9] pp, yet on B both checkpoints lagged their own random initialization by over 17 pp. On A the same comparison with random initialization gave +3.5 [−3.9, 10.9] and −0.8 [−8.2, 6.25] pp. Much of the cross-modal improvement comes from SG deterioration. On pure text Shared SWD gained 0.8 [−7.0, 8.6] and 28.5 [20.7, 36.7] pp over initialization. Even MMSE-LW gained only 5.1 [−2.3, 12.9] and 4.7 [−3.5, 12.9] pp over initialization on B. PairSG improved B by 14.8 and 9.4 pp, while its A effect changed from +19.5 to −1.2 pp. The two-global SG control gave higher mean backbone rank than either change. High rank alone does not imply useful retrieval.

Pairing under SWD reduced pure-text retrieval by 38.7 [32.4, 45.7] and 62.9 [56.2, 69.1] pp. Pair Shared SWD had mean final 100-step global–global, global–local and local–local cosines of 0.010, 0.007 and 0.007. Its tested pair energy was still 0.503. Different views of an item were barely aligned on average. Uniform sampling selected two local crops on 53–54% of steps, while CC-PR always used global anchors. The common optimization schedule interacts differently with each objective. Parameter clipping affected 91% of steps, compared with 78% for PairSG and 25% for Shared SWD. An unbiased edge gradient need not yield an unbiased clipped update. We did not measure update bias.

**Gradient evidence.** On scratch SG, from the first to the last 100 steps, mean squared centroid length rose from 0.275 to 0.381. Mean length rose from 0.498 to 0.522. The mean centroid gradient norm went from 0.168 to 0.081, the raw projector gradient from 0.0108 to 0.000252 and the pooled backbone gradient from 0.00594 to 0.0000168. The latter shrank roughly 350-fold. PairSG ended at 0.082, 0.00163 and 0.00125 respectively, despite lower all-view energy (0.168) and higher tested pair energy (0.524).

These observations contradict an explanation requiring the entire centroid batch and its gradient to vanish. They leave open attenuation on particular examples. [Normalization can suppress a radial gradient](../../../docs/losses/shared-gaussianization.md#pairsg-shared-swd-and-pair-shared-swd). The logs cannot separate alignment of the gradient with a row from row norms and the projector Jacobian. All measured gradients precede clipping. SWD changes finite-sample bias and gradients across the scale range. The data do not identify its slope at zero as the cause of the gains.

### Cost and complete-graph control

Warm LN averaged 101.8 ms/step for SG, 101.4 for PairSG, 101.2 for Shared SWD and 100.9 for Pair Shared SWD. Each peaked at about 21.9 GiB averaged over seeds. Two globals used 35.6 ms and 6.7 GiB. Scratch times in the same order were 24.8, 25.2, 23.2 and 22.7 ms at about 3.2 GiB. Two globals took 23.2 ms at 1.2 GiB. These are instrumented training times. Sub-millisecond differences do not establish a speed advantage.

In warm LN seed 42, enumerating 28 pairs raised split A over sampling one pair by 7.4 [0.4, 14.1] pp for EP and 21.9 [15.6, 28.9] pp for SWD. The sampled SWD result on A was unusually weak here (50.8%, compared with 71.5% at seed 43). Full EP versus all-view SG, a comparison without edge sampling, gave +17.6 [10.2, 25.4] pp on A. On B the differences between enumeration and sampling were 1.6 [−4.7, 8.2] and 4.7 [−2.0, 10.9]. Full SWD reached 72.7 / 68.0 / 99.2 at 105.7 ms per step. Its A gain over plain Shared SWD was only 4.7 [−0.8, 10.5] pp. Full EP reached 68.8 / 68.8 / 100.0 at 156.4 ms. Both peaked near 21.5 GiB, as did the sampled versions with the same seed. The result is consistent with costly edge noise on this trajectory. It is exploratory and uses the same queries. Repeat the full-graph comparison across initializations before promoting a pair objective.

Four single-H100 jobs completed 48 matched trainings, two exploratory trainings and six step-zero evaluations. Including a separate nine-second setup failure, job timestamps total 1.58 GPU-hours. The jobs processed 58,000 optimizer steps covering 642,160,835 non-padding tokens. The compute count includes installation and evaluation inside the containers.

### Mechanistic checks

- **Dilution is real.** With independent unit directions, synthetic all-view and pair energies were 0.125 and 0.500. With two equal globals and six independent locals they were 0.156 and 0.518, close to $10/64$ and $29/56$. Energy measures within-item agreement. All items could share one direction with maximal energy and rank one.
- **The finite estimators matter.** On 32,768 batches of standard Gaussian draws, minimizing pooled sorted matching error over a common scale yielded 0.871 at batch 32 and 0.957 at 128. This shrinkage concerns free scale in projection space. Whether normalized views can follow that path depends on the model. The right slope at zero does not specify the gradient assigned at a sorting tie.
- **The pair objective changes the gradient.** In one fixed synthetic batch the gradient of the mean of all edge losses had cosine 0.625 (EP) or 0.505 (SWD) with the all-view gradient. The RMS distance of an edge gradient from its mean was 3.07 or 2.93 times that mean's norm. This is a noisy estimate even before clipping. See [synthetic results](synthetic.json) for the specific draw and CPU timings.

On CPU with eight views, batch 128 and width 256, median isolated forward plus backward was 12.4 ms for SG, 12.3 for PairSG and 3.8 for either SWD loss. Unique backing storage referenced by saved tensors was approximately 21.3, 19.8, 3.5 and 2.8 MiB respectively. This accounting includes input storage when retained for backward and excludes temporary workspaces. It is separate from peak GPU memory. Against SG at commit `4adf99f`, CPU loss and gradient matched bit for bit across 14 seeds each at batch 32 and 128. Using four CPU threads, alternate implementation order on the same input and reset the PyTorch seed to each integer from 0 to 13 before each forward. Excluding the first two trials, median forward and gradient timings were 5.30 vs 5.28 and 13.05 vs 13.09 ms, respectively.

## What was compared

All shared objectives use view normalization with a floor of $10^{-8}$, a fresh independent chi radius per item and 1,024 slices per test. EP denotes signed Epps–Pulley with 17 nonnegative knots. SWD denotes squared sorted matching to $\Phi^{-1}(i/(B+1))$. [Formulas, implementation and Lean statements](../../../docs/losses/shared-gaussianization.md#pairsg-shared-swd-and-pair-shared-swd).

All three new losses are [Our formulation]. The primary comparison crosses all-view versus single-edge pooling with EP versus SWD. The original-loss controls sample either two global views or eight global views. All other arms draw two global and six local views. MMSE-LW uses shrinkage. CC-PR uses the exact batch floor and two global anchors. All eight-view runs encode every crop, including the six without a direct gradient in the sampled-edge variants. BatchNorm can propagate indirect gradients from a selected pair. The pair contrast includes sampling noise. The test contrast includes the library precision policies and finite-sample estimators.

### Training

- Warm-start uncased BERT-base, batch 128, 1,000 steps, backbone learning rate $5\times10^{-5}$ and projector $10^{-3}$, weight decay 0.01 and 5% warmup. Separate BatchNorm and LayerNorm projectors.
- Random 12-layer BERT-small, width 384, batch 32, 1,500 steps, both learning rates $3\times10^{-4}$, weight decay 0.05 and 10% warmup. LayerNorm projector. The [earlier scratch sweep](../text-paramfree-sweep/summary.md) with a peak learning rate of 0.001 and 5% warmup was retracted for under-convergence. Its results are excluded.
- Final CLS, two 2,048-wide hidden layers, 256 outputs. AdamW, cosine decay to 5% of peak, global gradient clipping at one. CUDA bf16 autocast for BERT and projector, fp32 parameters, fp64 EP and MMSE cores, fp32 SWD and CC-PR. No activation recomputation.
- Same row sequence for each arm within a regime, seeds 42 and 43. Independent per-step crop, dropout, edge, radius and projection seeds. Floating-point precision changes the random draws between EP and SWD. Crop order is view-major with six paraphrases per item, cycled for views seven and eight. Global spans cover 50–100%, locals 15–50%, masking 15%. Rows are sampled without replacement within a batch. Equal steps entail different token counts for the crop controls.
- Fixed public data revisions and SHA-256 checks in the [manifest](../../manifests/artifacts.json). From the last 512 corpus items, retain 256 pure-text items with distinct first and second strings, excluding overlaps with the chosen anchor prompts and repeated first-view clause patterns. Remove tuples with any selected prompt string or a matching first-view pattern from training, then deduplicate exact view tuples. This leaves 11,041 items. Clause sorting is a heuristic for the first register.

### Evaluation

Use the backbone for retrieval. Per frozen anchor split, sample distinct text strings and anchor vectors with a fixed generator, taking 256 test, 128 validation and 512 fit rows in that order. L2-normalize text and anchor rows, fit text-to-anchor ridge with an intercept on the fit pairs, select the penalty from 0.1, 1, 10, 100 and 1,000 on validation and evaluate on test. On B, 54 of 56 evaluations selected the smallest tested penalty. Lower penalties remain unexplored. No paired neural training or noise calibration. Same budgets per model and split. The cross-modal queries are distinct by case-folded, trimmed text, with no identical selected prompts in SSL training. Semantic patterns can recur across partitions, including different wordings of the same description. The readout measures retrieval for unseen exact strings in a familiar domain. Do not compare the absolute percentages to the historical 1,024-item galleries.

Pure text retrieves view two from view one. All three readouts use CSLS with ten neighbors, one matched target per query, 256 candidates and chance Recall@10 of 3.91%. RankMe uses uncentered singular values on the 256 first-view texts with the model in evaluation mode. The 95% intervals resample paired query hits 2,000 times with galleries, CSLS neighborhoods, fitted maps and checkpoints fixed. They omit training-seed variation and gallery uncertainty. They treat queries as independent even when clause patterns recur, so the intervals may understate uncertainty.

### Follow-up and measurements

After inspecting the first two warm-start LayerNorm results, we repeated the full matrix with seed 43. For the original seed 42 in that regime we added an exploratory control for each test. Enumerate all 28 edges, reuse the same radius and direction draws across edges within a step and average the scalar losses before clipping. With parameters and draws fixed this integrates out the random edge. It does not average over crop, dropout, radius or slice randomness. Optimizer updates are nonlinear in the gradient.

The `median_ms` column measures median synchronized forward, loss, backward, gradient clipping and AdamW update, excluding step one, token sampling and post-step diagnostics. It includes the centroid hook. `clip` is the fraction of steps clipped. Peak memory is maximum training allocation reported by PyTorch on a single H100 80 GB, excluding CUDA reservation and evaluation. `tokens` includes special tokens, `padded` includes padding too. All eight-view arms use the same six source descriptions. Two mixed edges compare crops drawn from the same description. Two-view runs see only two descriptions.

- `q` averages squared all-view centroid lengths, `length` averages lengths. `used_q` uses the tested centroid, averaged across edges for enumeration. The columns `gg`, `gl`, `ll` are mean within-object global–global, global–local and local–local cosines. Unavailable quantities are blank.
- `dc`, `dz`, `dh` measure gradient norms for the pre-radius centroid, raw projected views and pooled backbone output, before parameter clipping. For enumeration, `dc` is the root mean square of standalone edge gradient norms, undoing the factor of 1/28 before combining. Baselines without the shared matching computation have no such centroid gradient.
- Each trajectory row averages 100 successive steps ending at `step_end`. The interaction is (pair SWD − pair EP) − (all-view SWD − all-view EP). All intervals are descriptive and unadjusted.

### Split audit

Before filtering, the public validation and test arrays share 176 exact strings on A and 3 on B. The selection removes those collisions within each split. Matching each chosen test anchor back to its `test_texts_seen` description and sorting the clauses gives a stricter check of familiarity. In A, 109 of 235 distinct such patterns occur in the training first views and 67 match the sorted clauses of the supplied ridge fit prompts directly. In B, 101 of 214 occur in the training first views. B has no direct fit matches by this test, but its fit prompts use a different wording style and no canonical fit array is supplied. The zero cannot establish absence of overlap. This is a proxy for repeated content. Only the first training register is checked for pattern overlap. All six are checked for exact strings. It cannot detect all semantic matches. The same first-view check finds zero overlaps between the pure-text holdout and training. Pure-text scores near 100% have little power to separate the methods.

[Post-hoc pattern counts](patterns.csv) keep the gallery fixed and group the queries by this training-overlap proxy. In A, 113 queries match and 143 do not. For scratch Shared SWD, mean A retrieval was 25.2% and 26.2% respectively, compared with 96.5% and 97.2% for MMSE-LW. On B (104 matching, 152 other), the corresponding results were 17.8% and 18.1% versus 31.25% and 49.0%. Scratch initialization on B gave 37.0% and 36.8% respectively. MMSE-LW therefore trailed initialization on matching queries and exceeded it on the others. A match indicates presence in the training pool regardless of sampling. An absent match cannot establish semantic novelty. These descriptive subsets can differ in difficulty. They do not measure the causal effect of seeing a pattern.

### Reproduction

Use the [text dependency group](../../README.md#1-installation-one-pyprojecttoml-zero-pytorch-laptop-analysis) from the repository root. Training used Python 3.12, PyTorch 2.10.0+cu128 and Transformers 4.56.1. The BERT checkpoint and tokenizer use the library default revision of `google-bert/bert-base-uncased`. Replaying seeds does not guarantee identical CUDA kernels or future upstream model files. The synthetic CPU controls used PyTorch 2.15.0. Hardware timings are descriptive.

```bash
set -eu
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
out=$(mktemp -d)
python -m benchmarks.examples.shared_controls > "$out/synthetic.json"
for seed in 42 43; do
    mkdir "$out/$seed"
    for regime in ln bn scratch; do
        steps=1000
        arms="zero shared_gaussianization two eight pair_sg shared_swd pair_shared_swd mmse_lw cc_pr"
        if [ "$regime" = scratch ]; then steps=1500; fi
        if [ "$regime-$seed" = ln-42 ]; then arms="$arms all_ep all_swd"; fi
        for arm in $arms; do
            python -m benchmarks.examples.shared_text "$arm" "$regime" \
                --steps "$steps" --seed "$seed" --device cuda > "$out/run.log"
            tail -n 1 "$out/run.log" > "$out/$seed/$regime-$arm.json"
        done
    done
    python -m benchmarks.examples.shared_report "$out/$seed" "$out/csv-$seed"
done
python -m benchmarks.examples.shared_patterns "$out/42" "$out/43" > "$out/patterns.csv"
for name in results contrasts trajectories; do
    cat "$out/csv-42/$name.csv" > "$out/$name.csv"
    tail -n +2 "$out/csv-43/$name.csv" >> "$out/$name.csv"
done
```

[Training and diagnostics](../../examples/shared_text.py) · [Synthetic controls](../../examples/shared_controls.py) · [Aggregation and checks](../../examples/shared_report.py). Only aggregates are archived here. The raw per-query hit vectors for resampling are produced during evaluation. The local Metal pilot is excluded because checkpoint recomputation could change dropout masks. The reported CUDA runs used no activation checkpointing.
