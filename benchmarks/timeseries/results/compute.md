# H100 cost and training dynamics

[Tested] One H100 80 GB ran 60 main arms and 12 anchor controls serially.
Each completed 5,000 optimizer updates. A separate profile measured 30 warmup
and 150 timed updates per recipe with mixed inputs at seed 42. Before launch,
the projection including extraction, process starts and 10% contingency was
5.21 H100-hours. The main job used **4.638 H100-hours** between service start
and finish. The profile added **0.036** (130.26 s), for **4.675** combined
when rounded to three decimals. This measures job time, not a billing statement.
Preparation, controls and final probe fitting ran on CPU.

The table averages six native arms per recipe. Profile latency includes sampling
and optimization. Training throughput excludes checkpoint writes, development
and extraction. Arm time includes those costs, with additional step-2,500
extraction for pure-source arms. H100-hours sum the six arm timers. Peak memory
is the PyTorch allocation recorded at training end, excluding feature extraction.
Clipping is the fraction of pre-clip gradient norms above 1. Final centered
RankMe is measured on the fixed 256-example sine diagnostic. The encoder has
width 256 and the projector has width 64.

| Recipe | Profile ms/step | Windows/s | s/arm | H100-h | Peak GB | Clipped | Encoder | Projector |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MMSE-LW | 40.97 | 6,174 | 218.8 | 0.365 | 5.12 | 16.4% | 56.4 | 37.5 |
| Log-Det SNR | 41.06 | 6,083 | 221.8 | 0.370 | 5.12 | 100.0% | 52.9 | 23.9 |
| CC-PR | 40.86 | 6,121 | 220.5 | 0.368 | 5.12 | 27.7% | 56.4 | 43.7 |
| Spherical log-SWD | 40.71 | 6,189 | 218.2 | 0.364 | 5.12 | 100.0% | 63.7 | 49.0 |
| Spherical log-SIGReg | 41.63 | 6,028 | 223.7 | 0.373 | 5.12 | 100.0% | 61.5 | 48.1 |
| Angular Log-MMD | 40.37 | 6,264 | 215.6 | 0.359 | 5.12 | 100.0% | 61.8 | 47.6 |
| Shared Gaussianization | 39.86 | 6,307 | 214.2 | 0.357 | 5.12 | 1.6% | 54.9 | 44.3 |
| SIGReg | 40.90 | 6,232 | 216.6 | 0.361 | 5.12 | 28.3% | 51.2 | 35.5 |
| VISReg | 40.25 | 6,319 | 213.9 | 0.356 | 5.12 | 1.7% | 54.1 | 38.0 |
| InfoNCE | 40.49 | 6,311 | 214.1 | 0.357 | 5.12 | 97.8% | 81.7 | 55.6 |

Native arm timers sum to 3.629 hours, and anchor controls add 0.722 hours.
The remaining 0.287 hours include container setup, imports, initial file
loading and process changes. The longest arm timer was 227 s. Differences in
throughput are small in this implementation. There was no Cholesky retry in
either covariance recipe. Clipping was frequent and recipe dependent. This
comparison holds the optimizer fixed and does not equalize gradient scale.

## [Tested] Stability and accessibility

The final backbone retained centered RankMe 46.0–91.1 and participation ratio
11.6–27.0 across all 72 runs. The leading centered eigenvector accounted for
8.3–18.1% of backbone variance. No final backbone coordinate had a sample
standard deviation below 1e-5 on this diagnostic. These observations argue
against an all-constant final encoder on these inputs. They cannot establish
preservation of a rare event or future predictability.

Log-Det SNR trained on real data is the clearest warning about the head. The sine diagnostic is out of domain for real-only pretraining. At seeds
42 and 43 the first direction captured 99.45% and 99.52% of centered projector
variance. Projector RankMe was 3.51 and 3.50 while backbone RankMe was 49.5
and 50.8. The projected cosine nearest-neighbor probe still classified
93.0% and 91.4% of the small sine development slice correctly. The corresponding backbone
probe scored 93.0% at both seeds. A successful vote can mask severe
directional concentration on this slice. We did not measure the same
geometry on real inputs. The same
recipe on mixed data gave projector RankMe 34.4 and 33.1. Check the projection
and representation separately before attributing failure to the encoder.

Every 100 steps, one-neighbor classification used 128 fixed fit and 128 fixed
development examples. The largest previous-peak-to-trough drop per arm had
median 7.03 pp and maximum 17.97 pp at the backbone. Four arms did not regain
that specific peak by step 5,000. For the projector the corresponding numbers
were 7.42 pp, 16.41 pp and 14 arms. Among recoveries the median time from
trough to the prior peak was 400 steps for both. Resolution is 100 steps.
The initial untrained point participates. These counts include all 72 arms,
including 12 anchor controls. The first deepest trough is used in a tie.
Using the last tied trough gives 10 and 19 unrecovered arms respectively
and a median of 500 steps in both recovered subsets. Late troughs leave
less time to recover. Five of the 14 unrecovered projector curves in the
first-trough analysis came from Log-Det SNR. With 128 examples, a single changed
prediction moves the curve by 0.78 pp. These are noisy readout trajectories,
not direct evidence of a loss of signal.

See [per-arm timers, gradient quantiles and drawdowns](compute.csv)
and [final geometry and agreement by regime and anchor](diagnostics.csv). The trajectory archive
contains pre-clip norms, training loss components, centered and uncentered
RankMe, variance, norms, participation ratio, temporal variance, pre-normalization
token outliers and view agreement relative to shuffled controls. The logged
weight at the mean spread statistic is a proxy, not the average per-slice weight.
