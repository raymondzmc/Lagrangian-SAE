# Digest: il17-topk-pub-recon-fresh-b1-K3584-s1

## a. Header

- run: il17-topk-pub-recon-fresh-b1-K3584-s1
- parent: il17-topk-pub-recon-fresh-b1-K3584-s42
- git commit: ed7bc704b4
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon
- change from the parent: seed 1 (data order 1) in place of 42; the published recipe in the form that did better on seed 42
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

On seed 42 this published form was +11.7% against tuned top-k on validation (0.4524 against 0.4049).
Run so that the step 4 comparison has three seeds.

**Predictions**

- validation KL against this seed's tuned top-k (0.4026) within the one-seed noise line of seed 42's difference
  (+11.7%), i.e. the same reading: worse
- the same training shape as seed 42: ahead or level in the middle of training, flat or nearly flat at the end

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +2.21% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.442 against train_kl_window_mean 0.455 over the last 10% of steps (-2.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.454 | 0.403 [+12.9%] | - | 0.452 [+0.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.460 | 0.386 [+19.3%] | - | 0.438 [+5.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.460 | 0.386 [+19.3%] | - | 0.438 [+5.1%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3584 |
| trained numbers (count) | 117497856 | 234938368 | - | 117497856 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2000: spike: one training batch at 0.964 nats against a mean of 0.477 before it
- step 3900: re-mixing matrix at 90% of its final change
- step 3900: spike: one training batch at 0.905 nats against a mean of 0.441 before it
- step 4750: best validation_kl on the probe batch: 0.430 nats
- step 5000: kept set never stops changing (final rate 0.291 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000757)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.64 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 3.48 | 3.89 | 3580 | 1.00 | 0.0297 | 0 |
| 20 | 3.48 | 3.62 | 3580 | 1.00 | 0.110 | 0 |
| 40 | 3.03 | 3.30 | 3580 | 1.00 | 0.401 | 0 |
| 60 | 2.61 | 3.04 | 3580 | 1.00 | 0.855 | 0 |
| 120 | 1.47 | 1.59 | 3580 | 1.00 | 2.88 | 0 |
| 220 | 0.799 | 0.861 | 3580 | 1.00 | 8.71 | 0 |
| 420 | 0.603 | 0.591 | 3580 | 1.00 | 17.1 | 0 |
| 800 | 0.524 | 0.537 | 3580 | 1.00 | 26.2 | 0 |
| 1450 | 0.464 | 0.500 | 3580 | 1.00 | 36.4 | 0 |
| 2700 | 0.435 | 0.468 | 3580 | 1.00 | 49.4 | 0 |
| 5000 | 0.460 | 0.454 | 3580 | 1.00 | 64.5 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start |
|---|---|---|---|---|---|---|
| 0 | 128 | 0.947 | 0 | 0.0532 | 0.0593 | 12.8 |
| 1 | 128 | 0.937 | 0 | 0.0634 | 0.0433 | 12.9 |
| 2 | 128 | 0.944 | 0 | 0.0559 | 0.0645 | 8.23 |
| 3 | 128 | 0.954 | 0 | 0.0463 | 0.0535 | 12.8 |
| 4 | 128 | 0.958 | 0 | 0.0423 | 0.0476 | 12.7 |
| 5 | 128 | 0.965 | 0 | 0.0346 | 0.0497 | 12.9 |
| 6 | 128 | 0.973 | 0 | 0.0272 | 0.0473 | 12.9 |
| 7 | 128 | 0.970 | 0 | 0.0298 | 0.0393 | 12.9 |
| 8 | 128 | 0.973 | 0 | 0.0266 | 0.0303 | 12.9 |
| 9 | 128 | 0.973 | 0 | 0.0270 | 0.0295 | 13.0 |
| 10 | 128 | 0.968 | 0 | 0.0319 | 0.0251 | 13.0 |
| 11 | 128 | 0.979 | 0 | 0.0207 | 0.0229 | 12.9 |
| 12 | 128 | 0.976 | 0 | 0.0235 | 0.0228 | 12.9 |
| 13 | 128 | 0.979 | 0 | 0.0208 | 0.0166 | 12.8 |
| 14 | 128 | 0.982 | 0 | 0.0178 | 0.0157 | 12.6 |
| 15 | 128 | 0.983 | 0 | 0.0169 | 0.0173 | 12.7 |
| 16 | 128 | 0.993 | 0 | 0.00687 | 0.0266 | 12.6 |
| 17 | 128 | 0.994 | 0 | 0.00642 | 0.0148 | 12.2 |
| 18 | 128 | 0.994 | 0 | 0.00631 | 0.0153 | 12.0 |
| 19 | 128 | 0.997 | 0 | 0.00250 | 0.0211 | 11.8 |
| 20 | 128 | 0.999 | 0 | 0.00143 | 0.0167 | 11.5 |
| 21 | 128 | 0.999 | 0 | 0.000898 | 0.0160 | 11.5 |
| 22 | 128 | 0.999 | 0 | 0.000651 | 0.0135 | 11.3 |
| 23 | 128 | 0.999 | 0 | 0.000674 | 0.0121 | 11.3 |
| 24 | 128 | 0.999 | 0 | 0.000537 | 0.0148 | 11.4 |
| 25 | 128 | 0.999 | 0 | 0.000709 | 0.0202 | 11.6 |
| 26 | 128 | 1.000 | 0 | 0.000412 | 0.0270 | 11.7 |
| 27 | 128 | 1.000 | 0 | 7.46e-05 | 0.0260 | 10.7 |

## h. Anomalies

- validation_kl ends +7.1% above its best (step 4750)
