# Digest: il17-topk-pub-recon-fresh-b1-K3584-s0

## a. Header

- run: il17-topk-pub-recon-fresh-b1-K3584-s0
- parent: il17-topk-pub-recon-fresh-b1-K3584-s42
- git commit: ed7bc704b4
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon
- change from the parent: seed 0 (data order 0) in place of 42; the published recipe in the form that did better on seed 42
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

On seed 42 this published form was +11.7% against tuned top-k on validation (0.4524 against 0.4049).
Run so that the step 4 comparison has three seeds.

**Predictions**

- validation KL against this seed's tuned top-k (0.4209) within the one-seed noise line of seed 42's difference
  (+11.7%), i.e. the same reading: worse
- the same training shape as seed 42: ahead or level in the middle of training, flat or nearly flat at the end

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.44% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.434 against train_kl_window_mean 0.451 over the last 10% of steps (-3.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.453 | 0.421 [+7.6%] | - | 0.452 [+0.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.419 | 0.396 [+5.8%] | - | 0.438 [-4.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.419 | 0.396 [+5.8%] | - | 0.438 [-4.3%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3584 |
| trained numbers (count) | 117497856 | 234938368 | - | 117497856 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 3900: re-mixing matrix at 90% of its final change
- step 4350: spike: one training batch at 1.05 nats against a mean of 0.445 before it
- step 5000: best validation_kl on the probe batch: 0.419 nats
- step 5000: kept set never stops changing (final rate 0.294 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000755)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.64 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 3.54 | 3.94 | 3580 | 1.00 | 0.0284 | 0 |
| 20 | 3.45 | 3.78 | 3580 | 1.00 | 0.111 | 0 |
| 40 | 3.05 | 3.36 | 3580 | 1.00 | 0.416 | 0 |
| 60 | 2.61 | 2.97 | 3580 | 1.00 | 0.862 | 0 |
| 120 | 1.47 | 1.67 | 3580 | 1.00 | 2.90 | 0 |
| 220 | 0.782 | 0.890 | 3580 | 1.00 | 8.75 | 0 |
| 420 | 0.592 | 0.630 | 3580 | 1.00 | 17.1 | 0 |
| 800 | 0.520 | 0.556 | 3580 | 1.00 | 26.2 | 0 |
| 1450 | 0.460 | 0.515 | 3580 | 1.00 | 36.4 | 0 |
| 2700 | 0.445 | 0.459 | 3580 | 1.00 | 49.4 | 0 |
| 5000 | 0.419 | 0.450 | 3580 | 1.00 | 64.6 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start |
|---|---|---|---|---|---|---|
| 0 | 128 | 0.949 | 0 | 0.0514 | 0.0438 | 12.8 |
| 1 | 128 | 0.938 | 0 | 0.0619 | 0.0433 | 12.9 |
| 2 | 128 | 0.946 | 0 | 0.0538 | 0.0682 | 8.24 |
| 3 | 128 | 0.955 | 0 | 0.0451 | 0.0563 | 12.8 |
| 4 | 128 | 0.959 | 0 | 0.0407 | 0.0514 | 12.7 |
| 5 | 128 | 0.966 | 0 | 0.0336 | 0.0527 | 12.9 |
| 6 | 128 | 0.974 | 0 | 0.0260 | 0.0452 | 12.9 |
| 7 | 128 | 0.971 | 0 | 0.0289 | 0.0380 | 12.9 |
| 8 | 128 | 0.974 | 0 | 0.0256 | 0.0292 | 12.9 |
| 9 | 128 | 0.974 | 0 | 0.0264 | 0.0272 | 13.0 |
| 10 | 128 | 0.969 | 0 | 0.0315 | 0.0245 | 13.0 |
| 11 | 128 | 0.980 | 0 | 0.0204 | 0.0238 | 12.9 |
| 12 | 128 | 0.977 | 0 | 0.0233 | 0.0227 | 12.9 |
| 13 | 128 | 0.980 | 0 | 0.0205 | 0.0167 | 12.8 |
| 14 | 128 | 0.982 | 0 | 0.0177 | 0.0159 | 12.6 |
| 15 | 128 | 0.984 | 0 | 0.0164 | 0.0169 | 12.7 |
| 16 | 128 | 0.993 | 0 | 0.00661 | 0.0268 | 12.6 |
| 17 | 128 | 0.994 | 0 | 0.00622 | 0.0143 | 12.2 |
| 18 | 128 | 0.994 | 0 | 0.00619 | 0.0149 | 12.0 |
| 19 | 128 | 0.998 | 0 | 0.00249 | 0.0204 | 11.8 |
| 20 | 128 | 0.999 | 0 | 0.00144 | 0.0160 | 11.5 |
| 21 | 128 | 0.999 | 0 | 0.000900 | 0.0162 | 11.5 |
| 22 | 128 | 0.999 | 0 | 0.000656 | 0.0141 | 11.3 |
| 23 | 128 | 0.999 | 0 | 0.000685 | 0.0110 | 11.3 |
| 24 | 128 | 0.999 | 0 | 0.000532 | 0.0133 | 11.4 |
| 25 | 128 | 0.999 | 0 | 0.000703 | 0.0194 | 11.6 |
| 26 | 128 | 1.000 | 0 | 0.000405 | 0.0274 | 11.7 |
| 27 | 128 | 1.000 | 0 | 7.50e-05 | 0.0251 | 10.7 |

## h. Anomalies

- none flagged
