# Digest: il17-topk-rcorr-fresh-b1-lr0.0003-K1792-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr0.0003-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0003-K1792-s42
- git commit: 442ed46a15
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (64 neurons a layer is 1.04% of a layer); 5,000 updates of two half-batches of 2 contexts on 20,000 fresh contexts; the correction at 0.0003
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64

## b. Hypothesis and predictions

**Hypothesis**

Set-up check on the second model (the skill: again whenever the model changes): the baseline's three-value grid. No new method. On 26 Nov the baseline's chosen rate on this model was 1e-4 at 1% and 1e-5 at 5% and 10%.

**Predictions**

- 1e-4 is the best of the three, as on Qwen3-0.6B; if 3e-5 is best the grid is extended down by one value
- still improving at the end (under-trained), as every run on Qwen3-0.6B
- validation not above training by more than 2% (fresh text)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 23 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.41% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.637 against train_kl_window_mean 0.673 over the last 10% of steps (-5.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.667 | 0.667 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.634 | 0.634 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.634 | 0.634 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1450: output_share_from_bypass at 90% of its final value
- step 2150: spike: one training batch at 2.58 nats against a mean of 0.923 before it
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 3500: spike: one training batch at 3.18 nats against a mean of 0.759 before it
- step 4200: spike: one training batch at 2.15 nats against a mean of 0.710 before it
- step 4950: best validation_kl on the probe batch: 0.625 nats
- step 5000: kept set never stops changing (final rate 0.295 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000331)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.98 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 3.21 | 3.97 | 1790 | 1.00 | 0.661 | 0.00303 |
| 20 | 1.68 | 2.55 | 1790 | 1.00 | 1.52 | 0.00665 |
| 40 | 1.14 | 1.25 | 1790 | 1.00 | 3.00 | 0.00972 |
| 60 | 0.942 | 1.09 | 1790 | 1.00 | 4.37 | 0.0106 |
| 120 | 0.893 | 1.01 | 1790 | 1.00 | 10.2 | 0.0140 |
| 220 | 1.01 | 1.12 | 1790 | 1.00 | 18.3 | 0.0182 |
| 420 | 0.953 | 1.00 | 1790 | 1.00 | 29.2 | 0.0235 |
| 800 | 0.942 | 1.04 | 1790 | 1.00 | 43.7 | 0.0326 |
| 1450 | 0.929 | 0.987 | 1790 | 1.00 | 60.0 | 0.0404 |
| 2700 | 0.792 | 0.874 | 1790 | 1.00 | 74.2 | 0.0445 |
| 5000 | 0.634 | 0.658 | 1790 | 1.00 | 78.0 | 0.0446 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.502 | 0.300 | 0.197 | 0.0909 | 4.12 | 3.61 |
| 1 | 64.0 | 0.434 | 0.335 | 0.230 | 0.101 | 8.06 | 7.02 |
| 2 | 64.0 | 0.460 | 0.404 | 0.136 | 0.138 | 13.6 | 10.0 |
| 3 | 64.0 | 0.468 | 0.336 | 0.196 | 0.126 | 14.8 | 10.3 |
| 4 | 64.0 | 0.572 | 0.309 | 0.119 | 0.227 | 14.6 | 9.80 |
| 5 | 64.0 | 0.610 | 0.286 | 0.104 | 0.131 | 13.6 | 9.47 |
| 6 | 64.0 | 0.633 | 0.267 | 0.100 | 0.0854 | 14.7 | 9.49 |
| 7 | 64.0 | 0.629 | 0.266 | 0.105 | 0.0963 | 13.9 | 9.27 |
| 8 | 64.0 | 0.648 | 0.248 | 0.104 | 0.0596 | 13.8 | 9.29 |
| 9 | 64.0 | 0.629 | 0.224 | 0.147 | 0.0712 | 13.6 | 9.57 |
| 10 | 64.0 | 0.593 | 0.184 | 0.223 | 0.0633 | 13.4 | 9.86 |
| 11 | 64.0 | 0.665 | 0.201 | 0.135 | 0.0463 | 13.6 | 10.4 |
| 12 | 64.0 | 0.671 | 0.204 | 0.125 | 0.0433 | 13.4 | 10.8 |
| 13 | 64.0 | 0.677 | 0.197 | 0.126 | 0.0357 | 14.0 | 11.0 |
| 14 | 64.0 | 0.695 | 0.179 | 0.126 | 0.0365 | 14.1 | 11.3 |
| 15 | 64.0 | 0.684 | 0.158 | 0.158 | 0.0416 | 14.0 | 12.2 |
| 16 | 64.0 | 0.726 | 0.110 | 0.164 | 0.0665 | 15.0 | 12.9 |
| 17 | 64.0 | 0.737 | 0.0870 | 0.176 | 0.0411 | 15.7 | 13.2 |
| 18 | 64.0 | 0.744 | 0.0762 | 0.180 | 0.0400 | 15.6 | 13.8 |
| 19 | 64.0 | 0.758 | 0.0553 | 0.187 | 0.0551 | 15.6 | 14.3 |
| 20 | 64.0 | 0.702 | 0.0481 | 0.250 | 0.0551 | 17.2 | 16.6 |
| 21 | 64.0 | 0.692 | 0.0397 | 0.268 | 0.0501 | 17.6 | 17.3 |
| 22 | 64.0 | 0.646 | 0.0360 | 0.318 | 0.0498 | 18.0 | 18.1 |
| 23 | 64.0 | 0.614 | 0.0361 | 0.350 | 0.0395 | 18.5 | 18.2 |
| 24 | 64.0 | 0.516 | 0.0272 | 0.456 | 0.0494 | 17.7 | 18.6 |
| 25 | 64.0 | 0.508 | 0.0262 | 0.466 | 0.0535 | 17.9 | 19.1 |
| 26 | 64.0 | 0.364 | 0.0213 | 0.615 | 0.175 | 16.5 | 19.2 |
| 27 | 64.0 | 0.401 | 0.0116 | 0.588 | 0.472 | 12.2 | 18.8 |

## h. Anomalies

- layer 27 alone costs 0.472 nats, 7.92 times the median layer
