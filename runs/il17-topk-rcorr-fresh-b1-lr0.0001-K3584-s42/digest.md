# Digest: il17-topk-rcorr-fresh-b1-lr0.0001-K3584-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: 442ed46a15
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (128 neurons a layer is 2.08% of a layer); 5,000 updates of two half-batches of 2 contexts on 20,000 fresh contexts; the correction at 0.0001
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

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 23 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.88% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.427 against train_kl_window_mean 0.444 over the last 10% of steps (-3.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.436 | 0.436 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.415 | 0.415 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.415 | 0.415 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1700: output_share_from_bypass at 90% of its final value
- step 1700: spike: one training batch at 2.65 nats against a mean of 0.574 before it
- step 1850: spike: one training batch at 2.71 nats against a mean of 0.597 before it
- step 2300: re-mixing matrix at 90% of its final change
- step 2400: bypass matrix at 90% of its final norm
- step 2650: spike: one training batch at 2.53 nats against a mean of 0.560 before it
- step 4900: best validation_kl on the probe batch: 0.414 nats
- step 5000: kept set never stops changing (final rate 0.252 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000118)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.41 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.61 | 2.32 | 3580 | 1.00 | 0.259 | 0.00131 |
| 20 | 1.26 | 1.49 | 3580 | 1.00 | 0.610 | 0.00269 |
| 40 | 0.817 | 0.947 | 3580 | 1.00 | 1.22 | 0.00490 |
| 60 | 0.706 | 0.818 | 3580 | 1.00 | 1.73 | 0.00582 |
| 120 | 0.613 | 0.634 | 3580 | 1.00 | 3.70 | 0.00751 |
| 220 | 0.556 | 0.640 | 3580 | 1.00 | 6.32 | 0.00921 |
| 420 | 0.555 | 0.561 | 3580 | 1.00 | 9.93 | 0.0114 |
| 800 | 0.527 | 0.572 | 3580 | 1.00 | 15.2 | 0.0143 |
| 1450 | 0.620 | 0.592 | 3580 | 1.00 | 21.3 | 0.0182 |
| 2700 | 0.542 | 0.575 | 3580 | 1.00 | 28.2 | 0.0218 |
| 5000 | 0.415 | 0.436 | 3580 | 1.00 | 29.5 | 0.0220 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.539 | 0.252 | 0.210 | 0.0605 | 3.09 | 2.96 |
| 1 | 128 | 0.472 | 0.220 | 0.308 | 0.0493 | 4.27 | 3.54 |
| 2 | 128 | 0.581 | 0.230 | 0.189 | 0.0657 | 4.88 | 3.72 |
| 3 | 128 | 0.536 | 0.187 | 0.276 | 0.0650 | 4.62 | 3.94 |
| 4 | 128 | 0.642 | 0.195 | 0.164 | 0.0569 | 5.08 | 3.93 |
| 5 | 128 | 0.691 | 0.181 | 0.127 | 0.0522 | 4.76 | 3.91 |
| 6 | 128 | 0.717 | 0.173 | 0.110 | 0.0509 | 5.28 | 4.05 |
| 7 | 128 | 0.702 | 0.171 | 0.127 | 0.0452 | 5.24 | 4.14 |
| 8 | 128 | 0.723 | 0.159 | 0.118 | 0.0343 | 5.43 | 4.15 |
| 9 | 128 | 0.698 | 0.139 | 0.164 | 0.0365 | 5.31 | 4.26 |
| 10 | 128 | 0.636 | 0.105 | 0.259 | 0.0320 | 5.20 | 4.35 |
| 11 | 128 | 0.735 | 0.114 | 0.151 | 0.0264 | 5.15 | 4.39 |
| 12 | 128 | 0.753 | 0.113 | 0.134 | 0.0267 | 5.33 | 4.52 |
| 13 | 128 | 0.755 | 0.111 | 0.134 | 0.0184 | 5.48 | 4.62 |
| 14 | 128 | 0.778 | 0.0987 | 0.124 | 0.0184 | 5.32 | 4.71 |
| 15 | 128 | 0.746 | 0.0893 | 0.164 | 0.0212 | 5.43 | 4.97 |
| 16 | 128 | 0.802 | 0.0565 | 0.141 | 0.0310 | 5.80 | 5.11 |
| 17 | 128 | 0.764 | 0.0456 | 0.190 | 0.0183 | 5.79 | 5.13 |
| 18 | 128 | 0.775 | 0.0374 | 0.188 | 0.0177 | 5.72 | 5.19 |
| 19 | 128 | 0.786 | 0.0259 | 0.188 | 0.0230 | 5.63 | 5.28 |
| 20 | 128 | 0.727 | 0.0217 | 0.251 | 0.0178 | 6.32 | 6.11 |
| 21 | 128 | 0.728 | 0.0173 | 0.254 | 0.0152 | 6.58 | 6.30 |
| 22 | 128 | 0.692 | 0.0152 | 0.293 | 0.0139 | 6.71 | 6.63 |
| 23 | 128 | 0.685 | 0.0149 | 0.300 | 0.0125 | 6.95 | 6.64 |
| 24 | 128 | 0.603 | 0.0109 | 0.386 | 0.0143 | 6.76 | 6.69 |
| 25 | 128 | 0.594 | 0.0100 | 0.396 | 0.0234 | 6.92 | 6.82 |
| 26 | 128 | 0.452 | 0.00895 | 0.539 | 0.0461 | 6.51 | 6.87 |
| 27 | 128 | 0.440 | 0.00393 | 0.556 | 0.115 | 4.94 | 6.54 |

## h. Anomalies

- none flagged
