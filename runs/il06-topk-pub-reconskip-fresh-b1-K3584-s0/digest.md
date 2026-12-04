# Digest: il06-topk-pub-reconskip-fresh-b1-K3584-s0

## a. Header

- run: il06-topk-pub-reconskip-fresh-b1-K3584-s0
- parent: il06-topk-pub-reconskip-fresh-b1-K3584-s42
- git commit: ed7bc704b4
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: seed 0 (data order 0) in place of 42; the published recipe in the form that did better on seed 42
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

On seed 42 this published form was +1.9% against tuned top-k on validation (0.3404 against 0.3339).
Run so that the step 4 comparison has three seeds.

**Predictions**

- validation KL against this seed's tuned top-k (0.3379) within the one-seed noise line of seed 42's difference
  (+1.9%), i.e. the same reading: level
- the same training shape as seed 42: ahead or level in the middle of training, flat or nearly flat at the end

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.43% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.328 against train_kl_window_mean 0.340 over the last 10% of steps (-3.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.340 | 0.338 [+0.6%] | - | 0.340 [-0.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.323 | 0.326 [-0.9%] | - | 0.333 [-3.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.323 | 0.326 [-0.9%] | - | 0.333 [-3.1%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3584 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1850: spike: one training batch at 0.905 nats against a mean of 0.387 before it
- step 2100: spike: one training batch at 0.989 nats against a mean of 0.370 before it
- step 3100: output_share_from_bypass at 90% of its final value
- step 3850: re-mixing matrix at 90% of its final change
- step 3950: bypass matrix at 90% of its final norm
- step 4900: best validation_kl on the probe batch: 0.323 nats
- step 5000: kept set never stops changing (final rate 0.359 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000795)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.97 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 2.87 | 2.87 | 3580 | 1.00 | 0.0150 | 0.000116 |
| 20 | 2.67 | 2.79 | 3580 | 1.00 | 0.0548 | 0.000438 |
| 40 | 2.11 | 2.21 | 3580 | 1.00 | 0.202 | 0.00168 |
| 60 | 1.56 | 1.69 | 3580 | 1.00 | 0.441 | 0.00359 |
| 120 | 0.742 | 0.818 | 3580 | 1.00 | 1.65 | 0.0115 |
| 220 | 0.516 | 0.540 | 3580 | 1.00 | 4.52 | 0.0305 |
| 420 | 0.464 | 0.469 | 3580 | 1.00 | 8.48 | 0.0594 |
| 800 | 0.417 | 0.427 | 3580 | 1.00 | 12.8 | 0.0810 |
| 1450 | 0.384 | 0.404 | 3580 | 1.00 | 17.5 | 0.0962 |
| 2700 | 0.354 | 0.364 | 3580 | 1.00 | 23.3 | 0.111 |
| 5000 | 0.323 | 0.331 | 3580 | 1.00 | 29.9 | 0.127 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.628 | 0.362 | 0.00948 | 0.0728 | 5.62 | 3.23 |
| 1 | 128 | 0.614 | 0.377 | 0.00904 | 0.0428 | 5.60 | 3.34 |
| 2 | 128 | 0.614 | 0.376 | 0.00957 | 0.0525 | 4.19 | 4.07 |
| 3 | 128 | 0.641 | 0.351 | 0.00815 | 0.0390 | 5.31 | 5.03 |
| 4 | 128 | 0.659 | 0.334 | 0.00720 | 0.0309 | 5.23 | 5.65 |
| 5 | 128 | 0.641 | 0.353 | 0.00633 | 0.0277 | 5.29 | 6.07 |
| 6 | 128 | 0.643 | 0.351 | 0.00581 | 0.0211 | 5.28 | 6.60 |
| 7 | 128 | 0.652 | 0.342 | 0.00570 | 0.0172 | 5.35 | 6.63 |
| 8 | 128 | 0.643 | 0.351 | 0.00579 | 0.0148 | 5.26 | 6.74 |
| 9 | 128 | 0.645 | 0.347 | 0.00778 | 0.0122 | 5.39 | 7.19 |
| 10 | 128 | 0.649 | 0.342 | 0.00896 | 0.0121 | 5.60 | 6.80 |
| 11 | 128 | 0.665 | 0.329 | 0.00590 | 0.0111 | 5.90 | 7.69 |
| 12 | 128 | 0.642 | 0.351 | 0.00708 | 0.0118 | 6.25 | 7.85 |
| 13 | 128 | 0.659 | 0.334 | 0.00662 | 0.00969 | 6.18 | 7.56 |
| 14 | 128 | 0.679 | 0.315 | 0.00653 | 0.00980 | 6.14 | 7.14 |
| 15 | 128 | 0.682 | 0.310 | 0.00768 | 0.0113 | 6.36 | 7.60 |
| 16 | 128 | 0.746 | 0.248 | 0.00548 | 0.0177 | 6.25 | 7.76 |
| 17 | 128 | 0.789 | 0.205 | 0.00574 | 0.0116 | 5.87 | 7.10 |
| 18 | 128 | 0.792 | 0.202 | 0.00599 | 0.0128 | 5.82 | 7.39 |
| 19 | 128 | 0.821 | 0.174 | 0.00493 | 0.0189 | 5.98 | 7.74 |
| 20 | 128 | 0.843 | 0.153 | 0.00470 | 0.0144 | 5.66 | 7.49 |
| 21 | 128 | 0.901 | 0.0968 | 0.00266 | 0.0130 | 5.52 | 7.27 |
| 22 | 128 | 0.915 | 0.0831 | 0.00211 | 0.0101 | 5.40 | 7.18 |
| 23 | 128 | 0.918 | 0.0803 | 0.00217 | 0.0101 | 5.43 | 7.18 |
| 24 | 128 | 0.936 | 0.0629 | 0.00159 | 0.0112 | 5.53 | 7.27 |
| 25 | 128 | 0.934 | 0.0645 | 0.00162 | 0.0164 | 5.69 | 7.47 |
| 26 | 128 | 0.935 | 0.0634 | 0.00161 | 0.0226 | 6.03 | 8.16 |
| 27 | 128 | 0.978 | 0.0218 | 0.000406 | 0.0124 | 5.86 | 7.08 |

## h. Anomalies

- layer 0 alone costs 0.0728 nats, 5.04 times the median layer
