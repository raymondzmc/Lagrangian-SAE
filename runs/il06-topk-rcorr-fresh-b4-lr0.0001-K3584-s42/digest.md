# Digest: il06-topk-rcorr-fresh-b4-lr0.0001-K3584-s42

## a. Header

- run: il06-topk-rcorr-fresh-b4-lr0.0001-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: e869a961c4
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 20000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 160,000 contexts in place of 40,000, every context read once
- config diff from the parent:
  - optim.train_contexts: 40000 -> 160000

## b. Hypothesis and predictions

**Hypothesis**

Top-k with the correction at 160,000 contexts at 128 a layer: the matched-token baseline of the frozen form's long run. Seed 42.

**Predictions**

- about 18% below its 40,000-context value (0.3339), as at 64 a layer (0.4304 to 0.3510)
- still improving at the end

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 21 of 439 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.49% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.269 against train_kl_window_mean 0.273 over the last 10% of steps (-1.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.273 | 0.273 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.270 | 0.270 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.270 | 0.270 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 20000 | 20000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 850: spike: one training batch at 1.45 nats against a mean of 0.529 before it
- step 3000: spike: one training batch at 1.26 nats against a mean of 0.463 before it
- step 7950: output_share_from_bypass at 90% of its final value
- step 8000: re-mixing matrix at 90% of its final change
- step 8500: bypass matrix at 90% of its final norm
- step 13650: spike: one training batch at 1.10 nats against a mean of 0.315 before it
- step 19900: best validation_kl on the probe batch: 0.266 nats
- step 19900: correction_update_to_weight_ratio under 1e-4 from here on
- step 20000: kept set never stops changing (final rate 0.162 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.83 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.30 | 1.26 | 3580 | 1.00 | 0.166 | 0.00337 |
| 20 | 0.871 | 1.03 | 3580 | 1.00 | 0.398 | 0.00754 |
| 50 | 0.630 | 0.670 | 3580 | 1.00 | 1.03 | 0.0143 |
| 100 | 0.551 | 0.582 | 3580 | 1.00 | 2.26 | 0.0202 |
| 210 | 0.514 | 0.538 | 3580 | 1.00 | 4.48 | 0.0276 |
| 450 | 0.549 | 0.547 | 3580 | 1.00 | 7.97 | 0.0388 |
| 950 | 0.465 | 0.514 | 3580 | 1.00 | 12.0 | 0.0489 |
| 2050 | 0.444 | 0.452 | 3580 | 1.00 | 17.9 | 0.0623 |
| 4350 | 0.420 | 0.420 | 3580 | 1.00 | 25.5 | 0.0798 |
| 9350 | 0.343 | 0.353 | 3580 | 1.00 | 33.7 | 0.0976 |
| 20000 | 0.270 | 0.275 | 3580 | 1.00 | 35.9 | 0.105 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.387 | 0.463 | 0.150 | 0.128 | 7.32 | 4.68 |
| 1 | 128 | 0.419 | 0.402 | 0.179 | 0.116 | 6.77 | 4.60 |
| 2 | 128 | 0.448 | 0.382 | 0.171 | 0.106 | 7.04 | 4.80 |
| 3 | 128 | 0.506 | 0.348 | 0.145 | 0.0998 | 6.97 | 5.29 |
| 4 | 128 | 0.563 | 0.324 | 0.113 | 0.0801 | 6.70 | 5.56 |
| 5 | 128 | 0.549 | 0.336 | 0.115 | 0.0811 | 7.01 | 5.53 |
| 6 | 128 | 0.582 | 0.335 | 0.0833 | 0.0751 | 7.17 | 5.76 |
| 7 | 128 | 0.582 | 0.314 | 0.104 | 0.0545 | 7.27 | 5.79 |
| 8 | 128 | 0.576 | 0.319 | 0.105 | 0.0480 | 7.34 | 5.76 |
| 9 | 128 | 0.573 | 0.298 | 0.130 | 0.0463 | 6.99 | 5.83 |
| 10 | 128 | 0.539 | 0.275 | 0.186 | 0.0445 | 6.80 | 5.86 |
| 11 | 128 | 0.580 | 0.284 | 0.136 | 0.0388 | 6.91 | 5.91 |
| 12 | 128 | 0.572 | 0.281 | 0.147 | 0.0323 | 6.99 | 5.98 |
| 13 | 128 | 0.572 | 0.291 | 0.137 | 0.0295 | 7.05 | 6.10 |
| 14 | 128 | 0.584 | 0.272 | 0.144 | 0.0342 | 6.95 | 6.25 |
| 15 | 128 | 0.559 | 0.248 | 0.194 | 0.0459 | 6.92 | 6.51 |
| 16 | 128 | 0.621 | 0.208 | 0.171 | 0.0445 | 6.44 | 6.94 |
| 17 | 128 | 0.673 | 0.161 | 0.166 | 0.0310 | 6.70 | 6.96 |
| 18 | 128 | 0.673 | 0.153 | 0.174 | 0.0294 | 6.60 | 7.13 |
| 19 | 128 | 0.675 | 0.125 | 0.200 | 0.0348 | 6.33 | 7.44 |
| 20 | 128 | 0.652 | 0.106 | 0.242 | 0.0272 | 6.24 | 7.46 |
| 21 | 128 | 0.648 | 0.0771 | 0.275 | 0.0245 | 6.17 | 7.41 |
| 22 | 128 | 0.615 | 0.0694 | 0.316 | 0.0180 | 6.34 | 7.20 |
| 23 | 128 | 0.630 | 0.0674 | 0.303 | 0.0184 | 6.71 | 7.18 |
| 24 | 128 | 0.578 | 0.0568 | 0.366 | 0.0190 | 6.87 | 7.38 |
| 25 | 128 | 0.589 | 0.0662 | 0.344 | 0.0245 | 6.96 | 7.88 |
| 26 | 128 | 0.589 | 0.0626 | 0.348 | 0.0382 | 6.59 | 8.60 |
| 27 | 128 | 0.367 | 0.0297 | 0.603 | 0.130 | 5.59 | 8.42 |

## h. Anomalies

- none flagged
