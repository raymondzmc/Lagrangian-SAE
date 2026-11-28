# Digest: il17-topk-rcorr-fresh-b1-lr3e-05-order0-K3584-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr3e-05-order0-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: e079f45bd4
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the data order is 0 in place of 42; the seed stays 42 (128 neurons a layer; the correction at 3e-05)
- config diff from the parent:
  - data.order_seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

The paired noise on Qwen3-1.7B at the rate without spikes. At 1e-4 and 64 a layer the data order moved the run by 4.7% (0.5480 and 0.5739), with 13 and 25 spike windows; at 3e-5 there was none, so the noise should be smaller there. No new method. At 128 this is the noise at the rate that came out best.

**Predictions**

- within 2% of the reference (0.4049): less than half the noise at 1e-4
- no spike windows
- both orders at 3e-5 stay below the run at 1e-4 (0.4363)

Nothing in this arm draws random numbers, so this run is also the baseline's seed 0 at this rate (seed and data order were one number in every run on Qwen3-0.6B).

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.06% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.403 against train_kl_window_mean 0.416 over the last 10% of steps (-3.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.421 | 0.405 [+4.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.396 | 0.380 [+4.2%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.396 | 0.380 [+4.2%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 230: spike: one training batch at 3.02 nats against a mean of 0.713 before it
- step 2050: output_share_from_bypass at 90% of its final value
- step 2200: spike: one training batch at 1.12 nats against a mean of 0.471 before it
- step 2500: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 3500: correction_update_to_weight_ratio under 1e-4 from here on
- step 4350: spike: one training batch at 1.02 nats against a mean of 0.414 before it
- step 5000: best validation_kl on the probe batch: 0.396 nats
- step 5000: kept set never stops changing (final rate 0.234 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.35 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.96 | 2.74 | 3580 | 1.00 | 0.0778 | 0.000409 |
| 20 | 1.59 | 1.94 | 3580 | 1.00 | 0.221 | 0.00119 |
| 40 | 1.21 | 1.46 | 3580 | 1.00 | 0.506 | 0.00248 |
| 60 | 0.893 | 1.29 | 3580 | 1.00 | 0.729 | 0.00341 |
| 120 | 0.712 | 0.857 | 3580 | 1.00 | 1.35 | 0.00516 |
| 220 | 0.623 | 0.713 | 3580 | 1.00 | 2.19 | 0.00626 |
| 420 | 0.548 | 0.584 | 3580 | 1.00 | 3.26 | 0.00751 |
| 800 | 0.516 | 0.553 | 3580 | 1.00 | 4.68 | 0.00872 |
| 1450 | 0.465 | 0.516 | 3580 | 1.00 | 6.49 | 0.0101 |
| 2700 | 0.430 | 0.439 | 3580 | 1.00 | 8.52 | 0.0115 |
| 5000 | 0.396 | 0.415 | 3580 | 1.00 | 9.25 | 0.0121 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.647 | 0.0903 | 0.262 | 0.0552 | 0.430 | 0.377 |
| 1 | 128 | 0.474 | 0.110 | 0.416 | 0.0399 | 0.688 | 0.706 |
| 2 | 128 | 0.605 | 0.136 | 0.259 | 0.0525 | 1.38 | 1.14 |
| 3 | 128 | 0.536 | 0.103 | 0.361 | 0.0518 | 1.40 | 1.24 |
| 4 | 128 | 0.665 | 0.111 | 0.224 | 0.0506 | 1.54 | 1.20 |
| 5 | 128 | 0.726 | 0.105 | 0.169 | 0.0490 | 1.43 | 1.18 |
| 6 | 128 | 0.761 | 0.0988 | 0.140 | 0.0466 | 1.60 | 1.22 |
| 7 | 128 | 0.743 | 0.100 | 0.157 | 0.0402 | 1.51 | 1.25 |
| 8 | 128 | 0.761 | 0.0938 | 0.146 | 0.0331 | 1.55 | 1.26 |
| 9 | 128 | 0.718 | 0.0808 | 0.201 | 0.0312 | 1.53 | 1.30 |
| 10 | 128 | 0.624 | 0.0628 | 0.313 | 0.0306 | 1.54 | 1.33 |
| 11 | 128 | 0.744 | 0.0686 | 0.187 | 0.0240 | 1.48 | 1.34 |
| 12 | 128 | 0.765 | 0.0749 | 0.160 | 0.0232 | 1.50 | 1.40 |
| 13 | 128 | 0.768 | 0.0712 | 0.161 | 0.0175 | 1.54 | 1.41 |
| 14 | 128 | 0.790 | 0.0641 | 0.146 | 0.0163 | 1.50 | 1.43 |
| 15 | 128 | 0.743 | 0.0629 | 0.194 | 0.0182 | 1.58 | 1.58 |
| 16 | 128 | 0.811 | 0.0380 | 0.150 | 0.0266 | 1.81 | 1.65 |
| 17 | 128 | 0.746 | 0.0283 | 0.226 | 0.0143 | 1.90 | 1.66 |
| 18 | 128 | 0.754 | 0.0236 | 0.222 | 0.0149 | 1.91 | 1.70 |
| 19 | 128 | 0.761 | 0.0158 | 0.223 | 0.0182 | 1.96 | 1.77 |
| 20 | 128 | 0.700 | 0.0126 | 0.287 | 0.0133 | 2.17 | 2.04 |
| 21 | 128 | 0.701 | 0.00982 | 0.289 | 0.0110 | 2.24 | 2.12 |
| 22 | 128 | 0.661 | 0.00831 | 0.331 | 0.0100 | 2.32 | 2.26 |
| 23 | 128 | 0.666 | 0.00755 | 0.327 | 0.00905 | 2.40 | 2.25 |
| 24 | 128 | 0.581 | 0.00554 | 0.414 | 0.0112 | 2.29 | 2.28 |
| 25 | 128 | 0.590 | 0.00469 | 0.406 | 0.0181 | 2.32 | 2.33 |
| 26 | 128 | 0.475 | 0.00361 | 0.521 | 0.0259 | 2.19 | 2.38 |
| 27 | 128 | 0.403 | 0.00112 | 0.596 | 0.0250 | 1.56 | 2.27 |

## h. Anomalies

- none flagged
