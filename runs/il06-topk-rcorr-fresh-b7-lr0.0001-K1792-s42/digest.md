# Digest: il06-topk-rcorr-fresh-b7-lr0.0001-K1792-s42

## a. Header

- run: il06-topk-rcorr-fresh-b7-lr0.0001-K1792-s42
- parent: il06-topk-rcorr-fresh-b4-lr0.0001-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 37125 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 297,000 contexts in place of 160,000: every context of the extended file's training pool, once (7.4 times the old budget; B4's last leg)
- config diff from the parent:
  - optim.train_contexts: 160000 -> 297000

## b. Hypothesis and predictions

**Hypothesis**

B4's stop rule: no run at 4 times the tokens had flattened (the baseline's validation KL was still falling by 1.2% and 5.7% over its last 20% of tokens). This is the longest run the fresh text allows.

**Predictions**

- lower than at 4 times (0.3510); doubling gave 7.6% and then 11.8% at rate 1e-4
- converged by the rule (under 1% over the last 20% of tokens)? Expected: only at 3e-5, if at all
- at this length 3e-5 is at least as good as 1e-4 (at 4 times it was 2.8% behind)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 13 of 782 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.25% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.322 against train_kl_window_mean 0.322 over the last 10% of steps (+0.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.321 | 0.321 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.314 | 0.314 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.314 | 0.314 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 37125 | 37125 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 3050: spike: one training batch at 1.53 nats against a mean of 0.567 before it
- step 9500: spike: one training batch at 1.47 nats against a mean of 0.512 before it
- step 15500: re-mixing matrix at 90% of its final change
- step 15750: output_share_from_bypass at 90% of its final value
- step 16750: bypass matrix at 90% of its final norm
- step 16750: spike: one training batch at 1.31 nats against a mean of 0.414 before it
- step 35300: correction_update_to_weight_ratio under 1e-4 from here on
- step 37125: best validation_kl on the probe batch: 0.314 nats
- step 37125: kept set never stops changing (final rate 0.310 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.35 | 2.23 | 1790 | 1.00 | 0.169 | 0.00379 |
| 20 | 1.65 | 1.72 | 1790 | 1.00 | 0.424 | 0.00874 |
| 50 | 0.945 | 0.987 | 1790 | 1.00 | 1.08 | 0.0174 |
| 120 | 0.759 | 0.766 | 1790 | 1.00 | 2.62 | 0.0247 |
| 270 | 0.694 | 0.730 | 1790 | 1.00 | 5.22 | 0.0335 |
| 600 | 0.614 | 0.629 | 1790 | 1.00 | 8.43 | 0.0425 |
| 1400 | 0.576 | 0.582 | 1790 | 1.00 | 14.4 | 0.0575 |
| 3150 | 0.609 | 0.597 | 1790 | 1.00 | 23.2 | 0.0787 |
| 7150 | 0.497 | 0.499 | 1790 | 1.00 | 34.9 | 0.104 |
| 16300 | 0.420 | 0.425 | 1790 | 1.00 | 48.9 | 0.132 |
| 37125 | 0.314 | 0.332 | 1790 | 1.00 | 53.4 | 0.146 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.335 | 0.530 | 0.136 | 0.176 | 11.3 | 6.49 |
| 1 | 64.0 | 0.394 | 0.447 | 0.159 | 0.152 | 9.85 | 6.06 |
| 2 | 64.0 | 0.405 | 0.445 | 0.149 | 0.158 | 10.3 | 6.44 |
| 3 | 64.0 | 0.462 | 0.405 | 0.132 | 0.136 | 10.0 | 7.29 |
| 4 | 64.0 | 0.521 | 0.370 | 0.109 | 0.111 | 9.62 | 7.69 |
| 5 | 64.0 | 0.493 | 0.387 | 0.120 | 0.114 | 10.2 | 7.55 |
| 6 | 64.0 | 0.526 | 0.391 | 0.0826 | 0.0996 | 10.3 | 7.89 |
| 7 | 64.0 | 0.533 | 0.364 | 0.103 | 0.0775 | 10.5 | 7.90 |
| 8 | 64.0 | 0.515 | 0.378 | 0.107 | 0.0714 | 10.6 | 7.89 |
| 9 | 64.0 | 0.511 | 0.357 | 0.132 | 0.0672 | 10.2 | 8.06 |
| 10 | 64.0 | 0.480 | 0.334 | 0.186 | 0.0640 | 9.95 | 8.22 |
| 11 | 64.0 | 0.508 | 0.355 | 0.137 | 0.0570 | 10.2 | 8.39 |
| 12 | 64.0 | 0.494 | 0.356 | 0.150 | 0.0453 | 10.4 | 8.61 |
| 13 | 64.0 | 0.493 | 0.367 | 0.141 | 0.0464 | 10.4 | 8.82 |
| 14 | 64.0 | 0.503 | 0.351 | 0.146 | 0.0492 | 10.3 | 9.13 |
| 15 | 64.0 | 0.467 | 0.332 | 0.200 | 0.0940 | 10.3 | 9.57 |
| 16 | 64.0 | 0.524 | 0.289 | 0.187 | 0.0702 | 9.81 | 10.4 |
| 17 | 64.0 | 0.615 | 0.215 | 0.170 | 0.0482 | 9.96 | 10.6 |
| 18 | 64.0 | 0.601 | 0.214 | 0.186 | 0.0482 | 9.80 | 11.1 |
| 19 | 64.0 | 0.599 | 0.183 | 0.218 | 0.0586 | 9.53 | 11.8 |
| 20 | 64.0 | 0.576 | 0.161 | 0.262 | 0.0492 | 9.46 | 11.9 |
| 21 | 64.0 | 0.583 | 0.123 | 0.294 | 0.0463 | 9.42 | 12.0 |
| 22 | 64.0 | 0.554 | 0.113 | 0.333 | 0.0370 | 9.63 | 11.6 |
| 23 | 64.0 | 0.574 | 0.111 | 0.315 | 0.0335 | 10.3 | 11.6 |
| 24 | 64.0 | 0.523 | 0.0925 | 0.384 | 0.0372 | 10.5 | 12.0 |
| 25 | 64.0 | 0.527 | 0.108 | 0.365 | 0.0452 | 10.7 | 13.1 |
| 26 | 64.0 | 0.519 | 0.103 | 0.378 | 0.0665 | 10.1 | 14.8 |
| 27 | 64.0 | 0.335 | 0.0458 | 0.619 | 0.208 | 8.60 | 14.8 |

## h. Anomalies

- layers whose output is more than half bypass: [0]
