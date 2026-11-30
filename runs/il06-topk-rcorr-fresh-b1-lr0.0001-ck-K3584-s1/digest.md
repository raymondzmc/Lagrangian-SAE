# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K3584-s1

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K3584-s1
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s1
- git commit: 64e0d027ed
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.84% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.323 against train_kl_window_mean 0.332 over the last 10% of steps (-2.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.330 | 0.330 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.320 | 0.320 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.320 | 0.320 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 350: spike: one training batch at 1.48 nats against a mean of 0.495 before it
- step 1100: spike: one training batch at 1.44 nats against a mean of 0.466 before it
- step 1950: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 3250: spike: one training batch at 1.17 nats against a mean of 0.374 before it
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.317 nats
- step 5000: kept set never stops changing (final rate 0.203 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.70 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.12 | 1.33 | 3580 | 1.00 | 0.147 | 0.00301 |
| 20 | 0.871 | 1.03 | 3580 | 1.00 | 0.365 | 0.00684 |
| 40 | 0.686 | 0.711 | 3580 | 1.00 | 0.773 | 0.0124 |
| 60 | 0.607 | 0.634 | 3580 | 1.00 | 1.14 | 0.0149 |
| 120 | 0.557 | 0.570 | 3580 | 1.00 | 2.60 | 0.0213 |
| 220 | 0.509 | 0.534 | 3580 | 1.00 | 4.36 | 0.0266 |
| 420 | 0.501 | 0.540 | 3580 | 1.00 | 7.03 | 0.0348 |
| 800 | 0.482 | 0.475 | 3580 | 1.00 | 10.0 | 0.0426 |
| 1450 | 0.454 | 0.494 | 3580 | 1.00 | 13.3 | 0.0511 |
| 2700 | 0.384 | 0.379 | 3580 | 1.00 | 16.4 | 0.0587 |
| 5000 | 0.320 | 0.337 | 3580 | 1.00 | 17.4 | 0.0616 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.499 | 0.303 | 0.198 | 0.0863 | 2.25 | 1.84 |
| 1 | 128 | 0.459 | 0.282 | 0.259 | 0.0699 | 2.90 | 2.29 |
| 2 | 128 | 0.480 | 0.284 | 0.236 | 0.0703 | 3.22 | 2.55 |
| 3 | 128 | 0.552 | 0.252 | 0.196 | 0.0653 | 3.22 | 2.65 |
| 4 | 128 | 0.609 | 0.252 | 0.140 | 0.0595 | 3.22 | 2.69 |
| 5 | 128 | 0.615 | 0.250 | 0.135 | 0.0555 | 3.22 | 2.66 |
| 6 | 128 | 0.663 | 0.239 | 0.0981 | 0.0459 | 3.35 | 2.72 |
| 7 | 128 | 0.652 | 0.228 | 0.120 | 0.0348 | 3.35 | 2.74 |
| 8 | 128 | 0.658 | 0.223 | 0.119 | 0.0292 | 3.38 | 2.74 |
| 9 | 128 | 0.647 | 0.202 | 0.150 | 0.0283 | 3.27 | 2.76 |
| 10 | 128 | 0.600 | 0.187 | 0.213 | 0.0302 | 3.17 | 2.82 |
| 11 | 128 | 0.662 | 0.190 | 0.148 | 0.0245 | 3.23 | 2.84 |
| 12 | 128 | 0.655 | 0.183 | 0.162 | 0.0221 | 3.26 | 2.86 |
| 13 | 128 | 0.666 | 0.183 | 0.151 | 0.0192 | 3.29 | 2.92 |
| 14 | 128 | 0.674 | 0.173 | 0.153 | 0.0201 | 3.27 | 2.97 |
| 15 | 128 | 0.639 | 0.159 | 0.202 | 0.0250 | 3.30 | 3.08 |
| 16 | 128 | 0.716 | 0.123 | 0.161 | 0.0402 | 3.18 | 3.22 |
| 17 | 128 | 0.714 | 0.106 | 0.180 | 0.0295 | 3.41 | 3.27 |
| 18 | 128 | 0.721 | 0.0968 | 0.182 | 0.0213 | 3.41 | 3.36 |
| 19 | 128 | 0.719 | 0.0757 | 0.205 | 0.0276 | 3.34 | 3.50 |
| 20 | 128 | 0.688 | 0.0623 | 0.249 | 0.0209 | 3.36 | 3.55 |
| 21 | 128 | 0.671 | 0.0454 | 0.284 | 0.0184 | 3.35 | 3.58 |
| 22 | 128 | 0.632 | 0.0396 | 0.328 | 0.0136 | 3.48 | 3.55 |
| 23 | 128 | 0.654 | 0.0377 | 0.308 | 0.0135 | 3.63 | 3.56 |
| 24 | 128 | 0.599 | 0.0298 | 0.371 | 0.0138 | 3.67 | 3.63 |
| 25 | 128 | 0.618 | 0.0316 | 0.351 | 0.0187 | 3.74 | 3.79 |
| 26 | 128 | 0.622 | 0.0285 | 0.349 | 0.0282 | 3.55 | 3.93 |
| 27 | 128 | 0.438 | 0.0117 | 0.550 | 0.0347 | 2.68 | 3.73 |

## h. Anomalies

- none flagged
