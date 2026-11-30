# Digest: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-ck-K3584-s0

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-ck-K3584-s0
- parent: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s0
- git commit: 64e0d027ed
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 3560 against K 3584, -0.7%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.20% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.294 against train_kl_window_mean 0.307 over the last 10% of steps (-4.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.306 | 0.306 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.294 | 0.294 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.294 | 0.294 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3560 | 3560 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2200: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3250: correction_update_to_weight_ratio under 1e-4 from here on
- step 4800: best validation_kl on the probe batch: 0.287 nats
- step 4900: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.217 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.94 | - | 3690 | 0.750 | 0 | 0 |
| 10 | 1.67 | 1.40 | 3850 | 0.748 | 0.0511 | 0.00113 |
| 20 | 1.47 | 1.12 | 4010 | 0.741 | 0.156 | 0.00322 |
| 40 | 0.839 | 0.814 | 3660 | 0.760 | 0.346 | 0.00681 |
| 60 | 0.657 | 0.688 | 3600 | 0.769 | 0.519 | 0.00958 |
| 120 | 0.521 | 0.562 | 3560 | 0.769 | 1.03 | 0.0143 |
| 220 | 0.468 | 0.486 | 3580 | 0.772 | 1.62 | 0.0178 |
| 420 | 0.429 | 0.429 | 3570 | 0.770 | 2.44 | 0.0214 |
| 800 | 0.391 | 0.398 | 3550 | 0.769 | 3.52 | 0.0258 |
| 1450 | 0.366 | 0.376 | 3530 | 0.768 | 4.79 | 0.0307 |
| 2700 | 0.318 | 0.335 | 3550 | 0.767 | 6.07 | 0.0354 |
| 5000 | 0.294 | 0.302 | 3560 | 0.762 | 6.57 | 0.0376 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 129 | 0.603 | 0.153 | 0.244 | 0.0541 | 0.682 | 0.625 |
| 1 | 132 | 0.496 | 0.166 | 0.338 | 0.0427 | 0.967 | 0.918 |
| 2 | 131 | 0.541 | 0.179 | 0.280 | 0.0526 | 1.11 | 1.03 |
| 3 | 133 | 0.588 | 0.145 | 0.267 | 0.0438 | 1.14 | 1.06 |
| 4 | 131 | 0.650 | 0.155 | 0.195 | 0.0455 | 1.18 | 1.08 |
| 5 | 127 | 0.663 | 0.157 | 0.180 | 0.0418 | 1.15 | 1.08 |
| 6 | 126 | 0.718 | 0.154 | 0.128 | 0.0412 | 1.21 | 1.12 |
| 7 | 124 | 0.706 | 0.142 | 0.152 | 0.0307 | 1.19 | 1.14 |
| 8 | 124 | 0.701 | 0.146 | 0.153 | 0.0245 | 1.23 | 1.14 |
| 9 | 123 | 0.678 | 0.133 | 0.189 | 0.0231 | 1.20 | 1.16 |
| 10 | 124 | 0.617 | 0.123 | 0.260 | 0.0237 | 1.18 | 1.19 |
| 11 | 123 | 0.690 | 0.125 | 0.185 | 0.0206 | 1.19 | 1.20 |
| 12 | 122 | 0.679 | 0.126 | 0.195 | 0.0197 | 1.21 | 1.21 |
| 13 | 124 | 0.689 | 0.126 | 0.185 | 0.0162 | 1.23 | 1.23 |
| 14 | 126 | 0.697 | 0.118 | 0.185 | 0.0164 | 1.23 | 1.25 |
| 15 | 126 | 0.653 | 0.115 | 0.232 | 0.0187 | 1.28 | 1.31 |
| 16 | 128 | 0.740 | 0.0831 | 0.177 | 0.0269 | 1.28 | 1.38 |
| 17 | 126 | 0.709 | 0.0731 | 0.218 | 0.0168 | 1.44 | 1.40 |
| 18 | 126 | 0.714 | 0.0689 | 0.217 | 0.0190 | 1.43 | 1.49 |
| 19 | 127 | 0.707 | 0.0507 | 0.243 | 0.0240 | 1.40 | 1.54 |
| 20 | 126 | 0.666 | 0.0417 | 0.292 | 0.0181 | 1.40 | 1.58 |
| 21 | 126 | 0.639 | 0.0300 | 0.331 | 0.0147 | 1.39 | 1.59 |
| 22 | 126 | 0.599 | 0.0256 | 0.376 | 0.00989 | 1.37 | 1.56 |
| 23 | 125 | 0.623 | 0.0236 | 0.354 | 0.00795 | 1.38 | 1.54 |
| 24 | 127 | 0.566 | 0.0184 | 0.416 | 0.00753 | 1.35 | 1.53 |
| 25 | 130 | 0.594 | 0.0182 | 0.388 | 0.00832 | 1.36 | 1.55 |
| 26 | 133 | 0.608 | 0.0149 | 0.377 | 0.0139 | 1.34 | 1.58 |
| 27 | 134 | 0.387 | 0.00491 | 0.608 | 0.0113 | 0.964 | 1.53 |

## h. Anomalies

- none flagged
