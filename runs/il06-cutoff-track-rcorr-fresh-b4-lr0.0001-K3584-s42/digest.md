# Digest: il06-cutoff-track-rcorr-fresh-b4-lr0.0001-K3584-s42

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b4-lr0.0001-K3584-s42
- parent: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: e869a961c4
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 20000 steps; mask kind threshold; correction recon_skip
- change from the parent: 160,000 contexts in place of 40,000, every context read once
- config diff from the parent:
  - optim.train_contexts: 40000 -> 160000

## b. Hypothesis and predictions

**Hypothesis**

The tracked cut-off baseline at 160,000 contexts at 128 a layer: the second matched-token baseline of the frozen form's long run. Seed 42.

**Predictions**

- between top-k and the frozen form at the same tokens
- the scale at scoring within 2% of 1

## c. Health flags

- reached the count: yes (active_count 3561 against K 3584, -0.6%)
- NaN or spike: yes (0 non-finite values, 25 of 439 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.73% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.258 against train_kl_window_mean 0.262 over the last 10% of steps (-1.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.261 | 0.273 [-4.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.253 | 0.270 [-6.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.254 | 0.270 [-5.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3561 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 20000 | 20000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 1.81 nats against a mean of 0.519 before it
- step 3450: spike: one training batch at 1.59 nats against a mean of 0.448 before it
- step 7500: spike: one training batch at 1.87 nats against a mean of 0.374 before it
- step 7600: re-mixing matrix at 90% of its final change
- step 7600: output_share_from_bypass at 90% of its final value
- step 7750: bypass matrix at 90% of its final norm
- step 19500: best validation_kl on the probe batch: 0.253 nats
- step 19500: correction_update_to_weight_ratio under 1e-4 from here on
- step 19900: active_count within 1% of K from here on
- step 20000: kept set never stops changing (final rate 0.161 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | 0.751 | 0 | 0 |
| 10 | 1.47 | 1.22 | 4160 | 0.732 | 0.164 | 0.00320 |
| 20 | 0.886 | 0.921 | 3910 | 0.753 | 0.393 | 0.00717 |
| 50 | 0.562 | 0.607 | 3650 | 0.776 | 1.01 | 0.0140 |
| 100 | 0.512 | 0.529 | 3590 | 0.775 | 2.21 | 0.0197 |
| 210 | 0.484 | 0.493 | 3540 | 0.781 | 4.41 | 0.0275 |
| 450 | 0.519 | 0.538 | 3610 | 0.797 | 8.51 | 0.0410 |
| 950 | 0.451 | 0.470 | 3560 | 0.788 | 12.0 | 0.0484 |
| 2050 | 0.467 | 0.530 | 3560 | 0.792 | 17.3 | 0.0622 |
| 4350 | 0.398 | 0.421 | 3570 | 0.789 | 25.0 | 0.0794 |
| 9350 | 0.342 | 0.349 | 3540 | 0.784 | 33.3 | 0.0995 |
| 20000 | 0.254 | 0.263 | 3560 | 0.771 | 34.9 | 0.105 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 129 | 0.354 | 0.501 | 0.145 | 0.170 | 7.04 | 4.98 |
| 1 | 131 | 0.388 | 0.436 | 0.177 | 0.150 | 6.78 | 4.98 |
| 2 | 131 | 0.426 | 0.408 | 0.166 | 0.109 | 6.92 | 4.96 |
| 3 | 132 | 0.504 | 0.351 | 0.144 | 0.102 | 6.94 | 5.32 |
| 4 | 132 | 0.563 | 0.324 | 0.113 | 0.0796 | 6.68 | 5.56 |
| 5 | 129 | 0.549 | 0.334 | 0.117 | 0.0781 | 6.97 | 5.53 |
| 6 | 128 | 0.584 | 0.331 | 0.0850 | 0.0687 | 7.15 | 5.76 |
| 7 | 125 | 0.580 | 0.315 | 0.105 | 0.0543 | 7.22 | 5.79 |
| 8 | 125 | 0.574 | 0.319 | 0.107 | 0.0489 | 7.28 | 5.76 |
| 9 | 124 | 0.571 | 0.294 | 0.135 | 0.0452 | 6.92 | 5.83 |
| 10 | 125 | 0.539 | 0.272 | 0.189 | 0.0465 | 6.75 | 5.85 |
| 11 | 124 | 0.579 | 0.282 | 0.139 | 0.0385 | 6.86 | 5.89 |
| 12 | 123 | 0.570 | 0.280 | 0.150 | 0.0330 | 6.94 | 5.96 |
| 13 | 124 | 0.572 | 0.290 | 0.138 | 0.0317 | 7.00 | 6.09 |
| 14 | 126 | 0.585 | 0.270 | 0.145 | 0.0357 | 6.89 | 6.22 |
| 15 | 127 | 0.561 | 0.243 | 0.196 | 0.0461 | 6.82 | 6.46 |
| 16 | 128 | 0.628 | 0.203 | 0.169 | 0.0430 | 6.30 | 6.85 |
| 17 | 127 | 0.671 | 0.157 | 0.172 | 0.0311 | 6.60 | 6.85 |
| 18 | 127 | 0.670 | 0.152 | 0.178 | 0.0319 | 6.53 | 7.09 |
| 19 | 128 | 0.677 | 0.125 | 0.198 | 0.0362 | 6.24 | 7.40 |
| 20 | 127 | 0.651 | 0.106 | 0.244 | 0.0283 | 6.03 | 7.40 |
| 21 | 126 | 0.646 | 0.0770 | 0.277 | 0.0253 | 5.91 | 7.29 |
| 22 | 125 | 0.613 | 0.0689 | 0.318 | 0.0174 | 5.90 | 7.04 |
| 23 | 124 | 0.631 | 0.0656 | 0.304 | 0.0145 | 6.13 | 6.95 |
| 24 | 125 | 0.580 | 0.0558 | 0.365 | 0.0152 | 6.18 | 7.08 |
| 25 | 127 | 0.596 | 0.0650 | 0.339 | 0.0173 | 6.21 | 7.47 |
| 26 | 130 | 0.596 | 0.0615 | 0.343 | 0.0307 | 5.91 | 8.12 |
| 27 | 132 | 0.366 | 0.0320 | 0.602 | 0.125 | 5.15 | 8.18 |

## h. Anomalies

- layers whose output is more than half bypass: [0]
