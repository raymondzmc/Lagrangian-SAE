# Digest: il06-topk-remix-K4312-s42

## a. Header

- run: il06-topk-remix-K4312-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon
- change from the parent: the correction has no bypass from the MLP's input: re-mixing matrix and offset only
- config diff from the parent:
  - trainable.correction: recon_skip -> recon

## b. Hypothesis and predictions

**Hypothesis**

Baseline for the pair without the bypass. B says the bypass is what makes the selection matter little, so removing it should bring the mask's gain back (see il06-joint-remix-K4312-s42).

**Predictions**

- validation KL above the baseline's with the bypass (on Qwen2.5-0.5B the bypass carried most of the correction's gain)
- output_share_from_bypass is 0; correction_recon_change_from_start larger than in the baseline
- re-mixing matrix carried by few directions: correction_recon_top8_direction_share above 0.5

## c. Health flags

- reached the count: yes (active_count 4312 against K 4312, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.01% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.324 against train_kl_window_mean 0.337 over the last 10% of steps (-3.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.334 | 0.309 [+8.0%] | 0.611 [-45.3%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.321 | 0.294 [+8.9%] | 0.590 [-45.6%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.321 | 0.294 [+8.9%] | 0.600 [-46.5%] | - |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | - |
| trained numbers (count) | 29388800 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2350: re-mixing matrix at 90% of its final change
- step 4300: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.321 nats
- step 5000: kept set never stops changing (final rate 0.203 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.64 | - | 4310 | 1.00 | 0 | 0 |
| 10 | 1.39 | 1.21 | 4310 | 1.00 | 0.167 | 0 |
| 20 | 1.15 | 0.963 | 4310 | 1.00 | 0.472 | 0 |
| 40 | 0.707 | 0.744 | 4310 | 1.00 | 1.03 | 0 |
| 60 | 0.619 | 0.669 | 4310 | 1.00 | 1.58 | 0 |
| 120 | 0.523 | 0.535 | 4310 | 1.00 | 3.32 | 0 |
| 220 | 0.472 | 0.488 | 4310 | 1.00 | 5.36 | 0 |
| 420 | 0.445 | 0.438 | 4310 | 1.00 | 8.08 | 0 |
| 800 | 0.408 | 0.421 | 4310 | 1.00 | 11.6 | 0 |
| 1450 | 0.386 | 0.381 | 4310 | 1.00 | 15.6 | 0 |
| 2700 | 0.349 | 0.364 | 4310 | 1.00 | 19.3 | 0 |
| 5000 | 0.321 | 0.343 | 4310 | 1.00 | 20.6 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start |
|---|---|---|---|---|---|---|
| 0 | 154 | 0.706 | 0 | 0.294 | 0.0637 | 3.32 |
| 1 | 154 | 0.591 | 0 | 0.409 | 0.0508 | 3.95 |
| 2 | 154 | 0.664 | 0 | 0.336 | 0.0579 | 4.08 |
| 3 | 154 | 0.683 | 0 | 0.317 | 0.0575 | 4.17 |
| 4 | 154 | 0.757 | 0 | 0.243 | 0.0504 | 4.26 |
| 5 | 154 | 0.767 | 0 | 0.233 | 0.0444 | 4.13 |
| 6 | 154 | 0.828 | 0 | 0.172 | 0.0393 | 4.19 |
| 7 | 154 | 0.790 | 0 | 0.210 | 0.0304 | 4.09 |
| 8 | 154 | 0.795 | 0 | 0.205 | 0.0238 | 4.18 |
| 9 | 154 | 0.759 | 0 | 0.241 | 0.0227 | 4.10 |
| 10 | 154 | 0.695 | 0 | 0.305 | 0.0237 | 4.06 |
| 11 | 154 | 0.773 | 0 | 0.227 | 0.0185 | 4.04 |
| 12 | 154 | 0.757 | 0 | 0.243 | 0.0175 | 4.03 |
| 13 | 154 | 0.770 | 0 | 0.230 | 0.0144 | 4.04 |
| 14 | 154 | 0.777 | 0 | 0.223 | 0.0147 | 4.01 |
| 15 | 154 | 0.709 | 0 | 0.291 | 0.0197 | 4.02 |
| 16 | 154 | 0.799 | 0 | 0.201 | 0.0254 | 3.94 |
| 17 | 154 | 0.760 | 0 | 0.240 | 0.0169 | 4.02 |
| 18 | 154 | 0.764 | 0 | 0.236 | 0.0175 | 3.90 |
| 19 | 154 | 0.751 | 0 | 0.249 | 0.0231 | 3.75 |
| 20 | 154 | 0.710 | 0 | 0.290 | 0.0181 | 3.68 |
| 21 | 154 | 0.684 | 0 | 0.316 | 0.0160 | 3.60 |
| 22 | 154 | 0.631 | 0 | 0.369 | 0.0114 | 3.64 |
| 23 | 154 | 0.651 | 0 | 0.349 | 0.0119 | 3.75 |
| 24 | 154 | 0.585 | 0 | 0.415 | 0.0122 | 3.75 |
| 25 | 154 | 0.608 | 0 | 0.392 | 0.0154 | 3.80 |
| 26 | 154 | 0.616 | 0 | 0.384 | 0.0228 | 3.59 |
| 27 | 154 | 0.373 | 0 | 0.627 | 0.0187 | 2.70 |

## h. Anomalies

- none flagged
