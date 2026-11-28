# Digest: il06-topk-rcorr-acc4-lr0.0001-K1792-s42

## a. Header

- run: il06-topk-rcorr-acc4-lr0.0001-K1792-s42
- parent: il06-topk-rcorr-lr0.0001-K1792-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 1250 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 32 contexts an update (four batches of 8 accumulated) and 1,250 updates in place of 8 contexts and 5,000: the same 40,000 contexts read, the warm-up over the same 800
- config diff from the parent:
  - optim.accumulate: 1 -> 4
  - optim.warmup_steps: 100 -> 25

## b. Hypothesis and predictions

**Hypothesis**

Set-up check B3: does a larger batch, at the same text read, train the correction better? The gradient is noisier at 8 contexts; with a quarter of the updates the larger batch has to make each one count four times.

**Predictions**

- with Adam, four times fewer updates at the same rate move the weights less: at the same rate this run is expected to be worse than 8 contexts an update, and its best rate to be the highest of the three
- compared at matched contexts read along the curve, not only at the end
- if the best of these three is within 3% of the best at 8 contexts, the levels are equal by KL and the cheaper one is kept

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 64 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.61% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.455 against train_kl_window_mean 0.460 over the last 10% of steps (-1.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.457 | 0.435 [+5.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.451 | 0.429 [+5.1%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.451 | 0.429 [+5.1%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 1250 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 600: output_share_from_bypass at 90% of its final value
- step 700: re-mixing matrix at 90% of its final change
- step 700: bypass matrix at 90% of its final norm
- step 1150: correction_update_to_weight_ratio under 1e-4 from here on
- step 1250: best validation_kl on the probe batch: 0.451 nats
- step 1250: kept set never stops changing (final rate 0.236 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 1.56 | 1.99 | 1790 | 1.00 | 0.566 | 0.0106 |
| 20 | 1.01 | 1.23 | 1790 | 1.00 | 1.32 | 0.0198 |
| 30 | 0.880 | 0.962 | 1790 | 1.00 | 1.91 | 0.0234 |
| 40 | 0.806 | 0.864 | 1790 | 1.00 | 2.27 | 0.0249 |
| 70 | 0.717 | 0.754 | 1790 | 1.00 | 2.91 | 0.0264 |
| 110 | 0.664 | 0.681 | 1790 | 1.00 | 3.61 | 0.0287 |
| 180 | 0.610 | 0.632 | 1790 | 1.00 | 4.69 | 0.0320 |
| 290 | 0.572 | 0.582 | 1790 | 1.00 | 6.05 | 0.0364 |
| 480 | 0.525 | 0.536 | 1790 | 1.00 | 7.67 | 0.0414 |
| 750 | 0.495 | 0.490 | 1790 | 1.00 | 8.92 | 0.0455 |
| 1250 | 0.451 | 0.462 | 1790 | 1.00 | 9.55 | 0.0478 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.576 | 0.173 | 0.251 | 0.0749 | 0.677 | 0.626 |
| 1 | 64.0 | 0.466 | 0.191 | 0.344 | 0.0640 | 1.08 | 1.01 |
| 2 | 64.0 | 0.504 | 0.218 | 0.279 | 0.0722 | 1.35 | 1.26 |
| 3 | 64.0 | 0.554 | 0.175 | 0.271 | 0.0636 | 1.52 | 1.32 |
| 4 | 64.0 | 0.627 | 0.175 | 0.199 | 0.0577 | 1.61 | 1.29 |
| 5 | 64.0 | 0.639 | 0.179 | 0.182 | 0.0518 | 1.52 | 1.26 |
| 6 | 64.0 | 0.694 | 0.176 | 0.129 | 0.0498 | 1.68 | 1.35 |
| 7 | 64.0 | 0.680 | 0.165 | 0.155 | 0.0354 | 1.61 | 1.38 |
| 8 | 64.0 | 0.675 | 0.168 | 0.158 | 0.0297 | 1.65 | 1.37 |
| 9 | 64.0 | 0.646 | 0.156 | 0.198 | 0.0280 | 1.53 | 1.39 |
| 10 | 64.0 | 0.579 | 0.145 | 0.276 | 0.0282 | 1.51 | 1.46 |
| 11 | 64.0 | 0.645 | 0.155 | 0.199 | 0.0258 | 1.49 | 1.47 |
| 12 | 64.0 | 0.638 | 0.152 | 0.210 | 0.0240 | 1.49 | 1.49 |
| 13 | 64.0 | 0.646 | 0.154 | 0.200 | 0.0203 | 1.53 | 1.53 |
| 14 | 64.0 | 0.652 | 0.150 | 0.199 | 0.0210 | 1.54 | 1.56 |
| 15 | 64.0 | 0.611 | 0.139 | 0.249 | 0.0242 | 1.61 | 1.67 |
| 16 | 64.0 | 0.693 | 0.106 | 0.201 | 0.0378 | 1.75 | 1.80 |
| 17 | 64.0 | 0.682 | 0.0857 | 0.233 | 0.0242 | 2.01 | 1.85 |
| 18 | 64.0 | 0.677 | 0.0839 | 0.239 | 0.0271 | 2.02 | 2.01 |
| 19 | 64.0 | 0.663 | 0.0644 | 0.273 | 0.0394 | 1.99 | 2.17 |
| 20 | 64.0 | 0.621 | 0.0531 | 0.326 | 0.0310 | 2.19 | 2.29 |
| 21 | 64.0 | 0.595 | 0.0387 | 0.366 | 0.0271 | 2.24 | 2.42 |
| 22 | 64.0 | 0.556 | 0.0338 | 0.410 | 0.0217 | 2.38 | 2.49 |
| 23 | 64.0 | 0.585 | 0.0328 | 0.382 | 0.0205 | 2.47 | 2.53 |
| 24 | 64.0 | 0.527 | 0.0258 | 0.447 | 0.0217 | 2.40 | 2.60 |
| 25 | 64.0 | 0.550 | 0.0262 | 0.424 | 0.0289 | 2.44 | 2.69 |
| 26 | 64.0 | 0.554 | 0.0229 | 0.423 | 0.0419 | 2.32 | 2.75 |
| 27 | 64.0 | 0.380 | 0.00760 | 0.612 | 0.0412 | 1.51 | 2.51 |

## h. Anomalies

- none flagged
