# Digest: il17-topk-rcorr-fresh-b1-lr1e-05-K3584-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr1e-05-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: e079f45bd4
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the correction at 1e-05 in place of 3e-05 (128 neurons a layer, 2.08% of a layer; Qwen3-1.7B, 20,000 fresh contexts)
- config diff from the parent:
  - optim.lr: 3e-05 -> 1e-05

## b. Hypothesis and predictions

**Hypothesis**

The baseline's rate grid on Qwen3-1.7B extended down by one value, as the first seven runs' prediction said it would be if 3e-5 came out best: it did at 128 a layer (0.4049 against 0.4363 at 1e-4), and at 64 the two are 3.7% apart (0.5689 and 0.5480) with a data-order noise of 4.7%. No new method. On 26 Nov the baseline's chosen rate on this model was 1e-5 at 5% and 10% of a layer.

**Predictions**

- within 4.7% of 3e-5's 0.4049 or above it; if more than 4.7% below, the grid goes down once more (3e-6)
- no spike windows (3e-5 had none; 1e-4 had 13 to 25)
- still improving at the end, more steeply than 3e-5 (-5.4% over the last 20% of tokens)

The baseline's rate at each count is the one with the lowest validation KL at exactly K, averaged over the data orders run at that rate.

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.08% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.439 against train_kl_window_mean 0.453 over the last 10% of steps (-3.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.451 | 0.405 [+11.3%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.433 | 0.380 [+13.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.433 | 0.380 [+13.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 10: correction_update_to_weight_ratio under 1e-4 from here on
- step 2150: output_share_from_bypass at 90% of its final value
- step 2700: re-mixing matrix at 90% of its final change
- step 2850: bypass matrix at 90% of its final norm
- step 4250: best validation_kl on the probe batch: 0.428 nats
- step 5000: kept set never stops changing (final rate 0.223 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.41 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 2.21 | 2.69 | 3580 | 1.00 | 0.0280 | 0.000164 |
| 20 | 1.87 | 2.44 | 3580 | 1.00 | 0.0905 | 0.000554 |
| 40 | 1.58 | 1.74 | 3580 | 1.00 | 0.246 | 0.00145 |
| 60 | 1.20 | 1.52 | 3580 | 1.00 | 0.378 | 0.00209 |
| 120 | 0.823 | 0.904 | 3580 | 1.00 | 0.731 | 0.00366 |
| 220 | 0.676 | 0.877 | 3580 | 1.00 | 1.05 | 0.00470 |
| 420 | 0.608 | 0.645 | 3580 | 1.00 | 1.47 | 0.00577 |
| 800 | 0.537 | 0.576 | 3580 | 1.00 | 2.07 | 0.00687 |
| 1450 | 0.489 | 0.524 | 3580 | 1.00 | 2.82 | 0.00782 |
| 2700 | 0.459 | 0.474 | 3580 | 1.00 | 3.70 | 0.00885 |
| 5000 | 0.433 | 0.448 | 3580 | 1.00 | 4.10 | 0.00941 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.656 | 0.0793 | 0.265 | 0.0568 | 0.273 | 0.254 |
| 1 | 128 | 0.480 | 0.0944 | 0.425 | 0.0418 | 0.425 | 0.423 |
| 2 | 128 | 0.635 | 0.0956 | 0.269 | 0.0526 | 0.566 | 0.492 |
| 3 | 128 | 0.541 | 0.0751 | 0.384 | 0.0508 | 0.538 | 0.534 |
| 4 | 128 | 0.676 | 0.0849 | 0.239 | 0.0552 | 0.647 | 0.530 |
| 5 | 128 | 0.739 | 0.0806 | 0.180 | 0.0512 | 0.598 | 0.533 |
| 6 | 128 | 0.772 | 0.0780 | 0.150 | 0.0476 | 0.662 | 0.559 |
| 7 | 128 | 0.755 | 0.0783 | 0.166 | 0.0418 | 0.642 | 0.575 |
| 8 | 128 | 0.771 | 0.0734 | 0.155 | 0.0341 | 0.668 | 0.586 |
| 9 | 128 | 0.721 | 0.0671 | 0.212 | 0.0306 | 0.667 | 0.619 |
| 10 | 128 | 0.621 | 0.0506 | 0.328 | 0.0314 | 0.685 | 0.633 |
| 11 | 128 | 0.749 | 0.0564 | 0.195 | 0.0243 | 0.648 | 0.640 |
| 12 | 128 | 0.768 | 0.0620 | 0.170 | 0.0230 | 0.650 | 0.666 |
| 13 | 128 | 0.769 | 0.0598 | 0.171 | 0.0172 | 0.673 | 0.679 |
| 14 | 128 | 0.791 | 0.0537 | 0.155 | 0.0165 | 0.692 | 0.697 |
| 15 | 128 | 0.745 | 0.0522 | 0.203 | 0.0180 | 0.766 | 0.777 |
| 16 | 128 | 0.815 | 0.0306 | 0.154 | 0.0265 | 0.901 | 0.812 |
| 17 | 128 | 0.742 | 0.0228 | 0.235 | 0.0146 | 0.928 | 0.798 |
| 18 | 128 | 0.749 | 0.0193 | 0.232 | 0.0148 | 0.903 | 0.822 |
| 19 | 128 | 0.753 | 0.0128 | 0.234 | 0.0185 | 0.909 | 0.838 |
| 20 | 128 | 0.688 | 0.00983 | 0.302 | 0.0128 | 0.988 | 0.943 |
| 21 | 128 | 0.686 | 0.00745 | 0.306 | 0.0103 | 1.000 | 0.965 |
| 22 | 128 | 0.645 | 0.00597 | 0.349 | 0.00893 | 1.01 | 1.01 |
| 23 | 128 | 0.651 | 0.00527 | 0.343 | 0.00846 | 1.03 | 0.998 |
| 24 | 128 | 0.567 | 0.00387 | 0.429 | 0.0111 | 0.984 | 1.00 |
| 25 | 128 | 0.575 | 0.00310 | 0.422 | 0.0178 | 0.988 | 1.03 |
| 26 | 128 | 0.465 | 0.00222 | 0.532 | 0.0248 | 0.928 | 1.04 |
| 27 | 128 | 0.360 | 0.000763 | 0.639 | 0.0236 | 0.665 | 1.00 |

## h. Anomalies

- none flagged
