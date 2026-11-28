# Digest: il17-topk-rcorr-fresh-b1-lr1e-05-K1792-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr1e-05-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K1792-s42
- git commit: e079f45bd4
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the correction at 1e-05 in place of 3e-05 (64 neurons a layer, 1.04% of a layer; Qwen3-1.7B, 20,000 fresh contexts)
- config diff from the parent:
  - optim.lr: 3e-05 -> 1e-05

## b. Hypothesis and predictions

**Hypothesis**

The baseline's rate grid on Qwen3-1.7B extended down by one value, as the first seven runs' prediction said it would be if 3e-5 came out best: it did at 128 a layer (0.4049 against 0.4363 at 1e-4), and at 64 the two are 3.7% apart (0.5689 and 0.5480) with a data-order noise of 4.7%. No new method. On 26 Nov the baseline's chosen rate on this model was 1e-5 at 5% and 10% of a layer.

**Predictions**

- above both 3e-5 and 1e-4 at this count (slower, with 5.1M tokens): the grid is then bracketed at 64
- no spike windows (3e-5 had none; 1e-4 had 13 to 25)
- still improving at the end, more steeply than 3e-5 (-2.9% over the last 20% of tokens)

The baseline's rate at each count is the one with the lowest validation KL at exactly K, averaged over the data orders run at that rate.

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.90% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.613 against train_kl_window_mean 0.648 over the last 10% of steps (-5.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.652 | 0.548 [+19.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.602 | 0.510 [+18.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.602 | 0.510 [+18.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 10: correction_update_to_weight_ratio under 1e-4 from here on
- step 2200: output_share_from_bypass at 90% of its final value
- step 2850: re-mixing matrix at 90% of its final change
- step 3000: bypass matrix at 90% of its final norm
- step 5000: best validation_kl on the probe batch: 0.602 nats
- step 5000: kept set never stops changing (final rate 0.245 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.98 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 4.79 | 5.01 | 1790 | 1.00 | 0.0266 | 0.000173 |
| 20 | 4.24 | 4.25 | 1790 | 1.00 | 0.0825 | 0.000571 |
| 40 | 3.31 | 3.19 | 1790 | 1.00 | 0.225 | 0.00152 |
| 60 | 2.70 | 2.81 | 1790 | 1.00 | 0.377 | 0.00246 |
| 120 | 1.34 | 1.64 | 1790 | 1.00 | 0.759 | 0.00476 |
| 220 | 1.04 | 1.29 | 1790 | 1.00 | 1.11 | 0.00636 |
| 420 | 0.846 | 0.962 | 1790 | 1.00 | 1.55 | 0.00742 |
| 800 | 0.756 | 0.838 | 1790 | 1.00 | 2.16 | 0.00873 |
| 1450 | 0.711 | 0.758 | 1790 | 1.00 | 2.94 | 0.00986 |
| 2700 | 0.647 | 0.682 | 1790 | 1.00 | 3.90 | 0.0111 |
| 5000 | 0.602 | 0.638 | 1790 | 1.00 | 4.39 | 0.0118 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.642 | 0.0849 | 0.273 | 0.0889 | 0.200 | 0.158 |
| 1 | 64.0 | 0.446 | 0.101 | 0.453 | 0.0531 | 0.308 | 0.314 |
| 2 | 64.0 | 0.610 | 0.118 | 0.272 | 0.0603 | 0.529 | 0.485 |
| 3 | 64.0 | 0.526 | 0.0915 | 0.383 | 0.0600 | 0.553 | 0.533 |
| 4 | 64.0 | 0.671 | 0.0963 | 0.233 | 0.0655 | 0.669 | 0.524 |
| 5 | 64.0 | 0.731 | 0.0900 | 0.179 | 0.0615 | 0.609 | 0.521 |
| 6 | 64.0 | 0.762 | 0.0869 | 0.151 | 0.0514 | 0.671 | 0.550 |
| 7 | 64.0 | 0.744 | 0.0877 | 0.169 | 0.0467 | 0.635 | 0.571 |
| 8 | 64.0 | 0.761 | 0.0810 | 0.158 | 0.0403 | 0.652 | 0.586 |
| 9 | 64.0 | 0.705 | 0.0754 | 0.219 | 0.0383 | 0.658 | 0.629 |
| 10 | 64.0 | 0.595 | 0.0594 | 0.346 | 0.0380 | 0.687 | 0.652 |
| 11 | 64.0 | 0.722 | 0.0671 | 0.211 | 0.0309 | 0.638 | 0.661 |
| 12 | 64.0 | 0.737 | 0.0757 | 0.187 | 0.0290 | 0.657 | 0.699 |
| 13 | 64.0 | 0.738 | 0.0732 | 0.189 | 0.0223 | 0.693 | 0.717 |
| 14 | 64.0 | 0.758 | 0.0672 | 0.174 | 0.0216 | 0.724 | 0.744 |
| 15 | 64.0 | 0.708 | 0.0639 | 0.228 | 0.0237 | 0.785 | 0.833 |
| 16 | 64.0 | 0.788 | 0.0379 | 0.174 | 0.0414 | 0.971 | 0.875 |
| 17 | 64.0 | 0.718 | 0.0278 | 0.254 | 0.0215 | 1.01 | 0.862 |
| 18 | 64.0 | 0.719 | 0.0242 | 0.257 | 0.0226 | 0.984 | 0.907 |
| 19 | 64.0 | 0.721 | 0.0166 | 0.262 | 0.0296 | 1.02 | 0.930 |
| 20 | 64.0 | 0.650 | 0.0129 | 0.337 | 0.0212 | 1.13 | 1.08 |
| 21 | 64.0 | 0.648 | 0.00994 | 0.342 | 0.0199 | 1.13 | 1.12 |
| 22 | 64.0 | 0.606 | 0.00821 | 0.385 | 0.0158 | 1.16 | 1.19 |
| 23 | 64.0 | 0.610 | 0.00744 | 0.383 | 0.0154 | 1.20 | 1.18 |
| 24 | 64.0 | 0.520 | 0.00533 | 0.475 | 0.0201 | 1.10 | 1.18 |
| 25 | 64.0 | 0.521 | 0.00425 | 0.475 | 0.0277 | 1.08 | 1.20 |
| 26 | 64.0 | 0.409 | 0.00288 | 0.588 | 0.0386 | 0.986 | 1.22 |
| 27 | 64.0 | 0.330 | 0.000998 | 0.669 | 0.0545 | 0.668 | 1.13 |

## h. Anomalies

- none flagged
