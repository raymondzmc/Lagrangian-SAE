# Digest: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s42

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s42
- parent: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: af68b70d9c
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 32 neurons a layer on average (K = 896); the rate is its neighbour's, not tuned at this count
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 896.0
  - trainable.mask.initial_active: 1792.0 -> 896.0

## b. Hypothesis and predictions

**Hypothesis**

The tracked cut-off baseline on Qwen3-1.7B at its rate chosen on validation (seed 42: 0.5205 at 64 a layer at 1e-4, 0.3684 at 128 at 3e-5), for three-seed means against the frozen form. 32 a layer, seed 42.

**Predictions**

- between this seed's top-k with the correction and the frozen form
- the scale at scoring within 2% of 1
- under-trained

## c. Health flags

- reached the count: no (active_count 871.3 against K 896.0, -2.8%)
- NaN or spike: yes (0 non-finite values, 15 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.94% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.633 against train_kl_window_mean 0.679 over the last 10% of steps (-6.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.675 | 0.712 [-5.3%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.623 | 0.643 [-3.2%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.629 | 0.643 [-2.2%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 871.3 | 896.0 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1400: spike: one training batch at 3.18 nats against a mean of 0.909 before it
- step 2150: spike: one training batch at 2.50 nats against a mean of 0.818 before it
- step 2250: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2550: spike: one training batch at 2.58 nats against a mean of 0.760 before it
- step 2750: bypass matrix at 90% of its final norm
- step 4600: best validation_kl on the probe batch: 0.624 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.306 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000120)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 8.33 | - | 813 | 0.586 | 0 | 0 |
| 10 | 5.68 | 7.00 | 704 | 0.629 | 0.283 | 0.00212 |
| 20 | 4.85 | 5.12 | 898 | 0.697 | 0.620 | 0.00373 |
| 40 | 3.39 | 3.35 | 929 | 0.691 | 1.13 | 0.00657 |
| 60 | 2.04 | 2.11 | 874 | 0.693 | 1.62 | 0.00942 |
| 120 | 1.29 | 1.34 | 812 | 0.691 | 3.17 | 0.0118 |
| 220 | 1.07 | 1.13 | 847 | 0.692 | 5.16 | 0.0132 |
| 420 | 0.944 | 1.04 | 845 | 0.695 | 8.26 | 0.0157 |
| 800 | 0.841 | 0.911 | 873 | 0.704 | 12.5 | 0.0182 |
| 1450 | 0.818 | 0.887 | 853 | 0.703 | 18.3 | 0.0214 |
| 2700 | 0.730 | 0.803 | 858 | 0.704 | 24.3 | 0.0255 |
| 5000 | 0.629 | 0.670 | 871 | 0.697 | 26.3 | 0.0269 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 29.9 | 0.561 | 0.197 | 0.242 | 0.0690 | 1.31 | 1.31 |
| 1 | 33.6 | 0.451 | 0.203 | 0.346 | 0.0557 | 2.65 | 2.29 |
| 2 | 32.4 | 0.559 | 0.236 | 0.205 | 0.0705 | 3.78 | 2.80 |
| 3 | 33.9 | 0.520 | 0.191 | 0.289 | 0.0687 | 3.84 | 3.02 |
| 4 | 33.5 | 0.646 | 0.191 | 0.162 | 0.0731 | 4.34 | 2.98 |
| 5 | 32.0 | 0.685 | 0.180 | 0.134 | 0.0760 | 4.02 | 2.95 |
| 6 | 32.2 | 0.709 | 0.173 | 0.118 | 0.0731 | 4.57 | 3.10 |
| 7 | 31.2 | 0.694 | 0.174 | 0.132 | 0.0537 | 4.64 | 3.21 |
| 8 | 31.5 | 0.714 | 0.160 | 0.126 | 0.0551 | 4.74 | 3.24 |
| 9 | 30.9 | 0.683 | 0.139 | 0.177 | 0.0547 | 4.91 | 3.40 |
| 10 | 30.5 | 0.594 | 0.114 | 0.292 | 0.0595 | 4.58 | 3.58 |
| 11 | 28.9 | 0.683 | 0.133 | 0.184 | 0.0492 | 4.47 | 3.75 |
| 12 | 28.5 | 0.697 | 0.138 | 0.166 | 0.0412 | 4.51 | 3.83 |
| 13 | 29.2 | 0.701 | 0.133 | 0.166 | 0.0365 | 4.49 | 3.92 |
| 14 | 30.3 | 0.724 | 0.120 | 0.156 | 0.0352 | 4.53 | 3.97 |
| 15 | 30.3 | 0.679 | 0.112 | 0.208 | 0.0352 | 4.42 | 4.34 |
| 16 | 31.2 | 0.747 | 0.0722 | 0.181 | 0.0717 | 5.20 | 4.57 |
| 17 | 29.6 | 0.718 | 0.0540 | 0.228 | 0.0410 | 5.50 | 4.56 |
| 18 | 29.9 | 0.711 | 0.0495 | 0.240 | 0.0418 | 5.42 | 4.90 |
| 19 | 30.3 | 0.719 | 0.0375 | 0.243 | 0.0468 | 5.64 | 5.13 |
| 20 | 30.0 | 0.651 | 0.0326 | 0.317 | 0.0380 | 6.31 | 6.17 |
| 21 | 31.2 | 0.652 | 0.0269 | 0.321 | 0.0320 | 6.46 | 6.46 |
| 22 | 30.3 | 0.606 | 0.0236 | 0.371 | 0.0277 | 6.57 | 6.85 |
| 23 | 30.5 | 0.604 | 0.0228 | 0.373 | 0.0226 | 6.85 | 6.80 |
| 24 | 30.2 | 0.517 | 0.0164 | 0.466 | 0.0275 | 6.25 | 6.88 |
| 25 | 31.5 | 0.511 | 0.0143 | 0.474 | 0.0337 | 6.28 | 7.10 |
| 26 | 32.8 | 0.377 | 0.0101 | 0.613 | 0.0484 | 5.55 | 7.06 |
| 27 | 34.9 | 0.411 | 0.00321 | 0.586 | 0.131 | 3.36 | 6.31 |

## h. Anomalies

- none flagged
