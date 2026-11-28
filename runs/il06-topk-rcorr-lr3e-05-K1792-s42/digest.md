# Digest: il06-topk-rcorr-lr3e-05-K1792-s42

## a. Header

- run: il06-topk-rcorr-lr3e-05-K1792-s42
- parent: il06-topk-rcorr-lr0.0001-K1792-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the correction's rate is 3e-05 in place of 1e-4
- config diff from the parent:
  - optim.lr: 0.0001 -> 3e-05

## b. Hypothesis and predictions

**Hypothesis**

Set-up check B3: the three-value grid at 8 contexts an update.

**Predictions**

- worse than 1e-4: at 5% a rate of 1e-5 was 13% worse than 1e-4
- if this rate is the best of the three, the grid is extended by one value on its side before a level is chosen

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.47% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.472 against train_kl_window_mean 0.472 over the last 10% of steps (+0.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.469 | 0.435 [+8.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.469 | 0.429 [+9.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.469 | 0.429 [+9.3%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2400: output_share_from_bypass at 90% of its final value
- step 2750: re-mixing matrix at 90% of its final change
- step 2800: bypass matrix at 90% of its final norm
- step 3300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4350: best validation_kl on the probe batch: 0.467 nats
- step 5000: kept set never stops changing (final rate 0.228 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.60 | 2.43 | 1790 | 1.00 | 0.0538 | 0.00135 |
| 20 | 2.25 | 2.18 | 1790 | 1.00 | 0.160 | 0.00377 |
| 40 | 1.45 | 1.45 | 1790 | 1.00 | 0.376 | 0.00844 |
| 60 | 1.10 | 1.17 | 1790 | 1.00 | 0.567 | 0.0123 |
| 120 | 0.860 | 0.894 | 1790 | 1.00 | 1.04 | 0.0176 |
| 220 | 0.764 | 0.762 | 1790 | 1.00 | 1.61 | 0.0214 |
| 420 | 0.677 | 0.667 | 1790 | 1.00 | 2.45 | 0.0255 |
| 800 | 0.607 | 0.615 | 1790 | 1.00 | 3.62 | 0.0304 |
| 1450 | 0.559 | 0.546 | 1790 | 1.00 | 5.07 | 0.0358 |
| 2700 | 0.509 | 0.519 | 1790 | 1.00 | 6.67 | 0.0419 |
| 5000 | 0.469 | 0.481 | 1790 | 1.00 | 7.42 | 0.0450 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.573 | 0.177 | 0.250 | 0.0722 | 0.756 | 0.680 |
| 1 | 64.0 | 0.468 | 0.175 | 0.357 | 0.0619 | 0.905 | 0.866 |
| 2 | 64.0 | 0.511 | 0.195 | 0.294 | 0.0679 | 1.03 | 0.999 |
| 3 | 64.0 | 0.560 | 0.159 | 0.281 | 0.0639 | 1.15 | 1.05 |
| 4 | 64.0 | 0.628 | 0.166 | 0.206 | 0.0569 | 1.22 | 1.05 |
| 5 | 64.0 | 0.642 | 0.170 | 0.189 | 0.0507 | 1.17 | 1.04 |
| 6 | 64.0 | 0.700 | 0.165 | 0.135 | 0.0494 | 1.25 | 1.08 |
| 7 | 64.0 | 0.685 | 0.154 | 0.161 | 0.0349 | 1.21 | 1.10 |
| 8 | 64.0 | 0.679 | 0.157 | 0.163 | 0.0289 | 1.25 | 1.11 |
| 9 | 64.0 | 0.649 | 0.146 | 0.205 | 0.0271 | 1.17 | 1.14 |
| 10 | 64.0 | 0.581 | 0.136 | 0.283 | 0.0282 | 1.16 | 1.18 |
| 11 | 64.0 | 0.650 | 0.144 | 0.206 | 0.0255 | 1.16 | 1.20 |
| 12 | 64.0 | 0.641 | 0.145 | 0.214 | 0.0235 | 1.16 | 1.22 |
| 13 | 64.0 | 0.646 | 0.147 | 0.207 | 0.0199 | 1.20 | 1.26 |
| 14 | 64.0 | 0.651 | 0.144 | 0.205 | 0.0205 | 1.21 | 1.30 |
| 15 | 64.0 | 0.612 | 0.133 | 0.255 | 0.0237 | 1.29 | 1.37 |
| 16 | 64.0 | 0.693 | 0.103 | 0.204 | 0.0374 | 1.36 | 1.48 |
| 17 | 64.0 | 0.679 | 0.0818 | 0.239 | 0.0235 | 1.60 | 1.50 |
| 18 | 64.0 | 0.674 | 0.0809 | 0.245 | 0.0267 | 1.58 | 1.64 |
| 19 | 64.0 | 0.661 | 0.0612 | 0.278 | 0.0389 | 1.59 | 1.74 |
| 20 | 64.0 | 0.619 | 0.0506 | 0.331 | 0.0305 | 1.70 | 1.83 |
| 21 | 64.0 | 0.593 | 0.0371 | 0.370 | 0.0265 | 1.75 | 1.91 |
| 22 | 64.0 | 0.553 | 0.0322 | 0.415 | 0.0212 | 1.82 | 1.95 |
| 23 | 64.0 | 0.581 | 0.0313 | 0.388 | 0.0199 | 1.87 | 1.97 |
| 24 | 64.0 | 0.522 | 0.0240 | 0.454 | 0.0214 | 1.82 | 2.00 |
| 25 | 64.0 | 0.545 | 0.0241 | 0.431 | 0.0289 | 1.84 | 2.06 |
| 26 | 64.0 | 0.551 | 0.0213 | 0.428 | 0.0421 | 1.80 | 2.12 |
| 27 | 64.0 | 0.367 | 0.00698 | 0.626 | 0.0415 | 1.30 | 2.01 |

## h. Anomalies

- none flagged
