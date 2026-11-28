# Digest: il06-topk-rcorr-10k-K4312-s42

## a. Header

- run: il06-topk-rcorr-10k-K4312-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 10000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 10,000 steps in place of 5,000 (a second pass over the 40,000 training contexts); the cosine schedule stretches with it
- config diff from the parent:
  - optim.repeat: False -> True
  - optim.train_contexts: 40000 -> 80000

## b. Hypothesis and predictions

**Hypothesis**

E: the baseline was still improving by 2.5% per 500 steps at step 5,000.

**Predictions**

- validation KL at exactly K more than 5% below the 5,000-step baseline's 0.309
- still improving at the end: yes again, by less
- train-validation gap stays negative (no over-fitting from the second pass); if validation is above training, the second pass is memorised

## c. Health flags

- reached the count: yes (active_count 4312 against K 4312, +0.0%)
- NaN or spike: yes (0 non-finite values, 18 of 239 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.27% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.280 against train_kl_window_mean 0.253 over the last 10% of steps (+10.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.285 | 0.309 [-7.8%] | 0.611 [-53.3%] | 0.297 [-4.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.272 | 0.294 [-7.6%] | 0.590 [-53.9%] | 0.289 [-5.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.272 | 0.294 [-7.6%] | 0.600 [-54.6%] | 0.289 [-5.9%] |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58748928 | 58748928 | 86016 | 58834944 |
| training steps (count) | 10000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 250: spike: one training batch at 3.48 nats against a mean of 0.514 before it
- step 460: spike: one training batch at 1.63 nats against a mean of 0.514 before it
- step 2900: spike: one training batch at 4.42 nats against a mean of 0.405 before it
- step 3900: output_share_from_bypass at 90% of its final value
- step 4300: bypass matrix at 90% of its final norm
- step 4350: re-mixing matrix at 90% of its final change
- step 10000: best validation_kl on the probe batch: 0.272 nats
- step 10000: kept set never stops changing (final rate 0.182 per 100 steps)
- step 10000: correction never stops changing (final ratio 0.000111)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.64 | - | 4310 | 1.00 | 0 | 0 |
| 10 | 1.03 | 1.14 | 4310 | 1.00 | 0.152 | 0.00305 |
| 20 | 0.755 | 0.847 | 4310 | 1.00 | 0.373 | 0.00688 |
| 40 | 0.582 | 0.639 | 4310 | 1.00 | 0.799 | 0.0121 |
| 80 | 0.498 | 0.532 | 4310 | 1.00 | 1.72 | 0.0173 |
| 160 | 0.472 | 0.513 | 4310 | 1.00 | 3.67 | 0.0244 |
| 320 | 0.542 | 0.579 | 4310 | 1.00 | 7.50 | 0.0401 |
| 650 | 0.466 | 0.499 | 4310 | 1.00 | 10.5 | 0.0454 |
| 1250 | 0.445 | 0.473 | 4310 | 1.00 | 13.3 | 0.0513 |
| 2500 | 0.408 | 0.416 | 4310 | 1.00 | 17.6 | 0.0614 |
| 5000 | 0.349 | 0.369 | 4310 | 1.00 | 22.8 | 0.0728 |
| 10000 | 0.272 | 0.254 | 4310 | 1.00 | 24.5 | 0.0771 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 154 | 0.451 | 0.374 | 0.175 | 0.121 | 3.76 | 2.88 |
| 1 | 154 | 0.466 | 0.320 | 0.214 | 0.0877 | 4.40 | 3.29 |
| 2 | 154 | 0.633 | 0.236 | 0.130 | 0.0816 | 4.63 | 3.55 |
| 3 | 154 | 0.537 | 0.290 | 0.173 | 0.0716 | 4.69 | 3.77 |
| 4 | 154 | 0.592 | 0.279 | 0.128 | 0.0666 | 4.58 | 3.90 |
| 5 | 154 | 0.587 | 0.288 | 0.126 | 0.0640 | 4.69 | 3.89 |
| 6 | 154 | 0.633 | 0.277 | 0.0903 | 0.0503 | 4.79 | 4.02 |
| 7 | 154 | 0.626 | 0.261 | 0.113 | 0.0375 | 4.88 | 4.05 |
| 8 | 154 | 0.624 | 0.263 | 0.113 | 0.0361 | 4.95 | 4.07 |
| 9 | 154 | 0.617 | 0.240 | 0.143 | 0.0317 | 4.64 | 4.10 |
| 10 | 154 | 0.579 | 0.220 | 0.201 | 0.0341 | 4.56 | 4.15 |
| 11 | 154 | 0.633 | 0.224 | 0.143 | 0.0269 | 4.71 | 4.14 |
| 12 | 154 | 0.625 | 0.221 | 0.155 | 0.0251 | 4.73 | 4.15 |
| 13 | 154 | 0.632 | 0.224 | 0.144 | 0.0222 | 4.75 | 4.20 |
| 14 | 154 | 0.646 | 0.208 | 0.146 | 0.0242 | 4.68 | 4.28 |
| 15 | 154 | 0.622 | 0.187 | 0.192 | 0.0270 | 4.63 | 4.40 |
| 16 | 154 | 0.691 | 0.151 | 0.158 | 0.0313 | 4.36 | 4.62 |
| 17 | 154 | 0.703 | 0.124 | 0.174 | 0.0214 | 4.58 | 4.66 |
| 18 | 154 | 0.707 | 0.116 | 0.177 | 0.0215 | 4.62 | 4.83 |
| 19 | 154 | 0.706 | 0.0922 | 0.202 | 0.0264 | 4.59 | 5.03 |
| 20 | 154 | 0.681 | 0.0773 | 0.242 | 0.0201 | 4.55 | 5.08 |
| 21 | 154 | 0.667 | 0.0560 | 0.277 | 0.0182 | 4.43 | 5.10 |
| 22 | 154 | 0.628 | 0.0505 | 0.322 | 0.0133 | 4.69 | 5.02 |
| 23 | 154 | 0.647 | 0.0480 | 0.305 | 0.0140 | 4.89 | 5.01 |
| 24 | 154 | 0.594 | 0.0393 | 0.367 | 0.0142 | 4.95 | 5.13 |
| 25 | 154 | 0.615 | 0.0440 | 0.341 | 0.0184 | 5.07 | 5.38 |
| 26 | 154 | 0.613 | 0.0412 | 0.346 | 0.0278 | 4.81 | 5.68 |
| 27 | 154 | 0.400 | 0.0179 | 0.582 | 0.0605 | 3.94 | 5.49 |

## h. Anomalies

- none flagged
