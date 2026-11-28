# Digest: il06-joint-fresh-b2-lr3e-05-K1792-s42

## a. Header

- run: il06-joint-fresh-b2-lr3e-05-K1792-s42
- parent: il06-joint-fresh-b1-lr3e-05-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 10000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm (thresholds at 0.1, the multiplier) at 64 a layer on the extended token file, 2 times 40,000 contexts, each read once; the correction at 3e-05
- config diff from the parent:
  - optim.train_contexts: 40000 -> 80000
  - trainable.mask.average_from_step: 4750 -> 9500

## b. Hypothesis and predictions

**Hypothesis**

Part B4: the joint arm's learning curve beside the baseline's at the same rate and budget. At 5,000 steps on the old text it led the baseline by 12.7% at 1e-4.

**Predictions**

- compare with il06-topk-rcorr-fresh-b2-lr3e-05-K1792-s42 at matched tokens along the run and at its end
- the lead at the end of the run: if it shrinks as the budget grows, the 5,000-step ordering was partly the baseline's slower start; if it holds, the selection is worth it at convergence
- the count ends within 1% of K; validation not above training by more than 2%
- its final slope beside the baseline's: at 5,000 steps it was -1.5% against -2.9%

## c. Health flags

- reached the count: no (active_count 1759 against K 1792, -1.8%)
- NaN or spike: yes (0 non-finite values, 1 of 239 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.43% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.359 against train_kl_window_mean 0.360 over the last 10% of steps (-0.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.358 | 0.416 [-13.8%] | 0.989 [-63.8%] | 0.379 [-5.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.360 | 0.406 [-11.5%] | 0.961 [-62.6%] | 0.363 [-1.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.361 | 0.406 [-11.2%] | 0.957 [-62.3%] | 0.362 [-0.3%] |
| active_count, final step (neurons per token; nearer K is better) | 1759 | 1792 | 1763 | 1782 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 10000 | 10000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 360: spike: one training batch at 1.43 nats against a mean of 0.710 before it
- step 3450: selection numbers at 90% of their final movement
- step 4600: output_share_from_bypass at 90% of its final value
- step 5250: re-mixing matrix at 90% of its final change
- step 5500: bypass matrix at 90% of its final norm
- step 6600: correction_update_to_weight_ratio under 1e-4 from here on
- step 9950: best validation_kl on the probe batch: 0.353 nats
- step 10000: active_count never settles within 1% of K
- step 10000: multiplier within 1% of its final value (0.115) from here on
- step 10000: kept set never stops changing (final rate 0.216 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 | 0 |
| 10 | 4.33 | 4.19 | 3480 | 0.800 | 0.00557 | 0.189 | 0.0602 | 0.00179 |
| 20 | 3.38 | 3.31 | 4390 | 2.65 | 0.0181 | 0.191 | 0.160 | 0.00408 |
| 40 | 1.99 | 1.85 | 3130 | 3.82 | 0.0841 | 0.242 | 0.356 | 0.00846 |
| 80 | 1.13 | 1.20 | 1740 | 4.43 | 0.309 | 0.315 | 0.713 | 0.0155 |
| 160 | 0.862 | 0.841 | 1740 | 3.93 | 0.398 | 0.343 | 1.25 | 0.0197 |
| 320 | 0.711 | 0.717 | 1690 | 3.10 | 0.481 | 0.362 | 1.88 | 0.0226 |
| 650 | 0.586 | 0.627 | 1760 | 1.61 | 0.588 | 0.385 | 2.85 | 0.0259 |
| 1250 | 0.537 | 0.540 | 1770 | 0.392 | 0.717 | 0.389 | 4.19 | 0.0308 |
| 2500 | 0.476 | 0.479 | 1760 | 0.209 | 0.901 | 0.392 | 6.26 | 0.0383 |
| 5000 | 0.405 | 0.420 | 1790 | 0.110 | 1.09 | 0.395 | 8.66 | 0.0466 |
| 10000 | 0.361 | 0.360 | 1760 | 0.115 | 1.11 | 0.407 | 9.75 | 0.0506 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 42.4 | 0.532 | 0.222 | 0.246 | 0.0808 | 0.518 | 1.07 | 0.955 |
| 1 | 25.1 | 0.408 | 0.230 | 0.362 | 0.0659 | 0.923 | 1.37 | 1.25 |
| 2 | 23.1 | 0.422 | 0.246 | 0.332 | 0.0702 | 0.851 | 1.49 | 1.40 |
| 3 | 21.9 | 0.500 | 0.205 | 0.295 | 0.0674 | 0.952 | 1.63 | 1.49 |
| 4 | 23.1 | 0.579 | 0.205 | 0.216 | 0.0621 | 0.949 | 1.73 | 1.52 |
| 5 | 29.2 | 0.574 | 0.217 | 0.209 | 0.0591 | 0.819 | 1.70 | 1.51 |
| 6 | 31.5 | 0.634 | 0.218 | 0.148 | 0.0551 | 0.830 | 1.81 | 1.57 |
| 7 | 28.1 | 0.619 | 0.203 | 0.178 | 0.0412 | 0.831 | 1.77 | 1.61 |
| 8 | 27.7 | 0.604 | 0.215 | 0.181 | 0.0344 | 0.785 | 1.81 | 1.62 |
| 9 | 28.4 | 0.568 | 0.201 | 0.231 | 0.0354 | 0.754 | 1.73 | 1.68 |
| 10 | 35.0 | 0.515 | 0.173 | 0.312 | 0.0325 | 0.784 | 1.68 | 1.77 |
| 11 | 30.6 | 0.548 | 0.210 | 0.242 | 0.0308 | 0.751 | 1.72 | 1.80 |
| 12 | 28.1 | 0.541 | 0.216 | 0.243 | 0.0286 | 0.757 | 1.70 | 1.82 |
| 13 | 26.8 | 0.558 | 0.204 | 0.239 | 0.0242 | 0.791 | 1.71 | 1.88 |
| 14 | 35.1 | 0.583 | 0.189 | 0.228 | 0.0256 | 0.800 | 1.76 | 1.91 |
| 15 | 40.2 | 0.556 | 0.171 | 0.273 | 0.0288 | 0.841 | 1.83 | 2.04 |
| 16 | 108 | 0.706 | 0.107 | 0.187 | 0.0308 | 0.860 | 1.96 | 2.14 |
| 17 | 67.8 | 0.678 | 0.0949 | 0.227 | 0.0247 | 0.974 | 2.18 | 2.17 |
| 18 | 89.3 | 0.687 | 0.0902 | 0.223 | 0.0240 | 1.12 | 2.21 | 2.34 |
| 19 | 128 | 0.699 | 0.0663 | 0.235 | 0.0244 | 1.16 | 2.16 | 2.43 |
| 20 | 118 | 0.663 | 0.0569 | 0.280 | 0.0204 | 1.38 | 2.18 | 2.47 |
| 21 | 120 | 0.646 | 0.0394 | 0.314 | 0.0165 | 1.86 | 2.15 | 2.45 |
| 22 | 94.7 | 0.602 | 0.0347 | 0.364 | 0.0129 | 2.39 | 2.08 | 2.41 |
| 23 | 85.3 | 0.621 | 0.0325 | 0.346 | 0.0112 | 2.98 | 2.10 | 2.37 |
| 24 | 90.4 | 0.566 | 0.0256 | 0.409 | 0.0110 | 3.07 | 2.03 | 2.38 |
| 25 | 114 | 0.587 | 0.0246 | 0.389 | 0.0110 | 2.79 | 2.04 | 2.43 |
| 26 | 158 | 0.606 | 0.0201 | 0.373 | 0.0132 | 2.46 | 2.03 | 2.53 |
| 27 | 110 | 0.385 | 0.00794 | 0.607 | 0.0157 | 3.27 | 1.45 | 2.61 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
