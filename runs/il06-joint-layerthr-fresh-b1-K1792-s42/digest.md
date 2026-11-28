# Digest: il06-joint-layerthr-fresh-b1-K1792-s42

## a. Header

- run: il06-joint-layerthr-fresh-b1-K1792-s42
- parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
- git commit: 360197d4ec
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: one trained threshold a layer (28 numbers) in place of one a neuron; inside a layer the largest magnitudes are kept
- config diff from the parent:
  - trainable.mask.per: neuron -> layer

## b. Hypothesis and predictions

**Hypothesis**

The split across layers and a count free to vary by token, with magnitude ranking forced. At 154 a layer it was 9.0% below the baseline with 28 numbers. At 64 a layer, seed 42, 40,000 fresh contexts: baseline 0.4304, old joint arm 0.3807 (11.6% lower; 12.3% over three seeds). Noise line for one seed: 4.3%.

**Predictions**

- share inside own-count top-k 1.00 throughout
- if it is within 4.3% of the old joint arm, the per-neuron thresholds add nothing over a split and a free count
- if it is more than 4.3% above the old joint arm (over 0.397), the choice of neurons inside a layer is worth something at 64

## c. Health flags

- reached the count: yes (active_count 1797 against K 1792, +0.3%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.69% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.382 against train_kl_window_mean 0.389 over the last 10% of steps (-1.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.391 | 0.430 [-9.3%] | - | 0.381 [+2.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.375 | 0.422 [-11.3%] | - | 0.375 [-0.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.377 | 0.422 [-10.8%] | - | 0.379 [-0.5%] |
| active_count, final step (neurons per token; nearer K is better) | 1797 | 1792 | - | 1786 |
| trained numbers (count) | 58748956 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 460: selection numbers at 90% of their final movement
- step 2050: output_share_from_bypass at 90% of its final value
- step 2350: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.23 nats against a mean of 0.435 before it
- step 3400: spike: one training batch at 1.05 nats against a mean of 0.437 before it
- step 3500: spike: one training batch at 1.27 nats against a mean of 0.440 before it
- step 4650: active_count within 1% of K from here on
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.375 nats
- step 5000: multiplier within 1% of its final value (0.143) from here on
- step 5000: kept set never stops changing (final rate 0.218 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.09 | - | 2010 | - | 0 | 0.674 | 0 | 0 |
| 10 | 2.30 | 2.05 | 2480 | 0.409 | 0.00777 | 0.638 | 0.174 | 0.00366 |
| 20 | 1.41 | 1.37 | 2540 | 0.885 | 0.0128 | 0.631 | 0.424 | 0.00833 |
| 40 | 0.852 | 0.890 | 2160 | 1.35 | 0.0928 | 0.674 | 0.866 | 0.0147 |
| 60 | 0.815 | 0.821 | 1650 | 1.20 | 0.260 | 0.667 | 1.25 | 0.0184 |
| 120 | 0.677 | 0.699 | 1760 | 0.959 | 0.266 | 0.631 | 2.64 | 0.0242 |
| 220 | 0.624 | 0.631 | 1780 | 0.779 | 0.331 | 0.588 | 4.30 | 0.0297 |
| 420 | 0.674 | 0.590 | 1770 | 0.437 | 0.402 | 0.572 | 6.60 | 0.0367 |
| 800 | 0.523 | 0.583 | 1780 | 0.235 | 0.462 | 0.559 | 9.87 | 0.0449 |
| 1450 | 0.514 | 0.529 | 1790 | 0.219 | 0.520 | 0.541 | 13.2 | 0.0536 |
| 2700 | 0.439 | 0.458 | 1820 | 0.226 | 0.500 | 0.526 | 16.2 | 0.0610 |
| 5000 | 0.377 | 0.389 | 1800 | 0.143 | 0.465 | 0.508 | 17.3 | 0.0645 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 43.3 | 0.463 | 0.336 | 0.201 | 0.0945 | 0.171 | 2.38 | 1.97 |
| 1 | 19.1 | 0.405 | 0.324 | 0.271 | 0.114 | 0.911 | 2.97 | 2.43 |
| 2 | 25.4 | 0.428 | 0.327 | 0.245 | 0.0858 | 0.682 | 3.14 | 2.61 |
| 3 | 20.9 | 0.514 | 0.269 | 0.216 | 0.0832 | 0.970 | 3.24 | 2.67 |
| 4 | 23.2 | 0.587 | 0.261 | 0.152 | 0.0750 | 0.970 | 3.22 | 2.70 |
| 5 | 30.1 | 0.578 | 0.267 | 0.154 | 0.0706 | 0.834 | 3.22 | 2.63 |
| 6 | 32.0 | 0.637 | 0.256 | 0.108 | 0.0670 | 0.871 | 3.40 | 2.70 |
| 7 | 25.6 | 0.619 | 0.247 | 0.134 | 0.0500 | 1.01 | 3.34 | 2.74 |
| 8 | 28.0 | 0.614 | 0.247 | 0.139 | 0.0447 | 0.867 | 3.38 | 2.75 |
| 9 | 28.6 | 0.597 | 0.229 | 0.175 | 0.0436 | 0.660 | 3.19 | 2.79 |
| 10 | 31.3 | 0.535 | 0.213 | 0.251 | 0.0432 | 0.477 | 3.13 | 2.89 |
| 11 | 32.1 | 0.590 | 0.228 | 0.182 | 0.0378 | 0.403 | 3.20 | 2.94 |
| 12 | 24.3 | 0.568 | 0.235 | 0.197 | 0.0358 | 0.507 | 3.19 | 2.98 |
| 13 | 27.1 | 0.585 | 0.229 | 0.186 | 0.0295 | 0.527 | 3.25 | 3.07 |
| 14 | 31.9 | 0.603 | 0.214 | 0.182 | 0.0319 | 0.501 | 3.26 | 3.14 |
| 15 | 41.5 | 0.581 | 0.191 | 0.228 | 0.0372 | 0.362 | 3.30 | 3.24 |
| 16 | 98.2 | 0.701 | 0.132 | 0.167 | 0.0385 | 0.0543 | 3.34 | 3.37 |
| 17 | 68.8 | 0.696 | 0.114 | 0.190 | 0.0313 | 0.177 | 3.56 | 3.43 |
| 18 | 96.3 | 0.709 | 0.105 | 0.186 | 0.0292 | 0.000777 | 3.50 | 3.54 |
| 19 | 141 | 0.717 | 0.0789 | 0.204 | 0.0301 | 0.216 | 3.45 | 3.63 |
| 20 | 122 | 0.684 | 0.0649 | 0.251 | 0.0245 | 0.107 | 3.42 | 3.67 |
| 21 | 125 | 0.665 | 0.0464 | 0.288 | 0.0213 | 0.0909 | 3.37 | 3.70 |
| 22 | 100 | 0.623 | 0.0417 | 0.335 | 0.0156 | 0.340 | 3.41 | 3.66 |
| 23 | 90.0 | 0.642 | 0.0396 | 0.318 | 0.0147 | 0.717 | 3.51 | 3.64 |
| 24 | 95.5 | 0.591 | 0.0314 | 0.378 | 0.0131 | 0.800 | 3.52 | 3.68 |
| 25 | 116 | 0.611 | 0.0328 | 0.356 | 0.0136 | 0.707 | 3.56 | 3.77 |
| 26 | 154 | 0.626 | 0.0286 | 0.345 | 0.0190 | 0.261 | 3.39 | 3.88 |
| 27 | 126 | 0.441 | 0.0126 | 0.547 | 0.0329 | 0.0196 | 2.53 | 3.78 |

## h. Anomalies

- none flagged
