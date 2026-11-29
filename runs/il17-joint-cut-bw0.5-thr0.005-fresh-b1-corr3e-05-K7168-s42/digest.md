# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K7168-s42

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K7168-s42
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42
- git commit: e2c649019c
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 256 neurons a layer on average (K = 7,168); the rate 3e-5 is not tuned at this count
- config diff from the parent:
  - eval.matched.target_l0: 3584.0 -> 7168.0
  - objective.terms: [{'count': 'active', 'target': 3584.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 7168.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 3584.0 -> 7168.0

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, D: the frozen form on Qwen3-1.7B at the correction's rate best on validation (3e-5 at 64 and at 128 on seed 42: 0.4727 and 0.3487, 13.7% and 13.9% below top-k with the correction). 256 a layer, seed 42.

**Predictions**

- below this seed's top-k with the correction; by 10% to 17%
- the count ends within 1% of K
- under-trained

## c. Health flags

- reached the count: no (active_count 7043 against K 7168, -1.7%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.14% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.252 against train_kl_window_mean 0.262 over the last 10% of steps (-3.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.258 | 0.295 [-12.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.248 | 0.273 [-9.2%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.249 | 0.273 [-9.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7043 | 7168 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 60: spike: one training batch at 1.44 nats against a mean of 0.529 before it
- step 1450: selection numbers at 90% of their final movement
- step 1950: output_share_from_bypass at 90% of its final value
- step 2050: spike: one training batch at 0.667 nats against a mean of 0.305 before it
- step 2300: re-mixing matrix at 90% of its final change
- step 2400: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 0.618 nats against a mean of 0.286 before it
- step 4650: best validation_kl on the probe batch: 0.249 nats
- step 4950: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0302) from here on
- step 5000: kept set never stops changing (final rate 0.219 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.31 | - | 7000 | - | 0 | 0.764 | 0 | 0 |
| 10 | 0.969 | 1.39 | 7430 | 0.0508 | 0.000875 | 0.762 | 0.0814 | 0.000417 |
| 20 | 0.679 | 0.907 | 8250 | 0.316 | 0.00222 | 0.743 | 0.220 | 0.00110 |
| 40 | 0.487 | 0.580 | 8710 | 0.832 | 0.00540 | 0.726 | 0.476 | 0.00202 |
| 60 | 0.542 | 0.572 | 8820 | 1.25 | 0.0105 | 0.721 | 0.823 | 0.00305 |
| 120 | 0.384 | 0.388 | 8200 | 2.45 | 0.0542 | 0.734 | 1.56 | 0.00423 |
| 220 | 0.363 | 0.406 | 6990 | 2.80 | 0.162 | 0.724 | 2.35 | 0.00539 |
| 420 | 0.331 | 0.363 | 6790 | 2.17 | 0.200 | 0.717 | 3.53 | 0.00664 |
| 800 | 0.303 | 0.339 | 6760 | 0.628 | 0.219 | 0.707 | 5.18 | 0.00792 |
| 1450 | 0.296 | 0.316 | 7050 | 0.286 | 0.226 | 0.705 | 7.19 | 0.00929 |
| 2700 | 0.266 | 0.284 | 7060 | 0.206 | 0.253 | 0.690 | 9.19 | 0.0106 |
| 5000 | 0.249 | 0.260 | 7040 | 0.0302 | 0.251 | 0.679 | 9.73 | 0.0110 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 208 | 0.639 | 0.115 | 0.246 | 0.0329 | 0.123 | 0.817 | 0.796 |
| 1 | 244 | 0.503 | 0.116 | 0.380 | 0.0258 | 0.162 | 1.39 | 1.24 |
| 2 | 239 | 0.629 | 0.125 | 0.246 | 0.0344 | 0.171 | 1.64 | 1.34 |
| 3 | 238 | 0.547 | 0.0968 | 0.356 | 0.0404 | 0.198 | 1.68 | 1.47 |
| 4 | 225 | 0.664 | 0.111 | 0.225 | 0.0367 | 0.197 | 1.76 | 1.46 |
| 5 | 229 | 0.724 | 0.106 | 0.170 | 0.0406 | 0.159 | 1.66 | 1.47 |
| 6 | 230 | 0.755 | 0.103 | 0.142 | 0.0375 | 0.178 | 1.79 | 1.49 |
| 7 | 179 | 0.733 | 0.104 | 0.162 | 0.0345 | 0.206 | 1.74 | 1.53 |
| 8 | 184 | 0.749 | 0.103 | 0.148 | 0.0301 | 0.223 | 1.78 | 1.60 |
| 9 | 192 | 0.710 | 0.0882 | 0.201 | 0.0283 | 0.197 | 1.75 | 1.65 |
| 10 | 227 | 0.633 | 0.0653 | 0.302 | 0.0252 | 0.187 | 1.79 | 1.67 |
| 11 | 219 | 0.747 | 0.0720 | 0.181 | 0.0226 | 0.182 | 1.74 | 1.66 |
| 12 | 219 | 0.771 | 0.0731 | 0.155 | 0.0205 | 0.187 | 1.71 | 1.67 |
| 13 | 222 | 0.775 | 0.0710 | 0.154 | 0.0150 | 0.210 | 1.76 | 1.68 |
| 14 | 245 | 0.803 | 0.0608 | 0.136 | 0.0135 | 0.202 | 1.76 | 1.67 |
| 15 | 254 | 0.766 | 0.0561 | 0.178 | 0.0141 | 0.190 | 1.77 | 1.75 |
| 16 | 345 | 0.834 | 0.0320 | 0.134 | 0.0148 | 0.153 | 1.91 | 1.79 |
| 17 | 266 | 0.768 | 0.0253 | 0.207 | 0.00976 | 0.187 | 1.93 | 1.75 |
| 18 | 278 | 0.780 | 0.0210 | 0.199 | 0.00960 | 0.193 | 1.89 | 1.77 |
| 19 | 304 | 0.791 | 0.0137 | 0.195 | 0.00946 | 0.178 | 1.94 | 1.80 |
| 20 | 274 | 0.731 | 0.0110 | 0.258 | 0.00697 | 0.238 | 2.10 | 2.00 |
| 21 | 277 | 0.731 | 0.00847 | 0.260 | 0.00482 | 0.327 | 2.15 | 2.04 |
| 22 | 273 | 0.690 | 0.00717 | 0.303 | 0.00310 | 0.469 | 2.19 | 2.12 |
| 23 | 271 | 0.696 | 0.00656 | 0.298 | 0.00237 | 0.578 | 2.24 | 2.11 |
| 24 | 285 | 0.619 | 0.00452 | 0.376 | 0.00303 | 0.533 | 2.18 | 2.10 |
| 25 | 315 | 0.630 | 0.00367 | 0.366 | 0.00340 | 0.468 | 2.20 | 2.11 |
| 26 | 331 | 0.519 | 0.00287 | 0.479 | 0.00584 | 0.368 | 2.07 | 2.11 |
| 27 | 270 | 0.413 | 0.000902 | 0.586 | 0.00726 | 0.353 | 1.50 | 2.04 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
