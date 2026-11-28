# Digest: il06-joint-cut-thr0.005-fresh-b1-K7168-s42

## a. Header

- run: il06-joint-cut-thr0.005-fresh-b1-K7168-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
- git commit: c9a150c41a
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 256 neurons a layer on average (K = 7168) in place of 64
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 7168.0
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 7168.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 1792.0 -> 7168.0

## b. Hypothesis and predictions

**Hypothesis**

Done asks that the method be not worse on average at 256 a layer. The old joint arm is 4.2% below the baseline there.

**Predictions**

- below the baseline (0.2612)
- more than 4.3% below the old joint arm (0.2502), whose lead is only 4.2% here
- the count ends within 1% of K

## c. Health flags

- reached the count: yes (active_count 7100 against K 7168, -0.9%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -6.36% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.213 against train_kl_window_mean 0.226 over the last 10% of steps (-5.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.226 | 0.261 [-13.5%] | - | 0.250 [-9.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.208 | 0.247 [-15.6%] | - | 0.238 [-12.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.207 | 0.247 [-15.9%] | - | 0.239 [-13.1%] |
| active_count, final step (neurons per token; nearer K is better) | 7100 | 7168 | - | 7146 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 360: spike: one training batch at 1.13 nats against a mean of 0.397 before it
- step 800: selection numbers at 90% of their final movement
- step 850: spike: one training batch at 1.79 nats against a mean of 0.395 before it
- step 950: spike: one training batch at 1.11 nats against a mean of 0.390 before it
- step 1700: output_share_from_bypass at 90% of its final value
- step 1900: re-mixing matrix at 90% of its final change
- step 1900: bypass matrix at 90% of its final norm
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4750: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.207 nats
- step 5000: multiplier within 1% of its final value (0.00510) from here on
- step 5000: kept set never stops changing (final rate 0.174 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.749 | - | 7130 | - | 0 | 0.799 | 0 | 0 |
| 10 | 0.542 | 0.662 | 7650 | 0.167 | 0.000877 | 0.796 | 0.148 | 0.00277 |
| 20 | 0.445 | 0.533 | 7720 | 0.287 | 0.00220 | 0.795 | 0.340 | 0.00554 |
| 40 | 0.373 | 0.398 | 7920 | 0.493 | 0.00546 | 0.792 | 0.746 | 0.00960 |
| 60 | 0.346 | 0.350 | 7940 | 0.735 | 0.0106 | 0.792 | 1.17 | 0.0119 |
| 120 | 0.338 | 0.362 | 7510 | 1.24 | 0.0644 | 0.797 | 2.87 | 0.0190 |
| 220 | 0.353 | 0.372 | 7030 | 1.21 | 0.135 | 0.788 | 4.91 | 0.0260 |
| 420 | 0.439 | 0.418 | 7230 | 1.11 | 0.199 | 0.783 | 8.10 | 0.0364 |
| 800 | 0.351 | 0.395 | 7030 | 0.659 | 0.238 | 0.765 | 10.9 | 0.0426 |
| 1450 | 0.315 | 0.342 | 7110 | 0.160 | 0.260 | 0.745 | 13.8 | 0.0494 |
| 2700 | 0.280 | 0.288 | 7100 | 0.0800 | 0.275 | 0.728 | 16.2 | 0.0555 |
| 5000 | 0.207 | 0.227 | 7100 | 0.00510 | 0.258 | 0.711 | 16.6 | 0.0567 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 268 | 0.500 | 0.314 | 0.186 | 0.0759 | 0.141 | 2.81 | 2.25 |
| 1 | 231 | 0.477 | 0.284 | 0.239 | 0.0638 | 0.180 | 3.17 | 2.48 |
| 2 | 233 | 0.509 | 0.275 | 0.216 | 0.0629 | 0.171 | 3.31 | 2.59 |
| 3 | 230 | 0.568 | 0.244 | 0.188 | 0.0563 | 0.179 | 3.29 | 2.69 |
| 4 | 232 | 0.620 | 0.246 | 0.134 | 0.0560 | 0.188 | 3.23 | 2.77 |
| 5 | 242 | 0.625 | 0.246 | 0.129 | 0.0527 | 0.188 | 3.26 | 2.75 |
| 6 | 234 | 0.672 | 0.235 | 0.0934 | 0.0428 | 0.210 | 3.40 | 2.83 |
| 7 | 201 | 0.659 | 0.223 | 0.117 | 0.0321 | 0.237 | 3.38 | 2.87 |
| 8 | 193 | 0.657 | 0.224 | 0.119 | 0.0284 | 0.270 | 3.43 | 2.87 |
| 9 | 202 | 0.650 | 0.205 | 0.145 | 0.0256 | 0.267 | 3.27 | 2.89 |
| 10 | 228 | 0.615 | 0.184 | 0.200 | 0.0276 | 0.249 | 3.21 | 2.90 |
| 11 | 244 | 0.682 | 0.178 | 0.140 | 0.0208 | 0.239 | 3.27 | 2.89 |
| 12 | 252 | 0.674 | 0.174 | 0.152 | 0.0201 | 0.247 | 3.28 | 2.89 |
| 13 | 239 | 0.680 | 0.177 | 0.143 | 0.0165 | 0.289 | 3.29 | 2.92 |
| 14 | 254 | 0.693 | 0.163 | 0.144 | 0.0184 | 0.286 | 3.24 | 2.95 |
| 15 | 263 | 0.664 | 0.145 | 0.190 | 0.0204 | 0.246 | 3.18 | 3.00 |
| 16 | 328 | 0.748 | 0.105 | 0.147 | 0.0210 | 0.169 | 3.00 | 3.08 |
| 17 | 264 | 0.733 | 0.0971 | 0.170 | 0.0164 | 0.234 | 3.16 | 3.13 |
| 18 | 283 | 0.744 | 0.0875 | 0.169 | 0.0147 | 0.213 | 3.13 | 3.18 |
| 19 | 333 | 0.750 | 0.0647 | 0.186 | 0.0148 | 0.183 | 3.02 | 3.24 |
| 20 | 300 | 0.717 | 0.0535 | 0.229 | 0.0120 | 0.192 | 2.95 | 3.25 |
| 21 | 283 | 0.695 | 0.0372 | 0.268 | 0.00994 | 0.226 | 2.91 | 3.21 |
| 22 | 249 | 0.654 | 0.0331 | 0.313 | 0.00787 | 0.386 | 2.96 | 3.14 |
| 23 | 231 | 0.671 | 0.0311 | 0.298 | 0.00666 | 0.489 | 3.07 | 3.13 |
| 24 | 245 | 0.621 | 0.0245 | 0.354 | 0.00637 | 0.490 | 3.09 | 3.15 |
| 25 | 275 | 0.647 | 0.0258 | 0.327 | 0.00606 | 0.404 | 3.10 | 3.21 |
| 26 | 321 | 0.651 | 0.0244 | 0.325 | 0.0112 | 0.225 | 2.91 | 3.29 |
| 27 | 241 | 0.419 | 0.0110 | 0.570 | 0.0290 | 0.422 | 2.31 | 3.17 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.498
