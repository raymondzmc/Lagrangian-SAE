# Digest: il06-joint-thr0.01-K4312-s42

## a. Header

- run: il06-joint-thr0.01-K4312-s42
- parent: il06-joint-K4312-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the thresholds' learning rate is 0.01 in place of 0.1; the correction's stays 1e-4
- config diff from the parent:
  - optim.lr: 0.1 -> 0.01
  - trainable.mask.units: (absent) -> neuron

## b. Hypothesis and predictions

**Hypothesis**

G: the joint arm was never tuned. A threshold rate chosen for the mask alone may be too high beside a correction that needs thousands of steps.

**Predictions**

- G true: at least 5% below the joint arm's 0.297, with kept_change_from_previous_log at the end under the joint arm's 0.21 per 100 steps
- G false: within 2% of 0.297
- selection_movement_from_start smaller than the joint arm's 1.08; if the count no longer reaches K within 1%, the multiplier cannot hold it at this rate

## c. Health flags

- reached the count: no (active_count 4202 against K 4312, -2.5%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.51% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.287 against train_kl_window_mean 0.293 over the last 10% of steps (-2.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.287 | 0.309 [-7.1%] | 0.611 [-53.0%] | 0.297 [-3.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.280 | 0.294 [-4.9%] | 0.590 [-52.5%] | 0.289 [-3.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.281 | 0.294 [-4.6%] | 0.600 [-53.2%] | 0.289 [-2.9%] |
| active_count, final step (neurons per token; nearer K is better) | 4202 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 460: spike: one training batch at 1.44 nats against a mean of 0.523 before it
- step 1150: selection numbers at 90% of their final movement
- step 1150: spike: one training batch at 1.33 nats against a mean of 0.466 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 2900: spike: one training batch at 1.81 nats against a mean of 0.349 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.281 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.229 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.56 | - | 4420 | - | 0 | 0.292 | 0 | 0 |
| 10 | 1.91 | 2.23 | 7050 | 0.724 | 0.000736 | 0.285 | 0.171 | 0.00405 |
| 20 | 1.17 | 1.39 | 6860 | 1.34 | 0.00222 | 0.291 | 0.411 | 0.00859 |
| 40 | 0.732 | 0.813 | 7150 | 2.68 | 0.0103 | 0.296 | 0.845 | 0.0143 |
| 60 | 0.628 | 0.672 | 6840 | 3.91 | 0.0301 | 0.307 | 1.19 | 0.0166 |
| 120 | 0.580 | 0.579 | 4690 | 5.29 | 0.155 | 0.360 | 2.48 | 0.0236 |
| 220 | 0.534 | 0.543 | 4120 | 5.02 | 0.236 | 0.379 | 4.13 | 0.0302 |
| 420 | 0.510 | 0.480 | 4060 | 4.30 | 0.273 | 0.392 | 6.29 | 0.0369 |
| 800 | 0.454 | 0.455 | 4130 | 2.65 | 0.345 | 0.427 | 9.44 | 0.0446 |
| 1450 | 0.432 | 0.412 | 4170 | 0.546 | 0.407 | 0.458 | 13.1 | 0.0522 |
| 2700 | 0.357 | 0.376 | 4460 | 0.212 | 0.425 | 0.486 | 15.8 | 0.0578 |
| 5000 | 0.281 | 0.296 | 4200 | 0 | 0.435 | 0.495 | 16.6 | 0.0602 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 123 | 0.479 | 0.326 | 0.194 | 0.0792 | 0.129 | 2.47 | 2.02 |
| 1 | 131 | 0.452 | 0.288 | 0.261 | 0.0671 | 0.263 | 3.01 | 2.37 |
| 2 | 109 | 0.495 | 0.287 | 0.219 | 0.0711 | 0.245 | 3.07 | 2.42 |
| 3 | 106 | 0.554 | 0.238 | 0.208 | 0.0560 | 0.279 | 3.11 | 2.49 |
| 4 | 106 | 0.612 | 0.236 | 0.152 | 0.0547 | 0.286 | 3.06 | 2.54 |
| 5 | 114 | 0.616 | 0.236 | 0.148 | 0.0530 | 0.263 | 3.02 | 2.50 |
| 6 | 117 | 0.666 | 0.229 | 0.105 | 0.0455 | 0.282 | 3.18 | 2.57 |
| 7 | 100 | 0.644 | 0.225 | 0.132 | 0.0353 | 0.284 | 3.09 | 2.64 |
| 8 | 101 | 0.643 | 0.223 | 0.134 | 0.0320 | 0.279 | 3.17 | 2.61 |
| 9 | 101 | 0.623 | 0.205 | 0.172 | 0.0306 | 0.288 | 3.06 | 2.68 |
| 10 | 112 | 0.575 | 0.191 | 0.234 | 0.0307 | 0.305 | 3.05 | 2.81 |
| 11 | 116 | 0.629 | 0.201 | 0.170 | 0.0279 | 0.305 | 3.16 | 2.85 |
| 12 | 120 | 0.631 | 0.195 | 0.173 | 0.0238 | 0.301 | 3.17 | 2.87 |
| 13 | 116 | 0.641 | 0.194 | 0.165 | 0.0206 | 0.322 | 3.17 | 2.95 |
| 14 | 131 | 0.656 | 0.183 | 0.162 | 0.0218 | 0.336 | 3.21 | 3.03 |
| 15 | 133 | 0.621 | 0.172 | 0.208 | 0.0276 | 0.353 | 3.22 | 3.19 |
| 16 | 201 | 0.724 | 0.120 | 0.156 | 0.0282 | 0.368 | 3.19 | 3.31 |
| 17 | 148 | 0.711 | 0.107 | 0.182 | 0.0246 | 0.416 | 3.40 | 3.39 |
| 18 | 174 | 0.720 | 0.101 | 0.180 | 0.0230 | 0.480 | 3.46 | 3.54 |
| 19 | 206 | 0.730 | 0.0745 | 0.195 | 0.0239 | 0.508 | 3.31 | 3.66 |
| 20 | 191 | 0.701 | 0.0637 | 0.236 | 0.0203 | 0.586 | 3.27 | 3.70 |
| 21 | 203 | 0.689 | 0.0457 | 0.265 | 0.0160 | 0.745 | 3.21 | 3.69 |
| 22 | 180 | 0.651 | 0.0418 | 0.308 | 0.0122 | 0.915 | 3.23 | 3.60 |
| 23 | 177 | 0.670 | 0.0377 | 0.293 | 0.0103 | 1.09 | 3.29 | 3.53 |
| 24 | 189 | 0.615 | 0.0297 | 0.355 | 0.00937 | 1.17 | 3.29 | 3.54 |
| 25 | 218 | 0.644 | 0.0295 | 0.327 | 0.00880 | 1.20 | 3.33 | 3.62 |
| 26 | 264 | 0.639 | 0.0253 | 0.336 | 0.0150 | 1.13 | 3.15 | 3.70 |
| 27 | 216 | 0.430 | 0.0117 | 0.559 | 0.0294 | 1.46 | 2.42 | 3.69 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
