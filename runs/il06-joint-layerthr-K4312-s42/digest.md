# Digest: il06-joint-layerthr-K4312-s42

## a. Header

- run: il06-joint-layerthr-K4312-s42
- parent: il06-joint-K4312-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: one trained threshold a layer (28 numbers) in place of one a neuron; magnitudes are measured in the layer's mean scale, so inside a layer the largest magnitudes are kept
- config diff from the parent:
  - trainable.mask.per: neuron -> layer
  - trainable.mask.units: (absent) -> neuron

## b. Hypothesis and predictions

**Hypothesis**

F: the joint arm's lead should survive, or grow, when the selection is forced to rank by magnitude and may only learn the split across layers and let the count vary by token.

**Predictions**

- kept_share_inside_own_count_topk is 1.00 throughout (it cannot rank otherwise)
- F true: at or below the joint arm's 0.297 with 28 trained selection numbers against 86,016
- F false: nearer the uniform baseline's 0.309 than the joint arm; if it is above il06-topk-jointalloc-rcorr-K4312-s42 (0.302), a count that varies by token costs something
- the split across layers it learns resembles the joint run's (more in layers 16 to 21 and 26, fewer in 1 to 9)

## c. Health flags

- reached the count: no (active_count 4262 against K 4312, -1.2%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.64% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.281 against train_kl_window_mean 0.284 over the last 10% of steps (-0.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.281 | 0.309 [-9.0%] | 0.611 [-53.9%] | 0.297 [-5.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.276 | 0.294 [-6.1%] | 0.590 [-53.1%] | 0.289 [-4.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.280 | 0.294 [-4.8%] | 0.600 [-53.3%] | 0.289 [-3.1%] |
| active_count, final step (neurons per token; nearer K is better) | 4262 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58748956 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 340: selection numbers at 90% of their final movement
- step 1000: spike: one training batch at 1.52 nats against a mean of 0.409 before it
- step 1550: output_share_from_bypass at 90% of its final value
- step 1550: spike: one training batch at 1.21 nats against a mean of 0.425 before it
- step 1950: re-mixing matrix at 90% of its final change
- step 1950: bypass matrix at 90% of its final norm
- step 2650: spike: one training batch at 1.37 nats against a mean of 0.356 before it
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.277 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.123) from here on
- step 5000: kept set never stops changing (final rate 0.177 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.75 | - | 4390 | - | 0 | 0.761 | 0 | 0 |
| 10 | 0.985 | 1.04 | 4970 | 0.155 | 0.0132 | 0.746 | 0.156 | 0.00307 |
| 20 | 0.623 | 0.715 | 5100 | 0.364 | 0.0318 | 0.747 | 0.374 | 0.00668 |
| 40 | 0.521 | 0.546 | 4500 | 0.612 | 0.0863 | 0.762 | 0.776 | 0.0114 |
| 60 | 0.509 | 0.550 | 4050 | 0.406 | 0.172 | 0.732 | 1.21 | 0.0146 |
| 120 | 0.454 | 0.467 | 4250 | 0.384 | 0.221 | 0.711 | 2.83 | 0.0211 |
| 220 | 0.434 | 0.443 | 4380 | 0.327 | 0.260 | 0.692 | 4.69 | 0.0267 |
| 420 | 0.441 | 0.417 | 4270 | 0.219 | 0.306 | 0.679 | 7.07 | 0.0340 |
| 800 | 0.392 | 0.408 | 4370 | 0.181 | 0.361 | 0.672 | 10.0 | 0.0417 |
| 1450 | 0.437 | 0.428 | 4270 | 0.187 | 0.413 | 0.666 | 14.1 | 0.0531 |
| 2700 | 0.348 | 0.362 | 4260 | 0.145 | 0.396 | 0.647 | 16.8 | 0.0587 |
| 5000 | 0.280 | 0.288 | 4260 | 0.123 | 0.344 | 0.626 | 17.3 | 0.0597 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 143 | 0.472 | 0.341 | 0.187 | 0.0968 | 0.0265 | 3.10 | 2.39 |
| 1 | 60.3 | 0.432 | 0.314 | 0.254 | 0.0869 | 0.575 | 3.24 | 2.60 |
| 2 | 56.0 | 0.540 | 0.277 | 0.183 | 0.0784 | 0.564 | 3.32 | 2.70 |
| 3 | 58.0 | 0.535 | 0.267 | 0.198 | 0.0716 | 0.559 | 3.34 | 2.83 |
| 4 | 63.0 | 0.595 | 0.263 | 0.142 | 0.0693 | 0.549 | 3.29 | 2.91 |
| 5 | 80.8 | 0.599 | 0.263 | 0.138 | 0.0619 | 0.493 | 3.32 | 2.87 |
| 6 | 86.0 | 0.648 | 0.254 | 0.0981 | 0.0579 | 0.491 | 3.47 | 2.97 |
| 7 | 71.8 | 0.640 | 0.238 | 0.122 | 0.0421 | 0.573 | 3.44 | 3.00 |
| 8 | 76.9 | 0.637 | 0.240 | 0.123 | 0.0360 | 0.583 | 3.52 | 3.00 |
| 9 | 92.5 | 0.629 | 0.218 | 0.153 | 0.0323 | 0.510 | 3.38 | 3.01 |
| 10 | 123 | 0.598 | 0.194 | 0.208 | 0.0337 | 0.332 | 3.30 | 3.03 |
| 11 | 121 | 0.658 | 0.195 | 0.147 | 0.0286 | 0.356 | 3.40 | 3.04 |
| 12 | 125 | 0.652 | 0.190 | 0.157 | 0.0271 | 0.370 | 3.41 | 3.04 |
| 13 | 121 | 0.657 | 0.194 | 0.149 | 0.0229 | 0.415 | 3.41 | 3.09 |
| 14 | 139 | 0.675 | 0.178 | 0.147 | 0.0241 | 0.360 | 3.39 | 3.14 |
| 15 | 166 | 0.651 | 0.160 | 0.189 | 0.0264 | 0.210 | 3.37 | 3.21 |
| 16 | 258 | 0.742 | 0.113 | 0.144 | 0.0261 | 0.123 | 3.27 | 3.28 |
| 17 | 193 | 0.724 | 0.105 | 0.171 | 0.0205 | 0.102 | 3.37 | 3.34 |
| 18 | 226 | 0.739 | 0.0913 | 0.170 | 0.0181 | 0.0246 | 3.37 | 3.36 |
| 19 | 294 | 0.744 | 0.0668 | 0.189 | 0.0176 | 0.246 | 3.22 | 3.41 |
| 20 | 257 | 0.711 | 0.0554 | 0.234 | 0.0145 | 0.137 | 3.14 | 3.42 |
| 21 | 238 | 0.687 | 0.0395 | 0.274 | 0.0130 | 0.0413 | 3.06 | 3.37 |
| 22 | 177 | 0.645 | 0.0352 | 0.320 | 0.0103 | 0.462 | 3.12 | 3.31 |
| 23 | 164 | 0.662 | 0.0336 | 0.304 | 0.00891 | 0.642 | 3.21 | 3.30 |
| 24 | 178 | 0.610 | 0.0265 | 0.363 | 0.00831 | 0.596 | 3.23 | 3.32 |
| 25 | 209 | 0.643 | 0.0278 | 0.329 | 0.00770 | 0.431 | 3.26 | 3.40 |
| 26 | 288 | 0.647 | 0.0261 | 0.327 | 0.0127 | 0.00626 | 3.08 | 3.47 |
| 27 | 198 | 0.433 | 0.0114 | 0.555 | 0.0305 | 0.253 | 2.42 | 3.34 |

## h. Anomalies

- none flagged
