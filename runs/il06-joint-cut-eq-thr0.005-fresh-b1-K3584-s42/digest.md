# Digest: il06-joint-cut-eq-thr0.005-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-eq-thr0.005-fresh-b1-K3584-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
- git commit: d2b8af96bc
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the count is held at K from both sides: a multiplier that may turn negative on the signed relative distance from K, in place of one that only bounds the count from above
- config diff from the parent:
  - objective.terms: [{'count': 'active', 'target': 3584.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 3584.0, 'sense': 'upper', ...

## b. Hypothesis and predictions

**Hypothesis**

Round 4: the kept form ends training 1.2% to 2.0% under K at 128 a layer with the multiplier at or near zero, and is brought to K at scoring by a scale it was not trained at. At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

**Predictions**

- the count ends within 0.5% of K and the scale for exactly K within 0.3% of 1
- the multiplier is negative for part of the run
- validation KL at exactly K 0.5% to 1.5% under the kept form's 0.2898 (1.5% more neurons are worth about 0.6% by the slope of KL against K; the scale's mismatch is the rest)
- if it is above the kept form: a count pushed up by a negative multiplier keeps neurons the loss did not ask for

## c. Health flags

- reached the count: no (active_count 3381 against K 3584, -5.7%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +1.47% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.274 against train_kl_window_mean 0.286 over the last 10% of steps (-4.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.288 | 0.334 [-13.8%] | - | 0.290 [-0.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.275 | 0.318 [-13.5%] | - | 0.274 [+0.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.282 | 0.318 [-11.5%] | - | 0.277 [+1.7%] |
| active_count, final step (neurons per token; nearer K is better) | 3381 | 3584 | - | 3541 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 290: selection numbers at 90% of their final movement
- step 950: spike: one training batch at 1.52 nats against a mean of 0.487 before it
- step 1250: spike: one training batch at 1.56 nats against a mean of 0.460 before it
- step 1600: spike: one training batch at 1.19 nats against a mean of 0.390 before it
- step 1650: output_share_from_bypass at 90% of its final value
- step 2000: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 4450: best validation_kl on the probe batch: 0.271 nats
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.543) from here on
- step 5000: kept set never stops changing (final rate 0.202 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.44 | 1.22 | 4280 | 0.245 | 0.000882 | 0.723 | 0.164 | 0.00318 |
| 20 | 0.862 | 0.882 | 4320 | 0.496 | 0.00225 | 0.724 | 0.389 | 0.00697 |
| 40 | 0.567 | 0.606 | 4390 | 0.944 | 0.00560 | 0.728 | 0.799 | 0.0119 |
| 60 | 0.492 | 0.518 | 4320 | 1.39 | 0.0124 | 0.731 | 1.19 | 0.0144 |
| 120 | 0.471 | 0.501 | 3780 | 2.15 | 0.0864 | 0.739 | 2.72 | 0.0213 |
| 220 | 0.503 | 0.511 | 3040 | 1.30 | 0.219 | 0.686 | 4.60 | 0.0289 |
| 420 | 0.429 | 0.443 | 3540 | -1.19 | 0.176 | 0.715 | 6.90 | 0.0349 |
| 800 | 0.424 | 0.466 | 3070 | -0.566 | 0.289 | 0.672 | 9.96 | 0.0433 |
| 1450 | 0.385 | 0.418 | 4110 | -0.0589 | 0.224 | 0.669 | 13.9 | 0.0522 |
| 2700 | 0.383 | 0.370 | 3240 | 0.495 | 0.318 | 0.649 | 16.5 | 0.0588 |
| 5000 | 0.282 | 0.291 | 3380 | 0.543 | 0.280 | 0.636 | 17.2 | 0.0604 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 110 | 0.490 | 0.314 | 0.196 | 0.0819 | 0.149 | 2.49 | 2.02 |
| 1 | 88.4 | 0.447 | 0.296 | 0.257 | 0.0716 | 0.252 | 3.05 | 2.44 |
| 2 | 83.0 | 0.468 | 0.301 | 0.231 | 0.0763 | 0.274 | 3.29 | 2.65 |
| 3 | 75.9 | 0.541 | 0.258 | 0.201 | 0.0634 | 0.296 | 3.29 | 2.74 |
| 4 | 76.8 | 0.602 | 0.254 | 0.144 | 0.0598 | 0.325 | 3.25 | 2.80 |
| 5 | 85.6 | 0.600 | 0.258 | 0.142 | 0.0602 | 0.322 | 3.27 | 2.76 |
| 6 | 87.3 | 0.648 | 0.251 | 0.101 | 0.0526 | 0.336 | 3.39 | 2.87 |
| 7 | 76.1 | 0.639 | 0.236 | 0.126 | 0.0397 | 0.350 | 3.39 | 2.91 |
| 8 | 78.5 | 0.639 | 0.235 | 0.127 | 0.0355 | 0.359 | 3.48 | 2.90 |
| 9 | 81.9 | 0.628 | 0.216 | 0.157 | 0.0328 | 0.305 | 3.36 | 2.93 |
| 10 | 93.6 | 0.584 | 0.197 | 0.220 | 0.0334 | 0.248 | 3.27 | 2.98 |
| 11 | 90.8 | 0.644 | 0.200 | 0.156 | 0.0294 | 0.249 | 3.34 | 3.00 |
| 12 | 91.7 | 0.634 | 0.197 | 0.168 | 0.0267 | 0.258 | 3.36 | 3.02 |
| 13 | 89.1 | 0.645 | 0.197 | 0.157 | 0.0235 | 0.301 | 3.38 | 3.09 |
| 14 | 104 | 0.664 | 0.181 | 0.155 | 0.0238 | 0.283 | 3.38 | 3.14 |
| 15 | 107 | 0.629 | 0.167 | 0.204 | 0.0302 | 0.252 | 3.38 | 3.24 |
| 16 | 161 | 0.726 | 0.119 | 0.156 | 0.0312 | 0.165 | 3.32 | 3.36 |
| 17 | 129 | 0.716 | 0.105 | 0.179 | 0.0234 | 0.228 | 3.47 | 3.41 |
| 18 | 148 | 0.725 | 0.0964 | 0.178 | 0.0230 | 0.196 | 3.46 | 3.46 |
| 19 | 182 | 0.733 | 0.0724 | 0.195 | 0.0235 | 0.196 | 3.29 | 3.53 |
| 20 | 168 | 0.703 | 0.0606 | 0.236 | 0.0190 | 0.175 | 3.20 | 3.53 |
| 21 | 165 | 0.687 | 0.0424 | 0.271 | 0.0156 | 0.193 | 3.13 | 3.48 |
| 22 | 153 | 0.648 | 0.0375 | 0.315 | 0.0114 | 0.326 | 3.16 | 3.40 |
| 23 | 150 | 0.667 | 0.0347 | 0.299 | 0.00933 | 0.446 | 3.26 | 3.36 |
| 24 | 160 | 0.614 | 0.0270 | 0.359 | 0.00874 | 0.452 | 3.27 | 3.38 |
| 25 | 180 | 0.634 | 0.0285 | 0.338 | 0.00891 | 0.388 | 3.29 | 3.45 |
| 26 | 208 | 0.640 | 0.0255 | 0.335 | 0.0147 | 0.236 | 3.11 | 3.52 |
| 27 | 158 | 0.427 | 0.0114 | 0.562 | 0.0317 | 0.276 | 2.37 | 3.40 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
