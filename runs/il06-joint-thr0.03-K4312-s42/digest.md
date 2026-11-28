# Digest: il06-joint-thr0.03-K4312-s42

## a. Header

- run: il06-joint-thr0.03-K4312-s42
- parent: il06-joint-K4312-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the thresholds' learning rate is 0.03 in place of 0.1; the correction's stays 1e-4
- config diff from the parent:
  - optim.lr: 0.1 -> 0.03
  - trainable.mask.units: (absent) -> neuron

## b. Hypothesis and predictions

**Hypothesis**

G: the joint arm was never tuned. A threshold rate chosen for the mask alone may be too high beside a correction that needs thousands of steps.

**Predictions**

- G true: at least 5% below the joint arm's 0.297, with kept_change_from_previous_log at the end under the joint arm's 0.21 per 100 steps
- G false: within 2% of 0.297
- selection_movement_from_start smaller than the joint arm's 1.08; if the count no longer reaches K within 1%, the multiplier cannot hold it at this rate

## c. Health flags

- reached the count: yes (active_count 4304 against K 4312, -0.2%)
- NaN or spike: yes (0 non-finite values, 17 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.07% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.275 against train_kl_window_mean 0.286 over the last 10% of steps (-3.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.284 | 0.309 [-8.3%] | 0.611 [-53.6%] | 0.297 [-4.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.273 | 0.294 [-7.1%] | 0.590 [-53.6%] | 0.289 [-5.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.273 | 0.294 [-7.1%] | 0.600 [-54.4%] | 0.289 [-5.4%] |
| active_count, final step (neurons per token; nearer K is better) | 4304 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1000: spike: one training batch at 1.53 nats against a mean of 0.412 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 1800: selection numbers at 90% of their final movement
- step 2200: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 2350: spike: one training batch at 1.37 nats against a mean of 0.415 before it
- step 2650: spike: one training batch at 1.18 nats against a mean of 0.360 before it
- step 4100: active_count within 1% of K from here on
- step 4650: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.271 nats
- step 5000: multiplier within 1% of its final value (0.0541) from here on
- step 5000: kept set never stops changing (final rate 0.206 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.56 | - | 4420 | - | 0 | 0.292 | 0 | 0 |
| 10 | 1.88 | 2.23 | 7140 | 0.723 | 0.00220 | 0.284 | 0.170 | 0.00402 |
| 20 | 1.13 | 1.38 | 6800 | 1.31 | 0.00663 | 0.293 | 0.410 | 0.00857 |
| 40 | 0.720 | 0.806 | 6720 | 2.46 | 0.0297 | 0.311 | 0.840 | 0.0142 |
| 60 | 0.644 | 0.679 | 5860 | 3.24 | 0.0808 | 0.340 | 1.18 | 0.0166 |
| 120 | 0.584 | 0.588 | 3940 | 3.13 | 0.245 | 0.394 | 2.49 | 0.0238 |
| 220 | 0.492 | 0.508 | 4190 | 2.72 | 0.267 | 0.412 | 4.05 | 0.0280 |
| 420 | 0.476 | 0.455 | 4150 | 1.93 | 0.337 | 0.443 | 6.31 | 0.0342 |
| 800 | 0.408 | 0.419 | 4230 | 0.949 | 0.429 | 0.484 | 9.07 | 0.0403 |
| 1450 | 0.461 | 0.420 | 4310 | 0.261 | 0.548 | 0.519 | 12.9 | 0.0504 |
| 2700 | 0.338 | 0.367 | 4330 | 0.207 | 0.641 | 0.539 | 15.9 | 0.0564 |
| 5000 | 0.273 | 0.289 | 4300 | 0.0541 | 0.655 | 0.541 | 16.6 | 0.0576 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 151 | 0.482 | 0.326 | 0.192 | 0.0861 | 0.232 | 2.83 | 2.19 |
| 1 | 118 | 0.446 | 0.295 | 0.259 | 0.0836 | 0.418 | 3.15 | 2.47 |
| 2 | 110 | 0.491 | 0.292 | 0.218 | 0.0749 | 0.358 | 3.13 | 2.54 |
| 3 | 101 | 0.552 | 0.241 | 0.208 | 0.0602 | 0.412 | 3.14 | 2.60 |
| 4 | 104 | 0.612 | 0.237 | 0.151 | 0.0586 | 0.407 | 3.10 | 2.63 |
| 5 | 112 | 0.617 | 0.237 | 0.146 | 0.0523 | 0.383 | 3.04 | 2.58 |
| 6 | 113 | 0.667 | 0.230 | 0.104 | 0.0476 | 0.403 | 3.21 | 2.65 |
| 7 | 95.7 | 0.643 | 0.227 | 0.130 | 0.0366 | 0.417 | 3.11 | 2.70 |
| 8 | 94.5 | 0.646 | 0.222 | 0.131 | 0.0324 | 0.418 | 3.18 | 2.66 |
| 9 | 100.0 | 0.629 | 0.204 | 0.167 | 0.0310 | 0.429 | 3.07 | 2.70 |
| 10 | 120 | 0.587 | 0.186 | 0.227 | 0.0304 | 0.459 | 3.00 | 2.79 |
| 11 | 120 | 0.642 | 0.196 | 0.162 | 0.0272 | 0.464 | 3.14 | 2.82 |
| 12 | 125 | 0.645 | 0.188 | 0.167 | 0.0237 | 0.466 | 3.16 | 2.83 |
| 13 | 117 | 0.652 | 0.189 | 0.159 | 0.0205 | 0.499 | 3.16 | 2.89 |
| 14 | 136 | 0.670 | 0.176 | 0.154 | 0.0218 | 0.525 | 3.20 | 2.96 |
| 15 | 140 | 0.636 | 0.166 | 0.199 | 0.0277 | 0.543 | 3.20 | 3.11 |
| 16 | 250 | 0.743 | 0.110 | 0.147 | 0.0246 | 0.558 | 3.21 | 3.18 |
| 17 | 163 | 0.720 | 0.103 | 0.177 | 0.0227 | 0.625 | 3.34 | 3.25 |
| 18 | 194 | 0.731 | 0.0934 | 0.175 | 0.0204 | 0.723 | 3.40 | 3.36 |
| 19 | 251 | 0.740 | 0.0679 | 0.192 | 0.0197 | 0.759 | 3.25 | 3.44 |
| 20 | 220 | 0.708 | 0.0582 | 0.233 | 0.0170 | 0.873 | 3.19 | 3.47 |
| 21 | 218 | 0.693 | 0.0411 | 0.266 | 0.0139 | 1.11 | 3.12 | 3.46 |
| 22 | 174 | 0.651 | 0.0377 | 0.311 | 0.0105 | 1.36 | 3.16 | 3.40 |
| 23 | 159 | 0.670 | 0.0348 | 0.295 | 0.00966 | 1.63 | 3.24 | 3.37 |
| 24 | 165 | 0.614 | 0.0276 | 0.358 | 0.00905 | 1.76 | 3.23 | 3.39 |
| 25 | 201 | 0.646 | 0.0276 | 0.326 | 0.00850 | 1.75 | 3.28 | 3.48 |
| 26 | 267 | 0.646 | 0.0239 | 0.330 | 0.0131 | 1.63 | 3.10 | 3.52 |
| 27 | 186 | 0.437 | 0.0105 | 0.552 | 0.0280 | 2.33 | 2.38 | 3.47 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.504
