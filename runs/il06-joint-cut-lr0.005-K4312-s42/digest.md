# Digest: il06-joint-cut-lr0.005-K4312-s42

## a. Header

- run: il06-joint-cut-lr0.005-K4312-s42
- parent: il06-joint-K4312-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: thresholds are measured in the layer's cut-off and all start at 1 (rate 0.005), so the mask starts as a magnitude cut-off per layer; before, each neuron was measured in its own mean magnitude and started kept on the same share of tokens
- config diff from the parent:
  - optim.lr: 0.1 -> 0.005
  - trainable.mask.units: (absent) -> layer_cut

## b. Hypothesis and predictions

**Hypothesis**

F: the joint arm's thresholds spend the run moving towards magnitude ranking from a start far from it. Started at magnitude ranking, the same arm should end lower.

**Predictions**

- at step 0: kept_share_inside_own_count_topk is 1.00 and validation_kl is near the baseline's 1.64, not the joint arm's 3.56
- F true: validation KL at exactly K below the joint arm's 0.297 and at least 5% below the baseline's 0.309, with kept_share_inside_own_count_topk still above 0.9 at the end
- F false: at the joint arm's value or above; if the kept set drifts away from top-k (share under 0.8) and the KL is no better, the pull towards top-k seen in round 1 was not the whole story
- reached the count: within 1% of K, as the joint arm

## c. Health flags

- reached the count: yes (active_count 4284 against K 4312, -0.6%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.95% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.261 against train_kl_window_mean 0.271 over the last 10% of steps (-3.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.269 | 0.309 [-13.0%] | 0.611 [-55.9%] | 0.297 [-9.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.256 | 0.294 [-12.9%] | 0.590 [-56.6%] | 0.289 [-11.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.260 | 0.294 [-11.6%] | 0.600 [-56.6%] | 0.289 [-10.1%] |
| active_count, final step (neurons per token; nearer K is better) | 4284 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 270: spike: one training batch at 1.57 nats against a mean of 0.537 before it
- step 310: spike: one training batch at 1.67 nats against a mean of 0.502 before it
- step 350: spike: one training batch at 1.37 nats against a mean of 0.482 before it
- step 900: selection numbers at 90% of their final movement
- step 1900: output_share_from_bypass at 90% of its final value
- step 2050: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 4600: best validation_kl on the probe batch: 0.258 nats
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.0306) from here on
- step 5000: kept set never stops changing (final rate 0.197 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.75 | - | 4390 | - | 0 | 0.761 | 0 | 0 |
| 10 | 1.02 | 1.05 | 4880 | 0.132 | 0.000870 | 0.749 | 0.156 | 0.00307 |
| 20 | 0.668 | 0.742 | 4890 | 0.264 | 0.00222 | 0.757 | 0.375 | 0.00669 |
| 40 | 0.486 | 0.543 | 5060 | 0.680 | 0.00532 | 0.754 | 0.778 | 0.0113 |
| 60 | 0.454 | 0.494 | 5020 | 1.02 | 0.0105 | 0.754 | 1.20 | 0.0139 |
| 120 | 0.461 | 0.451 | 4500 | 1.69 | 0.0692 | 0.764 | 2.80 | 0.0210 |
| 220 | 0.428 | 0.442 | 4240 | 1.63 | 0.135 | 0.749 | 4.67 | 0.0271 |
| 420 | 0.480 | 0.450 | 4200 | 1.38 | 0.198 | 0.743 | 8.09 | 0.0374 |
| 800 | 0.403 | 0.409 | 4260 | 0.687 | 0.220 | 0.725 | 10.5 | 0.0430 |
| 1450 | 0.381 | 0.371 | 4250 | 0.150 | 0.245 | 0.705 | 13.2 | 0.0497 |
| 2700 | 0.316 | 0.354 | 4340 | 0.104 | 0.262 | 0.685 | 15.9 | 0.0571 |
| 5000 | 0.260 | 0.274 | 4280 | 0.0306 | 0.249 | 0.658 | 16.5 | 0.0587 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 147 | 0.473 | 0.338 | 0.189 | 0.0862 | 0.138 | 2.82 | 2.28 |
| 1 | 121 | 0.452 | 0.294 | 0.254 | 0.0725 | 0.211 | 3.01 | 2.39 |
| 2 | 114 | 0.499 | 0.291 | 0.211 | 0.0677 | 0.221 | 3.16 | 2.47 |
| 3 | 107 | 0.555 | 0.250 | 0.195 | 0.0585 | 0.239 | 3.20 | 2.62 |
| 4 | 109 | 0.608 | 0.250 | 0.142 | 0.0577 | 0.259 | 3.17 | 2.69 |
| 5 | 119 | 0.611 | 0.250 | 0.139 | 0.0549 | 0.254 | 3.18 | 2.67 |
| 6 | 117 | 0.658 | 0.244 | 0.0984 | 0.0492 | 0.277 | 3.33 | 2.76 |
| 7 | 101 | 0.648 | 0.228 | 0.123 | 0.0364 | 0.293 | 3.33 | 2.80 |
| 8 | 100 | 0.643 | 0.231 | 0.125 | 0.0315 | 0.312 | 3.37 | 2.79 |
| 9 | 108 | 0.637 | 0.209 | 0.154 | 0.0292 | 0.277 | 3.05 | 2.81 |
| 10 | 125 | 0.597 | 0.190 | 0.213 | 0.0305 | 0.235 | 3.10 | 2.86 |
| 11 | 125 | 0.657 | 0.192 | 0.151 | 0.0260 | 0.230 | 3.24 | 2.86 |
| 12 | 130 | 0.653 | 0.187 | 0.161 | 0.0248 | 0.233 | 3.25 | 2.86 |
| 13 | 124 | 0.659 | 0.189 | 0.151 | 0.0211 | 0.274 | 3.25 | 2.90 |
| 14 | 139 | 0.678 | 0.173 | 0.149 | 0.0219 | 0.261 | 3.22 | 2.93 |
| 15 | 147 | 0.648 | 0.158 | 0.194 | 0.0256 | 0.228 | 3.16 | 3.01 |
| 16 | 216 | 0.741 | 0.113 | 0.146 | 0.0264 | 0.168 | 2.89 | 3.10 |
| 17 | 166 | 0.724 | 0.101 | 0.175 | 0.0204 | 0.208 | 3.17 | 3.09 |
| 18 | 187 | 0.733 | 0.0927 | 0.174 | 0.0191 | 0.188 | 3.12 | 3.24 |
| 19 | 232 | 0.738 | 0.0690 | 0.193 | 0.0192 | 0.203 | 3.12 | 3.31 |
| 20 | 209 | 0.707 | 0.0578 | 0.235 | 0.0155 | 0.175 | 3.06 | 3.35 |
| 21 | 200 | 0.690 | 0.0408 | 0.269 | 0.0135 | 0.187 | 3.02 | 3.31 |
| 22 | 177 | 0.647 | 0.0359 | 0.317 | 0.00987 | 0.305 | 3.06 | 3.24 |
| 23 | 168 | 0.666 | 0.0335 | 0.300 | 0.00863 | 0.401 | 3.16 | 3.22 |
| 24 | 178 | 0.615 | 0.0261 | 0.359 | 0.00789 | 0.406 | 3.17 | 3.23 |
| 25 | 203 | 0.645 | 0.0276 | 0.328 | 0.00751 | 0.330 | 3.19 | 3.31 |
| 26 | 239 | 0.645 | 0.0251 | 0.330 | 0.0132 | 0.199 | 3.01 | 3.39 |
| 27 | 178 | 0.424 | 0.0110 | 0.565 | 0.0286 | 0.266 | 2.37 | 3.31 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
