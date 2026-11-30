# Digest: il05-joint-cut-bw0.5-thr0.005-fresh-b1-K3072-s42

## a. Header

- run: il05-joint-cut-bw0.5-thr0.005-fresh-b1-K3072-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 3072 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen2.5-0.5B (24 layers of 4,864 neurons) in place of Qwen3-0.6B; 128 neurons a layer is 2.63% of a layer; every arm's correction at 1e-4, not tuned on this model
- config diff from the parent:
  - eval.matched.target_l0: 3584.0 -> 3072.0
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen2.5-0.5B
  - objective.terms: [{'count': 'active', 'target': 3584.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 3072.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 3584.0 -> 3072.0

## b. Hypothesis and predictions

**Hypothesis**

The three arms on the Qwen model that MIB scores, trained as on Qwen3-0.6B on general text, so that each mask can be read as a ranking of MLP neurons on MIB's IOI and MCQA tasks. No tuning; the KL comparison on this model is a by-product and is reported with that caveat.

**Predictions**

- the order of the three arms on KL is the one seen on both Qwen3 models: the frozen form lowest, then the cut-off, then top-k
- the count ends within 1% of K for the two mask arms
- under-trained

## c. Health flags

- reached the count: yes (active_count 3056 against K 3072, -0.5%)
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.68% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.437 against train_kl_window_mean 0.444 over the last 10% of steps (-1.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.444 | 0.518 [-14.3%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.434 | 0.504 [-13.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.431 | 0.504 [-14.5%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3056 | 3072 | - | - |
| trained numbers (count) | 38673408 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 800: spike: one training batch at 1.98 nats against a mean of 0.802 before it
- step 1200: spike: one training batch at 1.55 nats against a mean of 0.691 before it
- step 1350: selection numbers at 90% of their final movement
- step 1900: output_share_from_bypass at 90% of its final value
- step 2250: bypass matrix at 90% of its final norm
- step 2300: re-mixing matrix at 90% of its final change
- step 3050: spike: one training batch at 1.41 nats against a mean of 0.542 before it
- step 3150: active_count within 1% of K from here on
- step 4650: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.431 nats
- step 5000: multiplier within 1% of its final value (0.0722) from here on
- step 5000: kept set never stops changing (final rate 0.243 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.52 | - | 3060 | - | 0 | 0.718 | 0 | 0 |
| 10 | 2.47 | 2.84 | 2470 | 0.0153 | 0.000924 | 0.648 | 0.126 | 0.0123 |
| 20 | 1.87 | 2.04 | 2420 | 0.00187 | 0.00248 | 0.594 | 0.308 | 0.0273 |
| 40 | 1.26 | 1.37 | 2720 | 0 | 0.00626 | 0.577 | 0.645 | 0.0382 |
| 60 | 1.08 | 1.14 | 2820 | 0 | 0.0107 | 0.574 | 0.968 | 0.0451 |
| 120 | 1.12 | 1.11 | 3350 | 0.278 | 0.0283 | 0.564 | 2.34 | 0.0599 |
| 220 | 0.936 | 0.993 | 3090 | 0.965 | 0.0598 | 0.583 | 3.96 | 0.0796 |
| 420 | 0.899 | 0.887 | 3080 | 0.840 | 0.109 | 0.591 | 5.83 | 0.0952 |
| 800 | 0.742 | 0.801 | 2990 | 0.523 | 0.159 | 0.594 | 8.32 | 0.116 |
| 1450 | 0.634 | 0.663 | 3090 | 0.294 | 0.197 | 0.580 | 11.1 | 0.131 |
| 2700 | 0.531 | 0.571 | 3080 | 0.232 | 0.224 | 0.566 | 14.1 | 0.149 |
| 5000 | 0.431 | 0.446 | 3060 | 0.0722 | 0.213 | 0.546 | 15.0 | 0.154 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 218 | 0.533 | 0.268 | 0.199 | 0.115 | 0.213 | 2.39 | 2.11 |
| 1 | 93.8 | 0.435 | 0.381 | 0.184 | 0.0646 | 0.163 | 2.71 | 1.97 |
| 2 | 91.4 | 0.454 | 0.347 | 0.200 | 0.0617 | 0.199 | 2.41 | 2.20 |
| 3 | 77.0 | 0.550 | 0.323 | 0.127 | 0.0532 | 0.166 | 2.82 | 2.28 |
| 4 | 74.0 | 0.559 | 0.295 | 0.146 | 0.0455 | 0.154 | 2.83 | 2.29 |
| 5 | 67.8 | 0.526 | 0.296 | 0.178 | 0.0474 | 0.179 | 3.10 | 2.34 |
| 6 | 81.8 | 0.563 | 0.282 | 0.155 | 0.0415 | 0.152 | 3.14 | 2.41 |
| 7 | 101 | 0.562 | 0.267 | 0.171 | 0.0418 | 0.150 | 3.14 | 2.42 |
| 8 | 85.9 | 0.546 | 0.299 | 0.154 | 0.0413 | 0.183 | 3.27 | 2.42 |
| 9 | 92.1 | 0.584 | 0.296 | 0.121 | 0.0404 | 0.169 | 3.18 | 2.39 |
| 10 | 64.9 | 0.512 | 0.320 | 0.168 | 0.0386 | 0.193 | 2.93 | 2.40 |
| 11 | 79.1 | 0.587 | 0.310 | 0.103 | 0.0439 | 0.182 | 3.12 | 2.45 |
| 12 | 79.1 | 0.517 | 0.332 | 0.152 | 0.0380 | 0.180 | 3.16 | 2.52 |
| 13 | 114 | 0.569 | 0.305 | 0.126 | 0.0423 | 0.170 | 3.30 | 2.60 |
| 14 | 116 | 0.563 | 0.298 | 0.139 | 0.0423 | 0.155 | 3.21 | 2.67 |
| 15 | 152 | 0.568 | 0.239 | 0.193 | 0.0476 | 0.163 | 3.17 | 2.76 |
| 16 | 156 | 0.626 | 0.180 | 0.193 | 0.0447 | 0.145 | 3.19 | 2.85 |
| 17 | 117 | 0.603 | 0.205 | 0.192 | 0.0358 | 0.305 | 3.55 | 2.88 |
| 18 | 124 | 0.612 | 0.213 | 0.175 | 0.0356 | 0.322 | 3.57 | 2.93 |
| 19 | 168 | 0.619 | 0.157 | 0.224 | 0.0406 | 0.214 | 3.35 | 3.05 |
| 20 | 194 | 0.628 | 0.118 | 0.254 | 0.0359 | 0.222 | 3.24 | 3.03 |
| 21 | 187 | 0.567 | 0.108 | 0.325 | 0.0319 | 0.545 | 3.17 | 3.01 |
| 22 | 239 | 0.598 | 0.0825 | 0.319 | 0.0354 | 0.416 | 2.86 | 3.03 |
| 23 | 282 | 0.462 | 0.0346 | 0.503 | 0.0513 | 0.180 | 2.03 | 2.73 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
