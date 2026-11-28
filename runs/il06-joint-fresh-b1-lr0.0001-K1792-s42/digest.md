# Digest: il06-joint-fresh-b1-lr0.0001-K1792-s42

## a. Header

- run: il06-joint-fresh-b1-lr0.0001-K1792-s42
- parent: il06-joint-lr0.0001-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm (thresholds at 0.1, the multiplier) at 64 a layer on the extended token file, 1 times 40,000 contexts, each read once; the correction at 0.0001
- config diff from the parent:
  - data.token_file: data/tokens/openwebtext-qwen2.5-c256-s42.npy -> data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy
  - data.token_sha256: c3c191d91e59a380ec31da060886f7398999493a5ec94f70aaeaa7373... -> f21781738535a4d22329ace6549e365e762fba0327e0ca7fbb9e641c5...
  - data.train_more: (absent) -> [43000, 300000]

## b. Hypothesis and predictions

**Hypothesis**

Part B4: the joint arm's learning curve beside the baseline's at the same rate and budget. At 5,000 steps on the old text it led the baseline by 12.7% at 1e-4.

**Predictions**

- compare with il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42 at matched tokens along the run and at its end
- the lead at the end of the run: if it shrinks as the budget grows, the 5,000-step ordering was partly the baseline's slower start; if it holds, the selection is worth it at convergence
- the count ends within 1% of K; validation not above training by more than 2%
- its final slope beside the baseline's: at 5,000 steps it was -1.5% against -2.9%

## c. Health flags

- reached the count: yes (active_count 1786 against K 1792, -0.3%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.41% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.378 against train_kl_window_mean 0.379 over the last 10% of steps (-0.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.381 | 0.430 [-11.6%] | 0.989 [-61.5%] | 0.379 [+0.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.375 | 0.422 [-11.3%] | 0.961 [-61.0%] | 0.363 [+3.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.379 | 0.422 [-10.3%] | 0.957 [-60.4%] | 0.362 [+4.8%] |
| active_count, final step (neurons per token; nearer K is better) | 1786 | 1792 | 1763 | 1782 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 390: spike: one training batch at 2.27 nats against a mean of 0.650 before it
- step 430: spike: one training batch at 1.76 nats against a mean of 0.699 before it
- step 1250: spike: one training batch at 1.34 nats against a mean of 0.523 before it
- step 1900: selection numbers at 90% of their final movement
- step 2100: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 4600: correction_update_to_weight_ratio under 1e-4 from here on
- step 4650: active_count within 1% of K from here on
- step 4850: best validation_kl on the probe batch: 0.373 nats
- step 5000: multiplier within 1% of its final value (0.0873) from here on
- step 5000: kept set never stops changing (final rate 0.226 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 | 0 |
| 10 | 3.77 | 3.80 | 5030 | 1.91 | 0.00526 | 0.174 | 0.167 | 0.00412 |
| 20 | 2.12 | 2.41 | 4140 | 3.24 | 0.0207 | 0.201 | 0.397 | 0.00904 |
| 40 | 1.15 | 1.27 | 3040 | 4.73 | 0.0979 | 0.253 | 0.840 | 0.0165 |
| 60 | 1.00 | 1.01 | 2200 | 5.16 | 0.225 | 0.297 | 1.19 | 0.0201 |
| 120 | 0.932 | 0.930 | 1780 | 4.95 | 0.420 | 0.335 | 2.79 | 0.0290 |
| 220 | 0.733 | 0.733 | 1710 | 4.21 | 0.469 | 0.351 | 4.06 | 0.0322 |
| 420 | 0.703 | 0.699 | 1710 | 3.18 | 0.581 | 0.376 | 6.84 | 0.0402 |
| 800 | 0.536 | 0.584 | 1700 | 1.41 | 0.696 | 0.392 | 8.91 | 0.0438 |
| 1450 | 0.492 | 0.510 | 1770 | 0.267 | 0.829 | 0.405 | 11.8 | 0.0504 |
| 2700 | 0.432 | 0.449 | 1780 | 0.190 | 0.956 | 0.413 | 14.6 | 0.0582 |
| 5000 | 0.379 | 0.382 | 1790 | 0.0873 | 0.986 | 0.418 | 15.8 | 0.0617 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 49.5 | 0.498 | 0.278 | 0.225 | 0.0839 | 0.406 | 1.69 | 1.44 |
| 1 | 33.2 | 0.415 | 0.277 | 0.308 | 0.0727 | 0.733 | 2.37 | 1.90 |
| 2 | 28.0 | 0.425 | 0.298 | 0.277 | 0.0813 | 0.699 | 2.65 | 2.24 |
| 3 | 26.4 | 0.513 | 0.246 | 0.241 | 0.0712 | 0.783 | 2.86 | 2.30 |
| 4 | 28.3 | 0.587 | 0.242 | 0.171 | 0.0683 | 0.788 | 2.88 | 2.31 |
| 5 | 34.2 | 0.583 | 0.247 | 0.171 | 0.0596 | 0.719 | 2.86 | 2.26 |
| 6 | 38.2 | 0.641 | 0.238 | 0.121 | 0.0574 | 0.714 | 2.99 | 2.31 |
| 7 | 32.8 | 0.621 | 0.227 | 0.151 | 0.0436 | 0.731 | 2.89 | 2.35 |
| 8 | 32.8 | 0.616 | 0.231 | 0.153 | 0.0383 | 0.675 | 2.87 | 2.32 |
| 9 | 33.2 | 0.591 | 0.215 | 0.194 | 0.0380 | 0.647 | 2.80 | 2.40 |
| 10 | 39.1 | 0.534 | 0.197 | 0.269 | 0.0376 | 0.678 | 2.67 | 2.53 |
| 11 | 34.6 | 0.568 | 0.226 | 0.206 | 0.0346 | 0.706 | 2.77 | 2.57 |
| 12 | 33.1 | 0.567 | 0.225 | 0.208 | 0.0314 | 0.683 | 2.75 | 2.56 |
| 13 | 32.2 | 0.580 | 0.218 | 0.201 | 0.0271 | 0.719 | 2.73 | 2.64 |
| 14 | 40.7 | 0.603 | 0.201 | 0.195 | 0.0285 | 0.741 | 2.83 | 2.68 |
| 15 | 43.0 | 0.565 | 0.188 | 0.247 | 0.0338 | 0.782 | 2.87 | 2.86 |
| 16 | 103 | 0.705 | 0.122 | 0.174 | 0.0368 | 0.797 | 3.02 | 2.97 |
| 17 | 65.8 | 0.695 | 0.106 | 0.199 | 0.0303 | 0.924 | 3.23 | 3.04 |
| 18 | 87.7 | 0.699 | 0.104 | 0.197 | 0.0299 | 1.08 | 3.40 | 3.35 |
| 19 | 114 | 0.711 | 0.0802 | 0.209 | 0.0327 | 1.13 | 3.30 | 3.56 |
| 20 | 108 | 0.680 | 0.0689 | 0.251 | 0.0264 | 1.29 | 3.42 | 3.66 |
| 21 | 115 | 0.669 | 0.0484 | 0.283 | 0.0220 | 1.71 | 3.40 | 3.70 |
| 22 | 91.5 | 0.626 | 0.0435 | 0.330 | 0.0166 | 2.14 | 3.43 | 3.66 |
| 23 | 84.2 | 0.641 | 0.0405 | 0.318 | 0.0149 | 2.62 | 3.49 | 3.63 |
| 24 | 88.9 | 0.582 | 0.0336 | 0.385 | 0.0149 | 2.74 | 3.44 | 3.68 |
| 25 | 109 | 0.603 | 0.0328 | 0.364 | 0.0139 | 2.60 | 3.49 | 3.81 |
| 26 | 147 | 0.618 | 0.0280 | 0.354 | 0.0203 | 2.29 | 3.34 | 3.95 |
| 27 | 113 | 0.426 | 0.0113 | 0.563 | 0.0277 | 2.70 | 2.39 | 4.02 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
