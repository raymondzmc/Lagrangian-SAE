# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K7168-s1

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K7168-s1
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K7168-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 256 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the frozen form, seed 1. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 7115 against K 7168, -0.7%)
- NaN or spike: yes (0 non-finite values, 19 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.89% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.221 against train_kl_window_mean 0.228 over the last 10% of steps (-3.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.227 | 0.256 [-11.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.217 | 0.244 [-11.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.218 | 0.244 [-10.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7115 | 7168 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 700: selection numbers at 90% of their final movement
- step 800: spike: one training batch at 1.19 nats against a mean of 0.385 before it
- step 1450: output_share_from_bypass at 90% of its final value
- step 1850: re-mixing matrix at 90% of its final change
- step 1850: bypass matrix at 90% of its final norm
- step 2450: spike: one training batch at 1.01 nats against a mean of 0.327 before it
- step 3300: spike: one training batch at 1.10 nats against a mean of 0.271 before it
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: active_count within 1% of K from here on
- step 4950: multiplier within 1% of its final value (0.0640) from here on
- step 5000: best validation_kl on the probe batch: 0.218 nats
- step 5000: kept set never stops changing (final rate 0.178 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.736 | - | 7140 | - | 0 | 0.799 | 0 | 0 |
| 10 | 0.536 | 0.644 | 7640 | 0.132 | 0.000943 | 0.796 | 0.144 | 0.00271 |
| 20 | 0.453 | 0.527 | 7590 | 0.228 | 0.00232 | 0.798 | 0.333 | 0.00547 |
| 40 | 0.363 | 0.388 | 7900 | 0.451 | 0.00564 | 0.793 | 0.739 | 0.00962 |
| 60 | 0.338 | 0.357 | 7900 | 0.692 | 0.0114 | 0.792 | 1.17 | 0.0120 |
| 120 | 0.370 | 0.359 | 7240 | 1.03 | 0.0785 | 0.797 | 2.98 | 0.0198 |
| 220 | 0.360 | 0.375 | 7110 | 0.970 | 0.137 | 0.790 | 4.97 | 0.0259 |
| 420 | 0.411 | 0.424 | 7020 | 0.914 | 0.216 | 0.779 | 7.93 | 0.0356 |
| 800 | 0.382 | 0.374 | 7130 | 0.416 | 0.236 | 0.762 | 10.9 | 0.0426 |
| 1450 | 0.353 | 0.389 | 7100 | 0.210 | 0.274 | 0.744 | 14.2 | 0.0513 |
| 2700 | 0.287 | 0.275 | 7120 | 0.0718 | 0.280 | 0.723 | 16.4 | 0.0561 |
| 5000 | 0.218 | 0.234 | 7110 | 0.0640 | 0.263 | 0.706 | 16.8 | 0.0569 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 288 | 0.507 | 0.306 | 0.187 | 0.0717 | 0.129 | 2.63 | 2.13 |
| 1 | 227 | 0.474 | 0.286 | 0.239 | 0.0640 | 0.170 | 3.20 | 2.50 |
| 2 | 232 | 0.504 | 0.274 | 0.222 | 0.0620 | 0.158 | 3.35 | 2.60 |
| 3 | 236 | 0.571 | 0.244 | 0.185 | 0.0544 | 0.164 | 3.32 | 2.71 |
| 4 | 236 | 0.618 | 0.248 | 0.134 | 0.0535 | 0.167 | 3.26 | 2.80 |
| 5 | 244 | 0.625 | 0.246 | 0.129 | 0.0522 | 0.172 | 3.30 | 2.78 |
| 6 | 235 | 0.670 | 0.237 | 0.0938 | 0.0429 | 0.198 | 3.44 | 2.87 |
| 7 | 199 | 0.657 | 0.227 | 0.116 | 0.0340 | 0.228 | 3.43 | 2.91 |
| 8 | 184 | 0.657 | 0.226 | 0.118 | 0.0285 | 0.285 | 3.47 | 2.92 |
| 9 | 198 | 0.650 | 0.204 | 0.145 | 0.0255 | 0.276 | 3.36 | 2.95 |
| 10 | 227 | 0.614 | 0.186 | 0.200 | 0.0282 | 0.253 | 3.26 | 2.97 |
| 11 | 243 | 0.682 | 0.179 | 0.139 | 0.0213 | 0.246 | 3.31 | 2.96 |
| 12 | 252 | 0.673 | 0.173 | 0.153 | 0.0203 | 0.247 | 3.32 | 2.96 |
| 13 | 233 | 0.680 | 0.178 | 0.142 | 0.0174 | 0.305 | 3.33 | 3.00 |
| 14 | 248 | 0.692 | 0.165 | 0.143 | 0.0185 | 0.301 | 3.28 | 3.05 |
| 15 | 262 | 0.664 | 0.147 | 0.189 | 0.0212 | 0.256 | 3.25 | 3.12 |
| 16 | 345 | 0.749 | 0.106 | 0.145 | 0.0206 | 0.169 | 3.10 | 3.19 |
| 17 | 267 | 0.735 | 0.0984 | 0.167 | 0.0171 | 0.237 | 3.25 | 3.22 |
| 18 | 290 | 0.746 | 0.0870 | 0.167 | 0.0145 | 0.211 | 3.22 | 3.25 |
| 19 | 350 | 0.752 | 0.0641 | 0.184 | 0.0145 | 0.195 | 3.07 | 3.30 |
| 20 | 307 | 0.718 | 0.0534 | 0.229 | 0.0122 | 0.183 | 2.99 | 3.30 |
| 21 | 286 | 0.696 | 0.0383 | 0.265 | 0.0103 | 0.219 | 2.98 | 3.27 |
| 22 | 242 | 0.652 | 0.0333 | 0.315 | 0.00802 | 0.416 | 3.02 | 3.21 |
| 23 | 222 | 0.674 | 0.0317 | 0.294 | 0.00748 | 0.538 | 3.12 | 3.19 |
| 24 | 236 | 0.622 | 0.0246 | 0.354 | 0.00668 | 0.539 | 3.13 | 3.20 |
| 25 | 268 | 0.651 | 0.0263 | 0.322 | 0.00629 | 0.431 | 3.14 | 3.27 |
| 26 | 322 | 0.651 | 0.0251 | 0.324 | 0.0112 | 0.209 | 2.96 | 3.35 |
| 27 | 234 | 0.425 | 0.0108 | 0.564 | 0.0327 | 0.470 | 2.35 | 3.22 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
