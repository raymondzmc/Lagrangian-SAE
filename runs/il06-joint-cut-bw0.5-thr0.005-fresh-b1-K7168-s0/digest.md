# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K7168-s0

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K7168-s0
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K7168-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 256 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the frozen form, seed 0. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 7104 against K 7168, -0.9%)
- NaN or spike: yes (0 non-finite values, 15 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.07% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.226 against train_kl_window_mean 0.231 over the last 10% of steps (-2.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.229 | 0.254 [-9.9%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.224 | 0.246 [-8.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.222 | 0.246 [-9.5%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7104 | 7168 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: selection numbers at 90% of their final movement
- step 850: spike: one training batch at 1.13 nats against a mean of 0.347 before it
- step 900: spike: one training batch at 1.28 nats against a mean of 0.396 before it
- step 1500: output_share_from_bypass at 90% of its final value
- step 1850: re-mixing matrix at 90% of its final change
- step 1850: bypass matrix at 90% of its final norm
- step 1850: spike: one training batch at 1.09 nats against a mean of 0.351 before it
- step 3750: active_count within 1% of K from here on
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.222 nats
- step 5000: multiplier within 1% of its final value (0.0412) from here on
- step 5000: kept set never stops changing (final rate 0.178 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.755 | - | 7070 | - | 0 | 0.797 | 0 | 0 |
| 10 | 0.547 | 0.700 | 7570 | 0.132 | 0.000938 | 0.797 | 0.142 | 0.00266 |
| 20 | 0.460 | 0.516 | 7620 | 0.213 | 0.00235 | 0.797 | 0.335 | 0.00547 |
| 40 | 0.361 | 0.389 | 7870 | 0.420 | 0.00572 | 0.792 | 0.733 | 0.00951 |
| 60 | 0.341 | 0.354 | 7840 | 0.651 | 0.0114 | 0.793 | 1.16 | 0.0118 |
| 120 | 0.349 | 0.376 | 7220 | 0.997 | 0.0758 | 0.795 | 2.93 | 0.0190 |
| 220 | 0.354 | 0.366 | 7110 | 0.934 | 0.130 | 0.787 | 4.95 | 0.0259 |
| 420 | 0.357 | 0.349 | 7040 | 0.737 | 0.176 | 0.777 | 7.47 | 0.0331 |
| 800 | 0.365 | 0.347 | 6990 | 0.404 | 0.230 | 0.758 | 10.8 | 0.0424 |
| 1450 | 0.394 | 0.363 | 7090 | 0.120 | 0.264 | 0.742 | 14.2 | 0.0510 |
| 2700 | 0.288 | 0.293 | 7150 | 0.0983 | 0.277 | 0.721 | 17.0 | 0.0567 |
| 5000 | 0.222 | 0.223 | 7100 | 0.0412 | 0.260 | 0.703 | 17.2 | 0.0574 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 298 | 0.511 | 0.301 | 0.189 | 0.0732 | 0.137 | 2.65 | 2.15 |
| 1 | 234 | 0.472 | 0.287 | 0.241 | 0.0654 | 0.170 | 3.25 | 2.59 |
| 2 | 236 | 0.515 | 0.288 | 0.198 | 0.0645 | 0.160 | 3.42 | 2.77 |
| 3 | 234 | 0.569 | 0.247 | 0.185 | 0.0591 | 0.166 | 3.45 | 2.86 |
| 4 | 237 | 0.618 | 0.248 | 0.134 | 0.0550 | 0.171 | 3.34 | 2.95 |
| 5 | 245 | 0.624 | 0.246 | 0.129 | 0.0523 | 0.169 | 3.35 | 2.92 |
| 6 | 234 | 0.665 | 0.240 | 0.0950 | 0.0433 | 0.196 | 3.51 | 3.02 |
| 7 | 197 | 0.658 | 0.227 | 0.116 | 0.0324 | 0.228 | 3.49 | 3.06 |
| 8 | 185 | 0.653 | 0.228 | 0.119 | 0.0289 | 0.279 | 3.53 | 3.07 |
| 9 | 195 | 0.645 | 0.208 | 0.147 | 0.0271 | 0.273 | 3.45 | 3.09 |
| 10 | 225 | 0.610 | 0.191 | 0.199 | 0.0296 | 0.254 | 3.31 | 3.09 |
| 11 | 239 | 0.678 | 0.182 | 0.140 | 0.0216 | 0.245 | 3.35 | 3.06 |
| 12 | 249 | 0.672 | 0.178 | 0.149 | 0.0209 | 0.241 | 3.39 | 3.08 |
| 13 | 229 | 0.678 | 0.182 | 0.140 | 0.0175 | 0.301 | 3.37 | 3.11 |
| 14 | 245 | 0.689 | 0.168 | 0.144 | 0.0193 | 0.296 | 3.37 | 3.16 |
| 15 | 259 | 0.664 | 0.150 | 0.185 | 0.0208 | 0.251 | 3.35 | 3.24 |
| 16 | 341 | 0.750 | 0.107 | 0.143 | 0.0202 | 0.174 | 3.22 | 3.30 |
| 17 | 268 | 0.732 | 0.0991 | 0.169 | 0.0166 | 0.230 | 3.34 | 3.35 |
| 18 | 290 | 0.745 | 0.0878 | 0.167 | 0.0148 | 0.209 | 3.37 | 3.37 |
| 19 | 352 | 0.749 | 0.0654 | 0.186 | 0.0156 | 0.198 | 3.14 | 3.43 |
| 20 | 309 | 0.717 | 0.0545 | 0.228 | 0.0120 | 0.180 | 3.07 | 3.43 |
| 21 | 287 | 0.696 | 0.0382 | 0.266 | 0.0103 | 0.213 | 3.08 | 3.37 |
| 22 | 242 | 0.652 | 0.0340 | 0.314 | 0.00775 | 0.406 | 3.10 | 3.32 |
| 23 | 219 | 0.670 | 0.0320 | 0.298 | 0.00794 | 0.525 | 3.19 | 3.29 |
| 24 | 233 | 0.618 | 0.0253 | 0.356 | 0.00660 | 0.523 | 3.19 | 3.31 |
| 25 | 266 | 0.648 | 0.0265 | 0.325 | 0.00636 | 0.421 | 3.20 | 3.36 |
| 26 | 321 | 0.651 | 0.0249 | 0.324 | 0.0117 | 0.207 | 3.02 | 3.42 |
| 27 | 233 | 0.428 | 0.0109 | 0.561 | 0.0344 | 0.457 | 2.41 | 3.30 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
