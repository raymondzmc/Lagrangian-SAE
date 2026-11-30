# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K7168-s0

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K7168-s0
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K7168-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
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

- reached the count: no (active_count 7091 against K 7168, -1.1%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.73% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.251 against train_kl_window_mean 0.261 over the last 10% of steps (-3.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.261 | 0.292 [-10.9%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.246 | 0.284 [-13.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.246 | 0.284 [-13.4%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7091 | 7168 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1350: selection numbers at 90% of their final movement
- step 1500: spike: one training batch at 0.657 nats against a mean of 0.324 before it
- step 1900: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 3400: spike: one training batch at 0.618 nats against a mean of 0.279 before it
- step 3700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4350: spike: one training batch at 0.938 nats against a mean of 0.262 before it
- step 4650: best validation_kl on the probe batch: 0.244 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0884) from here on
- step 5000: kept set never stops changing (final rate 0.218 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.27 | - | 6910 | - | 0 | 0.762 | 0 | 0 |
| 10 | 0.959 | 1.54 | 7250 | 0.186 | 0.000856 | 0.764 | 0.0762 | 0.000370 |
| 20 | 0.697 | 0.890 | 8140 | 0.333 | 0.00216 | 0.745 | 0.208 | 0.00101 |
| 40 | 0.494 | 0.575 | 8460 | 0.726 | 0.00508 | 0.734 | 0.445 | 0.00188 |
| 60 | 0.424 | 0.447 | 8600 | 1.22 | 0.00918 | 0.726 | 0.677 | 0.00255 |
| 120 | 0.346 | 0.400 | 8200 | 2.41 | 0.0550 | 0.733 | 1.42 | 0.00385 |
| 220 | 0.358 | 0.398 | 7040 | 2.71 | 0.161 | 0.724 | 2.42 | 0.00531 |
| 420 | 0.318 | 0.356 | 6800 | 1.97 | 0.197 | 0.715 | 3.78 | 0.00671 |
| 800 | 0.309 | 0.337 | 6890 | 0.575 | 0.217 | 0.709 | 5.59 | 0.00813 |
| 1450 | 0.303 | 0.324 | 7110 | 0.284 | 0.233 | 0.704 | 7.72 | 0.00954 |
| 2700 | 0.275 | 0.287 | 7060 | 0.0816 | 0.254 | 0.687 | 9.73 | 0.0109 |
| 5000 | 0.246 | 0.263 | 7090 | 0.0884 | 0.252 | 0.676 | 10.3 | 0.0113 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 201 | 0.605 | 0.160 | 0.235 | 0.0355 | 0.130 | 1.53 | 1.50 |
| 1 | 235 | 0.504 | 0.123 | 0.374 | 0.0260 | 0.185 | 1.70 | 1.49 |
| 2 | 233 | 0.627 | 0.129 | 0.244 | 0.0360 | 0.190 | 1.82 | 1.49 |
| 3 | 235 | 0.552 | 0.0990 | 0.349 | 0.0398 | 0.204 | 1.74 | 1.54 |
| 4 | 229 | 0.669 | 0.113 | 0.219 | 0.0375 | 0.199 | 1.82 | 1.55 |
| 5 | 230 | 0.724 | 0.110 | 0.166 | 0.0413 | 0.159 | 1.75 | 1.56 |
| 6 | 229 | 0.756 | 0.105 | 0.139 | 0.0402 | 0.188 | 1.89 | 1.62 |
| 7 | 179 | 0.732 | 0.109 | 0.159 | 0.0340 | 0.211 | 1.85 | 1.67 |
| 8 | 181 | 0.748 | 0.104 | 0.148 | 0.0298 | 0.233 | 1.95 | 1.70 |
| 9 | 192 | 0.712 | 0.0890 | 0.199 | 0.0300 | 0.208 | 1.91 | 1.74 |
| 10 | 229 | 0.635 | 0.0657 | 0.299 | 0.0249 | 0.199 | 1.91 | 1.77 |
| 11 | 222 | 0.748 | 0.0728 | 0.180 | 0.0218 | 0.187 | 1.91 | 1.77 |
| 12 | 224 | 0.773 | 0.0752 | 0.152 | 0.0206 | 0.196 | 1.90 | 1.81 |
| 13 | 226 | 0.777 | 0.0720 | 0.151 | 0.0153 | 0.215 | 1.95 | 1.80 |
| 14 | 244 | 0.804 | 0.0626 | 0.133 | 0.0137 | 0.210 | 1.87 | 1.81 |
| 15 | 257 | 0.766 | 0.0573 | 0.177 | 0.0139 | 0.194 | 1.94 | 1.87 |
| 16 | 349 | 0.835 | 0.0332 | 0.132 | 0.0148 | 0.160 | 2.01 | 1.90 |
| 17 | 267 | 0.768 | 0.0261 | 0.206 | 0.0102 | 0.192 | 2.02 | 1.88 |
| 18 | 281 | 0.781 | 0.0215 | 0.197 | 0.00957 | 0.200 | 2.01 | 1.88 |
| 19 | 307 | 0.792 | 0.0140 | 0.194 | 0.00894 | 0.178 | 2.01 | 1.89 |
| 20 | 280 | 0.734 | 0.0110 | 0.255 | 0.00683 | 0.233 | 2.11 | 2.03 |
| 21 | 283 | 0.735 | 0.00828 | 0.257 | 0.00431 | 0.316 | 2.15 | 2.04 |
| 22 | 280 | 0.694 | 0.00697 | 0.299 | 0.00300 | 0.447 | 2.18 | 2.10 |
| 23 | 277 | 0.698 | 0.00632 | 0.296 | 0.00247 | 0.565 | 2.23 | 2.09 |
| 24 | 292 | 0.621 | 0.00443 | 0.375 | 0.00266 | 0.520 | 2.18 | 2.09 |
| 25 | 322 | 0.634 | 0.00361 | 0.363 | 0.00317 | 0.448 | 2.19 | 2.09 |
| 26 | 337 | 0.525 | 0.00281 | 0.472 | 0.00574 | 0.349 | 2.06 | 2.09 |
| 27 | 272 | 0.420 | 0.000924 | 0.579 | 0.00688 | 0.344 | 1.50 | 1.99 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
