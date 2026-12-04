# Digest: il06-fixedkl-pilot-a1-t0.4277-K1792-s1

## a. Header

- run: il06-fixedkl-pilot-a1-t0.4277-K1792-s1
- parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
- git commit: 3ea957c543
- model: Qwen/Qwen3-0.6B; K = nan neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: attempt 1's controller unchanged, seed 1 (data order 1)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Attempt 1 passed at the 64 target (validation KL 0.4258 at 41.5 a layer against 0.4277 and 39.5). The same controller
should meet the same target on another seed.

**Predictions**

- pass: validation KL within 2% of 0.4277 (0.4191 to 0.4363) and the count within 10% of step 2's 39.5 a layer (35.6 to 43.5)
- the count rises above its start early (as in attempt 1, to about 3 times) and comes down; still falling at the end

## c. Health flags

- reached the count: no (active_count 1177 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +2.44% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.416 against train_kl_window_mean 0.422 over the last 10% of steps (-1.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.423 | 0.428 [-1.2%] | - | 0.426 [-0.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 5.76 | 0.415 [+1287.9%] | - | 5.83 [-1.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.418 | 0.415 [+0.7%] | - | 0.418 [-0.2%] |
| active_count, final step (neurons per token; nearer K is better) | 1177 | 1792 | - | 1152 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1050: spike: one training batch at 3.36 nats against a mean of 0.400 before it
- step 1400: spike: one training batch at 1.12 nats against a mean of 0.397 before it
- step 1500: best validation_kl on the probe batch: 0.386 nats
- step 2350: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 2950: output_share_from_bypass at 90% of its final value
- step 3300: spike: one training batch at 1.12 nats against a mean of 0.425 before it
- step 4300: selection numbers at 90% of their final movement
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: multiplier within 1% of its final value (0.000315) from here on
- step 5000: kept set never stops changing (final rate 0.247 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.11 | - | 1930 | - | 0 | 0.0145 | 0 | 0 |
| 10 | 2.14 | 2.26 | 2280 | 0 | 0.000926 | 0.0123 | 0.153 | 0.00325 |
| 20 | 1.20 | 1.49 | 2270 | 0 | 0.00248 | 0.0124 | 0.385 | 0.00785 |
| 40 | 0.822 | 0.879 | 2430 | 0 | 0.00599 | 0.0115 | 0.786 | 0.0136 |
| 60 | 0.704 | 0.736 | 2460 | 0 | 0.00972 | 0.0114 | 1.11 | 0.0160 |
| 120 | 0.609 | 0.620 | 2530 | 0 | 0.0254 | 0.0111 | 2.38 | 0.0214 |
| 220 | 0.520 | 0.542 | 2810 | 0 | 0.0493 | 0.00995 | 3.86 | 0.0253 |
| 420 | 0.459 | 0.491 | 3430 | 0 | 0.0946 | 0.00816 | 6.24 | 0.0306 |
| 800 | 0.408 | 0.400 | 4420 | 1.70e-05 | 0.171 | 0.00633 | 8.82 | 0.0360 |
| 1450 | 0.403 | 0.444 | 4270 | 3.65e-05 | 0.172 | 0.00656 | 12.6 | 0.0474 |
| 2700 | 0.422 | 0.407 | 1910 | 9.62e-05 | 0.220 | 0.0146 | 15.4 | 0.0578 |
| 5000 | 0.418 | 0.432 | 1180 | 0.000315 | 0.385 | 0.0238 | 16.4 | 0.0654 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 39.3 | 0.474 | 0.319 | 0.207 | 0.0941 | 0.209 | 2.20 | 1.78 |
| 1 | 28.9 | 0.420 | 0.300 | 0.280 | 0.0911 | 0.391 | 2.71 | 2.17 |
| 2 | 29.2 | 0.437 | 0.302 | 0.262 | 0.0949 | 0.431 | 2.97 | 2.38 |
| 3 | 27.7 | 0.520 | 0.263 | 0.217 | 0.0763 | 0.444 | 3.01 | 2.53 |
| 4 | 30.1 | 0.586 | 0.259 | 0.155 | 0.0749 | 0.505 | 3.13 | 2.53 |
| 5 | 33.8 | 0.585 | 0.261 | 0.155 | 0.0688 | 0.481 | 3.03 | 2.48 |
| 6 | 35.4 | 0.638 | 0.251 | 0.110 | 0.0644 | 0.505 | 3.20 | 2.54 |
| 7 | 30.9 | 0.624 | 0.241 | 0.135 | 0.0470 | 0.515 | 3.17 | 2.57 |
| 8 | 30.3 | 0.618 | 0.243 | 0.139 | 0.0447 | 0.503 | 3.20 | 2.56 |
| 9 | 26.9 | 0.596 | 0.224 | 0.180 | 0.0436 | 0.394 | 3.06 | 2.60 |
| 10 | 26.2 | 0.531 | 0.211 | 0.258 | 0.0439 | 0.339 | 2.98 | 2.68 |
| 11 | 21.8 | 0.563 | 0.240 | 0.196 | 0.0391 | 0.337 | 3.04 | 2.73 |
| 12 | 19.9 | 0.550 | 0.239 | 0.210 | 0.0366 | 0.346 | 3.03 | 2.76 |
| 13 | 20.4 | 0.570 | 0.232 | 0.198 | 0.0329 | 0.409 | 3.07 | 2.84 |
| 14 | 22.9 | 0.587 | 0.219 | 0.193 | 0.0326 | 0.385 | 3.09 | 2.89 |
| 15 | 25.3 | 0.556 | 0.201 | 0.243 | 0.0386 | 0.349 | 3.06 | 3.02 |
| 16 | 42.6 | 0.675 | 0.140 | 0.185 | 0.0571 | 0.208 | 3.11 | 3.16 |
| 17 | 40.0 | 0.684 | 0.114 | 0.202 | 0.0358 | 0.301 | 3.36 | 3.21 |
| 18 | 45.8 | 0.687 | 0.109 | 0.204 | 0.0357 | 0.251 | 3.37 | 3.36 |
| 19 | 52.8 | 0.689 | 0.0840 | 0.227 | 0.0427 | 0.200 | 3.26 | 3.45 |
| 20 | 56.9 | 0.663 | 0.0684 | 0.269 | 0.0340 | 0.213 | 3.27 | 3.50 |
| 21 | 56.8 | 0.648 | 0.0502 | 0.302 | 0.0299 | 0.206 | 3.22 | 3.51 |
| 22 | 60.9 | 0.612 | 0.0435 | 0.344 | 0.0209 | 0.415 | 3.29 | 3.47 |
| 23 | 64.8 | 0.638 | 0.0407 | 0.321 | 0.0177 | 0.573 | 3.40 | 3.44 |
| 24 | 71.3 | 0.581 | 0.0312 | 0.388 | 0.0153 | 0.635 | 3.38 | 3.45 |
| 25 | 80.4 | 0.599 | 0.0327 | 0.369 | 0.0162 | 0.621 | 3.42 | 3.55 |
| 26 | 86.5 | 0.600 | 0.0290 | 0.371 | 0.0246 | 0.375 | 3.25 | 3.65 |
| 27 | 69.3 | 0.413 | 0.0118 | 0.575 | 0.0322 | 0.232 | 2.40 | 3.58 |

## h. Anomalies

- the mask needs a scale of 62.6 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.495
- validation_kl ends +8.2% above its best (step 1500)
