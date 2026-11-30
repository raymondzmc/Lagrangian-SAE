# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K896-s1

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K896-s1
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K896-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 32 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the frozen form, seed 1. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 899.6 against K 896.0, +0.4%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.62% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.445 against train_kl_window_mean 0.457 over the last 10% of steps (-2.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.455 | 0.552 [-17.6%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.436 | 0.549 [-20.7%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.435 | 0.549 [-20.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 899.6 | 896.0 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1400: spike: one training batch at 1.30 nats against a mean of 0.607 before it
- step 1600: selection numbers at 90% of their final movement
- step 2250: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3250: spike: one training batch at 1.25 nats against a mean of 0.507 before it
- step 3300: spike: one training batch at 1.68 nats against a mean of 0.539 before it
- step 4450: active_count within 1% of K from here on
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.435 nats
- step 5000: multiplier within 1% of its final value (0.124) from here on
- step 5000: kept set never stops changing (final rate 0.242 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.45 | - | 921 | - | 0 | 0.636 | 0 | 0 |
| 10 | 2.95 | 3.63 | 1140 | 0.389 | 0.000847 | 0.637 | 0.150 | 0.00375 |
| 20 | 2.03 | 2.40 | 1250 | 0.926 | 0.00244 | 0.622 | 0.400 | 0.00880 |
| 40 | 1.21 | 1.28 | 1280 | 1.80 | 0.00739 | 0.622 | 0.841 | 0.0165 |
| 60 | 1.03 | 1.04 | 1210 | 2.65 | 0.0209 | 0.638 | 1.17 | 0.0193 |
| 120 | 0.965 | 0.963 | 851 | 3.08 | 0.117 | 0.636 | 2.36 | 0.0268 |
| 220 | 0.818 | 0.848 | 866 | 2.62 | 0.129 | 0.623 | 3.83 | 0.0328 |
| 420 | 0.754 | 0.820 | 850 | 2.21 | 0.208 | 0.614 | 6.36 | 0.0412 |
| 800 | 0.645 | 0.671 | 888 | 0.794 | 0.222 | 0.588 | 8.98 | 0.0489 |
| 1450 | 0.583 | 0.645 | 927 | 0.482 | 0.261 | 0.560 | 12.2 | 0.0569 |
| 2700 | 0.528 | 0.517 | 918 | 0.209 | 0.302 | 0.525 | 15.6 | 0.0667 |
| 5000 | 0.435 | 0.462 | 900 | 0.124 | 0.303 | 0.479 | 16.8 | 0.0713 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 25.5 | 0.478 | 0.303 | 0.220 | 0.0892 | 0.144 | 1.90 | 1.57 |
| 1 | 19.6 | 0.417 | 0.282 | 0.301 | 0.0723 | 0.325 | 2.27 | 1.87 |
| 2 | 18.8 | 0.422 | 0.299 | 0.279 | 0.0869 | 0.383 | 2.58 | 2.11 |
| 3 | 18.5 | 0.514 | 0.256 | 0.229 | 0.0802 | 0.410 | 2.87 | 2.26 |
| 4 | 21.1 | 0.590 | 0.250 | 0.160 | 0.0758 | 0.473 | 2.99 | 2.24 |
| 5 | 21.8 | 0.576 | 0.259 | 0.165 | 0.0714 | 0.426 | 2.83 | 2.20 |
| 6 | 23.1 | 0.625 | 0.260 | 0.115 | 0.0692 | 0.443 | 3.23 | 2.43 |
| 7 | 19.3 | 0.607 | 0.251 | 0.142 | 0.0499 | 0.447 | 3.24 | 2.50 |
| 8 | 18.4 | 0.597 | 0.256 | 0.147 | 0.0469 | 0.409 | 3.24 | 2.51 |
| 9 | 15.8 | 0.567 | 0.241 | 0.192 | 0.0451 | 0.291 | 3.05 | 2.57 |
| 10 | 16.0 | 0.499 | 0.224 | 0.277 | 0.0482 | 0.252 | 2.89 | 2.66 |
| 11 | 12.8 | 0.519 | 0.266 | 0.215 | 0.0399 | 0.241 | 2.80 | 2.72 |
| 12 | 11.1 | 0.507 | 0.271 | 0.223 | 0.0366 | 0.242 | 2.78 | 2.78 |
| 13 | 11.5 | 0.523 | 0.262 | 0.215 | 0.0320 | 0.296 | 2.86 | 2.88 |
| 14 | 13.1 | 0.538 | 0.249 | 0.213 | 0.0328 | 0.254 | 2.83 | 2.94 |
| 15 | 15.4 | 0.514 | 0.221 | 0.264 | 0.0385 | 0.231 | 2.86 | 3.11 |
| 16 | 34.7 | 0.635 | 0.160 | 0.205 | 0.0491 | 0.194 | 3.16 | 3.29 |
| 17 | 29.5 | 0.663 | 0.124 | 0.214 | 0.0365 | 0.211 | 3.56 | 3.39 |
| 18 | 38.5 | 0.665 | 0.119 | 0.215 | 0.0367 | 0.212 | 3.59 | 3.63 |
| 19 | 56.2 | 0.676 | 0.0913 | 0.233 | 0.0396 | 0.270 | 3.50 | 3.84 |
| 20 | 55.2 | 0.645 | 0.0776 | 0.278 | 0.0333 | 0.226 | 3.62 | 3.97 |
| 21 | 56.5 | 0.635 | 0.0583 | 0.307 | 0.0295 | 0.243 | 3.62 | 4.08 |
| 22 | 47.6 | 0.595 | 0.0515 | 0.353 | 0.0237 | 0.230 | 3.70 | 4.07 |
| 23 | 47.3 | 0.620 | 0.0486 | 0.331 | 0.0208 | 0.363 | 3.84 | 4.04 |
| 24 | 50.8 | 0.560 | 0.0377 | 0.403 | 0.0184 | 0.405 | 3.79 | 4.10 |
| 25 | 60.2 | 0.574 | 0.0392 | 0.386 | 0.0199 | 0.351 | 3.88 | 4.24 |
| 26 | 78.2 | 0.581 | 0.0346 | 0.385 | 0.0261 | 0.200 | 3.76 | 4.42 |
| 27 | 63.0 | 0.402 | 0.0142 | 0.583 | 0.0342 | 0.314 | 2.66 | 4.36 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
