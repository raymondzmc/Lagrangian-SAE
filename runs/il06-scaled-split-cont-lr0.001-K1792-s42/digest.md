# Digest: il06-scaled-split-cont-lr0.001-K1792-s42

## a. Header

- run: il06-scaled-split-cont-lr0.001-K1792-s42
- parent: il06-split-cont-lr0.01-K1792-s42
- git commit: 360197d4ec
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_scaled; correction recon_skip
- change from the parent: a trained scale per neuron inside each layer's ranking as well (scales and shifts at rate 0.001), from the same start
- config diff from the parent:
  - optim.lr: 0.01 -> 0.001
  - trainable.mask.learn_scale: False -> True

## b. Hypothesis and predictions

**Hypothesis**

Candidate D1 of Amendment 1 as worded: rank inside each layer by a learned scale times the magnitude, scales from 1, from the trained baseline, the multiplier kept so the split is learned. Round 2's scale inside a fixed-count top-k did harm at rates 0.01 and above and nothing at 0.003.

**Predictions**

- at step 0 identical to the continued baseline
- D1 adds to D2: at least 4.3% below il06-split-cont-lr0.01-K1792-s42
- the scales do harm again: above it, with the share inside own-count top-k falling under 0.9
- the lower rate is the safer one

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.76% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.364 against train_kl_window_mean 0.371 over the last 10% of steps (-1.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.376 | 0.400 [-5.9%] | - | 0.430 [-12.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.360 | 0.385 [-6.7%] | - | 0.422 [-14.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.360 | 0.385 [-6.7%] | - | 0.422 [-14.9%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 58834972 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 0: re-mixing matrix at 90% of its final change
- step 0: bypass matrix at 90% of its final norm
- step 0: output_share_from_bypass at 90% of its final value
- step 4250: selection numbers at 90% of their final movement
- step 4900: multiplier within 1% of its final value (0.142) from here on
- step 5000: best validation_kl on the probe batch: 0.360 nats
- step 5000: kept set never stops changing (final rate 0.254 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000102)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.422 | - | 1790 | - | 0 | 1.00 | 18.4 | 0.0701 |
| 10 | 0.420 | 0.418 | 1790 | 0.0290 | 0.00304 | 0.992 | 18.4 | 0.0701 |
| 20 | 0.426 | 0.422 | 1790 | 0.0648 | 0.00420 | 0.990 | 18.4 | 0.0701 |
| 40 | 0.421 | 0.412 | 1790 | 0.110 | 0.00567 | 0.985 | 18.4 | 0.0700 |
| 60 | 0.418 | 0.420 | 1790 | 0.105 | 0.00678 | 0.978 | 18.4 | 0.0702 |
| 120 | 0.418 | 0.408 | 1790 | 0.106 | 0.00941 | 0.948 | 18.4 | 0.0700 |
| 220 | 0.420 | 0.412 | 1790 | 0.112 | 0.0128 | 0.882 | 18.4 | 0.0699 |
| 420 | 0.405 | 0.411 | 1790 | 0.124 | 0.0180 | 0.780 | 18.5 | 0.0693 |
| 800 | 0.400 | 0.405 | 1790 | 0.138 | 0.0258 | 0.681 | 18.5 | 0.0691 |
| 1450 | 0.382 | 0.394 | 1790 | 0.146 | 0.0367 | 0.617 | 18.5 | 0.0689 |
| 2700 | 0.371 | 0.378 | 1790 | 0.151 | 0.0539 | 0.584 | 18.6 | 0.0692 |
| 5000 | 0.360 | 0.377 | 1790 | 0.142 | 0.0794 | 0.564 | 18.9 | 0.0695 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 37.0 | 0.451 | 0.344 | 0.205 | 0.0988 | 0.0714 | 2.65 | 2.06 |
| 1 | 21.0 | 0.401 | 0.314 | 0.285 | 0.104 | 0.0627 | 2.97 | 2.32 |
| 2 | 25.0 | 0.425 | 0.322 | 0.254 | 0.0897 | 0.0646 | 3.21 | 2.59 |
| 3 | 23.0 | 0.505 | 0.273 | 0.222 | 0.0804 | 0.0645 | 3.30 | 2.71 |
| 4 | 26.0 | 0.571 | 0.269 | 0.160 | 0.0683 | 0.0663 | 3.35 | 2.74 |
| 5 | 33.0 | 0.569 | 0.271 | 0.160 | 0.0605 | 0.0618 | 3.36 | 2.69 |
| 6 | 37.0 | 0.622 | 0.265 | 0.113 | 0.0592 | 0.0606 | 3.51 | 2.76 |
| 7 | 32.0 | 0.613 | 0.248 | 0.139 | 0.0432 | 0.0611 | 3.45 | 2.79 |
| 8 | 34.0 | 0.609 | 0.250 | 0.141 | 0.0386 | 0.0632 | 3.56 | 2.78 |
| 9 | 37.0 | 0.593 | 0.230 | 0.177 | 0.0344 | 0.0646 | 3.38 | 2.81 |
| 10 | 41.0 | 0.540 | 0.211 | 0.249 | 0.0339 | 0.0675 | 3.28 | 2.91 |
| 11 | 37.0 | 0.580 | 0.234 | 0.186 | 0.0319 | 0.0707 | 3.38 | 2.96 |
| 12 | 35.0 | 0.573 | 0.230 | 0.197 | 0.0287 | 0.0731 | 3.41 | 3.01 |
| 13 | 34.0 | 0.584 | 0.230 | 0.186 | 0.0249 | 0.0728 | 3.47 | 3.11 |
| 14 | 41.0 | 0.602 | 0.215 | 0.184 | 0.0263 | 0.0736 | 3.47 | 3.18 |
| 15 | 44.0 | 0.572 | 0.194 | 0.234 | 0.0317 | 0.0774 | 3.46 | 3.33 |
| 16 | 81.0 | 0.667 | 0.146 | 0.186 | 0.0364 | 0.0805 | 3.44 | 3.55 |
| 17 | 68.0 | 0.682 | 0.118 | 0.200 | 0.0268 | 0.0854 | 3.78 | 3.63 |
| 18 | 85.0 | 0.686 | 0.111 | 0.203 | 0.0264 | 0.0887 | 3.77 | 3.80 |
| 19 | 107 | 0.690 | 0.0868 | 0.224 | 0.0292 | 0.103 | 3.67 | 4.02 |
| 20 | 105 | 0.657 | 0.0738 | 0.269 | 0.0246 | 0.0946 | 3.80 | 4.14 |
| 21 | 107 | 0.644 | 0.0546 | 0.301 | 0.0210 | 0.0957 | 3.82 | 4.25 |
| 22 | 93.0 | 0.605 | 0.0482 | 0.347 | 0.0180 | 0.0855 | 3.98 | 4.24 |
| 23 | 93.0 | 0.628 | 0.0458 | 0.326 | 0.0169 | 0.0856 | 4.18 | 4.27 |
| 24 | 104 | 0.571 | 0.0362 | 0.393 | 0.0169 | 0.0925 | 4.21 | 4.37 |
| 25 | 128 | 0.584 | 0.0383 | 0.378 | 0.0204 | 0.101 | 4.28 | 4.60 |
| 26 | 162 | 0.604 | 0.0341 | 0.362 | 0.0237 | 0.116 | 4.05 | 4.82 |
| 27 | 122 | 0.408 | 0.0148 | 0.577 | 0.0364 | 0.120 | 2.97 | 4.62 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
