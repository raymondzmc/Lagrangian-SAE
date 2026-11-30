# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K7168-s1

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K7168-s1
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K7168-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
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

- reached the count: no (active_count 7057 against K 7168, -1.6%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.78% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.253 against train_kl_window_mean 0.262 over the last 10% of steps (-3.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.259 | 0.297 [-12.8%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.256 | 0.299 [-14.4%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.246 | 0.299 [-17.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7057 | 7168 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 30: spike: one training batch at 2.22 nats against a mean of 0.776 before it
- step 90: spike: one training batch at 1.57 nats against a mean of 0.412 before it
- step 650: selection numbers at 90% of their final movement
- step 1850: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: spike: one training batch at 0.812 nats against a mean of 0.259 before it
- step 5000: best validation_kl on the probe batch: 0.246 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0247) from here on
- step 5000: kept set never stops changing (final rate 0.221 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.30 | - | 6930 | - | 0 | 0.764 | 0 | 0 |
| 10 | 0.840 | 1.32 | 7610 | 0.185 | 0.000858 | 0.761 | 0.0859 | 0.000478 |
| 20 | 0.672 | 0.776 | 8360 | 0.387 | 0.00231 | 0.739 | 0.231 | 0.00116 |
| 40 | 0.477 | 0.584 | 8450 | 0.884 | 0.00586 | 0.736 | 0.505 | 0.00205 |
| 60 | 0.422 | 0.463 | 8840 | 1.35 | 0.0105 | 0.718 | 0.750 | 0.00278 |
| 120 | 0.366 | 0.447 | 8250 | 2.53 | 0.0604 | 0.734 | 1.76 | 0.00476 |
| 220 | 0.377 | 0.393 | 6910 | 2.96 | 0.181 | 0.726 | 2.67 | 0.00610 |
| 420 | 0.357 | 0.344 | 6780 | 2.17 | 0.218 | 0.716 | 3.90 | 0.00726 |
| 800 | 0.317 | 0.333 | 6870 | 0.699 | 0.234 | 0.711 | 5.65 | 0.00847 |
| 1450 | 0.299 | 0.312 | 7080 | 0.287 | 0.235 | 0.704 | 7.71 | 0.00978 |
| 2700 | 0.285 | 0.289 | 7150 | 0.0887 | 0.258 | 0.689 | 9.74 | 0.0111 |
| 5000 | 0.246 | 0.260 | 7060 | 0.0247 | 0.256 | 0.676 | 10.3 | 0.0115 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 219 | 0.637 | 0.116 | 0.248 | 0.0337 | 0.119 | 0.937 | 0.799 |
| 1 | 243 | 0.501 | 0.114 | 0.385 | 0.0235 | 0.162 | 1.16 | 1.04 |
| 2 | 233 | 0.620 | 0.145 | 0.235 | 0.0333 | 0.183 | 1.93 | 1.62 |
| 3 | 232 | 0.544 | 0.108 | 0.347 | 0.0392 | 0.207 | 1.86 | 1.68 |
| 4 | 219 | 0.661 | 0.120 | 0.218 | 0.0389 | 0.212 | 1.92 | 1.66 |
| 5 | 224 | 0.721 | 0.114 | 0.165 | 0.0412 | 0.171 | 1.86 | 1.64 |
| 6 | 225 | 0.747 | 0.112 | 0.141 | 0.0401 | 0.195 | 1.95 | 1.68 |
| 7 | 175 | 0.730 | 0.111 | 0.159 | 0.0375 | 0.222 | 1.95 | 1.71 |
| 8 | 180 | 0.744 | 0.108 | 0.148 | 0.0299 | 0.239 | 2.01 | 1.73 |
| 9 | 190 | 0.708 | 0.0915 | 0.201 | 0.0283 | 0.212 | 1.96 | 1.76 |
| 10 | 226 | 0.634 | 0.0677 | 0.298 | 0.0242 | 0.196 | 1.96 | 1.77 |
| 11 | 223 | 0.749 | 0.0737 | 0.177 | 0.0221 | 0.190 | 1.90 | 1.77 |
| 12 | 225 | 0.773 | 0.0758 | 0.151 | 0.0208 | 0.196 | 1.90 | 1.80 |
| 13 | 227 | 0.778 | 0.0730 | 0.149 | 0.0154 | 0.218 | 1.92 | 1.82 |
| 14 | 245 | 0.804 | 0.0632 | 0.132 | 0.0137 | 0.214 | 1.91 | 1.80 |
| 15 | 255 | 0.766 | 0.0589 | 0.176 | 0.0140 | 0.198 | 1.93 | 1.89 |
| 16 | 348 | 0.834 | 0.0338 | 0.133 | 0.0152 | 0.158 | 2.02 | 1.94 |
| 17 | 266 | 0.769 | 0.0266 | 0.204 | 0.0102 | 0.197 | 2.09 | 1.91 |
| 18 | 279 | 0.781 | 0.0222 | 0.197 | 0.00974 | 0.205 | 2.08 | 1.93 |
| 19 | 305 | 0.790 | 0.0144 | 0.195 | 0.00919 | 0.185 | 2.07 | 1.96 |
| 20 | 276 | 0.733 | 0.0113 | 0.256 | 0.00696 | 0.245 | 2.14 | 2.06 |
| 21 | 280 | 0.730 | 0.00860 | 0.262 | 0.00473 | 0.322 | 2.18 | 2.08 |
| 22 | 277 | 0.688 | 0.00699 | 0.305 | 0.00296 | 0.458 | 2.18 | 2.10 |
| 23 | 273 | 0.697 | 0.00649 | 0.296 | 0.00240 | 0.573 | 2.23 | 2.09 |
| 24 | 288 | 0.617 | 0.00453 | 0.379 | 0.00306 | 0.531 | 2.17 | 2.08 |
| 25 | 318 | 0.632 | 0.00382 | 0.364 | 0.00334 | 0.456 | 2.11 | 2.10 |
| 26 | 333 | 0.522 | 0.00296 | 0.475 | 0.00559 | 0.354 | 1.96 | 2.07 |
| 27 | 273 | 0.420 | 0.000923 | 0.579 | 0.00791 | 0.346 | 1.42 | 1.97 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
