# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s1

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s1
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- git commit: f81c4cacd1
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 (data order 1) in place of 42, otherwise the method with the correction at 1e-4 on Qwen3-1.7B at 64 a layer, as run on seed 42
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - optim.matrix_optimizer: (absent) -> adam
  - run.seed: 42 -> 1
  - trainable.loss: (absent) -> kl

## b. Hypothesis and predictions

**Hypothesis**

On seed 42 the method with the correction at 1e-4 probed above top-k at every probe size (k = 5: 0.7506 against 0.7433)
and well above the 3e-5 method (0.7303). If the probing deficit at 64 a layer goes with the slower correction, the same
holds on seeds 0 and 1.

**Predictions**

- test KL above the 3e-5 method's on this seed and below top-k's (seed 42: 0.4918 against 0.4726 and 0.5475)
- sparse probing at k = 5 above top-k's on this seed (probing.json of `il17-topk-rcorr-fresh-b1-lr0.0001-ck-K1792-s1`)
  and above the 3e-5 method's

## c. Health flags

- reached the count: no (active_count 1699 against K 1792, -5.2%)
- NaN or spike: yes (0 non-finite values, 24 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -5.83% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.519 against train_kl_window_mean 0.518 over the last 10% of steps (+0.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.506 | 0.569 [-11.1%] | - | 0.462 [+9.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.505 | 0.551 [-8.2%] | - | 0.449 [+12.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.509 | 0.551 [-7.6%] | - | 0.456 [+11.7%] |
| active_count, final step (neurons per token; nearer K is better) | 1699 | 1792 | - | 1738 |
| trained numbers (count) | 235110400 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 800: selection numbers at 90% of their final movement
- step 1200: spike: one training batch at 2.57 nats against a mean of 0.707 before it
- step 1600: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 2550: spike: one training batch at 2.53 nats against a mean of 0.649 before it
- step 3950: spike: one training batch at 2.40 nats against a mean of 0.566 before it
- step 4850: best validation_kl on the probe batch: 0.503 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.297 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000128)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1550 | - | 0 | 0.706 | 0 | 0 |
| 10 | 2.76 | 3.75 | 2410 | 0.703 | 0.000772 | 0.636 | 0.267 | 0.00167 |
| 20 | 1.26 | 1.93 | 3060 | 1.61 | 0.00223 | 0.545 | 0.664 | 0.00322 |
| 40 | 0.821 | 0.944 | 3430 | 3.73 | 0.00842 | 0.496 | 1.33 | 0.00543 |
| 60 | 0.687 | 0.752 | 3430 | 5.76 | 0.0302 | 0.495 | 1.89 | 0.00611 |
| 120 | 0.653 | 0.673 | 2470 | 9.28 | 0.193 | 0.604 | 4.04 | 0.00855 |
| 220 | 0.750 | 0.786 | 1720 | 10.4 | 0.442 | 0.614 | 7.12 | 0.0121 |
| 420 | 0.696 | 0.705 | 1630 | 9.40 | 0.539 | 0.605 | 11.2 | 0.0150 |
| 800 | 0.713 | 0.730 | 1730 | 7.22 | 0.631 | 0.619 | 17.0 | 0.0185 |
| 1450 | 0.663 | 0.722 | 1690 | 3.67 | 0.712 | 0.617 | 24.1 | 0.0226 |
| 2700 | 0.589 | 0.602 | 1730 | 0 | 0.707 | 0.608 | 30.2 | 0.0257 |
| 5000 | 0.509 | 0.513 | 1700 | 0 | 0.683 | 0.586 | 31.6 | 0.0261 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 30.6 | 0.487 | 0.300 | 0.213 | 0.0894 | 0.370 | 3.61 | 3.27 |
| 1 | 36.9 | 0.455 | 0.256 | 0.289 | 0.0733 | 0.546 | 5.16 | 4.21 |
| 2 | 39.5 | 0.703 | 0.181 | 0.116 | 0.0793 | 0.686 | 5.83 | 4.52 |
| 3 | 37.8 | 0.521 | 0.218 | 0.260 | 0.0781 | 0.691 | 5.64 | 4.54 |
| 4 | 42.9 | 0.633 | 0.216 | 0.150 | 0.0746 | 0.729 | 5.90 | 4.47 |
| 5 | 53.3 | 0.672 | 0.207 | 0.121 | 0.0701 | 0.751 | 5.64 | 4.41 |
| 6 | 60.5 | 0.696 | 0.196 | 0.108 | 0.0709 | 0.774 | 5.90 | 4.46 |
| 7 | 49.4 | 0.689 | 0.191 | 0.119 | 0.0513 | 0.749 | 5.72 | 4.51 |
| 8 | 49.9 | 0.699 | 0.184 | 0.117 | 0.0519 | 0.763 | 5.81 | 4.54 |
| 9 | 42.7 | 0.674 | 0.157 | 0.169 | 0.0543 | 0.663 | 5.76 | 4.67 |
| 10 | 41.8 | 0.595 | 0.128 | 0.277 | 0.0523 | 0.588 | 5.56 | 4.79 |
| 11 | 39.2 | 0.688 | 0.144 | 0.168 | 0.0484 | 0.621 | 5.55 | 4.91 |
| 12 | 37.4 | 0.703 | 0.148 | 0.148 | 0.0409 | 0.628 | 5.62 | 5.01 |
| 13 | 38.2 | 0.706 | 0.145 | 0.149 | 0.0362 | 0.664 | 5.76 | 5.12 |
| 14 | 44.1 | 0.731 | 0.130 | 0.139 | 0.0348 | 0.651 | 5.94 | 5.22 |
| 15 | 44.9 | 0.696 | 0.118 | 0.186 | 0.0354 | 0.602 | 5.84 | 5.54 |
| 16 | 70.7 | 0.780 | 0.0707 | 0.149 | 0.0590 | 0.417 | 6.19 | 5.76 |
| 17 | 54.9 | 0.741 | 0.0569 | 0.202 | 0.0337 | 0.578 | 6.44 | 5.82 |
| 18 | 60.9 | 0.752 | 0.0496 | 0.199 | 0.0322 | 0.560 | 6.42 | 6.09 |
| 19 | 63.4 | 0.768 | 0.0346 | 0.198 | 0.0374 | 0.436 | 6.32 | 6.19 |
| 20 | 67.3 | 0.716 | 0.0264 | 0.257 | 0.0287 | 0.570 | 6.56 | 6.58 |
| 21 | 72.3 | 0.721 | 0.0208 | 0.258 | 0.0238 | 0.661 | 6.71 | 6.72 |
| 22 | 87.2 | 0.688 | 0.0172 | 0.295 | 0.0163 | 0.896 | 6.77 | 6.81 |
| 23 | 103 | 0.690 | 0.0160 | 0.294 | 0.0109 | 1.08 | 6.93 | 6.80 |
| 24 | 110 | 0.606 | 0.0115 | 0.383 | 0.0131 | 1.12 | 6.73 | 6.81 |
| 25 | 123 | 0.600 | 0.0105 | 0.390 | 0.0153 | 1.07 | 6.80 | 6.87 |
| 26 | 112 | 0.447 | 0.00878 | 0.544 | 0.0361 | 0.881 | 6.34 | 6.88 |
| 27 | 85.3 | 0.415 | 0.00394 | 0.581 | 0.106 | 0.387 | 4.87 | 6.79 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
