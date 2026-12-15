# Digest: il17-band-rcorr-fresh-b1-lr3e-05-K3584-s42

## a. Header

- run: il17-band-rcorr-fresh-b1-lr3e-05-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: 50500323af
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.calibration_batches: 64 -> 250
  - trainable.calibration_contexts: (absent) -> 500
  - trainable.loss: (absent) -> kl
  - trainable.mask.initial_active: (absent) -> 3584.0
  - trainable.mask.k: [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 1... -> (absent)
  - ... and 5 more keys

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- 10% to 20% above this model's top-k + trained correction (Qwen3-0.6B: 12% to 17%) and above the method

## c. Health flags

- reached the count: no (active_count 4324 against K 3584, +20.7%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.96% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.450 against train_kl_window_mean 0.481 over the last 10% of steps (-6.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.507 | 0.405 [+25.3%] | - | 0.349 [+45.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.489 | 0.380 [+28.6%] | - | 0.314 [+55.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.453 | 0.380 [+19.2%] | - | 0.311 [+45.5%] |
| active_count, final step (neurons per token; nearer K is better) | 4324 | 3584 | - | 3537 |
| trained numbers (count) | 234938368 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2500: re-mixing matrix at 90% of its final change
- step 2600: output_share_from_bypass at 90% of its final value
- step 2850: bypass matrix at 90% of its final norm
- step 3650: correction_update_to_weight_ratio under 1e-4 from here on
- step 4450: best validation_kl on the probe batch: 0.440 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.348 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.36 | - | 2410 | 0.221 | 0 | 0 |
| 10 | 5.84 | 5.76 | 2770 | 0.232 | 0.0943 | 0.00102 |
| 20 | 5.22 | 5.18 | 3830 | 0.243 | 0.244 | 0.00231 |
| 40 | 3.99 | 4.00 | 4480 | 0.265 | 0.574 | 0.00450 |
| 60 | 2.58 | 2.58 | 4590 | 0.274 | 0.954 | 0.00641 |
| 120 | 0.995 | 1.04 | 4740 | 0.287 | 1.88 | 0.00927 |
| 220 | 0.811 | 0.862 | 4920 | 0.289 | 2.73 | 0.0103 |
| 420 | 0.682 | 0.719 | 4790 | 0.295 | 4.04 | 0.0122 |
| 800 | 0.596 | 0.630 | 4700 | 0.297 | 5.83 | 0.0144 |
| 1450 | 0.531 | 0.576 | 4670 | 0.300 | 8.14 | 0.0174 |
| 2700 | 0.486 | 0.504 | 4570 | 0.301 | 10.5 | 0.0208 |
| 5000 | 0.453 | 0.478 | 4320 | 0.299 | 11.4 | 0.0227 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 119 | 0.596 | 0.154 | 0.249 | 0.0539 | 1.12 | 1.08 |
| 1 | 136 | 0.465 | 0.137 | 0.398 | 0.0405 | 1.50 | 1.28 |
| 2 | 137 | 0.601 | 0.144 | 0.256 | 0.0460 | 1.68 | 1.32 |
| 3 | 146 | 0.522 | 0.122 | 0.356 | 0.0480 | 1.69 | 1.46 |
| 4 | 160 | 0.650 | 0.139 | 0.211 | 0.0483 | 1.70 | 1.44 |
| 5 | 200 | 0.715 | 0.125 | 0.160 | 0.0495 | 1.60 | 1.45 |
| 6 | 213 | 0.745 | 0.118 | 0.137 | 0.0458 | 1.86 | 1.50 |
| 7 | 197 | 0.715 | 0.123 | 0.162 | 0.0381 | 1.83 | 1.56 |
| 8 | 215 | 0.740 | 0.114 | 0.146 | 0.0311 | 1.90 | 1.60 |
| 9 | 219 | 0.692 | 0.105 | 0.203 | 0.0334 | 1.91 | 1.70 |
| 10 | 222 | 0.610 | 0.0823 | 0.307 | 0.0315 | 1.96 | 1.77 |
| 11 | 203 | 0.701 | 0.0954 | 0.203 | 0.0272 | 1.89 | 1.80 |
| 12 | 185 | 0.724 | 0.101 | 0.174 | 0.0239 | 1.99 | 1.88 |
| 13 | 174 | 0.728 | 0.0984 | 0.174 | 0.0201 | 2.01 | 1.95 |
| 14 | 169 | 0.753 | 0.0910 | 0.156 | 0.0189 | 2.14 | 2.02 |
| 15 | 158 | 0.702 | 0.0876 | 0.210 | 0.0219 | 2.14 | 2.19 |
| 16 | 169 | 0.779 | 0.0554 | 0.166 | 0.0628 | 2.52 | 2.30 |
| 17 | 150 | 0.718 | 0.0425 | 0.240 | 0.0228 | 2.73 | 2.37 |
| 18 | 142 | 0.706 | 0.0411 | 0.252 | 0.0234 | 2.66 | 2.60 |
| 19 | 132 | 0.708 | 0.0305 | 0.262 | 0.0303 | 2.72 | 2.79 |
| 20 | 124 | 0.634 | 0.0251 | 0.341 | 0.0206 | 2.75 | 3.19 |
| 21 | 119 | 0.624 | 0.0205 | 0.355 | 0.0186 | 2.76 | 3.33 |
| 22 | 114 | 0.576 | 0.0170 | 0.407 | 0.0146 | 2.60 | 3.39 |
| 23 | 108 | 0.574 | 0.0164 | 0.410 | 0.0115 | 2.75 | 3.45 |
| 24 | 99.5 | 0.470 | 0.0120 | 0.518 | 0.0138 | 2.53 | 3.55 |
| 25 | 99.6 | 0.469 | 0.0107 | 0.520 | 0.0169 | 2.39 | 3.67 |
| 26 | 96.7 | 0.344 | 0.00778 | 0.648 | 0.0316 | 2.06 | 3.65 |
| 27 | 121 | 0.166 | 0.00287 | 0.831 | 0.108 | 1.34 | 3.45 |

## h. Anomalies

- the mask needs a scale of 1.07 on its selection numbers to keep exactly K
