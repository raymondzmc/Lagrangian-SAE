# Digest: il17-band-rcorr-fresh-b1-lr0.0001-K896-s42

## a. Header

- run: il17-band-rcorr-fresh-b1-lr0.0001-K896-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 50500323af
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.calibration_batches: 64 -> 250
  - trainable.calibration_contexts: (absent) -> 500
  - trainable.loss: (absent) -> kl
  - trainable.mask.initial_active: (absent) -> 896.0
  - trainable.mask.k: [32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, ... -> (absent)
  - ... and 5 more keys

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- 10% to 20% above this model's top-k + trained correction (Qwen3-0.6B: 12% to 17%) and above the method

## c. Health flags

- reached the count: no (active_count 1795 against K 896.0, +100.3%)
- NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.80% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.654 against train_kl_window_mean 0.700 over the last 10% of steps (-6.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.873 | 0.712 [+22.6%] | - | 0.630 [+38.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.889 | 0.643 [+38.1%] | - | 0.618 [+43.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.652 | 0.643 [+1.3%] | - | 0.620 [+5.2%] |
| active_count, final step (neurons per token; nearer K is better) | 1795 | 896.0 | - | 873.0 |
| trained numbers (count) | 234938368 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1400: spike: one training batch at 3.18 nats against a mean of 1.01 before it
- step 1550: spike: one training batch at 2.50 nats against a mean of 0.900 before it
- step 2150: spike: one training batch at 3.15 nats against a mean of 0.840 before it
- step 2400: re-mixing matrix at 90% of its final change
- step 2500: output_share_from_bypass at 90% of its final value
- step 2750: bypass matrix at 90% of its final norm
- step 4800: best validation_kl on the probe batch: 0.644 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.394 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000127)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 7.11 | - | 866 | 0.158 | 0 | 0 |
| 10 | 6.10 | 6.34 | 942 | 0.164 | 0.245 | 0.00258 |
| 20 | 5.62 | 5.79 | 1080 | 0.175 | 0.564 | 0.00549 |
| 40 | 5.34 | 5.26 | 994 | 0.164 | 1.25 | 0.0123 |
| 60 | 5.30 | 5.01 | 1120 | 0.165 | 1.83 | 0.0162 |
| 120 | 2.76 | 2.75 | 2020 | 0.202 | 3.47 | 0.0209 |
| 220 | 1.60 | 1.61 | 2010 | 0.209 | 6.81 | 0.0237 |
| 420 | 1.16 | 1.30 | 1840 | 0.224 | 10.6 | 0.0266 |
| 800 | 1.08 | 1.12 | 2080 | 0.222 | 15.8 | 0.0307 |
| 1450 | 0.871 | 0.935 | 2070 | 0.230 | 21.9 | 0.0361 |
| 2700 | 0.766 | 0.774 | 2030 | 0.236 | 27.8 | 0.0428 |
| 5000 | 0.652 | 0.697 | 1790 | 0.244 | 29.9 | 0.0470 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 30.0 | 0.503 | 0.240 | 0.257 | 0.0970 | 1.57 | 1.62 |
| 1 | 41.0 | 0.399 | 0.239 | 0.362 | 0.0654 | 3.22 | 2.47 |
| 2 | 46.0 | 0.506 | 0.280 | 0.214 | 0.0801 | 4.28 | 3.30 |
| 3 | 49.9 | 0.482 | 0.217 | 0.301 | 0.0798 | 4.54 | 3.53 |
| 4 | 58.5 | 0.616 | 0.215 | 0.168 | 0.0712 | 4.84 | 3.40 |
| 5 | 79.1 | 0.665 | 0.202 | 0.133 | 0.0660 | 4.77 | 3.29 |
| 6 | 92.5 | 0.693 | 0.192 | 0.115 | 0.0662 | 5.17 | 3.36 |
| 7 | 82.2 | 0.666 | 0.198 | 0.136 | 0.0522 | 4.73 | 3.42 |
| 8 | 90.8 | 0.693 | 0.183 | 0.124 | 0.0473 | 4.48 | 3.48 |
| 9 | 98.8 | 0.662 | 0.165 | 0.173 | 0.0506 | 4.67 | 3.68 |
| 10 | 107 | 0.609 | 0.128 | 0.262 | 0.0508 | 4.90 | 3.87 |
| 11 | 106 | 0.685 | 0.148 | 0.167 | 0.0441 | 4.94 | 3.98 |
| 12 | 103 | 0.709 | 0.148 | 0.143 | 0.0349 | 4.88 | 4.13 |
| 13 | 99.7 | 0.718 | 0.143 | 0.139 | 0.0311 | 5.15 | 4.32 |
| 14 | 99.3 | 0.735 | 0.137 | 0.129 | 0.0317 | 5.37 | 4.56 |
| 15 | 92.5 | 0.691 | 0.130 | 0.179 | 0.0327 | 5.68 | 5.09 |
| 16 | 97.2 | 0.757 | 0.0860 | 0.157 | 0.0864 | 6.92 | 5.47 |
| 17 | 81.0 | 0.735 | 0.0668 | 0.198 | 0.0418 | 7.25 | 5.65 |
| 18 | 67.9 | 0.702 | 0.0695 | 0.228 | 0.0502 | 7.34 | 6.37 |
| 19 | 53.8 | 0.688 | 0.0584 | 0.253 | 0.0688 | 7.46 | 7.06 |
| 20 | 42.5 | 0.605 | 0.0531 | 0.342 | 0.0439 | 7.54 | 8.15 |
| 21 | 34.9 | 0.592 | 0.0450 | 0.363 | 0.0419 | 7.57 | 8.57 |
| 22 | 28.1 | 0.536 | 0.0388 | 0.425 | 0.0366 | 6.99 | 8.79 |
| 23 | 25.0 | 0.517 | 0.0394 | 0.444 | 0.0272 | 7.48 | 8.99 |
| 24 | 21.7 | 0.392 | 0.0299 | 0.578 | 0.0329 | 6.56 | 9.34 |
| 25 | 21.8 | 0.378 | 0.0280 | 0.594 | 0.0396 | 6.04 | 9.69 |
| 26 | 20.3 | 0.260 | 0.0189 | 0.721 | 0.0597 | 4.97 | 9.55 |
| 27 | 23.9 | 0.123 | 0.00830 | 0.869 | 0.160 | 3.27 | 9.01 |

## h. Anomalies

- layers keeping over three times the uniform count (32.0): [9, 10, 11, 12, 13, 14, 16]
- the mask needs a scale of 1.29 on its selection numbers to keep exactly K
