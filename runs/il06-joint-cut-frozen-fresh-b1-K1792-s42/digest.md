# Digest: il06-joint-cut-frozen-fresh-b1-K1792-s42

## a. Header

- run: il06-joint-cut-frozen-fresh-b1-K1792-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
- git commit: 97a6a97c02
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the thresholds are not trained: they stay at the layer's cut-off (every threshold 1), so there is no multiplier; only the correction trains
- config diff from the parent:
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> []
  - optim.lr: 0.005 -> 0.0001
  - trainable.correction_lr: 0.0001 -> None
  - trainable.mask.average_from_step: 4750 -> None
  - trainable.train: both -> correction

## b. Hypothesis and predictions

**Hypothesis**

The remove-one ablation of the thresholds' training. What is left is top-k's ranking with a count that varies by token and layer as the calibration cut-offs set it, and nothing learned about the selection. Round 3: one learned threshold a layer is at 0.3906, the kept form at 0.3581, the baseline at 0.4304.

**Predictions**

- the count drifts from K as the correction trains (round 1's fixed mask drifted 26% over), and is brought to K by a scale at scoring
- between the baseline (0.4304) and one threshold a layer (0.3906): a count that varies by token helps even with nothing learned
- if it is within 4.3% of the kept form (under 0.374), the thresholds' training adds nothing and the method is the cut-off rule alone
- if it is at the baseline or above, the varying count is worth nothing without a learned split

## c. Health flags

- reached the count: no (active_count 2931 against K 1792, +63.6%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.35% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.312 against train_kl_window_mean 0.324 over the last 10% of steps (-3.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.405 | 0.430 [-6.0%] | - | 0.358 [+13.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.400 | 0.422 [-5.3%] | - | 0.341 [+17.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.312 | 0.422 [-26.1%] | - | 0.345 [-9.5%] |
| active_count, final step (neurons per token; nearer K is better) | 2931 | 1792 | - | 1776 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 750: spike: one training batch at 1.43 nats against a mean of 0.533 before it
- step 1100: spike: one training batch at 1.34 nats against a mean of 0.478 before it
- step 2100: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.24 nats against a mean of 0.363 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: best validation_kl on the probe batch: 0.308 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.195 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | 0.673 | 0 | 0 |
| 10 | 2.23 | 2.07 | 2440 | 0.644 | 0.172 | 0.00363 |
| 20 | 1.65 | 1.40 | 2500 | 0.639 | 0.423 | 0.00833 |
| 40 | 0.818 | 0.863 | 2570 | 0.633 | 0.862 | 0.0143 |
| 60 | 0.687 | 0.709 | 2530 | 0.640 | 1.23 | 0.0171 |
| 120 | 0.596 | 0.616 | 2630 | 0.620 | 2.63 | 0.0222 |
| 220 | 0.552 | 0.550 | 2680 | 0.615 | 4.31 | 0.0280 |
| 420 | 0.482 | 0.495 | 2860 | 0.587 | 6.56 | 0.0337 |
| 800 | 0.444 | 0.512 | 3130 | 0.549 | 9.84 | 0.0422 |
| 1450 | 0.424 | 0.435 | 3240 | 0.532 | 13.2 | 0.0506 |
| 2700 | 0.372 | 0.387 | 3170 | 0.538 | 16.0 | 0.0574 |
| 5000 | 0.312 | 0.326 | 2930 | 0.566 | 16.9 | 0.0607 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.2 | 0.497 | 0.296 | 0.207 | 0.0820 | 2.11 | 1.70 |
| 1 | 82.9 | 0.445 | 0.290 | 0.264 | 0.0738 | 2.90 | 2.33 |
| 2 | 81.5 | 0.466 | 0.299 | 0.236 | 0.0741 | 3.24 | 2.60 |
| 3 | 81.7 | 0.545 | 0.250 | 0.205 | 0.0694 | 3.26 | 2.66 |
| 4 | 91.4 | 0.609 | 0.246 | 0.145 | 0.0634 | 3.23 | 2.69 |
| 5 | 91.7 | 0.611 | 0.248 | 0.142 | 0.0596 | 3.20 | 2.63 |
| 6 | 94.7 | 0.661 | 0.237 | 0.101 | 0.0528 | 3.37 | 2.68 |
| 7 | 83.6 | 0.647 | 0.227 | 0.126 | 0.0404 | 3.30 | 2.70 |
| 8 | 82.2 | 0.649 | 0.224 | 0.127 | 0.0349 | 3.34 | 2.68 |
| 9 | 77.1 | 0.636 | 0.206 | 0.158 | 0.0330 | 3.18 | 2.69 |
| 10 | 76.7 | 0.582 | 0.193 | 0.225 | 0.0355 | 3.11 | 2.77 |
| 11 | 78.8 | 0.642 | 0.197 | 0.161 | 0.0307 | 3.21 | 2.79 |
| 12 | 81.2 | 0.638 | 0.192 | 0.170 | 0.0281 | 3.24 | 2.81 |
| 13 | 85.1 | 0.649 | 0.191 | 0.160 | 0.0237 | 3.28 | 2.89 |
| 14 | 90.7 | 0.662 | 0.179 | 0.160 | 0.0250 | 3.28 | 2.94 |
| 15 | 88.6 | 0.625 | 0.166 | 0.210 | 0.0297 | 3.27 | 3.06 |
| 16 | 91.0 | 0.707 | 0.126 | 0.168 | 0.0395 | 3.20 | 3.22 |
| 17 | 95.2 | 0.705 | 0.105 | 0.189 | 0.0272 | 3.44 | 3.26 |
| 18 | 95.1 | 0.709 | 0.0991 | 0.192 | 0.0290 | 3.41 | 3.39 |
| 19 | 91.6 | 0.703 | 0.0796 | 0.217 | 0.0374 | 3.28 | 3.53 |
| 20 | 99.8 | 0.677 | 0.0647 | 0.258 | 0.0268 | 3.23 | 3.54 |
| 21 | 107 | 0.664 | 0.0467 | 0.289 | 0.0221 | 3.17 | 3.54 |
| 22 | 140 | 0.634 | 0.0392 | 0.327 | 0.0124 | 3.22 | 3.45 |
| 23 | 159 | 0.657 | 0.0354 | 0.308 | 0.00918 | 3.31 | 3.38 |
| 24 | 182 | 0.605 | 0.0275 | 0.367 | 0.00805 | 3.31 | 3.39 |
| 25 | 208 | 0.624 | 0.0291 | 0.347 | 0.00820 | 3.34 | 3.47 |
| 26 | 201 | 0.632 | 0.0266 | 0.342 | 0.0156 | 3.14 | 3.56 |
| 27 | 128 | 0.430 | 0.0115 | 0.558 | 0.0303 | 2.34 | 3.49 |

## h. Anomalies

- layers keeping over three times the uniform count (64.0): [25, 26]
- the mask needs a scale of 1.34 on its selection numbers to keep exactly K
