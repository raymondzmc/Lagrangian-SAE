# Digest: il06-split-lr0.01-fresh-b1-K1792-s42

## a. Header

- run: il06-split-lr0.01-fresh-b1-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 360197d4ec
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_scaled; correction recon_skip
- change from the parent: each layer keeps the top of its magnitude ranking, the number it keeps moved by one trained shift a layer (rate 0.01); the joint arm's multiplier holds the total at K; the count is the same at every token (candidate D2)
- config diff from the parent:
  - objective.terms: [] -> [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ...
  - optim.lr: 0.0001 -> 0.01
  - trainable.correction_lr: None -> 0.0001
  - trainable.mask.bandwidth: (absent) -> 0.2
  - trainable.mask.kind: topk_layer -> topk_scaled
  - trainable.mask.learn_scale: (absent) -> False
  - trainable.mask.learn_split: (absent) -> True
  - ... and 4 more keys

## b. Hypothesis and predictions

**Hypothesis**

Candidate D2 of Amendment 1: the learned split of K across layers alone. Top-k's ranking, exact counts, 28 trained numbers. Round 1's evidence for the split at 154 a layer (2.3%) was inside the noise; at 30% the split was worth 17.9%. At 64 a layer, seed 42, 40,000 fresh contexts: baseline 0.4304, old joint arm 0.3807 (11.6% lower; 12.3% over three seeds). Noise line for one seed: 4.3%.

**Predictions**

- at step 0 it is the baseline (64 a layer, probe KL equal to the baseline's)
- the split it learns moves neurons from layers 1 to 9 to layers 16 to 21 and 26, as every learned split so far
- D2 carries the old joint arm's lead: within 4.3% of 0.3807. Then a count varying by token and the choice of neurons add nothing
- D2 is nearer the baseline than the joint arm: the lead needs the free count or the choice of neurons
- the training count stays within 2% of K (the multiplier holds a count that answers to the shifts)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.66% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.415 against train_kl_window_mean 0.418 over the last 10% of steps (-0.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.422 | 0.430 [-1.9%] | - | 0.381 [+10.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.413 | 0.422 [-2.2%] | - | 0.375 [+10.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.413 | 0.422 [-2.2%] | - | 0.379 [+9.0%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1786 |
| trained numbers (count) | 58748956 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1150: selection numbers at 90% of their final movement
- step 2050: output_share_from_bypass at 90% of its final value
- step 2350: re-mixing matrix at 90% of its final change
- step 2400: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.26 nats against a mean of 0.462 before it
- step 3450: spike: one training batch at 1.25 nats against a mean of 0.470 before it
- step 3700: spike: one training batch at 1.24 nats against a mean of 0.469 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: best validation_kl on the probe batch: 0.406 nats
- step 5000: multiplier within 1% of its final value (0.165) from here on
- step 5000: kept set never stops changing (final rate 0.237 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | - | 0 | 1.00 | 0 | 0 |
| 10 | 2.39 | 2.22 | 1790 | 0.0192 | 0.00460 | 1.00 | 0.169 | 0.00380 |
| 20 | 1.65 | 1.70 | 1790 | 0.0677 | 0.0164 | 1.00 | 0.421 | 0.00873 |
| 40 | 1.05 | 1.05 | 1790 | 0.259 | 0.0418 | 0.999 | 0.883 | 0.0158 |
| 60 | 0.879 | 0.864 | 1790 | 0.381 | 0.0508 | 0.989 | 1.25 | 0.0186 |
| 120 | 0.754 | 0.737 | 1790 | 0.356 | 0.171 | 0.894 | 2.58 | 0.0241 |
| 220 | 0.679 | 0.680 | 1790 | 0.349 | 0.268 | 0.731 | 4.31 | 0.0296 |
| 420 | 0.628 | 0.608 | 1790 | 0.337 | 0.327 | 0.592 | 6.47 | 0.0354 |
| 800 | 0.554 | 0.585 | 1790 | 0.298 | 0.355 | 0.547 | 9.43 | 0.0433 |
| 1450 | 0.539 | 0.555 | 1790 | 0.238 | 0.366 | 0.534 | 13.0 | 0.0526 |
| 2700 | 0.482 | 0.495 | 1790 | 0.196 | 0.383 | 0.521 | 16.5 | 0.0610 |
| 5000 | 0.413 | 0.420 | 1790 | 0.165 | 0.398 | 0.510 | 17.7 | 0.0643 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 35.0 | 0.463 | 0.329 | 0.207 | 0.103 | 0.222 | 2.22 | 1.85 |
| 1 | 19.0 | 0.409 | 0.314 | 0.277 | 0.0849 | 0.533 | 2.85 | 2.30 |
| 2 | 20.0 | 0.417 | 0.332 | 0.250 | 0.0995 | 0.510 | 3.11 | 2.62 |
| 3 | 20.0 | 0.506 | 0.275 | 0.219 | 0.0908 | 0.580 | 3.24 | 2.69 |
| 4 | 22.0 | 0.579 | 0.267 | 0.154 | 0.0791 | 0.543 | 3.28 | 2.71 |
| 5 | 28.0 | 0.572 | 0.270 | 0.157 | 0.0676 | 0.451 | 3.25 | 2.65 |
| 6 | 31.0 | 0.631 | 0.260 | 0.109 | 0.0623 | 0.415 | 3.43 | 2.69 |
| 7 | 26.0 | 0.615 | 0.248 | 0.137 | 0.0474 | 0.517 | 3.33 | 2.73 |
| 8 | 28.0 | 0.613 | 0.247 | 0.140 | 0.0398 | 0.458 | 3.41 | 2.73 |
| 9 | 29.0 | 0.594 | 0.230 | 0.176 | 0.0384 | 0.418 | 3.22 | 2.77 |
| 10 | 32.0 | 0.535 | 0.213 | 0.252 | 0.0388 | 0.330 | 3.13 | 2.86 |
| 11 | 29.0 | 0.582 | 0.233 | 0.185 | 0.0353 | 0.325 | 3.13 | 2.91 |
| 12 | 28.0 | 0.576 | 0.229 | 0.195 | 0.0308 | 0.318 | 3.13 | 2.95 |
| 13 | 25.0 | 0.580 | 0.232 | 0.188 | 0.0270 | 0.369 | 3.15 | 3.04 |
| 14 | 33.0 | 0.605 | 0.213 | 0.183 | 0.0288 | 0.277 | 3.22 | 3.10 |
| 15 | 38.0 | 0.577 | 0.192 | 0.231 | 0.0344 | 0.213 | 3.25 | 3.21 |
| 16 | 88.0 | 0.695 | 0.134 | 0.171 | 0.0370 | 0.151 | 3.42 | 3.36 |
| 17 | 66.0 | 0.694 | 0.115 | 0.191 | 0.0283 | 0.00577 | 3.60 | 3.41 |
| 18 | 88.0 | 0.706 | 0.105 | 0.189 | 0.0269 | 0.176 | 3.59 | 3.52 |
| 19 | 122 | 0.713 | 0.0792 | 0.208 | 0.0294 | 0.362 | 3.50 | 3.63 |
| 20 | 115 | 0.682 | 0.0652 | 0.253 | 0.0231 | 0.372 | 3.55 | 3.67 |
| 21 | 118 | 0.664 | 0.0468 | 0.290 | 0.0204 | 0.426 | 3.53 | 3.71 |
| 22 | 96.0 | 0.624 | 0.0422 | 0.334 | 0.0172 | 0.309 | 3.62 | 3.70 |
| 23 | 95.0 | 0.644 | 0.0393 | 0.317 | 0.0165 | 0.328 | 3.77 | 3.70 |
| 24 | 110 | 0.592 | 0.0304 | 0.378 | 0.0157 | 0.430 | 3.78 | 3.74 |
| 25 | 135 | 0.611 | 0.0314 | 0.358 | 0.0188 | 0.595 | 3.86 | 3.87 |
| 26 | 179 | 0.622 | 0.0278 | 0.351 | 0.0229 | 0.780 | 3.66 | 3.96 |
| 27 | 137 | 0.433 | 0.0121 | 0.555 | 0.0321 | 0.743 | 2.70 | 3.82 |

## h. Anomalies

- none flagged
