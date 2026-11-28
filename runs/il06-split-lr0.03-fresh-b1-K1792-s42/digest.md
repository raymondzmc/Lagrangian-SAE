# Digest: il06-split-lr0.03-fresh-b1-K1792-s42

## a. Header

- run: il06-split-lr0.03-fresh-b1-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 360197d4ec
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_scaled; correction recon_skip
- change from the parent: each layer keeps the top of its magnitude ranking, the number it keeps moved by one trained shift a layer (rate 0.03); the joint arm's multiplier holds the total at K; the count is the same at every token (candidate D2)
- config diff from the parent:
  - objective.terms: [] -> [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ...
  - optim.lr: 0.0001 -> 0.03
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
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.18% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.417 against train_kl_window_mean 0.421 over the last 10% of steps (-0.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.424 | 0.430 [-1.5%] | - | 0.381 [+11.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.414 | 0.422 [-2.0%] | - | 0.375 [+10.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.414 | 0.422 [-2.0%] | - | 0.379 [+9.2%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1786 |
| trained numbers (count) | 58748956 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 430: selection numbers at 90% of their final movement
- step 850: spike: one training batch at 1.80 nats against a mean of 0.601 before it
- step 1100: spike: one training batch at 1.45 nats against a mean of 0.603 before it
- step 1600: spike: one training batch at 1.71 nats against a mean of 0.559 before it
- step 1950: output_share_from_bypass at 90% of its final value
- step 2350: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 4950: best validation_kl on the probe batch: 0.408 nats
- step 5000: multiplier within 1% of its final value (0.170) from here on
- step 5000: kept set never stops changing (final rate 0.241 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000102)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | - | 0 | 1.00 | 0 | 0 |
| 10 | 2.36 | 2.23 | 1790 | 0.0429 | 0.0137 | 1.00 | 0.168 | 0.00379 |
| 20 | 1.70 | 1.66 | 1790 | 0.174 | 0.0459 | 0.999 | 0.418 | 0.00864 |
| 40 | 1.03 | 1.01 | 1790 | 0.494 | 0.0758 | 0.988 | 0.868 | 0.0155 |
| 60 | 0.867 | 0.873 | 1790 | 0.384 | 0.161 | 0.953 | 1.23 | 0.0182 |
| 120 | 0.732 | 0.742 | 1790 | 0.409 | 0.295 | 0.791 | 2.54 | 0.0236 |
| 220 | 0.672 | 0.678 | 1790 | 0.395 | 0.324 | 0.640 | 4.26 | 0.0290 |
| 420 | 0.611 | 0.615 | 1790 | 0.347 | 0.356 | 0.554 | 6.41 | 0.0351 |
| 800 | 0.574 | 0.601 | 1790 | 0.297 | 0.359 | 0.536 | 9.45 | 0.0436 |
| 1450 | 0.537 | 0.574 | 1790 | 0.241 | 0.383 | 0.532 | 13.3 | 0.0532 |
| 2700 | 0.468 | 0.494 | 1790 | 0.202 | 0.386 | 0.523 | 16.6 | 0.0613 |
| 5000 | 0.414 | 0.428 | 1790 | 0.170 | 0.399 | 0.510 | 17.7 | 0.0645 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 33.0 | 0.424 | 0.381 | 0.194 | 0.121 | 0.239 | 2.80 | 2.34 |
| 1 | 18.0 | 0.395 | 0.336 | 0.269 | 0.220 | 0.550 | 2.97 | 2.40 |
| 2 | 21.0 | 0.425 | 0.328 | 0.247 | 0.0952 | 0.519 | 3.01 | 2.52 |
| 3 | 19.0 | 0.506 | 0.275 | 0.219 | 0.0869 | 0.593 | 3.22 | 2.63 |
| 4 | 22.0 | 0.579 | 0.266 | 0.156 | 0.0780 | 0.558 | 3.26 | 2.65 |
| 5 | 28.0 | 0.572 | 0.270 | 0.158 | 0.0659 | 0.431 | 3.25 | 2.60 |
| 6 | 30.0 | 0.628 | 0.262 | 0.111 | 0.0632 | 0.421 | 3.40 | 2.67 |
| 7 | 26.0 | 0.612 | 0.249 | 0.139 | 0.0474 | 0.521 | 3.34 | 2.70 |
| 8 | 28.0 | 0.610 | 0.249 | 0.141 | 0.0398 | 0.449 | 3.37 | 2.71 |
| 9 | 28.0 | 0.592 | 0.231 | 0.177 | 0.0395 | 0.435 | 3.19 | 2.75 |
| 10 | 34.0 | 0.533 | 0.212 | 0.255 | 0.0382 | 0.301 | 3.14 | 2.84 |
| 11 | 29.0 | 0.583 | 0.232 | 0.185 | 0.0359 | 0.330 | 3.14 | 2.89 |
| 12 | 27.0 | 0.575 | 0.229 | 0.196 | 0.0308 | 0.330 | 3.13 | 2.93 |
| 13 | 26.0 | 0.583 | 0.229 | 0.188 | 0.0271 | 0.363 | 3.15 | 3.03 |
| 14 | 33.0 | 0.604 | 0.213 | 0.183 | 0.0288 | 0.272 | 3.21 | 3.08 |
| 15 | 40.0 | 0.581 | 0.188 | 0.231 | 0.0331 | 0.204 | 3.23 | 3.18 |
| 16 | 88.0 | 0.693 | 0.134 | 0.173 | 0.0368 | 0.133 | 3.38 | 3.33 |
| 17 | 65.0 | 0.694 | 0.115 | 0.191 | 0.0281 | 0.00392 | 3.57 | 3.38 |
| 18 | 87.0 | 0.707 | 0.104 | 0.189 | 0.0266 | 0.170 | 3.58 | 3.48 |
| 19 | 122 | 0.713 | 0.0790 | 0.208 | 0.0290 | 0.355 | 3.50 | 3.60 |
| 20 | 117 | 0.681 | 0.0649 | 0.254 | 0.0228 | 0.384 | 3.54 | 3.65 |
| 21 | 117 | 0.662 | 0.0467 | 0.291 | 0.0203 | 0.418 | 3.51 | 3.70 |
| 22 | 98.0 | 0.622 | 0.0417 | 0.336 | 0.0169 | 0.330 | 3.62 | 3.69 |
| 23 | 94.0 | 0.641 | 0.0393 | 0.319 | 0.0167 | 0.316 | 3.76 | 3.69 |
| 24 | 113 | 0.590 | 0.0304 | 0.380 | 0.0154 | 0.447 | 3.78 | 3.73 |
| 25 | 135 | 0.608 | 0.0317 | 0.360 | 0.0183 | 0.611 | 3.85 | 3.86 |
| 26 | 177 | 0.620 | 0.0277 | 0.352 | 0.0228 | 0.760 | 3.65 | 3.96 |
| 27 | 137 | 0.432 | 0.0121 | 0.556 | 0.0313 | 0.736 | 2.71 | 3.81 |

## h. Anomalies

- layer 1 alone costs 0.220 nats, 6.67 times the median layer
