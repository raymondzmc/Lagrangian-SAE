# Digest: il06-cutoff-rcorr-fresh-b1-lr0.0003-K3584-s42

## a. Header

- run: il06-cutoff-rcorr-fresh-b1-lr0.0003-K3584-s42
- parent: il06-joint-cut-frozen-fresh-b1-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 128 neurons a layer on average (K = 3,584) in place of 64; the correction's rate is 0.0003 in place of 1e-4
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 3584.0
  - optim.lr: 0.0001 -> 0.0003
  - trainable.mask.initial_active: 1792.0 -> 3584.0

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline: an untrained magnitude cut-off per layer, calibrated so each layer keeps 128 neurons a token on average, with the trained correction. It is the kept form with its thresholds left at 1 and no multiplier, so the count varies from token to token and nothing about the selection is trained. Round 3 found that most of the lead over top-k comes from the count being free to vary (one trained threshold a layer: 0.3906 at 64 a layer against top-k's 0.4304 and the kept form's 0.3581).

**Predictions**

- between top-k with the correction (0.3339) and the kept form (0.2898 at kernel width 0.2)
- 1e-4 is the best of the three rates, as for the other two arms (this run is worse than the run at 1e-4)
- the scale for exactly K stays within 2% of 1 (the count is where calibration put it)
- still improving at the end (under-trained), as every run on this model

## c. Health flags

- reached the count: no (active_count 6018 against K 3584, +67.9%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -5.29% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.334 against train_kl_window_mean 0.337 over the last 10% of steps (-0.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.388 | 0.334 [+16.2%] | - | 0.290 [+33.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.366 | 0.318 [+14.9%] | - | 0.274 [+33.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.327 | 0.318 [+2.8%] | - | 0.277 [+18.0%] |
| active_count, final step (neurons per token; nearer K is better) | 6018 | 3584 | - | 3541 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 390: spike: one training batch at 1.52 nats against a mean of 0.647 before it
- step 850: spike: one training batch at 1.47 nats against a mean of 0.624 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 1950: bypass matrix at 90% of its final norm
- step 2000: re-mixing matrix at 90% of its final change
- step 2950: spike: one training batch at 1.27 nats against a mean of 0.474 before it
- step 4950: best validation_kl on the probe batch: 0.326 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.175 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000343)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | 0.751 | 0 | 0 |
| 10 | 1.08 | 1.09 | 4500 | 0.706 | 0.393 | 0.00643 |
| 20 | 0.614 | 0.749 | 4560 | 0.717 | 0.896 | 0.0128 |
| 40 | 0.508 | 0.546 | 4780 | 0.699 | 1.88 | 0.0183 |
| 60 | 0.471 | 0.489 | 4830 | 0.694 | 2.95 | 0.0214 |
| 120 | 0.645 | 0.643 | 5390 | 0.644 | 7.93 | 0.0363 |
| 220 | 0.614 | 0.628 | 6000 | 0.584 | 13.5 | 0.0489 |
| 420 | 0.793 | 0.778 | 6850 | 0.515 | 22.8 | 0.0735 |
| 800 | 0.590 | 0.624 | 6580 | 0.536 | 28.9 | 0.0793 |
| 1450 | 0.541 | 0.551 | 6590 | 0.534 | 36.3 | 0.0902 |
| 2700 | 0.483 | 0.481 | 6400 | 0.548 | 44.0 | 0.102 |
| 5000 | 0.327 | 0.335 | 6020 | 0.578 | 45.5 | 0.104 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.343 | 0.525 | 0.132 | 0.184 | 8.08 | 5.89 |
| 1 | 198 | 0.394 | 0.457 | 0.149 | 0.178 | 8.88 | 6.28 |
| 2 | 200 | 0.432 | 0.425 | 0.143 | 0.160 | 9.02 | 6.20 |
| 3 | 191 | 0.504 | 0.365 | 0.132 | 0.128 | 9.02 | 6.46 |
| 4 | 210 | 0.569 | 0.332 | 0.0998 | 0.132 | 8.86 | 6.65 |
| 5 | 212 | 0.555 | 0.342 | 0.103 | 0.114 | 9.05 | 6.62 |
| 6 | 210 | 0.592 | 0.335 | 0.0728 | 0.102 | 9.41 | 6.78 |
| 7 | 185 | 0.586 | 0.321 | 0.0936 | 0.0814 | 9.36 | 6.82 |
| 8 | 188 | 0.585 | 0.319 | 0.0960 | 0.0704 | 9.30 | 6.83 |
| 9 | 185 | 0.578 | 0.300 | 0.122 | 0.0655 | 8.85 | 6.90 |
| 10 | 187 | 0.554 | 0.278 | 0.168 | 0.0673 | 8.69 | 7.01 |
| 11 | 206 | 0.606 | 0.280 | 0.114 | 0.0509 | 8.79 | 7.09 |
| 12 | 226 | 0.608 | 0.268 | 0.124 | 0.0430 | 8.81 | 7.13 |
| 13 | 224 | 0.615 | 0.270 | 0.115 | 0.0385 | 8.88 | 7.24 |
| 14 | 237 | 0.626 | 0.256 | 0.118 | 0.0453 | 8.81 | 7.35 |
| 15 | 224 | 0.604 | 0.233 | 0.163 | 0.0559 | 8.80 | 7.62 |
| 16 | 198 | 0.673 | 0.185 | 0.142 | 0.0593 | 8.40 | 7.91 |
| 17 | 215 | 0.699 | 0.154 | 0.147 | 0.0460 | 8.65 | 8.07 |
| 18 | 208 | 0.705 | 0.141 | 0.154 | 0.0434 | 8.65 | 8.20 |
| 19 | 201 | 0.714 | 0.114 | 0.173 | 0.0445 | 8.23 | 8.45 |
| 20 | 204 | 0.698 | 0.0944 | 0.208 | 0.0337 | 8.07 | 8.52 |
| 21 | 213 | 0.680 | 0.0680 | 0.252 | 0.0304 | 7.96 | 8.50 |
| 22 | 240 | 0.639 | 0.0643 | 0.296 | 0.0219 | 8.11 | 8.37 |
| 23 | 255 | 0.642 | 0.0648 | 0.293 | 0.0193 | 8.32 | 8.35 |
| 24 | 270 | 0.592 | 0.0529 | 0.355 | 0.0189 | 8.34 | 8.52 |
| 25 | 285 | 0.623 | 0.0578 | 0.320 | 0.0189 | 8.37 | 8.84 |
| 26 | 288 | 0.609 | 0.0577 | 0.333 | 0.0486 | 7.86 | 9.10 |
| 27 | 228 | 0.389 | 0.0327 | 0.579 | 0.302 | 6.76 | 8.74 |

## h. Anomalies

- layer 27 alone costs 0.302 nats, 5.40 times the median layer
- the mask needs a scale of 1.44 on its selection numbers to keep exactly K
- layers whose output is more than half bypass: [0]
