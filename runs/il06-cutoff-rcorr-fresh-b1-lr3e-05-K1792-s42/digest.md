# Digest: il06-cutoff-rcorr-fresh-b1-lr3e-05-K1792-s42

## a. Header

- run: il06-cutoff-rcorr-fresh-b1-lr3e-05-K1792-s42
- parent: il06-joint-cut-frozen-fresh-b1-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the correction's rate is 3e-05 in place of 1e-4
- config diff from the parent:
  - optim.lr: 0.0001 -> 3e-05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline: an untrained magnitude cut-off per layer, calibrated so each layer keeps 64 neurons a token on average, with the trained correction. It is the kept form with its thresholds left at 1 and no multiplier, so the count varies from token to token and nothing about the selection is trained. Round 3 found that most of the lead over top-k comes from the count being free to vary (one trained threshold a layer: 0.3906 at 64 a layer against top-k's 0.4304 and the kept form's 0.3581).

**Predictions**

- between top-k with the correction (0.4304) and the kept form (0.3581 at kernel width 0.2); at 64 a layer about 0.39
- 1e-4 is the best of the three rates, as for the other two arms (this run is worse than the run at 1e-4)
- the scale for exactly K stays within 2% of 1 (the count is where calibration put it)
- still improving at the end (under-trained), as every run on this model

## c. Health flags

- reached the count: no (active_count 2285 against K 1792, +27.5%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.60% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.367 against train_kl_window_mean 0.377 over the last 10% of steps (-2.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.422 | 0.430 [-2.0%] | - | 0.358 [+17.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.403 | 0.422 [-4.7%] | - | 0.341 [+18.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.361 | 0.422 [-14.6%] | - | 0.345 [+4.5%] |
| active_count, final step (neurons per token; nearer K is better) | 2285 | 1792 | - | 1776 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2300: output_share_from_bypass at 90% of its final value
- step 2600: re-mixing matrix at 90% of its final change
- step 2750: bypass matrix at 90% of its final norm
- step 3250: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.361 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.203 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | 0.673 | 0 | 0 |
| 10 | 2.59 | 2.31 | 2170 | 0.673 | 0.0567 | 0.00136 |
| 20 | 2.28 | 1.76 | 2440 | 0.643 | 0.173 | 0.00383 |
| 40 | 1.38 | 1.18 | 2420 | 0.649 | 0.393 | 0.00827 |
| 60 | 0.850 | 0.893 | 2380 | 0.659 | 0.583 | 0.0115 |
| 120 | 0.682 | 0.705 | 2400 | 0.648 | 1.08 | 0.0160 |
| 220 | 0.601 | 0.608 | 2420 | 0.644 | 1.65 | 0.0197 |
| 420 | 0.538 | 0.533 | 2420 | 0.640 | 2.46 | 0.0233 |
| 800 | 0.476 | 0.497 | 2420 | 0.635 | 3.56 | 0.0277 |
| 1450 | 0.441 | 0.450 | 2430 | 0.630 | 4.85 | 0.0328 |
| 2700 | 0.399 | 0.407 | 2390 | 0.627 | 6.21 | 0.0382 |
| 5000 | 0.361 | 0.381 | 2290 | 0.624 | 6.81 | 0.0409 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.2 | 0.589 | 0.159 | 0.252 | 0.0664 | 0.634 | 0.579 |
| 1 | 70.1 | 0.471 | 0.179 | 0.350 | 0.0518 | 0.956 | 0.905 |
| 2 | 66.3 | 0.492 | 0.194 | 0.314 | 0.0600 | 1.11 | 1.06 |
| 3 | 66.8 | 0.561 | 0.158 | 0.281 | 0.0565 | 1.17 | 1.08 |
| 4 | 73.5 | 0.633 | 0.167 | 0.200 | 0.0522 | 1.23 | 1.09 |
| 5 | 72.8 | 0.647 | 0.169 | 0.184 | 0.0497 | 1.19 | 1.08 |
| 6 | 74.3 | 0.706 | 0.162 | 0.131 | 0.0492 | 1.26 | 1.12 |
| 7 | 65.8 | 0.686 | 0.154 | 0.159 | 0.0361 | 1.23 | 1.14 |
| 8 | 62.9 | 0.682 | 0.158 | 0.160 | 0.0310 | 1.27 | 1.15 |
| 9 | 57.0 | 0.649 | 0.148 | 0.202 | 0.0299 | 1.21 | 1.17 |
| 10 | 55.5 | 0.577 | 0.140 | 0.283 | 0.0307 | 1.18 | 1.23 |
| 11 | 50.0 | 0.641 | 0.149 | 0.211 | 0.0279 | 1.19 | 1.24 |
| 12 | 48.2 | 0.629 | 0.149 | 0.222 | 0.0257 | 1.19 | 1.25 |
| 13 | 51.7 | 0.641 | 0.148 | 0.211 | 0.0212 | 1.23 | 1.30 |
| 14 | 55.5 | 0.647 | 0.144 | 0.209 | 0.0217 | 1.26 | 1.33 |
| 15 | 55.3 | 0.605 | 0.135 | 0.260 | 0.0248 | 1.32 | 1.40 |
| 16 | 66.0 | 0.703 | 0.0975 | 0.199 | 0.0363 | 1.37 | 1.50 |
| 17 | 66.9 | 0.686 | 0.0808 | 0.233 | 0.0233 | 1.56 | 1.53 |
| 18 | 67.8 | 0.684 | 0.0788 | 0.237 | 0.0258 | 1.52 | 1.63 |
| 19 | 64.5 | 0.673 | 0.0590 | 0.268 | 0.0344 | 1.47 | 1.69 |
| 20 | 74.9 | 0.638 | 0.0470 | 0.315 | 0.0247 | 1.48 | 1.71 |
| 21 | 83.8 | 0.616 | 0.0337 | 0.350 | 0.0195 | 1.46 | 1.71 |
| 22 | 116 | 0.586 | 0.0277 | 0.386 | 0.0106 | 1.45 | 1.67 |
| 23 | 137 | 0.615 | 0.0250 | 0.360 | 0.00730 | 1.46 | 1.61 |
| 24 | 158 | 0.559 | 0.0186 | 0.422 | 0.00623 | 1.42 | 1.59 |
| 25 | 179 | 0.585 | 0.0182 | 0.397 | 0.00622 | 1.43 | 1.60 |
| 26 | 170 | 0.598 | 0.0152 | 0.386 | 0.0114 | 1.39 | 1.63 |
| 27 | 112 | 0.371 | 0.00536 | 0.623 | 0.0167 | 0.973 | 1.58 |

## h. Anomalies

- the mask needs a scale of 1.14 on its selection numbers to keep exactly K
