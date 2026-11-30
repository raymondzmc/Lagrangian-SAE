# Digest: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K7168-s0

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K7168-s0
- parent: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K7168-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 256 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the tracked cut-off baseline, seed 0. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: no (active_count 7017 against K 7168, -2.1%)
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +1.80% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.252 against train_kl_window_mean 0.267 over the last 10% of steps (-5.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.265 | 0.292 [-9.3%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.250 | 0.284 [-11.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.257 | 0.284 [-9.3%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7017 | 7168 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 950: spike: one training batch at 0.684 nats against a mean of 0.336 before it
- step 1500: spike: one training batch at 0.670 nats against a mean of 0.326 before it
- step 1900: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 3700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4350: spike: one training batch at 1.02 nats against a mean of 0.268 before it
- step 4600: best validation_kl on the probe batch: 0.246 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.223 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.27 | - | 6910 | 0.762 | 0 | 0 |
| 10 | 0.969 | 1.54 | 7230 | 0.762 | 0.0765 | 0.000373 |
| 20 | 0.743 | 0.917 | 7620 | 0.757 | 0.209 | 0.00104 |
| 40 | 0.535 | 0.630 | 7170 | 0.761 | 0.460 | 0.00201 |
| 60 | 0.467 | 0.486 | 7160 | 0.763 | 0.698 | 0.00279 |
| 120 | 0.393 | 0.428 | 7090 | 0.765 | 1.44 | 0.00418 |
| 220 | 0.354 | 0.394 | 7030 | 0.763 | 2.42 | 0.00535 |
| 420 | 0.326 | 0.347 | 7080 | 0.766 | 3.74 | 0.00666 |
| 800 | 0.308 | 0.337 | 7050 | 0.765 | 5.56 | 0.00806 |
| 1450 | 0.308 | 0.326 | 7130 | 0.769 | 7.70 | 0.00960 |
| 2700 | 0.281 | 0.293 | 7090 | 0.767 | 9.73 | 0.0110 |
| 5000 | 0.257 | 0.268 | 7020 | 0.760 | 10.3 | 0.0114 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 234 | 0.612 | 0.154 | 0.234 | 0.0347 | 1.48 | 1.45 |
| 1 | 261 | 0.506 | 0.120 | 0.374 | 0.0253 | 1.70 | 1.48 |
| 2 | 261 | 0.631 | 0.127 | 0.242 | 0.0360 | 1.81 | 1.48 |
| 3 | 273 | 0.556 | 0.0975 | 0.347 | 0.0382 | 1.73 | 1.52 |
| 4 | 275 | 0.674 | 0.110 | 0.215 | 0.0352 | 1.81 | 1.53 |
| 5 | 257 | 0.729 | 0.107 | 0.164 | 0.0409 | 1.73 | 1.54 |
| 6 | 252 | 0.758 | 0.104 | 0.138 | 0.0407 | 1.88 | 1.59 |
| 7 | 248 | 0.738 | 0.106 | 0.156 | 0.0329 | 1.84 | 1.65 |
| 8 | 244 | 0.755 | 0.101 | 0.144 | 0.0292 | 1.93 | 1.67 |
| 9 | 242 | 0.714 | 0.0883 | 0.197 | 0.0269 | 1.91 | 1.72 |
| 10 | 243 | 0.639 | 0.0644 | 0.297 | 0.0256 | 1.91 | 1.74 |
| 11 | 240 | 0.752 | 0.0707 | 0.177 | 0.0213 | 1.91 | 1.75 |
| 12 | 238 | 0.776 | 0.0735 | 0.150 | 0.0212 | 1.91 | 1.79 |
| 13 | 242 | 0.780 | 0.0703 | 0.150 | 0.0149 | 1.94 | 1.79 |
| 14 | 249 | 0.806 | 0.0607 | 0.133 | 0.0142 | 1.89 | 1.80 |
| 15 | 248 | 0.765 | 0.0568 | 0.178 | 0.0143 | 1.94 | 1.86 |
| 16 | 253 | 0.829 | 0.0344 | 0.137 | 0.0191 | 2.00 | 1.92 |
| 17 | 241 | 0.764 | 0.0266 | 0.210 | 0.0109 | 2.04 | 1.89 |
| 18 | 247 | 0.775 | 0.0219 | 0.203 | 0.0108 | 2.02 | 1.90 |
| 19 | 250 | 0.785 | 0.0146 | 0.201 | 0.0117 | 2.02 | 1.91 |
| 20 | 244 | 0.726 | 0.0113 | 0.262 | 0.00817 | 2.12 | 2.05 |
| 21 | 250 | 0.726 | 0.00851 | 0.266 | 0.00528 | 2.16 | 2.07 |
| 22 | 254 | 0.684 | 0.00708 | 0.308 | 0.00366 | 2.19 | 2.13 |
| 23 | 249 | 0.688 | 0.00647 | 0.306 | 0.00270 | 2.24 | 2.12 |
| 24 | 245 | 0.610 | 0.00451 | 0.385 | 0.00337 | 2.19 | 2.12 |
| 25 | 249 | 0.622 | 0.00374 | 0.374 | 0.00469 | 2.20 | 2.12 |
| 26 | 256 | 0.513 | 0.00291 | 0.484 | 0.00769 | 2.08 | 2.12 |
| 27 | 271 | 0.419 | 0.000940 | 0.580 | 0.00721 | 1.50 | 2.00 |

## h. Anomalies

- none flagged
