# Digest: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K7168-s42

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K7168-s42
- parent: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: af68b70d9c
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 256 neurons a layer on average (K = 7,168); the rate is its neighbour's, not tuned at this count
- config diff from the parent:
  - eval.matched.target_l0: 3584.0 -> 7168.0
  - trainable.mask.initial_active: 3584.0 -> 7168.0

## b. Hypothesis and predictions

**Hypothesis**

The tracked cut-off baseline on Qwen3-1.7B at its rate chosen on validation (seed 42: 0.5205 at 64 a layer at 1e-4, 0.3684 at 128 at 3e-5), for three-seed means against the frozen form. 256 a layer, seed 42.

**Predictions**

- between this seed's top-k with the correction and the frozen form
- the scale at scoring within 2% of 1
- under-trained

## c. Health flags

- reached the count: yes (active_count 7108 against K 7168, -0.8%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.41% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.245 against train_kl_window_mean 0.267 over the last 10% of steps (-8.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.265 | 0.295 [-10.3%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.242 | 0.273 [-11.5%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.242 | 0.273 [-11.4%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7108 | 7168 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1950: output_share_from_bypass at 90% of its final value
- step 2050: spike: one training batch at 0.674 nats against a mean of 0.310 before it
- step 2350: re-mixing matrix at 90% of its final change
- step 2400: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 0.656 nats against a mean of 0.290 before it
- step 3000: spike: one training batch at 0.765 nats against a mean of 0.307 before it
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.242 nats
- step 5000: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.236 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.31 | - | 7000 | 0.764 | 0 | 0 |
| 10 | 0.935 | 1.41 | 7420 | 0.763 | 0.0808 | 0.000411 |
| 20 | 0.722 | 0.924 | 7640 | 0.757 | 0.220 | 0.00111 |
| 40 | 0.556 | 0.646 | 7240 | 0.762 | 0.482 | 0.00213 |
| 60 | 0.530 | 0.621 | 7220 | 0.765 | 0.817 | 0.00319 |
| 120 | 0.397 | 0.423 | 7070 | 0.765 | 1.55 | 0.00445 |
| 220 | 0.349 | 0.400 | 7160 | 0.763 | 2.35 | 0.00541 |
| 420 | 0.335 | 0.361 | 7040 | 0.767 | 3.53 | 0.00658 |
| 800 | 0.307 | 0.335 | 7050 | 0.764 | 5.22 | 0.00791 |
| 1450 | 0.296 | 0.323 | 7020 | 0.765 | 7.27 | 0.00942 |
| 2700 | 0.275 | 0.290 | 7030 | 0.764 | 9.28 | 0.0107 |
| 5000 | 0.242 | 0.264 | 7110 | 0.761 | 9.84 | 0.0112 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 245 | 0.645 | 0.110 | 0.245 | 0.0307 | 0.776 | 0.741 |
| 1 | 262 | 0.503 | 0.116 | 0.380 | 0.0265 | 1.37 | 1.24 |
| 2 | 264 | 0.634 | 0.124 | 0.242 | 0.0347 | 1.67 | 1.37 |
| 3 | 272 | 0.553 | 0.0967 | 0.350 | 0.0365 | 1.69 | 1.49 |
| 4 | 271 | 0.671 | 0.109 | 0.220 | 0.0354 | 1.78 | 1.47 |
| 5 | 259 | 0.731 | 0.105 | 0.165 | 0.0427 | 1.69 | 1.48 |
| 6 | 254 | 0.757 | 0.103 | 0.140 | 0.0397 | 1.81 | 1.51 |
| 7 | 248 | 0.738 | 0.103 | 0.158 | 0.0336 | 1.77 | 1.55 |
| 8 | 247 | 0.756 | 0.100 | 0.143 | 0.0284 | 1.82 | 1.60 |
| 9 | 245 | 0.717 | 0.0867 | 0.196 | 0.0266 | 1.78 | 1.64 |
| 10 | 245 | 0.639 | 0.0638 | 0.297 | 0.0256 | 1.80 | 1.67 |
| 11 | 244 | 0.754 | 0.0698 | 0.176 | 0.0213 | 1.78 | 1.67 |
| 12 | 241 | 0.777 | 0.0712 | 0.152 | 0.0211 | 1.75 | 1.68 |
| 13 | 245 | 0.779 | 0.0701 | 0.151 | 0.0146 | 1.81 | 1.70 |
| 14 | 250 | 0.805 | 0.0601 | 0.135 | 0.0138 | 1.79 | 1.69 |
| 15 | 250 | 0.767 | 0.0554 | 0.178 | 0.0140 | 1.82 | 1.78 |
| 16 | 254 | 0.827 | 0.0334 | 0.139 | 0.0190 | 1.93 | 1.83 |
| 17 | 243 | 0.764 | 0.0258 | 0.210 | 0.0108 | 1.97 | 1.78 |
| 18 | 248 | 0.775 | 0.0214 | 0.203 | 0.0107 | 1.93 | 1.80 |
| 19 | 253 | 0.785 | 0.0142 | 0.200 | 0.0118 | 1.96 | 1.83 |
| 20 | 248 | 0.724 | 0.0112 | 0.265 | 0.00777 | 2.12 | 2.03 |
| 21 | 253 | 0.724 | 0.00859 | 0.268 | 0.00532 | 2.16 | 2.06 |
| 22 | 259 | 0.683 | 0.00716 | 0.309 | 0.00338 | 2.19 | 2.14 |
| 23 | 256 | 0.688 | 0.00660 | 0.305 | 0.00251 | 2.25 | 2.12 |
| 24 | 256 | 0.610 | 0.00458 | 0.385 | 0.00336 | 2.19 | 2.12 |
| 25 | 260 | 0.620 | 0.00379 | 0.376 | 0.00461 | 2.21 | 2.14 |
| 26 | 265 | 0.510 | 0.00300 | 0.487 | 0.00771 | 2.08 | 2.14 |
| 27 | 269 | 0.403 | 0.000949 | 0.596 | 0.00706 | 1.51 | 2.05 |

## h. Anomalies

- none flagged
