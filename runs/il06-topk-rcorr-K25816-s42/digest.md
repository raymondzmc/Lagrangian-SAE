# Digest: il06-topk-rcorr-K25816-s42

## a. Header

- run: il06-topk-rcorr-K25816-s42
- parent: nq06-topk-uniform+rcorr-lr1e-05-K25816-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 25816 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the tuned baseline of 26 Nov run again with the probe on; nothing else changes
- config diff from the parent:
  - trainable.init_correction: (absent) -> False

## b. Hypothesis and predictions

**Hypothesis**

Reference run at 30%: uniform top-k with the trained correction. It should reproduce the run of 26 Nov and show how fast the correction fits and how much of each layer's output the bypass carries (explanation B of round 1).

**Predictions**

- validation KL at exactly K within 2% of the run of 26 Nov (same config and seed)
- correction_recon_change_from_start and correction_skip_norm reach 90% of their final value before step 2500
- output_share_from_bypass is higher at 1% and 5% than at 30% (B); if it is under 0.2 at 5%, B is weakened
- still improving at the end: no (if yes, every arm is under-trained and round 2 must lengthen all of them)

## c. Health flags

- reached the count: yes (active_count 25816 against K 25816, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.80% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.0924 against train_kl_window_mean 0.0874 over the last 10% of steps (+5.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.0875 | 0.0875 [+0.0%] | 0.0793 [+10.4%] | 0.0626 (at its own count, 400 contexts) [+39.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.0924 | 0.0924 [+0.0%] | 0.0749 [+23.4%] | - [-] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.0924 | 0.0924 [+0.0%] | 0.0756 [+22.2%] | - [-] |
| active_count, final step (neurons per token; nearer K is better) | 25816 | 25816 | 25674 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1250: correction_update_to_weight_ratio under 1e-4 from here on
- step 1600: spike: one training batch at 0.283 nats against a mean of 0.0964 before it
- step 1950: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 3750: spike: one training batch at 0.187 nats against a mean of 0.0903 before it
- step 4250: best validation_kl on the probe batch: 0.0892 nats
- step 5000: kept set never stops changing (final rate 0.126 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.147 | - | 25800 | 1.00 | 0 | 0 |
| 10 | 0.142 | 0.139 | 25800 | 1.00 | 0.0121 | 0.000197 |
| 20 | 0.134 | 0.132 | 25800 | 1.00 | 0.0352 | 0.000626 |
| 40 | 0.123 | 0.122 | 25800 | 1.00 | 0.0884 | 0.00144 |
| 60 | 0.121 | 0.119 | 25800 | 1.00 | 0.151 | 0.00214 |
| 120 | 0.114 | 0.107 | 25800 | 1.00 | 0.373 | 0.00379 |
| 220 | 0.113 | 0.104 | 25800 | 1.00 | 0.621 | 0.00513 |
| 420 | 0.104 | 0.102 | 25800 | 1.00 | 0.925 | 0.00655 |
| 800 | 0.105 | 0.101 | 25800 | 1.00 | 1.30 | 0.00806 |
| 1450 | 0.105 | 0.0951 | 25800 | 1.00 | 1.70 | 0.00968 |
| 2700 | 0.0960 | 0.0942 | 25800 | 1.00 | 2.04 | 0.0110 |
| 5000 | 0.0924 | 0.0888 | 25800 | 1.00 | 2.14 | 0.0115 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 922 | 0.689 | 0.0723 | 0.239 | 0.0160 | 0.380 | 0.358 |
| 1 | 922 | 0.600 | 0.0608 | 0.339 | 0.0138 | 0.385 | 0.361 |
| 2 | 922 | 0.672 | 0.0593 | 0.269 | 0.0145 | 0.394 | 0.366 |
| 3 | 922 | 0.685 | 0.0516 | 0.263 | 0.0141 | 0.402 | 0.381 |
| 4 | 922 | 0.744 | 0.0539 | 0.202 | 0.0153 | 0.404 | 0.387 |
| 5 | 922 | 0.771 | 0.0520 | 0.177 | 0.00890 | 0.399 | 0.381 |
| 6 | 922 | 0.816 | 0.0531 | 0.131 | 0.00764 | 0.412 | 0.393 |
| 7 | 922 | 0.794 | 0.0503 | 0.156 | 0.00607 | 0.407 | 0.397 |
| 8 | 922 | 0.792 | 0.0509 | 0.157 | 0.00469 | 0.417 | 0.400 |
| 9 | 922 | 0.756 | 0.0469 | 0.197 | 0.00444 | 0.412 | 0.405 |
| 10 | 922 | 0.695 | 0.0410 | 0.264 | 0.00380 | 0.401 | 0.404 |
| 11 | 922 | 0.781 | 0.0396 | 0.179 | 0.00312 | 0.407 | 0.398 |
| 12 | 922 | 0.769 | 0.0413 | 0.190 | 0.00291 | 0.408 | 0.396 |
| 13 | 922 | 0.777 | 0.0420 | 0.181 | 0.00243 | 0.410 | 0.398 |
| 14 | 922 | 0.784 | 0.0392 | 0.177 | 0.00217 | 0.409 | 0.405 |
| 15 | 922 | 0.741 | 0.0388 | 0.221 | 0.00238 | 0.414 | 0.413 |
| 16 | 922 | 0.808 | 0.0251 | 0.167 | 0.00258 | 0.409 | 0.423 |
| 17 | 922 | 0.763 | 0.0239 | 0.213 | 0.00192 | 0.427 | 0.429 |
| 18 | 922 | 0.771 | 0.0213 | 0.208 | 0.00195 | 0.426 | 0.437 |
| 19 | 922 | 0.758 | 0.0146 | 0.227 | 0.00203 | 0.415 | 0.440 |
| 20 | 922 | 0.705 | 0.0118 | 0.284 | 0.00163 | 0.408 | 0.441 |
| 21 | 922 | 0.662 | 0.00804 | 0.330 | 0.00141 | 0.408 | 0.434 |
| 22 | 922 | 0.616 | 0.00667 | 0.377 | 0.00108 | 0.407 | 0.429 |
| 23 | 922 | 0.642 | 0.00597 | 0.352 | 0.000929 | 0.411 | 0.427 |
| 24 | 922 | 0.588 | 0.00473 | 0.408 | 0.000989 | 0.410 | 0.426 |
| 25 | 922 | 0.631 | 0.00456 | 0.364 | 0.00105 | 0.411 | 0.429 |
| 26 | 922 | 0.640 | 0.00397 | 0.356 | 0.00133 | 0.402 | 0.434 |
| 27 | 922 | 0.380 | 0.00127 | 0.618 | 0.000816 | 0.316 | 0.420 |

## h. Anomalies

- layer 0 alone costs 0.0160 nats, 6.20 times the median layer
