# Digest: il06-topk-maskalloc-rcorr-K4312-s42

## a. Header

- run: il06-topk-maskalloc-rcorr-K4312-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: K is split across layers as the mask-alone run of 26 Nov split it (nq06-M-dual-K4312-s42), in place of 154 a layer; inside a layer the largest magnitudes are kept as before
- config diff from the parent:
  - trainable.mask.k: [154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 1... -> [190, 139, 129, 122, 121, 130, 127, 100, 92, 110, 138, 13...

## b. Hypothesis and predictions

**Hypothesis**

Tests C: is the learned split of K across layers the part of the mask worth having under a correction? Top-k inside each layer, the learned split between layers, the count exact at every token.

**Predictions**

- C (the split is the gain): validation KL at exactly K at or below the joint run's, and below the baseline's
- C false: within 3% of the baseline, so the split across layers does not matter under the correction
- if this run is above the baseline, the learned split is worse than uniform once a correction is trained, which would explain part of the joint arm's shortfall
- single_layer_kl falls in the layers given more neurons (16 to 21) and rises in the layers given fewer

## c. Health flags

- reached the count: yes (active_count 4312 against K 4312, +0.0%)
- NaN or spike: yes (0 non-finite values, 16 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.90% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.305 against train_kl_window_mean 0.315 over the last 10% of steps (-3.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.312 | 0.309 [+0.8%] | 0.611 [-48.9%] | 0.294 (at its own count, 400 contexts) [+6.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.301 | 0.294 [+2.3%] | 0.590 [-48.9%] | - [-] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.301 | 0.294 [+2.3%] | 0.600 [-49.8%] | - [-] |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 400: spike: one training batch at 1.75 nats against a mean of 0.520 before it
- step 1650: output_share_from_bypass at 90% of its final value
- step 2000: re-mixing matrix at 90% of its final change
- step 2000: bypass matrix at 90% of its final norm
- step 2300: spike: one training batch at 1.30 nats against a mean of 0.401 before it
- step 2650: spike: one training batch at 1.38 nats against a mean of 0.385 before it
- step 4800: best validation_kl on the probe batch: 0.301 nats
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: kept set never stops changing (final rate 0.187 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.14 | - | 4310 | 0.770 | 0 | 0 |
| 10 | 0.855 | 1.04 | 4310 | 0.770 | 0.149 | 0.00299 |
| 20 | 0.707 | 0.793 | 4310 | 0.770 | 0.364 | 0.00663 |
| 40 | 0.561 | 0.618 | 4310 | 0.770 | 0.789 | 0.0115 |
| 60 | 0.521 | 0.578 | 4310 | 0.770 | 1.23 | 0.0144 |
| 120 | 0.503 | 0.507 | 4310 | 0.770 | 2.93 | 0.0215 |
| 220 | 0.483 | 0.482 | 4310 | 0.770 | 4.86 | 0.0277 |
| 420 | 0.652 | 0.624 | 4310 | 0.770 | 8.66 | 0.0439 |
| 800 | 0.443 | 0.467 | 4310 | 0.770 | 11.1 | 0.0471 |
| 1450 | 0.448 | 0.426 | 4310 | 0.770 | 14.2 | 0.0535 |
| 2700 | 0.370 | 0.388 | 4310 | 0.770 | 17.1 | 0.0601 |
| 5000 | 0.301 | 0.320 | 4310 | 0.770 | 17.7 | 0.0615 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 190 | 0.453 | 0.372 | 0.175 | 0.104 | 3.47 | 2.76 |
| 1 | 139 | 0.449 | 0.311 | 0.240 | 0.103 | 3.31 | 2.72 |
| 2 | 129 | 0.493 | 0.304 | 0.203 | 0.0825 | 3.29 | 2.80 |
| 3 | 122 | 0.547 | 0.260 | 0.192 | 0.0679 | 3.36 | 2.92 |
| 4 | 121 | 0.604 | 0.257 | 0.140 | 0.0623 | 3.32 | 2.98 |
| 5 | 130 | 0.608 | 0.257 | 0.135 | 0.0580 | 3.33 | 2.96 |
| 6 | 127 | 0.657 | 0.247 | 0.0957 | 0.0503 | 3.49 | 3.05 |
| 7 | 100 | 0.641 | 0.236 | 0.123 | 0.0381 | 3.47 | 3.08 |
| 8 | 92.0 | 0.643 | 0.232 | 0.125 | 0.0331 | 3.50 | 3.08 |
| 9 | 110 | 0.638 | 0.212 | 0.150 | 0.0320 | 3.16 | 3.07 |
| 10 | 138 | 0.598 | 0.192 | 0.211 | 0.0323 | 3.25 | 3.04 |
| 11 | 130 | 0.662 | 0.190 | 0.148 | 0.0254 | 3.33 | 3.04 |
| 12 | 127 | 0.656 | 0.186 | 0.158 | 0.0230 | 3.35 | 3.05 |
| 13 | 117 | 0.657 | 0.191 | 0.151 | 0.0224 | 3.35 | 3.09 |
| 14 | 135 | 0.673 | 0.179 | 0.148 | 0.0230 | 3.33 | 3.13 |
| 15 | 156 | 0.646 | 0.162 | 0.192 | 0.0240 | 3.29 | 3.19 |
| 16 | 277 | 0.746 | 0.112 | 0.142 | 0.0211 | 3.09 | 3.25 |
| 17 | 203 | 0.729 | 0.101 | 0.170 | 0.0174 | 3.28 | 3.22 |
| 18 | 220 | 0.740 | 0.0908 | 0.169 | 0.0156 | 3.27 | 3.34 |
| 19 | 274 | 0.741 | 0.0675 | 0.191 | 0.0165 | 3.29 | 3.41 |
| 20 | 243 | 0.709 | 0.0558 | 0.235 | 0.0138 | 3.29 | 3.46 |
| 21 | 209 | 0.683 | 0.0407 | 0.276 | 0.0130 | 3.28 | 3.49 |
| 22 | 147 | 0.638 | 0.0376 | 0.324 | 0.0129 | 3.41 | 3.49 |
| 23 | 125 | 0.654 | 0.0368 | 0.309 | 0.0136 | 3.54 | 3.53 |
| 24 | 121 | 0.603 | 0.0293 | 0.368 | 0.0145 | 3.59 | 3.60 |
| 25 | 136 | 0.630 | 0.0315 | 0.338 | 0.0179 | 3.66 | 3.74 |
| 26 | 175 | 0.634 | 0.0285 | 0.337 | 0.0227 | 3.47 | 3.85 |
| 27 | 119 | 0.439 | 0.0125 | 0.548 | 0.0407 | 2.71 | 3.68 |

## h. Anomalies

- none flagged
