# Digest: il06-topk-jointalloc-rcorr-K4312-s42

## a. Header

- run: il06-topk-jointalloc-rcorr-K4312-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: K is split across layers as the joint run of 26 Nov split it (nq06-M-dual+rcorr-joint-K4312-s42), in place of 154 a layer; inside a layer the largest magnitudes are kept as before
- config diff from the parent:
  - trainable.mask.k: [154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 1... -> [160, 91, 88, 81, 86, 100, 106, 90, 86, 99, 124, 131, 130...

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
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.29% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.292 against train_kl_window_mean 0.306 over the last 10% of steps (-4.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.302 | 0.309 [-2.3%] | 0.611 [-50.5%] | 0.294 (at its own count, 400 contexts) [+2.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.289 | 0.294 [-2.0%] | 0.590 [-51.1%] | - [-] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.289 | 0.294 [-2.0%] | 0.600 [-51.9%] | - [-] |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1350: spike: one training batch at 1.13 nats against a mean of 0.423 before it
- step 1550: spike: one training batch at 1.58 nats against a mean of 0.443 before it
- step 1600: output_share_from_bypass at 90% of its final value
- step 2050: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 2750: spike: one training batch at 1.04 nats against a mean of 0.382 before it
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.287 nats
- step 5000: kept set never stops changing (final rate 0.184 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.27 | - | 4310 | 0.724 | 0 | 0 |
| 10 | 0.931 | 1.14 | 4310 | 0.724 | 0.150 | 0.00301 |
| 20 | 0.768 | 0.834 | 4310 | 0.724 | 0.367 | 0.00667 |
| 40 | 0.578 | 0.638 | 4310 | 0.724 | 0.783 | 0.0115 |
| 60 | 0.536 | 0.590 | 4310 | 0.724 | 1.21 | 0.0143 |
| 120 | 0.495 | 0.505 | 4310 | 0.724 | 2.82 | 0.0210 |
| 220 | 0.468 | 0.474 | 4310 | 0.724 | 4.69 | 0.0268 |
| 420 | 0.466 | 0.450 | 4310 | 0.724 | 7.15 | 0.0340 |
| 800 | 0.420 | 0.453 | 4310 | 0.724 | 10.4 | 0.0431 |
| 1450 | 0.470 | 0.440 | 4310 | 0.724 | 14.2 | 0.0535 |
| 2700 | 0.371 | 0.382 | 4310 | 0.724 | 16.8 | 0.0582 |
| 5000 | 0.289 | 0.310 | 4310 | 0.724 | 17.6 | 0.0600 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 160 | 0.465 | 0.354 | 0.181 | 0.113 | 3.15 | 2.48 |
| 1 | 91.0 | 0.453 | 0.301 | 0.247 | 0.0802 | 3.26 | 2.56 |
| 2 | 88.0 | 0.722 | 0.167 | 0.111 | 0.0798 | 3.38 | 2.72 |
| 3 | 81.0 | 0.544 | 0.261 | 0.195 | 0.0686 | 3.36 | 2.81 |
| 4 | 86.0 | 0.602 | 0.258 | 0.141 | 0.0617 | 3.30 | 2.85 |
| 5 | 100 | 0.605 | 0.257 | 0.138 | 0.0575 | 3.34 | 2.81 |
| 6 | 106 | 0.656 | 0.247 | 0.0970 | 0.0513 | 3.47 | 2.88 |
| 7 | 90.0 | 0.644 | 0.234 | 0.122 | 0.0368 | 3.45 | 2.92 |
| 8 | 86.0 | 0.643 | 0.233 | 0.123 | 0.0319 | 3.50 | 2.90 |
| 9 | 99.0 | 0.632 | 0.214 | 0.153 | 0.0292 | 3.38 | 2.93 |
| 10 | 124 | 0.596 | 0.194 | 0.210 | 0.0307 | 3.28 | 2.96 |
| 11 | 131 | 0.661 | 0.193 | 0.146 | 0.0237 | 3.34 | 2.97 |
| 12 | 130 | 0.653 | 0.188 | 0.159 | 0.0212 | 3.36 | 2.98 |
| 13 | 116 | 0.657 | 0.194 | 0.149 | 0.0193 | 3.38 | 3.04 |
| 14 | 139 | 0.673 | 0.178 | 0.149 | 0.0202 | 3.35 | 3.08 |
| 15 | 152 | 0.648 | 0.162 | 0.190 | 0.0235 | 3.33 | 3.16 |
| 16 | 264 | 0.743 | 0.112 | 0.144 | 0.0216 | 3.21 | 3.24 |
| 17 | 176 | 0.724 | 0.104 | 0.171 | 0.0190 | 3.36 | 3.31 |
| 18 | 213 | 0.739 | 0.0914 | 0.170 | 0.0162 | 3.35 | 3.33 |
| 19 | 271 | 0.741 | 0.0680 | 0.191 | 0.0161 | 3.23 | 3.39 |
| 20 | 242 | 0.710 | 0.0561 | 0.234 | 0.0139 | 3.23 | 3.43 |
| 21 | 229 | 0.687 | 0.0401 | 0.273 | 0.0119 | 3.19 | 3.43 |
| 22 | 176 | 0.642 | 0.0366 | 0.321 | 0.0107 | 3.30 | 3.39 |
| 23 | 157 | 0.659 | 0.0347 | 0.306 | 0.0117 | 3.41 | 3.40 |
| 24 | 164 | 0.608 | 0.0271 | 0.365 | 0.0114 | 3.46 | 3.44 |
| 25 | 199 | 0.640 | 0.0287 | 0.332 | 0.0125 | 3.50 | 3.54 |
| 26 | 266 | 0.642 | 0.0266 | 0.332 | 0.0165 | 3.29 | 3.62 |
| 27 | 176 | 0.433 | 0.0117 | 0.556 | 0.0365 | 2.60 | 3.44 |

## h. Anomalies

- none flagged
