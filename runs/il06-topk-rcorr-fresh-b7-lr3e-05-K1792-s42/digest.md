# Digest: il06-topk-rcorr-fresh-b7-lr3e-05-K1792-s42

## a. Header

- run: il06-topk-rcorr-fresh-b7-lr3e-05-K1792-s42
- parent: il06-topk-rcorr-fresh-b4-lr3e-05-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 37125 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 297,000 contexts in place of 160,000: every context of the extended file's training pool, once (7.4 times the old budget; B4's last leg)
- config diff from the parent:
  - optim.train_contexts: 160000 -> 297000

## b. Hypothesis and predictions

**Hypothesis**

B4's stop rule: no run at 4 times the tokens had flattened (the baseline's validation KL was still falling by 1.2% and 5.7% over its last 20% of tokens). This is the longest run the fresh text allows.

**Predictions**

- lower than at 4 times (0.3608); doubling gave 7.6% and then 11.8% at rate 1e-4
- converged by the rule (under 1% over the last 20% of tokens)? Expected: only at 3e-5, if at all
- at this length 3e-5 is at least as good as 1e-4 (at 4 times it was 2.8% behind)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 9 of 782 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.48% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.330 against train_kl_window_mean 0.327 over the last 10% of steps (+1.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.327 | 0.327 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.323 | 0.323 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.323 | 0.323 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 37125 | 37125 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 3050: spike: one training batch at 1.44 nats against a mean of 0.501 before it
- step 10050: spike: one training batch at 1.34 nats against a mean of 0.420 before it
- step 17150: output_share_from_bypass at 90% of its final value
- step 18300: re-mixing matrix at 90% of its final change
- step 19250: bypass matrix at 90% of its final norm
- step 25300: correction_update_to_weight_ratio under 1e-4 from here on
- step 34850: spike: one training batch at 0.916 nats against a mean of 0.328 before it
- step 37125: best validation_kl on the probe batch: 0.323 nats
- step 37125: kept set never stops changing (final rate 0.343 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.62 | 2.38 | 1790 | 1.00 | 0.0559 | 0.00140 |
| 20 | 2.27 | 2.03 | 1790 | 1.00 | 0.168 | 0.00391 |
| 50 | 1.19 | 1.28 | 1790 | 1.00 | 0.506 | 0.0114 |
| 120 | 0.854 | 0.862 | 1790 | 1.00 | 1.10 | 0.0178 |
| 270 | 0.744 | 0.726 | 1790 | 1.00 | 1.93 | 0.0229 |
| 600 | 0.637 | 0.652 | 1790 | 1.00 | 3.18 | 0.0285 |
| 1400 | 0.550 | 0.553 | 1790 | 1.00 | 5.32 | 0.0363 |
| 3150 | 0.490 | 0.505 | 1790 | 1.00 | 8.99 | 0.0483 |
| 7150 | 0.438 | 0.442 | 1790 | 1.00 | 13.6 | 0.0629 |
| 16300 | 0.370 | 0.384 | 1790 | 1.00 | 19.4 | 0.0810 |
| 37125 | 0.323 | 0.336 | 1790 | 1.00 | 22.4 | 0.0915 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.464 | 0.332 | 0.204 | 0.0818 | 3.18 | 2.26 |
| 1 | 64.0 | 0.424 | 0.293 | 0.283 | 0.0656 | 3.28 | 2.50 |
| 2 | 64.0 | 0.443 | 0.306 | 0.251 | 0.0644 | 3.44 | 2.71 |
| 3 | 64.0 | 0.508 | 0.274 | 0.218 | 0.0619 | 3.55 | 3.02 |
| 4 | 64.0 | 0.564 | 0.274 | 0.162 | 0.0546 | 3.54 | 3.20 |
| 5 | 64.0 | 0.553 | 0.290 | 0.157 | 0.0521 | 3.68 | 3.21 |
| 6 | 64.0 | 0.596 | 0.292 | 0.112 | 0.0476 | 3.84 | 3.38 |
| 7 | 64.0 | 0.597 | 0.268 | 0.136 | 0.0362 | 3.86 | 3.44 |
| 8 | 64.0 | 0.585 | 0.278 | 0.137 | 0.0333 | 4.02 | 3.46 |
| 9 | 64.0 | 0.563 | 0.260 | 0.177 | 0.0312 | 3.91 | 3.55 |
| 10 | 64.0 | 0.522 | 0.238 | 0.240 | 0.0311 | 3.79 | 3.61 |
| 11 | 64.0 | 0.564 | 0.253 | 0.183 | 0.0280 | 3.93 | 3.68 |
| 12 | 64.0 | 0.558 | 0.251 | 0.191 | 0.0255 | 4.04 | 3.79 |
| 13 | 64.0 | 0.562 | 0.256 | 0.181 | 0.0235 | 4.14 | 3.90 |
| 14 | 64.0 | 0.570 | 0.249 | 0.181 | 0.0248 | 4.16 | 4.06 |
| 15 | 64.0 | 0.532 | 0.239 | 0.229 | 0.0384 | 4.27 | 4.31 |
| 16 | 64.0 | 0.589 | 0.199 | 0.212 | 0.0420 | 4.18 | 4.69 |
| 17 | 64.0 | 0.636 | 0.145 | 0.219 | 0.0281 | 4.58 | 4.81 |
| 18 | 64.0 | 0.623 | 0.146 | 0.231 | 0.0317 | 4.59 | 5.11 |
| 19 | 64.0 | 0.620 | 0.120 | 0.260 | 0.0432 | 4.56 | 5.45 |
| 20 | 64.0 | 0.586 | 0.106 | 0.308 | 0.0355 | 4.63 | 5.62 |
| 21 | 64.0 | 0.582 | 0.0796 | 0.338 | 0.0321 | 4.66 | 5.70 |
| 22 | 64.0 | 0.549 | 0.0705 | 0.381 | 0.0257 | 4.80 | 5.60 |
| 23 | 64.0 | 0.578 | 0.0692 | 0.353 | 0.0235 | 5.11 | 5.65 |
| 24 | 64.0 | 0.521 | 0.0559 | 0.423 | 0.0258 | 5.21 | 5.84 |
| 25 | 64.0 | 0.521 | 0.0618 | 0.417 | 0.0331 | 5.29 | 6.25 |
| 26 | 64.0 | 0.541 | 0.0581 | 0.401 | 0.0480 | 5.16 | 6.83 |
| 27 | 64.0 | 0.359 | 0.0211 | 0.620 | 0.0628 | 3.88 | 6.66 |

## h. Anomalies

- none flagged
