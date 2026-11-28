# Digest: il06-topk-rcorr-fresh-b2-lr0.0001-K1792-s42

## a. Header

- run: il06-topk-rcorr-fresh-b2-lr0.0001-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 10000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the baseline at 64 a layer on the extended token file, 2 times 40,000 contexts (20.4M tokens), each read once; the correction at 0.0001
- config diff from the parent:
  - optim.train_contexts: 40000 -> 80000

## b. Hypothesis and predictions

**Hypothesis**

Part B4 (Amendment 1): the baseline's learning curve. Each budget is a full run on its own cosine schedule; the curve over budgets is read at the end of each run, the curve inside a run at matched tokens.

**Predictions**

- lower than the same rate at 1 times the tokens; round 2's pair at 5% gained 7.8% from doubling
- validation above training by no more than 2% at the end: on fresh text nothing is memorised (round 2's second pass showed +10.6%)
- converged by the amendment's rule (under 1% improvement over the last 20% of tokens)? Expected: no at 1 and 2 times, open at 4
- the best rate moves down as the budget grows (a longer schedule tolerates a lower rate)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 6 of 239 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.38% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.398 against train_kl_window_mean 0.399 over the last 10% of steps (-0.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.398 | 0.398 [+0.0%] | 0.989 [-59.8%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.395 | 0.395 [+0.0%] | 0.961 [-58.9%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.395 | 0.395 [+0.0%] | 0.957 [-58.7%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | 1763 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 10000 | 10000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 950: spike: one training batch at 1.73 nats against a mean of 0.645 before it
- step 4150: output_share_from_bypass at 90% of its final value
- step 4500: re-mixing matrix at 90% of its final change
- step 4750: bypass matrix at 90% of its final norm
- step 6350: spike: one training batch at 1.17 nats against a mean of 0.455 before it
- step 7200: spike: one training batch at 1.14 nats against a mean of 0.432 before it
- step 9750: correction_update_to_weight_ratio under 1e-4 from here on
- step 9950: best validation_kl on the probe batch: 0.393 nats
- step 10000: kept set never stops changing (final rate 0.204 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.35 | 2.23 | 1790 | 1.00 | 0.169 | 0.00379 |
| 20 | 1.65 | 1.72 | 1790 | 1.00 | 0.424 | 0.00874 |
| 40 | 1.04 | 1.09 | 1790 | 1.00 | 0.891 | 0.0160 |
| 80 | 0.829 | 0.891 | 1790 | 1.00 | 1.67 | 0.0209 |
| 160 | 0.738 | 0.722 | 1790 | 1.00 | 3.57 | 0.0282 |
| 320 | 0.655 | 0.657 | 1790 | 1.00 | 5.69 | 0.0343 |
| 650 | 0.602 | 0.618 | 1790 | 1.00 | 8.78 | 0.0432 |
| 1250 | 0.620 | 0.637 | 1790 | 1.00 | 13.3 | 0.0560 |
| 2500 | 0.585 | 0.559 | 1790 | 1.00 | 19.1 | 0.0703 |
| 5000 | 0.471 | 0.480 | 1790 | 1.00 | 25.3 | 0.0860 |
| 10000 | 0.395 | 0.402 | 1790 | 1.00 | 27.3 | 0.0924 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.369 | 0.467 | 0.164 | 0.142 | 4.58 | 3.67 |
| 1 | 64.0 | 0.377 | 0.404 | 0.219 | 0.118 | 4.72 | 3.64 |
| 2 | 64.0 | 0.419 | 0.384 | 0.197 | 0.0965 | 4.77 | 3.69 |
| 3 | 64.0 | 0.509 | 0.316 | 0.174 | 0.0892 | 4.88 | 3.88 |
| 4 | 64.0 | 0.569 | 0.302 | 0.129 | 0.0747 | 4.82 | 3.96 |
| 5 | 64.0 | 0.559 | 0.308 | 0.133 | 0.0710 | 4.96 | 3.91 |
| 6 | 64.0 | 0.601 | 0.303 | 0.0957 | 0.0637 | 5.13 | 4.03 |
| 7 | 64.0 | 0.600 | 0.282 | 0.118 | 0.0456 | 5.11 | 4.06 |
| 8 | 64.0 | 0.597 | 0.283 | 0.120 | 0.0411 | 5.22 | 4.04 |
| 9 | 64.0 | 0.586 | 0.263 | 0.151 | 0.0372 | 4.96 | 4.09 |
| 10 | 64.0 | 0.543 | 0.245 | 0.212 | 0.0387 | 4.85 | 4.19 |
| 11 | 64.0 | 0.587 | 0.259 | 0.155 | 0.0344 | 4.99 | 4.26 |
| 12 | 64.0 | 0.580 | 0.254 | 0.166 | 0.0297 | 5.07 | 4.33 |
| 13 | 64.0 | 0.589 | 0.254 | 0.157 | 0.0274 | 5.13 | 4.46 |
| 14 | 64.0 | 0.599 | 0.243 | 0.158 | 0.0285 | 5.10 | 4.57 |
| 15 | 64.0 | 0.567 | 0.222 | 0.211 | 0.0383 | 5.07 | 4.77 |
| 16 | 64.0 | 0.632 | 0.182 | 0.186 | 0.0461 | 4.93 | 5.08 |
| 17 | 64.0 | 0.672 | 0.141 | 0.187 | 0.0324 | 5.27 | 5.19 |
| 18 | 64.0 | 0.669 | 0.137 | 0.194 | 0.0345 | 5.26 | 5.44 |
| 19 | 64.0 | 0.664 | 0.114 | 0.222 | 0.0461 | 5.20 | 5.76 |
| 20 | 64.0 | 0.637 | 0.0988 | 0.264 | 0.0370 | 5.30 | 5.92 |
| 21 | 64.0 | 0.630 | 0.0742 | 0.296 | 0.0349 | 5.33 | 6.05 |
| 22 | 64.0 | 0.596 | 0.0659 | 0.338 | 0.0273 | 5.52 | 6.02 |
| 23 | 64.0 | 0.617 | 0.0631 | 0.320 | 0.0251 | 5.82 | 6.06 |
| 24 | 64.0 | 0.563 | 0.0508 | 0.387 | 0.0274 | 5.90 | 6.24 |
| 25 | 64.0 | 0.563 | 0.0559 | 0.381 | 0.0349 | 5.98 | 6.61 |
| 26 | 64.0 | 0.566 | 0.0517 | 0.383 | 0.0493 | 5.70 | 7.04 |
| 27 | 64.0 | 0.408 | 0.0231 | 0.569 | 0.0876 | 4.40 | 6.85 |

## h. Anomalies

- none flagged
