# Digest: il06-topk-rcorr-fresh-b4-lr3e-05-K1792-s42

## a. Header

- run: il06-topk-rcorr-fresh-b4-lr3e-05-K1792-s42
- parent: il06-topk-rcorr-fresh-b2-lr3e-05-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 20000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the baseline at 64 a layer on the extended token file, 4 times 40,000 contexts (40.8M tokens), each read once; the correction at 3e-05
- config diff from the parent:
  - optim.train_contexts: 80000 -> 160000

## b. Hypothesis and predictions

**Hypothesis**

Part B4 (Amendment 1): the baseline's learning curve. Each budget is a full run on its own cosine schedule; the curve over budgets is read at the end of each run, the curve inside a run at matched tokens.

**Predictions**

- lower than the same rate at 2 times the tokens; round 2's pair at 5% gained 7.8% from doubling
- validation above training by no more than 2% at the end: on fresh text nothing is memorised (round 2's second pass showed +10.6%)
- converged by the amendment's rule (under 1% improvement over the last 20% of tokens)? Expected: no at 1 and 2 times, open at 4
- the best rate moves down as the budget grows (a longer schedule tolerates a lower rate)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 439 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.67% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.359 against train_kl_window_mean 0.361 over the last 10% of steps (-0.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.361 | 0.361 [+0.0%] | 0.989 [-63.5%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.352 | 0.352 [+0.0%] | 0.961 [-63.4%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.352 | 0.352 [+0.0%] | 0.957 [-63.2%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | 1763 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 20000 | 20000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2400: spike: one training batch at 1.35 nats against a mean of 0.522 before it
- step 9600: output_share_from_bypass at 90% of its final value
- step 10150: re-mixing matrix at 90% of its final change
- step 10500: bypass matrix at 90% of its final norm
- step 13650: spike: one training batch at 0.941 nats against a mean of 0.386 before it
- step 13700: correction_update_to_weight_ratio under 1e-4 from here on
- step 20000: best validation_kl on the probe batch: 0.352 nats
- step 20000: kept set never stops changing (final rate 0.191 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.62 | 2.38 | 1790 | 1.00 | 0.0559 | 0.00140 |
| 20 | 2.27 | 2.03 | 1790 | 1.00 | 0.168 | 0.00391 |
| 50 | 1.19 | 1.28 | 1790 | 1.00 | 0.506 | 0.0114 |
| 100 | 0.916 | 0.925 | 1790 | 1.00 | 0.941 | 0.0168 |
| 210 | 0.786 | 0.779 | 1790 | 1.00 | 1.64 | 0.0214 |
| 450 | 0.658 | 0.685 | 1790 | 1.00 | 2.66 | 0.0263 |
| 950 | 0.575 | 0.600 | 1790 | 1.00 | 4.21 | 0.0324 |
| 2050 | 0.516 | 0.533 | 1790 | 1.00 | 6.68 | 0.0415 |
| 4350 | 0.458 | 0.471 | 1790 | 1.00 | 10.2 | 0.0529 |
| 9350 | 0.397 | 0.406 | 1790 | 1.00 | 14.4 | 0.0665 |
| 20000 | 0.352 | 0.365 | 1790 | 1.00 | 16.4 | 0.0741 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.497 | 0.284 | 0.218 | 0.0714 | 2.26 | 1.69 |
| 1 | 64.0 | 0.430 | 0.263 | 0.307 | 0.0675 | 2.36 | 1.92 |
| 2 | 64.0 | 0.456 | 0.271 | 0.273 | 0.0627 | 2.49 | 2.08 |
| 3 | 64.0 | 0.522 | 0.239 | 0.240 | 0.0622 | 2.59 | 2.25 |
| 4 | 64.0 | 0.582 | 0.244 | 0.174 | 0.0553 | 2.62 | 2.36 |
| 5 | 64.0 | 0.580 | 0.253 | 0.166 | 0.0510 | 2.68 | 2.37 |
| 6 | 64.0 | 0.629 | 0.252 | 0.119 | 0.0472 | 2.81 | 2.49 |
| 7 | 64.0 | 0.627 | 0.230 | 0.143 | 0.0337 | 2.81 | 2.54 |
| 8 | 64.0 | 0.616 | 0.239 | 0.144 | 0.0303 | 2.93 | 2.55 |
| 9 | 64.0 | 0.593 | 0.222 | 0.185 | 0.0289 | 2.83 | 2.61 |
| 10 | 64.0 | 0.542 | 0.203 | 0.255 | 0.0291 | 2.73 | 2.67 |
| 11 | 64.0 | 0.592 | 0.217 | 0.191 | 0.0267 | 2.84 | 2.72 |
| 12 | 64.0 | 0.585 | 0.215 | 0.200 | 0.0243 | 2.91 | 2.79 |
| 13 | 64.0 | 0.593 | 0.216 | 0.190 | 0.0213 | 2.97 | 2.89 |
| 14 | 64.0 | 0.598 | 0.212 | 0.190 | 0.0225 | 3.00 | 3.00 |
| 15 | 64.0 | 0.567 | 0.196 | 0.237 | 0.0298 | 3.08 | 3.16 |
| 16 | 64.0 | 0.627 | 0.161 | 0.211 | 0.0387 | 3.03 | 3.42 |
| 17 | 64.0 | 0.651 | 0.123 | 0.226 | 0.0260 | 3.39 | 3.51 |
| 18 | 64.0 | 0.643 | 0.122 | 0.235 | 0.0293 | 3.38 | 3.72 |
| 19 | 64.0 | 0.637 | 0.0976 | 0.265 | 0.0410 | 3.37 | 3.95 |
| 20 | 64.0 | 0.600 | 0.0852 | 0.315 | 0.0332 | 3.47 | 4.09 |
| 21 | 64.0 | 0.591 | 0.0633 | 0.346 | 0.0298 | 3.53 | 4.17 |
| 22 | 64.0 | 0.555 | 0.0555 | 0.390 | 0.0233 | 3.63 | 4.14 |
| 23 | 64.0 | 0.583 | 0.0540 | 0.363 | 0.0217 | 3.83 | 4.18 |
| 24 | 64.0 | 0.526 | 0.0432 | 0.431 | 0.0234 | 3.86 | 4.30 |
| 25 | 64.0 | 0.531 | 0.0462 | 0.422 | 0.0314 | 3.90 | 4.53 |
| 26 | 64.0 | 0.548 | 0.0428 | 0.409 | 0.0450 | 3.80 | 4.83 |
| 27 | 64.0 | 0.369 | 0.0151 | 0.616 | 0.0537 | 2.81 | 4.65 |

## h. Anomalies

- none flagged
