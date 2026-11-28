# Digest: il06-topk-rcorr-fresh-b4-lr0.0003-K1792-s42

## a. Header

- run: il06-topk-rcorr-fresh-b4-lr0.0003-K1792-s42
- parent: il06-topk-rcorr-fresh-b2-lr0.0003-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 20000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the baseline at 64 a layer on the extended token file, 4 times 40,000 contexts (40.8M tokens), each read once; the correction at 0.0003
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
- NaN or spike: yes (0 non-finite values, 4 of 439 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.60% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.409 against train_kl_window_mean 0.416 over the last 10% of steps (-1.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.414 | 0.414 [+0.0%] | 0.989 [-58.2%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.402 | 0.402 [+0.0%] | 0.961 [-58.2%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.402 | 0.402 [+0.0%] | 0.957 [-58.0%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | 1763 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 20000 | 20000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 310: spike: one training batch at 2.50 nats against a mean of 0.916 before it
- step 3000: spike: one training batch at 1.57 nats against a mean of 0.715 before it
- step 7350: output_share_from_bypass at 90% of its final value
- step 7600: spike: one training batch at 1.64 nats against a mean of 0.645 before it
- step 8500: bypass matrix at 90% of its final norm
- step 8550: re-mixing matrix at 90% of its final change
- step 20000: best validation_kl on the probe batch: 0.402 nats
- step 20000: kept set never stops changing (final rate 0.184 per 100 steps)
- step 20000: correction never stops changing (final ratio 0.000225)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 1.96 | 2.07 | 1790 | 1.00 | 0.409 | 0.00785 |
| 20 | 1.15 | 1.38 | 1790 | 1.00 | 0.975 | 0.0167 |
| 50 | 0.810 | 0.882 | 1790 | 1.00 | 2.35 | 0.0242 |
| 100 | 0.818 | 0.844 | 1790 | 1.00 | 5.41 | 0.0327 |
| 210 | 0.821 | 0.832 | 1790 | 1.00 | 11.4 | 0.0484 |
| 450 | 0.880 | 0.870 | 1790 | 1.00 | 21.7 | 0.0810 |
| 950 | 0.766 | 0.766 | 1790 | 1.00 | 29.6 | 0.0914 |
| 2050 | 0.706 | 0.711 | 1790 | 1.00 | 43.8 | 0.112 |
| 4350 | 0.693 | 0.693 | 1790 | 1.00 | 68.8 | 0.142 |
| 9350 | 0.565 | 0.569 | 1790 | 1.00 | 96.7 | 0.169 |
| 20000 | 0.402 | 0.416 | 1790 | 1.00 | 105 | 0.180 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.235 | 0.654 | 0.112 | 0.558 | 23.4 | 14.4 |
| 1 | 64.0 | 0.325 | 0.564 | 0.111 | 0.363 | 20.0 | 12.1 |
| 2 | 64.0 | 0.345 | 0.559 | 0.0958 | 0.560 | 21.6 | 12.1 |
| 3 | 64.0 | 0.411 | 0.485 | 0.103 | 0.339 | 21.2 | 13.0 |
| 4 | 64.0 | 0.486 | 0.430 | 0.0834 | 0.323 | 20.5 | 13.5 |
| 5 | 64.0 | 0.456 | 0.444 | 0.100 | 0.279 | 21.6 | 13.4 |
| 6 | 64.0 | 0.486 | 0.445 | 0.0692 | 0.322 | 21.6 | 13.6 |
| 7 | 64.0 | 0.504 | 0.406 | 0.0898 | 0.208 | 21.8 | 13.5 |
| 8 | 64.0 | 0.487 | 0.421 | 0.0928 | 0.259 | 21.6 | 13.5 |
| 9 | 64.0 | 0.481 | 0.401 | 0.118 | 0.233 | 20.5 | 13.7 |
| 10 | 64.0 | 0.450 | 0.383 | 0.167 | 0.225 | 20.1 | 14.1 |
| 11 | 64.0 | 0.471 | 0.406 | 0.123 | 0.226 | 20.0 | 14.4 |
| 12 | 64.0 | 0.471 | 0.400 | 0.129 | 0.143 | 20.0 | 14.7 |
| 13 | 64.0 | 0.471 | 0.402 | 0.127 | 0.150 | 20.0 | 15.1 |
| 14 | 64.0 | 0.471 | 0.400 | 0.128 | 0.149 | 19.7 | 15.7 |
| 15 | 64.0 | 0.443 | 0.379 | 0.178 | 0.243 | 19.4 | 16.4 |
| 16 | 64.0 | 0.495 | 0.331 | 0.174 | 0.146 | 18.8 | 17.7 |
| 17 | 64.0 | 0.591 | 0.257 | 0.152 | 0.105 | 18.7 | 18.1 |
| 18 | 64.0 | 0.582 | 0.253 | 0.165 | 0.104 | 18.6 | 18.8 |
| 19 | 64.0 | 0.581 | 0.221 | 0.198 | 0.105 | 17.9 | 19.8 |
| 20 | 64.0 | 0.576 | 0.193 | 0.231 | 0.0951 | 17.9 | 19.8 |
| 21 | 64.0 | 0.575 | 0.148 | 0.277 | 0.0891 | 17.8 | 20.1 |
| 22 | 64.0 | 0.549 | 0.143 | 0.308 | 0.0789 | 18.3 | 19.5 |
| 23 | 64.0 | 0.546 | 0.141 | 0.312 | 0.0681 | 18.9 | 19.5 |
| 24 | 64.0 | 0.503 | 0.121 | 0.375 | 0.0722 | 18.9 | 20.1 |
| 25 | 64.0 | 0.520 | 0.143 | 0.336 | 0.0807 | 18.8 | 21.9 |
| 26 | 64.0 | 0.482 | 0.133 | 0.384 | 0.136 | 17.6 | 24.3 |
| 27 | 64.0 | 0.331 | 0.0622 | 0.607 | 0.862 | 16.3 | 24.6 |

## h. Anomalies

- layers whose output is more than half bypass: [0, 1, 2]
