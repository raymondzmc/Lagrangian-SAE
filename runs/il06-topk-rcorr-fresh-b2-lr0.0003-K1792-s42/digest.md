# Digest: il06-topk-rcorr-fresh-b2-lr0.0003-K1792-s42

## a. Header

- run: il06-topk-rcorr-fresh-b2-lr0.0003-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0003-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 10000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the baseline at 64 a layer on the extended token file, 2 times 40,000 contexts (20.4M tokens), each read once; the correction at 0.0003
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
- NaN or spike: yes (0 non-finite values, 3 of 239 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.38% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.443 against train_kl_window_mean 0.446 over the last 10% of steps (-0.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.441 | 0.441 [+0.0%] | 0.989 [-55.4%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.439 | 0.439 [+0.0%] | 0.961 [-54.3%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.439 | 0.439 [+0.0%] | 0.957 [-54.1%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | 1763 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 10000 | 10000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 310: spike: one training batch at 2.78 nats against a mean of 0.929 before it
- step 3400: spike: one training batch at 1.45 nats against a mean of 0.671 before it
- step 3850: output_share_from_bypass at 90% of its final value
- step 4450: re-mixing matrix at 90% of its final change
- step 4500: bypass matrix at 90% of its final norm
- step 6100: spike: one training batch at 1.16 nats against a mean of 0.558 before it
- step 9850: best validation_kl on the probe batch: 0.434 nats
- step 10000: kept set never stops changing (final rate 0.215 per 100 steps)
- step 10000: correction never stops changing (final ratio 0.000260)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 1.96 | 2.07 | 1790 | 1.00 | 0.409 | 0.00785 |
| 20 | 1.15 | 1.38 | 1790 | 1.00 | 0.975 | 0.0167 |
| 40 | 0.880 | 0.954 | 1790 | 1.00 | 1.92 | 0.0229 |
| 80 | 0.777 | 0.844 | 1790 | 1.00 | 3.96 | 0.0293 |
| 160 | 0.806 | 0.813 | 1790 | 1.00 | 9.45 | 0.0429 |
| 320 | 1.29 | 1.37 | 1790 | 1.00 | 17.8 | 0.0726 |
| 650 | 0.764 | 0.795 | 1790 | 1.00 | 24.9 | 0.0848 |
| 1250 | 0.716 | 0.738 | 1790 | 1.00 | 33.3 | 0.0972 |
| 2500 | 0.734 | 0.715 | 1790 | 1.00 | 48.3 | 0.118 |
| 5000 | 0.596 | 0.597 | 1790 | 1.00 | 63.6 | 0.137 |
| 10000 | 0.439 | 0.445 | 1790 | 1.00 | 68.2 | 0.145 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.285 | 0.595 | 0.120 | 0.261 | 12.8 | 8.45 |
| 1 | 64.0 | 0.356 | 0.509 | 0.136 | 0.222 | 12.6 | 8.07 |
| 2 | 64.0 | 0.380 | 0.491 | 0.129 | 0.266 | 13.1 | 8.17 |
| 3 | 64.0 | 0.453 | 0.426 | 0.121 | 0.195 | 13.1 | 8.64 |
| 4 | 64.0 | 0.521 | 0.384 | 0.0942 | 0.187 | 12.9 | 8.92 |
| 5 | 64.0 | 0.493 | 0.401 | 0.107 | 0.210 | 13.5 | 8.84 |
| 6 | 64.0 | 0.529 | 0.396 | 0.0744 | 0.235 | 13.8 | 8.98 |
| 7 | 64.0 | 0.537 | 0.366 | 0.0966 | 0.148 | 13.8 | 8.94 |
| 8 | 64.0 | 0.531 | 0.371 | 0.0984 | 0.173 | 13.8 | 8.89 |
| 9 | 64.0 | 0.522 | 0.354 | 0.124 | 0.157 | 13.0 | 9.02 |
| 10 | 64.0 | 0.491 | 0.334 | 0.175 | 0.153 | 12.8 | 9.32 |
| 11 | 64.0 | 0.516 | 0.354 | 0.129 | 0.130 | 12.9 | 9.54 |
| 12 | 64.0 | 0.512 | 0.345 | 0.143 | 0.110 | 13.0 | 9.71 |
| 13 | 64.0 | 0.521 | 0.349 | 0.131 | 0.116 | 13.1 | 10.00 |
| 14 | 64.0 | 0.527 | 0.339 | 0.134 | 0.103 | 13.0 | 10.3 |
| 15 | 64.0 | 0.500 | 0.316 | 0.184 | 0.142 | 12.8 | 10.9 |
| 16 | 64.0 | 0.552 | 0.274 | 0.174 | 0.110 | 12.4 | 11.6 |
| 17 | 64.0 | 0.641 | 0.207 | 0.152 | 0.0812 | 12.7 | 11.9 |
| 18 | 64.0 | 0.635 | 0.200 | 0.165 | 0.0680 | 12.6 | 12.4 |
| 19 | 64.0 | 0.633 | 0.175 | 0.192 | 0.0762 | 12.3 | 13.1 |
| 20 | 64.0 | 0.624 | 0.152 | 0.224 | 0.0668 | 12.4 | 13.3 |
| 21 | 64.0 | 0.621 | 0.115 | 0.264 | 0.0633 | 12.3 | 13.5 |
| 22 | 64.0 | 0.590 | 0.108 | 0.302 | 0.0526 | 12.7 | 13.3 |
| 23 | 64.0 | 0.591 | 0.106 | 0.303 | 0.0470 | 13.2 | 13.4 |
| 24 | 64.0 | 0.543 | 0.0910 | 0.366 | 0.0510 | 13.3 | 13.9 |
| 25 | 64.0 | 0.549 | 0.102 | 0.348 | 0.0568 | 13.4 | 14.9 |
| 26 | 64.0 | 0.524 | 0.0946 | 0.381 | 0.0946 | 12.6 | 16.1 |
| 27 | 64.0 | 0.347 | 0.0501 | 0.603 | 0.498 | 10.8 | 15.9 |

## h. Anomalies

- layers whose output is more than half bypass: [0, 1]
