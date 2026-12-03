# Digest: il06-topk-pub-reconskip-fresh-b4-K1792-s42

## a. Header

- run: il06-topk-pub-reconskip-fresh-b4-K1792-s42
- parent: il06-topk-pub-reconskip-fresh-b1-K1792-s42
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 20000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 160,000 contexts in place of 40,000 (four times the budget, fresh text read once), the published recipe otherwise as its 40,000-context run
- config diff from the parent:
  - optim.train_contexts: 40000 -> 160000

## b. Hypothesis and predictions

**Hypothesis**

The published recipe has no learning-rate decay, so it may gain more from longer training than a cosine schedule does, or less (it ends at the full rate, noisier). Our tuned top-k at 64 a layer went from 0.4282 (40,000 contexts) to 0.3491 (160,000) on test, 18% lower.

**Predictions**

- validation KL 10% to 20% below its own 40,000-context run
- still at or above our tuned top-k at 160,000 contexts (0.349 on test, its validation number in that run's final.json)
- training KL still falling over the last 10% of steps

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 439 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.32% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.383 against train_kl_window_mean 0.383 over the last 10% of steps (+0.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.383 | 0.351 [+9.1%] | - | 0.428 [-10.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.375 | 0.343 [+9.4%] | - | 0.415 [-9.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.375 | 0.343 [+9.4%] | - | 0.415 [-9.5%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 20000 | 20000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2400: spike: one training batch at 1.13 nats against a mean of 0.476 before it
- step 7850: spike: one training batch at 1.09 nats against a mean of 0.415 before it
- step 12550: output_share_from_bypass at 90% of its final value
- step 12750: best validation_kl on the probe batch: 0.364 nats
- step 14250: re-mixing matrix at 90% of its final change
- step 15500: bypass matrix at 90% of its final norm
- step 20000: kept set never stops changing (final rate 0.359 per 100 steps)
- step 20000: correction never stops changing (final ratio 0.000746)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.63 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 5.28 | 5.04 | 1790 | 1.00 | 0.0137 | 0.000120 |
| 20 | 4.86 | 4.76 | 1790 | 1.00 | 0.0533 | 0.000455 |
| 50 | 3.20 | 3.37 | 1790 | 1.00 | 0.299 | 0.00255 |
| 100 | 1.63 | 1.76 | 1790 | 1.00 | 1.09 | 0.00905 |
| 210 | 0.781 | 0.802 | 1790 | 1.00 | 4.20 | 0.0319 |
| 450 | 0.619 | 0.637 | 1790 | 1.00 | 9.10 | 0.0711 |
| 950 | 0.529 | 0.547 | 1790 | 1.00 | 14.7 | 0.103 |
| 2050 | 0.476 | 0.480 | 1790 | 1.00 | 22.1 | 0.127 |
| 4350 | 0.422 | 0.435 | 1790 | 1.00 | 31.2 | 0.154 |
| 9350 | 0.386 | 0.396 | 1790 | 1.00 | 42.6 | 0.182 |
| 20000 | 0.375 | 0.387 | 1790 | 1.00 | 54.9 | 0.217 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.572 | 0.390 | 0.0374 | 0.0798 | 10.3 | 3.75 |
| 1 | 64.0 | 0.558 | 0.419 | 0.0232 | 0.0505 | 9.57 | 3.81 |
| 2 | 64.0 | 0.564 | 0.409 | 0.0265 | 0.0676 | 6.56 | 4.66 |
| 3 | 64.0 | 0.589 | 0.391 | 0.0199 | 0.0454 | 8.44 | 6.00 |
| 4 | 64.0 | 0.613 | 0.373 | 0.0136 | 0.0349 | 8.33 | 7.01 |
| 5 | 64.0 | 0.577 | 0.407 | 0.0155 | 0.0326 | 8.50 | 7.57 |
| 6 | 64.0 | 0.584 | 0.404 | 0.0122 | 0.0264 | 8.25 | 8.36 |
| 7 | 64.0 | 0.591 | 0.398 | 0.0110 | 0.0196 | 8.64 | 8.61 |
| 8 | 64.0 | 0.585 | 0.405 | 0.0107 | 0.0168 | 8.22 | 8.48 |
| 9 | 64.0 | 0.581 | 0.409 | 0.00935 | 0.0146 | 8.94 | 9.45 |
| 10 | 64.0 | 0.552 | 0.438 | 0.00925 | 0.0152 | 10.4 | 10.3 |
| 11 | 64.0 | 0.557 | 0.437 | 0.00670 | 0.0134 | 11.2 | 12.5 |
| 12 | 64.0 | 0.514 | 0.478 | 0.00787 | 0.0143 | 12.4 | 13.3 |
| 13 | 64.0 | 0.541 | 0.452 | 0.00739 | 0.0123 | 12.0 | 12.3 |
| 14 | 64.0 | 0.548 | 0.445 | 0.00756 | 0.0116 | 12.2 | 12.8 |
| 15 | 64.0 | 0.539 | 0.452 | 0.00850 | 0.0131 | 12.6 | 14.0 |
| 16 | 64.0 | 0.514 | 0.480 | 0.00665 | 0.0197 | 13.5 | 19.1 |
| 17 | 64.0 | 0.687 | 0.307 | 0.00673 | 0.0144 | 11.2 | 15.5 |
| 18 | 64.0 | 0.673 | 0.320 | 0.00686 | 0.0168 | 11.1 | 17.6 |
| 19 | 64.0 | 0.680 | 0.314 | 0.00632 | 0.0253 | 11.7 | 20.6 |
| 20 | 64.0 | 0.717 | 0.277 | 0.00636 | 0.0210 | 10.4 | 18.9 |
| 21 | 64.0 | 0.784 | 0.211 | 0.00472 | 0.0211 | 10.2 | 19.1 |
| 22 | 64.0 | 0.823 | 0.173 | 0.00420 | 0.0187 | 9.51 | 17.3 |
| 23 | 64.0 | 0.834 | 0.162 | 0.00438 | 0.0187 | 9.46 | 16.7 |
| 24 | 64.0 | 0.855 | 0.141 | 0.00357 | 0.0190 | 9.75 | 17.8 |
| 25 | 64.0 | 0.846 | 0.150 | 0.00389 | 0.0273 | 10.3 | 20.6 |
| 26 | 64.0 | 0.825 | 0.171 | 0.00412 | 0.0364 | 11.5 | 25.6 |
| 27 | 64.0 | 0.947 | 0.0520 | 0.000953 | 0.0283 | 11.6 | 19.5 |

## h. Anomalies

- none flagged
