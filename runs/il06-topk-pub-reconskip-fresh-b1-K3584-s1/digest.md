# Digest: il06-topk-pub-reconskip-fresh-b1-K3584-s1

## a. Header

- run: il06-topk-pub-reconskip-fresh-b1-K3584-s1
- parent: il06-topk-pub-reconskip-fresh-b1-K3584-s42
- git commit: ed7bc704b4
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: seed 1 (data order 1) in place of 42; the published recipe in the form that did better on seed 42
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

On seed 42 this published form was +1.9% against tuned top-k on validation (0.3404 against 0.3339).
Run so that the step 4 comparison has three seeds.

**Predictions**

- validation KL against this seed's tuned top-k (0.3302) within the one-seed noise line of seed 42's difference
  (+1.9%), i.e. the same reading: level
- the same training shape as seed 42: ahead or level in the middle of training, flat or nearly flat at the end

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.47% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.343 against train_kl_window_mean 0.341 over the last 10% of steps (+0.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.341 | 0.330 [+3.4%] | - | 0.340 [+0.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.338 | 0.320 [+5.5%] | - | 0.333 [+1.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.338 | 0.320 [+5.5%] | - | 0.333 [+1.4%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3584 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1500: spike: one training batch at 0.836 nats against a mean of 0.409 before it
- step 1650: spike: one training batch at 1.41 nats against a mean of 0.390 before it
- step 3150: output_share_from_bypass at 90% of its final value
- step 3550: best validation_kl on the probe batch: 0.331 nats
- step 3850: re-mixing matrix at 90% of its final change
- step 3950: bypass matrix at 90% of its final norm
- step 5000: kept set never stops changing (final rate 0.363 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000796)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.97 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 2.90 | 2.88 | 3580 | 1.00 | 0.0152 | 0.000117 |
| 20 | 2.67 | 2.68 | 3580 | 1.00 | 0.0547 | 0.000439 |
| 40 | 2.12 | 2.21 | 3580 | 1.00 | 0.203 | 0.00168 |
| 60 | 1.55 | 1.63 | 3580 | 1.00 | 0.444 | 0.00359 |
| 120 | 0.758 | 0.808 | 3580 | 1.00 | 1.64 | 0.0115 |
| 220 | 0.528 | 0.551 | 3580 | 1.00 | 4.52 | 0.0302 |
| 420 | 0.462 | 0.501 | 3580 | 1.00 | 8.49 | 0.0591 |
| 800 | 0.423 | 0.432 | 3580 | 1.00 | 12.8 | 0.0805 |
| 1450 | 0.394 | 0.409 | 3580 | 1.00 | 17.5 | 0.0952 |
| 2700 | 0.368 | 0.345 | 3580 | 1.00 | 23.3 | 0.111 |
| 5000 | 0.338 | 0.344 | 3580 | 1.00 | 29.9 | 0.127 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.629 | 0.362 | 0.00843 | 0.0764 | 5.63 | 3.24 |
| 1 | 128 | 0.617 | 0.374 | 0.00888 | 0.0488 | 5.60 | 3.35 |
| 2 | 128 | 0.614 | 0.377 | 0.00953 | 0.0508 | 4.18 | 4.08 |
| 3 | 128 | 0.638 | 0.354 | 0.00819 | 0.0416 | 5.31 | 5.03 |
| 4 | 128 | 0.660 | 0.332 | 0.00724 | 0.0302 | 5.23 | 5.66 |
| 5 | 128 | 0.640 | 0.353 | 0.00634 | 0.0279 | 5.29 | 6.07 |
| 6 | 128 | 0.647 | 0.348 | 0.00562 | 0.0221 | 5.27 | 6.60 |
| 7 | 128 | 0.652 | 0.342 | 0.00565 | 0.0172 | 5.34 | 6.63 |
| 8 | 128 | 0.644 | 0.350 | 0.00577 | 0.0148 | 5.25 | 6.75 |
| 9 | 128 | 0.645 | 0.348 | 0.00784 | 0.0121 | 5.39 | 7.19 |
| 10 | 128 | 0.647 | 0.344 | 0.00900 | 0.0115 | 5.61 | 6.79 |
| 11 | 128 | 0.664 | 0.330 | 0.00597 | 0.0113 | 5.90 | 7.69 |
| 12 | 128 | 0.643 | 0.350 | 0.00703 | 0.0118 | 6.24 | 7.85 |
| 13 | 128 | 0.661 | 0.332 | 0.00640 | 0.00963 | 6.18 | 7.56 |
| 14 | 128 | 0.681 | 0.312 | 0.00618 | 0.00982 | 6.14 | 7.14 |
| 15 | 128 | 0.682 | 0.310 | 0.00761 | 0.0113 | 6.36 | 7.59 |
| 16 | 128 | 0.746 | 0.248 | 0.00528 | 0.0178 | 6.25 | 7.75 |
| 17 | 128 | 0.789 | 0.206 | 0.00566 | 0.0115 | 5.88 | 7.11 |
| 18 | 128 | 0.792 | 0.202 | 0.00595 | 0.0129 | 5.83 | 7.38 |
| 19 | 128 | 0.822 | 0.174 | 0.00487 | 0.0186 | 5.98 | 7.74 |
| 20 | 128 | 0.844 | 0.152 | 0.00463 | 0.0144 | 5.66 | 7.48 |
| 21 | 128 | 0.900 | 0.0969 | 0.00267 | 0.0134 | 5.54 | 7.26 |
| 22 | 128 | 0.915 | 0.0825 | 0.00209 | 0.0104 | 5.40 | 7.19 |
| 23 | 128 | 0.918 | 0.0796 | 0.00214 | 0.0106 | 5.43 | 7.19 |
| 24 | 128 | 0.935 | 0.0631 | 0.00159 | 0.0108 | 5.54 | 7.27 |
| 25 | 128 | 0.934 | 0.0643 | 0.00161 | 0.0163 | 5.69 | 7.48 |
| 26 | 128 | 0.935 | 0.0633 | 0.00161 | 0.0223 | 6.03 | 8.15 |
| 27 | 128 | 0.978 | 0.0217 | 0.000406 | 0.0122 | 5.86 | 7.08 |

## h. Anomalies

- layer 0 alone costs 0.0764 nats, 5.30 times the median layer
