# Digest: il17-topk-pub-recon-fresh-b1-K1792-s1

## a. Header

- run: il17-topk-pub-recon-fresh-b1-K1792-s1
- parent: il17-topk-pub-recon-fresh-b1-K1792-s42
- git commit: ed7bc704b4
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon
- change from the parent: seed 1 (data order 1) in place of 42; the published recipe in the form that did better on seed 42
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

On seed 42 this published form was +7.8% against tuned top-k on validation (0.5910 against 0.5480).
Run so that the step 4 comparison has three seeds.

**Predictions**

- validation KL against this seed's tuned top-k (0.5688) within the one-seed noise line of seed 42's difference
  (+7.8%), i.e. the same reading: worse
- the same training shape as seed 42: ahead or level in the middle of training, flat or nearly flat at the end

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.13% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.555 against train_kl_window_mean 0.593 over the last 10% of steps (-6.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.591 | 0.569 [+4.0%] | - | 0.591 [+0.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.547 | 0.551 [-0.7%] | - | 0.567 [-3.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.547 | 0.551 [-0.7%] | - | 0.567 [-3.5%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 117497856 | 234938368 | - | 117497856 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 3900: spike: one training batch at 1.17 nats against a mean of 0.582 before it
- step 3950: re-mixing matrix at 90% of its final change
- step 4500: spike: one training batch at 1.23 nats against a mean of 0.605 before it
- step 4850: best validation_kl on the probe batch: 0.543 nats
- step 5000: kept set never stops changing (final rate 0.310 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000756)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.51 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 5.51 | 5.72 | 1790 | 1.00 | 0.0279 | 0 |
| 20 | 5.28 | 5.31 | 1790 | 1.00 | 0.105 | 0 |
| 40 | 4.88 | 4.94 | 1790 | 1.00 | 0.396 | 0 |
| 60 | 4.44 | 4.70 | 1790 | 1.00 | 0.874 | 0 |
| 120 | 2.90 | 2.83 | 1790 | 1.00 | 2.87 | 0 |
| 220 | 1.35 | 1.48 | 1790 | 1.00 | 8.23 | 0 |
| 420 | 0.854 | 0.876 | 1790 | 1.00 | 16.8 | 0 |
| 800 | 0.678 | 0.754 | 1790 | 1.00 | 26.3 | 0 |
| 1450 | 0.650 | 0.685 | 1790 | 1.00 | 36.9 | 0 |
| 2700 | 0.597 | 0.621 | 1790 | 1.00 | 50.7 | 0 |
| 5000 | 0.547 | 0.593 | 1790 | 1.00 | 67.1 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start |
|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.941 | 0 | 0.0594 | 0.0638 | 13.1 |
| 1 | 64.0 | 0.917 | 0 | 0.0832 | 0.0489 | 13.3 |
| 2 | 64.0 | 0.930 | 0 | 0.0702 | 0.0797 | 7.54 |
| 3 | 64.0 | 0.937 | 0 | 0.0633 | 0.0638 | 13.2 |
| 4 | 64.0 | 0.952 | 0 | 0.0481 | 0.0639 | 13.0 |
| 5 | 64.0 | 0.959 | 0 | 0.0409 | 0.0603 | 13.2 |
| 6 | 64.0 | 0.966 | 0 | 0.0341 | 0.0512 | 13.2 |
| 7 | 64.0 | 0.966 | 0 | 0.0341 | 0.0449 | 13.2 |
| 8 | 64.0 | 0.970 | 0 | 0.0304 | 0.0355 | 13.3 |
| 9 | 64.0 | 0.972 | 0 | 0.0283 | 0.0325 | 13.3 |
| 10 | 64.0 | 0.966 | 0 | 0.0342 | 0.0328 | 13.4 |
| 11 | 64.0 | 0.977 | 0 | 0.0231 | 0.0285 | 13.3 |
| 12 | 64.0 | 0.974 | 0 | 0.0263 | 0.0279 | 13.3 |
| 13 | 64.0 | 0.977 | 0 | 0.0234 | 0.0219 | 13.3 |
| 14 | 64.0 | 0.979 | 0 | 0.0214 | 0.0210 | 13.2 |
| 15 | 64.0 | 0.981 | 0 | 0.0187 | 0.0225 | 13.3 |
| 16 | 64.0 | 0.992 | 0 | 0.00823 | 0.0414 | 13.2 |
| 17 | 64.0 | 0.993 | 0 | 0.00694 | 0.0212 | 12.8 |
| 18 | 64.0 | 0.993 | 0 | 0.00708 | 0.0231 | 12.7 |
| 19 | 64.0 | 0.997 | 0 | 0.00302 | 0.0309 | 12.6 |
| 20 | 64.0 | 0.998 | 0 | 0.00185 | 0.0252 | 12.2 |
| 21 | 64.0 | 0.999 | 0 | 0.00133 | 0.0241 | 12.2 |
| 22 | 64.0 | 0.999 | 0 | 0.00103 | 0.0214 | 12.0 |
| 23 | 64.0 | 0.999 | 0 | 0.000998 | 0.0188 | 12.0 |
| 24 | 64.0 | 0.999 | 0 | 0.000767 | 0.0229 | 12.1 |
| 25 | 64.0 | 0.999 | 0 | 0.00102 | 0.0299 | 12.4 |
| 26 | 64.0 | 0.999 | 0 | 0.000524 | 0.0398 | 12.5 |
| 27 | 64.0 | 1.000 | 0 | 0.000110 | 0.0502 | 10.9 |

## h. Anomalies

- none flagged
