# Digest: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: 442ed46a15
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (128 neurons a layer is 2.08% of a layer); 5,000 updates of two half-batches of 2 contexts on 20,000 fresh contexts; the correction at 3e-05
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64

## b. Hypothesis and predictions

**Hypothesis**

Set-up check on the second model (the skill: again whenever the model changes): the baseline's three-value grid. No new method. On 26 Nov the baseline's chosen rate on this model was 1e-4 at 1% and 1e-5 at 5% and 10%.

**Predictions**

- 1e-4 is the best of the three, as on Qwen3-0.6B; if 3e-5 is best the grid is extended down by one value
- still improving at the end (under-trained), as every run on Qwen3-0.6B
- validation not above training by more than 2% (fresh text)

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.09% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.386 against train_kl_window_mean 0.409 over the last 10% of steps (-5.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.405 | 0.405 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.380 | 0.380 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.380 | 0.380 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2100: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3650: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.375 nats
- step 5000: kept set never stops changing (final rate 0.243 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.41 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 2.00 | 2.61 | 3580 | 1.00 | 0.0823 | 0.000466 |
| 20 | 1.62 | 2.08 | 3580 | 1.00 | 0.234 | 0.00130 |
| 40 | 1.09 | 1.29 | 3580 | 1.00 | 0.513 | 0.00261 |
| 60 | 0.842 | 1.05 | 3580 | 1.00 | 0.755 | 0.00359 |
| 120 | 0.674 | 0.710 | 3580 | 1.00 | 1.38 | 0.00511 |
| 220 | 0.589 | 0.674 | 3580 | 1.00 | 2.17 | 0.00626 |
| 420 | 0.542 | 0.561 | 3580 | 1.00 | 3.29 | 0.00756 |
| 800 | 0.485 | 0.519 | 3580 | 1.00 | 4.92 | 0.00905 |
| 1450 | 0.452 | 0.483 | 3580 | 1.00 | 6.93 | 0.0104 |
| 2700 | 0.425 | 0.439 | 3580 | 1.00 | 9.02 | 0.0118 |
| 5000 | 0.380 | 0.404 | 3580 | 1.00 | 9.76 | 0.0125 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.630 | 0.118 | 0.252 | 0.0437 | 0.647 | 0.640 |
| 1 | 128 | 0.485 | 0.118 | 0.397 | 0.0390 | 1.14 | 1.08 |
| 2 | 128 | 0.620 | 0.125 | 0.255 | 0.0515 | 1.43 | 1.15 |
| 3 | 128 | 0.539 | 0.0983 | 0.363 | 0.0513 | 1.40 | 1.26 |
| 4 | 128 | 0.662 | 0.114 | 0.225 | 0.0504 | 1.60 | 1.27 |
| 5 | 128 | 0.725 | 0.107 | 0.168 | 0.0497 | 1.46 | 1.27 |
| 6 | 128 | 0.755 | 0.105 | 0.139 | 0.0452 | 1.69 | 1.35 |
| 7 | 128 | 0.741 | 0.104 | 0.154 | 0.0399 | 1.64 | 1.39 |
| 8 | 128 | 0.760 | 0.0972 | 0.143 | 0.0326 | 1.72 | 1.40 |
| 9 | 128 | 0.717 | 0.0867 | 0.197 | 0.0304 | 1.65 | 1.47 |
| 10 | 128 | 0.626 | 0.0657 | 0.308 | 0.0301 | 1.69 | 1.50 |
| 11 | 128 | 0.745 | 0.0730 | 0.182 | 0.0241 | 1.64 | 1.51 |
| 12 | 128 | 0.764 | 0.0764 | 0.159 | 0.0234 | 1.67 | 1.55 |
| 13 | 128 | 0.765 | 0.0742 | 0.160 | 0.0172 | 1.69 | 1.57 |
| 14 | 128 | 0.786 | 0.0673 | 0.146 | 0.0162 | 1.66 | 1.60 |
| 15 | 128 | 0.741 | 0.0646 | 0.194 | 0.0181 | 1.76 | 1.73 |
| 16 | 128 | 0.809 | 0.0384 | 0.152 | 0.0264 | 1.96 | 1.80 |
| 17 | 128 | 0.746 | 0.0290 | 0.225 | 0.0147 | 2.02 | 1.79 |
| 18 | 128 | 0.753 | 0.0247 | 0.222 | 0.0148 | 1.98 | 1.85 |
| 19 | 128 | 0.761 | 0.0166 | 0.223 | 0.0185 | 2.00 | 1.88 |
| 20 | 128 | 0.698 | 0.0131 | 0.289 | 0.0132 | 2.24 | 2.16 |
| 21 | 128 | 0.699 | 0.0103 | 0.291 | 0.0111 | 2.32 | 2.23 |
| 22 | 128 | 0.662 | 0.00850 | 0.330 | 0.00954 | 2.37 | 2.34 |
| 23 | 128 | 0.668 | 0.00779 | 0.324 | 0.00883 | 2.44 | 2.33 |
| 24 | 128 | 0.587 | 0.00569 | 0.407 | 0.0116 | 2.35 | 2.34 |
| 25 | 128 | 0.592 | 0.00474 | 0.404 | 0.0182 | 2.38 | 2.40 |
| 26 | 128 | 0.475 | 0.00369 | 0.521 | 0.0257 | 2.24 | 2.43 |
| 27 | 128 | 0.399 | 0.00111 | 0.600 | 0.0257 | 1.58 | 2.29 |

## h. Anomalies

- none flagged
