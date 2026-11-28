# Digest: il17-topk-rcorr-fresh-b1-lr0.0003-K3584-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr0.0003-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0003-K3584-s42
- git commit: 442ed46a15
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (128 neurons a layer is 2.08% of a layer); 5,000 updates of two half-batches of 2 contexts on 20,000 fresh contexts; the correction at 0.0003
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
- NaN or spike: yes (0 non-finite values, 15 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -7.15% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.558 against train_kl_window_mean 0.606 over the last 10% of steps (-7.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.593 | 0.593 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.544 | 0.544 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.544 | 0.544 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 220: spike: one training batch at 2.48 nats against a mean of 0.863 before it
- step 1350: output_share_from_bypass at 90% of its final value
- step 1700: spike: one training batch at 2.84 nats against a mean of 0.914 before it
- step 2100: bypass matrix at 90% of its final norm
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: spike: one training batch at 2.65 nats against a mean of 0.873 before it
- step 4950: best validation_kl on the probe batch: 0.538 nats
- step 5000: kept set never stops changing (final rate 0.265 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000336)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.41 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.45 | 2.04 | 3580 | 1.00 | 0.674 | 0.00273 |
| 20 | 0.950 | 1.13 | 3580 | 1.00 | 1.56 | 0.00566 |
| 40 | 0.721 | 0.815 | 3580 | 1.00 | 3.01 | 0.00791 |
| 60 | 0.662 | 0.777 | 3580 | 1.00 | 4.65 | 0.00918 |
| 120 | 0.711 | 0.732 | 3580 | 1.00 | 11.4 | 0.0125 |
| 220 | 1.01 | 1.13 | 3580 | 1.00 | 21.3 | 0.0213 |
| 420 | 1.02 | 1.00 | 3580 | 1.00 | 35.1 | 0.0276 |
| 800 | 1.10 | 0.986 | 3580 | 1.00 | 48.5 | 0.0352 |
| 1450 | 0.924 | 0.934 | 3580 | 1.00 | 64.1 | 0.0401 |
| 2700 | 0.753 | 0.800 | 3580 | 1.00 | 79.2 | 0.0437 |
| 5000 | 0.544 | 0.589 | 3580 | 1.00 | 82.8 | 0.0430 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.361 | 0.494 | 0.146 | 0.200 | 12.6 | 11.2 |
| 1 | 128 | 0.409 | 0.407 | 0.184 | 0.117 | 12.8 | 9.25 |
| 2 | 128 | 0.511 | 0.367 | 0.121 | 0.135 | 13.8 | 9.10 |
| 3 | 128 | 0.507 | 0.309 | 0.184 | 0.118 | 12.8 | 9.32 |
| 4 | 128 | 0.593 | 0.292 | 0.114 | 0.103 | 13.8 | 9.54 |
| 5 | 128 | 0.626 | 0.279 | 0.0955 | 0.0817 | 13.5 | 9.58 |
| 6 | 128 | 0.646 | 0.266 | 0.0875 | 0.0792 | 14.9 | 9.97 |
| 7 | 128 | 0.632 | 0.266 | 0.101 | 0.0795 | 14.6 | 10.3 |
| 8 | 128 | 0.646 | 0.253 | 0.101 | 0.0568 | 15.0 | 10.5 |
| 9 | 128 | 0.631 | 0.226 | 0.143 | 0.0691 | 14.4 | 10.9 |
| 10 | 128 | 0.597 | 0.184 | 0.219 | 0.0530 | 14.7 | 11.3 |
| 11 | 128 | 0.675 | 0.198 | 0.127 | 0.0417 | 14.8 | 11.7 |
| 12 | 128 | 0.683 | 0.197 | 0.120 | 0.0425 | 15.3 | 12.1 |
| 13 | 128 | 0.685 | 0.196 | 0.119 | 0.0339 | 15.8 | 12.5 |
| 14 | 128 | 0.707 | 0.176 | 0.117 | 0.0352 | 15.6 | 12.8 |
| 15 | 128 | 0.693 | 0.153 | 0.154 | 0.0398 | 15.7 | 13.6 |
| 16 | 128 | 0.748 | 0.103 | 0.149 | 0.0557 | 16.1 | 14.3 |
| 17 | 128 | 0.742 | 0.0879 | 0.170 | 0.0379 | 16.0 | 14.6 |
| 18 | 128 | 0.756 | 0.0753 | 0.169 | 0.0354 | 16.3 | 15.0 |
| 19 | 128 | 0.772 | 0.0537 | 0.174 | 0.0472 | 16.1 | 15.4 |
| 20 | 128 | 0.720 | 0.0450 | 0.235 | 0.0452 | 17.5 | 17.3 |
| 21 | 128 | 0.710 | 0.0367 | 0.254 | 0.0451 | 17.9 | 17.7 |
| 22 | 128 | 0.662 | 0.0342 | 0.304 | 0.0418 | 18.3 | 18.3 |
| 23 | 128 | 0.624 | 0.0355 | 0.341 | 0.0370 | 18.7 | 18.4 |
| 24 | 128 | 0.525 | 0.0255 | 0.450 | 0.0418 | 18.2 | 18.6 |
| 25 | 128 | 0.524 | 0.0252 | 0.451 | 0.0500 | 18.6 | 18.9 |
| 26 | 128 | 0.375 | 0.0202 | 0.604 | 0.204 | 17.4 | 19.1 |
| 27 | 128 | 0.389 | 0.0108 | 0.600 | 0.774 | 13.8 | 18.4 |

## h. Anomalies

- layer 27 alone costs 0.774 nats, 14.6 times the median layer
