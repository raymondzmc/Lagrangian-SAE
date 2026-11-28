# Digest: il06-joint-fresh-b2-lr0.0003-K1792-s42

## a. Header

- run: il06-joint-fresh-b2-lr0.0003-K1792-s42
- parent: il06-joint-fresh-b1-lr0.0003-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 10000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm (thresholds at 0.1, the multiplier) at 64 a layer on the extended token file, 2 times 40,000 contexts, each read once; the correction at 0.0003
- config diff from the parent:
  - optim.train_contexts: 40000 -> 80000
  - trainable.mask.average_from_step: 4750 -> 9500

## b. Hypothesis and predictions

**Hypothesis**

Part B4: the joint arm's learning curve beside the baseline's at the same rate and budget. At 5,000 steps on the old text it led the baseline by 12.7% at 1e-4.

**Predictions**

- compare with il06-topk-rcorr-fresh-b2-lr0.0003-K1792-s42 at matched tokens along the run and at its end
- the lead at the end of the run: if it shrinks as the budget grows, the 5,000-step ordering was partly the baseline's slower start; if it holds, the selection is worth it at convergence
- the count ends within 1% of K; validation not above training by more than 2%
- its final slope beside the baseline's: at 5,000 steps it was -1.5% against -2.9%

## c. Health flags

- reached the count: no (active_count 1772 against K 1792, -1.1%)
- NaN or spike: yes (0 non-finite values, 9 of 239 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.10% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.401 against train_kl_window_mean 0.416 over the last 10% of steps (-3.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.409 | 0.441 [-7.2%] | 0.989 [-58.7%] | 0.379 [+7.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.397 | 0.439 [-9.5%] | 0.961 [-58.7%] | 0.363 [+9.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.399 | 0.439 [-9.1%] | 0.957 [-58.3%] | 0.362 [+10.3%] |
| active_count, final step (neurons per token; nearer K is better) | 1772 | 1792 | 1763 | 1782 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 10000 | 10000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 430: spike: one training batch at 1.91 nats against a mean of 0.783 before it
- step 3100: selection numbers at 90% of their final movement
- step 4100: output_share_from_bypass at 90% of its final value
- step 4650: re-mixing matrix at 90% of its final change
- step 4800: bypass matrix at 90% of its final norm
- step 7000: spike: one training batch at 1.33 nats against a mean of 0.482 before it
- step 7600: spike: one training batch at 2.39 nats against a mean of 0.468 before it
- step 9850: best validation_kl on the probe batch: 0.393 nats
- step 10000: active_count never settles within 1% of K
- step 10000: multiplier within 1% of its final value (0.0363) from here on
- step 10000: kept set never stops changing (final rate 0.219 per 100 steps)
- step 10000: correction never stops changing (final ratio 0.000219)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 | 0 |
| 10 | 2.72 | 3.34 | 4520 | 2.22 | 0.00543 | 0.191 | 0.385 | 0.00850 |
| 20 | 1.38 | 1.76 | 4490 | 4.04 | 0.0232 | 0.200 | 0.924 | 0.0173 |
| 40 | 0.934 | 0.992 | 3350 | 5.76 | 0.117 | 0.255 | 1.86 | 0.0238 |
| 80 | 0.880 | 0.933 | 1700 | 6.07 | 0.407 | 0.312 | 3.66 | 0.0333 |
| 160 | 0.831 | 0.819 | 1720 | 5.75 | 0.568 | 0.351 | 9.04 | 0.0483 |
| 320 | 0.901 | 0.898 | 1700 | 4.97 | 0.701 | 0.372 | 13.6 | 0.0584 |
| 650 | 0.680 | 0.702 | 1720 | 3.36 | 0.887 | 0.394 | 20.6 | 0.0697 |
| 1250 | 0.685 | 0.705 | 1700 | 1.19 | 1.07 | 0.410 | 29.7 | 0.0869 |
| 2500 | 0.628 | 0.631 | 1750 | 0.209 | 1.30 | 0.419 | 43.4 | 0.108 |
| 5000 | 0.537 | 0.553 | 1750 | 0.0497 | 1.53 | 0.412 | 59.4 | 0.132 |
| 10000 | 0.399 | 0.415 | 1770 | 0.0363 | 1.55 | 0.400 | 64.5 | 0.140 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 56.1 | 0.274 | 0.590 | 0.136 | 0.281 | 0.534 | 10.8 | 7.36 |
| 1 | 29.5 | 0.326 | 0.524 | 0.150 | 0.215 | 1.31 | 11.8 | 7.59 |
| 2 | 30.1 | 0.348 | 0.515 | 0.137 | 0.214 | 1.24 | 12.6 | 7.92 |
| 3 | 28.4 | 0.437 | 0.437 | 0.126 | 0.186 | 1.33 | 12.5 | 8.20 |
| 4 | 30.6 | 0.515 | 0.389 | 0.0957 | 0.172 | 1.40 | 12.3 | 8.34 |
| 5 | 35.5 | 0.478 | 0.404 | 0.118 | 0.164 | 1.31 | 12.8 | 8.21 |
| 6 | 38.5 | 0.518 | 0.403 | 0.0788 | 0.160 | 1.29 | 13.2 | 8.42 |
| 7 | 34.4 | 0.523 | 0.378 | 0.0992 | 0.108 | 1.31 | 13.1 | 8.42 |
| 8 | 36.2 | 0.516 | 0.379 | 0.105 | 0.103 | 1.21 | 13.0 | 8.34 |
| 9 | 35.1 | 0.499 | 0.365 | 0.136 | 0.0983 | 1.17 | 12.5 | 8.63 |
| 10 | 37.6 | 0.467 | 0.342 | 0.190 | 0.0976 | 1.19 | 12.1 | 9.01 |
| 11 | 38.3 | 0.483 | 0.376 | 0.141 | 0.0742 | 1.26 | 12.7 | 9.38 |
| 12 | 37.2 | 0.478 | 0.367 | 0.155 | 0.0632 | 1.28 | 12.6 | 9.44 |
| 13 | 36.3 | 0.479 | 0.378 | 0.144 | 0.0618 | 1.28 | 12.6 | 9.75 |
| 14 | 44.0 | 0.499 | 0.354 | 0.148 | 0.0691 | 1.36 | 12.7 | 9.99 |
| 15 | 44.5 | 0.459 | 0.331 | 0.210 | 0.0992 | 1.37 | 12.5 | 10.6 |
| 16 | 65.3 | 0.543 | 0.274 | 0.184 | 0.0916 | 1.32 | 12.0 | 11.2 |
| 17 | 63.5 | 0.635 | 0.210 | 0.155 | 0.0747 | 1.48 | 12.1 | 11.5 |
| 18 | 84.4 | 0.639 | 0.200 | 0.161 | 0.0693 | 1.65 | 12.4 | 12.2 |
| 19 | 110 | 0.659 | 0.165 | 0.175 | 0.0697 | 1.67 | 11.9 | 12.8 |
| 20 | 104 | 0.655 | 0.145 | 0.201 | 0.0573 | 1.85 | 11.8 | 13.0 |
| 21 | 111 | 0.650 | 0.110 | 0.241 | 0.0545 | 2.32 | 11.7 | 13.1 |
| 22 | 91.3 | 0.625 | 0.106 | 0.269 | 0.0451 | 2.83 | 11.9 | 12.8 |
| 23 | 79.2 | 0.620 | 0.0997 | 0.280 | 0.0397 | 3.43 | 12.2 | 12.7 |
| 24 | 88.5 | 0.558 | 0.0857 | 0.357 | 0.0416 | 3.50 | 12.1 | 13.0 |
| 25 | 106 | 0.582 | 0.0926 | 0.326 | 0.0376 | 3.31 | 12.1 | 13.7 |
| 26 | 156 | 0.583 | 0.0785 | 0.338 | 0.0617 | 2.92 | 11.3 | 14.5 |
| 27 | 120 | 0.357 | 0.0392 | 0.604 | 0.426 | 3.49 | 9.46 | 14.8 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.497
- layers whose output is more than half bypass: [0, 1, 2]
