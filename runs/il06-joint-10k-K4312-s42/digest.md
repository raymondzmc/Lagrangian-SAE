# Digest: il06-joint-10k-K4312-s42

## a. Header

- run: il06-joint-10k-K4312-s42
- parent: il06-joint-K4312-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 10000 steps; mask kind threshold; correction recon_skip
- change from the parent: 10,000 steps in place of 5,000 (a second pass over the 40,000 training contexts)
- config diff from the parent:
  - optim.repeat: False -> True
  - optim.train_contexts: 40000 -> 80000
  - trainable.mask.average_from_step: 4750 -> 9500
  - trainable.mask.units: (absent) -> neuron

## b. Hypothesis and predictions

**Hypothesis**

E: does the joint arm's lead over the baseline change when both train twice as long? Compare with il06-topk-rcorr-10k-K4312-s42.

**Predictions**

- more than 5% below the 5,000-step joint arm's 0.297
- lead over the 10,000-step baseline: wider than 4% if the thresholds need longer than the correction, narrower if the baseline gains more from length
- kept_share_inside_own_count_topk above the 5,000-step run's 0.758 (F: the drift towards magnitude ranking continues)

## c. Health flags

- reached the count: yes (active_count 4296 against K 4312, -0.4%)
- NaN or spike: yes (0 non-finite values, 18 of 239 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.80% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.264 against train_kl_window_mean 0.245 over the last 10% of steps (+7.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.274 | 0.285 [-3.8%] | 0.611 [-55.1%] | 0.297 [-7.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.263 | 0.272 [-3.5%] | 0.590 [-55.5%] | 0.289 [-9.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.261 | 0.272 [-3.9%] | 0.600 [-56.4%] | 0.289 [-9.6%] |
| active_count, final step (neurons per token; nearer K is better) | 4296 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 10000 | 10000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1050: spike: one training batch at 2.44 nats against a mean of 0.440 before it
- step 2800: selection numbers at 90% of their final movement
- step 3550: output_share_from_bypass at 90% of its final value
- step 3700: spike: one training batch at 1.30 nats against a mean of 0.396 before it
- step 4200: re-mixing matrix at 90% of its final change
- step 4250: bypass matrix at 90% of its final norm
- step 6350: spike: one training batch at 1.09 nats against a mean of 0.289 before it
- step 9750: best validation_kl on the probe batch: 0.258 nats
- step 9850: active_count within 1% of K from here on
- step 10000: multiplier within 1% of its final value (0.0371) from here on
- step 10000: kept set never stops changing (final rate 0.181 per 100 steps)
- step 10000: correction never stops changing (final ratio 0.000115)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.56 | - | 4420 | - | 0 | 0.292 | 0 | 0 |
| 10 | 1.94 | 2.20 | 7280 | 0.762 | 0.00734 | 0.283 | 0.170 | 0.00396 |
| 20 | 1.10 | 1.35 | 6670 | 1.31 | 0.0220 | 0.301 | 0.406 | 0.00833 |
| 40 | 0.711 | 0.790 | 5810 | 2.06 | 0.0902 | 0.349 | 0.821 | 0.0136 |
| 80 | 0.595 | 0.614 | 4010 | 1.98 | 0.289 | 0.414 | 1.55 | 0.0185 |
| 160 | 0.500 | 0.526 | 4020 | 1.66 | 0.373 | 0.440 | 3.09 | 0.0234 |
| 320 | 0.442 | 0.467 | 4180 | 1.31 | 0.501 | 0.467 | 5.10 | 0.0284 |
| 650 | 0.439 | 0.451 | 4240 | 0.642 | 0.702 | 0.482 | 8.43 | 0.0372 |
| 1250 | 0.451 | 0.497 | 4210 | 0.265 | 0.917 | 0.490 | 12.8 | 0.0472 |
| 2500 | 0.389 | 0.396 | 4320 | 0.140 | 1.15 | 0.470 | 17.0 | 0.0579 |
| 5000 | 0.349 | 0.367 | 4280 | 0.0955 | 1.38 | 0.472 | 22.7 | 0.0718 |
| 10000 | 0.261 | 0.244 | 4300 | 0.0371 | 1.33 | 0.492 | 24.1 | 0.0744 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 141 | 0.413 | 0.414 | 0.173 | 0.109 | 0.616 | 4.49 | 3.28 |
| 1 | 74.3 | 0.406 | 0.364 | 0.230 | 0.0925 | 1.21 | 4.51 | 3.42 |
| 2 | 71.9 | 0.448 | 0.356 | 0.196 | 0.0839 | 1.10 | 4.60 | 3.50 |
| 3 | 63.7 | 0.513 | 0.302 | 0.185 | 0.0799 | 1.18 | 4.60 | 3.71 |
| 4 | 66.5 | 0.575 | 0.288 | 0.137 | 0.0772 | 1.15 | 4.54 | 3.82 |
| 5 | 81.4 | 0.568 | 0.293 | 0.139 | 0.0663 | 1.02 | 4.61 | 3.78 |
| 6 | 90.9 | 0.614 | 0.289 | 0.0971 | 0.0616 | 1.04 | 4.80 | 3.90 |
| 7 | 76.5 | 0.602 | 0.275 | 0.123 | 0.0430 | 1.04 | 4.80 | 3.96 |
| 8 | 79.6 | 0.601 | 0.275 | 0.124 | 0.0397 | 1.04 | 4.83 | 3.92 |
| 9 | 88.9 | 0.593 | 0.250 | 0.157 | 0.0369 | 1.04 | 4.68 | 3.99 |
| 10 | 112 | 0.556 | 0.230 | 0.214 | 0.0366 | 1.08 | 4.55 | 4.10 |
| 11 | 120 | 0.609 | 0.238 | 0.153 | 0.0303 | 1.08 | 4.78 | 4.14 |
| 12 | 129 | 0.607 | 0.232 | 0.161 | 0.0280 | 1.05 | 4.83 | 4.17 |
| 13 | 110 | 0.606 | 0.240 | 0.154 | 0.0248 | 1.10 | 4.83 | 4.26 |
| 14 | 132 | 0.625 | 0.222 | 0.153 | 0.0269 | 1.13 | 4.81 | 4.34 |
| 15 | 152 | 0.606 | 0.198 | 0.196 | 0.0321 | 1.09 | 4.78 | 4.50 |
| 16 | 268 | 0.711 | 0.139 | 0.150 | 0.0279 | 1.08 | 4.49 | 4.63 |
| 17 | 187 | 0.705 | 0.125 | 0.170 | 0.0254 | 1.20 | 4.67 | 4.70 |
| 18 | 224 | 0.717 | 0.115 | 0.167 | 0.0221 | 1.33 | 4.67 | 4.81 |
| 19 | 299 | 0.729 | 0.0853 | 0.186 | 0.0210 | 1.29 | 4.48 | 4.93 |
| 20 | 261 | 0.699 | 0.0723 | 0.228 | 0.0169 | 1.45 | 4.33 | 4.94 |
| 21 | 242 | 0.683 | 0.0510 | 0.266 | 0.0143 | 1.84 | 4.29 | 4.91 |
| 22 | 189 | 0.640 | 0.0468 | 0.313 | 0.0117 | 2.27 | 4.33 | 4.80 |
| 23 | 162 | 0.656 | 0.0442 | 0.300 | 0.0109 | 2.75 | 4.47 | 4.77 |
| 24 | 172 | 0.605 | 0.0357 | 0.360 | 0.0103 | 2.83 | 4.50 | 4.82 |
| 25 | 216 | 0.637 | 0.0383 | 0.324 | 0.00980 | 2.73 | 4.54 | 4.99 |
| 26 | 296 | 0.636 | 0.0345 | 0.330 | 0.0150 | 2.55 | 4.28 | 5.18 |
| 27 | 191 | 0.407 | 0.0167 | 0.576 | 0.0585 | 4.14 | 3.42 | 5.15 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
