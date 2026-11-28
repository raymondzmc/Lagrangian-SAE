# Digest: il06-maskfrozen-rcorr-K4312-s42

## a. Header

- run: il06-maskfrozen-rcorr-K4312-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: 62875f9030
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the selection is the finished mask-alone run's thresholds, fixed, in place of uniform top-k; the correction trains as in the baseline
- config diff from the parent:
  - run.init_from: None -> starts/nq06-M-dual-K4312-s42
  - trainable.mask.bandwidth: (absent) -> 0.2
  - trainable.mask.initial_active: (absent) -> 4312.0
  - trainable.mask.k: [154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 1... -> (absent)
  - trainable.mask.kind: topk_layer -> threshold
  - trainable.mask.per: (absent) -> neuron
  - trainable.mask.score: magnitude -> (absent)
  - trainable.mask.seed: 0 -> (absent)

## b. Hypothesis and predictions

**Hypothesis**

Separates A from B and C. If the mask-alone selection is better than top-k once a correction is trained on it, the joint arm's shortfall is an optimisation problem (A): the thresholds never get there when trained together.

**Predictions**

- A true: validation KL at exactly K at least 15% below the baseline's and below the joint run's
- A false (B or C): within 5% of the baseline, or above it
- output_share_from_bypass below the baseline's if the mask's selection leaves less for the bypass to do
- the scale for exactly K is that of the mask-alone run (thresholds are fixed), so active_count stays within 1% of K

## c. Health flags

- reached the count: no (active_count 5433 against K 4312, +26.0%)
- NaN or spike: yes (0 non-finite values, 14 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.85% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.287 against train_kl_window_mean 0.290 over the last 10% of steps (-1.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.314 | 0.309 [+1.4%] | 0.611 [-48.6%] | 0.294 (at its own count, 400 contexts) [+6.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.315 | 0.294 [+6.9%] | 0.590 [-46.7%] | - [-] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.285 | 0.294 [-3.0%] | 0.600 [-52.4%] | - [-] |
| active_count, final step (neurons per token; nearer K is better) | 5433 | 4312 | 4232 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 250: spike: one training batch at 1.49 nats against a mean of 0.512 before it
- step 550: spike: one training batch at 1.33 nats against a mean of 0.511 before it
- step 1000: spike: one training batch at 1.06 nats against a mean of 0.416 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2000: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 4600: best validation_kl on the probe batch: 0.284 nats
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.168 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.600 | - | 4230 | 0.430 | 0 | 0 |
| 10 | 0.578 | 0.615 | 4270 | 0.431 | 0.102 | 0.00134 |
| 20 | 0.562 | 0.584 | 4340 | 0.433 | 0.272 | 0.00352 |
| 40 | 0.519 | 0.540 | 4460 | 0.437 | 0.712 | 0.00786 |
| 60 | 0.508 | 0.541 | 4570 | 0.440 | 1.27 | 0.0116 |
| 120 | 0.510 | 0.503 | 4930 | 0.446 | 3.30 | 0.0207 |
| 220 | 0.473 | 0.483 | 5280 | 0.447 | 5.52 | 0.0278 |
| 420 | 0.513 | 0.496 | 5720 | 0.447 | 8.83 | 0.0383 |
| 800 | 0.436 | 0.431 | 5800 | 0.447 | 11.7 | 0.0456 |
| 1450 | 0.413 | 0.390 | 5810 | 0.448 | 14.5 | 0.0527 |
| 2700 | 0.361 | 0.353 | 5750 | 0.449 | 17.2 | 0.0597 |
| 5000 | 0.285 | 0.293 | 5430 | 0.449 | 17.8 | 0.0615 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 190 | 0.432 | 0.394 | 0.174 | 0.103 | 3.76 | 3.01 |
| 1 | 172 | 0.446 | 0.320 | 0.234 | 0.0841 | 3.43 | 2.71 |
| 2 | 153 | 0.493 | 0.305 | 0.203 | 0.0787 | 3.42 | 2.68 |
| 3 | 145 | 0.547 | 0.264 | 0.189 | 0.0737 | 3.42 | 2.82 |
| 4 | 151 | 0.603 | 0.260 | 0.137 | 0.0632 | 3.39 | 2.89 |
| 5 | 163 | 0.604 | 0.261 | 0.135 | 0.0593 | 3.46 | 2.87 |
| 6 | 163 | 0.653 | 0.251 | 0.0962 | 0.0559 | 3.60 | 2.94 |
| 7 | 124 | 0.638 | 0.239 | 0.123 | 0.0410 | 3.61 | 2.98 |
| 8 | 116 | 0.633 | 0.241 | 0.126 | 0.0387 | 3.65 | 2.96 |
| 9 | 132 | 0.623 | 0.219 | 0.158 | 0.0343 | 3.46 | 3.00 |
| 10 | 170 | 0.597 | 0.192 | 0.211 | 0.0345 | 3.33 | 3.02 |
| 11 | 171 | 0.653 | 0.196 | 0.151 | 0.0297 | 3.51 | 3.04 |
| 12 | 172 | 0.650 | 0.190 | 0.160 | 0.0263 | 3.53 | 3.05 |
| 13 | 158 | 0.650 | 0.200 | 0.150 | 0.0242 | 3.53 | 3.11 |
| 14 | 181 | 0.665 | 0.186 | 0.149 | 0.0245 | 3.46 | 3.16 |
| 15 | 200 | 0.631 | 0.169 | 0.199 | 0.0314 | 3.43 | 3.23 |
| 16 | 328 | 0.743 | 0.113 | 0.143 | 0.0256 | 3.16 | 3.29 |
| 17 | 248 | 0.733 | 0.103 | 0.164 | 0.0223 | 3.29 | 3.33 |
| 18 | 267 | 0.739 | 0.0939 | 0.167 | 0.0207 | 3.31 | 3.36 |
| 19 | 329 | 0.747 | 0.0677 | 0.185 | 0.0201 | 3.23 | 3.43 |
| 20 | 292 | 0.712 | 0.0566 | 0.231 | 0.0166 | 3.15 | 3.44 |
| 21 | 257 | 0.692 | 0.0405 | 0.268 | 0.0148 | 3.13 | 3.45 |
| 22 | 192 | 0.649 | 0.0366 | 0.315 | 0.0119 | 3.15 | 3.39 |
| 23 | 168 | 0.664 | 0.0344 | 0.301 | 0.0106 | 3.26 | 3.36 |
| 24 | 170 | 0.614 | 0.0274 | 0.359 | 0.0101 | 3.27 | 3.38 |
| 25 | 197 | 0.641 | 0.0294 | 0.329 | 0.00968 | 3.29 | 3.46 |
| 26 | 253 | 0.647 | 0.0267 | 0.327 | 0.0166 | 3.12 | 3.54 |
| 27 | 171 | 0.429 | 0.0130 | 0.558 | 0.0450 | 2.52 | 3.47 |

## h. Anomalies

- the mask needs a scale of 1.18 on its selection numbers to keep exactly K
