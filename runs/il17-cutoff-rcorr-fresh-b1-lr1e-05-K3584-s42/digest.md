# Digest: il17-cutoff-rcorr-fresh-b1-lr1e-05-K3584-s42

## a. Header

- run: il17-cutoff-rcorr-fresh-b1-lr1e-05-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: an untrained magnitude cut-off per layer (128 neurons a token on average, the count free to vary by token) in place of the same count at every token; the correction's rate is 1e-05 in place of 3e-05
- config diff from the parent:
  - optim.lr: 3e-05 -> 1e-05
  - trainable.mask.bandwidth: (absent) -> 0.2
  - trainable.mask.initial_active: (absent) -> 3584.0
  - trainable.mask.k: [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 1... -> (absent)
  - trainable.mask.kind: topk_layer -> threshold
  - trainable.mask.per: (absent) -> neuron
  - trainable.mask.score: magnitude -> (absent)
  - ... and 2 more keys

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline on Qwen3-1.7B, on the four rates top-k was given (its grid was extended down to 1e-5). 20,000 fresh contexts, two half-batches of 2 contexts an update. No trained selection.

**Predictions**

- below top-k at the same rate by 5% to 10% (top-k: 64 a layer 0.5689, 0.5480, 0.6673 and 128 a layer 0.4049, 0.4363, 0.5933 at 3e-5, 1e-4, 3e-4)
- the best rate is the one that is best for top-k at this count (1e-4 or 3e-5 at 64; 3e-5 or 1e-5 at 128)
- spike windows at 1e-4 and 3e-4, none at 3e-5 and 1e-5
- still improving at the end (under-trained)

## c. Health flags

- reached the count: no (active_count 5618 against K 3584, +56.8%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.54% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.311 against train_kl_window_mean 0.330 over the last 10% of steps (-5.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.437 | 0.405 [+8.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.396 | 0.380 [+4.1%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.315 | 0.380 [-17.2%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 5618 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 10: correction_update_to_weight_ratio under 1e-4 from here on
- step 210: spike: one training batch at 1.19 nats against a mean of 0.543 before it
- step 600: spike: one training batch at 0.929 nats against a mean of 0.437 before it
- step 1550: spike: one training batch at 0.834 nats against a mean of 0.371 before it
- step 2200: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2750: bypass matrix at 90% of its final norm
- step 4950: best validation_kl on the probe batch: 0.306 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.208 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | 0.735 | 0 | 0 |
| 10 | 2.52 | 2.73 | 3480 | 0.738 | 0.0308 | 0.000204 |
| 20 | 1.86 | 2.26 | 3910 | 0.725 | 0.102 | 0.000685 |
| 40 | 1.19 | 1.38 | 4750 | 0.662 | 0.268 | 0.00156 |
| 60 | 0.854 | 1.06 | 4750 | 0.663 | 0.412 | 0.00219 |
| 120 | 0.590 | 0.640 | 5210 | 0.619 | 0.742 | 0.00339 |
| 220 | 0.501 | 0.646 | 5450 | 0.598 | 1.06 | 0.00422 |
| 420 | 0.425 | 0.500 | 5580 | 0.590 | 1.49 | 0.00513 |
| 800 | 0.394 | 0.426 | 5640 | 0.585 | 2.09 | 0.00610 |
| 1450 | 0.354 | 0.405 | 5750 | 0.578 | 2.85 | 0.00704 |
| 2700 | 0.338 | 0.345 | 5750 | 0.576 | 3.68 | 0.00790 |
| 5000 | 0.315 | 0.325 | 5620 | 0.582 | 4.02 | 0.00842 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 116 | 0.645 | 0.0958 | 0.259 | 0.0513 | 0.348 | 0.328 |
| 1 | 160 | 0.493 | 0.0883 | 0.419 | 0.0310 | 0.482 | 0.442 |
| 2 | 168 | 0.639 | 0.0927 | 0.268 | 0.0379 | 0.617 | 0.531 |
| 3 | 184 | 0.550 | 0.0713 | 0.379 | 0.0430 | 0.595 | 0.565 |
| 4 | 191 | 0.680 | 0.0817 | 0.239 | 0.0421 | 0.677 | 0.562 |
| 5 | 166 | 0.739 | 0.0794 | 0.181 | 0.0474 | 0.639 | 0.572 |
| 6 | 175 | 0.771 | 0.0785 | 0.150 | 0.0436 | 0.698 | 0.609 |
| 7 | 149 | 0.750 | 0.0806 | 0.169 | 0.0394 | 0.691 | 0.638 |
| 8 | 154 | 0.768 | 0.0755 | 0.156 | 0.0345 | 0.725 | 0.655 |
| 9 | 143 | 0.719 | 0.0676 | 0.213 | 0.0317 | 0.720 | 0.683 |
| 10 | 150 | 0.622 | 0.0514 | 0.327 | 0.0318 | 0.740 | 0.704 |
| 11 | 142 | 0.748 | 0.0569 | 0.195 | 0.0260 | 0.695 | 0.708 |
| 12 | 148 | 0.767 | 0.0622 | 0.170 | 0.0241 | 0.713 | 0.732 |
| 13 | 158 | 0.772 | 0.0592 | 0.169 | 0.0176 | 0.737 | 0.742 |
| 14 | 167 | 0.797 | 0.0523 | 0.150 | 0.0162 | 0.742 | 0.756 |
| 15 | 165 | 0.754 | 0.0496 | 0.196 | 0.0174 | 0.799 | 0.813 |
| 16 | 189 | 0.825 | 0.0285 | 0.147 | 0.0221 | 0.918 | 0.843 |
| 17 | 176 | 0.752 | 0.0213 | 0.227 | 0.0130 | 0.923 | 0.815 |
| 18 | 188 | 0.761 | 0.0179 | 0.221 | 0.0123 | 0.896 | 0.829 |
| 19 | 188 | 0.769 | 0.0115 | 0.220 | 0.0146 | 0.891 | 0.824 |
| 20 | 205 | 0.707 | 0.00846 | 0.285 | 0.00827 | 0.899 | 0.859 |
| 21 | 238 | 0.707 | 0.00625 | 0.287 | 0.00512 | 0.883 | 0.852 |
| 22 | 285 | 0.666 | 0.00488 | 0.329 | 0.00243 | 0.881 | 0.864 |
| 23 | 310 | 0.672 | 0.00419 | 0.324 | 0.00180 | 0.891 | 0.843 |
| 24 | 334 | 0.591 | 0.00295 | 0.406 | 0.00203 | 0.856 | 0.835 |
| 25 | 371 | 0.607 | 0.00232 | 0.391 | 0.00216 | 0.856 | 0.841 |
| 26 | 360 | 0.502 | 0.00158 | 0.497 | 0.00433 | 0.807 | 0.850 |
| 27 | 240 | 0.377 | 0.000526 | 0.623 | 0.00493 | 0.568 | 0.843 |

## h. Anomalies

- the mask needs a scale of 1.31 on its selection numbers to keep exactly K
