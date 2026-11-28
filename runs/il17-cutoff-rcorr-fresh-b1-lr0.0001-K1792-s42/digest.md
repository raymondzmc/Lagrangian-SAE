# Digest: il17-cutoff-rcorr-fresh-b1-lr0.0001-K1792-s42

## a. Header

- run: il17-cutoff-rcorr-fresh-b1-lr0.0001-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: an untrained magnitude cut-off per layer (64 neurons a token on average, the count free to vary by token) in place of the same count at every token
- config diff from the parent:
  - trainable.mask.bandwidth: (absent) -> 0.2
  - trainable.mask.initial_active: (absent) -> 1792.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> (absent)
  - trainable.mask.kind: topk_layer -> threshold
  - trainable.mask.per: (absent) -> neuron
  - trainable.mask.score: magnitude -> (absent)
  - trainable.mask.seed: 0 -> (absent)
  - trainable.mask.units: (absent) -> layer_cut

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline on Qwen3-1.7B, on the four rates top-k was given (its grid was extended down to 1e-5). 20,000 fresh contexts, two half-batches of 2 contexts an update. No trained selection.

**Predictions**

- below top-k at the same rate by 5% to 10% (top-k: 64 a layer 0.5689, 0.5480, 0.6673 and 128 a layer 0.4049, 0.4363, 0.5933 at 3e-5, 1e-4, 3e-4)
- the best rate is the one that is best for top-k at this count (1e-4 or 3e-5 at 64; 3e-5 or 1e-5 at 128)
- spike windows at 1e-4 and 3e-4, none at 3e-5 and 1e-5
- still improving at the end (under-trained)

## c. Health flags

- reached the count: no (active_count 4445 against K 1792, +148.1%)
- NaN or spike: yes (0 non-finite values, 30 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.07% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.380 against train_kl_window_mean 0.392 over the last 10% of steps (-3.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.603 | 0.548 [+10.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.576 | 0.510 [+12.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.377 | 0.510 [-26.2%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4445 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1550: spike: one training batch at 2.49 nats against a mean of 0.569 before it
- step 1700: spike: one training batch at 2.52 nats against a mean of 0.541 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 4200: spike: one training batch at 2.68 nats against a mean of 0.407 before it
- step 4950: best validation_kl on the probe batch: 0.364 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.239 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000120)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | 0.710 | 0 | 0 |
| 10 | 3.21 | 4.18 | 2110 | 0.683 | 0.258 | 0.00153 |
| 20 | 1.79 | 2.32 | 2880 | 0.566 | 0.636 | 0.00321 |
| 40 | 0.898 | 1.11 | 3490 | 0.482 | 1.30 | 0.00559 |
| 60 | 0.672 | 0.849 | 3710 | 0.463 | 1.84 | 0.00609 |
| 120 | 0.579 | 0.598 | 3720 | 0.461 | 3.82 | 0.00747 |
| 220 | 0.525 | 0.578 | 3730 | 0.459 | 6.59 | 0.00891 |
| 420 | 0.529 | 0.543 | 3970 | 0.436 | 10.6 | 0.0110 |
| 800 | 0.507 | 0.561 | 4310 | 0.406 | 16.4 | 0.0143 |
| 1450 | 0.583 | 0.552 | 4650 | 0.378 | 23.4 | 0.0180 |
| 2700 | 0.498 | 0.502 | 4730 | 0.372 | 29.4 | 0.0212 |
| 5000 | 0.377 | 0.381 | 4450 | 0.393 | 30.7 | 0.0211 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 57.1 | 0.565 | 0.202 | 0.232 | 0.0636 | 1.70 | 1.66 |
| 1 | 110 | 0.466 | 0.216 | 0.318 | 0.0529 | 3.86 | 3.14 |
| 2 | 115 | 0.539 | 0.277 | 0.185 | 0.0766 | 6.19 | 4.75 |
| 3 | 117 | 0.513 | 0.214 | 0.273 | 0.0615 | 6.11 | 4.90 |
| 4 | 132 | 0.627 | 0.212 | 0.161 | 0.0566 | 6.03 | 4.76 |
| 5 | 129 | 0.678 | 0.195 | 0.126 | 0.0583 | 5.71 | 4.63 |
| 6 | 149 | 0.716 | 0.177 | 0.106 | 0.0536 | 5.95 | 4.60 |
| 7 | 118 | 0.695 | 0.179 | 0.127 | 0.0476 | 5.84 | 4.59 |
| 8 | 124 | 0.719 | 0.163 | 0.118 | 0.0400 | 6.05 | 4.49 |
| 9 | 115 | 0.693 | 0.142 | 0.165 | 0.0438 | 5.70 | 4.53 |
| 10 | 119 | 0.631 | 0.108 | 0.261 | 0.0394 | 5.68 | 4.66 |
| 11 | 127 | 0.729 | 0.118 | 0.153 | 0.0362 | 5.80 | 4.76 |
| 12 | 140 | 0.751 | 0.114 | 0.135 | 0.0316 | 5.83 | 4.78 |
| 13 | 148 | 0.755 | 0.110 | 0.134 | 0.0253 | 5.91 | 4.81 |
| 14 | 158 | 0.779 | 0.0981 | 0.123 | 0.0230 | 5.85 | 4.85 |
| 15 | 155 | 0.749 | 0.0888 | 0.162 | 0.0249 | 5.76 | 5.09 |
| 16 | 163 | 0.812 | 0.0536 | 0.134 | 0.0365 | 5.96 | 5.20 |
| 17 | 151 | 0.770 | 0.0433 | 0.187 | 0.0211 | 5.86 | 5.14 |
| 18 | 160 | 0.781 | 0.0359 | 0.183 | 0.0195 | 5.76 | 5.18 |
| 19 | 152 | 0.792 | 0.0249 | 0.183 | 0.0247 | 5.81 | 5.30 |
| 20 | 161 | 0.738 | 0.0204 | 0.242 | 0.0166 | 6.16 | 5.92 |
| 21 | 184 | 0.739 | 0.0154 | 0.245 | 0.0131 | 6.33 | 5.97 |
| 22 | 221 | 0.702 | 0.0132 | 0.285 | 0.00940 | 6.44 | 6.15 |
| 23 | 244 | 0.698 | 0.0127 | 0.289 | 0.00629 | 6.63 | 6.16 |
| 24 | 269 | 0.616 | 0.00949 | 0.375 | 0.00812 | 6.41 | 6.18 |
| 25 | 309 | 0.622 | 0.00910 | 0.369 | 0.00827 | 6.50 | 6.29 |
| 26 | 284 | 0.491 | 0.00805 | 0.501 | 0.0310 | 6.00 | 6.26 |
| 27 | 133 | 0.465 | 0.00374 | 0.531 | 0.0741 | 4.21 | 5.83 |

## h. Anomalies

- layers keeping over three times the uniform count (64.0): [22, 23, 24, 25, 26]
- the mask needs a scale of 1.71 on its selection numbers to keep exactly K
