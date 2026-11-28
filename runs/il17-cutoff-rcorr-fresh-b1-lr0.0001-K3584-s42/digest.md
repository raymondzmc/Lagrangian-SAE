# Digest: il17-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s42

## a. Header

- run: il17-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: an untrained magnitude cut-off per layer (128 neurons a token on average, the count free to vary by token) in place of the same count at every token
- config diff from the parent:
  - trainable.mask.bandwidth: (absent) -> 0.2
  - trainable.mask.initial_active: (absent) -> 3584.0
  - trainable.mask.k: [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 1... -> (absent)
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

- reached the count: no (active_count 7225 against K 3584, +101.6%)
- NaN or spike: yes (0 non-finite values, 29 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.76% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.336 against train_kl_window_mean 0.357 over the last 10% of steps (-5.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.463 | 0.405 [+14.4%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.420 | 0.380 [+10.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.328 | 0.380 [-13.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7225 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 2.42 nats against a mean of 0.481 before it
- step 1500: output_share_from_bypass at 90% of its final value
- step 1700: spike: one training batch at 2.88 nats against a mean of 0.501 before it
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 2100: spike: one training batch at 2.40 nats against a mean of 0.514 before it
- step 5000: best validation_kl on the probe batch: 0.328 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.204 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000121)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | 0.735 | 0 | 0 |
| 10 | 1.33 | 2.20 | 4770 | 0.663 | 0.275 | 0.00143 |
| 20 | 0.846 | 1.06 | 5320 | 0.622 | 0.633 | 0.00274 |
| 40 | 0.582 | 0.644 | 5910 | 0.575 | 1.28 | 0.00464 |
| 60 | 0.497 | 0.599 | 6030 | 0.568 | 1.89 | 0.00548 |
| 120 | 0.447 | 0.461 | 6010 | 0.566 | 4.26 | 0.00713 |
| 220 | 0.400 | 0.452 | 6310 | 0.545 | 7.43 | 0.00908 |
| 420 | 0.422 | 0.450 | 6570 | 0.528 | 11.8 | 0.0115 |
| 800 | 0.457 | 0.481 | 7020 | 0.498 | 17.9 | 0.0149 |
| 1450 | 0.553 | 0.515 | 7500 | 0.468 | 25.6 | 0.0200 |
| 2700 | 0.458 | 0.448 | 7550 | 0.464 | 32.2 | 0.0229 |
| 5000 | 0.328 | 0.346 | 7230 | 0.481 | 33.1 | 0.0226 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 116 | 0.484 | 0.325 | 0.191 | 0.0694 | 4.92 | 4.58 |
| 1 | 217 | 0.459 | 0.273 | 0.267 | 0.103 | 6.11 | 4.85 |
| 2 | 233 | 0.568 | 0.265 | 0.167 | 0.0638 | 6.45 | 4.85 |
| 3 | 242 | 0.540 | 0.208 | 0.252 | 0.0654 | 6.15 | 4.94 |
| 4 | 248 | 0.635 | 0.212 | 0.152 | 0.0543 | 6.18 | 4.96 |
| 5 | 247 | 0.687 | 0.196 | 0.117 | 0.0491 | 6.00 | 4.91 |
| 6 | 257 | 0.709 | 0.188 | 0.103 | 0.0525 | 6.33 | 5.03 |
| 7 | 212 | 0.695 | 0.184 | 0.121 | 0.0459 | 6.22 | 5.11 |
| 8 | 215 | 0.713 | 0.172 | 0.114 | 0.0376 | 6.35 | 5.13 |
| 9 | 204 | 0.690 | 0.152 | 0.159 | 0.0380 | 6.27 | 5.21 |
| 10 | 214 | 0.637 | 0.114 | 0.249 | 0.0329 | 6.18 | 5.31 |
| 11 | 222 | 0.735 | 0.121 | 0.143 | 0.0287 | 6.19 | 5.36 |
| 12 | 239 | 0.756 | 0.118 | 0.125 | 0.0276 | 6.32 | 5.44 |
| 13 | 253 | 0.759 | 0.117 | 0.124 | 0.0202 | 6.42 | 5.45 |
| 14 | 263 | 0.783 | 0.102 | 0.114 | 0.0190 | 6.13 | 5.52 |
| 15 | 260 | 0.758 | 0.0903 | 0.152 | 0.0222 | 6.19 | 5.67 |
| 16 | 262 | 0.816 | 0.0559 | 0.128 | 0.0278 | 6.30 | 5.80 |
| 17 | 241 | 0.774 | 0.0464 | 0.180 | 0.0174 | 6.32 | 5.82 |
| 18 | 252 | 0.789 | 0.0381 | 0.173 | 0.0161 | 6.24 | 5.86 |
| 19 | 245 | 0.802 | 0.0260 | 0.172 | 0.0192 | 6.14 | 5.92 |
| 20 | 254 | 0.750 | 0.0200 | 0.230 | 0.0129 | 6.40 | 6.32 |
| 21 | 281 | 0.747 | 0.0156 | 0.237 | 0.0114 | 6.59 | 6.37 |
| 22 | 321 | 0.709 | 0.0136 | 0.277 | 0.00798 | 6.67 | 6.50 |
| 23 | 331 | 0.701 | 0.0133 | 0.286 | 0.00578 | 6.86 | 6.52 |
| 24 | 359 | 0.617 | 0.00951 | 0.373 | 0.00669 | 6.74 | 6.54 |
| 25 | 400 | 0.623 | 0.00912 | 0.368 | 0.00787 | 6.81 | 6.59 |
| 26 | 384 | 0.485 | 0.00852 | 0.506 | 0.0287 | 6.38 | 6.56 |
| 27 | 252 | 0.442 | 0.00419 | 0.554 | 0.109 | 4.91 | 6.22 |

## h. Anomalies

- layers keeping over three times the uniform count (128): [25]
- the mask needs a scale of 1.60 on its selection numbers to keep exactly K
