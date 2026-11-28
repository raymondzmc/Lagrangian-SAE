# Digest: il17-cutoff-rcorr-fresh-b1-lr0.0003-K1792-s42

## a. Header

- run: il17-cutoff-rcorr-fresh-b1-lr0.0003-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0003-K1792-s42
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

- reached the count: no (active_count 4596 against K 1792, +156.5%)
- NaN or spike: yes (0 non-finite values, 26 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.65% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.509 against train_kl_window_mean 0.534 over the last 10% of steps (-4.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.691 | 0.548 [+26.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.670 | 0.510 [+31.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.509 | 0.510 [-0.2%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4596 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1450: output_share_from_bypass at 90% of its final value
- step 1650: spike: one training batch at 2.57 nats against a mean of 0.805 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: spike: one training batch at 2.34 nats against a mean of 0.788 before it
- step 2200: bypass matrix at 90% of its final norm
- step 4200: spike: one training batch at 2.13 nats against a mean of 0.574 before it
- step 4850: best validation_kl on the probe batch: 0.502 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.256 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000322)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | 0.710 | 0 | 0 |
| 10 | 2.27 | 3.69 | 2670 | 0.601 | 0.686 | 0.00316 |
| 20 | 1.23 | 1.62 | 3530 | 0.482 | 1.57 | 0.00618 |
| 40 | 0.715 | 0.882 | 4260 | 0.409 | 3.03 | 0.00802 |
| 60 | 0.681 | 0.772 | 4230 | 0.412 | 4.41 | 0.00889 |
| 120 | 0.656 | 0.680 | 4170 | 0.417 | 10.6 | 0.0116 |
| 220 | 0.881 | 0.926 | 4470 | 0.393 | 20.0 | 0.0173 |
| 420 | 0.868 | 0.898 | 4650 | 0.379 | 31.1 | 0.0228 |
| 800 | 0.896 | 0.891 | 4950 | 0.357 | 45.9 | 0.0311 |
| 1450 | 0.789 | 0.832 | 4960 | 0.355 | 60.4 | 0.0362 |
| 2700 | 0.691 | 0.715 | 4910 | 0.359 | 75.6 | 0.0402 |
| 5000 | 0.509 | 0.517 | 4600 | 0.381 | 79.0 | 0.0401 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 57.1 | 0.474 | 0.337 | 0.189 | 0.101 | 5.36 | 4.79 |
| 1 | 141 | 0.429 | 0.351 | 0.221 | 0.0883 | 10.5 | 7.69 |
| 2 | 152 | 0.478 | 0.387 | 0.135 | 0.129 | 14.3 | 9.69 |
| 3 | 138 | 0.485 | 0.325 | 0.189 | 0.119 | 15.0 | 10.3 |
| 4 | 156 | 0.580 | 0.302 | 0.118 | 0.0954 | 15.1 | 9.99 |
| 5 | 159 | 0.622 | 0.281 | 0.0966 | 0.0841 | 14.3 | 9.79 |
| 6 | 177 | 0.655 | 0.257 | 0.0881 | 0.0737 | 14.8 | 9.71 |
| 7 | 141 | 0.640 | 0.255 | 0.105 | 0.0749 | 14.3 | 9.86 |
| 8 | 137 | 0.654 | 0.242 | 0.104 | 0.0539 | 14.9 | 9.70 |
| 9 | 126 | 0.643 | 0.212 | 0.145 | 0.0627 | 13.6 | 9.96 |
| 10 | 128 | 0.607 | 0.172 | 0.221 | 0.0539 | 13.9 | 10.3 |
| 11 | 141 | 0.682 | 0.185 | 0.132 | 0.0479 | 14.7 | 10.8 |
| 12 | 155 | 0.699 | 0.180 | 0.122 | 0.0433 | 14.7 | 10.9 |
| 13 | 163 | 0.702 | 0.175 | 0.123 | 0.0380 | 14.9 | 11.1 |
| 14 | 176 | 0.727 | 0.156 | 0.116 | 0.0350 | 14.8 | 11.3 |
| 15 | 174 | 0.710 | 0.136 | 0.155 | 0.0389 | 14.5 | 12.0 |
| 16 | 166 | 0.769 | 0.0901 | 0.141 | 0.0537 | 14.9 | 12.5 |
| 17 | 165 | 0.759 | 0.0748 | 0.166 | 0.0353 | 15.5 | 12.8 |
| 18 | 174 | 0.774 | 0.0627 | 0.163 | 0.0335 | 14.7 | 13.1 |
| 19 | 160 | 0.784 | 0.0444 | 0.172 | 0.0446 | 14.9 | 13.6 |
| 20 | 162 | 0.724 | 0.0398 | 0.236 | 0.0407 | 16.3 | 15.9 |
| 21 | 177 | 0.708 | 0.0323 | 0.260 | 0.0388 | 17.1 | 16.3 |
| 22 | 202 | 0.663 | 0.0303 | 0.306 | 0.0361 | 17.6 | 17.2 |
| 23 | 214 | 0.630 | 0.0320 | 0.338 | 0.0325 | 18.0 | 17.4 |
| 24 | 232 | 0.541 | 0.0233 | 0.436 | 0.0325 | 17.2 | 17.6 |
| 25 | 263 | 0.551 | 0.0232 | 0.426 | 0.0342 | 17.6 | 18.0 |
| 26 | 241 | 0.409 | 0.0207 | 0.570 | 0.179 | 16.5 | 18.1 |
| 27 | 120 | 0.412 | 0.0116 | 0.577 | 0.557 | 12.8 | 17.9 |

## h. Anomalies

- layers keeping over three times the uniform count (64.0): [22, 23, 24, 25, 26]
- layer 27 alone costs 0.557 nats, 10.4 times the median layer
- the mask needs a scale of 1.76 on its selection numbers to keep exactly K
