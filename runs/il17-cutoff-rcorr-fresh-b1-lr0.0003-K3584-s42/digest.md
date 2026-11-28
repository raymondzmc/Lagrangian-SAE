# Digest: il17-cutoff-rcorr-fresh-b1-lr0.0003-K3584-s42

## a. Header

- run: il17-cutoff-rcorr-fresh-b1-lr0.0003-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0003-K3584-s42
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

- reached the count: no (active_count 7427 against K 3584, +107.2%)
- NaN or spike: yes (0 non-finite values, 28 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.90% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.512 against train_kl_window_mean 0.527 over the last 10% of steps (-2.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.597 | 0.405 [+47.4%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.566 | 0.380 [+48.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.504 | 0.380 [+32.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7427 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 40: best validation_kl on the probe batch: 0.503 nats
- step 650: spike: one training batch at 4.41 nats against a mean of 0.893 before it
- step 850: spike: one training batch at 3.23 nats against a mean of 0.922 before it
- step 1100: output_share_from_bypass at 90% of its final value
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 2550: spike: one training batch at 2.57 nats against a mean of 0.732 before it
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.227 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000328)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | 0.735 | 0 | 0 |
| 10 | 1.03 | 1.84 | 5200 | 0.627 | 0.677 | 0.00266 |
| 20 | 0.705 | 0.826 | 5890 | 0.575 | 1.56 | 0.00514 |
| 40 | 0.503 | 0.575 | 6550 | 0.530 | 3.09 | 0.00689 |
| 60 | 0.554 | 0.668 | 6730 | 0.520 | 5.36 | 0.00875 |
| 120 | 0.556 | 0.605 | 7060 | 0.498 | 13.0 | 0.0129 |
| 220 | 0.701 | 0.732 | 7240 | 0.485 | 22.1 | 0.0177 |
| 420 | 0.804 | 0.865 | 7650 | 0.461 | 36.6 | 0.0265 |
| 800 | 0.973 | 0.922 | 8000 | 0.441 | 53.6 | 0.0361 |
| 1450 | 0.806 | 0.855 | 8160 | 0.432 | 68.5 | 0.0407 |
| 2700 | 0.725 | 0.745 | 7890 | 0.446 | 84.4 | 0.0450 |
| 5000 | 0.504 | 0.511 | 7430 | 0.471 | 87.2 | 0.0434 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 116 | 0.367 | 0.487 | 0.146 | 0.188 | 12.9 | 11.1 |
| 1 | 254 | 0.425 | 0.402 | 0.173 | 0.117 | 14.5 | 9.93 |
| 2 | 298 | 0.518 | 0.366 | 0.116 | 0.145 | 15.2 | 9.77 |
| 3 | 291 | 0.512 | 0.311 | 0.177 | 0.115 | 14.7 | 10.2 |
| 4 | 299 | 0.593 | 0.296 | 0.110 | 0.110 | 15.2 | 10.5 |
| 5 | 304 | 0.631 | 0.279 | 0.0901 | 0.0867 | 14.9 | 10.6 |
| 6 | 305 | 0.645 | 0.272 | 0.0829 | 0.0848 | 16.1 | 11.2 |
| 7 | 245 | 0.627 | 0.272 | 0.101 | 0.0841 | 16.2 | 11.5 |
| 8 | 236 | 0.638 | 0.263 | 0.0995 | 0.0646 | 16.2 | 11.7 |
| 9 | 219 | 0.621 | 0.234 | 0.144 | 0.0669 | 16.3 | 12.2 |
| 10 | 226 | 0.598 | 0.190 | 0.212 | 0.0596 | 15.6 | 12.7 |
| 11 | 237 | 0.673 | 0.201 | 0.126 | 0.0455 | 16.1 | 13.0 |
| 12 | 252 | 0.693 | 0.194 | 0.113 | 0.0465 | 16.5 | 13.3 |
| 13 | 265 | 0.696 | 0.193 | 0.111 | 0.0370 | 16.8 | 13.7 |
| 14 | 278 | 0.715 | 0.175 | 0.110 | 0.0365 | 16.4 | 13.9 |
| 15 | 275 | 0.703 | 0.151 | 0.147 | 0.0411 | 16.5 | 14.6 |
| 16 | 260 | 0.766 | 0.100 | 0.134 | 0.0528 | 17.0 | 15.1 |
| 17 | 255 | 0.750 | 0.0839 | 0.166 | 0.0375 | 16.9 | 15.5 |
| 18 | 262 | 0.764 | 0.0724 | 0.164 | 0.0356 | 16.7 | 15.9 |
| 19 | 249 | 0.776 | 0.0507 | 0.173 | 0.0454 | 16.7 | 16.3 |
| 20 | 248 | 0.724 | 0.0423 | 0.234 | 0.0411 | 17.6 | 17.8 |
| 21 | 268 | 0.709 | 0.0347 | 0.256 | 0.0400 | 18.0 | 18.2 |
| 22 | 290 | 0.664 | 0.0333 | 0.303 | 0.0418 | 18.4 | 18.7 |
| 23 | 291 | 0.633 | 0.0359 | 0.332 | 0.0330 | 18.7 | 18.9 |
| 24 | 311 | 0.533 | 0.0254 | 0.441 | 0.0392 | 18.4 | 19.1 |
| 25 | 340 | 0.546 | 0.0256 | 0.428 | 0.0385 | 18.7 | 19.5 |
| 26 | 325 | 0.400 | 0.0221 | 0.578 | 0.230 | 17.7 | 19.5 |
| 27 | 229 | 0.400 | 0.0113 | 0.589 | 0.820 | 14.4 | 18.6 |

## h. Anomalies

- layer 27 alone costs 0.820 nats, 15.5 times the median layer
- the mask needs a scale of 1.63 on its selection numbers to keep exactly K
