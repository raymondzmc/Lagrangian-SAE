# Digest: il17-cutoff-rcorr-fresh-b1-lr3e-05-K3584-s42

## a. Header

- run: il17-cutoff-rcorr-fresh-b1-lr3e-05-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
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

- reached the count: no (active_count 5989 against K 3584, +67.1%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.42% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.276 against train_kl_window_mean 0.296 over the last 10% of steps (-7.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.395 | 0.405 [-2.4%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.355 | 0.380 [-6.7%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.276 | 0.380 [-27.4%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 5989 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1950: output_share_from_bypass at 90% of its final value
- step 2050: spike: one training batch at 0.731 nats against a mean of 0.342 before it
- step 2300: re-mixing matrix at 90% of its final change
- step 2400: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 0.644 nats against a mean of 0.317 before it
- step 3000: spike: one training batch at 0.738 nats against a mean of 0.330 before it
- step 4900: best validation_kl on the probe batch: 0.269 nats
- step 4950: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.213 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | 0.735 | 0 | 0 |
| 10 | 2.03 | 2.57 | 3770 | 0.730 | 0.0913 | 0.000580 |
| 20 | 1.34 | 1.74 | 4700 | 0.665 | 0.261 | 0.00148 |
| 40 | 0.785 | 0.987 | 5020 | 0.640 | 0.553 | 0.00268 |
| 60 | 0.620 | 0.775 | 5320 | 0.615 | 0.816 | 0.00357 |
| 120 | 0.475 | 0.506 | 5570 | 0.592 | 1.56 | 0.00487 |
| 220 | 0.425 | 0.490 | 5850 | 0.573 | 2.45 | 0.00588 |
| 420 | 0.403 | 0.431 | 5880 | 0.571 | 3.73 | 0.00717 |
| 800 | 0.373 | 0.393 | 5970 | 0.564 | 5.50 | 0.00852 |
| 1450 | 0.342 | 0.356 | 6040 | 0.559 | 7.61 | 0.00985 |
| 2700 | 0.299 | 0.322 | 6170 | 0.550 | 9.66 | 0.0112 |
| 5000 | 0.276 | 0.292 | 5990 | 0.559 | 10.2 | 0.0117 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 116 | 0.629 | 0.121 | 0.250 | 0.0401 | 0.843 | 0.786 |
| 1 | 170 | 0.484 | 0.131 | 0.385 | 0.0323 | 1.34 | 1.26 |
| 2 | 175 | 0.614 | 0.142 | 0.244 | 0.0371 | 1.83 | 1.49 |
| 3 | 191 | 0.543 | 0.106 | 0.350 | 0.0456 | 1.79 | 1.58 |
| 4 | 198 | 0.664 | 0.119 | 0.218 | 0.0400 | 1.89 | 1.56 |
| 5 | 176 | 0.722 | 0.112 | 0.166 | 0.0456 | 1.80 | 1.55 |
| 6 | 189 | 0.754 | 0.109 | 0.137 | 0.0425 | 1.92 | 1.59 |
| 7 | 160 | 0.732 | 0.111 | 0.157 | 0.0367 | 1.87 | 1.63 |
| 8 | 168 | 0.755 | 0.103 | 0.142 | 0.0331 | 1.94 | 1.63 |
| 9 | 157 | 0.715 | 0.0892 | 0.196 | 0.0314 | 1.83 | 1.66 |
| 10 | 167 | 0.630 | 0.0673 | 0.302 | 0.0302 | 1.88 | 1.69 |
| 11 | 161 | 0.745 | 0.0744 | 0.180 | 0.0256 | 1.86 | 1.69 |
| 12 | 170 | 0.769 | 0.0757 | 0.156 | 0.0244 | 1.88 | 1.72 |
| 13 | 181 | 0.772 | 0.0740 | 0.154 | 0.0176 | 1.92 | 1.74 |
| 14 | 193 | 0.797 | 0.0651 | 0.138 | 0.0161 | 1.84 | 1.76 |
| 15 | 190 | 0.757 | 0.0617 | 0.182 | 0.0175 | 1.91 | 1.86 |
| 16 | 207 | 0.822 | 0.0362 | 0.142 | 0.0219 | 2.06 | 1.93 |
| 17 | 192 | 0.759 | 0.0279 | 0.213 | 0.0131 | 2.11 | 1.93 |
| 18 | 203 | 0.769 | 0.0235 | 0.207 | 0.0124 | 2.09 | 1.97 |
| 19 | 202 | 0.779 | 0.0156 | 0.205 | 0.0147 | 2.09 | 1.99 |
| 20 | 216 | 0.720 | 0.0117 | 0.268 | 0.00873 | 2.16 | 2.10 |
| 21 | 250 | 0.722 | 0.00880 | 0.269 | 0.00561 | 2.19 | 2.12 |
| 22 | 296 | 0.683 | 0.00702 | 0.310 | 0.00285 | 2.21 | 2.15 |
| 23 | 318 | 0.688 | 0.00639 | 0.306 | 0.00217 | 2.26 | 2.13 |
| 24 | 343 | 0.610 | 0.00445 | 0.385 | 0.00254 | 2.20 | 2.12 |
| 25 | 383 | 0.622 | 0.00367 | 0.374 | 0.00270 | 2.21 | 2.13 |
| 26 | 371 | 0.512 | 0.00284 | 0.486 | 0.00558 | 2.06 | 2.11 |
| 27 | 246 | 0.410 | 0.000910 | 0.589 | 0.00751 | 1.46 | 2.02 |

## h. Anomalies

- the mask needs a scale of 1.38 on its selection numbers to keep exactly K
