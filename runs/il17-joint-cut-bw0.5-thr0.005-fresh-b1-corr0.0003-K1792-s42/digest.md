# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr0.0003-K1792-s42

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr0.0003-K1792-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- git commit: 8b6677cbfb
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (64 a layer; 20,000 fresh contexts, two half-batches of 2 contexts an update); the correction at 0.0003
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64
  - trainable.correction_lr: 0.0001 -> 0.0003

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, D: the frozen form on Qwen3-1.7B, on the four rates of the correction that both baselines were given (the method's own rate is 1e-4; the result is reported at 1e-4 and at the rate best on validation). Nothing else about the form changes.

**Predictions**

- the count ends within 1% of K (scale at scoring within 1% of 1)
- below top-k with the correction at the same rate; whether by 15% is read only on three seeds (the data-order noise on this model is 4.7%)
- the best rate is 3e-5 or 1e-4, as for top-k
- spike windows at 1e-4 and 3e-4

## c. Health flags

- reached the count: no (active_count 1604 against K 1792, -10.5%)
- NaN or spike: yes (0 non-finite values, 24 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.23% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.617 against train_kl_window_mean 0.643 over the last 10% of steps (-4.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.624 | 0.548 [+13.9%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.601 | 0.510 [+17.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.612 | 0.510 [+19.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1604 | 1792 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 500: selection numbers at 90% of their final movement
- step 850: spike: one training batch at 2.90 nats against a mean of 0.981 before it
- step 1450: output_share_from_bypass at 90% of its final value
- step 1700: spike: one training batch at 2.71 nats against a mean of 0.926 before it
- step 2200: re-mixing matrix at 90% of its final change
- step 2250: bypass matrix at 90% of its final norm
- step 4200: spike: one training batch at 1.94 nats against a mean of 0.685 before it
- step 4950: best validation_kl on the probe batch: 0.601 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.307 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000331)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | - | 0 | 0.710 | 0 | 0 |
| 10 | 2.24 | 3.68 | 2680 | 0.663 | 0.000746 | 0.601 | 0.684 | 0.00314 |
| 20 | 1.22 | 1.60 | 3540 | 2.12 | 0.00208 | 0.480 | 1.57 | 0.00608 |
| 40 | 0.753 | 0.875 | 4150 | 5.04 | 0.0112 | 0.419 | 3.02 | 0.00812 |
| 60 | 0.677 | 0.779 | 3900 | 7.53 | 0.0417 | 0.444 | 4.40 | 0.00887 |
| 120 | 0.735 | 0.761 | 2760 | 12.2 | 0.236 | 0.578 | 10.6 | 0.0126 |
| 220 | 0.845 | 0.922 | 1930 | 14.4 | 0.535 | 0.641 | 18.4 | 0.0173 |
| 420 | 1.04 | 1.03 | 1720 | 14.0 | 0.724 | 0.644 | 29.9 | 0.0250 |
| 800 | 1.01 | 0.981 | 1690 | 12.1 | 0.857 | 0.651 | 43.9 | 0.0336 |
| 1450 | 0.946 | 0.947 | 1640 | 7.41 | 0.889 | 0.648 | 58.4 | 0.0398 |
| 2700 | 0.731 | 0.834 | 1650 | 0.0567 | 0.894 | 0.642 | 73.0 | 0.0438 |
| 5000 | 0.612 | 0.627 | 1600 | 0 | 0.866 | 0.624 | 76.8 | 0.0440 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 27.2 | 0.468 | 0.335 | 0.198 | 0.100 | 0.465 | 4.79 | 4.39 |
| 1 | 40.0 | 0.418 | 0.349 | 0.233 | 0.0912 | 0.609 | 9.17 | 7.02 |
| 2 | 45.2 | 0.469 | 0.392 | 0.139 | 0.133 | 0.797 | 13.0 | 8.88 |
| 3 | 43.7 | 0.479 | 0.323 | 0.198 | 0.115 | 0.799 | 13.6 | 9.34 |
| 4 | 48.4 | 0.587 | 0.297 | 0.117 | 0.106 | 0.831 | 13.9 | 9.02 |
| 5 | 61.4 | 0.618 | 0.284 | 0.0975 | 0.101 | 0.926 | 13.3 | 8.93 |
| 6 | 70.5 | 0.649 | 0.264 | 0.0869 | 0.0877 | 0.955 | 14.1 | 9.10 |
| 7 | 56.6 | 0.632 | 0.267 | 0.101 | 0.0721 | 0.901 | 13.9 | 9.33 |
| 8 | 52.4 | 0.641 | 0.254 | 0.105 | 0.0676 | 0.945 | 14.4 | 9.28 |
| 9 | 44.7 | 0.631 | 0.222 | 0.147 | 0.0794 | 0.859 | 13.1 | 9.64 |
| 10 | 40.1 | 0.576 | 0.195 | 0.229 | 0.0700 | 0.796 | 13.2 | 10.2 |
| 11 | 39.4 | 0.643 | 0.218 | 0.139 | 0.0600 | 0.830 | 13.8 | 10.8 |
| 12 | 37.8 | 0.651 | 0.217 | 0.131 | 0.0525 | 0.854 | 13.8 | 11.0 |
| 13 | 39.7 | 0.656 | 0.213 | 0.131 | 0.0445 | 0.890 | 14.0 | 11.3 |
| 14 | 45.4 | 0.680 | 0.190 | 0.130 | 0.0449 | 0.890 | 14.2 | 11.6 |
| 15 | 46.6 | 0.670 | 0.165 | 0.165 | 0.0465 | 0.845 | 13.8 | 12.4 |
| 16 | 50.7 | 0.721 | 0.115 | 0.164 | 0.0822 | 0.680 | 14.7 | 13.2 |
| 17 | 52.7 | 0.737 | 0.0897 | 0.173 | 0.0522 | 0.853 | 15.1 | 13.4 |
| 18 | 58.3 | 0.750 | 0.0775 | 0.172 | 0.0459 | 0.843 | 14.8 | 13.8 |
| 19 | 55.3 | 0.762 | 0.0563 | 0.182 | 0.0586 | 0.722 | 15.1 | 14.3 |
| 20 | 57.1 | 0.710 | 0.0494 | 0.241 | 0.0560 | 0.837 | 16.6 | 16.8 |
| 21 | 62.2 | 0.704 | 0.0393 | 0.257 | 0.0483 | 0.916 | 17.1 | 17.3 |
| 22 | 76.9 | 0.667 | 0.0352 | 0.298 | 0.0446 | 1.09 | 17.8 | 18.1 |
| 23 | 90.2 | 0.635 | 0.0345 | 0.331 | 0.0322 | 1.21 | 18.1 | 18.2 |
| 24 | 94.8 | 0.545 | 0.0256 | 0.429 | 0.0354 | 1.22 | 17.4 | 18.4 |
| 25 | 102 | 0.541 | 0.0244 | 0.435 | 0.0391 | 1.16 | 17.7 | 18.8 |
| 26 | 91.5 | 0.380 | 0.0198 | 0.601 | 0.164 | 1.01 | 16.5 | 18.8 |
| 27 | 72.7 | 0.400 | 0.0109 | 0.589 | 0.500 | 0.519 | 12.8 | 18.6 |

## h. Anomalies

- layer 27 alone costs 0.500 nats, 7.40 times the median layer
- the mask needs a scale of 0.941 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.500
