# Postmortem: il06-band-rcorr-fresh-b1-lr0.0001-K1792-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), seed 42, 64 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 2148 against K 1792, +19.9%)
- (o) NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.47% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.464 against train_kl_window_mean 0.465 over the last 10% of steps (-0.2%)
- (o) Probe KL 5.6642 before the first update and 0.4600 at the last; training KL -0.7% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 390: spike: one training batch at 1.71 nats against a mean of 0.796 before it
- (o) step 430: spike: one training batch at 1.75 nats against a mean of 0.851 before it
- (o) step 1600: spike: one training batch at 1.31 nats against a mean of 0.602 before it
- (o) step 2400: output_share_from_bypass at 90% of its final value
- (o) step 2450: re-mixing matrix at 90% of its final change
- (o) step 2700: bypass matrix at 90% of its final norm
- (o) step 4750: correction_update_to_weight_ratio under 1e-4 from here on

## 3. Comparison

- (o) **Validation KL at exactly K 0.4789**; top-k + trained correction of this count and seed 0.4304 (+11.3%); the method 0.3605 (+32.9%).
- (o) As fitted the mask keeps 78.3 a layer (48.4 to 109.3 by layer); the factors that bring each layer to 64 run from 0.880 to 1.214; the one common factor is 1.079.

## 4. Predictions

- About where top-k + trained correction is (within 10%): **refuted** (0.4789 against 0.4304, +11.3%).
- Above the method: **confirmed** (0.4789 against 0.3605, +32.9%).
- The count drifts above K while the correction trains: **confirmed** (78.5 a layer at the last step against 64).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.296 at the last step (digest f).
- (o) The bands are fixed and the activations move as the correction trains: the count is 78.5 a layer at the last step against 64 (+22.7% over). Scoring at exactly K therefore moves the run off the point it trained at: probe KL 0.4600 at its own count and 0.4796 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection. Keeping every neuron equally often, whatever its size, costs +11.3% against keeping the largest deviations of each token.

## 6. Surprises

- (o) Above top-k + trained correction (+11.3%), not between the own-scale thresholds and the fixed cut-off as the lead author predicted (my own range at 64 a layer was 0.42 to 0.47).
- (o) Most of the distance to M3 (P) is closed by the correction early: probe KL 5.66 before training and 1.13 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.4779; the method 0.3573 (-25.2% against this run); top-k + trained correction 0.4282. With the total at K by one common factor: 0.4891. M3 (C) at 64 a layer, seed 42; + trained correction (our pairing).
