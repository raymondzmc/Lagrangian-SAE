# Postmortem: il06-band-rcorr-fresh-b1-lr0.0001-K3584-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), seed 42, 128 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 4606 against K 3584, +28.5%)
- (o) NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.14% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.368 against train_kl_window_mean 0.359 over the last 10% of steps (+2.6%)
- (o) Probe KL 4.6471 before the first update and 0.3635 at the last; training KL -0.8% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 950: spike: one training batch at 1.66 nats against a mean of 0.553 before it
- (o) step 1250: spike: one training batch at 1.33 nats against a mean of 0.521 before it
- (o) step 2250: re-mixing matrix at 90% of its final change
- (o) step 2350: output_share_from_bypass at 90% of its final value
- (o) step 2550: bypass matrix at 90% of its final norm
- (o) step 2950: spike: one training batch at 1.59 nats against a mean of 0.421 before it
- (o) step 4700: correction_update_to_weight_ratio under 1e-4 from here on

## 3. Comparison

- (o) **Validation KL at exactly K 0.3902**; top-k + trained correction of this count and seed 0.3339 (+16.9%); the method 0.2837 (+37.5%).
- (o) As fitted the mask keeps 167.1 a layer (127.8 to 205.3 by layer); the factors that bring each layer to 128 run from 0.993 to 1.220; the one common factor is 1.121.

## 4. Predictions

- About where top-k + trained correction is (within 10%): **refuted** (0.3902 against 0.3339, +16.9%).
- Above the method: **confirmed** (0.3902 against 0.2837, +37.5%).
- The count drifts above K while the correction trains: **confirmed** (167.3 a layer at the last step against 128).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.342 at the last step (digest f).
- (o) The bands are fixed and the activations move as the correction trains: the count is 167.3 a layer at the last step against 128 (+30.7% over). Scoring at exactly K therefore moves the run off the point it trained at: probe KL 0.3635 at its own count and 0.3899 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection. Keeping every neuron equally often, whatever its size, costs +16.9% against keeping the largest deviations of each token.

## 6. Surprises

- (o) Above top-k + trained correction (+16.9%), not between the own-scale thresholds and the fixed cut-off as the lead author predicted (my own range at 64 a layer was 0.42 to 0.47).
- (o) Most of the distance to M3 (P) is closed by the correction early: probe KL 4.65 before training and 0.72 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.3859; the method 0.2823 (-26.8% against this run); top-k + trained correction 0.3303. With the total at K by one common factor: 0.3909. M3 (C) at 128 a layer, seed 42; + trained correction (our pairing).
