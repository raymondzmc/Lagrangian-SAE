# Postmortem: il06-band-rcorr-fresh-b1-lr0.0001-K7168-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), seed 42, 256 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 9084 against K 7168, +26.7%)
- (o) NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by -0.64% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.255 against train_kl_window_mean 0.266 over the last 10% of steps (-4.1%)
- (o) Probe KL 2.0966 before the first update and 0.2559 at the last; training KL -0.9% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 330: spike: one training batch at 1.41 nats against a mean of 0.458 before it
- (o) step 410: spike: one training batch at 1.16 nats against a mean of 0.465 before it
- (o) step 2100: re-mixing matrix at 90% of its final change
- (o) step 2200: output_share_from_bypass at 90% of its final value
- (o) step 2400: bypass matrix at 90% of its final norm
- (o) step 3400: spike: one training batch at 0.726 nats against a mean of 0.294 before it
- (o) step 4700: correction_update_to_weight_ratio under 1e-4 from here on

## 3. Comparison

- (o) **Validation KL at exactly K 0.2949**; top-k + trained correction of this count and seed 0.2612 (+12.9%); the method 0.2271 (+29.9%).
- (o) As fitted the mask keeps 327.6 a layer (255.6 to 375.8 by layer); the factors that bring each layer to 256 run from 0.999 to 1.229; the one common factor is 1.133.

## 4. Predictions

- About where top-k + trained correction is (within 10%): **refuted** (0.2949 against 0.2612, +12.9%).
- Above the method: **confirmed** (0.2949 against 0.2271, +29.9%).
- The count drifts above K while the correction trains: **confirmed** (327.8 a layer at the last step against 256).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.408 at the last step (digest f).
- (o) The bands are fixed and the activations move as the correction trains: the count is 327.8 a layer at the last step against 256 (+28.1% over). Scoring at exactly K therefore moves the run off the point it trained at: probe KL 0.2559 at its own count and 0.2834 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection. Keeping every neuron equally often, whatever its size, costs +12.9% against keeping the largest deviations of each token.

## 6. Surprises

- (o) Above top-k + trained correction (+12.9%), not between the own-scale thresholds and the fixed cut-off as the lead author predicted (my own range at 64 a layer was 0.42 to 0.47).
- (o) Most of the distance to M3 (P) is closed by the correction early: probe KL 2.10 before training and 0.49 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.2927; the method 0.2236 (-23.6% against this run); top-k + trained correction 0.2565. With the total at K by one common factor: 0.2953. M3 (C) at 256 a layer, seed 42; + trained correction (our pairing).
