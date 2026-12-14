# Postmortem: il06-band-rcorr-fresh-b1-lr0.0001-K896-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), seed 42, 32 a layer, 40,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 1045 against K 896.0, +16.6%)
- (o) NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- (o) still improving at the end: yes (validation_kl changes by -1.28% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.619 against train_kl_window_mean 0.606 over the last 10% of steps (+2.2%)
- (o) Probe KL 6.3865 before the first update and 0.6102 at the last; training KL -0.2% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 850: spike: one training batch at 2.05 nats against a mean of 0.925 before it
- (o) step 2350: output_share_from_bypass at 90% of its final value
- (o) step 2600: re-mixing matrix at 90% of its final change
- (o) step 2750: bypass matrix at 90% of its final norm
- (o) step 5000: best validation_kl on the probe batch: 0.610 nats
- (o) step 5000: active_count never settles within 1% of K
- (o) step 5000: kept set never stops changing (final rate 0.332 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.6126**; top-k + trained correction of this count and seed 0.5481 (+11.8%); the method 0.4585 (+33.6%).
- (o) As fitted the mask keeps 38.4 a layer (15.0 to 61.0 by layer); the factors that bring each layer to 32 run from 0.757 to 1.249; the one common factor is 1.064.

## 4. Predictions

- About where top-k + trained correction is (within 10%): **refuted** (0.6126 against 0.5481, +11.8%).
- Above the method: **confirmed** (0.6126 against 0.4585, +33.6%).
- The count drifts above K while the correction trains: **confirmed** (38.6 a layer at the last step against 32).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.264 at the last step (digest f).
- (o) The bands are fixed and the activations move as the correction trains: the count is 38.6 a layer at the last step against 32 (+20.5% over). Scoring at exactly K therefore moves the run off the point it trained at: probe KL 0.6102 at its own count and 0.6267 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection. Keeping every neuron equally often, whatever its size, costs +11.8% against keeping the largest deviations of each token.

## 6. Surprises

- (o) Above top-k + trained correction (+11.8%), not between the own-scale thresholds and the fixed cut-off as the lead author predicted (my own range at 64 a layer was 0.42 to 0.47).
- (o) Most of the distance to M3 (P) is closed by the correction early: probe KL 6.39 before training and 1.60 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.6121; the method 0.4544 (-25.8% against this run); top-k + trained correction 0.5413. With the total at K by one common factor: 0.6276. M3 (C) at 32 a layer, seed 42; + trained correction (our pairing).
