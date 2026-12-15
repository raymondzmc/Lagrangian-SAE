# Postmortem: il17-band-rcorr-fresh-b1-lr3e-05-K3584-s42

The percentile-band mask with the trained correction (M3 (C), our pairing), Qwen3-1.7B, seed 42, 128 a layer, 20,000 contexts trained on. Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.

## 1. Health

- (o) reached the count: no (active_count 4324 against K 3584, +20.7%)
- (o) NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- (o) still improving at the end: no (validation_kl changes by +0.96% of itself over the last 10% of steps)
- (o) train-validation gap: validation_kl 0.450 against train_kl_window_mean 0.481 over the last 10% of steps (-6.3%)
- (o) Probe KL 6.3613 before the first update and 0.4532 at the last; training KL -0.6% over the last tenth. Not failed by the brief's test.

## 2. Timeline

- (o) step 2500: re-mixing matrix at 90% of its final change
- (o) step 2600: output_share_from_bypass at 90% of its final value
- (o) step 2850: bypass matrix at 90% of its final norm
- (o) step 3650: correction_update_to_weight_ratio under 1e-4 from here on
- (o) step 4450: best validation_kl on the probe batch: 0.440 nats
- (o) step 5000: active_count never settles within 1% of K
- (o) step 5000: kept set never stops changing (final rate 0.348 per 100 steps)

## 3. Comparison

- (o) **Validation KL at exactly K 0.5074**; top-k + trained correction of this count and seed 0.4049 (+25.3%); the method 0.3487 (+45.5%).
- (o) As fitted the mask keeps 155.3 a layer (87.4 to 234.5 by layer); the factors that bring each layer to 128 run from 0.795 to 1.248; the one common factor is 1.076.

## 4. Predictions

- 10% to 20% above this model's top-k + trained correction and above the method: **refuted** (0.5074 against 0.4049 and 0.3487: +25.3% and +45.5%).

## 5. Where the gap comes from

- (o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is 0.299 at the last step (digest f).
- (o) The count is 155.2 a layer at the last step against 128 (+21.2% over): probe KL 0.4532 at its own count and 0.4889 at exactly K (digest d).
- (i) The correction is the tuned arm's, so what is left is the selection, which costs +25.3% against keeping the largest deviations of each token (Qwen3-0.6B: 12% to 17%).

## 6. Surprises

- (o) Probe KL 6.36 before training and 1.13 at step 100 (digest f).

## 7. Verdict

- **baseline.** Test KL at exactly K 0.5049; the method 0.3498 (-30.7% against this run); top-k + trained correction 0.4063. With the total at K by one common factor: 0.5222. M3 (C) at 128 a layer on Qwen3-1.7B, seed 42; + trained correction (our pairing).
